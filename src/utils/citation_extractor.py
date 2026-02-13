"""
Citation extraction utilities for generated related work text.

Supports multiple citation formats:
- Numbered: [1], [2], [3]
- Author-year: (Smith et al., 2020)
- Mixed formats

Maps extracted citations back to corpus doc_ids.
"""

import re
from typing import List, Dict, Set, Tuple


class CitationExtractor:
    """Extract citations from generated related work text."""

    def __init__(self):
        """Initialize citation extractor."""
        pass

    def extract_numbered_citations(self, text: str) -> List[int]:
        """
        Extract numbered citations like [1], [2], [3] or [2,34,23] from text.

        Supports:
        - Single citations: [1], [2], [10]
        - Multiple citations: [2,34,23], [1, 2, 3]

        Args:
            text: Generated related work text

        Returns:
            List of citation numbers (1-indexed)
        """
        # Pattern to match [1], [2,34,23], [1, 2, 3], etc.
        pattern = r'\[(\d+(?:\s*,\s*\d+)*)\]'
        matches = re.findall(pattern, text)

        # Convert to integers and remove duplicates while preserving order
        seen = set()
        citations = []
        for match in matches:
            # Split by comma to handle multiple citations in one bracket
            nums_str = match.split(',')
            for num_str in nums_str:
                num = int(num_str.strip())
                if num not in seen:
                    seen.add(num)
                    citations.append(num)

        return citations

    def extract_author_year_citations(self, text: str) -> List[str]:
        """
        Extract author-year citations like (Smith et al., 2020) from text.

        Args:
            text: Generated related work text

        Returns:
            List of citation strings
        """
        # Pattern to match (Author et al., YYYY) or (Author, YYYY)
        pattern = r'\(([A-Z][a-z]+(?: et al\.)?,? \d{4})\)'
        matches = re.findall(pattern, text)

        # Remove duplicates while preserving order
        seen = set()
        citations = []
        for match in matches:
            if match not in seen:
                seen.add(match)
                citations.append(match)

        return citations

    def map_citations_to_doc_ids(self, citation_numbers: List[int],
                                  retrieved_papers: List[Dict],
                                  ignore_out_of_range: bool = True) -> List[int]:
        """
        Map citation numbers to corpus doc_ids using retrieved papers.

        Args:
            citation_numbers: List of citation numbers (1-indexed) extracted from text
            retrieved_papers: List of retrieved paper dicts with doc_id, in order
            ignore_out_of_range: If True, silently skip out-of-range citations

        Returns:
            List of doc_ids corresponding to the citations (out-of-range citations ignored)
        """
        doc_ids = []

        for cite_num in citation_numbers:
            # Citation numbers are 1-indexed, list is 0-indexed
            idx = cite_num - 1

            # Check if citation number is valid
            if 0 <= idx < len(retrieved_papers):
                paper = retrieved_papers[idx]
                doc_id = paper.get('doc_id')
                if doc_id is not None:
                    doc_ids.append(doc_id)
                else:
                    if not ignore_out_of_range:
                        print(f"WARNING: Retrieved paper at index {idx} has no doc_id")
            else:
                # Out of range - ignore if requested
                if not ignore_out_of_range:
                    print(f"WARNING: Citation [{cite_num}] out of range (retrieved {len(retrieved_papers)} papers, ignoring)")

        return doc_ids

    def extract_citations_with_context(self, text: str) -> List[Dict]:
        """
        Extract citations with surrounding context.

        Supports both [1] and [2,34,23] formats.

        Args:
            text: Generated related work text

        Returns:
            List of dicts with 'citation' (list or int), 'context', and 'position'
        """
        results = []

        # Find all numbered citations with context (supports [1] and [2,34,23])
        pattern = r'(.{0,50})\[(\d+(?:\s*,\s*\d+)*)\](.{0,50})'
        matches = re.finditer(pattern, text)

        for match in matches:
            before, cite_nums_str, after = match.groups()

            # Parse citation numbers
            cite_nums = [int(n.strip()) for n in cite_nums_str.split(',')]

            results.append({
                'citation': cite_nums[0] if len(cite_nums) == 1 else cite_nums,
                'context_before': before.strip(),
                'context_after': after.strip(),
                'position': match.start()
            })

        return results

    def extract_and_map(self, text: str, retrieved_papers: List[Dict]) -> Tuple[List[int], List[int]]:
        """
        Extract citations from text and map to doc_ids in one step.

        Args:
            text: Generated related work text
            retrieved_papers: List of retrieved paper dicts with doc_id

        Returns:
            Tuple of (citation_numbers, doc_ids)
        """
        citation_numbers = self.extract_numbered_citations(text)
        doc_ids = self.map_citations_to_doc_ids(citation_numbers, retrieved_papers)

        return citation_numbers, doc_ids

    def analyze_citation_distribution(self, text: str) -> Dict:
        """
        Analyze citation usage in generated text.

        Supports both [1] and [2,34,23] formats.

        Args:
            text: Generated related work text

        Returns:
            Dictionary with citation statistics
        """
        citations = self.extract_numbered_citations(text)

        if not citations:
            return {
                'total_citations': 0,
                'unique_citations': 0,
                'citation_density': 0.0,
                'citations': []
            }

        # Count total citation occurrences (including duplicates)
        # For [2,34,23], this counts as 3 citations
        pattern = r'\[(\d+(?:\s*,\s*\d+)*)\]'
        matches = re.findall(pattern, text)
        all_occurrences = 0
        for match in matches:
            # Count individual citations in each bracket
            all_occurrences += len(match.split(','))

        # Calculate citation density (citations per 100 words)
        word_count = len(text.split())
        density = (all_occurrences / word_count * 100) if word_count > 0 else 0

        return {
            'total_citations': all_occurrences,
            'unique_citations': len(citations),
            'citation_density': density,
            'citations': citations,
            'word_count': word_count
        }


def extract_citations_from_generated(generated_text: str,
                                     retrieved_papers: List[Dict]) -> List[int]:
    """
    Convenience function to extract and map citations in one call.

    Args:
        generated_text: Generated related work text with [N] citations
        retrieved_papers: List of retrieved papers (ordered) with doc_id field

    Returns:
        List of cited doc_ids
    """
    extractor = CitationExtractor()
    _, doc_ids = extractor.extract_and_map(generated_text, retrieved_papers)
    return doc_ids


def main():
    """Example usage of citation extractor."""
    print("Citation Extractor Examples\n")

    # Example 1: Extract numbered citations (including multi-citation format)
    text1 = """
    Recent work on transformers [1] has shown significant improvements in NLP tasks.
    BERT [2] introduced bidirectional pre-training, while GPT-3 [3] demonstrated
    few-shot learning capabilities. Building on these approaches [1,2,3], our method
    achieves state-of-the-art results.
    """

    extractor = CitationExtractor()

    print("Example 1: Numbered citations (single and multi-format)")
    citations = extractor.extract_numbered_citations(text1)
    print(f"  Extracted citations: {citations}")
    print(f"  Expected: [1, 2, 3]")

    # Example 1b: Multi-citation format
    text2 = """
    Previous studies [1,2,3] explored this topic. Recent work [4, 5, 6] extended
    these findings. Our approach [1,4] combines both methodologies.
    """
    print("\nExample 1b: Multi-citation format [1,2,3] and [4, 5, 6]")
    citations2 = extractor.extract_numbered_citations(text2)
    print(f"  Extracted citations: {citations2}")
    print(f"  Expected: [1, 2, 3, 4, 5, 6]")

    # Example 2: Map to doc_ids
    print("\nExample 2: Map to doc_ids")
    retrieved_papers = [
        {'doc_id': 101, 'title': 'Attention Is All You Need'},
        {'doc_id': 202, 'title': 'BERT: Pre-training'},
        {'doc_id': 303, 'title': 'Language Models are Few-Shot Learners'}
    ]

    doc_ids = extractor.map_citations_to_doc_ids(citations, retrieved_papers)
    print(f"  Citation numbers: {citations}")
    print(f"  Mapped to doc_ids: {doc_ids}")
    print(f"  Expected: [101, 202, 303]")

    # Example 3: Citation analysis
    print("\nExample 3: Citation analysis")
    stats = extractor.analyze_citation_distribution(text2)
    print(f"  Total citations: {stats['total_citations']}")
    print(f"  Unique citations: {stats['unique_citations']}")
    print(f"  Citation density: {stats['citation_density']:.2f} per 100 words")

    # Example 4: Citations with context (multi-citation support)
    print("\nExample 4: Citations with context")
    contexts = extractor.extract_citations_with_context(text2)
    for ctx in contexts[:2]:  # Show first 2
        cit_str = str(ctx['citation']) if isinstance(ctx['citation'], list) else f"[{ctx['citation']}]"
        print(f"  {cit_str}: ...{ctx['context_before']}...{ctx['context_after']}...")


if __name__ == "__main__":
    main()
