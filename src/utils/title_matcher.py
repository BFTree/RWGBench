"""
Title matching utilities for matching paper titles to corpus documents.

Handles fuzzy matching with normalization (lowercase, alphanumeric only).
"""

import re
from typing import Dict, List, Optional, Tuple


def normalize_title(title: str) -> str:
    """
    Normalize title for matching.

    Removes non-alphanumeric characters and converts to lowercase.

    Args:
        title: Raw title string

    Returns:
        Normalized title (lowercase, alphanumeric only)
    """
    # Convert to lowercase
    title = title.lower()

    # Keep only alphanumeric characters and spaces
    title = re.sub(r'[^a-z0-9\s]', '', title)

    # Collapse multiple spaces
    title = re.sub(r'\s+', ' ', title)

    # Strip whitespace
    title = title.strip()

    return title


def match_title_to_corpus(title: str, corpus: Dict[int, Dict],
                          exact_match_first: bool = True) -> Optional[int]:
    """
    Match a paper title to a corpus document ID.

    Args:
        title: Paper title to match
        corpus: Dictionary mapping doc_id to document dict (with 'title' field)
        exact_match_first: If True, try exact match before normalized match

    Returns:
        doc_id if match found, None otherwise
    """
    if not title or not isinstance(title, str):
        return None

    # Try exact match first (fast path)
    if exact_match_first:
        for doc_id, doc in corpus.items():
            if doc.get('title') == title:
                return doc_id

    # Normalize query title
    normalized_query = normalize_title(title)

    if not normalized_query:
        return None

    # Try normalized match
    for doc_id, doc in corpus.items():
        doc_title = doc.get('title', '')
        if normalize_title(doc_title) == normalized_query:
            return doc_id

    return None


def match_titles_batch(titles: List[str], corpus: Dict[int, Dict],
                       verbose: bool = False) -> List[Optional[int]]:
    """
    Match multiple titles to corpus documents.

    Args:
        titles: List of paper titles
        corpus: Corpus dictionary
        verbose: Print matching statistics

    Returns:
        List of doc_ids (None for unmatched titles)
    """
    doc_ids = []
    matched = 0

    for title in titles:
        doc_id = match_title_to_corpus(title, corpus)
        doc_ids.append(doc_id)
        if doc_id is not None:
            matched += 1

    if verbose:
        print(f"Matched {matched}/{len(titles)} titles ({matched/len(titles)*100:.1f}%)")
        if matched < len(titles):
            print(f"Warning: {len(titles) - matched} titles not found in corpus")

    return doc_ids


def build_title_index(corpus: Dict[int, Dict]) -> Dict[str, int]:
    """
    Build an index mapping normalized titles to doc_ids for fast lookup.

    Args:
        corpus: Corpus dictionary

    Returns:
        Dictionary mapping normalized_title -> doc_id
    """
    index = {}

    for doc_id, doc in corpus.items():
        title = doc.get('title', '')
        if title:
            normalized = normalize_title(title)
            if normalized:
                # Handle duplicates (keep first occurrence)
                if normalized not in index:
                    index[normalized] = doc_id

    return index


def match_title_with_index(title: str, title_index: Dict[str, int]) -> Optional[int]:
    """
    Fast title matching using pre-built index.

    Args:
        title: Paper title to match
        title_index: Pre-built title index from build_title_index()

    Returns:
        doc_id if match found, None otherwise
    """
    if not title or not isinstance(title, str):
        return None

    normalized = normalize_title(title)
    return title_index.get(normalized)


def extract_citations_from_titles(
    citation_titles: List[str],
    corpus: Dict[int, Dict],
    use_index: bool = True
) -> Tuple[List[int], List[str]]:
    """
    Extract doc_ids from citation titles.

    Args:
        citation_titles: List of cited paper titles
        corpus: Corpus dictionary
        use_index: Whether to use pre-built index for faster matching

    Returns:
        Tuple of (matched_doc_ids, unmatched_titles)
    """
    doc_ids = []
    unmatched = []

    # Build index if requested
    title_index = build_title_index(corpus) if use_index else None

    for title in citation_titles:
        if use_index and title_index is not None:
            doc_id = match_title_with_index(title, title_index)
        else:
            doc_id = match_title_to_corpus(title, corpus)

        if doc_id is not None:
            doc_ids.append(doc_id)
        else:
            unmatched.append(title)

    return doc_ids, unmatched


def get_similarity_score(title1: str, title2: str) -> float:
    """
    Compute similarity score between two titles (0-1).

    Uses simple word overlap ratio.

    Args:
        title1: First title
        title2: Second title

    Returns:
        Similarity score (0 = no overlap, 1 = identical)
    """
    norm1 = normalize_title(title1)
    norm2 = normalize_title(title2)

    if not norm1 or not norm2:
        return 0.0

    # Exact match
    if norm1 == norm2:
        return 1.0

    # Word overlap
    words1 = set(norm1.split())
    words2 = set(norm2.split())

    if not words1 or not words2:
        return 0.0

    intersection = len(words1 & words2)
    union = len(words1 | words2)

    return intersection / union if union > 0 else 0.0


def find_best_match(query_title: str, corpus: Dict[int, Dict],
                    threshold: float = 0.8) -> Optional[Tuple[int, float]]:
    """
    Find best matching document with similarity score.

    Args:
        query_title: Title to match
        corpus: Corpus dictionary
        threshold: Minimum similarity threshold (0-1)

    Returns:
        Tuple of (doc_id, similarity_score) if match found, None otherwise
    """
    best_doc_id = None
    best_score = 0.0

    for doc_id, doc in corpus.items():
        doc_title = doc.get('title', '')
        score = get_similarity_score(query_title, doc_title)

        if score > best_score:
            best_score = score
            best_doc_id = doc_id

    if best_score >= threshold:
        return (best_doc_id, best_score)

    return None


def main():
    """Example usage."""
    print("Title Matcher Examples\n")

    # Example corpus
    corpus = {
        101: {'title': 'BERT: Pre-training of Deep Bidirectional Transformers'},
        102: {'title': 'Attention Is All You Need'},
        103: {'title': 'GPT-3: Language Models are Few-Shot Learners'}
    }

    # Example 1: Exact match
    print("Example 1: Exact match")
    doc_id = match_title_to_corpus('BERT: Pre-training of Deep Bidirectional Transformers', corpus)
    print(f"  Match: {doc_id}")  # 101

    # Example 2: Case insensitive
    print("\nExample 2: Case insensitive")
    doc_id = match_title_to_corpus('bert pre training of deep bidirectional transformers', corpus)
    print(f"  Match: {doc_id}")  # 101

    # Example 3: With punctuation
    print("\nExample 3: With punctuation removed")
    doc_id = match_title_to_corpus('BERT Pre-training of Deep!!! Bidirectional??? Transformers...', corpus)
    print(f"  Match: {doc_id}")  # 101

    # Example 4: Batch matching
    print("\nExample 4: Batch matching")
    titles = [
        'BERT: Pre-training of Deep Bidirectional Transformers',
        'attention is all you need',
        'Unknown Paper Title'
    ]
    doc_ids = match_titles_batch(titles, corpus, verbose=True)
    print(f"  Results: {doc_ids}")  # [101, 102, None]

    # Example 5: Similarity scoring
    print("\nExample 5: Similarity scoring")
    query = 'BERT Pre-training'
    result = find_best_match(query, corpus, threshold=0.5)
    if result:
        doc_id, score = result
        print(f"  Best match: doc_id={doc_id}, similarity={score:.3f}")

    # Example 6: Build index for fast lookup
    print("\nExample 6: Using index for fast lookup")
    title_index = build_title_index(corpus)
    print(f"  Index size: {len(title_index)} entries")
    doc_id = match_title_with_index('bert pretraining of deep bidirectional transformers', title_index)
    print(f"  Match: {doc_id}")


if __name__ == "__main__":
    main()
