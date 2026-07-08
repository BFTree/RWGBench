"""
Direct generation baseline (no retrieval).

Generates related work sections directly from the paper's abstract and introduction,
without retrieving any external papers. This serves as a baseline to measure the
value of retrieval.
"""

import sys
sys.path.append('..')

from typing import Dict, List, Tuple
from utils.llm_chat import LLMChat


class DirectBaseline:
    """Direct generation baseline without retrieval."""

    def __init__(self, llm_model: str = "gpt5", corpus: Dict = None):
        """
        Initialize Direct baseline.

        Args:
            llm_model: LLM to use ('gpt5', 'deepseek', 'llama', 'qwen')
            corpus: Corpus dictionary (not used, kept for interface compatibility)
        """
        self.corpus = corpus
        self.llm = LLMChat(model_name=llm_model)

    def generate(self, paper: Dict, k: int = 0, include_intro: bool = True,
                 return_retrieved: bool = False, max_tokens: int = 2048) -> Tuple[str, List]:
        """
        Generate related work section without retrieval.

        Args:
            paper: Paper dict with 'title', 'abstract', 'introduction'
            k: Ignored (no retrieval)
            include_intro: Whether to include introduction in prompt
            return_retrieved: If True, return (generated_text, [])
            max_tokens: Maximum tokens to generate

        Returns:
            Generated related work text, or tuple of (text, []) if return_retrieved=True
        """
        # Create prompt for direct generation (no retrieved papers)
        prompt = self._create_direct_prompt(
            paper['title'],
            paper['abstract'],
            paper.get('introduction', '') if include_intro else ''
        )

        # Generate
        generated = self.llm.chat(prompt, max_tokens=max_tokens, temperature=0.7)

        if return_retrieved:
            # Return empty list for retrieved papers (none were retrieved)
            return generated, []
        return generated

    def _create_direct_prompt(self, title: str, abstract: str, introduction: str) -> str:
        """
        Create prompt for direct generation without retrieved papers.

        Args:
            title: Paper title
            abstract: Paper abstract
            introduction: Paper introduction

        Returns:
            Formatted prompt string
        """
        context = f"Abstract:\n{abstract}"
        if introduction:
            context += f"\n\nIntroduction:\n{introduction}"

        prompt = f"""You are a research assistant helping to write a Related Work section for a scientific paper.

Based on your knowledge of the research field, write a comprehensive Related Work section for the following paper.

Paper Title: {title}

{context}

Instructions:
- Write a comprehensive Related Work section (4-8 paragraphs)
- Based on your knowledge, discuss relevant prior research in this field
- Identify the research context and background
- Highlight gaps or limitations in existing work that this paper addresses
- Position the current work in relation to prior research
- Use proper academic tone and clear organization
- Organize by research themes
- End by clearly positioning the current work and its contributions

Note: Since no specific papers are provided, discuss general research directions and key works in the field based on your knowledge. You may reference well-known papers and methods relevant to this research area.

Related Work Section:"""

        return prompt

def main():
    """Example usage of Direct baseline."""
    print("Direct Baseline Example\n")
    print("This baseline generates related work without any retrieval.")
    print("It relies solely on the LLM's knowledge of the research field.\n")

    print("Usage:")
    print("""
    from baselines.direct_baseline import DirectBaseline

    # Setup baseline (no retriever needed)
    baseline = DirectBaseline(llm_model='gpt5')

    # Generate
    paper = {
        'title': 'My Paper Title',
        'abstract': 'This paper proposes...',
        'introduction': 'Recent advances in...'
    }
    generated, retrieved = baseline.generate(paper, return_retrieved=True)
    print(f"Generated: {generated}")
    print(f"Retrieved papers: {len(retrieved)}")  # Always 0
    """)


if __name__ == "__main__":
    main()
