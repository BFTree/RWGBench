"""
LLM with Retrieval-Augmented Generation (RAG) baseline.

Supports OpenAI-compatible API models, Llama 3.1, and Qwen 2.5.
"""

import sys
sys.path.append('..')

from typing import List, Dict
from utils.llm_chat import LLMChat
from prompts.templates import create_related_work_prompt, create_oracle_prompt


class LLM_RAG_Baseline:
    """LLM with retrieval-augmented generation for related work."""

    def __init__(self, retriever, llm_model: str = "gpt5", corpus: Dict = None):
        """
        Initialize LLM RAG baseline.

        Args:
            retriever: Retriever instance (BM25 or Dense)
            llm_model: LLM to use ('gpt5', 'deepseek', 'llama', 'qwen')
            corpus: Corpus dictionary for looking up retrieved papers
        """
        self.retriever = retriever
        self.corpus = corpus
        self.llm = LLMChat(model_name=llm_model)

    def generate(self, paper: Dict, k: int = 50, include_intro: bool = True,
                 return_retrieved: bool = False, max_tokens: int = 2048):
        """
        Generate related work section for a paper.

        Args:
            paper: Paper dict with 'title', 'abstract', 'introduction'
            k: Number of papers to retrieve (default: 50 for comprehensive coverage)
            include_intro: Whether to include introduction in context
            return_retrieved: If True, return (generated_text, retrieved_papers)
            max_tokens: Maximum tokens to generate (default: 2048 for longer sections)

        Returns:
            Generated related work text, or tuple of (text, retrieved_papers) if return_retrieved=True
        """
        # Build query
        query = paper['abstract']
        if include_intro:
            query += " " + paper['introduction']

        # Retrieve papers
        retrieved_ids = self.retriever.retrieve(query, k=k)

        # Get paper details from corpus
        retrieved_papers = []
        for doc_id, score in retrieved_ids:
            if doc_id in self.corpus:
                paper_info = self.corpus[doc_id].copy()  # Make a copy
                # Ensure doc_id is included for citation mapping
                paper_info['doc_id'] = doc_id
                retrieved_papers.append(paper_info)

        # Create prompt
        prompt = create_related_work_prompt(
            paper['title'],
            paper['abstract'],
            paper['introduction'] if include_intro else "",
            retrieved_papers,
            include_context=include_intro
        )

        # Generate with longer output for comprehensive related work
        generated = self.llm.chat(prompt, max_tokens=max_tokens, temperature=0.7)

        if return_retrieved:
            return generated, retrieved_papers
        return generated

    def generate_with_oracle(self, paper: Dict, gt_citations: List[int]) -> str:
        """
        Generate with oracle (perfect retrieval).

        Args:
            paper: Paper dict
            gt_citations: Ground truth citation IDs

        Returns:
            Generated related work text
        """
        # Get GT cited papers
        gt_papers = []
        for cite_id in gt_citations:
            if cite_id in self.corpus:
                gt_papers.append(self.corpus[cite_id])

        # Create oracle prompt
        prompt = create_oracle_prompt(
            paper['title'],
            paper['abstract'],
            paper['introduction'],
            gt_papers
        )

        # Generate
        generated = self.llm.chat(prompt, max_tokens=1024, temperature=0.7)

        return generated

    def batch_generate(self, papers: List[Dict], k: int = 20) -> List[str]:
        """
        Batch generation for multiple papers.

        Args:
            papers: List of paper dicts
            k: Number of papers to retrieve per paper

        Returns:
            List of generated related work sections
        """
        results = []

        for paper in papers:
            generated = self.generate(paper, k=k)
            results.append(generated)

        return results


def main():
    """Example usage of LLM RAG baseline."""
    print("LLM RAG Baseline Example\n")

    # This would normally load real data
    print("Usage:")
    print("""
    from data.load_data import DataLoader
    from retrieval.dense_retriever import DenseRetriever
    from baselines.llm_rag_baseline import LLM_RAG_Baseline

    # Load data
    loader = DataLoader('../data')
    corpus = loader.load_corpus()
    papers = loader.load_gold_papers()

    # Setup retriever
    retriever = DenseRetriever()
    retriever.build_index(corpus)

    # Setup baseline
    baseline = LLM_RAG_Baseline(retriever, llm_model='gpt5', corpus=corpus)

    # Generate
    generated = baseline.generate(papers[0])
    print(generated)

    # Oracle generation
    generated_oracle = baseline.generate_with_oracle(papers[0], papers[0]['citations'])
    """)


if __name__ == "__main__":
    main()
