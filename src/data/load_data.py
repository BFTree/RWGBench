"""
Data loading utilities for Related Work Generation Benchmark.
Loads the gold test set and corpus without modifying original data files.
"""

import json
import os
from random import seed
from typing import Dict, List, Tuple
from pathlib import Path


class DataLoader:
    """Load and manage the related work generation dataset."""

    def __init__(self, data_dir: str = "../../data", gold_filename: str = "gold100_papers.json"):
        """
        Initialize DataLoader.

        Args:
            data_dir: Path to the data directory (default: ../data relative to benchmark/)
            gold_filename: Gold/test-set JSON filename inside data_dir.
        """
        self.data_dir = Path(data_dir)
        self.gold_filename = gold_filename
        self.corpus = None
        self.gold_papers = None
        self.filtered_papers = None

    def load_corpus(self) -> Dict[int, Dict]:
        """
        Load the full corpus of 1.057M documents.

        Returns:
            Dictionary mapping doc_id to document dict with keys: doc_id, title, abstract
        """
        corpus_path = self.data_dir / "corpus.json"
        print(f"Loading corpus from {corpus_path}...")

        with open(corpus_path, 'r', encoding='utf-8') as f:
            corpus_list = json.load(f)

        # Convert list to dictionary for fast lookup by doc_id
        self.corpus = {doc['doc_id']: doc for doc in corpus_list}
        print(f"Loaded {len(self.corpus)} documents")

        return self.corpus

    def load_gold_papers(self) -> List[Dict]:
        """
        Load the 100 gold standard test papers.

        Returns:
            List of paper dictionaries with keys:
            - paper_id, title, abstract, introduction, related_work
            - citations (list of doc_ids), origin_citations (list of strings)
            - extract_rate, article_scores, related_work_scores, overall_score
        """
        gold_path = self.data_dir / self.gold_filename
        print(f"Loading gold papers from {gold_path}...")

        with open(gold_path, 'r', encoding='utf-8') as f:
            self.gold_papers = json.load(f)

        print(f"Loaded {len(self.gold_papers)} gold papers")
        return self.gold_papers

    def load_filtered_papers(self) -> List[Dict]:
        """
        Load the 2,324 filtered high-quality papers for training.

        Returns:
            List of paper dictionaries (same schema as gold papers)
        """
        filtered_path = self.data_dir / "filtered_095_papers.json"
        print(f"Loading filtered papers from {filtered_path}...")

        with open(filtered_path, 'r', encoding='utf-8') as f:
            self.filtered_papers = json.load(f)

        print(f"Loaded {len(self.filtered_papers)} filtered papers")
        return self.filtered_papers

    def get_gold_papers(self) -> List[Dict]:
        """
        Get gold papers
        Returns:
            test_papers
        """
        import random

        if self.gold_papers is None:
            self.load_gold_papers()

        
        papers = self.gold_papers.copy()
        
        return papers

    def get_cited_papers(self, paper: Dict) -> List[Dict]:
        """
        Get the full corpus documents for all citations in a paper.

        Args:
            paper: Paper dictionary with 'citations' field

        Returns:
            List of cited paper dictionaries from corpus
        """
        if self.corpus is None:
            self.load_corpus()

        cited_papers = []
        for cite_id in paper['citations']:
            if cite_id in self.corpus:
                cited_papers.append(self.corpus[cite_id])
            else:
                print(f"Warning: Citation {cite_id} not found in corpus")

        return cited_papers

    def get_paper_by_id(self, paper_id: int, source: str = 'gold') -> Dict:
        """
        Get a specific paper by its paper_id.

        Args:
            paper_id: The paper_id to look up
            source: 'gold' or 'filtered' to specify which dataset to search

        Returns:
            Paper dictionary or None if not found
        """
        papers = self.gold_papers if source == 'gold' else self.filtered_papers

        if papers is None:
            if source == 'gold':
                self.load_gold_papers()
                papers = self.gold_papers
            else:
                self.load_filtered_papers()
                papers = self.filtered_papers

        for paper in papers:
            if paper['paper_id'] == paper_id:
                return paper

        return None


def main():
    """Example usage of DataLoader."""
    loader = DataLoader(data_dir="../../data")

    # Load corpus
    corpus = loader.load_corpus()
    print(f"Corpus size: {len(corpus)}")
    print(f"Example corpus doc: {list(corpus.values())[0]}")

    # Load gold papers
    gold_papers = loader.load_gold_papers()
    print(f"\nGold papers: {len(gold_papers)}")
    print(f"Example paper keys: {gold_papers[0].keys()}")

    # Split gold papers
    train, dev, test = loader.split_gold_papers()
    print(f"\nTest set first paper: {test[0]['title']}")

    # Get cited papers
    cited = loader.get_cited_papers(test[0])
    print(f"\nFirst test paper cites {len(cited)} papers")
    print(f"Example citation: {cited[0]['title'] if cited else 'None'}")


if __name__ == "__main__":
    main()
