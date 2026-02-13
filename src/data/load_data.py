import json
from typing import Dict, List
from pathlib import Path


class DataLoader:
    """Load corpus and test papers from the data directory."""

    def __init__(self, data_dir: str = "../../data"):
        self.data_dir = Path(data_dir)
        self.corpus = None
        self.gold_papers = None

    def load_corpus(self) -> Dict[int, Dict]:
        """Load corpus.json, returns a dict keyed by doc_id."""
        corpus_path = self.data_dir / "corpus.json"
        with open(corpus_path, 'r', encoding='utf-8') as f:
            corpus_list = json.load(f)
        self.corpus = {doc['doc_id']: doc for doc in corpus_list}
        print(f"Loaded {len(self.corpus)} documents")
        return self.corpus

    def load_gold_papers(self) -> List[Dict]:
        """Load gold100_papers.json."""
        gold_path = self.data_dir / "gold100_papers.json"
        with open(gold_path, 'r', encoding='utf-8') as f:
            self.gold_papers = json.load(f)
        print(f"Loaded {len(self.gold_papers)} gold papers")
        return self.gold_papers

    def get_gold_papers(self) -> List[Dict]:
        """Return gold papers, loading them if not already loaded."""
        if self.gold_papers is None:
            self.load_gold_papers()
        return self.gold_papers

    def get_cited_papers(self, paper: Dict) -> List[Dict]:
        """Return corpus entries for all citations in a paper."""
        if self.corpus is None:
            self.load_corpus()
        cited = []
        for cite_id in paper['citations']:
            if cite_id in self.corpus:
                cited.append(self.corpus[cite_id])
            else:
                print(f"Warning: Citation {cite_id} not found in corpus")
        return cited

    def get_paper_by_id(self, paper_id: int) -> Dict:
        """Look up a gold paper by paper_id, returns None if not found."""
        if self.gold_papers is None:
            self.load_gold_papers()
        for paper in self.gold_papers:
            if paper['paper_id'] == paper_id:
                return paper
        return None
