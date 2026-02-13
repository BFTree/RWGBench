"""
BM25 retriever with optimized implementation.

Features:
- Pre-computed IDF values for fast scoring
- Sparse inverted index for memory efficiency
- Vectorized operations for speed
- Automatic caching
"""

import numpy as np
import pickle
from typing import List, Dict, Tuple
from pathlib import Path
from collections import Counter
from math import log
import os


class BM25Retriever:
    """
    Optimized BM25 implementation with inverted index.

    Uses pre-computed IDF and sparse operations for speed.
    """

    def __init__(self, cache_dir: str = None, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 retriever.

        Args:
            cache_dir: Directory to save/load cached index
            k1: BM25 k1 parameter (term frequency saturation)
            b: BM25 b parameter (length normalization)
        """
        self.k1 = k1
        self.b = b
        self.cache_dir = cache_dir

        # Index data structures
        self.doc_ids = []
        self.vocab = {}  # term -> term_id
        self.doc_freqs = {}  # term -> number of docs containing term
        self.doc_lens = []  # document lengths
        self.avgdl = 0  # average document length
        self.idf = {}  # term -> IDF score (pre-computed)
        self.inverted_index = {}  # term_id -> [(doc_idx, term_freq), ...]

        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    def build_index(self, corpus: Dict[int, Dict], save_cache: bool = True):
        """
        Build optimized BM25 index.

        Args:
            corpus: Dictionary mapping doc_id to document dict
            save_cache: Whether to save index to cache
        """
        import time
        from tqdm import tqdm

        start_time = time.time()
        print(f"Building BM25 index for {len(corpus)} documents...")

        # Step 1: Extract and tokenize documents
        print("Step 1/4: Tokenizing documents...")
        self.doc_ids = list(corpus.keys())
        tokenized_docs = []

        for doc_id in tqdm(self.doc_ids, desc="Tokenizing", ncols=80):
            doc = corpus[doc_id]
            text = f"{doc.get('title', '')} {doc.get('abstract', '')}".lower()
            tokens = text.split()
            tokenized_docs.append(tokens)
            self.doc_lens.append(len(tokens))

        self.avgdl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0

        # Step 2: Build vocabulary and document frequencies
        print("Step 2/4: Building vocabulary...")
        term_id = 0
        for doc_idx, tokens in enumerate(tqdm(tokenized_docs, desc="Vocab", ncols=80)):
            unique_terms = set(tokens)
            for term in unique_terms:
                if term not in self.vocab:
                    self.vocab[term] = term_id
                    term_id += 1
                    self.doc_freqs[term] = 0
                self.doc_freqs[term] += 1

        print(f"  Vocabulary size: {len(self.vocab)} unique terms")

        # Step 3: Compute IDF values
        print("Step 3/4: Computing IDF values...")
        N = len(self.doc_ids)
        for term, df in self.doc_freqs.items():
            # IDF formula: log((N - df + 0.5) / (df + 0.5) + 1)
            self.idf[term] = log((N - df + 0.5) / (df + 0.5) + 1.0)

        # Step 4: Build inverted index
        print("Step 4/4: Building inverted index...")
        self.inverted_index = {i: [] for i in range(len(self.vocab))}

        for doc_idx, tokens in enumerate(tqdm(tokenized_docs, desc="Indexing", ncols=80)):
            # Count term frequencies in document
            term_freqs = Counter(tokens)
            for term, freq in term_freqs.items():
                if term in self.vocab:
                    term_id = self.vocab[term]
                    self.inverted_index[term_id].append((doc_idx, freq))

        elapsed = time.time() - start_time
        print(f"✓ BM25 index built in {elapsed:.1f}s ({len(corpus)/elapsed:.0f} docs/s)")

        # Save to cache
        if save_cache and self.cache_dir:
            self.save_index()

    def save_index(self, cache_dir: str = None):
        """Save index to disk."""
        import time

        if cache_dir:
            self.cache_dir = cache_dir

        if not self.cache_dir:
            print("Warning: No cache_dir specified, skipping save")
            return

        os.makedirs(self.cache_dir, exist_ok=True)
        cache_path = Path(self.cache_dir) / "bm25_index.pkl"

        print(f"Saving BM25 index to {cache_path}...")
        start_time = time.time()

        with open(cache_path, 'wb') as f:
            pickle.dump({
                'doc_ids': self.doc_ids,
                'vocab': self.vocab,
                'doc_freqs': self.doc_freqs,
                'doc_lens': self.doc_lens,
                'avgdl': self.avgdl,
                'idf': self.idf,
                'inverted_index': self.inverted_index,
                'k1': self.k1,
                'b': self.b
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

        file_size = cache_path.stat().st_size / (1024 * 1024)  # MB
        elapsed = time.time() - start_time
        print(f"✓ Index saved: {file_size:.1f} MB in {elapsed:.1f}s")

    def load_index(self, cache_dir: str = None) -> bool:
        """Load index from disk."""
        import time

        if cache_dir:
            self.cache_dir = cache_dir

        if not self.cache_dir:
            print("Warning: No cache_dir specified")
            return False

        cache_path = Path(self.cache_dir) / "bm25_index.pkl"

        if not cache_path.exists():
            print(f"Cache not found at {cache_path}")
            return False

        print(f"Loading BM25 index from {cache_path}...")
        start_time = time.time()

        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
            self.doc_ids = data['doc_ids']
            self.vocab = data['vocab']
            self.doc_freqs = data['doc_freqs']
            self.doc_lens = data['doc_lens']
            self.avgdl = data['avgdl']
            self.idf = data['idf']
            self.inverted_index = data['inverted_index']
            self.k1 = data['k1']
            self.b = data['b']

        elapsed = time.time() - start_time
        print(f"✓ Index loaded: {len(self.doc_ids)} documents in {elapsed:.1f}s")
        return True

    def retrieve(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """
        BM25 retrieval using pre-computed statistics.

        Args:
            query: Query string
            k: Number of documents to retrieve

        Returns:
            List of (doc_id, score) tuples, sorted by score descending
        """
        if not self.doc_ids:
            print("ERROR: Index not built. Call build_index() first.")
            return []

        # Tokenize query
        query_tokens = query.lower().split()

        # Initialize scores
        scores = np.zeros(len(self.doc_ids), dtype=np.float32)

        # Score each document (only process docs that contain query terms)
        for term in query_tokens:
            if term not in self.vocab:
                continue

            term_id = self.vocab[term]
            idf_score = self.idf.get(term, 0)

            # Process only documents containing this term (sparse operation)
            for doc_idx, term_freq in self.inverted_index[term_id]:
                doc_len = self.doc_lens[doc_idx]

                # BM25 formula
                # score = IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / avgdl)))
                numerator = term_freq * (self.k1 + 1)
                denominator = term_freq + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
                scores[doc_idx] += idf_score * (numerator / denominator)

        # Fast top-k selection
        k = min(k, len(scores))

        if k < len(scores):
            top_k_idx = np.argpartition(scores, -k)[-k:]
            top_k_idx = top_k_idx[np.argsort(scores[top_k_idx])[::-1]]
        else:
            top_k_idx = np.argsort(scores)[::-1]

        # Filter out zero scores
        results = [(self.doc_ids[idx], float(scores[idx]))
                   for idx in top_k_idx if scores[idx] > 0]

        return results

    def batch_retrieve(self, queries: List[str], k: int = 20) -> List[List[Tuple[int, float]]]:
        """Batch retrieval with progress bar."""
        from tqdm import tqdm

        results = []
        for query in tqdm(queries, desc="BM25 retrieval", ncols=80):
            results.append(self.retrieve(query, k=k))

        return results


if __name__ == "__main__":
    print("BM25 Retriever")
    print("Optimized implementation with inverted index for efficient retrieval")
