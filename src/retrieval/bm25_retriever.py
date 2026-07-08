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

    def __init__(self, cache_dir: str = None, k1: float = 1.5, b: float = 0.75,
                 max_query_terms: int = 64, min_query_idf: float = 1.0,
                 max_postings_per_term: int = 100000):
        """
        Initialize BM25 retriever.

        Args:
            cache_dir: Directory to save/load cached index
            k1: BM25 k1 parameter (term frequency saturation)
            b: BM25 b parameter (length normalization)
            max_query_terms: Maximum high-information query terms to score.
            min_query_idf: Drop very common query terms below this IDF.
            max_postings_per_term: Drop terms whose posting list is too broad.
        """
        self.k1 = k1
        self.b = b
        self.cache_dir = cache_dir
        self.max_query_terms = max_query_terms
        self.min_query_idf = min_query_idf
        self.max_postings_per_term = max_postings_per_term

        # Index data structures
        self.doc_ids = []
        self.vocab = {}  # term -> term_id
        self.doc_freqs = {}  # term -> number of docs containing term
        self.doc_lens = []  # document lengths
        self.avgdl = 0  # average document length
        self.idf = {}  # term -> IDF score (pre-computed)
        self.inverted_index = {}  # term_id -> [(doc_idx, term_freq), ...]
        self.doc_lens_array = None
        self._posting_arrays = {}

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
        self.doc_lens_array = np.asarray(self.doc_lens, dtype=np.float32)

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

        self.doc_lens_array = np.asarray(self.doc_lens, dtype=np.float32)
        self._posting_arrays = {}

        elapsed = time.time() - start_time
        print(f"✓ Index loaded: {len(self.doc_ids)} documents in {elapsed:.1f}s")
        return True

    def _select_query_terms(self, query_tokens: List[str]) -> List[Tuple[int, int, float]]:
        """
        Select high-information query terms for scoring.

        The old implementation iterated over every token in a full abstract or
        introduction. For long scientific text this repeatedly scanned huge
        posting lists for terms such as "the" and "method", turning one query
        into tens or hundreds of millions of Python-loop updates. Standard BM25
        query processing scores unique terms and removes stopword-like terms.
        """
        query_counts = Counter(query_tokens)
        candidates = []

        for term, query_tf in query_counts.items():
            term_id = self.vocab.get(term)
            if term_id is None:
                continue

            idf_score = self.idf.get(term, 0.0)
            if idf_score <= 0:
                continue

            postings_len = len(self.inverted_index[term_id])
            if idf_score < self.min_query_idf:
                continue
            if postings_len > self.max_postings_per_term:
                continue

            query_weight = 1.0 + log(query_tf)
            priority = idf_score * query_weight
            candidates.append((priority, term_id, query_tf, idf_score, postings_len))

        # Fallback for very short or unusual queries: keep the best IDF terms,
        # but still cap the count so one query cannot scan the whole corpus.
        if not candidates:
            for term, query_tf in query_counts.items():
                term_id = self.vocab.get(term)
                if term_id is None:
                    continue
                idf_score = self.idf.get(term, 0.0)
                if idf_score <= 0:
                    continue
                postings_len = len(self.inverted_index[term_id])
                query_weight = 1.0 + log(query_tf)
                priority = idf_score * query_weight
                candidates.append((priority, term_id, query_tf, idf_score, postings_len))

        candidates.sort(key=lambda item: (item[0], item[3], -item[4]), reverse=True)
        selected = candidates[:self.max_query_terms]
        return [(term_id, query_tf, idf_score) for _, term_id, query_tf, idf_score, _ in selected]

    def _get_posting_arrays(self, term_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return cached NumPy arrays for one posting list."""
        cached = self._posting_arrays.get(term_id)
        if cached is not None:
            return cached

        postings = self.inverted_index[term_id]
        if postings:
            doc_indices = np.fromiter((doc_idx for doc_idx, _ in postings), dtype=np.int32)
            term_freqs = np.fromiter((freq for _, freq in postings), dtype=np.float32)
        else:
            doc_indices = np.empty(0, dtype=np.int32)
            term_freqs = np.empty(0, dtype=np.float32)

        cached = (doc_indices, term_freqs)
        self._posting_arrays[term_id] = cached
        return cached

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
        selected_terms = self._select_query_terms(query_tokens)
        if not selected_terms:
            return []

        # Initialize scores
        scores = np.zeros(len(self.doc_ids), dtype=np.float32)

        # Score documents containing selected terms. Posting lists are converted
        # lazily to arrays so repeated queries do not pay Python-loop overhead.
        for term_id, query_tf, idf_score in selected_terms:
            doc_indices, term_freqs = self._get_posting_arrays(term_id)
            if len(doc_indices) == 0:
                continue

            query_weight = 1.0 + log(query_tf)
            numerator = term_freqs * (self.k1 + 1)
            denominator = term_freqs + self.k1 * (
                1 - self.b + self.b * (self.doc_lens_array[doc_indices] / self.avgdl)
            )
            scores[doc_indices] += (idf_score * query_weight) * (numerator / denominator)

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
