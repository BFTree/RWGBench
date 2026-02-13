"""
Retrieval systems for related work generation.

Provides BM25 and dense retrieval implementations.
"""

from .bm25_retriever import BM25Retriever
from .dense_retriever import DenseRetriever

__all__ = ['BM25Retriever', 'DenseRetriever']
