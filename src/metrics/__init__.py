"""
Evaluation metrics for related work generation benchmark.

This module provides citation-centric evaluation metrics including:
- Citation metrics: precision, recall, F1, soft recall, and support
- Text metrics: ROUGE-L, BERTScore, and optional LLM writing quality
- Structure metrics: positioning-structure alignment
- Citation-frame metrics: citation-function profile alignment
"""

from .citation_metrics import CitationMetrics
from .text_metrics import TextMetrics
from .structure_metrics import StructureMetrics
from .citation_intent_metrics import CitationIntentMetrics

__all__ = [
    'CitationMetrics',
    'TextMetrics',
    'StructureMetrics',
    'CitationIntentMetrics',
]
