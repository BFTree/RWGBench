"""
Positioning structure metrics for related work generation.

The public score is kept as ``rwss`` for compatibility with the existing
pipeline. The implementation now measures ordered content-block alignment
rather than keyword counts. This follows the content-model view of discourse
organization: a coherent scientific section should cover comparable content
states and move through them in a similar order. In RWG, these content states
correspond to prior-work topics and positioning steps.
"""

import re
from typing import Dict, List

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .citation_metrics import CitationMetrics
except ImportError:
    from citation_metrics import CitationMetrics


class StructureMetrics:
    """Compute ordered content-structure alignment for related work."""

    def __init__(
        self,
        citation_metrics: CitationMetrics = None,
        max_units: int = 10,
        min_unit_words: int = 20,
    ):
        self.citation_metrics = citation_metrics or CitationMetrics()
        self.max_units = max_units
        self.min_unit_words = min_unit_words

    def compute_rwss(self, generated_text: str, reference_text: str) -> float:
        """
        Compute Positioning Structure Score in [0, 1].

        We segment generated and reference related work sections into ordered
        content blocks, embed each block with SciBERT, and compute a soft
        longest-common-subsequence F-score. The score rewards semantically
        matching reference blocks that appear in the same order, while the
        F-score denominator penalizes missing or extra blocks.
        """
        gen_units = self._split_content_units(generated_text)
        ref_units = self._split_content_units(reference_text)

        if not gen_units and not ref_units:
            return 1.0
        if not gen_units or not ref_units:
            return 0.0

        self.citation_metrics._load_embedder()
        embeddings = self.citation_metrics._embed_texts(
            [unit[:512] for unit in gen_units + ref_units]
        )
        gen_embeddings = embeddings[: len(gen_units)]
        ref_embeddings = embeddings[len(gen_units):]
        similarity = cosine_similarity(ref_embeddings, gen_embeddings)

        return self._soft_lcs_fscore(self._positive_similarity(similarity))

    def compute_rwss_from_embeddings(
        self,
        gen_embeddings: np.ndarray,
        ref_embeddings: np.ndarray,
    ) -> float:
        """Compute RWSS from precomputed ordered block embeddings."""
        if len(gen_embeddings) == 0 and len(ref_embeddings) == 0:
            return 1.0
        if len(gen_embeddings) == 0 or len(ref_embeddings) == 0:
            return 0.0

        similarity = cosine_similarity(ref_embeddings, gen_embeddings)
        return self._soft_lcs_fscore(self._positive_similarity(similarity))

    def analyze_structure(self, text: str) -> Dict:
        units = self._split_content_units(text)
        return {
            "total_units": len(units),
            "total_sentences": len(self._split_sentences(text)),
            "avg_unit_length": float(np.mean([len(unit.split()) for unit in units])) if units else 0.0,
        }

    def _split_content_units(self, text: str) -> List[str]:
        text = re.sub(r"#+\s*", "\n", text or "")
        paragraphs = [
            self._normalize_space(piece)
            for piece in re.split(r"\n\s*\n+", text)
            if len(piece.split()) >= self.min_unit_words
        ]

        if len(paragraphs) < 3:
            sentences = [
                sentence for sentence in self._split_sentences(text)
                if len(sentence.split()) >= 6
            ]
            paragraphs = []
            for start in range(0, len(sentences), 2):
                chunk = self._normalize_space(" ".join(sentences[start:start + 2]))
                if len(chunk.split()) >= self.min_unit_words:
                    paragraphs.append(chunk)

        if not paragraphs:
            cleaned = self._normalize_space(text)
            return [cleaned] if cleaned else []

        if len(paragraphs) <= self.max_units:
            return paragraphs

        bins = np.array_split(np.arange(len(paragraphs)), self.max_units)
        merged = []
        for bin_indices in bins:
            if len(bin_indices):
                merged.append(" ".join(paragraphs[idx] for idx in bin_indices))
        return merged

    def _positive_similarity(self, similarity: np.ndarray) -> np.ndarray:
        return np.clip(similarity, 0.0, 1.0)

    def _soft_lcs(self, similarity: np.ndarray) -> float:
        rows, cols = similarity.shape
        dp = np.zeros((rows + 1, cols + 1), dtype=float)
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                dp[i, j] = max(
                    dp[i - 1, j],
                    dp[i, j - 1],
                    dp[i - 1, j - 1] + similarity[i - 1, j - 1],
                )
        return float(dp[rows, cols])

    def _soft_lcs_fscore(self, similarity: np.ndarray) -> float:
        """ROUGE-L-style F-score over ordered semantic block matches."""
        rows, cols = similarity.shape
        if rows == 0 and cols == 0:
            return 1.0
        if rows == 0 or cols == 0:
            return 0.0

        lcs_score = self._soft_lcs(similarity)
        score = 2.0 * lcs_score / (rows + cols)
        return float(np.clip(score, 0.0, 1.0))

    def _split_sentences(self, text: str) -> List[str]:
        pieces = re.split(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])", text or "")
        return [self._normalize_space(piece) for piece in pieces if piece.strip()]

    def _normalize_space(self, text: str) -> str:
        return re.sub(r"\s+", " ", text or "").strip()


def main():
    metrics = StructureMetrics()
    generated = (
        "Prior work introduced neural retrieval models. These methods retrieve "
        "documents for downstream generation. However, they often ignore how "
        "citations are organized in related work sections. Our benchmark "
        "therefore evaluates citation selection, placement, and framing."
    )
    reference = (
        "Neural retrieval has been widely used for grounded text generation. "
        "Existing related work systems mainly focus on retrieving relevant "
        "papers. They provide limited evaluation of citation organization and "
        "scholarly positioning. We address this gap with a citation-centered "
        "benchmark."
    )
    print(f"RWSS: {metrics.compute_rwss(generated, reference):.4f}")
    print(metrics.analyze_structure(generated))


if __name__ == "__main__":
    main()
