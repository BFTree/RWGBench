"""
Text-based evaluation metrics for related work generation.

Includes standard metrics:
- ROUGE-L: Longest common subsequence similarity
- BERTScore: Semantic similarity using contextual embeddings

References:
- ROUGE: Lin "ROUGE: A Package for Automatic Evaluation of Summaries" (ACL 2004)
- BERTScore: Zhang et al. "BERTScore: Evaluating Text Generation with BERT" (ICLR 2020)
"""

from typing import Dict
from rouge_score import rouge_scorer
from bert_score import BERTScorer
from transformers import AutoTokenizer
import torch


class TextMetrics:
    """Compute text-based similarity metrics."""

    def __init__(self, bertscore_model: str = "allenai/scibert_scivocab_uncased"):
        """Initialize text metrics."""
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        self.bertscore_model = bertscore_model
        self._tokenizer = None
        self._bert_scorer = None

    def _get_tokenizer(self):
        """Lazy load tokenizer for truncation."""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.bertscore_model)
        return self._tokenizer

    def _get_bert_scorer(self):
        """Lazy load and reuse the BERTScore model."""
        if self._bert_scorer is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._bert_scorer = BERTScorer(
                model_type=self.bertscore_model,
                num_layers=9,
                rescale_with_baseline=False,
                device=device,
            )
        return self._bert_scorer

    def _truncate_text(self, text: str, max_tokens: int = 510) -> str:
        """Truncate text to max_tokens using tokenizer."""
        tokenizer = self._get_tokenizer()
        tokens = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=max_tokens)
        return tokenizer.decode(tokens, skip_special_tokens=True)

    def compute_rouge(self, generated_text: str, reference_text: str) -> Dict[str, float]:
        """
        Compute ROUGE-L scores.

        Based on Lin (ACL 2004) - measures longest common subsequence.

        Args:
            generated_text: Generated related work text
            reference_text: Ground truth related work text

        Returns:
            Dictionary with rouge-L precision, recall, and F1
        """
        scores = self.rouge_scorer.score(reference_text, generated_text)

        return {
            'rouge_l_precision': scores['rougeL'].precision,
            'rouge_l_recall': scores['rougeL'].recall,
            'rouge_l_f1': scores['rougeL'].fmeasure
        }

    def compute_bertscore(self, generated_text: str, reference_text: str) -> Dict[str, float]:
        """
        Compute BERTScore using SciBERT.

        Based on Zhang et al. (ICLR 2020) - measures semantic similarity
        using contextual embeddings.

        Args:
            generated_text: Generated related work text
            reference_text: Ground truth related work text

        Returns:
            Dictionary with BERTScore precision, recall, and F1
        """
        # Truncate texts to fit model's max length (512 tokens, minus special tokens)
        generated_text = self._truncate_text(generated_text)
        reference_text = self._truncate_text(reference_text)

        P, R, F1 = self._get_bert_scorer().score([generated_text], [reference_text])

        return {
            'bertscore_precision': float(P[0]),
            'bertscore_recall': float(R[0]),
            'bertscore_f1': float(F1[0])
        }

    def compute_all_text_metrics(self, generated_text: str,
                                 reference_text: str) -> Dict[str, float]:
        """
        Compute all text metrics at once.

        Args:
            generated_text: Generated related work text
            reference_text: Ground truth related work text

        Returns:
            Dictionary with all text metric scores
        """
        results = {}

        # ROUGE
        rouge_scores = self.compute_rouge(generated_text, reference_text)
        results.update(rouge_scores)

        # BERTScore
        bert_scores = self.compute_bertscore(generated_text, reference_text)
        results.update(bert_scores)

        return results


def main():
    """Example usage of text metrics."""
    metrics = TextMetrics()

    # Example texts
    generated = "Recent work on transformer models has shown improvements. " \
                "BERT and GPT have achieved state-of-the-art results."

    reference = "Recent research on transformer architectures demonstrates significant gains. " \
                "Models like BERT and GPT achieve state-of-the-art performance."

    # Compute metrics
    scores = metrics.compute_all_text_metrics(generated, reference)

    print("Text Metrics:")
    for metric, value in scores.items():
        print(f"  {metric}: {value:.4f}")


if __name__ == "__main__":
    main()
