"""
Citation-frame alignment for related work generation.

Public metric:
  - citation_frame_alignment: macro frame-count F1 between generated and
    reference citation-function profiles.

The intent classifier can run in two modes:
  - rules: lightweight keyword fallback
  - multicite: a trained MultiCite-based classifier that predicts the 7
    citation-function labels used in the revised paper story
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


INTENT_LABELS = [
    "motivation",
    "background",
    "uses",
    "extends",
    "similarities",
    "differences",
    "future_work",
]


class CitationIntentMetrics:
    def __init__(
        self,
        mode: str = "rules",
        classifier_path: Optional[str] = None,
        context_window: int = 3,
        max_length: int = 512,
        llm_chat=None,
    ):
        if mode not in {"rules", "llm", "multicite"}:
            raise ValueError("mode must be one of 'rules', 'llm', or 'multicite'")
        self.mode = mode
        self.classifier_source = classifier_path
        self.classifier_path = Path(classifier_path).expanduser() if classifier_path else None
        self.classifier_is_local = bool(self.classifier_path and self.classifier_path.exists())
        self.context_window = context_window
        self.max_length = max_length
        self.llm_chat = llm_chat
        self.model = None
        self.tokenizer = None
        self.device = None
        self.labels = list(INTENT_LABELS)
        self.thresholds = None

        if self.mode == "multicite":
            if not self.classifier_source:
                raise FileNotFoundError(
                    "multicite mode requires a local classifier path or Hugging Face model id"
                )
            self._load_multicite_model()

    def compute_intent_similarity(self, generated_text: str, reference_text: str) -> Dict[str, float]:
        gen_counts = self._text_frame_counts(generated_text)
        ref_counts = self._text_frame_counts(reference_text)

        gen_total = len(self._citation_contexts(generated_text))
        ref_total = len(self._citation_contexts(reference_text))

        if gen_total == 0 and ref_total == 0:
            return {"citation_frame_alignment": 1.0}
        if gen_total == 0 or ref_total == 0:
            return {"citation_frame_alignment": 0.0}

        return {"citation_frame_alignment": self._macro_count_f1(gen_counts, ref_counts)}

    def compute_intent_similarity_from_counts(
        self,
        generated_counts: np.ndarray,
        reference_counts: np.ndarray,
        generated_total: int,
        reference_total: int,
    ) -> Dict[str, float]:
        """Compute CFA from precomputed frame counts."""
        if generated_total == 0 and reference_total == 0:
            return {"citation_frame_alignment": 1.0}
        if generated_total == 0 or reference_total == 0:
            return {"citation_frame_alignment": 0.0}
        return {
            "citation_frame_alignment": self._macro_count_f1(
                generated_counts, reference_counts
            )
        }

    def classify_sentence(self, sentence: str) -> str:
        if self.mode == "multicite":
            probs = self._predict_context_probs(sentence)
            return self.labels[int(np.argmax(probs))]
        if self.mode == "llm":
            return self._classify_context_llm(sentence)
        return self._classify_context_rules(sentence)

    def _text_frame_counts(self, text: str) -> np.ndarray:
        contexts = self._citation_contexts(text)
        if not contexts:
            return np.zeros(len(self.labels), dtype=float)

        if self.mode == "multicite":
            predictions = [self._predict_context_labels(context) for context in contexts]
            counts = np.zeros(len(self.labels), dtype=float)
            for pred in predictions:
                counts += pred
        elif self.mode == "llm":
            counts = Counter(self._classify_context_llm(context) for context in contexts)
            counts = np.array([counts.get(label, 0) for label in self.labels], dtype=float)
        else:
            counts = Counter(self._classify_context_rules(context) for context in contexts)
            counts = np.array([counts.get(label, 0) for label in self.labels], dtype=float)

        return counts

    def _citation_contexts(self, text: str, valid_numbers: Optional[set] = None) -> List[str]:
        text = text or ""
        sentences = self._split_sentences(text)
        if not sentences:
            return []

        citation_indices = [
            idx for idx, sentence in enumerate(sentences)
            if self._contains_citation(sentence, valid_numbers=valid_numbers)
        ]
        if not citation_indices:
            return []

        contexts = []
        for idx in citation_indices:
            start = max(0, idx - self.context_window)
            end = min(len(sentences), idx + self.context_window + 1)
            context = " ".join(sentences[start:end]).strip()
            if context:
                contexts.append(context)
        return contexts

    def citation_contexts(self, text: str, valid_numbers: Optional[set] = None) -> List[str]:
        """Public wrapper for batched evaluators."""
        return self._citation_contexts(text, valid_numbers=valid_numbers)

    def _split_sentences(self, text: str) -> List[str]:
        pieces = re.split(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])", text or "")
        return [piece.strip() for piece in pieces if piece.strip()]

    def _contains_citation(self, sentence: str, valid_numbers: Optional[set] = None) -> bool:
        sentence = sentence or ""
        numbered = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", sentence)
        if valid_numbers is not None:
            for group in numbered:
                for item in group.split(","):
                    try:
                        if int(item.strip()) in valid_numbers:
                            return True
                    except ValueError:
                        continue
            return False
        if numbered:
            return True
        author_year_pattern = re.compile(r"\([A-Z][^)]*\d{4}[a-z]?[^)]*\)")
        return bool(author_year_pattern.search(sentence))

    def _mark_citation_focus(self, context: str) -> str:
        """Match MultiCite training inputs by marking the cited span explicitly."""
        if not context:
            return ""
        citation_pattern = re.compile(
            r"(<cite>.*?</cite>)"
            r"|(\[\d+(?:\s*,\s*\d+)*\])"
            r"|(\([A-Z][^)]*\d{4}[a-z]?[^)]*\))"
        )

        def mark(match):
            text = match.group(0)
            if text.startswith("<cite>") and text.endswith("</cite>"):
                return text
            return f"<cite>{text}</cite>"

        return citation_pattern.sub(mark, context)

    def _classify_context_rules(self, context: str) -> str:
        text = (context or "").lower()
        if any(k in text for k in ["however", "contrast", "different from", "unlike", "gap", "limitation", "difference"]):
            return "differences"
        if any(k in text for k in ["build on", "extend", "based on", "follow", "inspired by", "adapt"]):
            return "extends"
        if any(k in text for k in ["use", "used", "uses", "utilize", "employ", "method", "model", "dataset", "tool"]):
            return "uses"
        if any(k in text for k in ["similar", "similarity", "comparable", "compare", "comparison", "same as"]):
            return "similarities"
        if any(k in text for k in ["motivat", "goal", "aim", "purpose"]):
            return "motivation"
        if any(k in text for k in ["future work", "future direction", "future research"]):
            return "future_work"
        return "background"

    def _classify_context_llm(self, context: str) -> str:
        if self.llm_chat is None:
            raise ValueError("llm_chat must be provided when mode='llm'")
        prompt = (
            "Classify the citation function of this citation context into one of: "
            + ", ".join(self.labels)
            + ". Return only JSON: {\"intent\": \"...\"}\n\nContext:\n"
            + context
        )
        response = self.llm_chat.chat(prompt, max_tokens=32, temperature=0.0)
        try:
            parsed = json.loads(response.strip())
            label = parsed.get("intent", "background")
        except Exception:
            match = re.search(r'"intent"\s*:\s*"([^"]+)"', response)
            label = match.group(1) if match else "background"
        return label if label in self.labels else "background"

    def _load_multicite_model(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        source = self._classifier_source_for_transformers()
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source)
        self.model.to(self.device)
        self.model.eval()
        config_labels = getattr(self.model.config, "id2label", None)
        if config_labels:
            ordered = []
            for key in sorted(config_labels.keys(), key=lambda x: int(x)):
                ordered.append(config_labels[key])
            if ordered:
                self.labels = ordered
        self.thresholds = self._load_thresholds()

    def _classifier_source_for_transformers(self) -> str:
        if self.classifier_is_local:
            return str(self.classifier_path)
        return str(self.classifier_source)

    def _load_thresholds(self) -> np.ndarray:
        threshold_path = None
        if self.classifier_is_local:
            candidates = [
                self.classifier_path / "thresholds.json",
                self.classifier_path.parent / "thresholds.json",
            ]
            threshold_path = next((path for path in candidates if path.exists()), None)
        else:
            try:
                from huggingface_hub import hf_hub_download

                threshold_path = Path(
                    hf_hub_download(
                        repo_id=str(self.classifier_source),
                        filename="thresholds.json",
                        repo_type="model",
                    )
                )
            except Exception:
                threshold_path = None
        if threshold_path is None:
            return np.full(len(self.labels), 0.5, dtype=float)
        import json
        with threshold_path.open(encoding="utf-8") as f:
            values = json.load(f)
        return np.asarray([float(values.get(label, 0.5)) for label in self.labels], dtype=float)

    def _predict_context_probs(self, context: str) -> np.ndarray:
        if self.model is None or self.tokenizer is None:
            self._load_multicite_model()

        import torch

        inputs = self.tokenizer(
            self._mark_citation_focus(context),
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

        return np.asarray(probs, dtype=float)

    def _predict_context_labels(self, context: str) -> np.ndarray:
        probs = self._predict_context_probs(context)
        thresholds = self.thresholds
        if thresholds is None or len(thresholds) != len(probs):
            thresholds = np.full(len(probs), 0.5, dtype=float)
        labels = (probs >= thresholds).astype(float)
        if labels.sum() == 0:
            labels[int(np.argmax(probs))] = 1.0
        return labels

    def predict_context_labels_batch(self, contexts: List[str], batch_size: int = 32) -> np.ndarray:
        """Predict MultiCite label indicators for many citation contexts."""
        if not contexts:
            return np.zeros((0, len(self.labels)), dtype=float)
        if self.mode != "multicite":
            rows = []
            for context in contexts:
                label = self.classify_sentence(context)
                rows.append([1.0 if item == label else 0.0 for item in self.labels])
            return np.asarray(rows, dtype=float)

        if self.model is None or self.tokenizer is None:
            self._load_multicite_model()

        import torch

        rows = []
        batch_size = max(1, int(batch_size))
        for start in range(0, len(contexts), batch_size):
            batch = contexts[start:start + batch_size]
            inputs = self.tokenizer(
                [self._mark_citation_focus(context) for context in batch],
                max_length=self.max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.sigmoid(logits).detach().cpu().numpy()

            thresholds = self.thresholds
            if thresholds is None or len(thresholds) != probs.shape[1]:
                thresholds = np.full(probs.shape[1], 0.5, dtype=float)
            labels = (probs >= thresholds).astype(float)
            empty = labels.sum(axis=1) == 0
            if np.any(empty):
                labels[empty, np.argmax(probs[empty], axis=1)] = 1.0
            rows.append(labels)

        return np.vstack(rows)

    def _macro_count_f1(self, generated: np.ndarray, reference: np.ndarray) -> float:
        generated = np.asarray(generated, dtype=float)
        reference = np.asarray(reference, dtype=float)

        active = (generated + reference) > 0
        if not np.any(active):
            return 1.0

        per_label = []
        for gen_count, ref_count in zip(generated[active], reference[active]):
            if gen_count == 0 and ref_count == 0:
                per_label.append(1.0)
                continue
            overlap = min(gen_count, ref_count)
            precision = overlap / gen_count if gen_count > 0 else 0.0
            recall = overlap / ref_count if ref_count > 0 else 0.0
            if precision + recall == 0:
                per_label.append(0.0)
            else:
                per_label.append(2 * precision * recall / (precision + recall))
        return float(np.clip(np.mean(per_label), 0.0, 1.0))
