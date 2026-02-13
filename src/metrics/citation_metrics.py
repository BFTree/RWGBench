import re
import numpy as np
from typing import List, Dict
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline, AutoTokenizer, AutoModel
import torch


class CitationMetrics:

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.nli_model = None
        self.embedder = None

    def _load_nli_model(self):
        if self.nli_model is None:
            print("Loading NLI model (DeBERTa-large-MNLI)...")
            self.nli_model = pipeline(
                "text-classification",
                model="microsoft/deberta-large-mnli",
                device=0 if self.device == "cuda" else -1
            )

    def _load_embedder(self):
        if self.embedder is None:
            print("Loading SciBERT embedder...")
            self.tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
            self.embedder = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")
            self.embedder.to(self.device)
            self.embedder.eval()

    def compute_citation_f1(self, generated_citations: List[int],
                            gt_citations: List[int]) -> Dict[str, float]:
        gen_set = set(generated_citations)
        gt_set = set(gt_citations)

        precision = len(gen_set & gt_set) / len(gen_set) if gen_set else 0.0
        recall = len(gen_set & gt_set) / len(gt_set) if gt_set else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

        return {
            'citation_precision': precision,
            'citation_recall': recall,
            'citation_f1': f1
        }

    def compute_citation_density(self, text: str, num_citations: int) -> Dict[str, float]:
        """CD: citations per 100 words, normalized to [0, 1]."""
        word_count = len(text.split())
        if word_count == 0:
            return {'cd': 0.0}

        density_raw = (num_citations / word_count) * 100

        if 3.0 <= density_raw <= 6.0:
            score = 1.0
        elif 2.0 <= density_raw < 3.0 or 6.0 < density_raw <= 8.0:
            score = 0.8
        elif 1.0 <= density_raw < 2.0 or 8.0 < density_raw <= 10.0:
            score = 0.6
        else:
            score = max(0.0, 0.6 - abs(density_raw - 5.0) * 0.05)

        return {'cd': score}

    def compute_unique_citation_ratio(self, text: str) -> Dict[str, float]:
        """CDB: ratio of uniquely cited papers (penalizes excessive repetition)."""
        pattern = r'\[(\d+(?:\s*,\s*\d+)*)\]'
        matches = re.findall(pattern, text)

        all_citations = []
        for match in matches:
            for num_str in match.split(','):
                all_citations.append(num_str.strip())

        if not all_citations:
            return {'cdb': 1.0}

        from collections import Counter
        citation_counts = Counter(all_citations)
        unique_ratio = len(citation_counts) / len(all_citations)

        if max(citation_counts.values()) > 3:
            unique_ratio *= 0.8

        return {'cdb': unique_ratio}

    def compute_citation_appropriateness(self, generated_text: str,
                                         cited_papers: List[Dict],
                                         paper_abstract: str = None) -> Dict[str, float]:
        """Compute CSC (NLI-based) and TRT (embedding-based) scores."""
        if not cited_papers:
            return {'csc': 0.0, 'trt': 0.0}

        sentences = self._split_sentences(generated_text)
        citation_contexts = []

        for sentence in sentences:
            for cite_num in re.findall(r'\[(\d+)\]', sentence):
                idx = int(cite_num) - 1
                if 0 <= idx < len(cited_papers):
                    citation_contexts.append({
                        'citation_num': int(cite_num),
                        'sentence': sentence,
                        'cited_paper': cited_papers[idx]
                    })

        if not citation_contexts:
            return {'csc': 0.0, 'trt': 0.0}

        csc = self._compute_csc(citation_contexts)
        trt = self._compute_trt(cited_papers, paper_abstract)

        return {'csc': csc, 'trt': trt}

    def _compute_csc(self, citation_contexts: List[Dict]) -> float:
        """CSC: NLI-based claim-support consistency."""
        self._load_nli_model()

        scores = []
        for ctx in citation_contexts[:20]:
            paper = ctx['cited_paper']
            premise = f"{paper.get('title', '')}. {paper.get('abstract', '')}"[:450]
            hypothesis = re.sub(r'\[\d+\]', '', ctx['sentence']).strip()[:200]

            try:
                result = self.nli_model(
                    f"{premise}</s></s>{hypothesis}",
                    truncation=True,
                    max_length=512
                )[0]
                label = result['label'].upper()
                if 'ENTAIL' in label:
                    scores.append(1.0)
                elif 'NEUTRAL' in label:
                    scores.append(0.5)
                else:
                    scores.append(0.0)
            except Exception as e:
                print(f"  Warning: NLI failed for citation [{ctx['citation_num']}]: {str(e)[:50]}")
                scores.append(0.5)

        return float(np.mean(scores)) if scores else 0.5

    def _compute_trt(self, cited_papers: List[Dict], paper_abstract: str = None) -> float:
        """TRT: topical relevance of cited papers to the target paper."""
        if not paper_abstract:
            return 0.5

        self._load_embedder()

        try:
            target_emb = self._embed_texts([paper_abstract[:500]])[0]
            cited_texts = [
                f"{p.get('title', '')}. {p.get('abstract', '')[:300]}"
                for p in cited_papers[:20]
            ]
            if not cited_texts:
                return 0.5

            cited_embs = self._embed_texts(cited_texts)
            sims = cosine_similarity([target_emb], cited_embs)[0]
            return float(np.mean(sims))

        except Exception as e:
            print(f"  Warning: TRT computation failed: {str(e)[:50]}")
            return 0.5

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    max_length=512,
                    truncation=True,
                    padding=True
                ).to(self.device)
                outputs = self.embedder(**inputs)
                embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(embedding[0])
        return np.array(embeddings)

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
