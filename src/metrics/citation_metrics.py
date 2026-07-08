"""
Citation-based evaluation metrics for related work generation.

Includes novel metrics:
- CAS (Citation Appropriateness Score): NLI-based verification (inspired by fact-checking)
- CDC (Citation Diversity and Coverage): Cluster-based diversity (inspired by diversity metrics)
- CCP (Contextual Citation Placement): Context similarity (inspired by citation context analysis)

References:
- NLI for fact verification: Thorne et al. "FEVER: a large-scale dataset for Fact Extraction and VERification" (NAACL 2018)
- Diversity metrics: Clarke et al. "Novelty and diversity in information retrieval evaluation" (SIGIR 2008)
- Citation context: Cohan et al. "Structural Scaffolds for Citation Intent Classification in Scientific Publications" (NAACL 2019)
"""

import re
import numpy as np
from typing import List, Dict, Tuple
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import hmean
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
import torch


class CitationMetrics:
    """Compute citation-based metrics for related work generation."""

    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        nli_model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        nli_batch_size: int = None,
        nli_max_length: int = 512,
    ):
        """
        Initialize citation metrics with required models.

        Args:
            device: Device to run models on ('cuda' or 'cpu')
        """
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.nli_model_name = nli_model_name
        self.nli_batch_size = nli_batch_size or (16 if self.device.type == "cuda" else 8)
        self.nli_max_length = nli_max_length
        self.nli_model = None  # Lazy load
        self.nli_tokenizer = None  # Lazy load
        self.nli_label_indices = None
        self.embedder = None  # Lazy load

    def _load_nli_model(self):
        """Load NLI model for Citation Appropriateness Score."""
        if self.nli_model is None:
            print(f"Loading NLI model ({self.nli_model_name})...")
            torch_dtype = torch.float16 if self.device.type == "cuda" else None
            self.nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
            self.nli_model = AutoModelForSequenceClassification.from_pretrained(
                self.nli_model_name,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
            )
            self.nli_model.to(self.device)
            self.nli_model.eval()
            self.nli_label_indices = self._infer_nli_label_indices()

    def _infer_nli_label_indices(self) -> Dict[str, int]:
        """Infer entailment/neutral/contradiction label positions from model config."""
        if self.nli_model is not None:
            config = getattr(self.nli_model, "config", None)
            id2label = getattr(config, "id2label", None) or {}
            mapping = {}
            for idx, label in sorted(id2label.items(), key=lambda item: int(item[0])):
                label_text = str(label).lower()
                if "entail" in label_text:
                    mapping["ENTAILMENT"] = int(idx)
                elif "neutral" in label_text:
                    mapping["NEUTRAL"] = int(idx)
                elif "contrad" in label_text:
                    mapping["CONTRADICTION"] = int(idx)
            if len(mapping) == 3:
                return mapping

        # Fallback order for DeBERTa NLI checkpoints used in this project.
        return {"ENTAILMENT": 0, "NEUTRAL": 1, "CONTRADICTION": 2}

    def _score_nli_probabilities(self, premise_hypothesis_pairs: List[Tuple[str, str]]) -> np.ndarray:
        """Batch NLI scoring and return full label probabilities."""
        self._load_nli_model()
        if not premise_hypothesis_pairs:
            return np.zeros((0, 3), dtype=float)

        all_probs = []
        batch_size = max(1, int(self.nli_batch_size))

        for start in range(0, len(premise_hypothesis_pairs), batch_size):
            batch = premise_hypothesis_pairs[start:start + batch_size]
            premises = [item[0] for item in batch]
            hypotheses = [item[1] for item in batch]
            encoded = self.nli_tokenizer(
                premises,
                hypotheses,
                truncation=True,
                max_length=self.nli_max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                logits = self.nli_model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

            all_probs.append(probs)

        return np.concatenate(all_probs, axis=0)

    def _score_nli_pairs(self, premise_hypothesis_pairs: List[Tuple[str, str]]) -> np.ndarray:
        """Batch NLI scoring with the project-wide entailment + neutral convention."""
        probs = self._score_nli_probabilities(premise_hypothesis_pairs)
        if probs.size == 0:
            return np.zeros(0, dtype=float)

        entail_idx = self.nli_label_indices["ENTAILMENT"]
        neutral_idx = self.nli_label_indices["NEUTRAL"]
        return np.asarray(
            [
                float(np.clip(prob[entail_idx] + 0.5 * prob[neutral_idx], 0.0, 1.0))
                for prob in probs
            ],
            dtype=float,
        )

    def _score_nli_entailment_pairs(self, premise_hypothesis_pairs: List[Tuple[str, str]]) -> np.ndarray:
        """Batch NLI scoring and return entailment probabilities only."""
        probs = self._score_nli_probabilities(premise_hypothesis_pairs)
        if probs.size == 0:
            return np.zeros(0, dtype=float)
        entail_idx = self.nli_label_indices["ENTAILMENT"]
        return probs[:, entail_idx].astype(float)

    def _load_embedder(self):
        """Load SciBERT embedder for semantic similarity."""
        if self.embedder is None:
            print("Loading SciBERT embedder...")
            self.tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
            self.embedder = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")
            self.embedder.to(self.device)
            self.embedder.eval()

    def compute_citation_f1(self, generated_citations: List[int],
                           gt_citations: List[int]) -> Dict[str, float]:
        """
        Compute standard citation precision, recall, and F1.

        Args:
            generated_citations: List of citation IDs in generated text
            gt_citations: List of citation IDs in ground truth

        Returns:
            Dictionary with precision, recall, and f1 scores
        """
        gen_set = set(generated_citations)
        gt_set = set(gt_citations)

        if len(gen_set) == 0:
            precision = 0.0
        else:
            precision = len(gen_set & gt_set) / len(gen_set)

        if len(gt_set) == 0:
            recall = 0.0
        else:
            recall = len(gen_set & gt_set) / len(gt_set)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return {
            'citation_precision': precision,
            'citation_recall': recall,
            'citation_f1': f1
        }

    def compute_soft_citation_overlap(self, generated_citations: List[int],
                                      gt_citations: List[int],
                                      corpus: Dict[int, Dict]) -> Dict[str, float]:
        """
        Compute soft citation precision/recall using NLI-based topic matching.

        Hard citation recall treats the reference citation set as the only valid
        answer. Soft recall gives partial credit when a generated citation is
        topically entailed by or compatible with a reference citation. This is
        useful because related-work sections can have multiple defensible
        citation choices.

        Args:
            generated_citations: List of generated corpus doc_ids.
            gt_citations: List of reference corpus doc_ids.
            corpus: Corpus dictionary mapping doc_id to paper metadata.

        Returns:
            Dictionary with soft precision, recall, and F1 in [0, 1]. Pairwise
            NLI scores are computed as P(entailment) + 0.5 * P(neutral).
        """
        gen_ids = list(dict.fromkeys(generated_citations))
        gt_ids = list(dict.fromkeys(gt_citations))

        if not gen_ids or not gt_ids or not corpus:
            return {
                'soft_citation_precision': 0.0,
                'soft_citation_recall': 0.0,
                'soft_citation_f1': 0.0
            }

        gen_pairs = [(cid, corpus[cid]) for cid in gen_ids if cid in corpus]
        gt_pairs = [(cid, corpus[cid]) for cid in gt_ids if cid in corpus]

        if not gen_pairs or not gt_pairs:
            return {
                'soft_citation_precision': 0.0,
                'soft_citation_recall': 0.0,
                'soft_citation_f1': 0.0
            }

        try:
            similarities = np.zeros((len(gt_pairs), len(gen_pairs)), dtype=float)
            nli_pairs = []
            nli_positions = []
            for ref_idx, (ref_id, _) in enumerate(gt_pairs):
                for gen_idx, (gen_id, _) in enumerate(gen_pairs):
                    if ref_id == gen_id:
                        similarities[ref_idx, gen_idx] = 1.0
                    else:
                        ref_paper = gt_pairs[ref_idx][1]
                        gen_paper = gen_pairs[gen_idx][1]
                        ref_text = f"{ref_paper.get('title', '')}. {ref_paper.get('abstract', '')}"
                        gen_text = f"{gen_paper.get('title', '')}. {gen_paper.get('abstract', '')}"
                        nli_pairs.append((
                            self._paper_topic_premise(gen_text),
                            self._paper_topic_hypothesis(ref_text),
                        ))
                        nli_positions.append((ref_idx, gen_idx))

            if nli_pairs:
                nli_scores = self._score_nli_pairs(nli_pairs)
                for (ref_idx, gen_idx), score in zip(nli_positions, nli_scores):
                    similarities[ref_idx, gen_idx] = float(score)

            soft_recall = float(np.mean(similarities.max(axis=1)))
            soft_precision = float(np.mean(similarities.max(axis=0)))

            if soft_precision + soft_recall == 0:
                soft_f1 = 0.0
            else:
                soft_f1 = 2 * soft_precision * soft_recall / (soft_precision + soft_recall)

            return {
                'soft_citation_precision': soft_precision,
                'soft_citation_recall': soft_recall,
                'soft_citation_f1': soft_f1
            }
        except Exception as e:
            print(f"  Warning: soft citation overlap failed: {str(e)[:80]}")
            return {
                'soft_citation_precision': 0.0,
                'soft_citation_recall': 0.0,
                'soft_citation_f1': 0.0
            }

    def _compute_nli_topic_similarity_matrix(self, reference_texts: List[str],
                                             generated_texts: List[str]) -> np.ndarray:
        """
        Compute pairwise NLI compatibility between reference and generated papers.

        Rows are reference citations and columns are generated citations. For
        recall, each reference citation receives credit from the generated
        citation that best entails or is neutral with respect to its topic.
        """
        if not reference_texts or not generated_texts:
            return np.zeros((len(reference_texts), len(generated_texts)), dtype=float)

        pairs = []
        for ref_text in reference_texts:
            hypothesis = self._paper_topic_hypothesis(ref_text)
            for gen_text in generated_texts:
                premise = self._paper_topic_premise(gen_text)
                pairs.append((premise, hypothesis))

        scores = self._score_nli_pairs(pairs)
        return scores.reshape(len(reference_texts), len(generated_texts))

    def _nli_topic_score(self, premise: str, hypothesis: str) -> float:
        try:
            return float(self._score_nli_pairs([(premise, hypothesis)])[0])
        except Exception as e:
            print(f"  Warning: NLI topic match failed: {str(e)[:80]}")
            return 0.5

    def _paper_topic_premise(self, text: str) -> str:
        return (text or "")[:1200]

    def _paper_topic_hypothesis(self, text: str) -> str:
        return (text or "")[:512]

    def compute_cas(self, generated_text: str, cited_papers: List[Dict],
                    citation_contexts: List[Dict]) -> float:
        """
        Compute Citation Appropriateness Score (CAS) using NLI.

        Verifies if citation statements are actually supported by cited papers.
        Based on NLI models for fact verification (Thorne et al., NAACL 2018).

        Args:
            generated_text: Generated related work text
            cited_papers: List of cited paper dicts from corpus (title, abstract)
            citation_contexts: List of dicts with 'citation_marker', 'sentence'

        Returns:
            CAS score in [0, 1], where 1.0 means all citations are appropriate
        """
        self._load_nli_model()

        if len(citation_contexts) == 0:
            return 0.0

        pairs = []
        for i, context in enumerate(citation_contexts[:20]):
            if i >= len(cited_papers):
                break
            claim = context['sentence'][:512]
            cited_paper = cited_papers[i]
            premise = f"{cited_paper.get('title', '')} {cited_paper.get('abstract', '')}"[:512]
            pairs.append((premise, claim))

        scores = self._score_nli_pairs(pairs)
        return float(np.mean(scores)) if len(scores) else 0.0

    def compute_cdc(self, generated_citations: List[int], gt_citations: List[int],
                    corpus: Dict[int, Dict], n_clusters: int = 4) -> float:
        """
        Compute Citation Diversity and Coverage (CDC) score.

        Clusters GT citations into research themes and measures coverage per cluster.
        Based on diversity metrics from IR (Clarke et al., SIGIR 2008).

        Args:
            generated_citations: List of citation IDs in generated text
            gt_citations: List of citation IDs in ground truth
            corpus: Corpus dictionary mapping doc_id to document
            n_clusters: Number of research themes to identify

        Returns:
            CDC score (harmonic mean of cluster coverages)
        """
        if len(gt_citations) == 0:
            return 0.0

        if len(gt_citations) < n_clusters:
            n_clusters = len(gt_citations)

        self._load_embedder()

        # Get embeddings for GT cited papers
        gt_papers = [corpus.get(cid, {}) for cid in gt_citations]
        gt_texts = [f"{p.get('title', '')} {p.get('abstract', '')}" for p in gt_papers]

        # Embed
        gt_embeddings = self._embed_texts(gt_texts)

        # Cluster into research themes
        if n_clusters > 1:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            clusters = kmeans.fit_predict(gt_embeddings)
        else:
            clusters = np.zeros(len(gt_citations))

        # Compute coverage per cluster
        coverages = []
        gen_set = set(generated_citations)

        for cluster_id in range(n_clusters):
            cluster_citations = [gt_citations[i] for i in range(len(gt_citations))
                               if clusters[i] == cluster_id]

            if len(cluster_citations) > 0:
                coverage = len(gen_set & set(cluster_citations)) / len(cluster_citations)
                coverages.append(coverage)

        # Harmonic mean (penalizes missing clusters)
        if len(coverages) == 0 or min(coverages) == 0:
            return 0.0

        return hmean(coverages)

    def compute_ccp(self, generated_text: str, gt_text: str,
                    matching_citations: List[int]) -> float:
        """
        Compute Contextual Citation Placement (CCP) score.

        Measures if citations appear in semantically similar contexts.
        Based on citation context analysis (Cohan et al., NAACL 2019).

        Args:
            generated_text: Generated related work text
            gt_text: Ground truth related work text
            matching_citations: List of citation IDs that appear in both

        Returns:
            CCP score (average context similarity for matching citations)
        """
        if len(matching_citations) == 0:
            return 0.0

        self._load_embedder()

        # Extract contexts for matching citations (simplified version)
        # In practice, you'd extract ±2 sentences around each citation marker
        # For now, we'll use sentence-level similarity

        gen_sentences = self._split_sentences(generated_text)
        gt_sentences = self._split_sentences(gt_text)

        # Embed sentences
        gen_embeddings = self._embed_texts(gen_sentences)
        gt_embeddings = self._embed_texts(gt_sentences)

        # Compute average max similarity (each gen sentence to closest GT sentence)
        if len(gen_embeddings) == 0 or len(gt_embeddings) == 0:
            return 0.0

        similarities = cosine_similarity(gen_embeddings, gt_embeddings)
        max_sims = similarities.max(axis=1)

        return float(np.mean(max_sims))

    def _embed_texts(self, texts: List[str], batch_size: int = None) -> np.ndarray:
        """
        Embed texts using SciBERT.

        Args:
            texts: List of text strings

        Returns:
            Numpy array of embeddings (n_texts, embedding_dim)
        """
        embeddings = []
        batch_size = batch_size or (32 if self.device.type == "cuda" else 8)

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    max_length=512,
                    truncation=True,
                    padding=True
                ).to(self.device)

                outputs = self.embedder(**inputs)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.extend(batch_embeddings)

        return np.array(embeddings)

    def _split_sentences(self, text: str) -> List[str]:
        """Simple sentence splitter."""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def compute_citation_density(self, text: str, num_citations: int) -> Dict[str, float]:
        """
        Compute citation density metrics.

        Measures citations per 100 words. Reasonable density: 3-6 citations per 100 words.

        Args:
            text: Generated related work text
            num_citations: Number of unique citations

        Returns:
            Dict with density_score (0-1) and raw density value
        """
        words = text.split()
        word_count = len(words)

        if word_count == 0:
            return {'citation_density': 0.0, 'density_raw': 0.0}

        # Citations per 100 words
        density_raw = (num_citations / word_count) * 100

        # Normalized score: 1.0 for optimal range (3-6 per 100 words)
        if 3.0 <= density_raw <= 6.0:
            density_score = 1.0
        elif 2.0 <= density_raw < 3.0 or 6.0 < density_raw <= 8.0:
            density_score = 0.8
        elif 1.0 <= density_raw < 2.0 or 8.0 < density_raw <= 10.0:
            density_score = 0.6
        else:
            density_score = max(0.0, 0.6 - abs(density_raw - 5.0) * 0.05)

        return {
            'citation_density': density_score,
            'density_raw': density_raw
        }

    def compute_unique_citation_ratio(self, text: str) -> Dict[str, float]:
        """
        Compute unique vs repeated citation ratio.

        Supports both [1] and [2,34,23] formats.

        High ratio = good (each paper cited 1-2 times)
        Low ratio = bad (excessive repetition)

        Args:
            text: Generated related work text

        Returns:
            Dict with unique_ratio and repetition stats
        """
        import re
        from collections import Counter

        # Extract all citations (supports [1], [2,34,23], [1, 2, 3], etc.)
        pattern = r'\[(\d+(?:\s*,\s*\d+)*)\]'
        matches = re.findall(pattern, text)

        # Parse all citation numbers
        all_citations = []
        for match in matches:
            nums = match.split(',')
            for num_str in nums:
                all_citations.append(num_str.strip())

        if not all_citations:
            return {'unique_citation_ratio': 1.0, 'max_repetition': 0}

        citation_counts = Counter(all_citations)
        unique_ratio = len(citation_counts) / len(all_citations)
        max_repetition = max(citation_counts.values())

        # Penalize excessive repetition (>3 times)
        if max_repetition > 3:
            unique_ratio *= 0.8

        return {
            'unique_citation_ratio': unique_ratio,
            'max_repetition': max_repetition
        }

    def compute_citation_appropriateness(self, generated_text: str,
                                         cited_papers: List[Dict],
                                         paper_abstract: str = None) -> Dict[str, float]:
        """
        Compute citation appropriateness metrics using NLI.

        Evaluates:
        1. Context Appropriateness: Is each citation appropriate in its sentence context?
        2. Topic Relevance: Are cited papers relevant to the overall paper topic?

        Args:
            generated_text: Generated related work text with [1], [2], etc.
            cited_papers: List of cited papers (index i = citation [i+1])
            paper_abstract: Abstract of the target paper (for topic relevance)

        Returns:
            Dict with appropriateness scores
        """
        import re

        if not cited_papers or len(cited_papers) == 0:
            return {
                'citation_context_score': 0.0,
                'citation_topic_score': 0.0,
                'citation_appropriateness': 0.0
            }

        # Extract citation contexts (sentences containing citations)
        sentences = self._split_sentences(generated_text)
        citation_contexts = []  # List of (citation_num, sentence, cited_paper)

        for sentence in sentences:
            # Find all citations in this sentence
            citations = re.findall(r'\[(\d+)\]', sentence)
            for cite_num in citations:
                idx = int(cite_num) - 1  # [1] -> index 0
                if 0 <= idx < len(cited_papers):
                    citation_contexts.append({
                        'citation_num': int(cite_num),
                        'sentence': sentence,
                        'cited_paper': cited_papers[idx]
                    })

        if len(citation_contexts) == 0:
            return {
                'citation_context_score': 0.0,
                'citation_topic_score': 0.0,
                'citation_appropriateness': 0.0
            }

        # 1. Compute Context Appropriateness using NLI
        context_scores = self._compute_context_appropriateness_nli(citation_contexts)

        # 2. Compute Topic Relevance using embeddings
        topic_scores = self._compute_topic_relevance(cited_papers, paper_abstract)

        # Overall appropriateness (average)
        overall = (context_scores + topic_scores) / 2.0

        return {
            'citation_context_score': context_scores,
            'citation_topic_score': topic_scores,
            'citation_appropriateness': overall
        }

    def _compute_context_appropriateness_nli(self, citation_contexts: List[Dict]) -> float:
        """
        Use NLI to check if citation claims are supported by cited papers.

        For each citation:
        - Premise: Cited paper's title + abstract
        - Hypothesis: The sentence containing the citation

        Returns average entailment score.
        """
        pairs = []
        for ctx in citation_contexts[:20]:  # Limit to 20 citations for efficiency
            sentence = ctx['sentence']
            paper = ctx['cited_paper']
            premise = f"{paper.get('title', '')}. {paper.get('abstract', '')}"[:450]
            hypothesis = re.sub(r'\[\d+\]', '', sentence).strip()[:200]
            pairs.append((premise, hypothesis))

        scores = self._score_nli_pairs(pairs)
        return float(np.mean(scores)) if len(scores) else 0.5

    def _compute_topic_relevance(self, cited_papers: List[Dict],
                                  paper_abstract: str = None) -> float:
        """
        Compute semantic similarity between cited papers and target paper topic.

        Uses SciBERT embeddings to measure relevance.
        """
        if paper_abstract is None or len(paper_abstract) == 0:
            return 0.5  # Cannot compute without target abstract

        self._load_embedder()

        try:
            # Embed target paper abstract
            target_embedding = self._embed_texts([paper_abstract[:500]])[0]

            # Embed cited papers
            cited_texts = [
                f"{p.get('title', '')}. {p.get('abstract', '')[:300]}"
                for p in cited_papers[:20]  
            ]

            if len(cited_texts) == 0:
                return 0.5

            cited_embeddings = self._embed_texts(cited_texts)

            # Compute cosine similarities
            similarities = cosine_similarity([target_embedding], cited_embeddings)[0]

            # Average similarity as topic relevance score
            return float(np.mean(similarities))

        except Exception as e:
            print(f"  Warning: Topic relevance computation failed: {str(e)[:50]}")
            return 0.5

    def compute_factuality_score(self, generated_text: str, cited_papers: List[Dict],
                                 llm_chat=None) -> Dict[str, float]:
        """
        Compute Factuality Score using LLM to judge citation accuracy.

        Evaluates whether descriptions of cited papers are factually correct.
        Uses an OpenAI-compatible LLM endpoint to assess accuracy based on paper abstracts.

        Args:
            generated_text: Generated related work text
            cited_papers: List of cited papers with 'title' and 'abstract'
            llm_chat: LLMChat instance (optional, will create if needed)

        Returns:
            Dict with factuality_score (0-1) and per-paper scores
        """
        if not cited_papers or len(cited_papers) == 0:
            return {'factuality_score': 0.0, 'num_papers_checked': 0}

        # Import LLMChat if needed
        if llm_chat is None:
            try:
                from utils.llm_chat import LLMChat
                llm_chat = LLMChat(model_name='gpt5')
            except Exception as e:
                print(f"Warning: Could not load LLM for factuality check: {e}")
                return {'factuality_score': 0.5, 'num_papers_checked': 0, 'error': str(e)}

        # Build prompt
        papers_info = "\n\n".join([
            f"Paper {i+1}:\nTitle: {p['title']}\nAbstract: {p.get('abstract', 'N/A')[:500]}"
            for i, p in enumerate(cited_papers[:5])  # Limit to 5 papers to avoid long prompts
        ])

        prompt = f"""You are evaluating the factual accuracy of a Related Work section.

Generated Related Work:
{generated_text[:1500]}

Cited Papers:
{papers_info}

Task: Evaluate if the descriptions of cited papers are factually accurate.

For each cited paper, assess:
1. Is the paper's contribution correctly described?
2. Are technical details accurate?
3. Are any claims about the paper false or misleading?

Provide a single overall score from 1-5:
1 = Mostly inaccurate (major factual errors)
2 = Partially accurate (some errors)
3 = Mostly accurate (minor issues)
4 = Accurate (no significant errors)
5 = Highly accurate (precise and correct)

Output only the score number (1-5), then a brief explanation (1-2 sentences).

Score:"""

        try:
            response = llm_chat.chat(prompt, max_tokens=256, temperature=0.0)

            # Parse score from response
            import re
            score_match = re.search(r'(\d)', response)
            if score_match:
                score = int(score_match.group(1))
                # Normalize to 0-1 scale
                normalized_score = (score - 1) / 4.0
                return {
                    'factuality_score': normalized_score,
                    'raw_score': score,
                    'num_papers_checked': min(len(cited_papers), 5)
                }
            else:
                print(f"Warning: Could not parse factuality score from: {response[:100]}")
                return {'factuality_score': 0.5, 'num_papers_checked': 0, 'parse_error': True}

        except Exception as e:
            print(f"Warning: Factuality check failed: {e}")
            return {'factuality_score': 0.5, 'num_papers_checked': 0, 'error': str(e)}


def main():
    """Example usage of citation metrics."""
    metrics = CitationMetrics()

    # Example data
    generated_cites = [1, 2, 3, 5]
    gt_cites = [1, 2, 4, 6]

    # Citation F1
    f1_scores = metrics.compute_citation_f1(generated_cites, gt_cites)
    print(f"Citation F1 scores: {f1_scores}")

    # CAS example (requires actual paper data)
    print("\nCAS and CDC require corpus data - see evaluation scripts for full usage")


if __name__ == "__main__":
    main()
