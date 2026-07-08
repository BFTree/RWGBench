"""
Single paper evaluation module.

Simplified interface for evaluating generated related work sections.

Usage:
    # Initialize with gold papers and corpus (for title matching)
    evaluator = SinglePaperEvaluator(
        gold_papers_path="path/to/gold_papers.json",
        corpus_path="path/to/corpus.json"  # Required if citation_list contains titles
    )

    # Evaluate a single paper
    result = evaluator.evaluate(
        paper_id=12345,
        generated_text="Recent work [1] has shown...[2] proposed...",
        citation_list=[doc_id_1, doc_id_2, ...]  # or ["title1", "title2", ...]
    )
"""

import sys
import json
from typing import Dict, List, Union, Optional
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from metrics.citation_metrics import CitationMetrics
from metrics.citation_intent_metrics import CitationIntentMetrics
from metrics.text_metrics import TextMetrics
from metrics.structure_metrics import StructureMetrics
from metrics.llm_judge import LLMJudge
from utils.title_matcher import match_titles_batch, build_title_index
from utils.citation_extractor import CitationExtractor


class SinglePaperEvaluator:
    """Simplified evaluator for single papers."""

    def __init__(self, gold_papers_path: str = None, gold_papers: List[Dict] = None,
                 corpus_path: str = None, corpus: Optional[Dict[int, Dict]] = None,
                 use_llm_judge: bool = False, llm_model: str = "gpt-5.5",
                 use_frame_metrics: bool = True,
                 citation_frame_model_path: Optional[str] = None):
        """
        Initialize evaluator with gold papers and corpus.

        Args:
            gold_papers_path: Path to gold papers JSON file
            gold_papers: Or directly pass gold papers list
            corpus_path: Path to corpus JSON file (for title matching)
            corpus: Or directly pass corpus dict
            use_llm_judge: Whether to use LLM-as-Judge for language quality evaluation
            llm_model: LLM model for judge ('gpt-5.5', 'gpt5', 'deepseek', 'llama', 'qwen')
        """
        self.use_llm_judge = use_llm_judge
        self.use_frame_metrics = use_frame_metrics
        self.citation_frame_model_path = citation_frame_model_path
        self.llm_judge = None
        if use_llm_judge:
            print(f"Initializing LLM Judge with {llm_model}...")
            self.llm_judge = LLMJudge(model_name=llm_model)
        # Load gold papers
        self.gold_papers = {}
        if gold_papers_path:
            with open(gold_papers_path, 'r', encoding='utf-8') as f:
                papers = json.load(f)
            for p in papers:
                self.gold_papers[p['paper_id']] = p
            print(f"Loaded {len(self.gold_papers)} gold papers from {gold_papers_path}")
        elif gold_papers:
            for p in gold_papers:
                self.gold_papers[p['paper_id']] = p
            print(f"Loaded {len(self.gold_papers)} gold papers")

        # Load corpus for title matching
        self.corpus = None
        self.title_index = None
        if corpus_path:
            print(f"Loading corpus from {corpus_path}...")
            with open(corpus_path, 'r', encoding='utf-8') as f:
                corpus_data = json.load(f)
            # Handle both list format and dict format
            if isinstance(corpus_data, list):
                # Corpus uses 'doc_id' as key, not 'paper_id'
                if len(corpus_data) > 0:
                    first_item = corpus_data[0]
                    if 'doc_id' in first_item:
                        self.corpus = {p['doc_id']: p for p in corpus_data}
                    elif 'paper_id' in first_item:
                        self.corpus = {p['paper_id']: p for p in corpus_data}
                    else:
                        raise KeyError(f"Corpus items must have 'doc_id' or 'paper_id'. Found keys: {list(first_item.keys())}")
                else:
                    self.corpus = {}
            else:
                self.corpus = {int(k): v for k, v in corpus_data.items()}
            print(f"Loaded {len(self.corpus)} documents from corpus")
            self.title_index = build_title_index(self.corpus)
            print(f"Built title index for title matching")
        elif corpus is not None:
            self.corpus = corpus
            self.title_index = build_title_index(corpus)
            print(f"Built title index from provided corpus ({len(corpus)} documents)")

        # Initialize metrics
        self.cite_metrics = CitationMetrics()
        self.intent_metrics = CitationIntentMetrics(
            mode="multicite" if citation_frame_model_path else "rules",
            classifier_path=citation_frame_model_path,
        )
        self.text_metrics = TextMetrics()
        self.struct_metrics = StructureMetrics()
        self.citation_extractor = CitationExtractor()

    def _extract_citations_from_text(self, text: str, citation_list: List) -> List[int]:
        """
        Extract citations used in text and map to doc_ids.

        Args:
            text: Generated text with [1], [2], etc.
            citation_list: List where index i corresponds to citation [i+1]
                          Can be doc_ids (int) or titles (str)

        Returns:
            List of doc_ids actually used in text
        """
        # Extract citation numbers from text
        citation_numbers = self.citation_extractor.extract_numbered_citations(text)

        # Map to doc_ids
        used_doc_ids = []
        for num in citation_numbers:
            idx = num - 1  # [1] -> index 0
            if 0 <= idx < len(citation_list):
                item = citation_list[idx]
                if isinstance(item, int):
                    used_doc_ids.append(item)
                elif isinstance(item, str) and self.title_index:
                    # Try to match title to doc_id
                    from utils.title_matcher import match_title_with_index
                    doc_id = match_title_with_index(item, self.title_index)
                    if doc_id is not None:
                        used_doc_ids.append(doc_id)

        # Remove duplicates while preserving order
        seen = set()
        result = []
        for doc_id in used_doc_ids:
            if doc_id not in seen:
                seen.add(doc_id)
                result.append(doc_id)

        return result

    def evaluate(self, paper_id: int, generated_text: str,
                 citation_list: List[Union[int, str]]) -> Dict:
        """
        Evaluate a single generated paper.

        Args:
            paper_id: Paper ID (to get ground truth from gold papers)
            generated_text: Generated related work text with [1], [2], etc.
            citation_list: List where citation_list[i] corresponds to [i+1] in text
                          Can be doc_ids (int) or paper titles (str)

        Returns:
            Dictionary with scores and metadata
        """
        # Get ground truth
        if paper_id not in self.gold_papers:
            return {
                'paper_id': paper_id,
                'success': False,
                'error': f"Paper {paper_id} not found in gold papers"
            }

        gold = self.gold_papers[paper_id]
        reference_text = gold['related_work']
        reference_citations = gold['citations']  # List of doc_ids

        try:
            # Extract generated citations from text
            gen_doc_ids = self._extract_citations_from_text(generated_text, citation_list)

            # Reference citations are used directly (ground truth)
            ref_doc_ids = reference_citations

            scores = {}

            # Citation metrics
            scores.update(self.cite_metrics.compute_citation_f1(gen_doc_ids, ref_doc_ids))
            if self.corpus:
                scores.update(self.cite_metrics.compute_soft_citation_overlap(
                    gen_doc_ids, ref_doc_ids, self.corpus
                ))

            # Advanced citation metrics
            scores.update(self.cite_metrics.compute_citation_density(
                generated_text, len(gen_doc_ids)
            ))
            scores.update(self.cite_metrics.compute_unique_citation_ratio(generated_text))

            # Citation appropriateness (NLI-based)
            # Get cited papers from citation_list
            cited_papers = []
            for item in citation_list:
                if isinstance(item, int) and self.corpus and item in self.corpus:
                    cited_papers.append(self.corpus[item])
                elif isinstance(item, dict):
                    cited_papers.append(item)

            if len(cited_papers) > 0:
                paper_abstract = gold.get('abstract', '')
                appropriateness_scores = self.cite_metrics.compute_citation_appropriateness(
                    generated_text, cited_papers, paper_abstract
                )
                scores.update(appropriateness_scores)

            # Text metrics
            scores.update(self.text_metrics.compute_all_text_metrics(
                generated_text, reference_text
            ))

            # Structure metric
            scores['rwss'] = self.struct_metrics.compute_rwss(
                generated_text, reference_text
            )
            if self.use_frame_metrics:
                scores.update(self.intent_metrics.compute_intent_similarity(
                    generated_text, reference_text
                ))

            # LLM-as-Judge for language quality (optional)
            if self.use_llm_judge and self.llm_judge is not None:
                llm_scores = self.llm_judge.evaluate(generated_text)
                scores.update(llm_scores)

            return {
                'paper_id': paper_id,
                'title': gold.get('title', ''),
                'scores': scores,
                'success': True,
                'metadata': {
                    'generated_citations_count': len(gen_doc_ids),
                    'reference_citations_count': len(ref_doc_ids)
                }
            }

        except Exception as e:
            import traceback
            return {
                'paper_id': paper_id,
                'success': False,
                'error': f"{str(e)}\n{traceback.format_exc()}"
            }

    def evaluate_batch(self, results: List[Dict]) -> Dict:
        """
        Evaluate a batch of generated papers.

        Args:
            results: List of dicts with 'paper_id', 'generated_text', 'citation_list'

        Returns:
            Aggregated results with per-paper and summary scores
        """
        all_results = []

        for item in results:
            result = self.evaluate(
                paper_id=item['paper_id'],
                generated_text=item['generated_text'],
                citation_list=item['citation_list']
            )
            all_results.append(result)

        # Aggregate
        aggregated = self.aggregate_results(all_results)

        return {
            'summary': {
                'total_papers': aggregated['total_papers'],
                'successful': aggregated['successful'],
                'failed': aggregated['failed'],
                'average_scores': aggregated.get('average_scores', {})
            },
            'per_paper_scores': [
                {'paper_id': r['paper_id'], 'title': r.get('title', ''), 'scores': r['scores']}
                for r in all_results if r['success']
            ]
        }

    def aggregate_results(self, evaluated_papers: List[Dict]) -> Dict:
        """Aggregate evaluation results from multiple papers."""
        successful = [p for p in evaluated_papers if p['success']]
        failed = [p for p in evaluated_papers if not p['success']]

        if len(successful) == 0:
            return {
                'total_papers': len(evaluated_papers),
                'successful': 0,
                'failed': len(failed),
                'failed_papers': [{'paper_id': p['paper_id'], 'error': p['error']} for p in failed],
                'average_scores': {},
                'error': 'No successful evaluations'
            }

        # Compute average scores
        avg_scores = {}
        metric_names = successful[0]['scores'].keys()

        for metric in metric_names:
            values = [p['scores'][metric] for p in successful if p['scores'].get(metric) is not None]
            if values:
                avg_scores[metric] = sum(values) / len(values)

        return {
            'total_papers': len(evaluated_papers),
            'successful': len(successful),
            'failed': len(failed),
            'failed_papers': [{'paper_id': p['paper_id'], 'error': p['error']} for p in failed],
            'average_scores': avg_scores
        }

    def print_summary(self, aggregated_results: Dict):
        """Print aggregated results summary."""
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)

        print(f"\nTotal papers: {aggregated_results['total_papers']}")
        print(f"Successful:   {aggregated_results['successful']}")
        print(f"Failed:       {aggregated_results['failed']}")

        if aggregated_results['failed'] > 0 and 'failed_papers' in aggregated_results:
            print("\nFailed papers:")
            for p in aggregated_results['failed_papers'][:5]:
                print(f"  Paper {p['paper_id']}: {p['error'].split(chr(10))[0][:100]}")
            if aggregated_results['failed'] > 5:
                print(f"  ... and {aggregated_results['failed'] - 5} more")

        if aggregated_results['successful'] == 0:
            print("\nNo successful evaluations!")
            return

        avg = aggregated_results['average_scores']

        print("\n" + "-" * 80)
        print("AVERAGE SCORES")
        print("-" * 80)

        print("\nCitation Metrics:")
        print(f"  Precision:         {avg.get('citation_precision', 0):.4f}")
        print(f"  Recall:            {avg.get('citation_recall', 0):.4f}")
        print(f"  F1:                {avg.get('citation_f1', 0):.4f}")
        if 'soft_citation_recall' in avg:
            print(f"  Soft Precision:    {avg.get('soft_citation_precision', 0):.4f}")
            print(f"  Soft Recall:       {avg.get('soft_citation_recall', 0):.4f}")
            print(f"  Soft F1:           {avg.get('soft_citation_f1', 0):.4f}")

        print("\nAdvanced Citation Metrics:")
        if 'citation_density' in avg:
            print(f"  Citation Density:  {avg['citation_density']:.4f}")
        if 'unique_citation_ratio' in avg:
            print(f"  Unique Cit. Ratio: {avg['unique_citation_ratio']:.4f}")

        print("\nCitation Appropriateness (NLI-based):")
        if 'citation_context_score' in avg:
            print(f"  Context Score:     {avg['citation_context_score']:.4f}")
        if 'citation_topic_score' in avg:
            print(f"  Topic Relevance:   {avg['citation_topic_score']:.4f}")
        if 'citation_appropriateness' in avg:
            print(f"  Overall:           {avg['citation_appropriateness']:.4f}")

        print("\nText Metrics:")
        print(f"  ROUGE-L F1:        {avg.get('rouge_l_f1', 0):.4f}")
        print(f"  BERTScore F1:      {avg.get('bertscore_f1', 0):.4f}")

        print("\nStructure Metric:")
        print(f"  RWSS:              {avg.get('rwss', 0):.4f}")
        if 'framing_intent_similarity' in avg:
            print(f"  Framing Intent:    {avg.get('framing_intent_similarity', 0):.4f}")
        if 'citation_frame_alignment' in avg:
            print(f"  Citation Frames:   {avg.get('citation_frame_alignment', 0):.4f}")
        if 'citation_transition_alignment' in avg:
            print(f"  Flow Align:        {avg.get('citation_transition_alignment', 0):.4f}")
        if 'positioning_move_recall' in avg:
            print(f"  Move Recall:       {avg.get('positioning_move_recall', 0):.4f}")
        elif 'positioning_move_coverage' in avg:
            print(f"  Move Coverage:     {avg.get('positioning_move_coverage', 0):.4f}")
        # LLM-as-Judge metrics (if available)
        if 'llm_overall' in avg:
            print("\nLLM-as-Judge (Language Quality):")
            print(f"  Coherence:         {avg.get('llm_coherence', 0):.4f}")
            print(f"  Fluency:           {avg.get('llm_fluency', 0):.4f}")
            print(f"  Academic Style:    {avg.get('llm_academic', 0):.4f}")
            print(f"  Overall:           {avg.get('llm_overall', 0):.4f}")


def main():
    """Example usage."""
    print("SinglePaperEvaluator Example\n")
    print("Usage:")
    print("  evaluator = SinglePaperEvaluator(")
    print("      gold_papers_path='path/to/gold_papers.json',")
    print("      corpus_path='path/to/corpus.json'  # For title matching")
    print("  )")
    print("  result = evaluator.evaluate(")
    print("      paper_id=12345,")
    print("      generated_text='Recent work [1] has shown...',")
    print("      citation_list=[doc_id_1, doc_id_2, ...]  # or ['title1', 'title2', ...]")
    print("  )")


if __name__ == "__main__":
    main()
