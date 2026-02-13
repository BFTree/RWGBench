"""
Single paper evaluation module.

Usage:
    evaluator = SinglePaperEvaluator(
        gold_papers_path="data/gold100_papers.json",
        corpus_path="data/corpus.json"
    )

    result = evaluator.evaluate(
        paper_id=12345,
        generated_text="Recent work [1] has shown...[2] proposed...",
        citation_list=[doc_id_1, doc_id_2, ...]  # or ["title1", "title2", ...]
    )
"""

import sys
sys.path.append('..')

import json
from typing import Dict, List, Union, Optional
from pathlib import Path
from metrics.citation_metrics import CitationMetrics
from metrics.text_metrics import TextMetrics
from metrics.structure_metrics import StructureMetrics
from metrics.llm_judge import LLMJudge
from utils.title_matcher import match_titles_batch, build_title_index
from utils.citation_extractor import CitationExtractor


class SinglePaperEvaluator:

    def __init__(self, gold_papers_path: str = None, gold_papers: List[Dict] = None,
                 corpus_path: str = None, corpus: Optional[Dict[int, Dict]] = None,
                 use_llm_judge: bool = False, llm_model: str = "deepseek"):
        self.use_llm_judge = use_llm_judge
        self.llm_judge = None
        if use_llm_judge:
            print(f"Initializing LLM Judge ({llm_model})...")
            self.llm_judge = LLMJudge(model_name=llm_model)

        self.gold_papers = {}
        if gold_papers_path:
            with open(gold_papers_path, 'r', encoding='utf-8') as f:
                papers = json.load(f)
            for p in papers:
                self.gold_papers[p['paper_id']] = p
            print(f"Loaded {len(self.gold_papers)} gold papers")
        elif gold_papers:
            for p in gold_papers:
                self.gold_papers[p['paper_id']] = p
            print(f"Loaded {len(self.gold_papers)} gold papers")

        self.corpus = None
        self.title_index = None
        if corpus_path:
            print(f"Loading corpus from {corpus_path}...")
            with open(corpus_path, 'r', encoding='utf-8') as f:
                corpus_data = json.load(f)
            if isinstance(corpus_data, list):
                first = corpus_data[0] if corpus_data else {}
                if 'doc_id' in first:
                    self.corpus = {p['doc_id']: p for p in corpus_data}
                elif 'paper_id' in first:
                    self.corpus = {p['paper_id']: p for p in corpus_data}
                else:
                    raise KeyError(f"Corpus items must have 'doc_id' or 'paper_id'. Found: {list(first.keys())}")
            else:
                self.corpus = {int(k): v for k, v in corpus_data.items()}
            print(f"Loaded {len(self.corpus)} documents")
            self.title_index = build_title_index(self.corpus)
        elif corpus is not None:
            self.corpus = corpus
            self.title_index = build_title_index(corpus)

        self.cite_metrics = CitationMetrics()
        self.text_metrics = TextMetrics()
        self.struct_metrics = StructureMetrics()
        self.citation_extractor = CitationExtractor()

    def _extract_citations_from_text(self, text: str, citation_list: List) -> List[int]:
        citation_numbers = self.citation_extractor.extract_numbered_citations(text)
        used_doc_ids = []
        for num in citation_numbers:
            idx = num - 1
            if 0 <= idx < len(citation_list):
                item = citation_list[idx]
                if isinstance(item, int):
                    used_doc_ids.append(item)
                elif isinstance(item, str) and self.title_index:
                    from utils.title_matcher import match_title_with_index
                    doc_id = match_title_with_index(item, self.title_index)
                    if doc_id is not None:
                        used_doc_ids.append(doc_id)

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
            paper_id: Must match an ID in gold_papers.
            generated_text: Generated text with inline citations [1], [2], etc.
            citation_list: citation_list[i] corresponds to [i+1] in text.
                           Can be doc_ids (int) or paper titles (str).
        """
        if paper_id not in self.gold_papers:
            return {
                'paper_id': paper_id,
                'success': False,
                'error': f"Paper {paper_id} not found in gold papers"
            }

        gold = self.gold_papers[paper_id]
        reference_text = gold['related_work']
        reference_citations = gold['citations']

        try:
            gen_doc_ids = self._extract_citations_from_text(generated_text, citation_list)
            scores = {}

            scores.update(self.cite_metrics.compute_citation_f1(gen_doc_ids, reference_citations))
            scores.update(self.cite_metrics.compute_citation_density(generated_text, len(gen_doc_ids)))
            scores.update(self.cite_metrics.compute_unique_citation_ratio(generated_text))

            cited_papers = []
            for item in citation_list:
                if isinstance(item, int) and self.corpus and item in self.corpus:
                    cited_papers.append(self.corpus[item])
                elif isinstance(item, dict):
                    cited_papers.append(item)

            if cited_papers:
                scores.update(self.cite_metrics.compute_citation_appropriateness(
                    generated_text, cited_papers, gold.get('abstract', '')
                ))

            scores.update(self.text_metrics.compute_all_text_metrics(generated_text, reference_text))
            scores['pss'] = self.struct_metrics.compute_pss(generated_text, reference_text)

            if self.use_llm_judge and self.llm_judge:
                scores.update(self.llm_judge.evaluate(generated_text))

            return {
                'paper_id': paper_id,
                'title': gold.get('title', ''),
                'scores': scores,
                'success': True,
                'metadata': {
                    'generated_citations_count': len(gen_doc_ids),
                    'reference_citations_count': len(reference_citations)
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
        all_results = [
            self.evaluate(
                paper_id=item['paper_id'],
                generated_text=item['generated_text'],
                citation_list=item['citation_list']
            )
            for item in results
        ]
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
        successful = [p for p in evaluated_papers if p['success']]
        failed = [p for p in evaluated_papers if not p['success']]

        if not successful:
            return {
                'total_papers': len(evaluated_papers),
                'successful': 0,
                'failed': len(failed),
                'failed_papers': [{'paper_id': p['paper_id'], 'error': p['error']} for p in failed],
                'average_scores': {},
                'error': 'No successful evaluations'
            }

        metric_names = successful[0]['scores'].keys()
        avg_scores = {}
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
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)

        print(f"\nTotal: {aggregated_results['total_papers']}  "
              f"Successful: {aggregated_results['successful']}  "
              f"Failed: {aggregated_results['failed']}")

        if aggregated_results['failed'] > 0 and 'failed_papers' in aggregated_results:
            for p in aggregated_results['failed_papers'][:5]:
                print(f"  Paper {p['paper_id']}: {p['error'].split(chr(10))[0][:100]}")
            if aggregated_results['failed'] > 5:
                print(f"  ... and {aggregated_results['failed'] - 5} more")

        if not aggregated_results['successful']:
            return

        avg = aggregated_results['average_scores']

        print("\nCitation Quality (CQ)")
        print(f"  Precision:  {avg.get('citation_precision', 0):.4f}")
        print(f"  Recall:     {avg.get('citation_recall', 0):.4f}")
        print(f"  F1:         {avg.get('citation_f1', 0):.4f}")
        print(f"  CSC:        {avg.get('csc', 0):.4f}")
        print(f"  TRT:        {avg.get('trt', 0):.4f}")

        print("\nCitation Organization (CO)")
        print(f"  CD:         {avg.get('cd', 0):.4f}")
        print(f"  CDB:        {avg.get('cdb', 0):.4f}")

        print("\nStructural Coherence (SQ)")
        print(f"  PSS:        {avg.get('pss', 0):.4f}")

        print("\nText Quality (TQ)")
        print(f"  ROUGE-L:    {avg.get('rouge_l_f1', 0):.4f}")
        print(f"  BERTScore:  {avg.get('bertscore_f1', 0):.4f}")

        if 'llm_overall' in avg:
            print("\nLLM-as-Judge")
            print(f"  Coherence:  {avg.get('llm_coherence', 0):.4f}")
            print(f"  Fluency:    {avg.get('llm_fluency', 0):.4f}")
            print(f"  Academic:   {avg.get('llm_academic', 0):.4f}")
            print(f"  Overall:    {avg.get('llm_overall', 0):.4f}")
