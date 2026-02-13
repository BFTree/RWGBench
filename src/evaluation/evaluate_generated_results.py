"""
Evaluate pre-generated related work results.

Usage:
    python evaluate_generated_results.py \\
        --input  results.json \\
        --output eval.json \\
        --gold   gold100_papers.json \\
        --corpus corpus.json

    # With LLM-as-Judge
    python evaluate_generated_results.py ... --llm-judge --llm-model deepseek-v3
"""

import sys
sys.path.append('..')

import json
import argparse
from pathlib import Path
from tqdm import tqdm

from single_paper_evaluator import SinglePaperEvaluator


def evaluate_generated_results(input_file: str, output_file: str, gold_papers_path: str,
                               corpus_path: str = None, use_llm_judge: bool = False,
                               llm_model: str = "deepseek-chat"):
    with open(input_file, 'r', encoding='utf-8') as f:
        results = json.load(f)

    if use_llm_judge:
        print(f"LLM-as-Judge enabled ({llm_model})")
    evaluator = SinglePaperEvaluator(
        gold_papers_path=gold_papers_path,
        corpus_path=corpus_path,
        use_llm_judge=use_llm_judge,
        llm_model=llm_model
    )

    all_eval_results = []
    for item in tqdm(results, desc="Evaluating"):
        citation_list = []
        if 'retrieved_papers' in item:
            citation_list = [p['doc_id'] for p in item['retrieved_papers']]
        elif 'generated_citations' in item:
            citation_list = item['generated_citations']

        eval_result = evaluator.evaluate(
            paper_id=item['paper_id'],
            generated_text=item['generated_related_work'],
            citation_list=citation_list
        )
        all_eval_results.append(eval_result)

        if not eval_result['success']:
            print(f"  Skipping {item['paper_id']}: {eval_result.get('error', '')[:100]}")

    aggregated = evaluator.aggregate_results(all_eval_results)

    output_data = {
        'summary': {
            'total_papers': aggregated['total_papers'],
            'successful': aggregated['successful'],
            'failed': aggregated['failed'],
            'average_scores': aggregated.get('average_scores', {})
        },
        'per_paper_scores': [
            {'paper_id': r['paper_id'], 'title': r.get('title', ''), 'scores': r['scores']}
            for r in all_eval_results if r['success']
        ]
    }

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    evaluator.print_summary(aggregated)


def main():
    parser = argparse.ArgumentParser(description="Evaluate pre-generated related work results")
    parser.add_argument('--input',  type=str, required=True, help='Generated results JSON')
    parser.add_argument('--output', type=str, required=True, help='Output path for evaluated results')
    parser.add_argument('--gold',   type=str, required=True, help='gold100_papers.json')
    parser.add_argument('--corpus', type=str, default=None,  help='corpus.json (for title matching)')
    parser.add_argument('--llm-judge',  action='store_true', help='Enable LLM-as-Judge')
    parser.add_argument('--llm-model',  type=str, default='deepseek-chat',
                        help='Model name passed directly to the API (e.g. deepseek-chat, deepseek-v3, gpt-4o)')

    args = parser.parse_args()

    for path, name in [(args.input, '--input'), (args.gold, '--gold')]:
        if not Path(path).exists():
            print(f"ERROR: {name} file not found: {path}")
            return
    if args.corpus and not Path(args.corpus).exists():
        print(f"ERROR: --corpus file not found: {args.corpus}")
        return

    evaluate_generated_results(
        args.input, args.output, args.gold, args.corpus,
        use_llm_judge=args.llm_judge,
        llm_model=args.llm_model
    )


if __name__ == "__main__":
    main()
