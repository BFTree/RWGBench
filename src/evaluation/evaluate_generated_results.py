"""
Evaluate generated related work sections.

Input: Generated results JSON from run_experiments.py
Output: Evaluation results JSON with metrics only

Usage:
    # Basic evaluation
    python evaluate_generated_results.py \\
        --input results.json \\
        --output eval.json \\
        --gold gold_papers.json \\
        --corpus corpus.json

    # With LLM-as-Judge for language quality
    python evaluate_generated_results.py \\
        --input results.json \\
        --output eval.json \\
        --gold gold_papers.json \\
        --corpus corpus.json \\
        --llm-judge --llm-model gpt-5.5
"""

import sys
import json
import argparse
from pathlib import Path
from tqdm import tqdm

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from single_paper_evaluator import SinglePaperEvaluator


def evaluate_generated_results(input_file: str, output_file: str, gold_papers_path: str,
                               corpus_path: str = None, use_llm_judge: bool = False,
                               llm_model: str = "gpt-5.5",
                               citation_frame_model_path: str = None):
    """
    Evaluate pre-generated results with all metrics.

    Args:
        input_file: Path to generated results JSON
        output_file: Path to save evaluated results
        gold_papers_path: Path to gold papers JSON
        corpus_path: Path to corpus JSON (for title matching)
        use_llm_judge: Whether to use LLM-as-Judge for language quality
        llm_model: LLM model for judge
    """
    print("=" * 80)
    print("EVALUATING GENERATED RESULTS")
    print("=" * 80)

    # Load generated results
    print(f"\nLoading generated results from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    print(f"Loaded {len(results)} generated papers")

    # Initialize evaluator with gold papers and corpus
    print(f"\nInitializing evaluator...")
    if use_llm_judge:
        print(f"LLM-as-Judge enabled (model: {llm_model})")
    evaluator = SinglePaperEvaluator(
        gold_papers_path=gold_papers_path,
        corpus_path=corpus_path,
        use_llm_judge=use_llm_judge,
        llm_model=llm_model,
        citation_frame_model_path=citation_frame_model_path,
    )

    # Evaluate each result
    print("\nComputing metrics for each paper...")
    all_eval_results = []

    for item in tqdm(results, desc="Evaluating"):
        # Get citation list from retrieved_papers (doc_ids in order)
        citation_list = []
        if 'retrieved_papers' in item:
            citation_list = [p['doc_id'] for p in item['retrieved_papers']]
        elif 'generated_citations' in item:
            # Fallback: use generated_citations directly as the list
            citation_list = item['generated_citations']

        # Evaluate using simplified interface
        eval_result = evaluator.evaluate(
            paper_id=item['paper_id'],
            generated_text=item['generated_related_work'],
            citation_list=citation_list
        )

        all_eval_results.append(eval_result)

        if not eval_result['success']:
            print(f"\nSkipping paper {item['paper_id']}: {eval_result.get('error', 'Unknown error')[:100]}")

    # Aggregate results
    aggregated = evaluator.aggregate_results(all_eval_results)

    # Save evaluated results (metrics only)
    print(f"\n{'='*80}")
    print("SAVING EVALUATED RESULTS")
    print('='*80)

    output_data = {
        'summary': {
            'total_papers': aggregated['total_papers'],
            'successful': aggregated['successful'],
            'failed': aggregated['failed'],
            'average_scores': aggregated.get('average_scores', {})
        },
        'per_paper_scores': [
            {
                'paper_id': r['paper_id'],
                'title': r.get('title', ''),
                'scores': r['scores']
            }
            for r in all_eval_results if r['success']
        ]
    }

    print(f"\nSaving evaluation results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"✓ Evaluated results saved!")

    # Print summary
    evaluator.print_summary(aggregated)

    print("\n" + "=" * 80)
    print(f"Results saved to: {output_file}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate pre-generated related work results"
    )
    parser.add_argument('--input', type=str, required=True,
                       help='Path to generated results JSON file')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to save evaluated results')
    parser.add_argument('--gold', type=str, required=True,
                       help='Path to gold papers JSON file')
    parser.add_argument('--corpus', type=str, default=None,
                       help='Path to corpus JSON file (for title matching)')
    parser.add_argument('--llm-judge', action='store_true',
                       help='Enable LLM-as-Judge for language quality evaluation')
    parser.add_argument('--llm-model', type=str, default='gpt-5.5',
                       choices=['deepseek', 'llama', 'qwen', 'gpt5', 'gpt-5.5'],
                       help='LLM model for judge (default: gpt-5.5)')
    parser.add_argument('--citation-frame-model-path', type=str, default=None,
                       help='Path to trained citation-frame classifier')

    args = parser.parse_args()

    # Check input file exists
    if not Path(args.input).exists():
        print(f"ERROR: Input file not found: {args.input}")
        return

    if not Path(args.gold).exists():
        print(f"ERROR: Gold papers file not found: {args.gold}")
        return

    if args.corpus and not Path(args.corpus).exists():
        print(f"ERROR: Corpus file not found: {args.corpus}")
        return

    # Create output directory if needed
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Run evaluation
    evaluate_generated_results(
        args.input, args.output, args.gold, args.corpus,
        use_llm_judge=args.llm_judge,
        llm_model=args.llm_model,
        citation_frame_model_path=args.citation_frame_model_path,
    )


if __name__ == "__main__":
    main()
