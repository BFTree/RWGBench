"""
Main script to generate related work sections for all test papers.

Runs:
1. Build/load retrieval indices
2. Generate related work sections using specified baseline
3. Save generated results (evaluation done separately)
"""

import sys
import json
import argparse
import os
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

# Import modules
from data.load_data import DataLoader
from retrieval.dense_retriever import DenseRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.oracle_retriever import OracleRetriever
from baselines.llm_rag_baseline import LLM_RAG_Baseline
from baselines.workflow_baseline import WorkflowBaseline
from baselines.direct_baseline import DirectBaseline
from utils.citation_extractor import CitationExtractor


def setup_data(data_dir: str, gold_file: str = "gold100_papers.json"):
    """Load all required data."""
    print("=" * 80)
    print("STEP 1: Loading Data")
    print("=" * 80)

    loader = DataLoader(data_dir, gold_filename=gold_file)

    print("\nLoading corpus...")
    corpus = loader.load_corpus()

    print("\nLoading gold papers...")
    gold_papers = loader.load_gold_papers()

    print("\nSplitting into train/dev/test...")
    test_papers = loader.get_gold_papers()

    return corpus, test_papers, loader


def setup_retrieval(corpus, index_dir: str, retrieval_type: str = "dense"):
    """Setup retrieval system with caching."""
    print("\n" + "=" * 80)
    print("STEP 2: Setting up Retrieval")
    print("=" * 80)

    # Oracle retrieval doesn't need corpus indexing
    if retrieval_type == "oracle":
        print("\nUsing Oracle Retrieval (Ground Truth Citations)...")
        print("  This provides perfect retrieval using GT citation lists")
        print("  Used to establish upper bound and isolate generation errors")
        retriever = OracleRetriever()
        return retriever

    # Convert to absolute path to ensure consistent caching
    index_path = Path(index_dir).resolve()
    index_path.mkdir(parents=True, exist_ok=True)
    print(f"Index directory: {index_path}")

    if retrieval_type == "dense":
        print("\nUsing Dense Retrieval (BGE-large + FAISS)...")
        bge_model_path = os.environ.get(
            "RWGBENCH_BGE_PATH",
            "BAAI/bge-large-en-v1.5"
        )
        retriever = DenseRetriever(model_name=bge_model_path)

        # Check if index exists
        index_name = "dense_index_bge_large"
        if (index_path / f"{index_name}_embeddings.npy").exists():
            print("Loading existing BGE dense index...")
            retriever.load_index(str(index_path / index_name))
        else:
            print("Building new BGE dense index (this will take some time)...")
            retriever.build_index(corpus, save_path=str(index_path / index_name))

    elif retrieval_type == "bm25":
        print("\nUsing BM25 Retrieval...")
        retriever = BM25Retriever(cache_dir=str(index_path))

        # Try to load cached index
        if retriever.load_index():
            print("✓ Loaded cached BM25 index")
        else:
            print("Building new BM25 index...")
            retriever.build_index(corpus, save_cache=True)

    else:
        raise ValueError(f"Unknown retrieval type: {retrieval_type}")

    return retriever


def generate_baseline(baseline, test_papers, corpus, output_file: str,
                      is_oracle: bool = False, fail_fast: bool = False):
    """Generate related work sections using baseline (no evaluation)."""
    print("\nGenerating related work sections...")
    print("Results will be saved incrementally after each paper\n")

    # Initialize citation extractor
    citation_extractor = CitationExtractor()

    # Create output directory
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    test_order = [paper["paper_id"] for paper in test_papers]
    test_ids = set(test_order)
    order_index = {paper_id: idx for idx, paper_id in enumerate(test_order)}
    result_by_id = {}

    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Found existing output file, attempting resume: {output_path}")
        with output_path.open(encoding="utf-8") as f:
            existing_results = json.load(f)
        if not isinstance(existing_results, list):
            raise ValueError(f"Existing output is not a result list: {output_path}")

        skipped_stale = 0
        skipped_duplicate = 0
        for row in existing_results:
            paper_id = row.get("paper_id") if isinstance(row, dict) else None
            if paper_id not in test_ids:
                skipped_stale += 1
                continue
            if paper_id in result_by_id:
                skipped_duplicate += 1
                continue
            result_by_id[paper_id] = row

        print(
            f"Resume loaded {len(result_by_id)}/{len(test_papers)} completed papers"
        )
        if skipped_stale or skipped_duplicate:
            print(
                "Resume ignored "
                f"{skipped_stale} stale rows and {skipped_duplicate} duplicate rows"
            )

    def ordered_results():
        return [
            result_by_id[paper_id]
            for paper_id in sorted(result_by_id, key=lambda item: order_index[item])
        ]

    def save_progress():
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(ordered_results(), f, indent=2, ensure_ascii=False)

    for i, paper in enumerate(tqdm(test_papers, desc="Generating")):
        if paper["paper_id"] in result_by_id:
            continue

        try:
            # For oracle retrieval, set paper context
            if is_oracle and hasattr(baseline, 'retriever'):
                if hasattr(baseline.retriever, 'set_paper_context'):
                    baseline.retriever.set_paper_context(paper)

            # Generate (with retrieved papers for citation mapping)
            print(f"\n[{i+1}/{len(test_papers)}] Generating for paper: {paper['title'][:50]}...")
            # Retrieve more papers (50) and generate longer output (2048 tokens)
            generated, retrieved_papers = baseline.generate(
                paper,
                k=50,  # Retrieve 50 papers for comprehensive coverage
                return_retrieved=True,
                max_tokens=2048  # Allow longer generation
            )

            if not generated or len(generated.strip()) == 0:
                print(f"WARNING: Empty generation for paper {paper['paper_id']}")
                generated = "[Generation failed or returned empty]"

            # Extract citations from generated text
            citation_numbers, gen_citations = citation_extractor.extract_and_map(
                generated, retrieved_papers
            )

            print(f"  Extracted {len(gen_citations)} citations: {citation_numbers[:5]}{'...' if len(citation_numbers) > 5 else ''}")
            print(f"  Generated length: {len(generated)} chars, {len(generated.split())} words")
            print(f"  Reference has {len(paper['citations'])} citations")

            # Save generation result (NO METRICS)
            result = {
                'paper_id': paper['paper_id'],
                'title': paper['title'],
                'generated_related_work': generated,
                'reference_related_work': paper['related_work'],
                'generated_citations': gen_citations,
                'reference_citations': paper['citations'],
                'retrieved_papers': retrieved_papers,
                'extracted_citation_numbers': citation_numbers
            }
            result_by_id[paper['paper_id']] = result

            # Save incrementally after each paper
            print(f"  ✓ Saving progress ({len(result_by_id)}/{len(test_papers)} papers)...", end='')
            try:
                save_progress()
                print(" Done!")
            except Exception as save_error:
                print(f" FAILED: {save_error}")

            # Print preview of generated text
            preview = generated[:200].replace('\n', ' ')
            print(f"  Preview: {preview}...")
            print()

        except Exception as e:
            print(f"\nERROR processing paper {paper['paper_id']}: {e}")
            import traceback
            traceback.print_exc()
            if fail_fast:
                raise
            # Continue with next paper only for exploratory runs.
            continue

    # Save results
    print(f"\n{'='*80}")
    print("SAVING RESULTS")
    print('='*80)
    results = ordered_results()
    print(f"\nSaving {len(results)} generated papers to {output_file}...")

    save_progress()

    print(f"✓ Results saved!")

    # Print generation summary
    print("\n" + "=" * 80)
    print("GENERATION SUMMARY")
    print("=" * 80)
    print(f"\nTotal papers processed: {len(results)}/{len(test_papers)}")

    if len(results) > 0:
        avg_citations = sum(len(r['generated_citations']) for r in results) / len(results)
        avg_length = sum(len(r['generated_related_work']) for r in results) / len(results)

        print(f"Average citations per paper: {avg_citations:.1f}")
        print(f"Average generation length: {avg_length:.0f} characters")

    print(f"\nOutput file: {output_file}")
    print("\nNext step: Evaluate generated results")
    print(f"  python evaluate_generated_results.py --input {output_file} --output evaluated_results.json")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run related work generation experiments")
    parser.add_argument('--data_dir', type=str, default='../../data',
                      help='Path to data directory')
    parser.add_argument('--gold_file', type=str, default='gold100_papers.json',
                      help='Gold/test-set JSON filename inside data_dir')
    parser.add_argument('--index_dir', type=str, default='../index',
                      help='Path to save/load retrieval indices')
    parser.add_argument('--results_dir', type=str, default='../results',
                      help='Path to save results')
    parser.add_argument('--retrieval', type=str, default='bm25',
                      choices=['dense', 'bm25', 'oracle', 'none'],
                      help='Retrieval method: dense (BGE+FAISS), bm25 (inverted index), oracle (ground truth citations), none (for direct baseline)')
    parser.add_argument('--llm', type=str, default='gpt55',
                      choices=['deepseek', 'llama', 'qwen', 'gpt5', 'gpt55'], help='LLM model')
    parser.add_argument('--baseline', type=str, default='rag',
                      choices=['rag', 'workflow', 'direct'],
                      help='Baseline method: rag, workflow, direct')
    parser.add_argument('--output_file', type=str, default=None,
                      help='Optional explicit output JSON path. Defaults to timestamped filename in results_dir.')
    parser.add_argument('--fail_fast', action='store_true',
                      help='Stop immediately on any paper-level error instead of silently skipping it.')

    args = parser.parse_args()

    # For direct baseline, force retrieval to 'none'
    if args.baseline == 'direct':
        args.retrieval = 'none'

    # Create results directory
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load data
    corpus, test_papers, loader = setup_data(args.data_dir, args.gold_file)

    # Step 2: Setup retrieval (skip for direct baseline)
    retriever = None
    if args.retrieval != 'none':
        retriever = setup_retrieval(corpus, args.index_dir, args.retrieval)
    else:
        print("\n" + "=" * 80)
        print("STEP 2: Skipping Retrieval (direct baseline)")
        print("=" * 80)

    # Step 3: Setup baseline
    print("\n" + "=" * 80)
    print("STEP 3: Generating with Baseline")
    print("=" * 80)
    print(f"\nBaseline: {args.baseline}")
    print(f"Using LLM: {args.llm}")
    print(f"Retrieval: {args.retrieval}")

    # Choose baseline
    if args.baseline == 'direct':
        print("Using Direct Baseline (no retrieval, LLM knowledge only)")
        baseline = DirectBaseline(llm_model=args.llm, corpus=corpus)
    elif args.baseline == 'workflow':
        print("Using Workflow Baseline (iterative planning + refinement)")
        baseline = WorkflowBaseline(retriever, llm_model=args.llm, corpus=corpus)
    else:  # rag
        print("Using RAG Baseline (simple retrieval + generation)")
        baseline = LLM_RAG_Baseline(retriever, llm_model=args.llm, corpus=corpus)

    # Generate (no evaluation)
    # Add timestamp to avoid overwriting previous results
    if args.output_file:
        output_file = Path(args.output_file)
        if not output_file.is_absolute():
            output_file = Path(args.output_file)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = results_dir / f"{args.llm}_{args.baseline}_{args.retrieval}_{timestamp}_generated.json"

    # Check if using oracle retrieval
    is_oracle = (args.retrieval == 'oracle')

    baseline_results = generate_baseline(
        baseline, test_papers,
        corpus,
        str(output_file),
        is_oracle=is_oracle,
        fail_fast=args.fail_fast
    )

    print("\n" + "=" * 80)
    print("GENERATION COMPLETE!")
    print("=" * 80)
    print(f"\nGenerated results saved to: {results_dir}")
    print(f"\nOutput file: {output_file}")

    # Build evaluation command with correct paths
    eval_results_dir = Path("../evaluated_results")
    eval_output = eval_results_dir / f"evaluated_{output_file.name}"
    gold_path = Path(args.data_dir) / args.gold_file
    corpus_path = Path(args.data_dir) / "corpus.json"

    print("\nNext step - Evaluate results:")
    print(f"  python evaluate_generated_results.py \\")
    print(f"    --input {output_file} \\")
    print(f"    --output {eval_output} \\")
    print(f"    --gold {gold_path} \\")
    print(f"    --corpus {corpus_path}")


if __name__ == "__main__":
    main()
