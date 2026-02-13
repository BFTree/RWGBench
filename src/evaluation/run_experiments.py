"""
Generate related work sections for all test papers.

Step 1: build/load retrieval index
Step 2: generate with the chosen baseline
Step 3: save results (evaluation is done separately via evaluate_generated_results.py)
"""

import sys
sys.path.append('..')

import json
import argparse
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

from data.load_data import DataLoader
from retrieval.dense_retriever import DenseRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.oracle_retriever import OracleRetriever
from baselines.llm_rag_baseline import LLM_RAG_Baseline
from baselines.workflow_baseline import WorkflowBaseline
from baselines.direct_baseline import DirectBaseline
from utils.citation_extractor import CitationExtractor


def setup_data(data_dir: str):
    loader = DataLoader(data_dir)
    corpus = loader.load_corpus()
    loader.load_gold_papers()
    test_papers = loader.get_gold_papers()
    return corpus, test_papers, loader


def setup_retrieval(corpus, index_dir: str, retrieval_type: str):
    if retrieval_type == "oracle":
        return OracleRetriever()

    index_path = Path(index_dir).resolve()
    index_path.mkdir(parents=True, exist_ok=True)

    if retrieval_type == "dense":
        retriever = DenseRetriever(model_name="BAAI/bge-large-en-v1.5")
        index_name = "dense_index_bge_large"
        if (index_path / f"{index_name}_embeddings.npy").exists():
            retriever.load_index(str(index_path / index_name))
        else:
            retriever.build_index(corpus, save_path=str(index_path / index_name))

    elif retrieval_type == "bm25":
        retriever = BM25Retriever(cache_dir=str(index_path))
        if not retriever.load_index():
            retriever.build_index(corpus, save_cache=True)

    else:
        raise ValueError(f"Unknown retrieval type: {retrieval_type}")

    return retriever


def generate_baseline(baseline, test_papers, corpus, output_file: str, is_oracle: bool = False):
    citation_extractor = CitationExtractor()
    results = []
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    for paper in tqdm(test_papers, desc="Generating"):
        try:
            if is_oracle and hasattr(baseline, 'retriever'):
                if hasattr(baseline.retriever, 'set_paper_context'):
                    baseline.retriever.set_paper_context(paper)

            generated, retrieved_papers = baseline.generate(
                paper, k=50, return_retrieved=True, max_tokens=2048
            )

            if not generated or not generated.strip():
                print(f"Warning: empty generation for paper {paper['paper_id']}")
                generated = "[Generation failed]"

            citation_numbers, gen_citations = citation_extractor.extract_and_map(
                generated, retrieved_papers
            )

            results.append({
                'paper_id': paper['paper_id'],
                'title': paper['title'],
                'generated_related_work': generated,
                'reference_related_work': paper['related_work'],
                'generated_citations': gen_citations,
                'reference_citations': paper['citations'],
                'retrieved_papers': retrieved_papers,
                'extracted_citation_numbers': citation_numbers,
            })

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        except Exception as e:
            print(f"Error on paper {paper['paper_id']}: {e}")
            import traceback
            traceback.print_exc()

    print(f"Done: {len(results)}/{len(test_papers)} papers → {output_file}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run related work generation experiments")
    parser.add_argument('--data_dir',    type=str, default='../../data')
    parser.add_argument('--index_dir',   type=str, default='../index')
    parser.add_argument('--results_dir', type=str, default='../results')
    parser.add_argument('--retrieval',   type=str, default='bm25',
                        choices=['dense', 'bm25', 'oracle', 'none'])
    parser.add_argument('--llm',         type=str, default='deepseek-chat',
                        choices=['deepseek-chat', 'llama', 'qwen'])
    parser.add_argument('--baseline',    type=str, default='rag',
                        choices=['rag', 'workflow', 'direct'])

    args = parser.parse_args()

    if args.baseline == 'direct':
        args.retrieval = 'none'

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    corpus, test_papers, loader = setup_data(args.data_dir)

    retriever = None
    if args.retrieval != 'none':
        retriever = setup_retrieval(corpus, args.index_dir, args.retrieval)

    if args.baseline == 'direct':
        baseline = DirectBaseline(llm_model=args.llm, corpus=corpus)
    elif args.baseline == 'workflow':
        baseline = WorkflowBaseline(retriever, llm_model=args.llm, corpus=corpus)
    else:
        baseline = LLM_RAG_Baseline(retriever, llm_model=args.llm, corpus=corpus)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = results_dir / f"{args.llm}_{args.baseline}_{args.retrieval}_{timestamp}_generated.json"

    generate_baseline(baseline, test_papers, corpus, str(output_file), is_oracle=(args.retrieval == 'oracle'))


if __name__ == "__main__":
    main()
