# RWGBench

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/Anonymous2876/RWGBench)

RWGBench is a benchmark for evaluating **related work generation** as a citation-centric scholarly positioning task. It focuses on whether a system can select, organize, and frame prior work in a way that supports the target paper, rather than only producing fluent text that resembles a reference section.

The benchmark supports end-to-end retrieval-augmented generation and diagnostic evaluation under BM25, dense retrieval, and oracle citation settings.

## Release Contents

- This GitHub repository contains evaluation code, reported metric outputs, and reference implementations for Direct, RAG, and Workflow generation.
- The Hugging Face dataset release provides the peer-reviewed 100-paper evaluation split, the 40,108-paper source collection, and the 1,091,394-document retrieval corpus.
- The evaluation covers citation selection, soft citation recall, citation support, citation organization, positioning structure, citation framing, text similarity, and optional LLM-as-Judge writing quality.

## Assets

The GitHub repository does not track dataset JSON files or model checkpoints.
Download the released dataset and citation-frame classifier before running
generation or evaluation scripts:

```bash
python scripts/download_assets.py
```

This creates the following local layout:

```text
data/
  papers.json
  corpus.json
  gold100_papers.json
models/
  citation_frame_multicite/
    config.json
    model.safetensors
    tokenizer.json
    thresholds.json
    ...
```

You can skip either part when needed:

```bash
python scripts/download_assets.py --skip-model
python scripts/download_assets.py --skip-data
```

Expected data files:

| File | Description |
|---|---|
| `papers.json` | Source paper collection with parsed sections and citation metadata. |
| `corpus.json` | Retrieval corpus. Each row contains `doc_id`, `title`, and `abstract`. |
| `gold100_papers.json` | Peer-reviewed 100-paper evaluation split with author-written related work and covered reference citations. |

`gold100_papers.json` fields:

| Field | Description |
|---|---|
| `paper_id` | Target paper identifier. |
| `title` | Target paper title. |
| `abstract` | Target paper abstract. |
| `introduction` | Target paper introduction. |
| `related_work` | Author-written related work section used as the reference. |
| `citations` | Corpus `doc_id`s cited in the reference related work. |
| `peer_review` | Metadata for peer-reviewed venue matching when available. |

Licensing note: arXiv papers use heterogeneous licenses. The release separates code from document-derived content and redistributes text only when permitted. Otherwise, identifiers, metadata, and citation identifiers are provided through the dataset release.

## Installation

```bash
git clone https://github.com/BFTree/RWGBench.git
cd RWGBench
pip install -r requirements.txt
python scripts/download_assets.py
```

For dense retrieval, the default encoder is `BAAI/bge-large-en-v1.5`. You can override model locations with:

```bash
export RWGBENCH_BGE_PATH=/path/to/bge-large-en-v1.5
export RWGBENCH_LLAMA_PATH=/path/to/Meta-Llama-3.1-8B-Instruct
export RWGBENCH_QWEN_PATH=/path/to/Qwen2.5-7B-Instruct
```

## Output Format

Evaluate a system by writing a JSON array where each item has:

| Field | Type | Description |
|---|---|---|
| `paper_id` | int | Must match a target in `gold100_papers.json`. |
| `generated_related_work` | str | Generated related work section with inline citation markers such as `[1]`. |
| `retrieved_papers` | list | Ordered candidate list supplied to the generator. Citation marker `[i]` maps to `retrieved_papers[i-1]`. Each item should include `doc_id`, `title`, and `abstract`. |

Citation evaluation is deterministic when `retrieved_papers` with `doc_id` is supplied. Title matching is retained only as a compatibility fallback for legacy outputs.

## Evaluation

```bash
cd src/evaluation
python evaluate_generated_results.py \
  --input  ../../results/your_results.json \
  --output ../../results/your_eval.json \
  --gold   ../../data/gold100_papers.json \
  --corpus ../../data/corpus.json
```

To compute Citation Frame Alignment (CFA) with the released MultiCite-based classifier, pass either the Hugging Face model id:

```bash
python evaluate_generated_results.py \
  --input  ../../results/your_results.json \
  --output ../../results/your_eval.json \
  --gold   ../../data/gold100_papers.json \
  --corpus ../../data/corpus.json \
  --citation-frame-model-path Anonymous2876/rwgbench-citation-frame-classifier
```

or the local path created by `scripts/download_assets.py`:

```bash
python evaluate_generated_results.py \
  --input  ../../results/your_results.json \
  --output ../../results/your_eval.json \
  --gold   ../../data/gold100_papers.json \
  --corpus ../../data/corpus.json \
  --citation-frame-model-path ../../models/citation_frame_multicite
```

If no citation-frame classifier is provided, the evaluator uses a lightweight rule-based fallback for smoke tests. Paper-level CFA scores should be reproduced with the trained classifier.

## Metrics

RWGBench reports independent metrics, not a weighted aggregate score.

| Group | Metric keys | What they measure |
|---|---|---|
| Citation Quality | `citation_precision`, `citation_recall`, `citation_f1` | Exact overlap with the author citation set. |
| Citation Quality | `soft_citation_precision`, `soft_citation_recall`, `soft_citation_f1` | NLI-based partial credit for topically compatible alternative citations. |
| Citation Quality | `citation_context_score` | NLI-based support between cited-paper abstracts and citation contexts. |
| Citation Quality | `citation_topic_score` | SciBERT abstract similarity between target and cited papers, reported as a diagnostic topicality signal. |
| Citation Organization | `citation_density`, `unique_citation_ratio` | Citation allocation and distribution across the generated section. |
| Citation Framing | `rwss` | Positioning Structure Similarity, implemented as ordered content-block soft LCS alignment. |
| Citation Framing | `citation_frame_alignment` | Macro frame-count F1 over MultiCite citation-function labels. |
| Text Quality | `rouge_l_f1`, `bertscore_f1` | Reference-relative lexical and semantic text similarity. |
| Text Quality | `llm_overall` | Optional LLM-as-Judge writing-quality score focused on coherence, organization, fluency, and academic style. |

LLM-as-Judge is an optional writing-quality scorer. Citation, organization,
and framing metrics do not require it.

## Python API

```python
from src.evaluation.single_paper_evaluator import SinglePaperEvaluator

evaluator = SinglePaperEvaluator(
    gold_papers_path="data/gold100_papers.json",
    corpus_path="data/corpus.json",
    use_llm_judge=False,
    citation_frame_model_path="Anonymous2876/rwgbench-citation-frame-classifier",
)

result = evaluator.evaluate(
    paper_id=123,
    generated_text="Prior work has studied retrieval-augmented generation [1].",
    citation_list=[10001],  # citation_list[i] maps to marker [i+1]
)

print(result["scores"])
```

## Running Baselines

```bash
cd src/evaluation

python run_experiments.py \
  --data_dir ../../data \
  --gold_file gold100_papers.json \
  --baseline rag \
  --retrieval bm25 \
  --llm gpt55
```

Supported baselines:

| Baseline | Description |
|---|---|
| `direct` | Generate from the target paper only, without retrieved papers. |
| `rag` | Standard retrieve-then-generate baseline. |
| `workflow` | Theme planning, retrieval, coverage checking, and iterative refinement. |

Supported retrieval settings:

| Retrieval | Description |
|---|---|
| `bm25` | Sparse retrieval with BM25. |
| `dense` | Dense retrieval with BGE-large and FAISS. |
| `oracle` | Uses the reference citation set as the candidate list to isolate generation-level failures. |
| `none` | Used by the direct baseline. |

Supported generators:

| Generator | Configuration |
|---|---|
| `gpt55` | Uses the standard OpenAI SDK. Set `OPENAI_API_KEY`, optionally `OPENAI_BASE_URL`, and use `OPENAI_MODEL=gpt-5.5` if your endpoint needs an explicit model override. |
| `gpt5` | Uses the standard OpenAI SDK. Set `OPENAI_API_KEY`; optional `OPENAI_BASE_URL` and `OPENAI_MODEL`. |
| `deepseek` | Uses the same OpenAI-compatible API configuration. Set `OPENAI_MODEL=deepseek-chat` and an appropriate `OPENAI_BASE_URL` when needed. |
| `llama` | Set `RWGBENCH_LLAMA_PATH` or use the default Hugging Face repo id. |
| `qwen` | Set `RWGBENCH_QWEN_PATH` or use the default Hugging Face repo id. |

Example OpenAI-compatible configuration:

```bash
export OPENAI_API_KEY="your_api_key"
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"  # optional
export OPENAI_MODEL="gpt-5.5"                                      # optional
```

GPT-5.5 results are included in the paper as a frontier generator check under matched retrieval settings. Additional frontier-generator runs can be added using the same command-line interface.

## Reported Results

The repository includes compact evaluated result files under
`results/evaluated_gold100/`. These JSON files contain per-paper metric scores
for the reported system configurations and can be loaded directly for custom
analysis or table generation.

## Repository Hygiene

Large generated outputs, API caches, retrieval indices, model checkpoints, and the full corpus are intentionally not stored in GitHub. Use Hugging Face or local storage for those artifacts.

## License

This code is released under the MIT License. Dataset redistribution is governed by the licenses of the underlying source documents.
