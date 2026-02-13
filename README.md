# RWGBench

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-BFTree%2FRWGBench-yellow)](https://huggingface.co/datasets/BFTree/RWGBench)

Welcome to the official repository for RWGBench. RWGBench is a benchmark and dataset for evaluating related work generation (RWG) in the computer science domain.

RWGBench provides a comprehensive resource for evaluating RWG systems through both a large-scale dataset and a fully automated evaluation framework. Unlike benchmarks that rely on surface-level text similarity, RWGBench evaluates **scholarly positioning** and citation decision-making — whether a system correctly identifies and situates the relevant literature.

## Overview

An RWG system operating on RWGBench must:

- **Retrieve**: Identify relevant papers from a corpus of over 1 million articles.
- **Generate**: Produce a coherent related work section with proper inline citations.
- **Position**: Accurately reflect the scholarly context of the target paper.

The benchmark includes 100 carefully curated test papers with gold-standard related work sections, drawn from a pool of 40,108 CS papers on arXiv.

## Data Release

The complete dataset is available on [Hugging Face](https://huggingface.co/datasets/BFTree/RWGBench):

| File | Size | Description |
|------|-----:|-------------|
| `papers.json` | 40,108 | CS papers (arXiv 2020–2025) with full text and citation lists |
| `corpus.json` | 1,091,394 | Retrieval corpus — title and abstract per paper |
| `gold100_papers.json` | 100 | Quality-filtered test set with gold related work sections |

**`corpus.json`** — the retrieval corpus. Each entry is a candidate paper:

| Field | Description |
|---|---|
| `doc_id` | Unique identifier for retrieval and citation mapping |
| `title` | Title of the paper |
| `abstract` | Abstract of the paper |

**`gold100_papers.json`** — the test set. Each entry is a target paper:

| Field | Description |
|---|---|
| `paper_id` | Unique identifier |
| `title` | Title of the paper |
| `abstract` | Abstract |
| `introduction` | Introduction section |
| `related_work` | Gold related work section |
| `citations` | List of `doc_id`s from `corpus.json` cited in the related work |
| `overall_score` | GLM-4 quality rating (0–100) used for test set filtering |

## Installation

```bash
git clone https://github.com/your-repo/RWGBench
cd RWGBench
pip install -r requirements.txt
```

## Evaluation

### Output Format

Prepare your system's output as a JSON array. Each entry must contain:

| Field | Type | Description |
|---|---|---|
| `paper_id` | int | Must match an entry in `gold100_papers.json` |
| `generated_related_work` | str | Generated text with inline citations `[1]`, `[2]`, etc. |
| `retrieved_papers` | list | Citation pool — `[i]` in the text maps to `retrieved_papers[i-1]`; each item requires `doc_id` (int), optionally `title` and `abstract` |

`[i]` in the generated text maps to `retrieved_papers[i-1]`. If `doc_id` is unavailable, `title` is used for fuzzy matching against the corpus. See `results/deepseek_rag_bm25_20260115_020029_generated.json` for a concrete example.

### Command-line Evaluation

```bash
cd src/evaluation
python evaluate_generated_results.py \
  --input  your_results.json \
  --output your_eval.json \
  --gold   ../../data/gold100_papers.json \
  --corpus ../../data/corpus.json
```

Arguments:

| Argument | Description |
|---|---|
| `--input` | Path to your generated results JSON |
| `--output` | Path to save evaluation scores |
| `--gold` | Path to `gold100_papers.json` |
| `--corpus` | Path to `corpus.json` (enables CSC, TRT, and title matching) |
| `--llm-judge` | Enable LLM-as-Judge scores |
| `--llm-model` | Model name passed to the API for judging (e.g. `deepseek-v3`) |

### Python API

For integration into custom pipelines, use `SinglePaperEvaluator`:

```python
from src.evaluation.single_paper_evaluator import SinglePaperEvaluator

evaluator = SinglePaperEvaluator(
    gold_papers_path="data/gold100_papers.json",
    corpus_path="data/corpus.json",
    use_llm_judge=False,       # set True to include LLM-as-Judge scores
    llm_model="deepseek-v3",   # any OpenAI-compatible model name
)

result = evaluator.evaluate(
    paper_id=...,         # int
    generated_text=...,   # str, text with [1], [2], ... citations
    citation_list=[...],  # list of doc_id (int) or title (str); index i → [i+1]
)
```

`result["scores"]` contains:

| Key | Dimension |
|---|---|
| `citation_precision`, `citation_recall`, `citation_f1`, `csc`, `trt` | Citation Appropriateness |
| `cd`, `cdb` | Citation Organization |
| `pss` | Structural Coherence |
| `rouge_l_f1`, `bertscore_f1` | Text Quality |
| `llm_coherence`, `llm_fluency`, `llm_academic`, `llm_overall` | LLM-as-Judge (if enabled) |

To aggregate scores across multiple papers:

```python
all_results = [evaluator.evaluate(...) for ...]
aggregated = evaluator.aggregate_results(all_results)
evaluator.print_summary(aggregated)
```

## Baselines

We provide implementations of three baselines in `src/baselines/`, evaluated across three retrievers. Pre-computed results for DeepSeek-Chat, Llama 3.1, and Qwen 2.5 are in `results/`.

| Baseline | Retriever | Description |
|---|---|---|
| `rag` | `bm25` / `dense` / `oracle` | Retrieve-then-generate |
| `workflow` | `bm25` / `dense` / `oracle` | Plan → retrieve → refine → generate |
| `direct` | — | No retrieval; generation from paper text only |

`oracle` uses ground-truth citations as the retrieval pool and serves as an upper bound.

To reproduce:

```bash
export API_KEY="your-key"   # for deepseek-chat; llama/qwen load from HuggingFace

cd src/evaluation
python run_experiments.py --baseline rag --retrieval bm25 --llm deepseek-chat
# --llm: deepseek-chat | llama | qwen
# --retrieval: bm25 | dense | oracle | none
```

Output is saved to `results/<llm>_<baseline>_<retrieval>_<timestamp>_generated.json` and can be evaluated with the command above.

## License

This project is licensed under the MIT License.
