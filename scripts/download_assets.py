#!/usr/bin/env python3
"""Download RWGBench data and model artifacts from Hugging Face."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_DATASET_REPO = "Anonymous2876/RWGBench"
DEFAULT_MODEL_REPO = "Anonymous2876/rwgbench-citation-frame-classifier"

DATA_FILES = [
    "papers.json",
    "corpus.json",
    "gold100_papers.json",
]

MODEL_FILES = [
    "added_tokens.json",
    "config.json",
    "label_map.json",
    "metrics.json",
    "model.safetensors",
    "rwgb_classifier_config.json",
    "special_tokens_map.json",
    "spm.model",
    "thresholds.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def download_snapshot(repo_id, repo_type, local_dir, allow_patterns):
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_type} repo {repo_id} -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )
    print(f"Finished {repo_type} download: {local_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Download RWGBench data and citation-frame model artifacts."
    )
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--model-dir",
        default="models/citation_frame_multicite",
        help="Local directory for the MultiCite citation-frame classifier.",
    )
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    if not args.skip_data:
        download_snapshot(
            repo_id=args.dataset_repo,
            repo_type="dataset",
            local_dir=args.data_dir,
            allow_patterns=DATA_FILES,
        )

    if not args.skip_model:
        download_snapshot(
            repo_id=args.model_repo,
            repo_type="model",
            local_dir=args.model_dir,
            allow_patterns=MODEL_FILES,
        )

    print("\nAssets are ready.")
    print(f"  data:  {Path(args.data_dir).resolve()}")
    print(f"  model: {Path(args.model_dir).resolve()}")


if __name__ == "__main__":
    main()
