# Results

This directory contains the evaluation artifacts used for the reported
RWGBench experiments. It includes compact per-configuration metric outputs.

```text
results/
  gold100_dataset_summary.json
  evaluated_gold100/
    *_generated_eval_results.json
```

The `evaluated_gold100` files contain paper IDs, titles, and metric scores for
each evaluated system configuration. They do not include raw generated related
work text.

LaTeX tables are not tracked as release artifacts. The JSON files are intended
as the stable public output format for downstream analysis and table generation.

The repository does not track raw model generations, API caches, retrieval
indices, logs, or individual human-annotation files. These artifacts can be
regenerated locally when needed.
