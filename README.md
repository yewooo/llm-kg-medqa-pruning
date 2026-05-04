# LLM-Enhanced Knowledge Graph Reasoning for Medical Question Answering

This repository implements a research-oriented prototype for adding an LLM-based semantic graph pruning stage to QA-GNN-style medical question answering.

The project uses the preprocessed MedQA-USMLE files released with [QA-GNN](https://github.com/michiyasunaga/qagnn). QA-GNN already extracts one KG subgraph for each question-answer pair. This project inserts a semantic pruning module after that retrieval step and before graph reasoning.

## Architecture

```text
MedQA-USMLE question + answer choices
        |
        v
QA-GNN preprocessed KG subgraph (.graph.adj.pk)
        |
        v
LLM semantic node relevance scoring
        |
        v
Pruned KG subgraph
        |
        v
QA-GNN-style scoring and evaluation
```

The first runnable baseline in this repo is a lightweight QA-GNN-style proxy scorer. It is intended for controlled comparison of original versus pruned subgraphs. It does not claim to reproduce the full QA-GNN neural model.

## Data Used

Expected data layout:

```text
data_preprocessed_biomed/
  medqa_usmle/
    statement/
      train.statement.jsonl
      dev.statement.jsonl
      test.statement.jsonl
    grounded/
      train.grounded.jsonl
      dev.grounded.jsonl
      test.grounded.jsonl
    graph/
      train.graph.adj.pk
      dev.graph.adj.pk
      test.graph.adj.pk
  ddb/
    vocab.txt
    ddb_names.json
    ddb_relas.json
    ent_emb.npy
```

Important files:

- `statement/*.jsonl`: question stem, answer choices, correct answer.
- `grounded/*.jsonl`: grounded question and answer entities.
- `graph/*.graph.adj.pk`: QA-GNN extracted subgraphs. Each entry is one question-answer pair.
- `ddb/vocab.txt`: concept id to biomedical entity name.
- `ddb/ent_emb.npy`: entity embeddings for future stronger baselines.

For a 4-choice split, `graph/*.pk` has roughly `4 * number_of_questions` entries.

## Experiment Settings

The framework supports three settings:

```text
baseline
  Use QA-GNN extracted subgraphs without pruning.

llm_v1_basic
  Use a direct relevance scoring prompt.

llm_v2_optimized
  Use calibrated graph-pruning instructions, stricter JSON constraints,
  question-first relevance scoring, and threshold tuning.
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

If you only want to inspect pickle metadata without loading scipy objects, run:

```bash
python scripts/inspect_qagnn_pk.py data_preprocessed_biomed/medqa_usmle/graph/dev.graph.adj.pk
```

## Run

Run a small dev experiment, controlled by `config.yaml`:

```bash
python -m src.evaluate --setting baseline --split dev --max-samples 25
python -m src.evaluate --setting llm_v1_basic --split dev --max-samples 25
python -m src.evaluate --setting llm_v2_optimized --split dev --max-samples 25
```

Run all configured experiments:

```bash
bash scripts/run_all.sh
```

By default, `llm.mode` is `mock`, so the pipeline works without API access. To use Gemini, set:

```bash
export GEMINI_API_KEY=...
```

and update `config.yaml`:

```yaml
llm:
  mode: gemini
  model: gemini-2.5-flash-lite
```

To use OpenAI instead, set:

```bash
export OPENAI_API_KEY=...
```

and update `config.yaml`:

```yaml
llm:
  mode: openai
```

## Outputs

Each setting writes to:

```text
experiments/{setting}/
  predictions_dev.csv
  pruning_statistics_dev.csv
  token_usage_dev.csv
  metrics.json
```

Aggregated outputs:

```text
results/
  accuracy_comparison.csv
  pruning_statistics.csv
  token_cost_comparison.csv
  plots/
```

## Current Limitations

- The baseline scorer is a reproducible proxy, not the original trained QA-GNN model.
- LLM pruning may remove useful bridge nodes if the threshold is too high.
- The OpenAI mode requires network access and an API key.
- The graph adapter loads QA-GNN pickle files, which require `scipy` because adjacency matrices are scipy sparse objects.
- The pruned graph exporter is an integration artifact and has not been validated with the original QA-GNN checkpoint environment.

## Research Claim

This project does not hard-code or assume an accuracy improvement. It measures whether LLM semantic pruning reduces graph size, preserves mandatory grounded entities, lowers noise sensitivity, and changes answer prediction behavior under controlled experiments.
