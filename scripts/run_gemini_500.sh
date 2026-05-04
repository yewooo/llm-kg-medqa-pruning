#!/usr/bin/env bash
set -euo pipefail

python -m src.evaluate --setting baseline --split dev --max-samples 500
python -m src.evaluate --setting llm_v1_basic --split dev --max-samples 500
python -m src.evaluate --setting llm_v2_optimized --split dev --max-samples 500
python -m src.token_cost_analysis
python -m src.plot_results
