#!/usr/bin/env bash
set -euo pipefail

python -m src.evaluate --setting baseline
python -m src.evaluate --setting llm_v1_basic
python -m src.evaluate --setting llm_v2_optimized
python -m src.token_cost_analysis
python -m src.plot_results
