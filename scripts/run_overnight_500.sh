#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs/run
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="logs/run/overnight_500_${STAMP}.log"

echo "Overnight run started at $(date)" | tee "$LOG"
echo "Writing log to $LOG" | tee -a "$LOG"

run_step() {
  local name="$1"
  shift
  echo "" | tee -a "$LOG"
  echo "===== ${name} started at $(date) =====" | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
  echo "===== ${name} finished at $(date) =====" | tee -a "$LOG"
}

run_step "baseline_500" python -m src.evaluate --setting baseline --split dev --max-samples 500
run_step "gemini_v1_basic_500" python -m src.evaluate --setting llm_v1_basic --split dev --max-samples 500
run_step "gemini_v2_optimized_500" python -m src.evaluate --setting llm_v2_optimized --split dev --max-samples 500
run_step "token_cost_analysis" python -m src.token_cost_analysis
run_step "plot_results" python -m src.plot_results
run_step "v1_threshold_sweep_500" python -m src.threshold_sweep --setting llm_v1_basic --split dev --max-samples 500
run_step "v2_threshold_sweep_500" python -m src.threshold_sweep --setting llm_v2_optimized --split dev --max-samples 500

echo "" | tee -a "$LOG"
echo "Overnight run completed at $(date)" | tee -a "$LOG"
