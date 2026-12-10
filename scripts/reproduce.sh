#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-test}" in
  test)
    python baseline.py selftest
    python agent.py selftest            
    ;;
  baselines)
    for s in 0 1 2 3 4; do
      python baseline.py run --data-dir data --out "results_seed${s}" --seed "${s}"
    done
    python baseline.py report --results "results_seed*" --data-dir data --out report
    ;;
  agent)
    : "${GEMINI_API_KEY:?Set GEMINI_API_KEY first (export GEMINI_API_KEY=...). Never commit it.}"
    python agent.py compare --data-dir data --out results_agent
    python agent.py report --out results_agent
    ;;
  demo)
    python agent.py demo --data-dir data --out results_agent --seed 0 --n 10
    ;;
  shap)
    python shap_analysis.py --data-dir data --agent-dir results_agent --out results_shap
    ;;
  *)
    echo "usage: bash scripts/reproduce.sh {test|baselines|agent|demo|shap}" >&2
    exit 1
    ;;
esac
