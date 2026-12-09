#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="/home/macatamo/keshav/v13_orthology_pipeline"
VENV_PY="$ROOT/.venv/bin/python"
DIAMOND="$ROOT/.venv/bin/diamond"
LOG="$ROOT/pipeline_run.log"

exec > >(tee -a "$LOG") 2>&1

echo "========================================================================"
echo " V13 ORTHOLOGY PIPELINE STARTED AT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo " CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'"
echo "========================================================================"

echo ">>> [PHASE 2] V12 Quick-Wins & External Baselines..."
"$VENV_PY" "$ROOT/02_v12_quickwins_and_baselines/run_phase2_quickwins_and_baselines.py" \
  --data_root /home/macatamo/keshav/profiler_testing \
  --diamond_bin "$DIAMOND" \
  --n_workers 40

echo ">>> [PHASE 3] V13-A & V13-B Training (Zero-Leakage)..."
"$VENV_PY" "$ROOT/03_v13_model/train_v13.py" \
  --data_root /home/macatamo/keshav/profiler_testing \
  --diamond_bin "$DIAMOND" \
  --n_workers 40 \
  --epochs 30

echo ">>> [PHASE 4] OrthologyGate Unit Tests..."
"$VENV_PY" -m unittest -v "$ROOT/04_geneloss_orthology_gate/test_orthology_gate.py"
touch "$ROOT/04_geneloss_orthology_gate/PHASE4_DONE"

echo ">>> [PHASE 5] Comprehensive 5-Suite Forensic Evaluation..."
"$VENV_PY" "$ROOT/05_forensic_eval/run_phase5_forensic_eval.py" \
  --data_root /home/macatamo/keshav/profiler_testing \
  --diamond_bin "$DIAMOND" \
  --n_workers 40

echo "========================================================================"
echo " V13 ORTHOLOGY PIPELINE COMPLETED AT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "========================================================================"
