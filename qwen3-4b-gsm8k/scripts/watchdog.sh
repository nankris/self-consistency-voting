#!/bin/bash
# Stops only qwen-gsm8k-voting if the hard-stop epoch passes. Quiet unless it acts.
set -u
if [ -n "${COLAB_SETUP:-}" ]; then source "$COLAB_SETUP"; fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG=$ROOT/results/watchdog.log
mkdir -p "$ROOT/results"
while true; do
  if [ -f "$ROOT/results/EXPERIMENT_DONE" ]; then
    exit 0
  fi
  if [ -f "$ROOT/results/hard_stop_epoch.txt" ]; then
    hs=$(cat "$ROOT/results/hard_stop_epoch.txt")
    now=$(date +%s)
    if [ "$hs" -gt 0 ] && [ "$now" -ge "$hs" ]; then
      echo "WATCHDOG_STOP qwen-gsm8k-voting now=$now hard=$hs" | tee -a "$LOG"
      colab stop -s qwen-gsm8k-voting >>"$LOG" 2>&1 || true
      exit 0
    fi
  fi
  sleep 30
done
