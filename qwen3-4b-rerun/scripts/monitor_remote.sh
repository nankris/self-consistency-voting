#!/usr/bin/env bash
if [ -n "${COLAB_SETUP:-}" ]; then source "$COLAB_SETUP"; fi
cd "$(dirname "$0")/.."
for attempt in 1 2 3; do
  if colab exec -s qwen-thinking-voting-oct15 -f scripts/monitor.py --timeout 60 > results/monitor_latest.txt 2>&1; then
    cat results/monitor_latest.txt
    exit 0
  fi
  echo "Monitoring reconnect ${attempt}/3"
done
tail -4 results/monitor_latest.txt
exit 1
