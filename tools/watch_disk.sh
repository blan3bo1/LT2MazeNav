#!/bin/zsh
# Pause the capture (stop the server; Studio just waits and retries) if free disk space drops below a limit.
LIMIT_GB=${1:-5}
while pgrep -f capture_server.py >/dev/null; do
  free=$(df -g . | awk 'NR==2{print $4}')
  echo "$(date +%H:%M) free=${free}G renders=$(du -sm data/renders_v3 | cut -f1)M"
  if [ "$free" -lt "$LIMIT_GB" ]; then pkill -f capture_server.py; echo "LOW DISK: capture paused"; exit 3; fi
  sleep 120
done
echo "capture server gone"
