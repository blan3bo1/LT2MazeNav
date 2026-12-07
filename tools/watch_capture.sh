#!/bin/zsh
# Exit when the capture finishes or stalls for 10 minutes.
last=-1; same=0
while true; do
  s=$(curl -s localhost:8766/status) || { echo "server down"; exit 1; }
  d=$(echo $s | python3 -c 'import sys,json;print(json.load(sys.stdin)["done"])')
  echo "$(date +%H:%M) $s"
  [ "$d" -ge 50000 ] && { echo DONE; exit 0; }
  if [ "$d" = "$last" ]; then same=$((same+1)); else same=0; fi
  [ $same -ge 10 ] && { echo STALLED; exit 2; }
  last=$d; sleep 60
done
