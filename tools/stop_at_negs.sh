#!/bin/zsh
# Stop the capture once enough negative (outside-the-maze) shots exist.
N=${1:-1500}
while true; do
  n=$(grep -c '"kind": "neg"' data/renders_v3/labels.jsonl)
  [ "$n" -ge "$N" ] && { echo "negatives=$n"; exit 0; }
  sleep 10
done
