#!/bin/bash
# 56C fresh standby 影子实测全程（机器上跑）：lifecycle A/B -> pause A/B -> contention
PY=/usr/local/miniconda3/envs/ditto/bin/python
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
mkdir -p "$OUT"
cd /root/p2work_v17_43
{
  echo "=== START $(date) ==="
  $PY $IN/shadow_fresh.py lifecycle --side A --reps 15 --out $OUT
  $PY $IN/shadow_fresh.py lifecycle --side B --reps 15 --out $OUT
  $PY $IN/shadow_fresh.py pause --side A --pauses 0,30,120,300 --reps 3 --out $OUT
  $PY $IN/shadow_fresh.py pause --side B --pauses 0,30,120,300 --reps 3 --out $OUT
  $PY $IN/shadow_fresh.py contention --out $OUT
  echo "=== ALL DONE $(date) ==="
} > $OUT/run.log 2>&1
touch $OUT/DONE
