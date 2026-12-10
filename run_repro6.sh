#!/bin/bash
PY=/usr/local/miniconda3/envs/ditto/bin/python
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
cd /root/p2work_v17_43
{
  echo "=== REPRO6 START $(date) ==="
  for s in B A; do
    echo "--- side $s ---"
    timeout 420 $PY $IN/shadow_repro6.py $s
    echo "--- side $s exit=$? ---"
  done
  echo "=== REPRO6 DONE $(date) ==="
} > $OUT/repro6.log 2>&1
tr '\r' '\n' < $OUT/repro6.log | grep -a "STAGE\|side\|Timeout" > $OUT/repro6_stages.txt
touch $OUT/REPRO6_DONE
