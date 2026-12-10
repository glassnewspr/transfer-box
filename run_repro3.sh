#!/bin/bash
PY=/usr/local/miniconda3/envs/ditto/bin/python
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
cd /root/p2work_v17_43
{
  echo "=== REPRO3 START $(date) ==="
  for v in v20 v21 v22; do
    echo "--- variant $v ---"
    $PY $IN/shadow_repro3.py $v
    echo "--- variant $v exit=$? ---"
  done
  echo "=== REPRO3 DONE $(date) ==="
} > $OUT/repro3.log 2>&1
touch $OUT/REPRO3_DONE
