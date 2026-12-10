#!/bin/bash
PY=/usr/local/miniconda3/envs/ditto/bin/python
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
cd /root/p2work_v17_43
{
  echo "=== REPRO4 START $(date) ==="
  for v in v30 v31; do
    echo "--- variant $v ---"
    $PY $IN/shadow_repro4.py $v
    echo "--- variant $v exit=$? ---"
  done
  echo "=== REPRO4 DONE $(date) ==="
} > $OUT/repro4.log 2>&1
touch $OUT/REPRO4_DONE
