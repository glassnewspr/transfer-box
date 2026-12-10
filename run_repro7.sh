#!/bin/bash
PY=/usr/local/miniconda3/envs/ditto/bin/python
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
cd /root/p2work_v17_43
{
  echo "=== REPRO7 START $(date) ==="
  for v in idle utter contention; do
    echo "--- variant $v ---"
    timeout 420 $PY $IN/shadow_repro7.py $v
    echo "--- variant $v exit=$? ---"
  done
  echo "=== REPRO7 DONE $(date) ==="
} > $OUT/repro7.log 2>&1
tr '\r' '\n' < $OUT/repro7.log | grep -a "STAGE\|variant" > $OUT/repro7_stages.txt
touch $OUT/REPRO7_DONE
