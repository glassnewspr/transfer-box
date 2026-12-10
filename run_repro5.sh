#!/bin/bash
PY=/usr/local/miniconda3/envs/ditto/bin/python
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
cd /root/p2work_v17_43
{
  echo "=== REPRO5 START $(date) ==="
  timeout 600 $PY $IN/shadow_repro5.py v32
  echo "--- variant v32 exit=$? ---"
  echo "=== REPRO5 DONE $(date) ==="
} > $OUT/repro5.log 2>&1
tr '\r' '\n' < $OUT/repro5.log | grep -a "STAGE\|variant\|Timeout\|File \"" > $OUT/repro5_stages.txt
touch $OUT/REPRO5_DONE
