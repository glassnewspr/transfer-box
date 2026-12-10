#!/bin/bash
PY=/usr/local/miniconda3/envs/ditto/bin/python
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
cd /root/p2work_v17_43
{
  echo "=== P0 START $(date) ==="
  for v in soak dual entryA entryB idle300; do
    echo "--- variant $v $(date) ---"
    timeout 1200 $PY $IN/shadow_p0.py $v
    echo "--- variant $v exit=$? ---"
    tr '\r' '\n' < $OUT/p0.log | grep -a "STAGE\|variant" > $OUT/p0_stages.txt
  done
  echo "=== P0 DONE $(date) ==="
} > $OUT/p0.log 2>&1
tr '\r' '\n' < $OUT/p0.log | grep -a "STAGE\|variant" > $OUT/p0_stages.txt
touch $OUT/P0_DONE
