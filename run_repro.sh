#!/bin/bash
# segfault 最小复现 + 喂语音达标测试：每个变体独立进程
PY=/usr/local/miniconda3/envs/ditto/bin/python
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
cd /root/p2work_v17_43
{
  echo "=== REPRO START $(date) ==="
  ls -la /root/p2work_v17_43/tts_cache/ 2>/dev/null | head -8
  for v in v1 v2 v3 v4 v6 v7; do
    echo "--- variant $v ---"
    $PY $IN/shadow_repro.py $v
    echo "--- variant $v exit=$? ---"
  done
  echo "=== REPRO DONE $(date) ==="
} > $OUT/repro.log 2>&1
touch $OUT/REPRO_DONE
