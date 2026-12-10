#!/bin/bash
# re-setup 验证：先在机器上用 edge-tts 生成一句语音并转 16k wav，再跑各变体
PY=/usr/local/miniconda3/envs/ditto/bin/python
FF=/usr/local/miniconda3/envs/ditto/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2
IN=/root/shadow_fresh_in
OUT=/root/shadow_fresh_out
cd /root/p2work_v17_43
{
  echo "=== REPRO2 START $(date) ==="
  edge-tts --voice zh-CN-XiaoxiaoNeural --text "这款面霜的质地非常轻薄，吸收特别快，夏天用也不会觉得油腻" --write-media /tmp/utt.mp3
  $FF -y -v error -i /tmp/utt.mp3 -ar 16000 -ac 1 /tmp/utt.wav
  ls -la /tmp/utt.wav
  for v in v8 v10 v12 v13; do
    echo "--- variant $v ---"
    $PY $IN/shadow_repro2.py $v
    echo "--- variant $v exit=$? ---"
  done
  echo "=== REPRO2 DONE $(date) ==="
} > $OUT/repro2.log 2>&1
touch $OUT/REPRO2_DONE
