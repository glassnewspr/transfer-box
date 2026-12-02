p2_biz_v12.tar.gz.enc
- p2_biz_v12.tar md5: 6d9aebf333955f101fb3222651687d9a
- 大小: 983040 字节
- 内容: v11 + TASK34/34B 首帧锚定 HLSSink（音频时钟锚定首帧、静音按帧数/fps 补）+ TASK34C/D 验收测试（分片直读、按帧喂音频、断言 0.1s+1e-9）
- config.yaml: 机器版（与 v10/v11 相同：ref_closed.jpg、imageio ffmpeg 路径）
- 部署后：清 data/tts_cache 再启动；不要在部署树内跑测试
