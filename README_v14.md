# p2_biz v14
- 基于 v13 + TASK37：HLSSink 加 audio_delay_ms（config.yaml 设 600ms），补偿引擎管线时延（实测音频超前嘴形 0.5–0.8s）。
- config.yaml 为机器版（ref_closed、imageio ffmpeg 路径），hls.audio_delay_ms: 600。
- tar md5：e8aff118eb16c571aa3347c71b76c6e5（501,760 字节）
- 解密：openssl enc -d -aes-256-cbc -pbkdf2 -in p2_biz_v14.tar.gz.enc -out p2_biz_v14.tar，口令见 transit_pass.txt
- 部署：解压到 /root/p2work_v14，核对 grep audio_delay_ms 与 tts_cache=0，禁跑测试。
