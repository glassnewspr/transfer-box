# v13 部署说明

- 包：p2_biz_v13.tar.gz.enc（openssl AES-256-CBC + PBKDF2 加密），解开后 p2_biz_v13.tar
- tar md5：6254ad058fb95b1c0dd32ef536773331（460800 字节）
- 内容：p2_biz 全树，config.yaml 已是机器版（参考图 /root/ref_closed.jpg、ffmpeg 为 imageio 路径、hls.ffmpeg_path 为空）；data/tts_cache 为空目录。
- 与 v12 的唯一代码差异：livebiz/ditto_engine.py 的 TASK35 修复（流式窗口首块累积满窗再喂，修每句开口约 0.5 秒闭嘴）。
- 部署：解压到 /root/p2work_v13；部署树内禁止跑任何测试（防假 TTS 污染缓存）；起流前确认 tts_cache 为空或仅有真 TTS 生成的缓存。
