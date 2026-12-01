# v11 部署包

- 内容：p2_biz 全树，含 TASK33 修复（HLSSink 音频静默泵：无语音时自动补静音，保持音视频时间轴对齐；本地全量 63/63 通过）。
- 基于 v10，config.yaml 已是机器版（ditto 绝对路径、闭口图 ref_closed.jpg、ffmpeg 走 imageio 二进制）。
- tar md5：9dcd26d81348088a3f5f7699b51e8ace
- 加密方式：openssl AES-256-CBC + PBKDF2（口令与之前 v9/v10 相同）。
- 机器侧：解密后解压到 /root/p2work_v11，跑全量测试后做 HLS 联调。
