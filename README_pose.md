# pose 实验包（TASK40 多姿势底图切换 + v17 联调用）
- 文件：p2_biz_pose.tar.gz.enc（openssl AES-256-CBC + PBKDF2，口令同既往）
- 明文 tar：p2_biz_pose.tar，8,867,840 字节，md5 0fedc06b8acbf2e0556f2c0a519ba7f6
- 内容：p2_biz_v17 全树（含 demo/pose_switch_test.py、data/gestures 四条切片、data/poses/pose_b.jpg 与 pose_c.jpg）
- config：机器版（ref_closed、audio_delay_ms 600）+ 顶层 ditto 段（sampling_timesteps 30、utterance_fade_out_ms 0）
- 机器部署目录：/root/p2work_pose（新建，禁止覆盖 p2work_v16）
- 部署后禁止在部署树内跑 unittest（防 TTS 缓存污染）
