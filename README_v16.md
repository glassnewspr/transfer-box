# v16 部署说明

- 内容：p2_biz_v16.tar（460,800 字节，md5 4a759e6fda8f02c55961b3c4ea768053）+ 本说明。
- 代码 = v15（v14 + TASK38 两开关），与 v15 的唯一差异是 config.yaml 已写入生产配方：
  - 顶层 ditto 段：utterance_fade_out_ms: 0（淡出关，用户目视否决：150 无改善、250 更差）
  - sampling_timesteps: 30（用户目视拍板「可以」；静音段嘴部不安定量 0.22，对比步数 10 的 0.41）
  - hls.audio_delay_ms: 600（v14 起既有）、参考图 /root/ref_closed.jpg（既有）
- 部署：解压到 /root/p2work_v16，禁止在部署树内跑测试；起流前确认 data/tts_cache 为空或真缓存。
- 回退：v14 保持冻结（/root/p2work_v14 + p2_biz_v14.tar），随时可切回。
