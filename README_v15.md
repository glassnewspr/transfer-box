# v15 — A/B 实验版（TASK38，基于 v14）

- 来源：本地 p2_biz_v15（v14 副本 + TASK38 两项 config 开关）。
- 机器 config 已换（ref_closed、imageio ffmpeg 路径、audio_delay_ms: 600 均与 v14 一致）。
- 两开关默认关闭：ditto.utterance_fade_out_ms: 0、ditto.sampling_timesteps: null，关闭时行为与 v14 一致。
- 测试：本地 71/71 全绿（v14 基线 66 项 + TASK38 新增 5 项）。
- tar md5: f1315db7854b978afddde57587e2872b
- 解密口令与此前各版相同（机器侧任务书携带）。
