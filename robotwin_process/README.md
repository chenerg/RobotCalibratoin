# RoboTwin 三路 RGB 与关节数据转换

[`robotwin55.py`](robotwin55.py) 将 50 FPS 的 ALOHA `robotwin_depth_flow_v3` 数据转成 30 FPS 的 LeRobot v3。每个任务独立导出，保留全部帧、原有 episode 编号、关节角、夹爪开度和每段最后一帧的动作。源目录只读。

**完整导出默认对三路视频逐帧交换红蓝通道，保留绿色通道。** 输入应为这批红蓝颠倒的 50 FPS 源视频。颜色正常的数据请勿使用此转换流程。

只处理 `observation.images.cam_high`、`observation.images.cam_left_wrist` 和 `observation.images.cam_right_wrist`。转换器忽略 Depth、Flow3D 和 `images/` 下的中间图像，输出的视频索引、特征和统计仅包含三路 RGB。

## 运行

使用 Python 3.10 或更新版本，支持 PyAV 14.2.0，PyAV 需提供 `libx264` 编码器。在仓库根目录执行以下命令，将 `ROOT` 和 `OUT` 改为数据机上的实际路径。

```bash
cd robotwin_process
python -m pip install -r requirements.txt
ROOT=/path/to/robotwin_depth_flow_v3
OUT=/path/to/robotwin_rgb_corrected_30fps_55d

# 只检查数值列和 episode 边界
python robotwin55.py "$ROOT"

# 单任务试跑
python -u robotwin55.py "$ROOT/adjust_bottle_depth_flow_v3" --out "${OUT}_trial"

# 批量转换所有 *_depth_flow_v3 任务
python -u robotwin55.py "$ROOT" --out "$OUT" --pose none
```

完整导出只支持默认的 `--pose none`。如仅需原时间轴的独立数值 Parquet，可使用 `--sidecar --out 新目录`，该模式不处理视频。

**升级到校色版请改用新的 `--out`。** 输入仍指向 50 FPS 源目录。旧版转换结果不会被改写或作为校色结果续跑。新版本重复执行相同命令可以按任务续跑，会检查已完成任务的路径、文件大小和修改时间。不要并行写入同一输出根目录。

## 视频校色与校验

- 三路 RGB 均先解码为 `rgb24`，再按 `[2, 1, 0]` 交换红蓝通道一次。保持画面方向、分辨率和帧顺序。使用 H.264（`libx264`、`yuv420p`、CRF 16）重新编码。与旧版直接封装 AV1 相比，转换需要更多计算，输出体积会改变，有损编码会带来少量像素差异。建议按单任务试跑结果估算空间。
- 每个分片都逐帧核验时间戳和帧数，抽查首帧、中间帧和末帧的颜色。每个任务的 `conversion.json` 记录 `color_correction=swap_red_blue` 和 `rgb_check`。其中 `mean_mae` 和 `max_mae` 分别是抽查帧相对红蓝互换参考图的平均和最大帧级平均绝对误差，像素范围为 0 至 255。
- 脚本重新解码输出视频，按实际 RGB 像素计算每个 episode 和整个任务的通道统计。每个通道的最小值、最大值、均值和总体标准差使用 0 至 1 的量程，`count` 为帧数。

## 输出与训练

```text
robotwin_rgb_corrected_30fps_55d/
  train.json
  summary.json
  RoboTwin__adjust_bottle/
    conversion.json
    data/chunk-000/file-000.parquet
    meta/
      info.json
      episodes/chunk-000/file-000.parquet
      episodes.jsonl
      tasks.parquet
      subtasks.parquet
      stats.json
      causal_action_stats.json
    videos/observation.images.cam_high/chunk-000/file-000.mp4
    videos/observation.images.cam_left_wrist/chunk-000/file-000.mp4
    videos/observation.images.cam_right_wrist/chunk-000/file-000.mp4
```

- 每个任务通过校验后才写入最终目录。检查 `summary.json` 的 `tasks` 和 `failures`。任一任务失败时，进程以非零状态退出。
- `train.json` 使用绝对路径。每个任务只纳入原 `train` 划分中至少有 33 帧的 episode，以容纳 32 个动作和后续状态。短片段仍保留在数据集中。移动输出后需更新清单路径。
- 转换器按整段划分 Parquet 分片。episode 索引同时记录全局行范围和文件内偏移，均为左闭右开。整段任务指令兼作 subtask。输入未标明 clean 或 randomized 时，`source_variant_index` 用 -1 表示未知。
- `stats.json` 包含重算的数值统计和源文件中已有的三路 RGB 统计。`causal_action_stats.json` 统计训练集内所有合法的 32 步窗口，关节目标减去窗口起始关节角，夹爪保留绝对开度。归一化上下界取每维 1% 和 99% 分位数。没有完整训练窗口的任务不生成训练统计，也不进入训练清单。

## 时间轴与字段

视频保留全部帧，不抽帧或插帧。每个 RGB 分片须为单视频流，时间戳和 episode 索引须一致。50 FPS 改为 30 FPS 后，播放时长变为原来的 5/3。例如每路 77,286 帧对应 42 分 56.20 秒。此调整只定义播放时间，不能据此推断仿真采样率。

每段的 `timestamp = frame_index / 30`，`source_timestamp` 保留输入时间戳。各路视频的起止时间按分片内的帧号重新计算。训练读取器使用 `episodes.jsonl` 中的 `source_fps` 作为播放时钟，因此该字段为 30，另用 `original_fps` 记录 50。

保留 `observation.state` 和 `action` 两个 `float32[14]` 列，分别映射到 `state_unified` 和 `action_unified`。两列及 `mask_state`、`mask_action`、`reliability` 都是 `float32[55]`。下标从 0 开始，区间右端不含。

| 55D 槽位 | 来源 | 掩码及 reliability |
| --- | --- | --- |
| `[0:6]`、`[7:13]` | 原列同位置的左右臂关节角 | 1 |
| `[28:30]` | 原列下标 6、13 的左右夹爪开度 | 1 |
| `[14:28]` | 末端位姿留零，不计算 FK，不写入 EEF 列 | 0 |
| 6、13、`[30:55]` | 预留位置填零 | 0 |

请直接使用本工具生成的训练清单。[历史轨迹筛选脚本](../robotwin/README.md) 依赖有效末端位姿，不适用于这里的关节数据。

## 离线测试

在本目录运行 `python -B -m unittest -v test_robotwin55`。测试使用带 `libsvtav1` 编码器的 FFmpeg 生成视频，覆盖 三路 RGB 红蓝互换、逐通道颜色统计、跨分片索引、掩码、训练统计、断点续跑和异常时间偏移。正式转换只需安装 [requirements.txt](requirements.txt) 中的 Python 依赖。
