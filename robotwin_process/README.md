# RoboTwin 三路 RGB 与关节数据转换

[`robotwin55.py`](robotwin55.py) 将 50 FPS 的 ALOHA `robotwin_depth_flow_v3` 数据转成 30 FPS 的 LeRobot v3。每个任务独立导出，保留全部帧、原有 episode 编号、关节角、夹爪开度和每段最后一帧的动作。源目录只读。

**完整导出默认对三路视频逐帧交换红蓝通道，保留绿色通道。** 输入应为这批红蓝颠倒的 50 FPS 源视频。颜色正常的数据请勿使用此转换流程。

只处理 `observation.images.cam_high`、`observation.images.cam_left_wrist` 和 `observation.images.cam_right_wrist`。转换器忽略 Depth、Flow3D 和 `images/` 下的中间图像，输出的视频索引、特征和统计仅包含三路 RGB。

## 运行

使用 Python 3.10 或更新版本，支持 PyAV 14.2.0，PyAV 需提供 `libx264` 编码器。旧环境更新后也请运行依赖安装命令，以安装新增的 `tqdm`。在仓库根目录执行以下命令，将 `ROOT` 和 `OUT` 改为数据机上的实际路径。

```bash
cd robotwin_process
python -m pip install -r requirements.txt
ROOT=/path/to/robotwin_depth_flow_v3
OUT=/path/to/robotwin_rgb_corrected_30fps_55d

# 只检查数值列和 episode 边界
python robotwin55.py "$ROOT"

# 单任务试跑
python -u robotwin55.py "$ROOT/adjust_bottle_depth_flow_v3" --out "${OUT}_trial"

# 批量转换所有 *_depth_flow_v3 任务，最多同时处理 4 个任务
python -u robotwin55.py "$ROOT" --out "$OUT" --pose none --workers 4
```

完整导出只支持默认的 `--pose none`。如仅需原时间轴的独立数值 Parquet，可使用 `--sidecar --out 新目录`，该模式不处理视频。

## 按任务并行与断点续跑

`--workers N` 控制同时处理的任务数，适用于完整转换、数值审计和 `--sidecar`。默认值为 1，沿用串行执行。参数必须为正整数，实际进程数最多为任务数。单个任务的三路视频及分片仍依次处理。

- 50 个任务建议先用 `--workers 4`。如果 CPU、内存和存储带宽仍有余量，可试 `--workers 8`。每个进程独立读取一个任务的数据和视频，进程越多，内存占用和并发读写量越大。多进程模式会限制各进程的编解码线程数。
- 只启动一条转换命令。子进程各自写入任务目录，主进程统一显示进度，最后按名称排序写入 `summary.json` 和 `train.json`。请勿另开命令同时写入相同的 `--out`。
- 若已用校色版串行转换，先停止原命令，再用相同的输入和输出路径加上 `--workers 4` 重跑。脚本核对文件路径、大小和修改时间，跳过已完成且未变更的任务。未完成的任务从头处理。仅调整进程数无需更换输出目录。
- 单个任务转换报错时，其余任务继续。失败任务会列入 `summary.json` 的 `failures`，不会写入训练清单。修复后可用原命令续跑。

**从未校色版本升级时请改用新的 `--out`。** 输入仍指向 50 FPS 源目录，旧版未校色结果不会被覆盖或复用。

## 总进度与日志

终端默认显示一条由主进程维护的 `tqdm` 进度条。任务总数按输入目录实际发现的任务计算。以下是处理 50 个任务时的示例。

```text
RoboTwin  40%|██████         | 20/50 elapsed 12:00 ETA 18:00, skipped=0 failed=0
```

- `elapsed` 是本次运行的耗时，转换期间每秒刷新。`ETA` 是预计剩余时间，在首个新任务成功前显示 `?`，随后按本次成功处理任务的平均速度估算。各任务的视频长度不同，估算会随进度调整。
- 已完成、校验后跳过和失败的任务都计入总进度。`skipped` 和 `failed` 分别显示后两类的数量，它们不计入估算速度。进度达到 100% 表示所有任务均已返回结果，仍需检查失败数。
- 多进程完整转换时，视频分片路径及底层库的诊断信息分进程保存到 `$OUT/logs/worker-<PID>.log`。失败信息由主进程在进度条上方单独打印，详细记录保存在 `summary.json` 的 `failures` 中。

进度输出到标准错误。需要同时保留每个任务的 JSON 结果时，单独重定向标准输出，终端仍会显示进度条。

```bash
python -u robotwin55.py "$ROOT" --out "$OUT" --workers 4 > reports.jsonl
```

后台运行时可以在命令末尾再加 `2> progress.log`。标准错误重定向后，脚本改为每个任务写一行进度，包含任务名、耗时和预计剩余时间，不写进度条的回车刷新符。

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
- `stats.json` 包含重算的数值统计和校色后三路 RGB 的像素统计。`causal_action_stats.json` 统计训练集内所有合法的 32 步窗口，关节目标减去窗口起始关节角，夹爪保留绝对开度。归一化上下界取每维 1% 和 99% 分位数。没有完整训练窗口的任务不生成训练统计，也不进入训练清单。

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

如需额外筛选轨迹，可使用[轨迹筛选脚本](../robotwin/README.md)，它会临时补算 `base-link6` 位姿并执行 R1–R5。训练时取筛选结果与本工具训练清单的交集，以保留至少 33 帧的要求。

## 离线测试

在本目录运行 `python -B -m unittest -v test_robotwin55`。测试使用带 `libsvtav1` 编码器的 FFmpeg 生成视频，覆盖三路 RGB 红蓝互换、逐通道颜色统计、跨分片索引、掩码、训练统计、多进程转换、失败隔离、切换进程数续跑和异常时间偏移。正式转换只需安装 [requirements.txt](requirements.txt) 中的 Python 依赖。

## 检查 VeOmni 相对动作所需的状态通道

在仓库根目录执行。脚本只读 Parquet，依赖 numpy、pyarrow。默认检查 `robotwin_processed_eef/v0` 中 place_a2b_left 的 episode 30 和 place_burger_fries 的 episode 434，并打印指定帧与异常样例的原始 EEF。

```bash
python robotwin_process/check_anchor_masks.py
ROOT=/efs-mi-east4-hpc/EmbodiedDatasets/robotwin_processed_eef/v0
python robotwin_process/check_anchor_masks.py --root "$ROOT/RoboTwin__place_a2b_left/randomized" --sample 30 124
python robotwin_process/check_anchor_masks.py --root "$ROOT" --all --limit 3
```

`--sample` 检查指定 episode 全部帧，`--all` 流式扫描根目录或两级以内各数据集的全部帧，包含未参与训练的帧。`--limit` 仅限制每个数据集打印的异常样例数。默认读取同帧的 `mask_state` 和 `mask_action`。训练使用通道映射时，通过 `--mappings 文件.json` 传入含 `state_mapping` 或 `action_mapping` 的 JSON 对象，每个映射是 55 个源下标，-1 表示禁用。

`missing` 列出动作有效但状态缺失的相对通道，下标从 0 开始。夹爪与手指 [28:42] 是绝对动作。脚本也检查空掩码、非二值、保留位和不完整四元数。单个 episode 内掩码变化仅告警，是否影响训练取决于窗口边界。此检查不重放训练采样窗口，不验证位姿数值。退出码 0 表示没有逐帧错误，1 表示有异常帧，2 表示检查未完成。
