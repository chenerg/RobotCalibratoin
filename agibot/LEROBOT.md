# AgiBot 按任务导出 LeRobot v3

加载目标为 [Causal-WAM-Veomni b59aa48](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/tree/b59aa48b586431c261e669de2230955c1257994e/veomni/data/causal_cosmos3)。每个 task_<id> 是一个独立根目录，模型从清单打开各目录。每个 Episode 恰好一个 Parquet、一个 row group。视频目录链接到 standard_v3，同一视频文件可由多个片段引用。

## 输入与输出

`--source` 始终传入包含 `task_*` 的父目录。例如指定 `--source /data/agibot` 后，任务 357 优先读取 `/data/agibot/task_357/canonical_55d/`。如果该子目录不存在，则读取 `/data/agibot/task_357/`。同一批次可以混用这两种目录结构。

元数据、帧表、关节核验和视频软链接使用同一 LeRobot 根目录，实际路径记录在输出 `meta/info.json` 的 `custom.source_task` 中。若 `canonical_55d/` 存在但内容不完整，脚本会报错。已转换任务的输入目录发生变化时，请换用新的 `--out` 目录。

[导出器](tools/export_lerobot.py) 读取一个或多个已对齐且带精确标定信息的 55 维结果目录和只读 standard_v3 根目录。每个任务按原 episode_index 升序写入，保留原编号及空缺。episode_index 和 source_episode_index 一致，智元官方编号单独记录为 agibot_episode_id。原始 frame_index、timestamp、task_index 及 subtask_index 保持不变。重新生成的 index 从本任务的 0 开始连续计数。

每个 chunk 最多存放 1,000 个 Episode 数据文件，文件序号从 0 起使用六位十进制数补零。例如一个任务只选中 Episode 2 和 8，它们依次写入 file-000000.parquet 和 file-000001.parquet。通过 episode_mapping.jsonl 查找对应关系。元数据分片及视频保留原来的三位编号格式。

    output/
      train.json
      episode_mapping.jsonl
      summary.json
      task_390/
        data/chunk-000/file-000000.parquet
        data/chunk-000/file-000001.parquet
        meta/episodes/chunk-000/file-000.parquet
        meta/episodes.jsonl
        meta/unified_train_index.jsonl
        meta/info.json
        meta/tasks.parquet
        meta/subtasks.parquet
        meta/causal_action_stats.json
        episode-qc.jsonl
        videos -> <source_task>/videos

data/file_from_offset 始终为 0。dataset_from_index 和 dataset_to_index 是本任务内全帧累计的左闭右开范围。视频按每个视角原有 chunk、file 和 frame_offset / fps 读取，窗口起点不再加到视频起始时刻。移动输出目录后需重建清单中的绝对路径及失效的视频链接。

## 单任务、多任务和全量转换

当前布局为 `agibot-joint-tcp-gripper-55d-v2`。旧版 55 维中间文件缺少关节数据，需重新生成。批量转换请使用新的输出目录，转换器会重新计算训练统计。

在 agibot 目录中运行 [convert_task.py](tools/convert_task.py)。在新机器上先配置 [conversion.yaml](conversion.yaml)。默认使用 [公共统计脚本](../common/compute_action_stats.py)。Python 环境需要 NumPy、SciPy、PyArrow 和 PyYAML。默认使用随仓库提供的头部关节缓存，无需 rclone。请保留 standard_v3 数据挂载，转换仍需读取逐帧状态和视频。

```bash
OUT=/mnt/sfs_turbo/chenzhi/tmp/lerobot_batch
python -Bu tools/convert_task.py --task 357 --out "$OUT"
python -Bu tools/convert_task.py --tasks 567 568 744 --workers 2 --out "$OUT"
python -Bu tools/convert_task.py --all --dry-run
python -Bu tools/convert_task.py --all --workers 2 --out "$OUT"
```

- --all 以 metadata/strict.csv 的严格匹配集合为准。本版为 172 个任务、65,843 段、119,077,970 帧。--dry-run 只列清单和帧数，不连接 OBS、不检查挂载、不写文件。无匹配任务不补平均外参。--expect 仅作为单任务可选断言。实际转换逐段核对 head.parquet、来源编号、长度、标定路径、动作签名。
- --source 默认为 /mnt/sfs/public/datasets/agibot/standard_v3。--profiles、--strict、--cache-dir 和 --joint-source 可覆盖配置。命令行相对路径从当前目录计算，配置中的相对路径从配置文件所在目录计算。统计脚本按 --stats-script、配置 stats_script、环境变量 AGIBOT_STATS_SCRIPT、仓库内公共脚本的顺序查找。
- --workers 限制同时处理的任务数，默认 2。每个进程独立缓存、转换和统计一个任务。统计按任务使用训练段拟合，验证段共用。内存紧张时设为 1。任务按总帧数从大到小调度，单任务内按来源编号升序。
- 输出使用全新目录，或本脚本创建的同配置目录。可先跑小样本再追加任务或运行 --all。已有旧版数据集不自动覆盖。重跑跳过已完成任务，已完成数据但缺统计的任务可继续计算。单任务失败后其余任务继续，父进程汇总各完成任务的清单、映射及 summary.json。失败写入 failures.json，并返回非零状态。修改输入版本或需要重算已完成任务时使用新输出目录。

### 头部关节缓存

默认配置从 [metadata/joints](metadata/joints) 读取每个任务的 `<task>.npz`，路径相对于 `conversion.yaml`。这些文件覆盖 [strict.csv](metadata/strict.csv) 中的全部 172 个任务。数据来自 `obs:egodata/Agibot_Beta_Lerobot_Amap` 的 `observation.states.head.position`，不包含原始视频、完整帧表或访问凭证。

每份文件的 `q` 为两列 float32 头部关节角，`keys` 按顺序记录 Episode 编号和帧数，`details` 保存双臂关节与夹爪反馈指纹、轨迹断点及复核原因。转换时按集核验来源、长度和指纹。缺失或损坏时请从仓库恢复对应文件，默认不会下载或改写缓存。

在 `agibot` 目录可离线校验文件和清单，无需挂载 standard_v3。

```bash
sha256sum -c SHA256SUMS
python tools/test_joint_cache.py
```

如需使用其他已核验的缓存，可指定 `--cache-dir /path/to/joints` 或给单任务指定 `--joints /path/to/357.npz`。旧四列缓存只使用前两列，部分旧缓存没有逐集指纹。

仅在重建缓存时显式传入 `--joint-source`。可指定本地数值目录（含 `task_357/data/chunk-000/episode_*.parquet` 或 `task_357.tar.gz`），或使用已配置 rclone 的 OBS 路径。重建使用独立的 `cache/joints` 目录，也可通过 `--cache-dir` 选择其他可写目录。更换数据来源时使用新的输出目录。

## 配置和测试

在本目录下设置以下路径。仅加载验证和布局测试需要 WAM 指向指定分支的检出目录，环境需能加载该分支的 torch、torchvision、pyarrow、PyAV、NumPy、PyYAML。输入是带 episodes.jsonl、info.json 和各段数值 Parquet 的 55 维转换结果。选择全新输出目录。

```bash
WAM=/path/to/Causal-WAM-Veomni
SRC=/mnt/sfs/public/datasets/agibot/standard_v3
OUT=/path/to/new_output
python tools/export_lerobot.py /path/to/sidecars --source "$SRC" --out "$OUT"
PYTHONPATH="$WAM" python tools/check_lerobot.py "$OUT/train.json"
PYTHONPATH="$WAM" python tools/test_lerobot_layout.py ../common/compute_action_stats.py
```

转换器只发布 train.json 作为训练清单。训练工程在数据源 roots 中引用该文件，自行配置 frame_anchor 和采样参数。保留默认的每块 32 步、视频步长 4、时域压缩 4。每个任务用公共统计脚本从训练片段的有效窗口重新拟合归一化参数。ActionProcessor 在读取后按块首 State 计算相对动作，夹爪使用绝对开度。

- 读取 state_unified / mask_state 和 action_unified / mask_action，target_offset 为 0。双臂关节角 [0:14]（左 7、右 7，rad）和 TCP [14:28] 均已对齐到下一帧，夹爪指令在当前帧。末帧保持关节角和 TCP，Mask 为 1。完整训练块仍需末端观测，保持动作不增加相邻帧对数。
- 三路相机配置为 observation.images.head、observation.images.left_wrist、observation.images.right_wrist。分支的示例 YAML 使用其他腕相机名和动作来源，不能原样套用。
- 继承原 QC 的 train、validation 分组。验证和复核条目保留在映射与质检记录中，不写入训练清单。样例 train_ready=false 代表尚未通过视觉验收。清单用于验证读取流程，不能据此认定标定已通过训练验收。
- 该分支要求窗口内通道掩码恒定。来源编号或帧序异常的片段标为复核，内部断点将跨段关节和 TCP 目标与掩码置零，夹爪指令保留。上游 QC 判为不可训练且视频时钟异常的片段也仅复核。查看任务 episode-qc.jsonl 的 source_qc、review_reasons 和 breaks。训练请使用清单，避免直接扫描目录混入复核段。
- check_lerobot.py 验证 ActionFrameDataset 的首、中、尾帧窗口及中间三相机样本，也对 ActionDataset 做无视频抽查。仅用 UTF-8 字节作为测试分词回调，未运行模型或分布式训练。test_lerobot_layout.py 用临时合成数据检验同一任务两个非连续来源编号、共用视频和独立数值文件。
- 本机缺少原始 MP4 挂载时可在导出时使用 --offline-cache 指向 standard_v3 回放缓存，仅支持每个任务一个片段。这个模式用临时清单计算统计，只使用任务文本，未读取完整源库子任务和 QC。仅复核的数据不进入 train.json。实际三视角验收使用挂载源库的正常模式。
