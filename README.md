# RobotCalibration

## 下载 TCP 投影审核页

在仓库根目录使用 Python 3.7+ 运行以下任一命令，无需安装第三方包。

```bash
python3 download_projections.py                 # 默认下载全部，也可加 --all
python3 download_projections.py --robot yam     # YAM 分类和任务抽样
python3 download_projections.py --robot agibot  # AgiBot 任务抽样
```

脚本从 [projection-v1.0](https://github.com/chenerg/RobotCalibratoin/releases/tag/projection-v1.0) 下载 ZIP，校验 SHA-256 后解压。也可手动下载附件并解压到仓库根目录。双击下面任一文件即可离线查看。

| 审核内容 | 本地文件 |
| --- | --- |
| YAM 按标定类别 | `yam/tcp_projection/index.html` |
| YAM 按任务 | `yam/tcp_projection_tasks/index.html` |
| AgiBot 按任务 | `agibot/tcp_projection/index.html` |

脚本跳过已存在的目录，不校验或覆盖本地内容。需要重新下载时，先将对应目录移走，再运行相同命令。

## 处理脚本汇总

以下脚本将 `standard_v3` 数据转换为统一的 55 维 LeRobot 训练数据。点击数据集名称查看环境配置、输入路径和验收方法。集数按仓库当前转换清单统计，最终用于训练的集数以输出的 `train.json` 为准。

| 数据集 | 处理目录 | 全量转换入口 | Episode 数 | 并行方式 | 默认 workers | 建议 workers |
| --- | --- | --- | ---: | --- | ---: | ---: |
| [AgiBot](agibot/LEROBOT.md) | `agibot` | [`tools/convert_task.py`](agibot/tools/convert_task.py) `--all` | 65,843 | 多进程，按任务 | 2 | 2 |
| [YAM](yam/README.md) | `yam` | [`tools/convert.py`](yam/tools/convert.py) | 31,153 | 多进程，按 Episode | 2 | 4 |
| [LingBot G1 120s](lingbot-gm-100-agibotg1-120s/README.md) | `lingbot-gm-100-agibotg1-120s` | [`tools/convert.py`](lingbot-gm-100-agibotg1-120s/tools/convert.py) | 6,331 | 多线程，按任务 | 2 | 2 |
| [OmniPicker](lingbot-gm-100-agibotg1-omnipicker/README.md) | `lingbot-gm-100-agibotg1-omnipicker` | [`tools/convert.py`](lingbot-gm-100-agibotg1-omnipicker/tools/convert.py) | 8,191 | 多线程，按任务 | 2 | 2 |
| [Galaxea R1 Pro](lingbot-gm-100-galaxear1pro/README.md) | `lingbot-gm-100-galaxear1pro` | [`tools/convert.py`](lingbot-gm-100-galaxear1pro/tools/convert.py) | 16,162 | 多线程，按任务 | 2 | 6 |
| **合计** | | | **127,680** | | | |

### 原始数据地址与转换输入

下方启动命令中的 `--source` 指定已标准化的 `standard_v3` 输入目录，`--out` 指定转换结果目录。如果服务器挂载位置不同，请修改对应的 `--source` 路径。

| 数据集 | 发布方原始数据 | 默认输入目录（`--source`） |
| --- | --- | --- |
| AgiBot | [agibot-world/AgiBotWorld-Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta) | `/mnt/sfs/public/datasets/agibot/standard_v3` |
| YAM | [allenai/MolmoAct2-BimanualYAM-Dataset](https://huggingface.co/datasets/allenai/MolmoAct2-BimanualYAM-Dataset) | `/mnt/sfs/public/datasets/yam/standard_v3/yam` |
| LingBot G1 120s | [robbyant/gm100/AgiBotG1](https://huggingface.co/datasets/robbyant/gm100/tree/main/AgiBotG1) | `/mnt/sfs_turbo/public/datasets/lingbot-gm-100/standard_v3` |
| OmniPicker | [robbyant/gm100/AgiBotG1](https://huggingface.co/datasets/robbyant/gm100/tree/main/AgiBotG1) | `/mnt/sfs_turbo/public/datasets/lingbot-gm-100/standard_v3` |
| Galaxea R1 Pro | [robbyant/gm100/GalaxeaR1Pro](https://huggingface.co/datasets/robbyant/gm100/tree/main/GalaxeaR1Pro) | `/mnt/sfs_turbo/public/datasets/lingbot-gm-100/standard_v3` |

**AgiBot 的 `--source` 指向包含各个 `task_*` 的父目录。** 转换器逐任务优先读取 `task_<id>/canonical_55d/`，没有该子目录时读取 `task_<id>/`。两种结构可混用，无需修改命令。

G1 120s 和 OmniPicker 共用上游的 `AgiBotG1` 目录，各自通过 `metadata/episodes.csv` 选择任务。AgiBot 默认从仓库的 [agibot/metadata/joints](agibot/metadata/joints) 读取头部关节角。复制工程时请保留该目录，正常转换无需访问 OBS 或安装 `rclone`。

### 并行处理

五个脚本默认都使用 2 个 worker。用 `--workers N` 设置转换阶段的并发上限，`--workers 1` 可串行处理。表中的建议值与下方启动命令一致，实际吞吐量取决于 CPU、内存和存储带宽。

- **AgiBot 和三个 LingBot 数据集**按任务分配工作。每个 worker 依次转换一个任务内的 Episode，完成后领取下一个任务。只选一个任务时，即使设置 `--workers 4`，也只有一个 worker 负责转换。
- **YAM** 按 Episode 分批分配工作。即使所有 Episode 都属于同一任务，也能由多个进程并行转换，主进程按原顺序汇总结果。

统计阶段的并发方式因脚本而异。AgiBot 每个任务单独调用统计脚本，固定传入 `--workers 1`，不同任务可以同时计算统计量。YAM、G1 120s 和 OmniPicker 将转换时的 `--workers` 值传给公共统计脚本。Galaxea R1 Pro 的全局统计函数不接收该参数。

公共统计脚本的命令行默认分两遍扫描 Parquet，使用精确分桶计算分位数，无需暂存全部动作窗口。直接调用 `common/compute_action_stats.py` 时，可选 `--in-memory` 或 `--scratch-dir DIR` 切换为单遍扫描，分别在内存或临时文件中保存全部样本。YAM 转换完成后可用 `python yam/tools/convert.py --out "$OUT" --stats-only` [单独重跑统计](yam/README.md#统计进度与中断恢复)。

### 从仓库根目录启动

在已安装对应依赖的环境中，按实际路径修改环境变量，再选择需要的命令执行。五个数据集共用仓库内的 [动作统计脚本](common/compute_action_stats.py)，依赖 NumPy 和 PyArrow。转换无需检出 Causal-WAM-Veomni。前四个转换命令可用 `--stats-script` 指定其他版本。

```bash
export OPENBLAS_NUM_THREADS=1
DATA=/mnt/sfs/chenzhi/data

python -u agibot/tools/convert_task.py --all \
    --source /mnt/sfs/public/datasets/agibot/standard_v3 \
    --workers 2 \
    --out "$DATA/agibot/standard_v4"

python -u yam/tools/convert.py \
    --source /mnt/sfs/public/datasets/yam/standard_v3/yam \
    --workers 4 \
    --out "$DATA/yam/standard_v4"

python -u lingbot-gm-100-agibotg1-120s/tools/convert.py \
    --source /mnt/sfs_turbo/public/datasets/lingbot-gm-100/standard_v3 \
    --workers 2 \
    --out "$DATA/lingbot-gm-100/agibotg1-120s/standard_v4"

python -u lingbot-gm-100-agibotg1-omnipicker/tools/convert.py \
    --source /mnt/sfs_turbo/public/datasets/lingbot-gm-100/standard_v3 \
    --workers 2 \
    --out "$DATA/lingbot-gm-100/agibotg1-omnipicker/standard_v4"

python -u lingbot-gm-100-galaxear1pro/tools/convert.py \
    --source /mnt/sfs_turbo/public/datasets/lingbot-gm-100/standard_v3 \
    --workers 6 \
    --out "$DATA/lingbot-gm-100/galaxear1pro/standard_v4"
```

在对应命令末尾加 `--dry-run` 可先预检。AgiBot 支持在同配置输出目录断点续跑，其余四个入口要求输出目录尚不存在。AgiBot 的关节缓存可在本地[单独校验](agibot/LEROBOT.md#头部关节缓存)。

### 合并任务统计

AgiBot、G1 120s 和 OmniPicker 转换完成后，可分别用各自的 `train.json` 合并多个任务的统计。以 AgiBot 为例，在仓库根目录执行以下命令。

```bash
OUT=/mnt/sfs/chenzhi/data/agibot/standard_v4
python common/merge_action_stats.py "$OUT/train.json" --output "$OUT/merged_action_stats.json"
```

[合并脚本](common/merge_action_stats.py) 取自 Causal-WAM-Veomni 的 `b59aa48` 版本。它校验清单与各任务的 `meta/causal_action_stats.json` 是否匹配，按通道有效样本数合并均值和方差，无需重读 Parquet 内容。合并后的 q01 取各任务 q01 的最小值，q99 取各任务 q99 的最大值。它们与汇总所有样本后重新计算的分位数可能不同。

YAM 只有一个数据根目录，直接使用其统计文件即可。Galaxea R1 Pro 已生成全局统计，无需再次合并。

### 仅合并 EEF 和夹爪统计

[merge_eef_stats.py](common/merge_eef_stats.py) 接收多个 unified55 统计 JSON，支持单任务的 `causal_action_stats.json` 和已合并的 `merged_action_stats.json`。示例在仓库根目录执行。

```bash
python common/merge_eef_stats.py \
    "$DATA/agibot/standard_v4/merged_action_stats.json" \
    "$DATA/lingbot-gm-100/agibotg1-120s/standard_v4/merged_action_stats.json" \
    --output "$DATA/merged_eef_stats.json"
```

输入的块长度和窗口索引需一致，任务根目录不能重复。省略 `--output` 时写入当前目录的 `merged_eef_stats.json`。脚本分别合并 `state` 和 `action`，保留 55 维布局，仅启用左手 TCP `[14:21]`、右手 TCP `[21:28]` 和左右夹爪 `[28:30]` 中有样本的通道。其余通道置零且 `valid=false`。训练时应同步屏蔽这些通道，否则归一化会报错。

均值和总体方差按各通道的有效样本数合并。位置和夹爪的归一化下界取各输入 q01 的最小值，上界取 q99 的最大值。有效四元数通道的归一化范围固定为 `[-1, 1]`。

### 转换进度

部署时请保留仓库根目录的 [conversion_progress.py](conversion_progress.py)。如果只复制单个机型目录，请把该文件一并放在机型目录的上一级。

转换启动后，主进程每 30 秒输出一行汇总，切换阶段和退出时立即输出。后台运行时可用 `tail -f convert_full.log` 查看重定向到该文件的日志。预检 `--dry-run` 保持原有输出。

- `tasks` 表示已完成任务数。YAM 按白名单中的任务名计数，最后一集写入后计为完成。AgiBot 在任务统计完成或复用成功后计数。
- `episodes` 和 `frames` 表示已处理的数据量。Galaxea 使用时间对齐后保留的帧数。AgiBot 续跑包含已复用的集数 `reused_episodes`。
- `elapsed` 是总耗时。平均速度 `speed` 和按帧数估算的转换剩余时间 `conversion_eta` 只计算本次新处理的数据量。无法估算时显示 `--`。ETA 不预测后续统计耗时。
- YAM 和 LingBot 在计算统计量时显示 `statistics`。AgiBot 按任务并行计算统计量，`stats_workers` 表示正在计算统计量的进程数，汇总清单时显示 `publishing`。
- 数据达到 100% 后可能还在写入元数据或计算统计量。以 `complete` 为成功标志。AgiBot 的 `failed` 记录本次失败任务数，其他入口遇到异常退出时显示 `failed=1`。排查原因请查看日志中的具体报错。

## RoboTwin 数据处理

| 工具 | 输入 | 输出 |
| --- | --- | --- |
| [三路 RGB 与关节数据转换](robotwin_process/README.md) | 50 FPS 的 `robotwin_depth_flow_v3` | 30 FPS LeRobot v3，三路视频均交换红蓝通道并保留全部帧。55 维向量仅启用关节和夹爪，生成训练清单和统计量 |
| [历史数据轨迹筛选](robotwin/README.md) | 已含双臂末端位姿的 `robotwin_processed` | 按末端运动和关节转角筛选的训练清单 |

三路 RGB 转换支持用 `--workers 4` 同时处理 4 个任务。主进程显示总进度、耗时和预计剩余时间。详见[按任务并行与断点续跑](robotwin_process/README.md#按任务并行与断点续跑)和[总进度与日志](robotwin_process/README.md#总进度与日志)。

转换默认使用 `--pose none`，末端位姿槽位和掩码均为 0。请直接使用转换器生成的 `train.json`。历史轨迹筛选脚本需要有效的末端位姿。

## 统一坐标系规范

本仓库后续接入、转换、标定和导出的所有数据都必须遵守以下定义。所有机型、左右臂和任务使用同一约定。原始记录保留其来源坐标系，转换为统一数据时必须显式完成坐标变换。

| 定义 | 头部相机光学坐标系（OpenCV） | 夹爪工具坐标系（TCP） |
| --- | --- | --- |
| 原点 | 头部相机光心 | **夹爪闭合时两个指尖最前端的中点** |
| +X | 图像向右 | 沿两指开合轴，正方向由右手定则确定 |
| +Y | 图像向下 | 背离腕部相机所在侧 |
| +Z | 沿光轴向前，指向场景 | 从手腕指向指尖 |

两个坐标系均为正交右手系，满足 **X × Y = Z**。

### 夹爪原点与轴向

- 以闭合姿态确定 TCP 原点，并将其固定在夹爪基座坐标系中。夹爪开合时保持该工具变换不变，开度单独记录。不得用指垫面心、当前开度下的动态中点或法兰中心代替闭合指尖中点。
- 先确定 +Z 和开合轴，再选择 +Y 的符号，使腕部相机光心在 TCP 坐标系中的 Y 分量为负。按 **X = Y × Z** 确定 +X。左右夹爪分别核验，避免镜像安装导致轴向翻转。
- 若缺少腕部相机或安装信息不足以确定方向，须记录该机型的轴向依据并核实后再导出统一数据。

### 夹爪开度

所有机型的左右夹爪均使用 `[0, 1]` 范围内的无量纲开度，**完全开爪为 1，完全闭爪为 0**。数值越大，夹爪张开越大。状态中的实际开度和动作中的目标开度遵循同一约定。

若来源数据已归一化到 `[0, 1]` 且方向相反，按 `统一开度 = 1 - 来源值` 转换。其他量程须按各夹爪的全开、全闭标定值归一化。导出前分别核验左右夹爪的两个端点及开合方向。

### 位姿表达与验收

夹爪位姿统一表达为 TCP 到头部相机光学系的变换 `T_head_optical_from_tcp`。采用列向量时，`p_head = R @ p_tcp + t`。其中 `R` 的三列依次为 TCP 的 +X、+Y、+Z 在头部相机光学系中的方向，`t` 为闭合指尖中点定义的固定工具原点在头部相机光学系中的位置。

每个机型的左右夹爪均须检查原点、开合方向、腕部相机所在侧和指尖朝向，并验证 `R.T @ R ≈ I`、`det(R) ≈ +1`。历史数据再次使用或导出前，须复核其坐标约定并转换不符合本规范的位姿。
