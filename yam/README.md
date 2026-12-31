# MolmoAct2 双臂 YAM 转换

从 standard_v3 的 yam 根目录生成一个跨任务的 LeRobot v3 数据集。转换使用随包保存的 [白名单](metadata/episodes.csv)、[18 套标定](metadata/cameras.json) 和 [双臂运动学参数](assets/kinematics.json)。默认路径为 /mnt/sfs/public/datasets/yam/standard_v3/yam。可用 --source 或 [conversion.json](conversion.json) 指向另一份同格式、同编号的数据。

## 运行

在 RobotCalibration/yam 目录使用 Python 3.11 或更新版本。默认使用 [公共统计脚本](../common/compute_action_stats.py)，可用 `--stats-script` 指定其他版本。命令行相对路径从当前目录计算，配置中的相对路径从配置文件目录计算。

```bash
python -m pip install -r requirements.txt
python tools/convert.py --dry-run
python tools/test_conversion.py

python tools/convert.py --out /path/to/yam_sample --episodes 0 2 8
python tools/test_conversion.py /path/to/yam_sample
python tools/convert.py --out /mnt/sfs/chenzhi/data/yam/standard_v4 --workers 4
```

--dry-run 仅核对白名单及数量。--episodes 只能选白名单内的子集。--out 应为源目录外的新目录。转换按原 episode_index 升序读取三份 JSONL，核对来源编号、任务、长度和帧序。多进程分批处理，按原编号写入。统计脚本默认分两遍扫描训练窗口，保留全部有效样本的统计权重。视频使用指向源 videos 的绝对软链接。移动目录后需同步调整链接、清单绝对路径和统计。

在可导入训练工程及 Torch、TorchVision、PyAV 的环境中检查样本加载和视频解码。

```bash
PYTHONPATH=/path/to/Causal-WAM-Veomni python ../agibot/tools/check_lerobot.py /path/to/yam_sample/train.json
```

## 统计进度与中断恢复

进入 `YAM statistics` 时，转换已完成。公共统计脚本默认读取两遍 Parquet，每遍单独报告进度。处理完文件后约每 30 秒记录一次进度，单个文件耗时较长时，间隔会延长。

- `pass=1/2 coarse` 按 float32 数值排序键的高 16 位分桶，计算均值、极值和分位数目标桶。
- `pass=2/2 fine` 按目标桶的低 16 位计数，同时累加与均值的平方差。每个通道最多细分 4 个桶。
- `quantiles state` 和 `quantiles action` 按相邻秩对应的原始 float32 值做线性插值。结果与全量排序的分位数一致，分批累加均值和标准差可能产生浮点舍入差异。

`processed` 是本遍累计处理的样本字节数。两遍模式只保留分桶计数和有限的批次缓存，不写样本临时文件。单个根目录由一个进程读取和编码，`--quantile-workers` 控制并行分桶和汇总的线程数。

进入统计阶段后可以按 Ctrl+C 中断。确认原统计进程已退出，且输出目录已有 `train.json` 和完整的 `yam/`，可在仓库的 `yam/` 目录单独运行统计。将 OUT 改为原来的 --out。`--stats-only` 会复用匹配的完整统计结果。若统计中途退出，只从头计算统计，保留所有已转换的 Parquet。

```bash
OUT=/mnt/sfs/chenzhi/data/yam/standard_v4
python tools/convert.py --out "$OUT" --stats-only
```

默认运行无需指定临时目录。显式指定 `--scratch-dir /path/to/local-ssd` 会切换到单遍磁盘模式，需要在已有目录暂存全部样本。YAM 每个有效窗口占 28 × (1 + 32) × 4 字节，训练窗口覆盖接近全部帧时约需 250 GiB。

## 数据选择和标定

48 个类别中，先按筛选前的整集数量严格大于 100 选类。每集 3 张标准化顶视抽样帧的轮廓边缘距离 P90 必须都有效且严格小于 10 px。筛选包含拟合帧和留出帧，不能据此推断整段视频的逐帧误差。32,234 集中保留 31,153 集，共 73,637,929 帧。每集沿用唯一的 camera_class。白名单以 standard_v3 的 episode_index 为准，source_episode_index 保留相同编号，source_episode_id 单独保存发布方编号。例如标准化第 7133 集对应上游编号 7134。

标定基于本地 MolmoAct2/standard_roi/calibration 的拟合结果。图像为 640 × 360，按零畸变处理。K 与 T_top_optical_from_left_base_m 对应标准化顶视图。右基座沿左基座 −Y 平移 510.279468 mm。两侧夹爪闭合时指尖最前端中点位于夹爪基座局部 +Z 约 146.8425 mm。+X 沿开合轴，+Y 背离腕相机。工具原点固定，开合不改变 TCP。几何值来自用于投影的 I2RT linear_4310 模型，属于模型名义值。

仅在更新快照时运行 tools/freeze.py。它依赖工作区 MolmoAct2 下的逐帧标定结果、station.json 和指尖 STL。正常转换只读取本目录内的冻结参数。

## 55 维字段

以下区间从零开始，右端不含。左右 TCP 均以顶视相机 OpenCV 光学系表示，位置单位为米，姿态使用符号连续的 xyzw 单位四元数。

| 槽位 | State | Action |
| --- | --- | --- |
| [0,6)、[7,13) | 左右关节角，弧度 | 同帧 action_unified 关节目标 |
| [14,21)、[21,28) | 左右实测关节角经正运动学求 TCP | 下一帧实测 TCP，末帧保持 |
| [28,30) | 左右实测开度 | 同帧 action_unified 目标开度 |
| 6、13、[30,55) | 值和掩码为零 | 值和掩码为零 |

开度直接沿用 open_01，0 完全闭合，1 完全张开。关节和开度沿用各自掩码。时间断点不跨帧构造 TCP 目标。缺失关节时，相应 TCP 和掩码清零。训练清单只纳入上游可训练的 train 条目，视频时钟异常、时间断点、窗口无效或窗口内有效通道不完整的条目保留在导出数据和质检报告中。

## 输出

- train.json 是唯一训练清单，包含一个 lerobot_path 和原始 episodes 编号列表。采样和相机配置由训练工程管理。
- episode_mapping.jsonl、summary.json 记录源文件与目标文件对应关系、数量和短窗口编号。32 步动作需要至少 33 帧。按实际训练窗口 [lo, hi) 判断，hi − lo ≤ 32 的标记为 window_too_short_for_block32，保留数据和上游 QC，排除出 train.json。当前 31,153 集中有 8 集符合该条件，训练清单保留 31,145 集。
- yam/data 下每集一个 Parquet、一个 row group。物理文件连续编号，保留 episode_index 的空缺以及原 frame_index、时间戳、任务、子任务。全局 index 从 0 重新累计。
- yam/meta 包含 info.json、cameras.json、episodes、episodes.jsonl、tasks.parquet、subtasks.parquet、unified_train_index.jsonl 和 causal_action_stats.json。相机类别随 episode 保存。视频偏移与训练窗口起点分别处理。
- yam/episode-qc.jsonl 保留上游 QC、复核原因、时间断点和入选状态。yam/videos 软链接复用全部源视频，训练范围由清单限定。

## 按任务抽查完整 Episode

在仓库根目录运行 `python3 download_projections.py --robot yam` 下载两组审核页。打开 `yam/tcp_projection_tasks/index.html` 按任务查看，同目录的 `samples.csv` 包含抽样明细。

抽样池来自 standard_v4/train.json。按 task_index 升序遍历全部任务，各任务内按 episode_index 升序排列，使用 Python random.Random(20261220) 依次等概率抽 1 集。保留原始任务编号，不合并近似名称。长度为 L 的完整片段取第 ⌊L × (2j+1)/10⌋ 帧，j 为 0 至 4。实际视频帧号加上该集头部视频的 frame_offset。标定仍按该集 camera_class 选择。

本轮 34 个任务各 1 集，共 170 帧。以下命令在新目录复现，依赖与下方分类审核相同。

```bash
python tools/sample_tcp.py /mnt/sfs/chenzhi/data/yam/standard_v4 --out /tmp/yam_task_samples --by-task --seed 20261220 -n 5
python tools/project_tcp.py /tmp/yam_task_samples --out tcp_projection_tasks_new
```

## 按标定类别抽查训练窗口

按上节下载后，打开 `yam/tcp_projection/index.html` 按类别查看，同目录的 `summary.json` 包含抽样汇总。

[抽帧工具](tools/sample_tcp.py) · [投影工具](tools/project_tcp.py)

### 抽样与输入

- 以 standard_v4/train.json 为准，按 camera_class 分层。默认每类从历史三帧轮廓 P90 最大值排序中取中位集、最高集，再从剩余集随机取一集，种子 42。每集取训练窗口五等分区间的中点。选中的高分集用于发现问题，整批结果不能估算全库合格率。
- 本轮从 31,145 集中选出 18 类、54 集、270 帧。左右 TCP 分别有 265 和 254 次在画内，249 帧两侧都在画内。画内可能包含遮挡。历史三帧轮廓距离仅用于抽样，不等同于 TCP 误差。
- 从 Parquet 读取实际写出的 state_unified，左 [14,21)、右 [21,28)，开度 [28,30)。用视频帧偏移加 episode 内帧号确定视频帧，按 PTS 验证。复核掩码、当帧 Action TCP 与下一帧 State TCP 的关系，并用相同运动学模型复算 State。复算只检查数据链路的一致性，不能独立证明外参准确。
- State 已在顶视光学系下。使用各类 cameras.json 的 K 和原始 640 × 360 顶视图，零畸变，直接投影三维原点及其沿局部 XYZ 轴各 60 mm 的端点。避免再次应用外参。投影和绘制复用 agibot/tools/project_tcp.py。

### 人工核验

1. 每集先看五帧，切换原图定位指尖，再看投影。青色圆圈标左手，粉色菱形标右手。红 X 沿开合方向，绿 Y 背离腕部相机，蓝 Z 从手腕指向指尖。右侧显示开度及以投影为中心的 96 × 96 像素局部图。
2. 优先选择闭合且清晰的夹爪。点击“标左手”或“标右手”，在原图上点击闭合两指最前端中点。开度较大时两指尖成像中点仅作近似参考，单独备注。若仅一侧清晰，只标清晰侧。画外、严重遮挡或无法确定的点留空。
3. 页面按原图像素计算标点与 TCP 投影的欧氏距离。记录通过、有偏差、遮挡或无法判断，并导出 JSON 留存。浏览器缓存与当前抽样绑定。每类按左右手分别统计可用点数、中位数、P90 和大于 10 px 的数量。未标注的点不能当成零误差。
4. 某类多集双手同时同向偏移时，优先复查类别映射与相机标定。单侧偏移时检查基座间距、关节顺序和工具变换。快速运动时偏移加大则核查时间对齐。对异常类再补抽其他任务和集。该页不修改训练集或拟合参数。

### 复现

抽样环境额外安装 av、Pillow，渲染环境额外安装 opencv-python-headless。两步可以分别在服务器及本机执行。保留整个网页输出目录，浏览器可直接打开 index.html。

```bash
python tools/sample_tcp.py /mnt/sfs/chenzhi/data/yam/standard_v4 --out /tmp/yam_tcp_samples -n 5 --seed 42
python tools/project_tcp.py /tmp/yam_tcp_samples --out tcp_projection_new --axis-mm 60
```

在第一步追加 --episodes 7133 7134 可指定训练清单内的标准化编号。每次运行请使用新的输出目录。
