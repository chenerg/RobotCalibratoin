# LingBot GM-100 · Galaxea R1 Pro

从挂载的 standard_v3 转换为按 BM 分目录的 LeRobot v3 数据。源目录只读。固定使用五帧新版 98 套 OpenCV Fisheye 参数，每组共享一套内外参和整数帧差。保留全部评级，排除 611 个夹爪反馈异常集，其中 BM-027 和 BM-096 整组排除。输入清单 16,162 集，裁剪后预计 7,951,185 帧。

## 在 ascend-29 启动

先设置工作目录和环境变量。重新登录后需再次执行这一段。全量命令不带 `--sample`。输出目录须尚不存在，程序不覆盖已有结果。

```bash
cd /mnt/sfs_turbo/chenzhi/RobotCalibration/lingbot-gm-100-galaxear1pro
export OPENBLAS_NUM_THREADS=1
PY=/mnt/sfs_turbo/public/apps/miniforge3/envs/cosmos-framework-py312/bin/python
OUT=/mnt/sfs/chenzhi/data/lingbot-gm-100/galaxear1pro
```

### 后台全量转换

```bash
nohup "$PY" -u tools/convert.py --workers 6 --out "$OUT" > convert_full.log 2>&1 &
echo "PID: $!"
tail -f convert_full.log
```

按 Ctrl+C 退出日志查看，后台转换会继续运行。如需前台运行，改用 `"$PY" -u tools/convert.py --workers 6 --out "$OUT"`。同一输出目录只启动一次转换。

### 查看结果与全量检查

转换日志输出最终汇总后，先查看结果。

```bash
cat "$OUT/summary.json"
```

确认 `stats` 为 `complete` 后启动全量检查。

```bash
nohup "$PY" -u tools/check.py "$OUT" > check_full.log 2>&1 &
echo "PID: $!"
tail -f check_full.log
```

检查通过时日志末尾会显示 `OK` 和实际集数、帧数、训练集数及视频起始帧检查数量。

按任务并行。完成转换后自动生成 train.json 和共享统计量。检查 summary.json 中 stats 为 complete。数据先在输出父目录暂存，转换完成后才发布。如果统计阶段失败，保留已有数据和 pending 标志，只需执行 `"$PY" tools/global_stats.py "$OUT"`。全量统计按任务收集再按通道计算精确分位数，预计额外使用约 30 GB 临时磁盘，完成后释放。训练消费端应使用 train.json 和各目录 meta/unified_train_index.jsonl，需保留上游视频挂载。

## 预检、抽样与验证

```bash
"$PY" tools/test_conversion.py
"$PY" tools/convert.py --dry-run
"$PY" tools/convert.py --sample 3 --workers 5 --out "${OUT}_sample_new"
"$PY" tools/check.py "${OUT}_sample_new"
"$PY" tools/project_tcp.py "${OUT}_sample_new" --out preview_new --per-task 0 --frames 2 --check-fk
```

--dry-run 只核对清单与源元数据。优先读取 `meta/episodes.jsonl`，缺失时从 `meta/episodes/chunk-*/*.parquet` 读取 `episode_index`、`length` 和 `tasks`，无需修改源目录。--sample 3 在每组保留清单内等间距取 3 集。可用 --tasks BM-074 --episodes 22 66 指定编号。--skip-stats 跳过统计。检查工具逐集核对 Parquet、视频时间戳、三路首帧、关节与开度、位姿目标、四元数、源夹爪位置、训练窗口和共享统计量。投影工具输出独立静态网页 index.html，--per-task 0 取全部转换集。预览用 JPEG，与数据集视频软链接分离。

## 时间对齐和视频

- 按源 15 FPS，关节帧 = 图像帧 + d。长度 N 对齐后为 N − |d|。视频起点增加 max(0,−d)，state/action 起点增加 max(0,d)。例如 d = −4 时首张图像 4 对应关节 0。输出 frame_index 从 0 起，timestamp = frame_index / 15。
- 每个 task_BM-xxx/videos 是指向源任务 videos 的绝对软链接。三路保留各自源文件及起始偏移，分别更新 frame_offset、from_timestamp、to_timestamp 以及窗口的 views。头部图像 640×360，原始鱼眼，不去畸变。左右腕部视频不重编码，未假设有腕部标定。
- 保留稀疏 episode_index。每集独立 data/chunk-xxx/file-xxxxxx.parquet，按原编号 divmod(i,1000) 定位。episode_mapping.jsonl 记录源行组、起点、长度与视频引用。数据读取须使用元数据中的真实 ID。
- 对源半开训练窗口同时求图像与关节有效区间的交集。上游未入选、时间不连续、视频区间或时钟异常、窗口掩码缺失、有效长度不足 33 帧的集保留数据，原因见每组 episode-qc.jsonl。源结构错误或无法读取数据会停止并报告。每组仅训练合格集写入窗口索引。

## 55 维向量

state_unified、action_unified、mask_state、mask_action 为 float32[55]，左侧在前。沿用 standard_v3 关节及开度掩码，0 表示闭合，1 表示张开。

| 下标 | State | Action |
| --- | --- | --- |
| [0,14) | 双臂各 7 轴实测角度，弧度 | 对齐后同一行的关节目标 |
| [14,28) | 双臂固定 TCP 在头部光学系的 xyz 米与 xyzw 四元数 | 下一帧实测 TCP，末帧保持，内部断点清零并禁用掩码 |
| [28,30) | 实测开度 | 同一行目标开度 |
| [30,55) | 数值与掩码清零 | 数值与掩码清零 |

assets/r1.urdf 来自本项目五帧标定使用的 calibration/model/r1.urdf，仅使用运动学链，无需网格。assets/tcp_frame.json 以标定指尖局部坐标计算闭合中点，TCP 的 X、Y、Z 分别对应 gripper_link 的 −Y、−X、−Z。两侧腕部相机安装位置均在 TCP 负 Y 侧。metadata/cameras.json 保存 K、D、T_optical_torso_link4 及其逆、帧差和验证指标。metadata/episodes.csv 与 excluded.csv 由 GalaxeaR1Pro/episodes.csv 及 calibration/fisheye/grip/episodes.csv 的 change 标志生成。相机参数来自 calibration/fisheye/five/parameters.json。

## 共享统计量

tools/compute_action_stats.py 通过相对软链接指向 [公共统计脚本](../common/compute_action_stats.py)，SHA-256 为 4c2179bdbf4927c9261388cb58f8c6f33bee94ceaa0b3796734e708ba3b4e621。global_stats.py 调用 collect 和 summarize，以 block=32、步长 1 统计 train.json 选中的窗口，每个有效起点等权。每个 BM 内独立构造窗口，按通道合并样本后计算全局均值、标准差和分位数。根目录 causal_action_stats.json 为唯一结果，各 BM 的 meta/causal_action_stats.json 以相对软链接引用。provenance.task_roots 和 task_sources 可追溯各组贡献。

## 已验证样本

ascend-29 的 /mnt/sfs/chenzhi/data/lingbot-gm-100/galaxear1pro_sample294 有 98 组、294 集、157,157 帧，全部进入抽样 train.json。147,272 个有效块，882 个视频起始帧核对通过。sample_preview/index.html 为每集 2 帧的投影预览。自动检查用于核实实现一致性，未对全部帧做人工精度标注。正式全量须单独启动。
