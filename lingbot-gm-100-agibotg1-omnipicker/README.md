# LingBot GM-100 · AgiBot G1 · OmniPicker

从 ascend-29 上的 standard_v3 转成按 BM 任务分目录的 LeRobot v3 数据，供 Causal-WAM 训练。默认输入为 `/mnt/sfs_turbo/public/datasets/lingbot-gm-100/standard_v3/AgiBotG1__BM-*`，这是已处理的数据。脚本只读输入。

按头部视频 1280×800 分组。固定清单 `metadata/episodes.csv` 覆盖 56 个任务、8,191 个 episode、12,269,010 帧。全部保留，不按重投影误差或 P90 筛选。按任务使用 `metadata/cameras.json` 里已有的 30 帧拟合外参，转换时不再拟合。内参 fx=fy=640，cx=640，cy=400。以视频流头核实分辨率，部分源 info.json 的尺寸不准确。

## 运行

在本目录执行。默认使用 [公共统计脚本](../common/compute_action_stats.py)，可用 `--stats-script` 指定其他版本。仅检查数据时可加 --skip-stats。

```bash
python -m pip install -r requirements.txt
python tools/test_conversion.py
python tools/convert.py --dry-run
python tools/convert.py --tasks BM-001 BM-007 --episodes 0 44 --out /tmp/lingbot-gm-100-agibotg1-omnipicker-sample
python tools/check.py /tmp/lingbot-gm-100-agibotg1-omnipicker-sample
```

--dry-run 检查清单、相机和源元数据，不读全部视频和帧表。--episodes 对每个所选任务生效。全量运行时去掉 --tasks 和 --episodes。--source 指向 standard_v3，--out 必须是源目录之外的新路径，--workers 默认 2，按任务并行。转换失败时临时文件自动清理。统计在输出发布后运行，失败时 summary.json 标为 pending，可用以下命令重算统计文件。

```bash
python ../common/compute_action_stats.py "$OUT/train.json" --workers 2 --block 32 --episode-window-index meta/unified_train_index.jsonl
```

## 数据约定

使用 agibot-world/GenieSimAssets 的 G1_omnipicker_visual.urdf 与网格（37e760fdd15d27c45233baf11811059ecc65ee9d）。tools/tcp_geometry.py 根据闭链和指垫网格重建闭合指尖中点，法兰至 TCP 沿 Z 轴约 153.22 mm。腕相机安装位姿未在该 URDF 中定义，依据头部图像核对腕相机位于法兰负 Y 侧，TCP 旋转沿用法兰坐标轴。

相机在 head_link2 下的位姿以米和 SAPIEN wxyz 保存，输出另含从光学系到 head_link2 的矩阵。正运动学以双臂和头部共同祖先 body_link2 为基准，使用当前实测关节。TCP 固定在闭合指尖中点，不随张开量变化。

四列 state_unified、action_unified、mask_state、mask_action 均为 float32[55]，下标从 0 开始，左臂在前。

| 切片 | state | action |
|---|---|---|
| [0:14] | 双臂实测关节，rad | 当前关节指令 |
| [14:28] | 头部光学系的左右 TCP，各为 xyz（米）和 xyzw | 下一帧实测 TCP，使用下一帧光学系，末帧保持，时间断点清零并置无效 |
| [28:30] | 当前夹爪反馈，0 闭 1 开 | 当前夹爪指令，同一尺度 |
| [30:55] | 0，掩码 0 | 0，掩码 0 |

直接使用 standard_v3 已归一化的夹爪值。每个 task_BM-xxx 保留任务内 episode_index，每条 episode 独立一个 Parquet，抽样时 ID 可不连续。videos 绝对软链指向源任务视频目录，三路保留独立偏移。train.json 也含绝对路径，移动输出或卸载源目录会影响读取。

episode_mapping.jsonl 记录来源与输出位置。每个任务的 episode-qc.jsonl 保存源 QC 和训练排除原因。只有具备上游有效窗口、通过时间、视频区间和掩码检查的 episode 进入 train.json。统计按 meta/unified_train_index.jsonl 的半开窗口计算，block 为 32。源 QC 中 original_frames 可能包含已裁掉的尾帧，转换长度以轨迹元数据和实际帧表为准。优先读取 `meta/episodes.jsonl`，缺失时从 `meta/episodes/chunk-*/*.parquet` 读取 `episode_index`、`length` 和 `tasks`，无需修改源目录。tools/check.py 对照源数据检查每条输出、训练索引和三个视角的起始帧。

## TCP 投影检查

在 ascend-29 从本目录运行，报告目录需是新路径。打开输出的 index.html 查看投影、切换原图、人工标点和导出 JSON。

```bash
python tools/project_tcp.py /mnt/sfs/chenzhi/data/lingbot-gm-100/agibotg1-omnipicker/standard_v4 --out /tmp/agibotg1-omnipicker-tcp --per-task 1 -n 5 --check-fk
```

默认每任务等间隔取 1 条 episode，每条 5 帧。--per-task 0 取全部，--tasks 和 --episodes 可指定任务与编号，--window 只看训练窗口。--check-fk 会读取挂载的 standard_v3，用相同运动学实现重算有效 TCP，检查转换一致性。每帧按头部视频偏移与时间戳取图。

直接用 K 投影 state_unified 的 [14:21]、[21:28]，不重复应用外参。X、Y、Z 分别为红绿蓝，默认轴长 60 mm。掩码无效或投影在画外时不绘制对应标记。固定闭合 TCP 在夹爪张开时会偏离当前两指中点，建议用接近闭合且无遮挡的帧判断像素偏差。人工标点距离只用于审核，不改动训练数据。
