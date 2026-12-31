# RoboTwin 训练清单

在可读取 `robotwin_processed` 的机器上进入本目录，安装依赖后运行

```bash
python -m pip install -r requirements.txt
python -B filter_episodes.py --root /mnt/sfs_turbo/public/datasets/robotwin_processed \
    --cm 5 --degrees 12 --workers 4 --output train.json
python -B -m unittest -v
```

从本地通过 SSH 只读扫描 ascend-29 时，将筛选脚本与共享 FK 模块一起传到远端临时目录。远端 Python 环境也需安装 requirements.txt 中的依赖。以下命令将结果写入本地，扫描成功后才替换清单。

```bash
COPYFILE_DISABLE=1 tar -C .. -cf - robotwin/filter_episodes.py robotwin_process/aloha_fk.py | \
ssh -T ascend-29 '
    set -e
    work=$(mktemp -d)
    trap "rm -rf -- \"$work\"" EXIT
    tar -xf - -C "$work"
    OPENBLAS_NUM_THREADS=1 /mnt/sfs_turbo/public/apps/miniforge3/envs/robot-qc/bin/python -Bu "$work/robotwin/filter_episodes.py" --workers 4 --bundle
' > manifests.tmp && python -B -c '
import json
from filter_episodes import write_manifests
with open("manifests.tmp") as f:
    data = json.load(f)
write_manifests(data["train"], data["excluded"], "train.json")
' && rm manifests.tmp
```

## 输入目录

`--root` 可以直接指向一个 LeRobot 数据集，也可以指向包含多个数据集的目录。脚本以 `meta/info.json` 识别根目录、一级子目录或二级子目录中的数据集，命中后停止向下查找。目录名不限，可混合以下布局。

```text
root/
  task_a/meta/info.json
  task_b/meta/info.json
  RoboTwin__task_c/clean/meta/info.json
  RoboTwin__task_c/randomized/meta/info.json
```

每个数据集独立读取训练划分，输出保留其绝对路径和原 episode 编号。仅支持符合下述 RoboTwin 字段、关节顺序及采样率的 LeRobot 数据。没有元数据标记的目录会跳过，已识别的数据集缺少必要字段时会报错。

## 只有关节数据时

同一次扫描可以混合完整数据集和仅含关节数据的数据集。两者都需要 14 维 `observation.state`。以下情况按 episode 用 ALOHA-AgileX 正运动学（`base-link6`）补算双臂末端位姿，并在标准错误中报告路径和条数。

- Parquet 中没有 `state_unified` 列。
- 同一 episode 的 `mask_state[14:28]` 全为 0，例如 `robotwin_process` 默认导出的 55 维数据。
- 没有 `mask_state`，且整个数据集的 `state_unified[14:28]` 全为 0。

所有 episode 都执行 R1–R5。已有有效位姿时沿用原值。补算时用 `observation.state` 的第 6、13 列（从 0 起算）作为夹爪开度。计算结果仅用于筛选，不写回数据集。

如果同一 episode 的末端掩码只有部分有效，或标为有效的位姿出现零四元数，脚本会报错。没有掩码时，单帧或个别 episode 缺失位姿也会报错。

## 筛选规则

- 分别读取每个数据集的 `meta/info.json`、`meta/episodes` 和 `data`。只取 `splits.train` 指定的左闭右开区间，要求采样率为 30 Hz。
- 用 `episode_index`、`frame_index` 和元数据长度检查边界。仅在同一 episode 内计算相邻帧变化。
- `state_unified[14:21]` 为左臂，`[21:28]` 为右臂。前三维为米制位置，后四维为四元数。位移为欧氏距离乘 100，旋转为归一化四元数点积取绝对值后计算的最短旋转角。
- **R1 / R2** 任一臂相邻帧的末端位移 > 5 cm 或旋转 > 12°，排除整条 episode。可用 `--cm` 和 `--degrees` 调整这两个阈值。
- **R3** 从 `observation.state` 读取左臂关节 `[0:6]` 和右臂关节 `[7:13]`，跳过两个夹爪开度。在每条 episode 内沿时间轴用 `np.unwrap` 对弧度值解缠。任一关节的最大角度减最小角度 ≥ 2π（360°），排除整条 episode。该规则允许中途反向，不累加往返路程。
- **R4** 左右臂各检查第 1、4、6 关节。任意不超过 120 个帧间隔（4 秒）的窗口，解缠后净转角绝对值 ≥ 300° 且占累计绝对转角至少 90% 时排除。
- **R5** 同一臂在同一窗口满足空间大弧线条件，且第 1 关节净转角绝对值 ≥ 180° 时排除。仅有空间大弧线不触发 R5。
  - 逐臂取位移 > 0.1 cm 的运动步。相邻运动步序号差 > 5 或起点夹爪开合状态变化（`state_unified[28:30] > 0.5`）时分段。至少 8 个运动步，路程至少 75 cm。
  - 检查整段和长度为 80、100、125、150、180、210 cm 的子段（整段比窗口长超过 5 cm 时，起点间距 ≤ 12 cm）。每段按路程等距采样 31 点，在主成分平面拟合圆，按最近帧计算同期基座净转角。
  - 重采样路程 ≥ 75 cm，半径 ≥ 14 cm，扫角 ≥ 240°，距首尾直线最大偏移 ≥ 22 cm，转向一致率 ≥ 90%，相邻采样点扫角 < 50°。径向标准差与离面均方根距离的平方和开根后除以半径，要求 ≤ 25%。
- 无效位姿、非有限关节角或帧序错误会中止导出。筛选只衡量轨迹变化，阈值不代表任务成败。

## 输出

`train.json` 是 LeRobot 路径和可训练编号的列表。每个 `lerobot_path` 指向处理数据的绝对目录，`episodes` 使用该目录内原有编号。没有可用 episode 的目录会省略。脚本不改写数据集，也不重算归一化统计量。

默认在训练清单旁生成 `excluded.json`，可通过 `--excluded` 指定路径。`--output -` 只向标准输出打印训练清单，除非指定排除文件，否则不落盘。`--bundle` 只向标准输出发送含 `train` 与 `excluded` 的对象。

每条排除记录含 `lerobot_path`、`episode_index` 和 `hits`。每个规则按臂和适用关节记录代表区间，`start`、`end` 是从 0 起算的闭区间，`joint` 从 1 起算。R1、R2 取峰值，R3 取极值间区间，R4 取净转角绝对值最大窗口，R5 取合格扫角最大窗口。测量值保留至多六位小数，判定前不舍入。

随附清单覆盖 50 个任务、100 个目录。按 episode 统计，R1 至 R5 分别命中 273、281、121、137、135 条，可重复命中。相对 R1–R3，R4 新增排除 6 条，R5 无新增排除。

| 分组 | 总数 | 排除 | 保留 |
| --- | ---: | ---: | ---: |
| clean | 2,500 | 20 | 2,480 |
| randomized | 25,000 | 294 | 24,706 |
| 合计 | 27,500 | 314 | 27,186 |
