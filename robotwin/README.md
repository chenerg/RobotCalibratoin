# RoboTwin 训练清单

在可读取 `robotwin_processed` 的机器上进入本目录，安装依赖后运行

```bash
python -m pip install -r requirements.txt
python -B filter_episodes.py --root /mnt/sfs_turbo/public/datasets/robotwin_processed \
    --cm 5 --degrees 12 --workers 4 --output train.json
python -B -m unittest -v
```

从本地通过 SSH 只读扫描 ascend-29 时，可直接把脚本传给远端解释器。以下命令将结果写入本地，扫描成功后才替换清单。

```bash
ssh -T ascend-29 'OPENBLAS_NUM_THREADS=1 /mnt/sfs_turbo/public/apps/miniforge3/envs/robot-qc/bin/python -Bu - --workers 4 --output -' \
    < filter_episodes.py > train.json.tmp && mv train.json.tmp train.json
```

## 筛选规则

- 分别读取每个 `RoboTwin__<task>/{clean,randomized}` 的 `meta/info.json`、`meta/episodes` 和 `data`。只取 `splits.train` 指定的左闭右开区间，要求采样率为 30 Hz。
- 用 `episode_index`、`frame_index` 和元数据长度检查边界。仅在同一 episode 内计算相邻帧变化。
- `state_unified[14:21]` 为左臂，`[21:28]` 为右臂。前三维为米制位置，后四维为四元数。位移为欧氏距离乘 100，旋转为归一化四元数点积取绝对值后计算的最短旋转角。
- 任一臂任一相邻帧位移严格大于 5 cm 或旋转严格大于 12°，排除整条 episode。无效位姿或帧序错误会中止导出。快速动作也可能触发，阈值不代表任务成败。

## 输出

`train.json` 是 LeRobot 路径和可训练编号的列表。每个 `lerobot_path` 指向处理数据的绝对目录，`episodes` 使用该目录内原有编号。没有可用 episode 的目录会省略。脚本不改写数据集，也不重算归一化统计量。

随附清单覆盖 50 个任务、100 个目录。与本次 robotwin_preview 筛选记录逐条核对的结果如下。

| 分组 | 总数 | 排除 | 保留 |
| --- | ---: | ---: | ---: |
| clean | 2,500 | 19 | 2,481 |
| randomized | 25,000 | 286 | 24,714 |
| 合计 | 27,500 | 305 | 27,195 |
