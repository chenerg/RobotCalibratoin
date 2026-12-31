# AgiBotWorld Beta · 头部相机下的左右 TCP

## 定义与计算

当前默认在 55 维 State 和 Action 中写入双臂关节角、左右 TCP 与夹爪开度。坐标系是当帧头部相机光学系，OpenCV 右手约定，X 向右、Y 向下、Z 向前。位置单位为米，姿态是将工具坐标轴映射到头部光学系的 xyzw 单位四元数，逐帧保持符号连续。

**固定 TCP · 闭合指尖** 取高德 G1 两侧指垫刚好接触时两个最前端之间的中点。原点固定在夹爪基座局部 Z 轴正向 229.3802 mm 处，对应法兰局部 +Z 256.1802 mm。相对上一版闭合指垫中心，两个工具原点都沿局部 +Z 前移 20.1793 mm。夹爪开合不改变固定工具变换。

## TCP 局部坐标系

按[统一坐标系规范](../README.md)导出 `T_head_optical_from_tcp`，头部光学系为 OpenCV 右、下、前。左右 TCP 的 +Z 从手腕指向指尖，+X 沿开合轴，+Y 背离腕部相机。先按两指铰点和 Z 轴算出法向，再按 G1_120s.yaml 中各自的相机安装侧选择 Y 的符号，最后取 X = Y × Z。两侧结果都与各自的 gripper 基座同向。标称安装位置只用于确定符号。逐段读取高德 local_pose_best.json，要求每侧腕相机光心在对应 TCP 中的 Y 为负。缺失或不通过则停止该段导出。

[双手轴向检查](../../standard_v3/axes.html) · [65,843 段腕相机侧向核验](checks/wrist_sides.json)。新版 tcp-tip-v3 相对于本项目的 tcp-tip-v2 有 R_new = R_old @ Rz(+90°)，平移不变。该转换只适用于旧版固定闭合指尖数据。

[几何推算](tools/tcp_geometry.py) 使用高德 [URDF](assets/g1/G1_120s.urdf)、G1_120s.yaml 闭环约束和 gripper_link5.glb。由于零角时指垫网格穿插约 0.925 mm，先解出刚接触的关节角约 0.00934 rad，再取指垫网格在基座 +Z 上的最远投影。两侧指垫对称。[坐标轴计算](tools/tcp_frame.py) 结合铰点和腕相机安装侧，生成 [TCP 变换](assets/g1/tcp_frame.json)。这是模型名义点，尚无真机 TCP 实测值。

[回放示例](../../standard_v3/index.html#ep=687380&cam=head&eef=tip&ref=1) 的各彩色箭头从 TCP 原点出发。灰色参考点仅供对照，不影响左右 TCP 读数与导出。坐标轴长度只控制绘图。TCP 到当前相机的旋转矩阵按列显示局部 X、Y、Z，末列为平移。JSON 中 eef_in_selected_camera 记当前视角的矩阵，eef_head_optical 和 [样例数据](../../agibot_tcp_unified_preview) 均以头部光学系为准。

记 T_A_B 将 B 变换到 A。B 为 body_link2，H 为 head_link2，C 为头部光学系，G 为虚拟 TCP（含上述偏移）。

    T_C_G(t) = inverse(T_B_H(t) @ T_H_C) @ T_B_G(t)

T_H_C 取唯一匹配片段的 local_pose_best.json 中 head.p、head.q（wxyz），将相机原始轴前、左、上转换成右、下、前。两条链的共同前缀在相对变换中抵消，因此不需要腰部关节、全局定位、额外 0.3 m 修正。腕部相机外参用于轴向核验。在已有的 20 段中，用基座与 body_link2 分别计算的相对法兰矩阵最大元素差小于 7e-16。K 和畸变用于投影验收，不参与三维相对位姿计算。

## 所需文件与当前覆盖

- ascend-29 的 `/mnt/sfs/public/datasets/agibot/standard_v3/task_*/` 是只读转换库。读 meta/info.json、episodes.jsonl、unified_train_index.jsonl 和索引指向的 Parquet。保留 task_id、任务内 episode_index、frame_index、timestamp、有效掩码、原训练 window 和视频偏移。20 段实测 state_unified 前 14 个量为左、右各 7 个臂关节（rad），14:21 和 21:28 为原始双法兰位姿（xyz 和 xyzw），可供独立核验，不能把 v3 序号直接当作智元 Episode ID。
- 头部两关节必须逐帧配对。优先取同 Task 和智元 Episode 的官方 proprio_stats.h5 中 state/head/position。正式转换默认从[仓库内的已核验缓存](metadata/joints)读取头部关节角，预览样例使用同段 BAAI 转换数据中的头部关节角。匹配完整 action_config、帧序和长度后，要求 14 个臂关节及左右夹爪反馈逐帧一致。样例的来源版本和偏移在 episodes.jsonl。缺头部状态时停止该段的计算，不假设零角度。
- [严格匹配清单](metadata/strict.csv) 来自之前的标准库扫描与[智元 Beta task_info 固定版本](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta/tree/2252b3fdc88dc67fa5d5e4b771e1b86f5e71c278/task_info)的本地匹配缓存。完整动作标注的签名是按键排序、UTF-8 紧凑 JSON 的 SHA-256。任务内只接受唯一非空命中。metadata/crosswalk.csv.gz 覆盖 135,638 段，包含本次排除的 142 条依赖顺序的匹配及 69,653 条无匹配记录。
- assets/dreamtrue 是本地缓存的 [DreamTrue 标定包](https://modelscope.cn/datasets/huoxingdawang/DreamTrue/tree/master/calibration)。metadata/head.parquet 按 Task 和 v3 序号索引 65,843 个高德头部配置，含智元 ID、完整路径、动作签名、原始 K、畸变、头部挂载位姿、左右腕光心、numeric_ok 和 wrist_side_ok。全部通过基础数值检查，尚未全量验证几何配准。无平均标定或 YAML 默认相机回退。
- assets/g1 保存本地缓存的[高德 G1 模型](https://modelscope.cn/datasets/huoxingdawang/DreamTrueAssets/tree/master/agibot/G1_120s)、闭环配置和网格。feedback_to_gap_mm.json 是回放使用的经验映射，只用于呈现夹爪开合。用 SHA256SUMS 核对资产。相机外参不参与修改 URDF。

## 输出目录与训练读取

[每个 Task 一个 LeRobot v3 数据集，每个 Episode 一个 Parquet。查看导出和 Causal-WAM 加载说明](LEROBOT.md)。下述 55 维样例是打包前的中间数据。

[旧版 55 维样例（不含关节）](../../agibot_eef_55d_hold_valid_preview) 由 preview.py 从已对齐的 20 段缓存生成。每段单独存储 Parquet。info.json 记录布局和坐标约定，episodes.jsonl 记录原索引、逐段标定、指令来源和检查结果。保留帧号、时间戳、任务和片段索引。视频由 source_root / source_task / source_index.views[k].path 引用，帧号为 frame_offset + frame_index，不复制视频。

state_unified、action_unified、mask_state、mask_action 均为 float32[55]。四列从零初始化，只填以下槽位。位姿顺序为 x, y, z, qx, qy, qz, qw。下标从 0 开始，右端不含。

| 槽位 | State[t] | Action[t] |
| --- | --- | --- |
| [0:14] 双臂关节角（左 7、右 7，rad） | 当帧实测 | 下一帧实测 |
| [14:21] 左 TCP | 当帧光学系 C_t 下的 TCP | 下一帧 State 的左 TCP，参考系 C_(t+1) |
| [21:28] 右 TCP | 当帧光学系 C_t 下的 TCP | 下一帧 State 的右 TCP，参考系 C_(t+1) |
| [28:30] 左右开度 | 当帧实测 | 当帧指令 |
| [30:55] 填充 | 0，掩码 0 | 0，掩码 0 |

0 闭合，1 张开。优先直接读取 action_unified 的开度。样例缓存仅有 source.action_unified，按已核对的元数据用 1 减当帧闭合指令。指令掩码独立，开度为零且掩码为 1 表示有效闭合。

关节动作沿用 standard_v3 的 next_measured 定义，从下一帧 state_unified 取值。每个 Episode 内连续的相邻帧均生成关节和 TCP 目标。末帧的 Action[0:28] 复用同帧 State[0:28]，对应 mask_action[0:28] 全为 1，将保持当前关节角和位姿作为有效目标。末帧夹爪仍使用当帧控制指令及独立掩码。内部断点不跨越，关节和 TCP 目标及其掩码置零。

valid_eef_actions 包含末帧保持动作，valid_eef_pairs 只统计整段内有真实下一帧的有效配对。window_eef_pairs 只统计训练窗口 [lo, hi) 内起点为 lo 至 hi-2 的有效配对。训练窗口仅限制采样，不修改逐帧掩码。全量处理前，需要将上游内部断点传给 pack 的 pair_ok，并核验各子段标定。预览未做全量几何验收。

可用 --format tcp 生成旧版独立 TCP 列用于对照。默认 55 维输出不额外保存 source.* 向量。

## 质量控制与不合格处理

1. 身份或状态异常。标定路径、动作签名或状态链不一致时隔离整段，保留源 ID 和失败原因。检查左右臂顺序、四元数顺序、关节跳变、视频偏移和时钟。可以用已知异常的 Task 709 EP 883695 做反例。不要靠调外参修复错段。
2. TCP 核验。用逐帧双臂和头部关节角、对应片段的头部标定及 G1 模型计算固定 TCP。验证输入有效性、旋转矩阵、四元数和动作时序。转换不再检查旧法兰位姿或读取腰部关节，旧版样例可能保留历史诊断列。
3. 几何验收。按动作和深度抽取多帧，覆盖左右臂、边缘视场和快速运动。人工或分割提取可见的腕壳、指爪和手臂轮廓，剔除遮挡，按左右臂分别统计重投影误差中位数、P90、轮廓 IoU、有效帧及关键点数量。张开时固定 TCP 不一定重合于当前两指尖的中点，不应直接将两点距离视为配准误差。现有回放假定 640×360 全幅拉伸到 640×480，fy、cy 乘 4/3。验收前需要核实实际缩放、裁切与畸变处理。
4. 区分运动相关错位、画面尺度偏差与稳定的刚体偏差。先排查时间和图像几何，之后才允许在该段上固定 K、用分散到多帧的可靠 2D/3D 对应点优化挂载外参，以不同帧独立验证。保留高德原值、候选修正、前后指标、版本和审核记录。只有确认过的修正版才能另版发布。相机外参修改后重算两侧全部帧。
5. 发布建议。建立 qc/episodes.parquet、qc/frame_flags.parquet、overrides/ 和 train_index.jsonl。按人工复核的好坏样本确定像素误差门限。通过的片段进入训练白名单，无法判断、证据不足或未通过的片段保留索引与原因，禁止自动替换成其他段或平均外参。单帧问题保留原时间轴，禁用覆盖该帧的训练窗口。目前没有自动放行或配准修复，所有样例 train_ready=false。

## 复核

使用 requirements.txt 中的 Python 依赖，在本目录执行。预览和验证命令依赖工作区既有回放缓存和浏览器测试导出的坐标。预览输出目录必须是新的，不覆盖旧结果。

```sh
shasum -a 256 -c SHA256SUMS
python tools/tcp_geometry.py
python tools/tcp_frame.py
python tools/index_calibration.py
python tools/audit.py ../../standard_v3
python tools/preview.py ../../standard_v3 ../../agibot_eef_55d_recheck
python tools/preview.py ../../standard_v3 ../../agibot_tcp_unified_preview_recheck --format tcp
python tools/verify_55d.py ../../standard_v3 ../../agibot_tcp_unified_preview_recheck ../../agibot_eef_55d_recheck
python tools/verify_preview.py ../../standard_v3 ../../agibot_tcp_unified_preview_recheck ../../agibot_tcp_tip_preview
```

[正运动学检查](checks/fk20.json) · [独立计算与浏览器抽查](checks/tcp_unified_preview.json)

## 头部相机 TCP 投影与人工标注

在 agibot 目录中运行，依赖 requirements.txt 中的 OpenCV。输入为本项目导出的 tcp-tip-v3 LeRobot 根目录，也可以直接指定单个 task_357 目录。输出必须是新目录，视频链接需要可读。

```bash
python tools/project_tcp.py /path/to/lerobot --out tcp_projection -n 5
python tools/test_project_tcp.py
```

本机预览可使用已匹配的 standard_v3 缓存替代视频，每个任务的缓存只对应一个 Episode。

```bash
python tools/project_tcp.py ../../agibot_lerobot_6d_preview --cache ../../standard_v3 --out tcp_projection_preview
```

- 默认将完整 Episode 等分成 5 段，抽取各段中心帧，短片最多取实际帧数。用 `--frames N` 或 `-n N` 调整，用 `--window` 限定训练窗口。视频帧号为 frame_offset + frame_index。
- 投影使用当帧 State 中的左右 TCP 和逐段 head.parquet 的 K_raw。假设全幅独立缩放到图像宽高，应用 k1、k2、p1、p2、k3。已去畸变且沿用同一内参时用 `--undistorted`。裁剪或改过内参的图像需另行校准。
- 双击输出中的 index.html 离线查看，保留整个文件夹。每个 task 目录内有采样图、带 _tcp 后缀的投影图及 data.js 投影数据。青色圆圈为左手，粉色菱形为右手，红绿蓝分别为 X、Y、Z 正向。默认轴长 60 mm，可通过 `--axis-mm` 调整。原点在画外或相机后方时仅提示。summary.json 列出失败项，存在失败时命令返回非零状态。
- 同一 Episode 的所有检验帧在一页平铺，可选每行 1、2、3 帧。点击帧标题选择审核帧。用上一个或下一个 Episode 按钮或左右方向键切换片段，任务边界自动衔接。选择“标左手”或“标右手”后点击参考点，查看与投影的欧氏像素距离，可切换原图并记录审核结果。标注暂存于浏览器，使用“导出标注 JSON”保存。left/right 是原图像素坐标，projected 为计算值，原点在图像左上。固定闭合 TCP 在夹爪张开时可能没有对应的可见点。该页面不拟合或修改外参，也不自动放行数据。
