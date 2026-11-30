# RealOmni：已解决项与剩余阻塞

近似离线实验覆盖两类录制：左右手均明确标 V4 的 1,177 份，以及左右腕标定与已知 V3 录制成对一致、按 V3 处理的 745 份（下文“V3 恢复录制”）。按型号严格转换仍需确认 V4 的物理 TCP 与开口映射（D2）。项目清单中的 stage 是本地处理批次，可能对应不同的上游发布阶段。

本轮公开资料核查确认，不能把以下所有事项都归结为“必须问供应方或重新实测”：光心参考点、相机字段方向已有公开定义，时间解析单位有官方代码依据，V3 TCP 可以从公开几何推导。供应方指 GenRobot（数据发布方与 DAS 设备厂商），不是 LeRobot；本项目的 `hold` 是自定义 L0 门控。来源与边界见下文“已完成”及[公开契约依据](../evidence/sources/realomni_public_contract.json)。

## V4 型号级转换的输入范围

范围：按元数据扫描全部 8,713 份录制，两手明确标 V4 的 **1,177 份**（均在上游 Stage 3，18 个任务，15.6 小时）。358 份 V3 和 7,178 份型号不明的录制不在范围内。

把 d984ac 的近似处理推广到全部 V4 时，新增的假设与依据（[范围依据](../evidence/sources/realomni_v4_family_scope.json)）：

- **TCP**：沿用下节的候选模型（光心原点修正、CAD 轴、查看器开口映射），去掉录制和源文件绑定，改为按 `device_version: V4` 生效（[模型](../configs/tcp/realomni_v4_device_candidate.json)）。假设所有 V4 设备的 CAD 几何、开口映射和位姿原点约定相同；原点偏移只在一份录制上估计过（两只手相差约 1.5 mm），设备之间的装配差异没有测量。
- **时间**：图像 −36,858,740 ns、开口 +10,641,260 ns，取 d984ac 两手估计的均值，按型号统一应用（`empirical_alignment.scope: device`）。另取 7 份 V4 录制，用角速度互相关核对图像延迟：14 个手样本中位数 −34 ms，大多在 −31～−39 ms，全范围 −25～−49 ms；同一方法在 d984ac 上的读数比原估计小约 4 ms，因此统一偏移后的残差大多在 ±5 ms 内，不到一帧。开口偏移没有在其他录制上复核。
- **复核方法**：按原始 MCAP 及独立几何计算核对两手 TCP、开口、图像帧号和时间修正方向，并与当次发布库逐帧比较。

配置入口：[实验](../configs/experiments/realomni_v4_family_approx.yaml)、[源](../configs/sources/realomni_v4_family_approx.yaml)、[转换](../configs/convert/realomni_v4_family_approx.yaml)、[未冻结验收](../configs/acceptance/acc-v4-family-approx-0.1.yaml)、[清单](../configs/manifests/realomni_v4_family.csv)（stage 1 为每个任务 1 份加 d984ac 的试跑集）。清单、模型和依据由 `scripts/build_realomni_v4_family.py` 生成，图像延迟用 `scripts/estimate_image_latency.py` 估计。QC 沿用 [realomni_v4_approx](../configs/qc/realomni_v4_approx.yaml)，门控不变。

运行设置：支持 NVDEC 源视频解码、SVT-AV1 流式编码和分片图像统计聚合。多 worker 时限制 OpenMP/BLAS 线程。L2 放行的片段按左手、右手各 10 维组合为 20 维状态和动作，并写入左右腕部视频。每次发布的片段编号和状态见运行目录中的 `summary.json` 和 `release/train_episodes_<版本>.json`。

本机保留的 V4 全量库位于 `runs/realomni_v4_production_20261123/`（项目改名前 11-16 的 `runs/realomni_v4_family_full_20261116/` 仍在，计数相同），V3+V4 合并库位于 `runs/realomni_v3_v4_production_20261125/`。读取运行目录 `merged.json` 的 `merged_version`，对应的官方 LeRobot 数据集在同目录的 `lerobot/merged/<merged_version>/`。新转换可使用独立的运行目录。

## V3 恢复录制的近似转换（2026-11-25）

范围：7,178 份只有设备泛称的录制中，有 **745 份**左右腕 `camera_info`（宽高、畸变模型、K、D、`T_b_c`）按左右顺序与某份明确标 V3 的录制完全一致，且每个腕部标定在有型号标签的录制里都只出现在 V3 上，共 21 组标定对（[标定配对依据](../evidence/sources/realomni_v3_recovered_identity.json)，清单由 `scripts/build_realomni_v3_recovered.py` 生成）。抽取时按清单重新核对候选文件与参照录制的 SHA256、参照录制全部消息的型号与标定，推断结果与观测值分开保存。相同的腕部标定说明两台设备用了同一组相机标定，不能独立证明夹爪硬件型号。

- **TCP**：官方 V3 CAD 两指垫接触面质心的中点；记录位姿原点取 camera0 投影中心，在 4 份有标签的 V3 录制上拟合（CAD 根系 [14.53, 0.34, −3.84] mm），其余 14 组标定上做留出重投影，残差只有像素值，没有物理精度界（[模型](../configs/tcp/realomni_v3_recovered_candidate.json)、[几何依据](../evidence/sources/realomni_v3_recovered_geometry.json)、[留出验证](../evidence/sources/realomni_v3_recovered_camera_groups.json)）。轴向约定与 V4 候选相同。
- **时间**：图像 −33 ms、开口 +12 ms，按型号统一应用：图像取 44 只手的拟合中位数（−33.3 ms，范围约 −37～−27 ms），开口取 17 只手的中位数（+12.1 ms）（[依据](../evidence/sources/realomni_v3_recovered_timing.json)）。
- **数据问题**：同一路流里 Header 时间相同的连续消息整组隔离并切段（`timestamp.duplicate_policy: invalidate_group`，[依据](../evidence/sources/realomni_v3_recovered_duplicate_timestamps.json)）；11 只手开口恒定而画面在开合，标 `sensor_fault`；1 份左手开口读数与画面矛盾，整份排除（[开口复核](../evidence/sources/realomni_v3_recovered_opening.json)、[腕部复核](../evidence/sources/realomni_v3_recovered_wrist_review.json)）。

结果：排除 1 份、写入 732 份、拒绝 12 份，1,010 段、8.8 小时、22 个任务。与 V4 库合并后为 2,936 段、2,503,223 帧、23.2 小时、30 个任务（`scripts/merge_realomni_releases.py` 保留两个父库各自的 L0/L1 规则，合并后重跑 L2）。

配置入口：[实验](../configs/experiments/realomni_v3_recovered.yaml)、[源](../configs/sources/realomni_v3_recovered.yaml)、[转换](../configs/convert/realomni_v3_recovered.yaml)、[QC](../configs/qc/realomni_v3_recovered.yaml)、[未冻结验收](../configs/acceptance/acc-v3-recovered-approx-0.1.yaml)、[清单](../configs/manifests/realomni_v3_recovered.csv)。

358 份元数据明确标 V3 的录制还没有进入主合并库。flip_cup 任务交付里试用过：沿用同一 TCP 候选和时间偏移，但只放行逐录制几何与时间复核通过的录制（[任务说明](../configs/tasks/flip_cup_upright/README.md)）。

## V4 近似方法：光心原点候选修正与相对时间对齐（2026-11-12）

根据后续图像/标记/场景点核查，原来的“原始 pose 局部原点 = URDF 根原点”不能作为真实夹持中心的依据。现在以**记录位姿原点为真实投影光心、局部轴沿用 URDF 轴**为显式条件，采用 `p_tcp(w) = p_CAD(w) - [0.0205, 0.0010, -0.0033] m`，旋转保留 CAD 轴约定。开口 50 mm 时的候选平移为 `[94.277, -0.629, -41.344] mm`。

估计依据、适用录制和测量不确定性见[参数依据](../evidence/sources/realomni_v4_empirical_corrections.json)。模型将约 20.79 mm 的原点差异和约 1.1 mm 的开口映射敏感性分别记录。总体物理精度仍待测量。白色标记的位置、相机位置与销轴高度存在不可辨识方向，模型保留原指垫厚度。

相对时间修正以原始位姿 Header 为参考：

| 流 | 左手 offset_ns | 右手 offset_ns |
|---|---:|---:|
| image | -37237106 | -36480373 |
| width | +12762894 | +8519627 |
| pose | 0 | 0 |

统一公式为 `t_corrected = t_header_mapped + offset_ns`。负图像偏移使画面配到更早的位姿；正开口轴偏移等价于在给定位姿时刻查询更早的编码器值。不能同时再移动查询时刻，否则会重复修正。偏移值的整数纳秒表示用于避免大纪元浮点舍入，不代表估计达到纳秒精度；图像到编码器的搜索步长为 5 ms。约 10 ms 的 pose/encoder 差在快速开合时可影响 TCP 数毫米，不能忽略。

实现贯穿模型文件读取、型号/录制/源文件哈希校验、L0 近似状态、prepare 对齐及无效区间、图像匹配、state/action、写库追溯和证据分级。近似配置以 `realomni_v4_approximate_offline` 为独立用途，L0 对允许的候选模型记 warn；严格配置不接受显式未标定模型，`tcp_params:V4` 也不会因存在数值表而升级为通过。训练缓存保留源模型与对齐信息；SO-101 的 TCP 定义仍需单独匹配。

配置入口：[实验](../configs/experiments/realomni_known_v4_d984ac_approx.yaml)、[源](../configs/sources/realomni_known_v4_d984ac_approx.yaml)、[转换](../configs/convert/realomni_v4_approx.yaml)、[QC](../configs/qc/realomni_v4_approx.yaml)、[未冻结验收](../configs/acceptance/acc-v4-approx-0.1.yaml)。

```bash
umi2robot extract --config configs/experiments/realomni_known_v4_d984ac.yaml --run runs/v4_contract --stages 1
python scripts/export_v4_proxy_tcp.py
umi2robot run --config configs/experiments/realomni_known_v4_d984ac_approx.yaml \
  --run runs/v4_single --stages 1 --workers 1
python scripts/summarize_realomni_readiness.py \
  --run runs/v4_single \
  --out runs/v4_single/readiness.json
```

## 已完成

- **开口单位**：官方数据集 README 明确 `magnetic_encoder.value` 为两指间距、单位米。默认源配置改为 `m / scale=1 / offset=0`，将原先因未知单位而无效的开口样本恢复为可检查状态。独立证据项 `gripper_unit:realomni` 绑定话题、字段映射、换算及本地依据文件内容；没有因此确认位姿单位、时间同步或设备精度。
- **公开时间解析依据**：官方工具将毫秒乘 `1e6` 与 Header 差值比较，并对 camera0、pose、encoder 的 Header 时间直接插值；据此已将 `timestamp.unit` 设为 `ns`、语义设为 `header`。这是组合代码证据推断，不是曝光或同步认证；`clock` 和 `verified` 仍分别为 `unknown`、`false`。[固定版本脚本](https://github.com/genrobot-ai/das-datakit/blob/f85ced63c85a9bb4aa096570ba011285674b679d/scripts/export_depth_pointcloud_ply.py)、[官方转换入口](https://github.com/genrobot-ai/das-datakit/blob/f85ced63c85a9bb4aa096570ba011285674b679d/mcap_to_h5.py)
- **时间审计**：用 `scripts/probe_realomni_timestamps.py` 对当前选择的左右图像、位姿和开口流核对 Header、MCAP log time、缺失、倒退与重复。曝光时刻和物理同步精度需要额外依据。
- **参考点和外参方向**：数据集发布方明确链接坐标说明，已据此填写 `pose.reference: camera0_optical_center`；README 明确 `T_b_c` 是 camera→base、排列为 `[tx ty tz qx qy qz qw]`。光心原点不等于光学坐标轴、DAS 局部轴或 URDF 轴可直接互换。旧探针中 `base_link` 与 `eef_pose` 相等，不足以推翻官方原点定义。[官方答复 #10](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData/discussions/10)、[Matrix Studio](https://docs.genrobot.ai/products/matrix-studio#_5-data-instruction)、[字段说明](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData/blob/main/README.md)
- **逐录制元数据**：在原有 MCAP 抽取单遍中读取左右 `camera_info`、`robot_info`、`system_info`；保存计数、来源、首末时间、投影内容指纹和变化。每个话题最多保留 4 个内容变体及首末值，动态时间头、位姿与 CPU/内存变化不当作设备身份变化。
- **相机事实接入**：按左右手保存内参、畸变模型/参数、`T_b_c`、标定尺寸和解码尺寸。参数存在不等于适用；尺寸冲突、录制中参数变化和显式配置冲突保持未确认，L0 报告直接显示原因。
- **设备识别**：只有所选手的明确版本标识一致且无冲突时才识别版本，例如 V4；`das_gripper` 泛称不推定为 V3。设备识别发生在选择 TCP 模型之前。已识别版本并不意味着 TCP 已标定。
- **恒定开口复核**：`Organize_Clutter/desktop_object_sorting/00002/00928.mcap` 的右手视频显示夹垫间距变化，但全部 1960 个开口值不变，已按手标为 `sensor_fault`。该标签表示开口数据不可用，未定位到编码器硬件、采集错绑或记录冻结中的哪一种原因。
- **证据与安装包**：单位依据和复核原图随源码包及 wheel 分发；冻结验收会跟踪单位依据内容。更新配置后使用新 run 或重新传 `--config`，不能只修改已有 normalized 文件。

## 尚未解决的清单

| ID | 事项与现有线索 | 还需要什么 / 完成标准 | 影响 |
|---|---|---|---|
| T1 | 单 V4 录制已确认 Header/ns 及共同记录时间坐标；曝光事件等仍未确认 | 若声明采集同步精度，仍需时钟域、纪元、曝光/采样事件、重置与误差证据 | 单 V4 的格式时间门控已解决；全量默认配置保持未知 |
| T2 | 官方 SDK 给出跨流插值方式；数据卡 Stage 3 栏宣称帧级对齐延迟 <1 ms，但未定义流对、统计方法或旧批次范围 | 补充能对应当前文件范围的同步机制/误差界，或测量共同事件的偏移与漂移。按源文件确认其适用范围 | `clock_relation`、`image_width_sync`、同步精度结论 |
| P1 | 官方查看器与生产者已确认米单位，且 V4 原始双位姿字段全量对应 | 单 V4 scoped 配置使用 `m`；推广到其他数据前确认适用范围 | 单 V4 的 `l0_units` 已解决；不是 VIO 尺度精度认证 |
| P2 | camera0 光心原点及 `T_b_c` 方向已有定义；手册区分 V2 与 V3/V4 轴图 | 对齐 DAS 局部轴、光学轴、URDF/TCP 轴，确认两手世界系关系与重置锚定。原点确认不等于完整旋转/双手关系已确认 | `reference_point`、`hand_frames` 与 TCP 转换 |
| D1 | 全部 8,713 份按元数据扫描（2026-11-16）：1,177 份两手明确标 V4（均在上游 Stage 3），358 份明确标 V3，7,178 份只有设备泛称 `das_gripper`。其中 745 份按双腕标定与已知 V3 录制成对一致，按 V3 处理（2026-11-25，见上文） | 其余约 6,433 份仍需建立录制→设备型号的可靠对应（例如按画面中的手指外形分组后核对）；不把 V3 或 V4 模型套用到没有对应依据的文件 | `l0_device_version`；模型适用范围 |
| D2 | 已取得官方 V4 URDF/指垫网格和查看器开口公式，但没有命名 TCP，且公式与 CAD 间隙不一致（核查过程见 [CHANGELOG](CHANGELOG.md) 2026-11-11 一节） | 找到适用硬件/指垫版本的 TCP 定义与开口映射，解决资产差异。当前可复算 CAD 名义点不能升级为严格已确认变换 | 当前单 V4 的唯一必需阻断；`l0_device_version`、`tcp_params:V4` |
| C1 | 部分录制有双手 `camera_info`，标定为 640×480，视频为 1600×1300；官方讨论 #9 已有相似问题，当前未见答复 | 获取明确的缩放/裁剪/填充契约或原设备高分辨率标定，并解释 1300 高度和 equidistant 参数适用性。有明确像素变换即可计算新 K，无需为格式转换重新物理标定 | 严格配置阻塞；原始 RGB 配置仅诊断。需要相机几何时仍须解决，不能盲目缩放或仅清除 unresolved |
| C2 | 部分录制缺少 `camera_info`；SDK 提供按设备和分辨率读取标定的命令 | 获取与历史采集设备/会话关联的 YAML 或补档。当前设备读取方法只是获取线索，其他设备的 K 不能直接借用 | 严格配置阻塞；原始 RGB 配置仅诊断 |
| H1 | 任一手整段开口恒定时 L0 要求复核 | 查看该手画面。夹爪开合而读数恒定的标 `sensor_fault`，确实没有使用夹爪的标 `unused_gripper`，写进 `reviews.opening_constant` 后续跑 | 尚未复核的录制为 hold，逐录制状态见当前运行的 `release/outcomes.json` |
| O1 | 0–0.103 m 软件范围有数据集、Controller 文档和 SDK 支持；当前 0.30 mm 是工程 QC 容差 | 若要声称测量精度已认证，仍需版本、传动关系及误差预算；未找到 1:1 或 103.002 mm 钳位证明。保留工程策略与物理精度声明的区别 | `opening_range:realomni` 的物理依据仍“证据不足”；并非采用透明 QC 容差就必须认证全部传感器 |

每项补证应包含：确切文件/设备范围、来源版本、检查方法、结果、误差或未测部分。发布方明确的数据集字段契约通常足以确认格式，不要求逐录制重新物理证明；实际精度、冲突参数和设备关联需要单独处理。公开检索未命中不等于网上绝无答案。

具体资料入口：[相机问题 #9](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData/discussions/9)、[SDK 分辨率标定命令](https://github.com/genrobot-ai/gen_con_sdk_cplus_release#73-device-utilities)、[V3 模型](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData/blob/main/DAS_Gripper_V3.zip)、[官方版本/模型链接（本轮跳登录）](https://zcnma1sv5kma.feishu.cn/wiki/CKpbwye45iOlrckukIPc5hKCndh)、[Controller 米制与范围说明](https://docs.genrobot.ai/zh/products/das-controller)。

## 证据位置与复核方式

- 单位来源：[来源快照](../evidence/sources/realomni_gripper_unit.json)、[证据登记](../evidence/gripper_unit__realomni.yaml)。
- 公开契约：[时间解析、参考点及相机字段依据](../evidence/sources/realomni_public_contract.json)。
- 恒定开口：[逐手标签](../configs/reviews/realomni_opening_constant.yaml)、[源摘要及原始帧定位](../evidence/reviews/realomni_00928_right.json)、[第 300 帧](../evidence/reviews/realomni_00928_right_0300.png)、[第 600 帧](../evidence/reviews/realomni_00928_right_0600.png)。
- 每份 normalized 的 `meta.source_metadata` 保存本次完整抽取中收集的元数据；每份 L0 报告的相机检查列出尺寸和冲突。
- `sensor_fault` 标签运行时按相对路径或 recording ID 匹配；证据 JSON 另存原文件 SHA256，当前标签加载器不自动验证这个 SHA256。若替换了同路径原始文件，必须重新复核标签。

只登记 `evidence/` 不会自动改源配置或解除 L0。L0 检查实际输入定义和数据；证据登记用于发布证据等级及第 2 层验收。

## 重新验证

在安装了项目依赖的环境运行，使用独立输出目录；原始 MCAP 不修改：

```bash
umi2robot run --config configs/experiments/exp001_realomni_500g_raw_rgb.yaml \
  --run /path/to/new-raw-rgb-run --stages 1 --workers 6
python scripts/probe_realomni_timestamps.py --run /path/to/new-raw-rgb-run \
  --out /path/to/new-raw-rgb-run/timestamps.json
python scripts/summarize_realomni_readiness.py --run /path/to/new-raw-rgb-run \
  --out /path/to/readiness.json
```

退出码 3 且摘要为 `blocked` 表示有数据门控未满足。可以从本次运行的 L0/L1/L2 报告和就绪情况摘要定位原因。

## 关于探索性 RGB 实验

当前默认 RGB 训练不使用内参做去畸变或投影，官方 DataKit 的原始图像解码也不依赖 K/D；标定强门控是本项目用途策略，非 LeRobot 或官方解析器的统一要求。[官方解析器](https://github.com/genrobot-ai/das-datakit/blob/main/utils/topic_parser.py) 现在已建立独立的原始 RGB 实验：标定仅作诊断，保留未知状态并使用新 purpose/run。该诊断也保留录制中尺寸变化、显式标定冲突等发现，不代表这些问题已修复。转换仍沿用现有图像缩放配置，原始 MCAP 不改。时间、位置单位和实际 TCP 变换仍是当前计算链的依赖，不能随相机门槛一并豁免；原严格配置和验收结论不受此实验替代。
