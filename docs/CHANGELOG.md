# 修订记录

按时间倒序记录设计决策、接口和配置迁移。

现行规则与已知问题见 [ARCHITECTURE.md](ARCHITECTURE.md)（已知问题在第 12 节；原 IMPLEMENTATION.md、文档索引和 validation 说明已于 2026-11-26 并入架构文档和项目 README），RealOmni 的模型适用范围和待补证据见 [REALOMNI_BLOCKERS.md](REALOMNI_BLOCKERS.md)。

## 2026-11-30 仓库整理（未发布）

| 位置 | 问题 | 修订 |
|---|---|---|
| `.gitignore` | `RealOmni task data/`（任务交付的原始副本与导出库，约 9.5 GB）不在忽略列表里，`git add -A` 会把它加进仓库 | 加入忽略列表 |
| 证据依赖 | `evidence/sources/realomni_known_v4_d984ac_contract.json` 按路径引用 `runs/realomni_raw_rgb_20261111/strict_evidence_20261111/` 下 5 个审计 JSON，V3/V4 运行都记录它们的摘要，但 `runs/` 不进 git：新检出的仓库里依赖记为 `MISSING`，`test_v4_approx_project.py` 的契约测试失败（2d4328c 起即如此） | 用 `git add -f` 按原路径跟踪这 5 个文件（约 42 KB，不含凭据或绝对路径）。路径和内容摘要都不变，已有运行不受影响 |
| flip_cup 任务交付 | 配置、清单、候选表、复核记录和脚本都在 `runs/flip_cup_upright_bimanual_20261126/`，`runs/` 不进 git，单靠仓库无法重做 | 移到 [configs/tasks/flip_cup_upright/](../configs/tasks/flip_cup_upright/README.md)、`scripts/tasks/flip_cup_upright/`、`evidence/sources/flip_cup_upright_*`、`evidence/reviews/flip_cup_upright/`。数据文件逐字节不变；配置只把绝对路径换成项目内相对路径（解析后与运行快照一致）；三个脚本改成从仓库读取输入，并可把结果写到别处。改后在原运行目录上复跑，`unknown_l0_audit.py`、`summarize_coverage.py` 的输出与原件逐字节相同，`assemble_task_quality.py` 只有复核文件的引用路径改为仓库位置 |

## 2026-11-26 flip_cup_upright 任务交付；文档合并（未发布）

把 `flip_cup_upright` 的双手录制做成一份独立的双臂数据集：506 份原始录制按画面复核出 501 份双手操作，按型号分 V4、V3 恢复、V3 显式、型号未核实四个分支分别转换，前三个分支放行 91 份、99 段、41,164 帧，合并后 L2 通过；逐段画面复核 85 段完整。V3 显式分支是首次使用：元数据两手明确标 V3 的录制沿用 V3 恢复的 TCP 候选与时间偏移，但只放行逐录制几何与时间复核通过的 12 份。结果与复现步骤见 [任务说明](../configs/tasks/flip_cup_upright/README.md)。

文档合并：IMPLEMENTATION.md 的放行、验收、恢复与训练规则并入 [ARCHITECTURE.md](ARCHITECTURE.md) 相应章节和项目 README，外部输入与已知问题在架构文档第 12 节；文档索引改为 README 末尾的表；`docs/validation/` 的实测记录从工作树移除，仍可用 `git show 2d4328c:docs/validation/<文件>` 查看；`requirements-macos-py312.lock.txt` 改名为 `requirements.txt`（内容为同一份固定版本列表）。

## 2026-11-25 V3 录制恢复、重复时间戳隔离与 V3/V4 合并发布（未发布）

起因：全部 8,713 份录制中只有 1,177 份两手明确标 V4，7,178 份只有设备泛称，无法套用任何 TCP 模型。

| 位置 | 问题 | 修订 |
|---|---|---|
| 设备识别（`adapters/realomni_identity.py`、`realomni_metadata.py`） | 未标型号的录制一律停在 `l0_device_version` | 新增 `device_identity: {method: v3_ordered_camera_pair}`：左右腕 `camera_info`（宽高、畸变模型、K、D、`T_b_c`）按左右顺序与某份明确标 V3 的录制完全一致，且每个腕部标定在有型号标签的录制里都只出现在 V3 上，才按 V3 处理。清单逐行写明候选文件与参照录制的 SHA256 和两腕标定摘要；抽取时重新核对两个文件的摘要、参照录制全部消息的型号与标定、候选整份录制内标定不变；推断结果与观测值分开记在 `source_metadata.device_version.inference`。共 745 份、21 组标定对（`scripts/build_realomni_v3_recovered.py`，[依据](../evidence/sources/realomni_v3_recovered_identity.json)）。相同的腕部标定不能独立证明夹爪硬件型号 |
| V3 TCP（`configs/tcp/realomni_v3_recovered_candidate.json`） | 没有 V3 的夹持点模型 | 用官方 V3 CAD 两指垫接触面质心的中点，记录位姿原点取 camera0 投影中心：在 4 份有标签的 V3 录制上拟合投影中心（CAD 根系 [14.53, 0.34, −3.84] mm），在其余 14 组标定上留出验证指垫轮廓重投影，残差只以像素报告。`physically_calibrated: false`（`scripts/build_realomni_v3_tcp.py`，[依据](../evidence/sources/realomni_v3_recovered_geometry.json)） |
| V3 时间 | V4 的偏移不适用 | 按型号统一应用图像 −33 ms、开口 +12 ms：图像为 44 只手的拟合中位数 −33.3 ms，开口为 17 只手的中位数 +12.1 ms（[依据](../evidence/sources/realomni_v3_recovered_timing.json)）。相对流对齐估计，不是曝光标定 |
| 重复时间戳（`adapters/realomni.py`） | 同一路流里连续多条消息的 Header 时间相同，插值和取帧无法区分 | 源配置 `timestamp.duplicate_policy: invalidate_group`：每组相同时间只留第一行并标为无效、其余删除，记一条无效区间（含源行号和解码帧号），由准备片段切开；时间倒退直接报错。未知策略名报错（[依据](../evidence/sources/realomni_v3_recovered_duplicate_timestamps.json)） |
| 开口复核 | V3 恢复录制里有整段恒定或与画面矛盾的开口 | 456 份有平台段，筛查后 11 只手标 `sensor_fault`（[恒定开口标签](../configs/reviews/realomni_v3_recovered_constant_openings.json)）；1 份左手开口读数与画面中的开合矛盾，整份排除（[排除记录](../configs/reviews/realomni_v3_recovered_recording_exclusions.json)、[依据](../evidence/sources/realomni_v3_recovered_opening.json)） |
| 合并发布（`pipeline/release.py`、`scripts/merge_realomni_releases.py`） | 训练清单要求所有行的用途和 L0/L1 规则版本相同，V3、V4 两个已发布库无法合成一个训练库 | `rule_versions.by_device`：合并库的每一行按其设备型号核对父库的用途和 L0/L1 规则版本，L2 用合并库自己的结论。合并脚本逐个核对父库（内容摘要、训练票、L2、双腕结构、每段的型号推断、TCP 模型和时间修正与父运行一致），要求各父库的 L2 检查与机器人质检配置相同；用官方 SDK 合并且不重新编码视频，合并后重跑 L2，核对视频文件与父库逐字节相同、每段的任务与边界、抽样帧的 SDK 张量和全部数值行的摘要；会话按全部录制重新分配；最后跑机器人适配质检。合并库版本包含合并脚本本身的内容摘要 |
| QC 与验收配置 | 无 | `configs/qc/realomni_v3_recovered.yaml`（门控与 V4 近似相同，用途 `realomni_v3_recovered_approximate_offline`）、`configs/acceptance/acc-v3-recovered-approx-0.1.yaml`（未冻结） |

结果：V3 恢复 745 份，排除 1 份、写入 732 份、拒绝 12 份，1,010 段、8.8 小时、22 个任务（`runs/realomni_v3_recovered_20261125/`）。与 V4 库（1,926 段）合并为 2,936 段、2,503,223 帧、23.2 小时、30 个任务，L2 通过（`runs/realomni_v3_v4_production_20261125/`，合并库版本 `c60489333e785b75eb82`）。

## 2026-11-23 发布后的 SO-101 适配质检；录制 ID 绑定原始文件摘要（未发布）

| 位置 | 问题 | 修订 |
|---|---|---|
| 适配质检（`robot/quality.py`、`quality_input.py`、`trajectory_qc.py`、`quality_constraints.py`） | L2 只说明数据能训练，不说明 UMI 轨迹在两台 SO-101 上能否执行 | 实验配置可写 `robot_qc.config`，`run`/`release` 在 L2 放行后自动筛查全部已发布 episode，也可单独运行 `umi2robot robot-qc`，或用 `--robot-qc-config` 换一套摆放。每只手从给定起始关节姿态出发，把示范的相对 TCP 轨迹接到 FK(起点) 上，逐帧做有界局部 IK，记录位置/朝向残差、关节限位、关节步长与速度、开合事件，以及已标定时的桌面距离和两臂折线间距。结果写在 `robot_qc/<screen_id>/`，状态写在运行根目录 `summary.json` 的 `robot_qc`；质检出错时 CLI 退出码为 3。通用训练仍只看 L0/L1/L2。说明见 [ROBOT.md](ROBOT.md) 末节 |
| 质检配置 | 无 | `configs/robot_qc/bi_so101_pilot.yaml`：两臂都用单臂 tableclean 数据第 0 帧的关节读数作假设起点，桌面、两底座标定和关节速度限值留空（结果中记为待验证）。V4 两份近似实验已启用 |
| 录制 ID（`adapters/base.py`、`adapters/mcap.py`） | 按路径计算的录制 ID 随项目目录改名而变，单录制证据里登记的 ID 对不上 | `RecordingRef.pipeline_id` 统一计算录制 ID；清单可加 `published_recording_id` 列，只有相对路径在数据根目录内、清单给出完整 SHA256 且与文件内容一致时才沿用该 ID，最终 ID 与按路径计算的 ID 一起查重。目前只用于 d984ac 单录制清单 |
| 安装包 | wheel 不含 `third_party/` 下的官方 URDF | `setup.py` 把 `third_party/` 一并打进资源目录；`MANIFEST.in` 收录 `*.csv`、`*.urdf` 和 LICENSE |
| 实验配置 | `run_root` 指向 11-11/11-12 的具体运行目录 | 改为 `../../runs`，新运行默认写到 `runs/<实验 id>/` |

迁移：项目目录改名后按路径计算的录制 ID 全部变化，代码指纹也已改变，已有运行目录下次运行会整体重建。V4 全量在 `runs/realomni_v4_production_20261123/` 重跑，计数与 11-16 相同：1,142 份写入、12 份 hold、23 份拒绝、1,926 段。

## 2026-11-19 改名与验收路径修订（未发布）

项目由 ego2lerobot 改名为 Umi2Robot，SO-101 来源模板改用双臂布局。

| 位置 | 问题 | 修订 |
|---|---|---|
| 验收第 1 层（`acceptance/service.py`） | 把验收配置引用的数据源、转换配置文件和运行记录里的配置逐项比较。配置改成项目内相对路径以后，运行记录里是解析后的绝对路径（依据文件、TCP 模型文件），两边永远不相等，真实数据的运行没法和验收配置绑定；合成自检拿运行记录当参照，测不出来 | 路径解析抽成 `configuration.resolve_source_paths`、`resolve_convert_paths`，运行和验收用同一套；用仓库里的两组真实配置加了测试 |

项目定名 Umi2Robot。包、命令和 pip 包名由 `umi2lerobot` 改为 `umi2robot`（代码在 `src/umi2robot/`），数据集清单文件改为 `_umi2robot.json`，环境变量改为 `UMI2ROBOT_*`，质检报告标题改为“Umi2Robot QC”。格式标识 `umi-*-0.4`、片段目录 `_umi/`、`robot_type: umi_tcp` 和原始数据目录 `RealOmni UMI data` 不变。

迁移：

- 已装的旧包先卸载再重装：`pip uninstall -y umi2lerobot`，然后 `pip install -e . --no-deps --no-build-isolation`。
- 重新生成的数据集使用 `_umi2robot.json` 项目清单，运行和验收按现行代码与配置指纹绑定。
- 可编辑安装把项目 `src/` 的绝对路径写进了环境（`__editable__.umi2robot-0.3.1.pth`）。项目文件夹改名或移动以后，要在新位置重新执行上面的安装命令。
- macOS 上的默认位置也换成了新名字：两份 exp001 实验配置的 `run_root` 是 `/Volumes/Determ_SSD/umi2robot_runs`，架构文档里的代码目录是 `~/data/umi2robot`。SSD 上已有的运行目录仍叫 `ego2lerobot_runs`，不传 `--run` 时新运行会建新目录；Linux 上一直用 `--run` 指定，不受影响。

## 2026-11-18 SO-101 夹爪与 TCP（未发布）

起因：`tcp_offset_m` 的注释写着“两指尖中点相对 `gripper_frame_link` 的偏移，实测（官方没有给出）”，一直是 0。用官方仓库同一提交的夹指网格按 URDF 的变换摆放后发现，`gripper_frame_link` 的原点在固定夹指的内侧面上，离指尖约 6 mm。SO-101 一个夹指固定、一个转动，两指中点随开口横向移动半个开口，不存在一个固定的偏移。

| 位置 | 问题 | 修订 |
|---|---|---|
| TCP（`robot/so101.py`） | 固定的 `tcp_offset_m` 只能在一个开口下与数据侧“指垫中点”的 TCP 对上；保持 0 时横向差半个开口 | 新增 `tcp: pad_midpoint`：TCP = tip_link 原点沿固定指垫面的法线外移“一片指垫的厚度 + 半个开口”。沿用已有的随开口变化的 TCP 机制，`fk`/`ik` 必须给开口。与 `tcp_transform`、非零 `tcp_offset_m` 同时出现时报错 |
| 夹爪换算（`GripperMap`） | 读数与夹指转角成线性，开口与转角不成线性；闭合、全开两点连线在中段差 2 cm 以上 | 新增 `gripper.model: jaw`（`JawGripperMap`）：读数 → 转角 → 开口按夹指几何算。开口沿固定指垫面的法线量；活动指尖转过最远点（约 99°）后按最大开口封顶。`linear` 仍是默认，旧配置不变 |
| 几何量来源 | 无 | `scripts/so101_gripper_geometry.py` 从官方 URDF 和两个夹指网格导出 `gripper.geometry`，并用网格核对公式：开口 62 mm 以内相差不到 0.06 mm，更大时约 0.5 mm（指尖圆角）。结果在 `evidence/sources/so101_gripper_geometry.json` |
| 每条臂的标定 | 两点标定的四个数要实测，没有工具 | `scripts/calibrate_so101_gripper.py`（`robot/jaw_calibration.py`）：用“指垫刚碰到的读数、夹住已知宽度物体时的读数、全开时的指尖间距、LeRobot 标定文件里的行程、指垫厚度”中的任意几项，最小二乘求闭合角、张开角和指垫厚度，并给出每条测量的残差 |
| TCP 坐标轴 | SO-101 的 TCP 轴就是 `gripper_frame_link` 的轴，和数据侧 TCP 轴的含义不同，相对位姿里同一个数在两边是不同的物理方向 | `tcp_rotation_xyzw: [-0.5, -0.5, -0.5, 0.5]`：x 沿夹指指向指尖，y 从活动夹指指向固定夹指（固定夹指相当于左指垫），z 朝腕部相机一侧。x、y 由夹爪本身决定；z 的正方向按官方腕部相机支架的位置取，支架的两个 M3 螺钉孔在官方网格里只出现在夹爪本体的一面。`scripts/so101_tcp_axes.py` 导出，结果在 `evidence/sources/so101_tcp_axes.json`。2026-11-19 对照实物照片核对：相机装在能看到活动夹指 4 颗舵盘螺丝的那一面，与此一致 |
| 关节零位修正 | 模型假定 LeRobot 的关节读数就是 URDF 的关节角。腕转不成立：LeRobot 标定不扫腕转的范围，它的 0° 是标定“中间姿态”时夹爪的朝向。`determ_follower_arm` 录的数据里腕转读数一直在 0° 附近，而画面显示腕部相机在夹爪正上方，按 URDF 这应该是 −87.2° | 机器人配置新增 `joint_zero_offsets`（URDF 关节角 = 读数 + 修正量），FK、IK、执行检查和真机核对都经过它。这条臂填 `wrist_roll: -87.2`，按画面只能定到 ±10° 左右。修正后真机数据里夹爪“相机一侧”相对正放的滚转是 −6°～12°（中位数 1°），与 UMI 数据一致；不修正是 −87°。依据见 `evidence/reviews/so101_tableclean_wrist_roll.json` |
| 参考数据与双臂结构 | SO-101 的来源模板是单臂、空的；质检模板里开口范围是从 RealOmni 抄来的占位值，相机内参缺失会整份 hold | 以前单臂录的数据（DerekLX/lerobot_tableclean）只作参考，不转换：`scripts/probe_so101_dataset.py` 按读数的最小步长判断出五个关节都是角度制（步长 360/4095°），夹爪步长对应 1474 个刻度，与校准文件一致。来源模板 `configs/sources/so101.yaml` 改成 LeRobot `bi_so_follower` 的双臂布局（左臂六列在前、右臂六列在后，图像 `left_wrist`/`right_wrist`），输出和 UMI 数据是同一套双手结构；`demo`、`verify-recovery` 默认也是双手。新增 `configs/qc/so101_raw_rgb.yaml`：原始 RGB 用途下相机标定只进报告（与 UMI 数据的做法相同），开口范围是这条臂的 0–110.2 mm |
| 真机核对 | 夹爪标定、关节零位只按 CAD、校准文件和约定算，没有办法在真机上核对 | `scripts/so101_hardware_check.py`（`robot/kinematic_check.py`）：只读、断力矩。`watch` 实时显示夹爪读数对应的开口和指尖间距，用卡尺对；`sheet` 生成带 9 个标记点的 A4 纸，`touch` 用固定夹指的指尖逐点碰，按关节读数算指尖位置，求纸相对底座的摆放（绕竖直轴的转角加平移，不求倾斜）后给出逐点偏差，并估计三个俯仰关节的零位修正及其不确定度 |
| 配置 | `so101.yaml`、`bi_so101.yaml` 是两点标定加 `tcp_offset_m: 0` | 改为 `tcp: pad_midpoint`、`gripper.model: jaw`，几何量已填。`so101.yaml` 填了 `determ_follower_arm` 这条臂的标定（由它的 LeRobot 校准文件算出，不贴垫：闭合 −11.411°、张开 118.14°）；另一条臂硬件相同、没有自己的校准文件，`bi_so101.yaml` 的两条臂都沿用这组值，可按臂覆盖。标定量缺失时拒绝加载，不用 CAD 值代替 |

肩转、肩抬、肘、腕屈的零位按官方约定处理，不加修正：LeRobot 角度制以校准范围中点为 0°，官方 URDF 的零位也是各关节活动范围的中点。但已知这条臂在这三个关节上有偏差：底座直接固定在桌面上，按这个模型真机数据里指尖在 26–30 cm 处却会低于桌面约 45 mm。只修肩抬要约 −8°，只修肘要约 −12°，数据分不出各偏多少，配置里没有填猜的数，等真机碰点来定。

TCP 坐标轴对齐的代价：夹爪“正放”（z 朝上、开合方向水平）对应腕转约 −87°，相机一侧最多能向左滚 70°。

没做的：夹爪标定、关节零位和 TCP 坐标轴都没有在真机上核对过；腕部相机相对 TCP 的位姿（`camera.T_tcp_camera`）要实测。

## 2026-11-16 全部 V4 录制转换前的修订（未发布）

| 位置 | 问题 | 修订 |
|---|---|---|
| L2 读回（`validate_dataset`） | 逐行打开、定位和解码视频开销高 | 每个 episode、每路相机顺序解码，逐帧检查数量、时间戳和形状；官方读取器在每段首/中/尾核对像素，数值逐行比较 |
| 训练缓存（`prepare_cache`） | 逐行取图开销高 | 数值逐行取，视频按每段每路顺序解码后缩放。缺少视频元数据时回退到逐行读取 |
| 训练缓存索引（`cache.json`） | 每缓存一段都会重写全部记录 | 开始时写身份，全部完成后写索引；续跑靠每段的 `complete.json` |
| 时间对齐 | `empirical_alignment` 只能绑定单份录制 | 新增 `scope: device`：按 `device_version` 统一应用，不得写 `recording_id`/`source_sha256`；默认仍为 `recording` |
| 解码 | 源视频只能软件解码 | 可选 `camera.decoder: h264_cuvid`/`hevc_cuvid`（NVDEC）：同一 PTS 映射，帧回到主机内存后用同一个 swscale 缩放 |
| 并发 | 多个 worker 争用 OpenMP/BLAS 线程池 | 运行时可固定每个 worker 的线程数；SVT-AV1 用 `lerobot.encoder_threads` 限线程，流式编码省去临时 PNG |
| 合并统计 | 合并后逐段解码视频重算图像分位数，单线程且越来越慢 | 转换配置可设顶层 `skip_image_quantiles: true`：只在全库重算数值统计，图像统计沿用分片汇总 |
| 命名 | RealOmni 是手持夹爪、相机在夹爪上的数据，项目、包、命令和文档却都叫 Ego | 2026-11-16 文档和报告文字改称 UMI 数据；2026-11-19 项目整体改名（当天先叫 umi2lerobot，随后定名 Umi2Robot）：包和命令 `umi2robot`，数据集里的清单文件 `_umi2robot.json`、片段目录 `_umi/`，格式标识 `umi-shard-0.4`/`umi-merged-0.4`/`umi-subset-0.4`，环境变量 `UMI2ROBOT_*`，原始数据目录 `RealOmni UMI data`；`train-robot-groups` 只认 `--umi-run`，训练配置键只认 `umi_steps`。保留的旧称只有外部名字：第三方工具 EgoQC、厂商文件 `ego_V4.urdf`、Conda 环境 `ego2robot`、外部设计文档的文件名 |

待改进：L2 的 `qc/checks/l2_dataset.py` 使用单线程做合并库读回。

## 2026-11-12 V4 TCP：两种被取代的做法

现行做法（光心原点候选修正与相对时间对齐）见 [REALOMNI_BLOCKERS.md](REALOMNI_BLOCKERS.md)。

早期模型直接将记录位姿的局部原点视作 URDF 根原点，以两指垫接触面中点定义 TCP。现行模型引入记录光心与 CAD 原点的偏移，仍保留 CAD 轴约定和随开口变化的几何。运动中首饰随夹爪移动，枢轴拟合缺少固定接触点，现行严格配置继续要求实测或经确认的模型。
## 2026-11-11 V4 单位及记录时间契约

严格配置要求单位、时间和 TCP 的定义与采集设备相符。

新增[单录制实验](../configs/experiments/realomni_known_v4_d984ac.yaml)、[源配置](../configs/sources/realomni_known_v4_d984ac.yaml)、[含 SHA256 的单行清单](../configs/manifests/realomni_known_v4_d984ac.csv)及[证据](../evidence/sources/realomni_known_v4_d984ac_contract.json)。沿用既有原始 RGB 用途：相机标定仍是诊断项，单位、时间、TCP、开口及 L1/L2 门控未放宽。未改变全量默认源配置，也未将未识别的旧录制声明为 V4。

`verified: true` 只表示核实了发布方软件的表示约定，不代表曝光时刻、UTC 纪元、硬件共钟、残余同步偏移/漂移或 VIO 物理精度已经认证。`world` 是本录制声明的 frame 名称，不据此登记双手共享物理世界系精度或跨录制坐标一致性。

TCP 调查已取得[官方 V4 URDF](https://monitor.genrobot.click/assets/urdf/DAS_Gripper_V4/urdf/DAS_Gripper_V4.urdf)、指垫网格和[官方查看器代码](https://monitor.genrobot.click/assets/MonitorPane-197b042f.js)。URDF 没有命名的 TCP。生产者及官方 DataKit 直接使用参考点位姿，未执行 camera0→TCP 变换。

可复算的几何审计发现：按查看器公式令 reported width = 0 时，CAD 指尖最小间隙仍约 **3.393 mm**；在本 V4 样本内，最小间隙与 reported width 的差约 **2.334–3.413 mm**。这只是两个公开软件资产的差异，不能当作实物误差测量。自行反解 CAD 间隙能生成一个名义模型，但必须另加“开口测量对应哪一对面”的假设；按用户要求，没有把它登记为已确认 TCP，也没有用固定偏移替代随开合移动的夹持中心。

在仓库根目录核对下载清单，按独立的严格配置运行：

```bash
umi2robot audit-manifest "RealOmni UMI data" \
  --manifest configs/manifests/realomni_known_v4_d984ac.csv --sha256
# 上一步 failures 必须为空；若文件/清单改变，需重新核验证据范围。
umi2robot run --config configs/experiments/realomni_known_v4_d984ac.yaml \
  --run runs/v4_contract --stages 1 --workers 1
```

严格配置还需要适用于该硬件/指垫版本的 TCP 原点、轴向及 `T_camera0_tcp(w)` 或等价的开口到关节关系。

## 2026-11-09 全流程交叉审计后的修订（未发布）

| 范围 | 原问题 | 现在的行为 |
|---|---|---|
| 存储 | 外置 SSD 是 exFAT，macOS 给新文件的扩展属性存成 `._` 副文件，删除主文件时副文件一起消失。SDK 写库清理临时帧时 `rmtree` 报 FileNotFoundError，读库时 `glob('*/*.parquet')` 把 `._*.parquet` 当数据 | 会写库的阶段（`run`、`write`/`merge`/`validate`/`release`）开始前在运行目录设一个扩展属性，看是否出现 `._` 副文件，出现即报错；`extract`/`prepare` 不受限制。阻塞原因区分 QC 结果与处理错误。`digest_path` 与代码指纹不再计入 `._*` 和 `.DS_Store` |
| 选择范围 | `--stages`/`--limit` 不保存。`run --run` 或重传 `--config` 都会扩到整个清单（RealOmni 8,713 份），`sessions` 根本没有范围参数，实验 YAML 的 `data.stages` 从未被读取 | 每次调用把范围写进 `selection.json`，不带参数的调用沿用；`--all` 显式选全部；旧运行目录（有结果、没有 selection.json）不带范围会报错；新运行目录遇到分成多个 stage 的清单必须给范围；`sessions` 支持 `--stages/--limit/--all/--workers` |
| 并行 | 全部任务一次提交，多 worker 时 Ctrl-C 要等整个队列跑完。一个 worker 进程崩溃（如内存不足被杀、段错误）会让整次运行以 BrokenProcessPool 中止，不报是哪份录制，每次续跑都一样 | 在途录制数等于 worker 数，Ctrl-C 只等正在处理的几份；进程池崩溃后把在途录制逐个单独重跑，仍崩溃的记为 `WorkerCrashed` 错误并写日志，其余继续 |
| 出错录制 | 处理出错的录制被静默排除，其余照常放行（status 为 released，只有退出码 3 提示）；提取阶段出错的录制在发布清单里没有任何一行 | 有出错录制时不合并、不放行；`release/outcomes.json` 列出每份选中录制的结果；确认无法处理的录制在 `reviews.recording_exclusions` 里写明原因排除，复核文件摘要写进 outcomes，第 1 层详情记录排除数 |
| 运行目录搬动 | state.sqlite 记绝对路径，搬动或改名后全部产物被当作篡改隔离并重建；合并库版本含分片绝对路径；复用的训练缓存记录仍指向旧路径 | 指纹、内容摘要和出处都一致、只是路径不同的产物改登记到新路径，不重建；合并库版本用相对运行目录的分片路径；复用缓存时刷新路径。冒烟与离线训练记录里的检查点仍是绝对路径，搬动后需重跑这两步与 `accept` |
| 时钟链 | L0、prepare、EgoQC 桥只看流自身时钟的 `verified: false`，中间一跳或参考时钟未验证、`method: unverified` 都会放行；L0 不读 `convert.clock.reference`，参考时钟只配在那里时根本不走映射链 | 路径上每个时钟（含参考时钟）按同一规则检查；方法名为空或 unverified/unknown/unconfirmed 视为没有映射；L0 用与 prepare 相同的参考时钟，参考时钟须已声明。只写方法名、不写 `verified` 的映射仍然可用（文档约定，第 2 层仍需 `clock_relation` 证据） |
| 第 1 层 | `interfaces.lerobot_commit`、`dataset_view`、`scope.hands` 不与产物核对，写成不存在的版本照样通过，还写进结论。恢复记录不核对代码与手配置，验证器只有单手夹具 | 三项与合并库清单核对，矛盾判未通过，无法核对判证据不足；恢复记录须带构建本数据集的代码指纹和手配置，否则判证据不足；`verify-recovery --hands` 可生成双手记录 |
| 冒烟训练 | 不看 L2 放行清单，未放行时也训练全部合并 episode。README 的 smoke.yaml 与 baseline 在 batch_size、hidden_dim 上不同，第 1 层判接口不一致。smoke.json 只有一份，跑一次短冒烟就覆盖掉 | 只用 `train_episodes_<版本>.json` 里的 episode；`train-smoke --acceptance` 由冻结训练配置派生设置，结果写进 `acceptance/<版本>/smoke.json`，验收优先读这份 |
| 训练缓存 | 只按图像尺寸分目录，合并库版本一变（加数据、改配置、改代码），split/smoke/offline 就报缓存身份冲突 | 改为 `training_cache/<合并库版本>/<宽x高>` |
| 图像字段 | 双手自定义 `image_keys` 能写进库，训练却找不到，split 时报错；左右后缀对调时静默配错相机 | 双手字段必须以 `.<hand>_wrist` 结尾，写库前报错 |
| 证据检索 | 期望证据版本按当前工作目录解析，不在项目根目录运行时 `gripper_unit:realomni` 不计入 | 按实验配置所在目录解析，发布清单与第 2 层一致 |
| 验证脚本 | `verify_offline.py` 复制机器人配置后相对 URDF 路径失效，`--out` 不在检出目录内时停在 freeze；只跑单手 | 原地引用机器人配置；默认双手（`--hands`）；恢复检查与 2,000 步冒烟按双手和冻结接口进行 |
| 审查轮：并行 | 进程池在 `wait()` 返回后、下一次 `submit()` 前损坏时，`submit` 直接抛出 BrokenProcessPool，整次运行中止 | 提交失败时把该录制放回队列，按进程池崩溃处理在途录制；无录制在途却连续崩溃 3 次时报错退出 |
| 审查轮：放行记录 | 同一合并版本后来被阻塞（例如 QC 策略改为要求 l2_visual），旧的 `train_episodes_<版本>.json` 仍在，冒烟训练照样进行 | 每次改写发布清单时，只保留清单支持的那一份放行记录；`merge` 单独运行或被阻塞时全部移除 |
| 审查轮：outcomes | `sessions`、`extract` 等不放行的调用也改写 `release/outcomes.json`，第 1 层的排除数随之失真 | 只由改写发布清单的调用写入，并标注合并库版本；验收只采信当前版本的记录 |
| 审查轮：选择范围 | 单 stage 来源上不带参数的首次运行被存成显式“全部”，清单扩展后续跑会取全部 stage；沿用的 `--limit` 在清单变化后悄悄换成另一批录制 | 默认选择标记为 implicit，沿用时遇到多 stage 清单要显式给范围；保存解析出的录制 ID，沿用时集合不同即报错 |
| 审查轮：第 1 层 | 冒烟属于旧合并版本或接口不一致时，`replace(label=证据不足)` 会把已观测到的矛盾（未通过）改成证据不足（原有两行，本轮新增矛盾检查后更易触发） | 统一用 `_insufficient`：缺证据只能把通过降为证据不足，不能软化未通过 |
| 审查轮：冒烟配置 | `train-smoke --acceptance` 丢掉值为 null 的覆盖项；acc-0.1 的 `state_input: null`，offline 与第 1 层按默认输入处理，冒烟却用训练文件里的值，第 1 层判接口不一致 | 覆盖项按 offline 的方式原样套用；`history_frames` 未冻结时直接报错 |
| 审查轮：`._` 文件 | 摘要按文件名跳过所有 `._*`，但 SDK 读库会读 `._*.parquet`：放进一个伪造的 `._file-000.parquet` 后摘要不变 | 只跳过带 AppleDouble 魔数（00 05 16 07）的副文件；数据集里出现任何 `._` 文件，读回校验直接报错 |

迁移：
- 代码指纹变了，已有运行目录下次运行会整体重建一次，产物摘要也按新规则重算。
- 旧运行目录没有 `selection.json`，第一次续跑必须显式给范围。
- 旧的 `training_cache/<宽x高>` 不再使用，可以删除。
- 双手数据的验收要用 `verify-recovery --hands left right` 重新生成恢复记录。
- 两个实验配置的 `run_root` 仍指向 exFAT SSD，写库前要改到 APFS。

## 2026-11-04～05 0.3.1 之后的修订（未发布）

按两轮代码审查修复下列跨模块缺陷。每项先加入能复现原问题的回归测试，确认在原实现上失败后再修改。

| 范围 | 原问题 | 现在的行为 |
|---|---|---|
| 切段 | 图像缺口阈值固定为 2×`image.max_offset_ms`（33.4 ms），`segmentation.gap_ms` 未生效。0.1 ms 时间戳抖动或 29.9 Hz 相机即可使保留率为 0 | 所有必需流按 `segmentation.gap_ms` 切段；图像逐点偏差、插值跨度仍单独约束，真实丢帧照样切开 |
| 会话 | 全表 `input_fingerprint` 写进每份录制，扩大 `--limit`/`--stages` 时已完成录制全部重做，规范化记录被重写并留下 `.stale-*` | 规范化记录不再依赖会话表；每份录制只带自己的会话字段（键、来源、规则版本、间隔）并计入 prepare 指纹；会话规则变化不重新抽取 |
| L0 标定 | 格式错误的相机矩阵放行，缺失反而 hold | 两者都判证据不足并 hold；`l0_gaps` 另报帧间隔中位数、p99 和超过缺口阈值的个数，供回归样例参照真实分布 |
| L0 开口范围 | 范围检查并在 `l0_units` 里，任一有效样本超出 `gripper_range_m` 即整份拒绝 | 拆为 `l0_units`（单位，仍整份拒绝）和关键检查 `l0_width_range`。`gripper_range_tolerance_m` 默认 null，行为与原来相同。登记容差必须同时填 `gripper_range_tolerance_basis`；登记后，容差内的样本保留原值并计数，超出容差的样本在 prepare 中按无效区间局部切段，从不裁剪，容差计入 prepare 指纹。`l1_gripper` 共用同一定义；`L1.gripper.range_m` 已删除，旧配置若与 L0 不一致即报错 |
| L0 开口恒定 | 开口全程不变的录制没人拦 | 新增关键检查 `l0_width_constant`：整份录制开口完全不变即 hold，不论停在哪个值。实验配置 `reviews.opening_constant` 指向 JSON/YAML，把 recording_id 或相对 MCAP 路径映射到 `unused_gripper`（放行）、`sensor_fault`（拒绝）或 `unconfirmed`；标签在 L0 时于内存中套用，标签与文件摘要写进检查结果，不触发重新抽取，未知标签在启动时报错。饱和占比、最长恒定段只进报告。SO-101 策略中为诊断项 |
| L0 开口大面积越界 | 登记容差后，超出容差的样本不论多少都只局部切段。编码器实际输出 cm/mm、配置却写成米时，L0 只给 WARN，范围内的近闭合片段带着 100–1000 倍的数值通过准备片段 | `gripper_range_reject_fraction`（0.5）：任一必需开口流中，超出容差的有效有限样本占比 ≥ 0.5 即整份拒绝，逐流判断。保守的工程规则，不是单位核实：缩小数值的单位错误、大半时间近闭合的录制、范围内的错误数值都拦不住，单位声明仍须有来源依据。回归测试包含放大 100/1000 倍且近闭合段长于 2 秒的录制，并核对仅靠局部切段时该段会以 2.0 s 门槛通过准备片段与 L1，确认拒绝不依赖最短片段门槛。RealOmni 策略登记容差 3.0e-4 m 及依据；证据项 `opening_range:<数据源>` 的版本取开口定义指纹，列入第 2 层语义要求，`opening_range:realomni` 登记为证据不足 |
| 双手 | 只对齐、写入右手；左手的位姿、开口和腕部画面被丢掉，每份录制还要等“右手独立”人工标注才放行（清单里没有标注列，8,713 份全部会停在这一步） | `use_hands`（RealOmni 默认左右两只手）。L0 每只手的流都必需，开口恒定按手复核（`reviews.opening_constant` 可写 `{left: unused_gripper}`）；prepare 把两只手对齐到同一网格，任一只手的缺口两只手一起切；片段 schema 0.4：state/action 按手拼接为 20 维，逐帧来源数组每只手一列；写库每只手一路腕部图像（`observation.images.<hand>_wrist`）；L1、训练缓存、相对 TCP、模型、指标和基线逐手处理。删除右手独立门控，旧配置键加载即报错。真机改为两台 SO-101：`robot/bimanual.py` 做每次开机的两底座标定（Kabsch）、成对规划与两臂间距检查、一次下发；SO-101 适配器读双臂库。证据项新增 `hand_frames:<数据源>` |
| SO-101 时序 | 浮点秒四舍五入、网格向下取整，零阶保持在约一半的帧上取到上一条命令，L1 与读回都无法发现 | 时间轴由 `frame_index` 按网格同一取整规则推出；存储秒偏离超过 `timestamp_tolerance_s`（默认 0.1 ms）即拒绝；保持采样只容许纳秒级量化差 |
| 命令可观测性 | 无法核对实际采用的命令行 | 命令目标片段记录 `target_ref`、`target_width_ref`、`target_age_ns`；prepare 与 L1 按 `command_max_age_ms` 拒绝取错行 |
| 片段编号 | 同一数据集的等长 episode 编号相同，发布与合并失败 | 编号键改为录制身份 |
| SO-101 会话 | 适配器的逐 episode 会话被并成一个 chunk 会话，第 4 层训练因缺验证集失败 | 清单可提供经审核的 `device_id`、整数 unix `t_start_ns`、`clock_domain`；没有证据时仍是受限的 chunk 会话、只进训练集，不把 episode 当独立会话；`checkpoint_rule: last` 时第 4 层训练不要求验证集。MCAP 清单里声明的 `t_start_ns` 不再静默退回 chunk |
| 验收绑定 | 合并库被删除或修改后，第 1、3 层仍可通过 | `merged.json` 登记合并库内容摘要；验收核对其存在与内容，以及冒烟、离线训练实际读取的数据摘要；报告记录结果文件摘要与代码指纹。误差数值不在验收时重算，第 3 层报告写明这一边界 |
| 训练 | `best_validation` 恢复到新目录缺 `best.pt`；恢复不核对数组内容；切分缓存与训练图像尺寸冲突 | 检查点记录 `best_step` 与数组摘要，恢复时带上对应的最佳检查点并实测数组；缓存按 `training_cache/<宽>x<高>` 分目录 |
| 存储 | 多轴信号（如 `read_imu`）的二维原始读数写盘失败 | 按分量写 `raw0..rawK` 列 |
| 安装 | wheel 安装后默认 QC 配置找不到 | 与其他默认配置一样查找包内资源 |
| 真机 | 工作空间只检查目标，IK 残差可使实际 TCP 越界 | 同时检查 IK 候选经 FK 的实际 TCP，并写进审计 `checks.commanded_tcp_m` |

迁移：代码指纹覆盖全部源码，已有运行目录下次运行会整体重建一次。旧的平铺 `training_cache/` 不再使用，可以删除。片段 schema 升到 0.4（多只手）、规范化 schema 为 0.4，读取旧文件兼容；训练缓存布局改为 hands-v1，旧缓存不再复用。源配置里的 `right_hand_filter`、`require_independent_right_hand`、`require_right_hand_independent` 和 RealOmni 的 `use_hand` 已删除，仍带这些键的配置在加载时报错。SO-101 的 `command_max_age_ms` 须在 `convert/so101.yaml` 与 `qc/so101.yaml` 两处一致（已随附）。

## 2026-10-29 架构设计评审（v0.1 → v0.3）

### v0.2.1 到 v0.3（四层验收，主干不变）

| # | 问题 | 修改 |
|---|---|---|
| 1 | 放行点只决定数据往哪走，说不清最终能证明什么 | 加四层验收：格式与工程、数据与物理语义、离线学习、真机价值，分别下结论（架构文档第 9 节）。验收层只读，不回写管线 |
| 2 | 验收门槛可以事后调 | 验收配置冻结：版本号加内容摘要登记进 `frozen.lock`，冻结后改动要换新版本。未冻结时结论最多是证据不足 |
| 3 | 没有会话信息，按片段切分会泄漏 | 规范化记录和发布清单加会话键、会话键来源、房间、任务族、chunk。有设备号按设备加起始时间聚类，否则按 chunk |
| 4 | 证据项只记编号 | 证据登记按九列写、进 git。证据级别只认结论为通过、版本与当前配置一致的项，配置一改旧证据自动失效 |
| 5 | 部分 episode 训练时可以用全集统计 | 第 3、4 层的训练用子库只用训练集算统计 |
| 6 | 绝对位姿在 RealOmni 世界系和 SO-101 基座系之间没有对应关系 | 相对当前 TCP 的位姿处理器从第二轮提前，第 3、4 层共用 |
| 7 | 没有 SO-101 的运动学和数据入口 | 加 `robot/so101.py`（读 URDF 的 FK、带残差的 IK、夹爪读数到开口的换算）和适配层 C |
| 8 | 实验配置里的续跑验收只列了三项 | 补上“已发布未登记” |

### v0.2 到 v0.2.1（第二轮评审，架构不变，补齐 M0）

| # | 问题 | 修正 |
|---|---|---|
| 1 | 必需检查只返回“信息”时被当成通过 | 必需检查只接受通过、注意、不通过和豁免名单内的“不适用”，其余都算证据不足 |
| 2 | 帧引用、时间偏差、插值跨度里的 NaN 能通过校验，写盘时还被强转成整数 | 先查类型再查数值：整数字段必须本来就是整数，有效位必须是布尔，写盘只做无损转换。无效区间必须有整数起止时刻 |
| 3 | 训练清单没核对 L0 和规则版本 | 同时核对 L0、L1、L2 的结论、各自的规则版本、用途，以及每个放行点检查的是不是当前产物 |
| 4 | 发布成功、登记之前退出后，重跑会因目标已存在而失败 | 产物里带出处文件，恢复时一致就补登记，不一致就隔离旧产物后重建 |
| 5 | 证据级别的升级条件太粗 | 保留三级展示，底下记录具体证据项及适用的设备版本和数据源，只升级覆盖到的部分 |

### v0.1 到 v0.2（第一轮评审）

| # | v0.1 | v0.2 | 原因 |
|---|---|---|---|
| 1 | 没有检查结果、必需检查缺失或“无法检查”时，结论都是“可直接使用” | 按放行点列必需检查。缺失、证据不足、出错、未豁免的“不适用”都判“证据不足”，不放行 | 评审在 M0 里复现了这个错误 |
| 2 | 旋转只查正交误差 | 加查有限值和行列式约为 +1 | NaN 与阈值比较不报错，镜像矩阵也正交 |
| 3 | L1 放在转换器之前，再用“放行”控制转换器 | 转换器拆成“准备片段”和“写库”两步。L1 决定能否写库，L2 决定能否发布 | 原设计有循环依赖，L1 要查的东西由转换器生成 |
| 4 | 中间格式用一个时间轴装位姿和开口 | 分两层：规范化记录保留各路原始时间轴，已对齐片段才用固定网格 | 编码器 80 Hz 与位姿不同步，过早对齐会丢掉原始采样 |
| 5 | 图像只存时间戳 | 存流标识、稳定帧编号和取帧定位，转换器通过取帧接口拿图 | 否则转换器取图时仍依赖 RealOmni 的话题结构 |
| 6 | action 在哪一步生成没说清 | 准备片段时由训练视图确定生成 state/action，写库只写这一份 | 交付层和训练视图各说一套，语义会漂 |
| 7 | 质检项都当门槛 | 分成门槛和诊断。帧变化、码率、VIO 与陀螺互相关先作诊断 | 这几项证明不了原先想证明的事（架构文档第 6.3 节） |
| 8 | 无 | 证据分三级，并加独立参照样例 | 内部一致不等于物理语义正确 |
| 9 | 注意项写进 meta.json | 发布清单从片段追到合并库 episode，训练清单绑定合并库版本 | meta.json 接不到训练器，合并还会重排 episode |
| 10 | state.sqlite 只记完成 | 完成记录绑定输入、配置、代码版本和产物摘要。子库先写临时目录，校验后原子发布 | 防止半成品被当成完成，防止改了标定还沿用旧结果 |
| 11 | 500 GB 之后才核对 SO-101 | 小规模 SO-101 接口验证提前到阶段 0 到 2 | 现有真机库可能没有腕部画面，越早发现越省 |
| 12 | 按任务均衡抽文件、左手静止即视为右手独立 | 报告质检后各任务有效时长。0.3.1 之后改为双手：两只手同一时刻都有效才保留，不再需要右手独立标注 | 文件数不等于时长；抽查的 14 份里两只手都在动、都在开合，单取右手是不完整的示范 |
