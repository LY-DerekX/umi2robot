# Umi2Robot 0.3.1

按《Umi2Robot 架构 v0.3》实现的 Python 项目。将 RealOmni / 已规范化的自研 MCAP / SO-101 数据转换为**官方 LeRobot v3 数据集**，执行 L0/L1/L2 放行，保留来源与会话，运行离线学习对照，并生成四层验收报告。

RealOmni 是 **UMI 式手持夹爪数据**：相机装在夹爪上，画面是腕部视角，录制里没有头戴相机。文中“UMI 数据”指这类由人手持夹爪采集的示教数据。项目叫 Umi2Robot，Python 包和命令叫 `umi2robot`，原始数据目录是 `RealOmni UMI data`（2026-11-19 由旧名 ego2lerobot 改名，当天用过的过渡名 umi2lerobot 也已停用）。

软件能运行不等于数据已证明对机器人有效。当前用途的必需检查缺少证据时会 hold；第 4 层只有实际机器人试次才能通过。随包的合成测试仅验证软件链路。

## 安装与快速验证

项目使用 Python 3.12，运行锁依赖 POSIX 的 `fcntl`。安装固定版本的 LeRobot SDK 需要网络和 Git。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[lerobot,training,dev]'
umi2robot doctor
pytest -q
# 真实 SDK 写入、视频读回、合并、训练及检查点恢复，输入是合成数据
umi2robot demo --out /tmp/umi-demo --episodes 9 --frames 100 --steps 50
# 四种真实 SDK 发布故障；每次用空目录；默认生成双手的恢复记录（--hands right 生成单手的），把其中的 resume_checks.json 拷到 run 目录下验收才会计入
umi2robot verify-recovery --out /tmp/umi-recovery
# 完整软件验收复现（默认双手合成数据，会额外运行 2,000 步训练，耗时数分钟）
python scripts/verify_offline.py --out /tmp/umi-full-check --engineering
```

运行目录可放在本机 Linux ext4 或 macOS APFS 上，例如上面的 `/tmp`。

可编辑安装把项目 `src/` 的绝对路径写进了环境。项目目录改名或移动以后，要在新位置重新执行 `python -m pip install -e . --no-deps --no-build-isolation`，否则 `umi2robot` 找不到包。

官方 SDK 固定在 `b9cb121cb7d4e3e26ec5c906d08dda68d151ba52`，writer 会检查安装来源。安装项见 [pyproject.toml](pyproject.toml)，固定版本列表见 [requirements.txt](requirements.txt)。

## 现在的 500 GB 离线实验

原始数据默认放在项目目录下的 `RealOmni UMI data`（`exp001_realomni_500g.yaml` 的 `data.root` 用相对路径，从配置所在目录逐级向上查找）；放在别处就把 `data.root` 改成绝对路径。原始数据不会被修改，也不包含在项目压缩包里。

**在 macOS 上将写库目录放在 APFS，Linux 可用 ext4。** 部分外置 SSD 是 exFAT，macOS 给新文件附加的扩展属性（如 `com.apple.provenance`）在这种盘上存成 `._` 副文件，固定版本的 LeRobot SDK 在这里写库（清理临时帧时 `rmtree` 报错）和读库（把 `._*.parquet` 当数据读）都会失败。会写库的命令（`run` 及 `write`/`merge`/`validate`/`release`）开始前会探测运行目录，遇到这种盘直接报错，不再先提取再失败；只跑 `extract`/`prepare` 仍可在 SSD 上进行。原始数据留在 SSD 即可。两个实验配置的 `run_root` 仍指向 SSD，用前改到 APFS 位置，或每次用 `--run` 指定。运行目录整体搬动或改名后，续跑直接复用已完成的产物、合并库版本不变；冒烟和离线训练记录里的检查点是绝对路径，搬动后需重跑 `train-smoke`、`offline` 和 `accept`。

```bash
# 只核对文件存在与大小；要逐文件内容摘要再加 --sha256
umi2robot audit-manifest 'RealOmni UMI data' --out manifest-audit.json      # 在项目目录下运行
# 读取话题、schema 和有界消息样本
umi2robot inspect '/path/to/example.mcap' --out inspect.json
# 按清单分批，先提取、看 L0 报告。新运行目录必须给 --stages/--limit（或 --all 表示全部 8,713 份）
umi2robot extract --config configs/experiments/exp001_realomni_500g.yaml --run '/path/to/run' --stages 1 --limit 10 --workers 1
# 源配置和证据核实后，跑完整转换（运行目录在 APFS 上）；更大阶段只在小规模实测后扩大
umi2robot run --config configs/experiments/exp001_realomni_500g.yaml --run '/path/to/run' --stages 1 --workers 1
# 同一 run 重启：沿用该目录保存的选择范围（selection.json），验证指纹和产物，已完成的工作复用
umi2robot run --run '/path/to/run'
# 改配置后重新传 --config，范围同样沿用；--run 单独使用保存的配置快照。扩大范围须显式给出，如 --stages 1 2 或 --all
```

`realomni.yaml` 中剩余的 unknown/null 是待确认项。**不要为跑通流程直接填 verified=true**。开口字段的米单位已按官方数据说明登记；抽取会逐录制保留左右 camera_info 和设备标识。标定尺寸与视频尺寸不同时，需核实缩放或裁剪关系后才能使用内参。设备号不明时会话退回 chunk，不能把 chunk 分组结果解释为独立采集会话泛化。RealOmni 默认用两只手（左 robot0、右 robot1，`use_hands`）：state/action 按手拼接，两只手同一时刻都有效才保留。时间、流映射、TCP 与双手配置详见 [ADAPTERS.md](docs/ADAPTERS.md)，已解决事项与待补证清单见 [REALOMNI_BLOCKERS.md](docs/REALOMNI_BLOCKERS.md)。

2026-11-12 更新：[V4 单录制近似处理配置](configs/experiments/realomni_known_v4_d984ac_approx.yaml)采用条件性的光心原点修正和相对时间偏移，可用于数据内部离线处理。开口 50 mm 时，候选 TCP 局部平移约为 `[94.277, -0.629, -41.344] mm`；原点仍有约 20 mm 的模型差异，不能把约 1.1 mm 的开口映射敏感性当作总精度。单录制模型仅适用于清单中按原始文件 SHA256 核验的 V4 录制。严格转换使用[独立配置](configs/experiments/realomni_known_v4_d984ac.yaml)。

```bash
# 用已登记的候选模型生成双臂 LeRobot 数据集
umi2robot run --config configs/experiments/realomni_known_v4_d984ac_approx.yaml \
  --run runs/v4_single --stages 1 --workers 1
```

2026-11-16 更新：[全部 V4 录制的近似处理配置](configs/experiments/realomni_v4_family_approx.yaml)覆盖元数据明确标为 V4 的 **1,177 份录制（15.6 小时，18 个任务）**。它按型号使用上述候选 TCP（不再绑定单份录制），并统一使用相对时间偏移（图像 −36.86 ms、开口 +10.64 ms，取 d984ac 两手估计的均值）。另外 7 份 V4 录制的图像延迟核对、清单及模型生成方式见 [范围依据](evidence/sources/realomni_v4_family_scope.json) 和 `scripts/build_realomni_v4_family.py`。358 份 V3 和 7,178 份型号不明的录制不在范围内。

```bash
# 限制每个 worker 内的 OpenMP/BLAS 线程数
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
umi2robot run --config configs/experiments/realomni_v4_family_approx.yaml \
  --run runs/v4_family --stages 1 2 --workers 20
```

2026-11-25 的双臂合并库保留了原 V4 库的 1,926 段，并从 745 份左右腕标定与已知 V3 成对匹配的录制中恢复了 1,010 段。新增录制使用 V3 专用的近似夹持点和时间修正。两批合计 2,936 段、2,503,223 帧、30 个任务。训练时使用本机合并目录。[双臂 LeRobot v3.0 数据集](runs/realomni_v3_v4_production_20261125/lerobot/merged/c60489333e785b75eb82/) · [V3 恢复配置](configs/experiments/realomni_v3_recovered.yaml) · [标定匹配依据](evidence/sources/realomni_v3_recovered_identity.json)

单任务交付（如 2026-11-26 的 `flip_cup_upright` 双臂库，99 段）的分支配置、清单、人工复核记录和复现步骤放在 [configs/tasks/](configs/tasks/flip_cup_upright/README.md)，交付的数据集在不进 git 的 `RealOmni task data/` 下。

源视频支持配置 NVDEC 解码（`camera.decoder: h264_cuvid`），输出使用 SVT-AV1 编码。

在此仓库使用 V4 实验配置时，默认输出到 `runs/<实验 id>/`，也可用 `--run` 指定目录。每次运行的 `summary.json` 记录写入、暂缓和拒绝情况，`release/train_episodes_<版本>.json` 列出 L2 放行的训练片段。

单录制配置保留原始 Header。准备阶段按 `corrected_time = recorded_time + offset_ns`，分别将左右图像前移约 **37.24/36.48 ms**，开口时间轴后移约 **12.76/8.52 ms**，位姿时间不变。修正仅应用一次，偏移、依据摘要和原始/修正后帧时间随片段写入。它们是相对流对齐估计，不是纳秒级曝光标定。具体依据、适用范围见 [REALOMNI_BLOCKERS.md](docs/REALOMNI_BLOCKERS.md)。

不带 `--stages`/`--limit`/`--all` 的调用（包括 `sessions`）沿用运行目录保存的范围；旧版本建的运行目录没有 `selection.json`，要显式给一次范围。保存的范围连同当时解析出的录制 ID 一起记下：之后若解析出不同的录制（清单变了，或 `--limit` 覆盖到新文件），沿用会报错，须显式重给范围；没给参数、默认选了全部的单 stage 来源，清单变成多个 stage 后同样要显式给范围。

多 worker 运行时 Ctrl-C 不再启动新录制，只等正在处理的几份结束（终端里的 Ctrl-C 也会中断它们）。某份录制让 worker 进程崩溃（如内存不足被杀、解码库崩溃）时，它会单独重跑一次确认并记为错误，其余录制继续。有录制处理出错（不是 QC 判定）时整次运行不放行：问题消失后续跑即可；确认无法处理的，在实验 YAML 的 `reviews.recording_exclusions` 里写明原因排除（录制 ID 或相对 MCAP 路径 → 原因）。每份录制的结果，包括出错和按复核排除的，见 `release/outcomes.json`（只由会改写发布清单的调用写入，并标明对应的合并库版本）。`release/train_episodes_<版本>.json` 是冒烟和离线训练认可的放行记录，只保留当前发布清单支持的那一份：同一版本之后若被阻塞，记录会被移除。

扩大 `--limit`/`--stages` 时，已完成的录制原样复用；会话表变化只重做受影响录制的 prepare 及之后步骤，不重新解码源文件。默认原始大文件身份使用路径、大小、mtime；这是快速变化检测，不是内容完整性证明。正式审计可在实验 YAML 设置 `hash_raw_content: true`。中间产物、SDK 库、训练缓存和检查点均使用内容摘要（带 AppleDouble 魔数的 `._` 副文件和 `.DS_Store` 不计入，代码指纹同样不计；其他 `._` 文件照常计入，数据集里出现任何 `._` 文件，读回校验都会报错，因为 SDK 会把它当数据读）；标签与标定文件原位修改也会使缓存失效。训练缓存按合并库版本分目录（`training_cache/<合并库版本>/<宽x高>`），扩大数据后旧版本的缓存可以删除。隔离的 `.stale-*` 目录保留旧数据，需要按自己的留存策略清理。

### 只使用原始 RGB 的实验

对于不使用相机内参做去畸变或投影的离线预测，使用独立配置：

```bash
umi2robot run --config configs/experiments/exp001_realomni_500g_raw_rgb.yaml \
  --run /path/to/new-raw-rgb-run --stages 1 --workers 6
```

该实验使用 `realomni_raw_rgb_round1` 用途及 [专用 QC](configs/qc/realomni_raw_rgb.yaml)：相机标定检查仍执行，缺失参数、尺寸差异及录制中尺寸变化仍进报告，但不参与放行。原始 MCAP、`camera_info` 和未确认状态保持原样；转换仍沿用现有的 400×324 图像预处理。时间、位姿单位、TCP、开口及全部 L1/L2 门控保持不变，因此切换配置不代表数据一定能放行。

对应的验收配置是 [acc-raw-rgb-0.1.yaml](configs/acceptance/acc-raw-rgb-0.1.yaml)，当前未冻结；后续切分、离线实验与验收应使用它，不混用严格实验的用途和结论。若用途涉及相机几何、去畸变或标定精度，继续使用原来的严格 QC。请使用新 run，避免把旧 run 的配置快照当作新策略。

## 离线学习与四层验收

1. 复制 `configs/training/baseline.yaml` 和所选实验的验收配置为本实验版本：严格实验使用 `configs/acceptance/acc-0.1.yaml`，原始 RGB 实验使用 `configs/acceptance/acc-raw-rgb-0.1.yaml`。先确定输入字段、主指标、δ_L、种子和切分策略；`interfaces.training_config` 指向实际训练 YAML，`interfaces.state_input` 可设 `[relative_tcp, gripper_width]`。处理配置引用须与本次 run 一致。
2. pilot 调参可用 `frozen: false`；正式验收前设为 true，再执行 freeze。冻结后改任何引用配置需换新 version。
3. 运行下列命令。近重复检查、会话隔离和训练集统计不会被训练器跳过。

```bash
umi2robot freeze configs/acceptance/my-experiment.yaml
umi2robot split --run '/path/to/run' --acceptance configs/acceptance/my-experiment.yaml
umi2robot train-smoke --run '/path/to/run' --acceptance configs/acceptance/my-experiment.yaml
umi2robot offline --run '/path/to/run' --acceptance configs/acceptance/my-experiment.yaml --config configs/training/my-training.yaml
umi2robot accept --run '/path/to/run' --acceptance configs/acceptance/my-experiment.yaml --evidence evidence
```

四份 Markdown 报告、汇总 JSON 和 HTML 位于 `run/acceptance/<完整验收版本>/reports/`。`accept` 执行成功只表示生成报告，应读取各层结论；缺少真机结果不阻止离线报告生成。第 1 层要求至少 2,000 步实际 smoke 和四项恢复记录；将验证器产生的 `resume_checks.json` 放入验收目录或 run 根目录，保持其引用证据文件存在。恢复测试是软件小样本测试，正式大规模运行仍需记录吞吐、峰值内存、失败率。

- `train-smoke --acceptance` 用冻结的训练配置加验收覆盖项（历史帧、状态输入、时域）训练 2,000 步，只用已放行（L2）的 episode，记录写在 `acceptance/<版本>/smoke.json`，优先于运行目录根下的诊断冒烟。直接用 `smoke.yaml` 冒烟时，`batch_size`、`hidden_dim` 与 baseline 不同，第 1 层会判接口不一致。
- 恢复记录必须来自构建本数据集的同一代码和同一手配置，否则判证据不足。双手数据用 `umi2robot verify-recovery --out <空目录> --hands left right`，改代码后要重跑。
- 第 1 层核对冻结声明的 LeRobot 版本（`interfaces.lerobot_commit`）、库内视图（`interfaces.dataset_view`）和手（`scope.hands`）是否与合并库清单一致，不一致判未通过。

离线参考模型为小型 CNN + MLP 轨迹预测器（每只手一路腕部图像，共用一个编码器；每只手的目标相对它自己的当前 TCP），含独立训练的 state-only 基线，以及 hold / constant-velocity。图像和状态只取当前或历史；UMI 数据用未来实测位姿，SO-101 用独立的命令目标，二者不混作同一种物理标签。输出米/弧度误差、多预测时域、运动/静止/夹爪事件子集、按会话数据量曲线、会话×种子置信区间。训练统计只在最终相对 TCP 表示的训练集上拟合。

该参考模型用于检验数据的离线学习价值，不声称替代生产 VLA，也不以单次 loss 下降证明机器人受益。更多验收规则见[架构文档第 9 节](docs/ARCHITECTURE.md#9-四层验收)。

## 发布后的 SO-101 适配质检

双手 RealOmni V4 的型号级和单录制近似实验已在实验 YAML 中声明 `robot_qc.config`。用其中一份配置执行标准 `run` 或 `release`，L2 放行后会自动检查整份双臂发布清单。通用离线训练使用 L2 发布的 episode，SO-101 回放适配结果单列在运行根目录 `summary.json` 的 `robot_qc` 中。

```bash
umi2robot run --config configs/experiments/realomni_v4_family_approx.yaml \
  --run runs/v4_pilot_with_robot_qc --stages 1 --workers 8
python scripts/summarize_realomni_readiness.py --run runs/v4_pilot_with_robot_qc \
  --out runs/v4_pilot_with_robot_qc/readiness.json
```

质检完成后，`robot_qc.report` 指向本次筛查报告，同目录的 `episodes.csv` 给出逐段结果。核验要用与当前代码、配置、录制和设备布局匹配的运行产物。

逐段清单包含两臂开口、IK 残差、开合时的超限和已标定的场景约束。如需换用另一套实测摆放，可通过 `--robot-qc-config <质检配置>` 显式指定。对已有发布库也可以单独运行 `umi2robot robot-qc`。[字段和标定说明](docs/ROBOT.md)

## 后续真机阶段

真机是两台 SO-101（LeRobot `bi_so_follower`）。[ROBOT.md](docs/ROBOT.md) 给出 SO-101 来源配置（单臂与双臂库）、URDF/FK/IK、完整 TCP 变换、开口标定、动作桥、dry-run 和执行限值，以及双臂部分：底座摆放不固定，每次开机实测两底座的相对位置，只用于两臂间距检查。需要现场提供标定与硬件 transport；项目没有将软件测试伪装为真机动作。

```bash
# 需要 UMI 与 SO-101 两个已发布 run、冻结的共同接口和各自切分
umi2robot train-robot-groups --umi-run '/path/to/umi-run' --robot-run '/path/to/robot-run' --acceptance configs/acceptance/robot-formal.yaml --config configs/training/robot-training.yaml --out '/path/to/group-training'
umi2robot trial-plan --acceptance configs/acceptance/robot-formal.yaml --out '/path/to/trial-plan.json'
# 从实际观测填写一个 Trial JSON；中止也必须记录
umi2robot record-trial --file '/path/to/trials.parquet' --entry '/path/to/observed-trial.json'
umi2robot robot-plan --robot configs/robots/so101.yaml --input '/path/to/action-input.json' --out '/path/to/action-plan.json'
```

A = 相同真机数据训练；B = UMI 数据预训练后相同真机微调；C = 真机数据训练且匹配 B 的 sample-update 计算预算。三组匹配接口、初始化种子、条件和检查点规则。pilot 与正式试验分开；B/A、B/C 都要过预注册门槛。正式 n、δ_R、非劣界及任务难度必须先确定。

## 代码与产物

- `adapters/`、`io/`：来源读取、动态 Protobuf、稳定显示帧编号及流式视频。
- `convert/`、`schema/`：独立原始时间轴、时钟变换、断点切段、TCP、视图、官方 SDK 写入/合并/子库与读回。
- `qc/`、`pipeline/`：三级放行、发布清单、会话、防重复恢复、证据、阈值敏感性。
- `training/`、`acceptance/`：因果窗口、训练/恢复、对照、冻结切分、四层结论。
- `robot/`：运动学、安全约束下的动作规划、实测试次与实验编排。
- `testing/`、`tests/`：可重复合成链路与独立回归测试。

运行目录包括 `normalized/`、`segments/`、`qc/`、`lerobot/`、`release/`、`state.sqlite`、`sessions.parquet` 和 `acceptance/`。`summary.json` 说明最终状态，逐录制错误在 `logs/recording_*.json`。退出码：0 命令成功，2 参数/执行异常，3 管线被阻止或出现数据错误，130 用户中断。

EgoQC 桥可导出双目输入并调用实际上游 CLI；没有安装其依赖时会明确报错（[可选 EgoQC 依赖说明](third_party/README.md)）。自研适配器当前消费已计算的 marker pose，RGB 检测器和未标定硬件不由本项目凭空补全。

## 文档

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | 架构设计与验收规则：管线和架构图、三个放行点、模块与数据结构、证据分级、四层验收、开发顺序、待核实的外部输入、已知问题与待办 | 第一次了解项目，要改动管线结构，判断一个结果能说明什么，或查还有哪些没做 |
| [REALOMNI_BLOCKERS.md](docs/REALOMNI_BLOCKERS.md) | RealOmni 数据范围、V4 近似方法与待补证据 | 处理 RealOmni 数据，或补证据 |
| [ADAPTERS.md](docs/ADAPTERS.md) | 数据源适配（英文）：时间语义、RealOmni 话题与双手、Determ 标记位姿、视频帧索引、SO-101 导入 | 接新数据源，或核对时间与坐标约定 |
| [ROBOT.md](docs/ROBOT.md) | SO-101 真机（英文）：数据导入、TCP 与夹爪标定、规划与执行、两台 SO-101、真机核对、发布后的适配质检 | 做真机部分 |
| [CHANGELOG.md](docs/CHANGELOG.md) | 修订及设计决策 | 追查实现的变更原因 |
