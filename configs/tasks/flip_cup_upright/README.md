# flip_cup_upright 任务交付

把 RealOmni 里 `flip_cup_upright`（把侧倒的杯子扶正）的双手录制做成一份独立的双臂 LeRobot v3 数据集。2026-11-26 交付到 `RealOmni task data/flip_cup_upright/`（不进 git），当次运行目录是 `runs/flip_cup_upright_bimanual_20261126/`。本目录和下面列出的证据文件保存了重做这份交付所需的全部配置、清单和人工复核记录。

## 结果

| 项 | 数量 |
|---|---|
| 原始录制 | 506 份（卧室 169、客厅 169、厨房 168），按双腕画面逐份复核，501 份确认是两只夹爪共同操作同一只杯子 |
| V4 分支（两手明确标 V4） | 19 份全部放行，20 段 |
| V3 恢复分支（左右腕标定与已知 V3 录制成对一致） | 60 份全部放行，65 段 |
| V3 显式分支（元数据两手明确标 V3） | 21 份中 12 份经逐录制复核后放行，14 段；7 份右腕缺标定、2 份按型号时间偏移后图像与位姿残差超过半帧，暂缓 |
| 型号未核实 | 401 份（215 份相机参数不全，186 份标定对没有见于任何有型号标签的录制），只抽取并跑 L0，全部 hold，不进库 |
| 合并库 | 99 段、41,164 帧、22.9 分钟、5 个会话（目录 chunk），L2 通过；厨房场景 0 段 |
| 逐段画面复核 | 85 段完整、10 段只含部分过程、4 段不确定 |
| 冒烟训练 | 2,000 步损失下降，检查点可恢复；全部 99 段都用于训练，没有留出集 |
| SO-101 离线模型筛查 | 99 段全部超出检查条件（完整 6D 位姿、5 自由度臂，见 [ROBOT.md](../../../docs/ROBOT.md)） |

TCP 是近似夹持中心，时间是相对流对齐估计（V4、V3 各自的型号偏移），适用范围与 [REALOMNI_BLOCKERS.md](../../../docs/REALOMNI_BLOCKERS.md) 中两种近似配置相同。

## 文件

| 文件 | 内容 | 来源 |
|---|---|---|
| `raw_inventory.jsonl`、`raw_inventory_summary.json` | 506 份原始录制的路径、SHA256、话题计数 | 交付目录的 `manifest.jsonl`、`summary.json` 原样复制 |
| [single_hand/](../../../evidence/reviews/flip_cup_upright/single_hand/) | 逐份判定单手还是双手操作的画面复核 | 人工复核，无生成代码 |
| `candidates.jsonl` | 501 份双手录制的候选记录：画面标签、整份扫描的型号、有序双腕标定摘要、是否见于有型号标签的录制，以及据此分到哪个分支（`assessment`） | 复核与元数据扫描的结果；生成代码没有保留 |
| `v4.csv`、`v3_recovered.csv`、`v3_explicit.csv`、`unverified.csv` | 四个分支的清单（含原始文件 SHA256；V3 恢复清单另含参照录制与标定摘要） | 按 `candidates.jsonl` 的 `assessment` 拆出 |
| `v4.yaml`、`v3_recovered.yaml`、`v3_explicit.yaml`、`unverified.yaml` | 四个分支的实验配置 | V4、V3 恢复沿用仓库现有配置，只换清单 |
| `v3_explicit_source.yaml`、`v3_explicit_convert.yaml`、`v3_explicit_acceptance.yaml` | V3 显式分支的源、转换和（未冻结、未使用的）验收配置 | 与 V3 恢复配置只差 `device_version: V3`、没有 `device_identity`，时间修正依据换成逐录制复核 |
| `evidence/sources/flip_cup_upright_v3_explicit_*.json` | V3 显式录制的逐录制几何、时间复核 | 复核记录 |
| `evidence/reviews/flip_cup_upright/task_*.json` | 已发布片段的任务完整性画面复核 | 人工复核；`assemble_task_quality.py` 读取 |

清单、候选表和复核记录与当次运行使用的文件逐字节相同（SHA256 与运行目录 `config.json` 记录的依据摘要一致）。复核记录里写的路径仍是当时的位置（`runs/flip_cup_upright_bimanual_20261126/inputs/…` 或原始文件的绝对路径），它们是记录本身，没有改写。

## 复现

在项目根目录运行。新运行目录的合并库版本含代码指纹，代码变了版本号就不同，内容应按上表核对。

```bash
RUN=runs/flip_cup_upright_<日期>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 1. 三个可放行分支（顺序决定合并库里的 episode 顺序：V4、V3 恢复、V3 显式）
umi2robot run --config configs/tasks/flip_cup_upright/v4.yaml           --run $RUN/v4           --all --workers 16
umi2robot run --config configs/tasks/flip_cup_upright/v3_recovered.yaml --run $RUN/v3_recovered --all --workers 16
umi2robot run --config configs/tasks/flip_cup_upright/v3_explicit.yaml  --run $RUN/v3_explicit  --all --workers 3

# 2. 型号未核实的录制只抽取、跑 L0，并逐份核对原始文件摘要与 L0 报告
umi2robot extract --config configs/tasks/flip_cup_upright/unverified.yaml --run $RUN/unverified --all --workers 4
python scripts/tasks/flip_cup_upright/unknown_l0_audit.py $RUN

# 3. 合并三个分支（保留各自的 L0/L1 规则，合并后重跑 L2 和机器人适配质检）
python scripts/merge_realomni_releases.py $RUN/v4 $RUN/v3_recovered $RUN/v3_explicit --out $RUN/release_run

# 4. 动作标签逐段核对、候选到 episode 的总账
python scripts/tasks/flip_cup_upright/check_published_actions.py $RUN/release_run
python scripts/tasks/flip_cup_upright/summarize_coverage.py $RUN

# 5. 拷出独立数据集（核对内容摘要并用 SDK 读回），冒烟训练
python scripts/tasks/flip_cup_upright/copy_training_dataset.py $RUN/release_run "RealOmni task data/flip_cup_upright/lerobot_v3_bimanual"
umi2robot train-smoke --run $RUN/release_run --config configs/training/v4_family_gpu.yaml

# 6. 合并画面复核、发布、训练和机器人筛查结果，写到交付目录
python scripts/tasks/flip_cup_upright/assemble_task_quality.py $RUN
```

`unknown_l0_audit.py`、`summarize_coverage.py` 可用 `--out-dir`，`assemble_task_quality.py` 可用 `--out` 把结果写到别处，用于和已有结果比对而不覆盖。任务完整性复核（第 6 步的输入）针对的是当次发布的片段编号（`segment_id`）；重新转换后片段编号不变时可以直接沿用，变了要重新复核。
