# SO-101 interface (one or two arms) and dry-run execution

The stored vectors are TCP position in metres, the first two rotation-matrix columns in column order, and opening in metres. Equal vector dimensions do not establish equal physical semantics. Freeze the device calibration, TCP axes, action timing and execution limits before comparing policies.

## Importing SO-101 data

The source configuration must identify `action_semantics: joint_position_target`, the exact arm joint feature order, the recorded joint units, gripper calibration, wrist image feature and episode timing. Degrees/radians are accepted by the kinematics module; legacy normalized motor values must first be mapped using the recording's calibration. Unknown action semantics remain on hold rather than being relabelled as future measured state.

Use a separate SO conversion configuration:

```yaml
view:
  version: so101-command-v1
  action: command_target
  command_offset_frames: 0
  command_horizon_origin: 1
  command_time_tolerance_ms: 0.001   # Absorbs integer-grid rounding only.
  command_max_age_ms: 1         # The held command must be this row's; raise to >= latency_ms.
  latency_ms: 0                 # Replace only with a measured and documented correction.
  command_interpolation: previous
```

`command_offset_frames: 0` selects the command stored at the observation's time. `command_horizon_origin: 1` is the learning convention: model horizon 1 selects that current saved command, horizon 2 selects the next command. It does not claim that the robot physically attained the target one frame later. UMI `future_state` instead stores a measured future state; its default offset is one frame. The importer preserves command pose/opening streams separately, and preparation rejects a conflicting declared source/view action type.

Every prepared segment records `source.action_kind`, `source.action_offset_frames`, `source.action_delay_ns`, the command horizon origin when applicable, and exact per-row `target_t_ns`. A model's action chunk must use this contract rather than apply an additional hidden one-frame shift.

Command-target segments also record the command rows actually used (`target_ref`, `target_width_ref`) and how long each had been in effect at the target time (`target_age_ns`). Preparation and L1 reject ages above `command_max_age_ms` (set it identically in `convert/so101.yaml` and `qc/so101.yaml` `interp_span`), so a command taken from the neighbouring row cannot pass silently.

LeRobot's standard episode timestamps are a generated frame grid. They are labelled `frame_grid`, not measured receive/exposure times. Physical image/command timing requires separate evidence. For a 30 Hz gripper stream, an interpolation span limit of 30 ms deliberately prevents bridging neighbouring samples; set an appropriate explicit SO threshold in both conversion and L1 QC configuration after inspecting the source. Do not silently relax the RealOmni rule.

## TCP and calibration

`SO101` loads the configured URDF with verified joint order. Relative URDF paths resolve against the robot YAML directory; optional `urdf_sha256` pins its contents. Calibration and URDF contents form `robot.model_fingerprint` in execution audit records.

Legacy `tcp_offset_m` remains a fixed translation. A full transform can instead be configured:

```yaml
tcp_transform:
  version: your-measured-calibration-version
  translation_m: [0.0, 0.0, 0.0]       # Replace with measured values; zeros are not an automatic calibration.
  rotation_xyzw: [0.0, 0.0, 0.0, 1.0]
  width_coefficient: [0.0, 0.0, 0.0]  # Translation slope per metre of opening.
  reference_width_m: 0.0
```

Alternatively provide `T_reference_tcp` (4×4), or `table: [{width_m: ..., T_reference_tcp: ...}, ...]` for a width-dependent SE(3) transform. Tables interpolate translation and rotation only within the calibrated opening range. Models with a width coefficient/table require `width_m` when calling `fk`, `ik`, or `joints_to_tcp`.

### SO-101: where the TCP is and how the gripper reading becomes an opening

LeRobot's kinematics use `gripper_frame_link` as the end-effector frame and the official URDF only calls it a dummy frame. Placing the official gripper meshes with the URDF's own transforms shows where it is (`scripts/so101_gripper_geometry.py`, result in [`evidence/sources/so101_gripper_geometry.json`](../evidence/sources/so101_gripper_geometry.json)):

- Its origin lies **on the fixed jaw's inner pad face**, about 6 mm back from that fingertip. It is not midway between the jaws.
- The SO-101 has one fixed jaw and one rotating jaw, so the point midway between the pads is not fixed to the gripper: it moves sideways by half the opening. A constant `tcp_offset_m` can match the dataset's pad-midpoint TCP at one opening only.

`tcp: pad_midpoint` therefore defines the TCP as the tip-frame origin moved along the fixed pad face's normal by one pad thickness plus half the opening. It needs the opening for every `fk`/`ik` call, like any width-dependent model. The TCP axes are the tip frame's unless `tcp_rotation_xyzw` is set; the shipped value aligns them with the dataset's (next paragraphs).

The dataset's TCP axes (RealOmni V4 candidate model) are: x along the pads, forwards; y from the right pad to the left pad; z = x × y, the side the camera is on. The device camera sits 80 mm behind and 64 mm above that TCP and looks 15° below the finger direction. `tcp_rotation_xyzw: [-0.5, -0.5, -0.5, 0.5]` gives the SO-101 TCP the same meaning (`scripts/so101_tcp_axes.py`, result in [`evidence/sources/so101_tcp_axes.json`](../evidence/sources/so101_tcp_axes.json)):

| TCP axis | Meaning | In `gripper_frame_link` axes |
|---|---|---|
| x | along the fingers, towards the fingertips | +z |
| y | from the right pad to the left pad: from the moving jaw to the fixed jaw | +x |
| z | the side that carries the wrist camera | +y |

x and y follow the gripper itself. The one free choice is which side counts as +z, and it is taken from the official wrist camera mount (`SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module`): its two M3 screws go into two holes of the gripper body that the official mesh shows on one wall only, the +y wall of `gripper_link` beside the jaw motor. Placed there, the mount's camera plate sits about 101 mm behind and 72 mm above the TCP and looks 25° below the finger direction, the same arrangement as the dataset's camera. In an upright image the fixed jaw is on the left and the moving jaw on the right. These are CAD positions of the mount, not a camera calibration; `camera.T_tcp_camera` still has to be measured. That wall is the one showing the four horn screws of the moving jaw; photos of the arm in use (2026-11-19) show its camera mounted there.

With these axes the gripper is upright (z up and closing direction level) at a URDF wrist roll of about −87°, corresponding to a reading near 0° on `determ_follower_arm`. The URDF wrist roll limits are −157° to 163°. For a camera mounted on the other wall, choosing the opposite side as +z reverses which direction reaches the roll limit first.

`gripper.model: jaw` converts the reading with the jaw geometry instead of a two-point line. The reading (LeRobot's 0–100) is linear in motor ticks and so in jaw angle; the opening is not linear in the angle, and a two-point line between the closed and fully open ends is 2 cm or more off mid-range. The opening is measured perpendicular to the fixed pad face: the smallest gap between the two pad faces from the tip frame's height to the fingertip, and the moving tip's distance once that tip has risen above the tip frame (about 34° and wider). Past the moving tip's farthest point (about 99°) the opening no longer grows, and larger readings share the maximum. The formula reproduces the official meshes within 0.06 mm up to a 62 mm opening and within about 0.5 mm beyond (the rounded fingertip).

`gripper.geometry` comes from the official CAD and is the same for every arm. Three values differ per arm and stay `null` until measured: `angle_closed_deg`, `angle_open_deg` (the jaw angles at the two ends of the reading, set by how far that arm was closed and opened during LeRobot calibration) and `pad_thickness_m` (one anti-slip pad). An uncalibrated arm is refused rather than given CAD defaults. `scripts/calibrate_so101_gripper.py` fits them, per arm, from any mix of:

| Measurement | Flag | What it is |
|---|---|---|
| Pads just touching | `--touch READING` | The reading when the two pads first meet |
| Gripped object | `--object READING:MM` | The reading while holding an object of known width near the fingertips. This is the dataset's meaning of opening, with the real pad thickness and compression in it |
| Fingertip distance | `--tip READING:MM` | Straight distance between the two inner fingertip edges; pins the wide-open end, where nothing can be gripped |
| Jaw travel | `--lerobot-calibration FILE` | The arm's LeRobot calibration JSON: `range_max − range_min` ticks between readings 0 and 100 |
| Pad thickness | `--pad-mm MM` | If measured with a caliper; fitted otherwise |

Three unknowns need at least three measurements; one more shows a mistyped number as a residual. Without pads, and with a LeRobot calibration in which the gripper was closed until the bare jaws met, the file alone determines the arm (`--lerobot-calibration FILE --pad-mm 0 --touch 0`); nothing is then left over to check it, so one gripped object is still worth adding. `configs/robots/so101.yaml` carries the arm `determ_follower_arm` calibrated this way from `configs/robots/calibration/determ_follower_arm.json`. The second arm is the same hardware and has no calibration file of its own, so `bi_so101.yaml` lets both arms inherit these values; an arm whose own LeRobot calibration has a different gripper tick range needs its own three values under `arms`.

Joint zeros: LeRobot's degree mode (the default for the SO follower at the pinned commit) puts 0° at the middle of each joint's calibrated range, and `so101_new_calib.urdf` puts its zero at the middle of each joint's range. Shoulder pan, shoulder lift, elbow and wrist flex follow this official convention with no offsets; they agree by convention and have not been checked against a known pose on the hardware. Wrist roll does not follow it: LeRobot does not sweep that joint during calibration, so its 0° is the roll the gripper had in the calibration's middle pose. `joint_zero_offsets` (URDF angle = reading + offset, in the joint unit) carries such corrections; for `determ_follower_arm` it is `wrist_roll: -87.2`, because in its recorded data the wrist camera is on top of the gripper while the reading stays near 0°, and the URDF has the camera side up at −87.2° ([review](../evidence/reviews/so101_tableclean_wrist_roll.json)). The value is read from images, good to about ±10°, and has to be settled on the arm. The three pitch joints of this arm are known to be off as well, by an amount the recordings cannot split between them: its base was fixed directly on the table, yet with zero corrections the recorded fingertip would pass up to 45 mm below the table at 26–30 cm reach. Shoulder lift alone would need about −8°, the elbow alone about −12° ([probe](../evidence/sources/so101_tableclean_probe.json)). No guessed value is configured; the touch test below measures them. A joint that was not moved to both ends during calibration has its 0° shifted by half the missing range, and the calibrated ranges of `determ_follower_arm` do differ from the URDF limits (shoulder lift 171.7° against 200°, elbow 178.4° against 193.7°, wrist flex 202.3° against 190°). The script prints the three values, each measurement's residual and a table of opening and fingertip distance per reading to check against a ruler.

Limits: the geometry is CAD nominal, so printed parts, pad compression and servo backlash are only covered as far as the per-arm fit absorbs them. Equal pads on both jaws barely move the pad midpoint at a given jaw angle (under 0.2 mm for 1–2 mm pads and openings up to about 60 mm); they matter for the reading-to-opening conversion.

A common world-frame transform cancels in the relative TCP representation. Different TCP axis definitions and reference points do not cancel: a changed tool frame conjugates the relative transform. Validate shared motion-axis meaning with independent samples. A roundtrip through the same FK and IK establishes numerical consistency, not physical accuracy, collision freedom or arbitrary 6D reachability on a 5-DoF arm.

The scoped RealOmni V4 offline candidate subtracts `[20.5, 1.0, -3.3] mm` from
the viewer/CAD-root TCP offset, conditional on the recorded pose origin being
the camera projection centre. The former viewer proxy is not a confirmed
physical pad centre. This approximately 20.79 mm model difference can change a
relative translation by up to approximately 10.76 mm during a 30-degree rotation
(depending on its axis); it is not removed by using relative TCP targets.
The approximate dataset preserves its model assumptions and timing estimates in
episode source metadata. Do not copy its gripper transform into the SO-101
configuration: define and calibrate the SO-101 contact point and axes separately,
then verify that the learned and executed TCP definitions correspond.

## Planning and execution

`robot.execution.plan_action(robot, current_q, current_width_m, target_state10, dt_s, *, previous_velocity=None, limits=None, collision_checker=None)` takes an already unnormalized absolute TCP target in the robot base frame. Apply the checkpoint's postprocessor and relative-pose decoder before calling it. IK is seeded from the actual current joints, never from the 10D pose state.

Required frozen limits are `min_dt_s`, `max_dt_s`, `max_joint_velocity`, `max_position_error_m`, `max_orientation_error_rad`, and `max_gripper_speed_mps`. Velocities use the configured joint unit per second. Optional limits include `max_joint_acceleration`, `workspace_m: [[xmin,ymin,zmin],[xmax,ymax,zmax]]`, `max_plan_age_s`, and `require_collision_check`. `workspace_m` bounds both the requested target and the TCP the IK candidate actually reaches, recorded as `checks.commanded_tcp_m`; IK stops within its residual tolerance, so the two can differ. Configured acceleration limits require previous velocity evidence. No universal physical thresholds are supplied.

The returned `ExecutionPlan` records acceptance, rejection reasons, candidate joints, residuals, velocities, gripper command, time and robot fingerprint. It rejects invalid/degenerate 6D output, uncalibrated opening, time/velocity/acceleration violations and excessive IK residuals. A collision callback can inspect the full current-to-command path; without one, the audit says collision checking was not evaluated.

`execute_plan(plan, transport=None, execute=False)` defaults to a dry run and never touches hardware. Only `execute=True`, an accepted fresh plan and a connected object implementing `send_action(dict)` can send a command. Audit output distinguishes rejection, dry run, successful send and transport error. A successful send is not physical success; trial outcomes must come from the measured task and include interruptions/failures.

## Two SO-101 arms

The real robot is two SO-101 arms driven by LeRobot's `bi_so_follower`. `configs/robots/bi_so101.yaml` names the shared arm configuration (`so101.yaml`: kinematics and execution limits) and overrides each arm's gripper calibration under `arms`, because the two grippers are calibrated separately (LeRobot also calibrates each arm under its own id, `<id>_left`/`<id>_right`). `hands` gives the arm order and must match the dataset's state/action blocks.

The URDF is a copy of the official `so101_new_calib.urdf` (SO-ARM100 @ a758567, Apache-2.0; see `third_party/README.md`), pinned by `urdf_sha256`. LeRobot's kinematics use `gripper_frame_link` as the end-effector frame by default; it sits on the fixed jaw's pad face, so the shipped configuration uses `tcp: pad_midpoint` and `gripper.model: jaw` (see "SO-101: where the TCP is" above). LeRobot normalizes the gripper to 0–100 between the extremes reached during calibration; that scale is linear in motor ticks, not in millimetres, which is why each arm's two end angles and pad thickness are calibrated separately under `arms`.

**Base placement is not fixed.** It is measured at the start of every session and recorded with the run; it is never a configuration constant or a model input:

1. Both arms touch the same marked points (at least three, not collinear; four or more show the residual) with their TCP. Record each arm's TCP position from its own FK.
2. `robot.bimanual.save_base_calibration(path, reference="left", other="right", points_reference=..., points_other=..., measured_at=...)` fits the rigid transform between the two base frames (Kabsch) and writes the points, residuals and transform.
3. `load_base_calibration(path, hands, max_rms_m=...)` rejects a missing hand, a non-rigid transform or a residual above the frozen bound, and returns the file's sha256, which every plan records.

`targets_from_relative(arms, current_q, current_width_m, rel, hands)` turns the policy's relative output (one `rel-tcp-v1` block per hand) into each arm's absolute target in its own base frame; the placement never enters it. `plan_bimanual(arms, calibration, current_q, current_width_m, target, dt_s, hands=..., clearance_m=..., limits=...)` runs `plan_action` per arm and adds an inter-arm check: each arm is a polyline through its joint origins and TCP, transformed into the reference arm's frame, and the minimum distance between the two polylines at the current, intermediate and commanded configurations must be at least `clearance_m`. A missing calibration or clearance rejects the plan. Thin polylines are not link geometry: `clearance_m` has to include the link radii and a margin, and passing the check is not a certificate of collision-free hardware.

`execute_bimanual(plan, transport=None, execute=False)` defaults to a dry run. With `execute=True` and a fresh accepted plan it sends one action with LeRobot's `left_`/`right_` key prefixes (`left_shoulder_pan.pos`, …, `right_gripper.pos`). `bi_so_follower` still writes the two arms one after the other over their own buses; that is not hardware-synchronous.

Mount each wrist camera on the gripper body, on the TCP's +z side (the wall beside the jaw motor, where the official mount goes) rather than on the moving jaw, so that its view matches the DAS camera0 (the RealOmni pose origin) as closely as possible, and record its pose relative to the TCP (`camera.T_tcp_camera`). The SO-101's single moving jaw still looks different from the DAS's two symmetric fingers, which the mount cannot remove.

Layer-4 comparisons pair A/B/C under one measured placement. A claim that results hold across placements needs several measured placements; one placement supports none.

## Checking the arm on the hardware

Gripper calibration, joint zeros and TCP axes above come from CAD, the LeRobot calibration file and conventions. `scripts/so101_hardware_check.py` checks them on the arm. It reads the arm through LeRobot with torque off and never sends a command. Run it from the project directory with the calibration file that is on the arm (`configs/robots/calibration/<id>.json`) and without pads if the configuration says none. It needs the Feetech driver packages: `pip install 'feetech-servo-sdk>=1.0.0,<2.0.0' 'pyserial>=3.5,<4.0' deepdiff` (`pip install 'lerobot[feetech]'` could replace the pinned LeRobot).

**Gripper.** `watch --port <port>` shows, live, the gripper reading with the jaw angle, opening and fingertip distance the calibration gives for it. Move the jaw by hand to three or four positions and compare the fingertip distance (straight line between the two inner fingertip edges) with a caliper; grip an object of known width and compare the opening. Agreement within 1–2 mm is as good as the parts allow. Otherwise refit that arm with the measured pairs (`calibrate_so101_gripper.py --lerobot-calibration ... --tip READING:MM ...`).

**Joint zeros.** A first look needs no tools: in the URDF's zero pose the upper arm is vertical and the forearm and gripper are level, pointing forwards, so the readings of shoulder lift, elbow and wrist flex should be near 0 there. The measurement is a touch test:

1. `sheet` writes an A4 page with nine marks at known positions and a 100 mm scale bar (a copy is in `configs/robots/calibration/`). Print it at 100% and check the bar with a ruler.
2. Lay it flat on the surface the base stands on, in front of the arm.
3. `touch --port <port> --marks so101_touch_marks.csv --out touch_samples.csv` asks for each mark in turn: bring the tip of the fixed jaw onto the mark by hand, hold still, press Enter. It goes round twice; use a different wrist pitch the second time.

The script computes the fingertip position from each set of readings (`gripper.geometry.fixed_tip_centre_tip_m` in the tip frame), finds how the sheet lies relative to the base (a turn about the vertical and a shift, no tilt, because sheet and base share a surface) and prints what is left per mark: horizontal and height error, RMS and maximum. For an arm of this class 3–5 mm RMS is normal; above 10 mm something is wrong (joint zeros, the calibration file, or the sheet). With six or more touches it also estimates the offsets of the three pitch joints that would remove the error, with their uncertainty, and says whether applying them helps. A shoulder pan offset cannot be told from the turn of the sheet and is not estimated. `check <samples.csv>` repeats the analysis on saved readings.

If the offsets are real (clearly above 1°, small uncertainty, error much smaller with them), the arm's zeros differ from the official convention: recalibrate in LeRobot, moving every joint to both ends, or add a correction to the configuration. No correction is applied automatically.

**Wrist camera pose.** `camera.T_tcp_camera` is a record of how the camera sits, for comparison with the dataset's camera; no code reads it yet. With the official mount the registered value is the CAD position of the mount's camera plate. For another mount a ruler is enough: with the jaws closed, measure the lens centre from the fixed fingertip along the fingers (behind), across the jaw plane (above) and sideways, and the downward tilt of the lens against the fingers, and register it for zero opening. A full hand-eye calibration (a printed board seen from many arm poses) is only worth doing once something consumes the pose, and it inherits the arm's own position error.

## Tests and optional stereo QC

The test suite exercises geometry with independent known poses, rejects malformed predictions, checks timing/velocity boundaries and verifies that dry runs send nothing. Integration tests use the actual pinned LeRobot SDK for video write/readback, merge, episode subset and train-subset statistics. They do not certify hardware accuracy.

`qc.egoqc_bridge.export_stereo` exports a declared overlapping stereo pair, native timestamps and versioned KB calibration. It requires explicit clock mappings, keeps timestamp gaps, writes microsecond PTS and converts the `right = R*left + t` translation from metres to the upstream millimetre convention. `run_egoqc` invokes an explicitly supplied real [EgoQC checkout](https://github.com/KowalskiWang/EgoQC) and installed runtime. Missing dependencies or incomplete reports raise errors. Imported checks remain diagnostics and do not automatically raise the project's physical-evidence level.

## L2 发布后的目标机器人适配质检

在实验 YAML 中声明机器人质检配置后，标准 `umi2robot run`、`umi2robot release` 和 Python `run_experiment(..., until="release")` 会在 L2 放行后执行此模块。随项目提供的双手 V4 型号级、单录制近似实验均包含以下配置。

```yaml
robot_qc:
  config: configs/robot_qc/bi_so101_pilot.yaml
```

运行根目录 `summary.json` 的 `robot_qc` 字段记录此阶段的状态。

| `robot_qc.status` | 含义与入口 |
|---|---|
| `running` | 模块已开始处理本次发布的 episode，可在运行目录的 `progress.json` 查看阶段状态。 |
| `completed` | 检查已完成。`report` 是相对运行目录的报告路径，`output` 是报告目录的绝对路径，`config` 记录本次使用的配置。各项计数汇总了逐段判定。 |
| `skipped` | L2 发布被阻断，本次没有可供机器人筛查的发布清单。 |
| `interrupted` | 用户按 Ctrl-C 中断了质检。可用 `umi2robot release --run <运行目录>` 重试。 |
| `failed` | 质检执行出错，标准 CLI 的退出码为 3。`error` 记录异常原因，修复后可用 `umi2robot release --run <运行目录>` 重试。 |

报告目录 `robot_qc/<screen_id>/` 中的 `episodes.csv` 每段一行，`episodes.jsonl` 展开各手及开合事件，`summary.json` 记录输入版本、模型和工况。机器人模型超限和缺少实测条件会进入这些报告。通用预训练 episode 的放行依据仍是 L0/L1/L2。

严格单录制实验与含多种设备型号的全量实验用于核实输入契约，当前的双臂机器人配置仅覆盖 V4 候选模型。该配置中登记的名义 TCP 指纹来自 V4 型号级模型。限定单录制模型有自己的指纹，指纹不匹配时 TCP 约定保留“待验证”。目录迁移改变了按路径计算的录制 ID，单录制清单用已核验的原始 MCAP 文件 SHA-256 将 `published_recording_id` 绑定到原发布 ID。这项绑定只适用于清单中的这份录制。[单录制清单](../configs/manifests/realomni_known_v4_d984ac.csv)

如需让某次发布采用不同的实测起点和摆放，可在 `run` 或 `release` 上显式传 `--robot-qc-config <质检配置>`。管线把所选配置的绝对路径保存在当前运行目录的 `config.json` 中，同一目录执行 `release --run` 会沿用该配置。对于已经发布的库，可以使用独立入口比较另一套工况。

```bash
umi2robot robot-qc --run runs/v4_pilot_with_robot_qc \
  --config configs/robot_qc/bi_so101_pilot.yaml --workers 8
```

本项目的双手 UMI 在 LeRobot 中保持双臂结构：左右腕各一路图像，状态和动作各 20 维，均按左 10 维、右 10 维排列，同时保留两个源图像帧号。每个放行 episode 只产生一行双臂质检结果，任一手超限会标记该动作。

每段第 0 个点取初始观测，其后逐一取每行动作，最后一个点对应最后一个未来目标。左右手分别计算
`T_base_target = FK(q_start, width_start) @ inverse(T_demo_start) @ T_demo_target`。
随开口重算夹爪中点，以上一帧候选关节值开始，在 URDF 关节范围内做有界局部最小二乘。目标按完整六维位姿筛查。位置和朝向残差分别与机器人配置中的 `ik.tol_pos`（米）、`ik.tol_rot`（弧度）比较。达到关节边界单独计数，开口越界的帧保留原始请求并标记。开合事件按开口变化速率判定，只是接触时段的代理。JSON 中运动学结果的帧号从动作行 0 开始；CSV 的 `first_violation_point` 把首观测计作点 0，并同时给出段内秒数。

随附配置取单臂 tableclean 实录第 0 段第 0 帧的五个关节读数，同时作为双臂各自的名义起点。夹爪开口取对应 UMI 示范的首观测。源和目标 TCP 的名义轴定义按模型指纹与 CAD 依据匹配，源端物理标定状态随段保留。第二条臂借用了第一条臂的标定。更换硬件或起始布局时，复制该 YAML，填写每臂在目标摆放下的 `start_q`、顺序、单位和来源，再重新筛查。

实测运行限值和场景几何按下列字段填写。

- `joint_limits.<hand>.max_joint_step` 和 `max_joint_velocity` 可用标量或依关节顺序排列的数组，单位分别为读数单位/步、读数单位/秒。缺少阈值时仍报告峰值，并把判定标为待验证。
- `table_planes.<hand>` 使用该臂基座系的单位向上法向 `normal`、平面偏移 `offset_m` 和余量 `clearance_m`。逐采样点检查 TCP 和模型已定义的固定指尖中心。
- `base_calibration_file` 指向当前摆放的双基座测量，配合 `max_base_rms_m` 和覆盖连杆半径与余量的 `clearance_m`，逐采样点检查关节和 TCP 连成的折线间距。相对路径从质检 YAML 所在目录解析。

`outside_tolerance` 表示指定起点和连续局部求解有目标超出检查条件。未超限的段仍要查看 `pending_checks` 和覆盖率。结果适用于所列模型、起点和采样时刻；真机回放还需实测零位/TCP、共享物体布局、接触、连续碰撞和控制器验证。离线预训练继续使用其原发布清单。
