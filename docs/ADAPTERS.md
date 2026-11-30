# Adapter and frame-source contracts

The adapters read one recording at a time. MCAP messages are decoded dynamically
from their embedded Protobuf descriptors, in storage order, with memory bounded
by the MCAP reader's current chunk, decoder state, scalar trajectories and frame
references. Decoded images are never accumulated for a recording. A malformed
message, unsupported packetization or ambiguous video timestamp mapping raises
an error rather than silently manufacturing a training label.

`summarize(path, sample_messages=128)` reads MCAP indexes and metadata plus a
bounded number of messages. Its rates are recording-wide estimates, not measured
camera exposure rates. Unindexed files do not trigger a complete inspection scan.
`iter_messages` yields storage order even without an index; time filters operate
on MCAP log time with an inclusive start and exclusive end.

## Time and unresolved source specifications

Each stream can override the source-wide timestamp configuration:

```yaml
timestamp:
  field: header.timestamp        # or log_time_ns / publish_time_ns
  unit: ns                       # numeric fields require ns/us/ms/s
  semantics: header              # exposure/exposure_mid/header/receive/derived/frame_grid/unknown
  clock: collector_clock
  verified: false                # set true only after establishing the source contract
  basis: ""                      # reference to the reviewed specification/evidence
clocks:
  collector_clock:
    description: Collector timeline
    method: source_specification
reference_clock: collector_clock
```

An unknown numeric unit falls back to MCAP log nanoseconds **for inspection**,
with `semantics=unknown`. A missing clock creates a separate `unverified:<stream>`
clock. All unresolved time, unit, reference-point, device-version and TCP facts
are listed in `rec.meta.unresolved`; L0 must hold that recording. Merely observing
equal log/header numbers does not establish exposure timing or synchronization.
Integer epoch nanoseconds never pass through a float. Fractional-second clocks
are rounded to the nearest nanosecond when converted.

`TimeAxis.source` persists the selected field, original unit, evidence basis and
verification flag. The schema also recognizes `derived` and `frame_grid` so an
episode index-based clock is not mislabeled as sensor receive/exposure time.

Clock mappings consumed by preparation may include `to`, integer `offset_ns`,
`scale`, `origin_ns`, `target_origin_ns`, and `method`. Supply these explicitly for
different clocks; an adapter does not estimate a clock transform.

L0 and preparation check every clock on the path from a stream's clock to the
reference clock, the reference included: any entry with `verified: false`, or a
mapping whose `method` is empty or `unverified`/`unknown`/`unconfirmed`, holds the
recording. A mapping that names its method and omits `verified` is accepted; layer 2
still needs the registered `clock_relation:<source>` evidence. L0 uses the same
reference as preparation (`convert.clock.reference` first, then the source's
`reference_clock`).

## RealOmni

`list_recordings(root, manifest)` accepts the existing CSV `path,size_bytes,...`
manifest, preserves its order and ignores non-MCAP entries. Path traversal and
duplicate entries are rejected. Task/scene/chunk parsing is preserved. A direct
MCAP path can also be used for a small inspection.

The source-specific defaults read `pose.<hand>`, `width.<hand>` and `image.<hand>`
for every hand in `use_hands` (default: both, `[left, right]`; robot0 is the left
gripper, robot1 the right). The adapter records the list in `meta.hands`; aligned
segments concatenate one 10-d state/action block per hand in that order and keep a
frame only where every hand is valid, so a gap in either hand cuts both. Optional
`read_imu: true` adds angular velocity, with an explicitly configured `imu_unit`.
The existing `hands` and `topics` mappings are honored.

Required source facts include `device_version`, `pose.unit` (m/cm/mm),
`pose.reference`, `pose.world_frame`, timestamp declarations, and the calibrated
TCP model. The adapter does not infer a device version from a dataset directory.
The right-hand independence gate (`right_hand_filter`, `require_independent_right_hand`,
`require_right_hand_independent`, `use_hand`) was removed with the move to both hands.
A config that still carries one of those keys fails at load time instead of running
with a changed meaning.

Two facts about the two devices are not established by the vendor and stay evidence
items: whether both grippers' poses share one world frame (`hand_frames:<source>`),
and how closely the two devices' clocks agree (part of `clock_relation:<source>`).
The vendor's dual-gripper V2 guide says data of one group "has the same recording
start timestamp and is paired using a unique group_uuid", over "SUB-1G wireless
frequency pairing", and asks to "keep both devices parallel, looking at the same
forward area, and stationary for about 3 seconds before operating"; it gives no
accuracy figure and no frame statement.

Use `umi2robot inspect` on the source MCAP to check its pose, encoder, IMU, image,
camera-info and device metadata topics. Calibration and device identity must be
verified for the selected recording.

The following is a copyable **inspection configuration**, intentionally held
until its unknown facts have supporting evidence. It contains no invented
calibration or timing approval. Set `data.root` and `data.manifest` in the
experiment that references this source YAML.

```yaml
name: realomni
adapter_version: realomni-stream-v1
device_version: unknown
hands: {left: robot0, right: robot1}
use_hands: [left, right]
timestamp:
  field: header.timestamp
  unit: unknown
  semantics: unknown
  clock: unknown
  verified: false
  basis: ""
clocks: {}
reference_clock: null
pose: {unit: unknown, reference: unknown, world_frame: unknown}
gripper: {unit: unknown, scale: 1.0, offset: 0.0}
camera: {codec: h264, model: unknown, K: null, unresolved: true}
tcp_model: {}
```

The shipped source now declares the documented encoder unit as metres, with a
local versioned basis. The unknown-unit example above remains an inspection
template, not the current default. During extraction, `source_metadata` records
per-hand camera and device observations from the whole recording, with bounded
content variants. Explicit device version identifiers can resolve an unknown
device; generic names cannot. Intrinsics are retained without approval, and
resolution mismatches or changes remain unresolved. See
[the outstanding evidence checklist](REALOMNI_BLOCKERS.md).

After review, fill in the source's actual units/reference frame, declared clock
and versioned TCP model; provide camera `K` as a finite 3×3 matrix with its
calibration resolution and model/distortion metadata, then remove its
`unresolved` flag. Per-stream time contracts belong under
`streams.<stream>.timestamp` (see the explicit mappings below). There is no
right-hand independence gate. For a constant opening, the experiment's
`reviews.opening_constant` file maps a recording ID or complete relative MCAP
path to a per-hand verdict, for example `{right: sensor_fault}`. It is applied
at L0 without rewriting normalized data. Review-file edits do not re-extract
MCAP; source calibration/declaration changes invalidate extraction.

## Explicit mappings and Determ marker poses

Both MCAP adapters accept a `streams` dictionary instead of source defaults.
Example for already-computed marker poses in a documented table frame:

```yaml
streams:
  pose.right:
    kind: pose
    topic: /markers/right_pose
    position_fields: [pose.position.x, pose.position.y, pose.position.z]
    quaternion_fields: [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
    valid_field: tracked
    valid_values: [true]
    unit: m
    reference: gripper_marker
    frame: table
  width.right:
    kind: signal
    topic: /gripper/encoder
    value_field: value
    scale: 0.001
    offset: 0.0
    unit: m
  image.right:
    kind: image
    topic: /camera/compressed
    codec: h264
    data_field: data
    packetization: access_unit
```

Pose quaternion fields are explicitly ordered xyzw. Invalid tracking, nonfinite
values and invalid quaternions create invalid samples/intervals. Determ requires
a validity field for marker poses. It consumes marker-pose messages; it does not
claim to detect markers or reconstruct table coordinates from uncalibrated RGB.
Use `value_fields` for a vector signal and per-stream `timestamp` for other clocks.

The canonical TCP model is `tcp_model: {version, translation_m, rotation_xyzw}`
or a `T_reference_tcp` matrix. A linear opening-dependent model additionally has
`width_coefficient` and `reference_width_m`. Legacy
`tcp_transform.<device>.rotation_quat_xyzw` is translated to the canonical name.
If `tcp_transform.width_dependent: true`, a calibrated coefficient/model is
required; a fixed transform is not silently substituted. Already-TCP pose
streams do not receive another TCP transform.

For an explicitly approximate model, set `physically_calibrated: false` and a
status such as `approximate_tcp_candidate`. A source can reference a JSON model
through `tcp_model_file`; do not also supply a nonempty inline `tcp_model`.
Declared `recording_id`, `device_version`, `applicable_hands` and `source_sha256`
are checked before use, including the actual raw-file hash. The model file and
its referenced evidence contents participate in configuration fingerprints.

Approximate offline use requires both `thresholds.L0.tcp.allow_approximate: true`
in the selected QC profile and `allow_approximate_tcp: true` in the conversion
profile. L0 reports a warning for the candidate; it does not become physical
calibration evidence. Explicitly uncalibrated models cannot generate a
`tcp_params:<device>` evidence version. The scoped V4 example is
`configs/experiments/realomni_known_v4_d984ac_approx.yaml`.

Conversion can additionally specify `empirical_alignment` with a version,
`status: estimated_relative_alignment`, recording/device scope, local evidence
`basis`, and integer `offsets_ns` keyed by image or width stream name. The rule is
`corrected_time = mapped_recorded_time + offset_ns`; pose remains the reference.
Clock mapping occurs first, then each empirical offset is applied once to stream
times and invalid-interval endpoints. No source timestamp is rewritten. Positive
encoder-axis offsets mean querying earlier raw encoder values at a given pose
time, while negative image offsets associate a frame with an earlier pose.

The V4 estimates are image left/right **−37.237106/−36.480373 ms** and width
left/right **+12.762894/+8.519627 ms**. They estimate relative alignment, not the
absolute exposure time or nanosecond accuracy. Matched image raw/mapped/corrected
timestamps, model assumptions, evidence hash and correction fingerprint are
retained in segment sources and the written dataset. Changing evidence contents
invalidates preparation on resume. State and future-state action both use the
same corrected axes.

`scope` defaults to `recording` (then `recording_id` is required). `scope: device`
applies one estimate to every recording of `device_version` and must not name a
`recording_id` or `source_sha256`. The V4 family configuration
(`configs/convert/realomni_v4_family_approx.yaml`) uses image **−36.858740 ms** and
width **+10.641260 ms** for both hands, the per-stream means of the estimates above;
the image latency was re-checked on seven other V4 recordings
(`evidence/sources/realomni_v4_family_scope.json`), the encoder offset was not.

## Video indexing

`ImageStream.frame_index` is a successful decoded display-frame ordinal, starting
at the first decodable keyframe. Its locator identifies the original input, codec
and topic, plus the optional hardware decoder. `camera.decoder: h264_cuvid` (or
`hevc_cuvid`) decodes on an NVIDIA GPU (NVDEC) with the same PTS-token mapping;
frames return to host memory and use the same swscale resize as software
decoding. Regression coverage is in `tests/test_hw_decoder.py`. A prefix of H.264/H.265 predictive frames without an independent
keyframe is excluded and recorded as an invalid interval and prefix-message count.
Errors after decoding starts reject the recording. Each complete access unit is
tagged with a unique PTS token; delayed/B frames and decoder flush recover that
token and thus the original timestamp. Missing/repeated tokens or unmatched
packets at flush are rejected. Fragmented/coalesced access units need an explicit
source parser and are not guessed by this interface.

`Adapter.open_frames(rec, stream).frames(indices, (width, height))` accepts
nondecreasing integer indices, including duplicates, and returns RGB uint8 arrays
in exactly that order. Missing indices raise instead of silently truncating.
The source reopens on every call and stops after the last requested frame.

## SO-101 LeRobot import

SO101Adapter reads local LeRobot v2 `meta/episodes.jsonl` or v3 episode Parquet
metadata, scalar data Parquet, and videos. No model-training import is required.
Configure `robot_config` (URDF and calibrated gripper map), explicit `arm_indices`
and `gripper_index`, `image_key`, and optionally `state_key`/`action_key`.
`action_semantics: joint_position_target` is required to interpret source actions
as command targets. Otherwise the adapter records the unresolved fact and does
not invent target poses. Action indices can be separately configured.
Use `convert.view.action: command_target` for these verified target streams.
Pass explicit calibrated `camera` metadata; a LeRobot image shape alone is not
a camera calibration and unknown parameters remain unknown.

State joints become `pose.right`/`width.right`; commanded joints become distinct
`target_pose.right`/`target_width.right`.

A two-arm dataset recorded with LeRobot's `bi_so_follower` is configured under `arms`
instead of the single-arm keys: each arm gives its own `arm_indices`, `gripper_index`,
optional `action_arm_indices`/`action_gripper_index`, `image_key`, and either its own
`robot_config` or a shared `bimanual_config` (`configs/robots/bi_so101.yaml`), because
the two grippers are calibrated separately. Overlapping state columns are rejected.
Streams are named per hand (`pose.left`, `pose.right`, …) and each arm's poses stay in
its own base frame (`so101_left_base`, `so101_right_base`): the base placement is not
fixed and is measured per session (see ROBOT.md), so the importer does not assume it.

```yaml
arms:
  left:  {arm_indices: [0, 1, 2, 3, 4], gripper_index: 5, image_key: observation.images.left_wrist}
  right: {arm_indices: [6, 7, 8, 9, 10], gripper_index: 11, image_key: observation.images.right_wrist}
bimanual_config: configs/robots/bi_so101.yaml
``` The FK helper receives calibrated opening
width for any opening-dependent TCP model. Video PTS use the v3 episode's
`videos/<key>/from_timestamp` offset. Data/video clocks are marked `frame_grid`,
with `physical_timing_verified: false`; neither exposure nor receive time is
inferred from a LeRobot `timestamp` column. Data times are derived from
`frame_index` with the preparation grid's own integer rounding rule; the stored
(usually float32) seconds must agree within `timestamp_tolerance_s` (default
1e-4 s, LeRobot's own tolerance), otherwise the episode is rejected as not being
the declared frame grid. Rounding the stored floats instead moved commands onto
neighbouring rows.

A LeRobot dataset carries no capture-session evidence. The run's session table
therefore groups episodes by data chunk, a restricted fallback that yields a
train-only split; episodes are never treated as independent sessions. A reviewed
manifest (`data.manifest`, keyed by `episode_index`) may supply `device_id`, an
integer unix `t_start_ns` and `clock_domain: unix` per episode, which then form
`device_time` sessions; only these columns (plus `scene`) are read as session facts.
Nonfinite joints or raw gripper readings are invalidated before FK or gripper
clipping; valid command samples retain their own validity independently of
measured observations. These local invalid samples become explicit intervals.

Editable templates are provided as `configs/sources/determ_v1.yaml` and
`configs/sources/so101.yaml`. They deliberately leave device facts, units,
camera calibration and source layout unknown. Determ's manifest may carry
`task` and `chunk` columns in addition to `path,size_bytes`; these must describe
a reviewed grouping, not an invented capture-session ID. The pipeline reports
chunk-based grouping as a fallback rather than proven session independence.

For SO-101, fill in the source template and `configs/robots/so101.yaml` first,
then create an experiment YAML within this project. The template is the two-arm layout that
LeRobot's `bi_so_follower` records (left arm's six columns, then the right arm's; cameras
`left_wrist`/`right_wrist`), so the output has the same two-hand structure as the UMI data.
`scripts/probe_so101_dataset.py` tells from the readings whether a dataset's joints are degrees
or normalized values and whether it was recorded with a given LeRobot calibration file. The general form:

```yaml
id: so101_import
source: configs/sources/so101.yaml
convert: configs/convert/so101.yaml
qc: configs/qc/so101.yaml
data:
  root: /absolute/path/to/existing/lerobot-dataset
run_root: ./runs
workers: 1
```

```sh
umi2robot extract --config so101_experiment.yaml --limit 1
umi2robot run --config so101_experiment.yaml --limit 1 --until release
```

The SO-101 conversion and QC templates both allow 40 ms interpolation spans
for the nominal 30 Hz source grid, use measured state and the same row's verified
command target, and preserve the frame-grid timing warning. If the source fps
differs, edit both templates together. `command_horizon_origin: 1` is the
training target's horizon index; `command_offset_frames: 0` is the source row
offset. Neither declares a measured actuator response delay. The commands
import local files; they do not actuate a robot.

For Determ, use the same experiment structure with
`source: configs/sources/determ_v1.yaml`, `convert: configs/convert/default.yaml`,
`qc: configs/qc/thresholds.yaml`, and an explicit `data.manifest` CSV. Replace
every `/REPLACE/...` topic/field mapping and complete its source evidence before
expecting release. This adapter consumes marker poses already computed by the
recording system; the template does not imply an image-based pose solver.

Generated fixture tests cover dynamic descriptors, unindexed storage-order reads,
integer timestamp precision, invalid marker samples, B-frame reordering, decoder
flush, missing keyframe prefixes, duplicate frame requests, and both LeRobot
metadata layouts. They do not establish physical calibration of a real device.
