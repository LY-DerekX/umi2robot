# 第三方代码

## EgoQC（可选）

头戴双目设备的质检工具，MIT 许可：https://github.com/KowalskiWang/EgoQC 。只在 `qc/egoqc_bridge.py` 里调用，
用于自研设备头戴相机的双目检查（M5）。不装不影响其余功能。

```bash
git submodule add https://github.com/KowalskiWang/EgoQC third_party/EgoQC
brew install ffmpeg
pip install -e ".[egoqc]"
```

## SO-ARM100 的 SO-101 URDF（随附）

`SO-ARM100/Simulation/SO101/so101_new_calib.urdf` 复制自 https://github.com/TheRobotStudio/SO-ARM100 ，
提交 a758567（2026-10-06），md5 308645ed，sha256 3a65d2d3…（全值见 `configs/robots/so101.yaml`）。该仓库按 Apache-2.0 发布，
许可证原文见 `SO-ARM100/LICENSE`；仓库没有 NOTICE 文件，URDF 本身没有许可证头。只用于运动学（FK/IK），
URDF 引用的 `assets/*.stl` 网格没有随附，用 placo 或可视化时另取。夹爪的几何量（`configs/robots/so101.yaml` 的
`gripper.geometry`）是用同一提交下的两个夹指网格算出来的，取法和复算命令见 `scripts/so101_gripper_geometry.py`。
TCP 坐标轴的朝向另外用到官方腕部相机支架的网格（`Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module`），见 `scripts/so101_tcp_axes.py`。

官方仓库的说明（Simulation/SO101/README.md）：“In LeRobot, the gripper is represented as a linear joint, where
0 = fully closed, 100 = fully open. This mapping is not yet reflected in the current URDF and MuJoCo files.”
