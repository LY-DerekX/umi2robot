"""SO-101 运动学与夹爪换算（v0.3）。配置见 configs/robots/so101.yaml。

- FK、IK 直接读官方 URDF（SO-ARM100 仓库里的 SO101 URDF），这里只做通用的串联链计算，不写死连杆参数。
  阶段 0 用它和 LeRobot 自带的运动学在同一组关节角上互相核对，记为证据项 so101_fk:<URDF 摘要>。
- SO-101 是 5 自由度（肩转、肩抬、肘、腕屈、腕转）加夹爪。人手的 6 自由度位姿不一定都能到，
  IK 按加权位姿误差求最接近的解，并返回位置和姿态残差。执行桥逐帧记录残差，第 4 层报告里写明。
- 关节单位跟 LeRobot 采集时的归一化方式一致（默认角度制）。夹爪读数换成开口（米）有两种：
  gripper.model: jaw 按固定夹指加转动夹指的几何换算（SO-101 用这个），linear 是两点标定线性换算。
- 官方 URDF 的 gripper_frame_link 在固定夹指的内侧面上，不在两指中间。tcp: pad_midpoint 把 TCP 定在两个指垫面的中点，
  随开口沿固定指垫面的法线移动；不设时沿用固定的 tcp_offset_m / tcp_transform。
- URDF 的 rpy 是绕固定轴依次转 roll、pitch、yaw，即 R = Rz(yaw) · Ry(pitch) · Rx(roll)。
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import copy
import hashlib
import json
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation
from ..geometry.rotations import proper_rotation_mask

MOVABLE = ("revolute", "continuous", "prismatic")


def rpy_to_rotmat(rpy) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    return Rotation.from_euler("ZYX", [y, p, r]).as_matrix()       # 内旋 ZYX 等价于固定轴 XYZ


def _T(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(t, float)
    return T


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float = -np.inf
    upper: float = np.inf

    @property
    def origin(self) -> np.ndarray:
        return _T(rpy_to_rotmat(self.rpy), self.xyz)

    def motion(self, q: float) -> np.ndarray:
        if self.type in ("revolute", "continuous"):
            return _T(Rotation.from_rotvec(self.axis * q).as_matrix(), np.zeros(3))
        if self.type == "prismatic":
            return _T(np.eye(3), self.axis * q)
        return np.eye(4)


def _vec(s: str | None, default) -> np.ndarray:
    return np.array([float(v) for v in s.split()]) if s else np.asarray(default, float)


def parse_urdf(text: str) -> dict[str, Joint]:
    root = ET.fromstring(text)
    joints = {}
    for j in root.findall("joint"):
        o, a, lim = j.find("origin"), j.find("axis"), j.find("limit")
        axis = _vec(a.get("xyz") if a is not None else None, [1, 0, 0])
        n = np.linalg.norm(axis)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or (j.get('type') in MOVABLE and n <= 0):
            raise ValueError(f'Invalid joint axis: {j.get("name")}')
        if j.get('name') in joints:
            raise ValueError(f'Duplicate joint name: {j.get("name")}')
        joints[j.get("name")] = Joint(
            name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            xyz=_vec(o.get("xyz") if o is not None else None, [0, 0, 0]),
            rpy=_vec(o.get("rpy") if o is not None else None, [0, 0, 0]),
            axis=axis / n if n > 0 else axis,
            lower=float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else -np.inf,
            upper=float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else np.inf)
    for j in joints.values():
        if j.xyz.shape != (3,) or j.rpy.shape != (3,) or not np.all(np.isfinite(j.xyz)) or not np.all(np.isfinite(j.rpy)) or j.lower > j.upper or np.isnan(j.lower) or np.isnan(j.upper):
            raise ValueError(f'Invalid joint transform/limits: {j.name}')
    return joints


@dataclass
class IKResult:
    q: np.ndarray
    ok: bool
    pos_err_m: float
    rot_err_rad: float
    iters: int


@dataclass
class Chain:
    """从 base_link 到 tip_link 的串联链，末端再加一个固定的 TCP 偏移（tip_link 坐标系下）。"""
    joints: list
    tcp_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tcp_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    @classmethod
    def from_urdf(cls, text: str, base_link: str, tip_link: str, tcp_offset=(0, 0, 0)) -> "Chain":
        joints = parse_urdf(text)
        by_child = {j.child: j for j in joints.values()}
        if len(by_child) != len(joints):
            raise ValueError('URDF child link has multiple parents')
        path, link = [], tip_link
        seen = set()
        while link != base_link:
            if link in seen:
                raise ValueError('URDF chain contains a cycle')
            seen.add(link)
            if link not in by_child:
                raise ValueError(f"URDF 里从 {tip_link} 走不到 {base_link}")
            j = by_child[link]
            path.append(j)
            link = j.parent
        return cls(joints=path[::-1], tcp_offset=np.asarray(tcp_offset, float))

    @property
    def active(self) -> list[Joint]:
        return [j for j in self.joints if j.type in MOVABLE]

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.active]

    def fk(self, q) -> np.ndarray:
        """q 是活动关节的值（弧度或米），返回基座系下 TCP 的 4×4 位姿。"""
        q = np.asarray(q, float)
        if q.shape != (len(self.active),):
            raise ValueError(f"需要 {len(self.active)} 个关节值，给了 {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError('FK joint values must be finite')
        T, k = np.eye(4), 0
        for j in self.joints:
            T = T @ j.origin
            if j.type in MOVABLE:
                T = T @ j.motion(q[k])
                k += 1
        return T @ _T(self.tcp_rotation, self.tcp_offset)

    def ik(self, T_target: np.ndarray, q0, rot_weight: float = 0.3, max_iters: int = 200, tol_pos: float = 2e-3,
           tol_rot: float = 0.05, damping: float = 1e-2, eps: float = 1e-6) -> IKResult:
        """Local damped least squares; returns a candidate and residual, not a guaranteed global optimum."""
        T_target = np.asarray(T_target, float)
        q0 = np.asarray(q0, float)
        if T_target.shape != (4, 4) or not np.all(np.isfinite(T_target)) or not proper_rotation_mask(T_target[:3, :3]) or not np.allclose(T_target[3], [0,0,0,1]):
            raise ValueError("IK target must be a finite proper SE(3) transform")
        if q0.shape != (len(self.active),) or not np.all(np.isfinite(q0)):
            raise ValueError("IK seed must contain one finite value per active joint")
        if rot_weight < 0 or damping <= 0 or max_iters < 1 or tol_pos < 0 or tol_rot < 0:
            raise ValueError("Invalid IK solver limits")
        lo = np.array([j.lower for j in self.active])
        hi = np.array([j.upper for j in self.active])
        q = np.clip(np.asarray(q0, float), lo, hi)

        def err(qv):
            T = self.fk(qv)
            dp = T_target[:3, 3] - T[:3, 3]
            dr = Rotation.from_matrix(T_target[:3, :3] @ T[:3, :3].T).as_rotvec()
            return np.concatenate([dp, rot_weight * dr]), np.linalg.norm(dp), np.linalg.norm(dr)

        e, ep, er = err(q)
        it = 0
        for it in range(1, max_iters + 1):
            if ep <= tol_pos and (er <= tol_rot or rot_weight == 0):
                break
            J = np.empty((6, len(q)))
            for k in range(len(q)):
                dq = np.zeros_like(q)
                dq[k] = eps
                J[:, k] = (err(q + dq)[0] - e) / -eps                # e = 目标 − 当前，所以取负号
            step = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            q_new = np.clip(q + step, lo, hi)
            e_new, ep_new, er_new = err(q_new)
            if np.linalg.norm(e_new) > np.linalg.norm(e):
                damping *= 2                                         # 变差就加大阻尼，不接受这一步
                if damping > 1e3:
                    break
                continue
            q, e, ep, er = q_new, e_new, ep_new, er_new
            damping = max(damping / 2, 1e-6)
        ok = ep <= tol_pos and (er <= tol_rot or rot_weight == 0)
        return IKResult(q=q, ok=bool(ok), pos_err_m=float(ep), rot_err_rad=float(er), iters=it)


@dataclass
class GripperMap:
    """夹爪读数 ↔ 开口（米），两点标定后线性换算，超出标定范围截断。"""
    raw_closed: float
    raw_open: float
    width_closed_m: float
    width_open_m: float

    def __post_init__(self):
        vals = (self.raw_closed, self.raw_open, self.width_closed_m, self.width_open_m)
        if any(v is None for v in vals):
            raise ValueError("夹爪标定没填，阶段 0 实测后写进 configs/robots/so101.yaml")
        if not np.all(np.isfinite(vals)):
            raise ValueError("Gripper calibration must be finite")
        if self.raw_closed == self.raw_open or self.width_open_m <= self.width_closed_m or self.width_closed_m < 0:
            raise ValueError("夹爪标定不合理：两个读数要不同，张开开口要大于闭合开口且不为负")

    def to_width(self, raw) -> np.ndarray:
        a = (np.asarray(raw, float) - self.raw_closed) / (self.raw_open - self.raw_closed)
        return self.width_closed_m + np.clip(a, 0, 1) * (self.width_open_m - self.width_closed_m)

    def to_raw(self, width) -> np.ndarray:
        a = (np.asarray(width, float) - self.width_closed_m) / (self.width_open_m - self.width_closed_m)
        return self.raw_closed + np.clip(a, 0, 1) * (self.raw_open - self.raw_closed)


JAW_GEOMETRY = ("fixed_face_to_pivot_m", "pivot_to_moving_face_m", "pivot_to_station_m", "moving_tip_m")


@dataclass
class JawGripperMap:
    """夹爪读数 ↔ 开口（米）：一个固定夹指加一个转动夹指（SO-101）的几何换算。

    读数与夹指转角成线性（LeRobot 的 0–100 与电机刻度成线性），转角到开口按夹指几何算，不是线性的。
    开口沿固定指垫面的法线量，取参考点（tip_link 原点）高度到指尖这一段里两个指垫面之间的最小距离：
    夹指内收时最近处是活动夹指的指尖，张开后是参考点高度处的指面，活动指尖转到参考点以上之后仍取指尖。
    指尖转过最远点后开口不再增大，读数再大也按最大开口算。

    geometry（米，取自官方 CAD）：转轴到固定夹指内侧面的距离、转轴到活动夹指内侧面的距离、
    转轴到参考点沿固定面方向的距离、活动夹指内侧面上转轴垂足到指尖的长度。pad_thickness_m 是每片指垫的厚度，
    两个夹指各贴一片：固定面向外移一个厚度，活动面也向外移一个厚度。
    """
    raw_closed: float
    raw_open: float
    angle_closed_deg: float
    angle_open_deg: float
    pad_thickness_m: float
    geometry: dict

    def __post_init__(self):
        g = self.geometry or {}
        vals = (self.raw_closed, self.raw_open, self.angle_closed_deg, self.angle_open_deg, self.pad_thickness_m)
        if any(v is None for v in vals):
            raise ValueError("夹爪标定没填：angle_closed_deg、angle_open_deg、pad_thickness_m 由 "
                             "scripts/calibrate_so101_gripper.py 按每条臂的实测值算出")
        if any(g.get(k) is None for k in JAW_GEOMETRY):
            raise ValueError(f"Jaw gripper geometry needs {', '.join(JAW_GEOMETRY)}")
        nums = [*vals, *(g[k] for k in JAW_GEOMETRY)]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in nums) or not np.all(np.isfinite(nums)):
            raise ValueError("Gripper calibration and geometry must be finite numbers")
        if self.raw_closed == self.raw_open or self.angle_open_deg <= self.angle_closed_deg or self.pad_thickness_m < 0 \
                or min(g[k] for k in JAW_GEOMETRY) <= 0 or not -90 < self.angle_closed_deg < self.angle_open_deg <= 180:
            raise ValueError("夹爪标定不合理：两个读数要不同，张开角要大于闭合角，指垫厚度不为负")
        # 可用的转角范围：下端是指垫碰到的角度，上端是活动指尖离固定面最远的角度。
        D, d, _, S = self._lengths()
        if D <= d:
            raise ValueError("Jaw geometry leaves no opening when the pad faces are parallel")
        phi = np.arctan2(d, S)
        touch = phi - np.arcsin(min(D / np.hypot(S, d), 1.0))
        lo, hi = max(np.deg2rad(self.angle_closed_deg), touch), min(np.deg2rad(self.angle_open_deg), np.pi / 2 + phi)
        if hi <= lo:
            raise ValueError("夹爪标定不合理：标定的转角范围内开口不变")
        self._angles = np.linspace(lo, hi, 4001)
        self._widths = np.maximum(self.width_at_angle(self._angles), 0.0)
        if np.any(np.diff(self._widths) <= 0):
            raise ValueError("Jaw opening must increase with the angle over the calibrated range")

    def _lengths(self):
        g = self.geometry
        return (g["fixed_face_to_pivot_m"] - self.pad_thickness_m, g["pivot_to_moving_face_m"] + self.pad_thickness_m,
                g["pivot_to_station_m"], g["moving_tip_m"])

    def width_at_angle(self, q_rad) -> np.ndarray:
        """指垫面之间的开口（米）；负值表示指垫已经压过碰到的位置。"""
        q = np.asarray(q_rad, float)
        D, d, L, S = self._lengths()
        c, s = np.cos(q), np.sin(q)
        tip = D - d * c + S * s                                      # 活动指尖到固定指垫面
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (L - d * s) / c                                  # 参考点高度落在活动指面上的位置，从转轴垂足量起
            station = D - d / c + L * s / c                          # 参考点高度处两个指垫面的距离
        return np.where((c > 1e-9) & (along <= S) & (station < tip), station, tip)

    def tip_distance_at_angle(self, q_rad) -> np.ndarray:
        """两个指尖内侧棱之间的直线距离（米），标定时用尺子量的就是它；需要 geometry.fixed_tip_beyond_station_m。"""
        q = np.asarray(q_rad, float)
        D, d, L, S = self._lengths()
        beyond = self.geometry.get("fixed_tip_beyond_station_m")
        if beyond is None:
            raise ValueError("Tip-to-tip distances need geometry.fixed_tip_beyond_station_m")
        return np.hypot(D - d * np.cos(q) + S * np.sin(q), L + beyond - d * np.sin(q) - S * np.cos(q))

    def angle_at(self, raw) -> np.ndarray:
        """读数对应的夹指转角（弧度），按标定的两端线性换算，超出两端截断。"""
        a = (np.asarray(raw, float) - self.raw_closed) / (self.raw_open - self.raw_closed)
        lo, hi = np.deg2rad(self.angle_closed_deg), np.deg2rad(self.angle_open_deg)
        return lo + np.clip(a, 0, 1) * (hi - lo)

    @property
    def width_closed_m(self) -> float:
        return float(self._widths[0])

    @property
    def width_open_m(self) -> float:
        return float(self._widths[-1])

    def to_width(self, raw) -> np.ndarray:
        return np.interp(self.angle_at(raw), self._angles, self._widths)

    def to_raw(self, width) -> np.ndarray:
        q = np.interp(np.asarray(width, float), self._widths, self._angles)
        lo, hi = np.deg2rad(self.angle_closed_deg), np.deg2rad(self.angle_open_deg)
        return self.raw_closed + (q - lo) / (hi - lo) * (self.raw_open - self.raw_closed)


def gripper_from_config(g: dict):
    """gripper.model: linear（两点线性，默认）或 jaw（固定夹指加转动夹指的几何换算）。"""
    model = g.get("model", "linear")
    if model == "linear":
        return GripperMap(g.get("raw_closed"), g.get("raw_open"), g.get("width_closed_m"), g.get("width_open_m"))
    if model == "jaw":
        return JawGripperMap(g.get("raw_closed"), g.get("raw_open"), g.get("angle_closed_deg"), g.get("angle_open_deg"),
                             g.get("pad_thickness_m"), copy.deepcopy(g.get("geometry") or {}))
    raise ValueError(f"Unknown gripper model {model!r}; use 'linear' or 'jaw'")


def pad_midpoint_tcp(cfg: dict, gripper) -> dict:
    """TCP = 两个指垫面之间的中点：tip_link 原点沿固定指垫面的法线外移一片指垫的厚度再加半个开口。

    tip_link 原点在固定夹指的内侧面上，所以开口变化时这个中点只沿法线移动。两片指垫等厚时厚度不影响中点位置，
    只影响读数到开口的换算。
    """
    if not isinstance(gripper, JawGripperMap):
        raise ValueError("tcp: pad_midpoint needs gripper.model: jaw")
    explicit = [k for k in ("tcp_transform", "tcp_width_coefficient") if cfg.get(k) is not None]
    if explicit or np.any(np.asarray(cfg.get("tcp_offset_m", [0, 0, 0]), float) != 0):
        raise ValueError("tcp: pad_midpoint derives the TCP from the gripper geometry; remove tcp_transform, "
                         "tcp_width_coefficient and any nonzero tcp_offset_m")
    axis = np.asarray(gripper.geometry.get("closing_axis_tip") or [], float)
    if axis.shape != (3,) or not np.all(np.isfinite(axis)) or abs(np.linalg.norm(axis) - 1) > 1e-6:
        raise ValueError("geometry.closing_axis_tip must be a unit vector in tip_link axes, from the fixed pad face "
                         "towards the moving jaw")
    return {"translation_m": (axis * gripper.pad_thickness_m).tolist(),
            "rotation_xyzw": cfg.get("tcp_rotation_xyzw", [0, 0, 0, 1]),
            "width_coefficient": (axis * 0.5).tolist(), "reference_width_m": 0.0}


class SO101:
    def __init__(self, cfg: dict, urdf_text: str):
        self.cfg = copy.deepcopy(cfg)
        self.model_fingerprint = hashlib.sha256((urdf_text + json.dumps(cfg,sort_keys=True,default=str)).encode()).hexdigest()
        self.chain = Chain.from_urdf(urdf_text, cfg["base_link"], cfg["tip_link"])
        self.gripper = gripper_from_config(cfg["gripper"])
        definition = cfg.get("tcp", "fixed")
        if definition == "pad_midpoint":
            self.tcp_model = pad_midpoint_tcp(cfg, self.gripper)
        elif definition == "fixed":
            self.tcp_model = cfg.get("tcp_transform") or {
                "translation_m": cfg.get("tcp_offset_m", [0,0,0]),
                "rotation_xyzw": cfg.get("tcp_rotation_xyzw", [0,0,0,1]),
                "width_coefficient": cfg.get("tcp_width_coefficient"),
                "reference_width_m": cfg.get("tcp_reference_width_m", 0.0)}
        else:
            raise ValueError(f"Unknown tcp definition {definition!r}; use 'fixed' or 'pad_midpoint'")
        want = list(cfg["arm_joints"])
        if self.chain.names != want:
            raise ValueError(f"URDF 链上的关节 {self.chain.names} 与配置的 arm_joints {want} 不一致")
        units = cfg.get("joint_units", "degrees")
        if units not in ("degrees", "radians"):
            raise ValueError("Joint units must be degrees/radians; normalized motor values require an explicit calibration first")
        self.deg = units == "degrees"
        self.ik_cfg = cfg.get("ik") or {}
        # 关节零位修正：URDF 的关节角 = 读数 + 修正量（单位同 joint_units）。LeRobot 的零位由每条臂的标定决定，
        # 不保证与 URDF 的零位重合；腕转的零位就是标定时“中间姿态”下夹爪的朝向。
        offsets = cfg.get("joint_zero_offsets") or {}
        if set(offsets) - set(want):
            raise ValueError(f"joint_zero_offsets names unknown joints: {sorted(set(offsets) - set(want))}")
        self.zero_offsets = np.array([float(offsets.get(n, 0.0)) for n in want])
        if not np.all(np.isfinite(self.zero_offsets)):
            raise ValueError("joint_zero_offsets must be finite")

    def _rad(self, q) -> np.ndarray:
        """读数（配置的关节单位）换成 URDF 的关节角（弧度），含零位修正。"""
        q = np.asarray(q, float) + self.zero_offsets
        return np.deg2rad(q) if self.deg else q

    def _readings(self, q_rad) -> np.ndarray:
        """URDF 的关节角（弧度）换回读数。"""
        return (np.rad2deg(q_rad) if self.deg else np.asarray(q_rad, float)) - self.zero_offsets

    def _chain_at_width(self, width_m=None):
        from ..convert.prepare import tcp_transforms
        dynamic = any(self.tcp_model.get(k) is not None for k in ("width_coefficient", "table")) or self.tcp_model.get("width_dependent")
        if width_m is None and dynamic:
            raise ValueError("Width-dependent TCP needs a measured/target opening")
        T = tcp_transforms(self.tcp_model, np.array([0.0 if width_m is None else width_m]))[0]
        return Chain(self.chain.joints, T[:3,3], T[:3,:3])

    def fk(self, q, width_m=None) -> np.ndarray:
        return self._chain_at_width(width_m).fk(self._rad(q))

    def joints_to_tcp(self, Q, width_m=None) -> tuple[np.ndarray, np.ndarray]:
        Q = np.asarray(Q, float)
        widths = [None]*len(Q) if width_m is None else np.broadcast_to(np.asarray(width_m,float), (len(Q),))
        Ts = np.stack([self.fk(q, w) for q,w in zip(Q,widths,strict=True)])
        return Ts[:, :3, 3], Ts[:, :3, :3]

    def ik(self, T_target: np.ndarray, q0, width_m=None) -> IKResult:
        kw = {k: self.ik_cfg[k] for k in ("rot_weight", "max_iters", "tol_pos", "tol_rot", "damping") if k in self.ik_cfg}
        r = self._chain_at_width(width_m).ik(T_target, self._rad(q0), **kw)
        r.q = self._readings(r.q)
        return r


def load_robot(cfg_path: str) -> SO101:
    import yaml

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not cfg.get("urdf"):
        raise ValueError("configs/robots/so101.yaml 的 urdf 还没填，阶段 0 指向官方 URDF 的本地副本")
    urdf = Path(cfg['urdf']).expanduser()
    if not urdf.is_absolute():
        urdf = Path(cfg_path).resolve().parent / urdf
    text = urdf.read_text(encoding='utf-8')
    if cfg.get('urdf_sha256') and hashlib.sha256(text.encode()).hexdigest() != cfg['urdf_sha256']:
        raise ValueError('URDF content differs from the configured sha256')
    return SO101(cfg, text)
