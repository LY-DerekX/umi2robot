"""真机核对：按关节读数算出的指尖位置，和指尖实际所在的位置差多少。

做法：一张印着已知位置标记点的纸，平放在机械臂底座所在的台面上；断开力矩，用手带着机械臂，让固定夹指的指尖依次碰
每个标记点，记下当时的关节读数。按读数做正运动学得到指尖在基座系下的位置，再求“纸相对底座怎么放”（绕竖直轴的转角加
平移），使算出的位置尽量落在标记点上。剩下的偏差是运动学误差（关节零位、连杆尺寸、齿隙）和手放得不准之和。

底座和纸在同一个台面上，所以只求转角和平移，不求倾斜：肩抬关节零位偏了，算出的高度会随伸出距离变化，能看出来。
肩转的零位偏差和纸的转角分不开，不单独求。
"""
from __future__ import annotations

import numpy as np

PITCH_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")


def tip_points(robot, joints, point_tip_m, offsets: dict | None = None) -> np.ndarray:
    """tip_link 坐标系里的一个固定点在基座系下的位置，(N, 3) 米。joints 是 (N, 关节数)，单位同 robot 的配置。"""
    names = robot.chain.names
    Q = np.atleast_2d(np.asarray(joints, float))
    if Q.shape[1] != len(names) or not np.all(np.isfinite(Q)):
        raise ValueError(f"Each sample needs {len(names)} finite joint readings ({', '.join(names)})")
    unknown = set(offsets or {}) - set(names)
    if unknown:
        raise ValueError(f"Unknown joints in offsets: {sorted(unknown)}")
    Q = Q + np.array([float((offsets or {}).get(n, 0.0)) for n in names])
    p = np.asarray(point_tip_m, float)
    out = np.empty((len(Q), 3))
    for k, q in enumerate(Q):
        T = robot.chain.fk(robot._rad(q))
        out[k] = T[:3, :3] @ p + T[:3, 3]
    return out


def fit_placement(points, marks):
    """把基座系下的点对到标记点上的平面变换：绕竖直轴转 yaw，再平移。返回 (yaw 弧度, 平移, 变换后的点)。"""
    P, M = np.asarray(points, float), np.asarray(marks, float)
    if P.shape != M.shape or P.ndim != 2 or P.shape[1] != 3 or len(P) < 2:
        raise ValueError("Placement needs matching (N, 3) arrays with at least two points")
    pc, mc = P.mean(0), M.mean(0)
    A, B = P[:, :2] - pc[:2], M[:, :2] - mc[:2]
    yaw = float(np.arctan2(np.sum(A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]), np.sum(A * B)))
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    t = mc - R @ pc
    return yaw, t, P @ R.T + t


def check_touch_points(robot, joints, marks, point_tip_m, fit_joints=()) -> dict:
    """指尖碰标记点的核对结果。marks 是 (N, 3) 米，纸面坐标（高度相对纸面）。

    fit_joints 给出要估计零位偏差的关节（通常是 PITCH_JOINTS）：求一组加在读数上的偏差，使残差最小。
    估计偏差需要至少 6 个点，伸出距离和方向都要分散，同一个点最好用不同的手腕俯仰各碰一次。
    """
    Q, M = np.atleast_2d(np.asarray(joints, float)), np.atleast_2d(np.asarray(marks, float))
    if len(Q) != len(M) or len(Q) < 4:
        raise ValueError("The check needs at least four touched marks, one joint reading per mark")
    if np.linalg.matrix_rank(M[:, :2] - M[:, :2].mean(0), tol=1e-6) < 2:
        raise ValueError("The marks must not lie on one line")
    fit_joints = tuple(fit_joints)
    if set(fit_joints) - set(robot.chain.names) or len(set(fit_joints)) != len(fit_joints):
        raise ValueError(f"fit_joints must be distinct joints of {robot.chain.names}")

    def evaluate(offsets):
        yaw, t, mapped = fit_placement(tip_points(robot, Q, point_tip_m, offsets), M)
        return yaw, t, mapped - M

    def summary(offsets):
        yaw, t, res = evaluate(offsets)
        horizontal, height = np.linalg.norm(res[:, :2], axis=1), res[:, 2]
        return {"placement": {"yaw_deg": round(float(np.degrees(yaw)), 3), "translation_m": np.round(t, 5).tolist()},
                "points": [{"horizontal_mm": round(float(h) * 1000, 2), "height_mm": round(float(z) * 1000, 2),
                            "error_mm": round(float(np.hypot(h, z)) * 1000, 2)} for h, z in zip(horizontal, height)],
                "rms_mm": round(float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))) * 1000, 2),
                "max_mm": round(float(np.linalg.norm(res, axis=1).max()) * 1000, 2)}

    result = {"samples": len(Q), **summary({})}
    if fit_joints:
        from scipy.optimize import least_squares
        if len(Q) < 6:
            raise ValueError("Estimating joint offsets needs at least six touched marks")
        unit = 1.0 if robot.deg else np.pi / 180                         # solve in degrees whatever the joint unit
        residual = lambda x: evaluate(dict(zip(fit_joints, x * unit)))[2].ravel() * 1000
        fit = least_squares(residual, np.zeros(len(fit_joints)), bounds=(-30.0, 30.0))
        dof = 3 * len(Q) - 4 - len(fit_joints)
        JtJ = fit.jac.T @ fit.jac
        well_posed = np.linalg.cond(JtJ) < 1e8
        sigma = np.sqrt(np.diag(np.linalg.inv(JtJ)) * (2 * fit.cost / max(dof, 1))) if well_posed else np.full(len(fit_joints), np.nan)
        offsets = dict(zip(fit_joints, fit.x * unit))
        result["with_offsets"] = {"offsets_deg": {n: round(float(v), 2) for n, v in zip(fit_joints, fit.x)},
                                  "offsets_sigma_deg": {n: (round(float(v), 2) if np.isfinite(v) else None) for n, v in zip(fit_joints, sigma)},
                                  "well_determined": bool(well_posed), **summary(offsets)}
    return result


def describe_reading(robot, joints, gripper_raw=None, point_tip_m=None) -> dict:
    """一组读数对应的量：指尖在基座系下的位置（毫米），夹爪转角、开口和指尖间距。"""
    out = {}
    if point_tip_m is not None:
        out["fingertip_mm"] = np.round(tip_points(robot, joints, point_tip_m)[0] * 1000, 1).tolist()
    if gripper_raw is not None:
        g = robot.gripper
        out["opening_mm"] = round(float(g.to_width(gripper_raw)) * 1000, 1)
        if hasattr(g, "angle_at"):
            q = float(g.angle_at(gripper_raw))
            out["jaw_angle_deg"] = round(float(np.degrees(q)), 1)
            if g.geometry.get("fixed_tip_beyond_station_m") is not None:
                out["tip_distance_mm"] = round(float(g.tip_distance_at_angle(q)) * 1000, 1)
    return out
