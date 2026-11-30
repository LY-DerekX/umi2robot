"""Image-to-pose latency of a RealOmni recording, per hand (read-only).

Cross-correlates the angular speed seen by the gripper camera (KLT tracks on
800x650 frames, fisheye rays, RANSAC rotation fit; the gripper's own fingers
are masked) with the angular speed of the recorded pose. Prints one JSON line:
``delta_ms`` means an image stamped ``s`` shows the scene at pose time ``s+delta``.

This is a relative timing estimate from magnitudes; on d984ac it reads about
4 ms smaller than the rolling-shutter bundle fit behind the original offsets.

Usage: python scripts/estimate_image_latency.py FILE.mcap [FILE.mcap ...]
"""
import sys, json, math, numpy as np, av, cv2
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation as R
DEF_K = {'robot0': ([246.7096, 227.6581, 320.6295, 238.5679], [-0.02088, -0.00050, 0.00060, -0.00057]),
         'robot1': ([246.9256, 227.8524, 321.1629, 241.3773], [-0.02407, 0.00276, -0.00126, -0.00025])}
DS = 0.5  # decode scale 1600x1300 -> 800x650

def intr(K, D):
    fx, fy, cx, cy = K; SX, SY = 1600 / 640, 1300 / 480
    return fx * SX * DS, fy * SY * DS, ((cx + 0.5) * SX - 0.5 + 0.5) * DS - 0.5, ((cy + 0.5) * SY - 0.5 + 0.5) * DS - 0.5, D

def unproject(uv, I):
    fx, fy, cx, cy, k = I; a = (uv[:, 0] - cx) / fx; b = (uv[:, 1] - cy) / fy; thd = np.hypot(a, b); th = thd.copy()
    for _ in range(8):
        f = th * (1 + k[0] * th**2 + k[1] * th**4 + k[2] * th**6 + k[3] * th**8) - thd
        df = 1 + 3 * k[0] * th**2 + 5 * k[1] * th**4 + 7 * k[2] * th**6 + 9 * k[3] * th**8; th = th - f / df
    s = np.where(thd > 1e-12, np.sin(th) / np.maximum(thd, 1e-12), 1.0)
    return np.stack([s * a, s * b, np.cos(th)], -1)

def kabsch(A, B):  # rotation Rm with B ~ Rm A
    H = A.T @ B; U, S, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T

def rot_ransac(A, B, rng, iters=60, thr=math.radians(0.35)):
    best = None; n = len(A)
    if n < 12: return None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False); Rm = kabsch(A[idx], B[idx])
        err = np.arccos(np.clip(np.sum((A @ Rm.T) * B, 1), -1, 1)); inl = err < thr
        if best is None or inl.sum() > best.sum(): best = inl
    if best.sum() < max(12, 0.3 * n): return None
    return kabsch(A[best], B[best])

def run(path):
    hands = {'robot0': {}, 'robot1': {}}
    with open(path, 'rb') as fh:
        r = make_reader(fh, decoder_factories=[DecoderFactory()])
        tops = []
        for rb in hands: tops += [f'/{rb}/vio/eef_pose', f'/{rb}/sensor/camera0/compressed', f'/{rb}/sensor/camera0/camera_info']
        dec = {rb: av.CodecContext.create('h264', 'r') for rb in hands}
        for rb in hands: hands[rb].update(pt=[], q=[], it=[], prev=None, w=[], K=None, rng=np.random.default_rng(0))
        for sch, ch, msg, d in r.iter_decoded_messages(topics=tops):
            rb = ch.topic.split('/')[1]; H = hands[rb]
            if ch.topic.endswith('camera_info'):
                if len(d.K) >= 6: H['K'] = ([d.K[0], d.K[4], d.K[2], d.K[5]], list(d.D)[:4])
                continue
            if ch.topic.endswith('eef_pose'):
                Q = d.pose.orientation; H['pt'].append(int(d.header.timestamp)); H['q'].append([Q.x, Q.y, Q.z, Q.w]); continue
            t = int(d.header.timestamp)
            try:
                frames = dec[rb].decode(av.Packet(bytes(d.data)))
            except av.error.InvalidDataError:
                H.setdefault('bad_packets', 0); H['bad_packets'] = H.get('bad_packets', 0) + 1; H['prev'] = None
                continue
            for fr in frames:
                g = cv2.resize(fr.to_ndarray(format='gray'), (800, 650), interpolation=cv2.INTER_AREA)
                if H['prev'] is not None:
                    pg, pt_ = H['prev']
                    p0 = cv2.goodFeaturesToTrack(pg, 400, 0.01, 12, mask=H['mask'])
                    if p0 is not None:
                        p1, st, _ = cv2.calcOpticalFlowPyrLK(pg, g, p0, None, winSize=(21, 21), maxLevel=3)
                        ok = st[:, 0] == 1
                        I = intr(*(H['K'] or DEF_K[rb]))
                        A = unproject(p0[ok, 0].astype(float), I); B = unproject(p1[ok, 0].astype(float), I)
                        Rm = rot_ransac(A, B, H['rng'])
                        if Rm is not None:
                            H['w'].append(((pt_ + t) / 2, np.linalg.norm(R.from_matrix(Rm).as_rotvec()) / ((t - pt_) / 1e9)))
                else:
                    m = np.full((650, 800), 255, np.uint8); m[330:, 170:630] = 0  # exclude own fingers (bottom centre)
                    H['mask'] = m
                H['prev'] = (g, t)
    out = {}
    for rb, H in hands.items():
        pt = np.array(H['pt'], np.int64); rot = R.from_quat(np.array(H['q']))
        dt = np.diff(pt) / 1e9; wp = np.linalg.norm((rot[:-1].inv() * rot[1:]).as_rotvec(), axis=1) / dt
        tp = (pt[:-1] + pt[1:]) / 2
        tw = np.array([x[0] for x in H['w']]); wi = np.array([x[1] for x in H['w']])
        t0 = max(tp[0], tw[0]) + 0.2e9; t1 = min(tp[-1], tw[-1]) - 0.2e9
        g = np.arange(t0, t1, 1e6)  # 1 ms grid
        a = np.interp(g, tp, wp); b = np.interp(g, tw, wi)
        lags = np.arange(-150, 151)
        def ncc(L):  # image stamped s compared with pose at s+L ms
            x = b[150:-150]; y = a[150 + L: len(a) - 150 + L]
            x = x - x.mean(); y = y - y.mean(); return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
        c = np.array([ncc(L) for L in lags]); k = int(np.argmax(c))
        sub = 0.0
        if 0 < k < len(c) - 1:
            den = c[k - 1] - 2 * c[k] + c[k + 1]; sub = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
        out[rb] = {'delta_ms': float(lags[k] + sub), 'peak_ncc': float(c[k]), 'ncc_at_0': float(c[150]),
                   'frames_with_rotation': int(len(wi)), 'pose_rate_hz': float(1 / np.median(dt)),
                   'omega_p90_deg_s': float(np.degrees(np.percentile(wp, 90))), 'camera_info': H['K'] is not None,
                   'bad_packets': int(H.get('bad_packets', 0))}
    return out

if __name__ == '__main__':
    for path in sys.argv[1:]:
        print(json.dumps({'path': path, 'hands': run(path)}), flush=True)
