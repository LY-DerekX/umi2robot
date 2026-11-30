"""Normalize declared clocks, cut discontinuities and construct traceable targets."""
from __future__ import annotations

import numpy as np

from ..geometry.frames import make_T
from ..geometry.rotations import proper_rotation_mask, quat_xyzw_to_rotmat
from ..geometry.tcp_contract import validate_tcp_usage
from ..pipeline.release import make_segment_id
from ..pipeline.state import fingerprint
from ..schema.hands import hand_label, selected_hands
from ..schema.segment import AlignedSegment
from ..training.views import make_state
from .resample import bracket, frame_offsets, interp_linear, interp_rot, make_grid, match_nearest
from .segment import true_runs, usable_intervals
from .alignment import apply_empirical_alignment, shift_times

PREPARE_VERSION = "prepare-0.7"                 # 0.7: scoped empirical stream alignment and TCP usage provenance


def map_clock(times, clock: str, reference: str, clocks: dict) -> np.ndarray:
    """t_to = target_origin_ns + scale*(t-origin_ns) + offset_ns.

    Identity is allowed only for the same clock. Never infer synchronization.
    Offset-only mappings use integers, not imprecise floating epoch timestamps.
    """
    t = np.asarray(times)
    if t.ndim != 1 or not np.issubdtype(t.dtype, np.integer):
        raise ValueError("Clock input must be one-dimensional integer nanoseconds")
    out = t.astype(np.int64, casting="safe")
    seen = set()
    while clock != reference:
        if clock in seen:
            raise ValueError("Clock mapping cycle")
        seen.add(clock)
        edge = clocks.get(clock, {})
        if not edge.get("to") or not edge.get("method"):
            raise ValueError(f"No evidenced clock mapping from {clock!r} to {reference!r}")
        scale = edge.get("scale", 1.0)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Clock scale must be finite and positive")
        offset, origin, target = (edge.get(k, 0) for k in ("offset_ns", "origin_ns", "target_origin_ns"))
        if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) for v in (offset, origin, target)):
            raise ValueError("Clock offsets/origins must be integer nanoseconds")
        if scale == 1:
            vals = [int(v) - int(origin) + int(target) + int(offset) for v in out]
        else:
            vals = np.rint((out.astype(np.longdouble) - origin) * np.longdouble(scale) + target + offset)
        if any(v < np.iinfo(np.int64).min or v > np.iinfo(np.int64).max for v in vals):
            raise ValueError("Clock mapping overflows int64")
        out = np.asarray(vals, dtype=np.int64)
        clock = edge["to"]
    if len(out) > 1 and np.any(out[1:] <= out[:-1]):
        raise ValueError("Clock mapping collapses or reverses samples")
    return out


# A mapping whose method names no evidence is not a mapping; MCAP adapters write "unverified" for such clocks.
UNEVIDENCED_METHODS = frozenset({"", "unverified", "unknown", "unconfirmed", "none", "null"})


def clock_chain(clock: str, reference: str, clocks: dict) -> list[str]:
    """Every clock traversed from ``clock`` to ``reference``, both included. Raises like map_clock."""
    path, seen = [clock], set()
    while clock != reference:
        if clock in seen:
            raise ValueError("Clock mapping cycle")
        seen.add(clock)
        edge = clocks.get(clock, {})
        if not edge.get("to") or not edge.get("method"):
            raise ValueError(f"No evidenced clock mapping from {clock!r} to {reference!r}")
        clock = edge["to"]
        path.append(clock)
    return path


def unverified_clocks(clock: str, reference: str, clocks: dict) -> list[str]:
    """Explicitly unverified clocks and unevidenced mappings anywhere on the path, the reference included.

    The rule that used to apply to a stream's own clock now applies to every hop: ``verified: false``
    holds the recording, and every mapping must name its method. A mapping that names a method but has
    no ``verified`` key is accepted, as documented for clock mappings (docs/ADAPTERS.md); acceptance
    still needs the registered clock_relation evidence. Raises for a missing or cyclic mapping.
    """
    path = clock_chain(clock, reference, clocks)
    problems = []
    for i, name in enumerate(path):
        entry = clocks.get(name) or {}
        if entry.get("verified") is False:
            problems.append(f"clock {name!r} is explicitly unverified")
        if i + 1 < len(path) and str(entry.get("method", "")).strip().lower() in UNEVIDENCED_METHODS:
            problems.append(f"clock mapping {name!r} -> {path[i + 1]!r} names no evidenced method")
    return problems


def tcp_transforms(model: dict, width, hand="right"):
    """T_reference_tcp: explicit fixed, linear-width or tabulated SE(3)."""
    width = np.asarray(width, float)
    m = model.get("hands", {}).get(hand, model)
    if not m:
        raise ValueError("Missing calibrated TCP model")
    if "table" in m:
        rows = sorted(m["table"], key=lambda r: r["width_m"])
        ws = np.asarray([r["width_m"] for r in rows], float)
        if len(ws) < 2 or np.any(np.diff(ws) <= 0) or np.any(width < ws[0]) or np.any(width > ws[-1]):
            raise ValueError("TCP table does not cover the opening range")
        Ts = np.asarray([r["T_reference_tcp"] for r in rows], float)
        if Ts.shape != (len(ws), 4, 4) or not np.all(proper_rotation_mask(Ts[:, :3, :3])):
            raise ValueError("Invalid TCP table rotations")
        i = np.clip(np.searchsorted(ws, width, side="right") - 1, 0, len(ws) - 2)
        a = (width - ws[i]) / (ws[i + 1] - ws[i])
        T = make_T(interp_rot(Ts[:, :3, :3], i, i + 1, a), interp_linear(Ts[:, :3, 3], i, i + 1, a))
    elif "T_reference_tcp" in m:
        T = np.broadcast_to(np.asarray(m["T_reference_tcp"], float), (len(width), 4, 4)).copy()
    else:
        q = m.get("rotation_xyzw", m.get("rotation_quat_xyzw"))
        p = m.get("translation_m")
        if p is None or q is None:
            raise ValueError("TCP model needs explicit translation and rotation")
        p = np.broadcast_to(np.asarray(p, float), (len(width), 3)).copy()
        coeff = m.get("width_coefficient")
        if m.get("width_dependent") and coeff is None:
            raise ValueError("Width-dependent TCP needs coefficients/table")
        if coeff is not None:
            p += (width - m.get("reference_width_m", 0.0))[:, None] * np.asarray(coeff, float)
        R = np.broadcast_to(quat_xyzw_to_rotmat(np.asarray(q, float)), (len(width), 3, 3))
        T = make_T(R, p)
    if T.shape != (len(width), 4, 4) or not np.all(np.isfinite(T)) or not np.all(proper_rotation_mask(T[:, :3, :3])) \
            or not np.allclose(T[:, 3], [0, 0, 0, 1]):
        raise ValueError("Invalid TCP transform")
    return T


def _sample(stream, times, query, max_span, pose=False, previous=False, bounds=None, tolerance=0):
    """Values, spans, validity and the selected (left) source sample of every query.

    previous=True is a zero-order hold. A sample stamped at most `tolerance` ns after the query
    is the same instant: it absorbs integer-grid rounding only, never a real later command.
    """
    if previous:
        i = np.searchsorted(times, query + tolerance, side="right") - 1
        safe = np.clip(i, 0, max(len(times) - 1, 0))
        ok = (i >= 0) & (query <= times[-1] + tolerance) & stream.valid[safe] & (query - times[safe] <= max_span)
        i, j, alpha, spans = safe, safe, np.zeros(len(query)), np.maximum(query - times[safe], 0)
    else:
        i, j, alpha, spans, ok = bracket(times, stream.valid, query, max_span)
    if bounds is not None:
        ok &= (times[i] >= bounds[0]) & (times[j] <= bounds[1])
    if pose:
        p, R = np.full((len(query), 3), np.nan), np.full((len(query), 3, 3), np.nan)
        if ok.any():
            p[ok] = interp_linear(stream.pos, i[ok], j[ok], alpha[ok])
            R[ok] = interp_rot(stream.rot, i[ok], j[ok], alpha[ok])
        return p, R, spans, ok, i
    value = np.full(len(query), np.nan)
    if ok.any():
        value[ok] = interp_linear(np.asarray(stream.value).reshape(-1), i[ok], j[ok], alpha[ok])
    return value, spans, ok, i


def prepare(rec, convert_cfg: dict, view_cfg: dict | None = None):
    """Return (list[AlignedSegment], JSON-ready report); do not mutate the source."""
    errors = rec.validate()
    if errors:
        raise ValueError("Invalid normalized recording: " + "; ".join(errors))
    cfg, view = convert_cfg, dict(view_cfg or convert_cfg.get("view", {}))
    fps = cfg.get("fps", 30)
    # Every hand in `hands` must be valid at the same grid instant; their blocks are concatenated in that order.
    hands = selected_hands({k: cfg.get(k) for k in ("hands", "hand")}, rec.meta)
    names = {h: {k: f"{k}.{h}" for k in ("pose", "width", "image", "target_pose", "target_width")} for h in hands}
    if cfg.get("streams"):
        if len(hands) != 1:
            raise ValueError("Explicit stream names are supported for one hand only")
        names[hands[0]].update(cfg["streams"])
    kind = view.get("action", rec.meta.get("action_type", "future_state"))
    if kind not in ("future_state", "command_target", "target"):
        raise ValueError(f"Unsupported action type: {kind}")
    declared_kind = rec.meta.get('action_type', rec.meta.get('action_kind'))
    if declared_kind and declared_kind != kind and {declared_kind,kind} != {'target','command_target'}:
        raise ValueError(f'View action {kind} conflicts with source action {declared_kind}')
    required = [names[h][k] for h in hands for k in ("pose", "width", "image")]
    if kind != "future_state":
        required += [names[h][k] for h in hands for k in ("target_pose", "target_width")]
    missing = [n for n in required if n not in rec.streams or not len(rec.streams[n].axis.t_ns)]
    if missing:
        raise ValueError(f"Missing/empty required streams: {missing}")
    if any(rec.streams[n].kind == "pose" and rec.streams[n].reference != "tcp" for n in required):
        validate_tcp_usage(rec.tcp_model, rec.recording_id, rec.meta.get("device_version"),
                           allow_approximate=cfg.get("allow_approximate_tcp", False), hands=hands,
                           source_sha256=rec.meta.get("tcp_source_sha256"))
    reference = cfg.get("clock", {}).get("reference") or rec.meta.get("reference_clock")
    if not reference:
        cs = {rec.streams[n].axis.clock for n in required}
        if len(cs) != 1:
            raise ValueError("A reference clock and explicit inter-clock mappings are required")
        reference = next(iter(cs))
    if reference not in rec.clocks or reference == "unknown":
        raise ValueError("Unknown reference clock")
    if any(rec.streams[n].axis.semantics == "unknown" for n in required):
        raise ValueError("Unknown timestamp semantics")
    unverified = [f"{n}: timestamp source is explicitly unverified" for n in required
                  if getattr(rec.streams[n].axis, 'source', {}).get('verified') is False]
    for n in required:
        # Every hop to the reference, not only the stream's own clock (the L0 gate applies the same rule).
        unverified += [f"{n}: {p}" for p in unverified_clocks(rec.streams[n].axis.clock, reference, rec.clocks)]
    if unverified:
        raise ValueError("Unverified timestamp/clock specification: " + "; ".join(dict.fromkeys(unverified)))
    mapped_times = {n: map_clock(rec.streams[n].axis.t_ns, rec.streams[n].axis.clock, reference, rec.clocks) for n in required}
    times, alignment = apply_empirical_alignment(rec, mapped_times, cfg.get("empirical_alignment"), reference)
    offsets = alignment["offsets_ns"] if alignment else {}
    ip = cfg.get("interpolation", {})
    pose_max = int(ip.get("pose_max_span_ms", 50) * 1e6)
    width_max = int(ip.get("width_max_span_ms", 30) * 1e6)
    image_max = int(cfg.get("image", {}).get("max_offset_ms", 16.7) * 1e6)
    min_length = cfg.get("segmentation", {}).get("min_segment_s", 2.0)
    max_jump = cfg.get("segmentation", {}).get("reset_jump_m", 0.05)
    # One declared gap limit for every required stream. Per-grid-point image offsets and
    # interpolation spans are enforced separately below, so sub-millisecond clock jitter
    # around the nominal frame period must not split the recording.
    gap_max = int(cfg.get("segmentation", {}).get("gap_ms", 50) * 1e6)
    cuts = []
    for iv in rec.invalid_intervals:
        if iv["stream"] in required:
            clock = rec.streams[iv["stream"]].axis.clock
            a = shift_times(map_clock(np.asarray([iv["t0_ns"]], np.int64), clock, reference, rec.clocks),
                            offsets.get(iv["stream"], 0))[0]
            b = shift_times(map_clock(np.asarray([iv["t1_ns"]], np.int64), clock, reference, rec.clocks),
                            offsets.get(iv["stream"], 0))[0]
            cuts.append({**iv, "t0_ns": int(a), "t1_ns": int(b)})
    for n in required:
        s, t = rec.streams[n], times[n]
        for k in np.flatnonzero(~s.valid):
            cuts.append(dict(stream=n, t0_ns=int(t[k]), t1_ns=int(t[k]), reason="invalid_sample"))
        gaps = np.diff(t) > gap_max
        jumps = np.zeros(len(t) - 1, bool)
        if s.kind == "pose" and max_jump is not None:
            jumps = s.valid[:-1] & s.valid[1:] & (np.linalg.norm(np.diff(s.pos, axis=0), axis=1) > max_jump)
        for k in np.flatnonzero(gaps | jumps):
            cuts.append(dict(stream=n, t0_ns=int(t[k]) + 1, t1_ns=int(t[k + 1]) - 1,
                             reason="pose_reset" if jumps[k] else "sampling_gap"))
    start, end = max(t[0] for t in times.values()), min(t[-1] for t in times.values())
    intervals = usable_intervals(int(start), int(end), cuts)
    segments, dropped = [], []
    d = view.get("offset_frames", 1) if kind == "future_state" else view.get("command_offset_frames", 0)
    if not isinstance(d, int) or d < (1 if kind == "future_state" else 0):
        raise ValueError("Invalid action frame offset")
    delay = int(round(d * 1e9 / fps + float(view.get("latency_ms", 0)) * 1e6))
    if delay < 0:
        raise ValueError("Targets before the observation are not supported")
    command = kind != "future_state"
    prev = command and view.get("command_interpolation", "previous") == "previous"
    tolerance = int(round(float(view.get("command_time_tolerance_ms", 0.001)) * 1e6)) if command else 0
    if tolerance < 0 or 2 * tolerance >= 1e9 / fps:
        raise ValueError("Command time tolerance must be nonnegative and well below one frame")
    max_age = view.get("command_max_age_ms")                 # how long a held command may have been in effect
    hold_pose = int(max_age * 1e6) if prev and max_age is not None else pose_max
    hold_width = int(max_age * 1e6) if prev and max_age is not None else width_max
    for a, b in intervals:
        grid = make_grid(a, b, fps)
        target_t = a + frame_offsets(np.arange(len(grid), dtype=np.int64) + d, fps)
        target_t += int(round(float(view.get("latency_ms", 0)) * 1e6))
        valid = target_t <= b
        per = {}
        for h in hands:
            n_ = names[h]
            pn, wn = (n_["target_pose"], n_["target_width"]) if command else (n_["pose"], n_["width"])
            p, R, ps, po, _ = _sample(rec.streams[n_["pose"]], times[n_["pose"]], grid, pose_max, True, bounds=(a,b))
            w, ws, wo, _ = _sample(rec.streams[n_["width"]], times[n_["width"]], grid, width_max, bounds=(a,b))
            image = rec.streams[n_["image"]]
            it = times[n_["image"]]
            ii, off, io = match_nearest(grid, it, image_max, image.valid & (it >= a) & (it <= b))
            ap, aR, aps, apo, ai = _sample(rec.streams[pn], times[pn], target_t, hold_pose, True, prev, (a,b), tolerance)
            aw, aws, awo, awi = _sample(rec.streams[wn], times[wn], target_t, hold_width, previous=prev, bounds=(a,b),
                                        tolerance=tolerance)
            valid = valid & po & wo & io & apo & awo
            per[h] = dict(p=p, R=R, ps=ps, w=w, ws=ws, frame=lambda k, image=image, ii=ii: image.frame_index[ii[k]],
                          image_i=ii, off=off, ap=ap, aR=aR, aps=aps, ai=ai, aw=aw, aws=aws, awi=awi, pn=pn, wn=wn)
        for lo, hi in true_runs(valid):
            if (hi - lo - 1) / fps < min_length:
                dropped.append({"start_ns": int(grid[lo]), "frames": hi - lo, "reason": "short_final_segment"})
                continue
            ix = slice(lo, hi)
            states, actions = [], []
            for h in hands:
                x = per[h]
                p1, R1, p2, R2 = x["p"][ix], x["R"][ix], x["ap"][ix], x["aR"][ix]
                if rec.streams[names[h]["pose"]].reference != "tcp":
                    T = make_T(R1, p1) @ tcp_transforms(rec.tcp_model, x["w"][ix], h)
                    p1, R1 = T[:, :3, 3], T[:, :3, :3]
                if rec.streams[x["pn"]].reference != "tcp":
                    T = make_T(R2, p2) @ tcp_transforms(rec.tcp_model, x["aw"][ix], h)
                    p2, R2 = T[:, :3, 3], T[:, :3, :3]
                states.append(make_state(p1, R1, x["w"][ix]))
                actions.append(make_state(p2, R2, x["aw"][ix]))

            def per_hand(f):
                # One hand keeps the schema-0.3 one-dimensional layout; several hands are (N, H).
                cols = [np.asarray(f(per[h]), np.int64) for h in hands]
                return cols[0] if len(hands) == 1 else np.stack(cols, axis=-1)

            ts, te = int(grid[lo]), int(target_t[hi - 1])
            # Episodes of one dataset share their file and start at t=0: the recording identity
            # must be part of the key, or equal-length episodes get one ID.
            sid = make_segment_id(rec.meta["source"], rec.recording_id, hand_label(hands), ts, te)
            source = {**rec.meta, "recording_id": rec.recording_id, "hands": list(hands), "t_start_ns": ts,
                      "t_end_ns": te, "reference_clock": reference, "action_type": kind, "action_delay_ns": delay}
            source.pop("hand", None)
            if len(hands) == 1:
                source.update(hand=hands[0], image_stream=names[hands[0]]["image"])
            else:
                source["image_streams"] = {h: names[h]["image"] for h in hands}
            source.update(action_kind='command_target' if kind == 'target' else kind,
                          action_offset_frames=d, latency_ms=float(view.get('latency_ms',0)))
            if rec.tcp_model:
                source["tcp_model"] = {k: v for k, v in rec.tcp_model.items() if k != "table"}
                source["tcp_model"]["content_fingerprint"] = fingerprint(rec.tcp_model)
            if alignment:
                matches = {}
                for h in hands:
                    name = names[h]["image"]
                    selected = per[h]["image_i"][ix]
                    matches[h] = {
                        "stream": name,
                        "source_row": selected.tolist(),
                        "frame_index": rec.streams[name].frame_index[selected].tolist(),
                        "recorded_ns": rec.streams[name].axis.t_ns[selected].tolist(),
                        "mapped_ns": mapped_times[name][selected].tolist(),
                        "aligned_ns": times[name][selected].tolist(),
                    }
                source["empirical_alignment"] = {**alignment, "image_matches": matches}
            lineage = {}
            if command:
                source.update(command_horizon_origin=int(view.get('command_horizon_origin',1)),
                              command_time_tolerance_ns=tolerance)
                # The exact command rows used, and how long each had been in effect, make the
                # offset contract checkable by L1 instead of trusted.
                lineage = dict(target_ref=per_hand(lambda x: x["ai"][ix]), target_width_ref=per_hand(lambda x: x["awi"][ix]),
                               target_age_ns=per_hand(lambda x: np.maximum(target_t[ix] - times[x["pn"]][x["ai"][ix]],
                                                                           target_t[ix] - times[x["wn"]][x["awi"][ix]])))
            versions = {"adapter": rec.meta["adapter_version"], "prepare": PREPARE_VERSION + "+" + fingerprint(cfg),
                        "view": view.get("version", "round1-abs-v1") + "+" + fingerprint(view, delay, kind),
                        "tcp_model": str(rec.tcp_model.get("version", "tcp")) + "+" + fingerprint(rec.tcp_model),
                        "correction": (alignment["correction_version"] + "+" + fingerprint(rec.meta.get("correction_version", "none")))
                            if alignment else str(rec.meta.get("correction_version", "none"))}
            seg = AlignedSegment(sid, grid[ix], fps, np.concatenate(states, axis=1), np.concatenate(actions, axis=1),
                                 per_hand(lambda x: x["frame"](ix)), per_hand(lambda x: x["off"][ix]),
                                 per_hand(lambda x: np.maximum(x["ps"][ix], x["aps"][ix])),
                                 per_hand(lambda x: np.maximum(x["ws"][ix], x["aws"][ix])), rec.meta["task"], source,
                                 versions, target_t_ns=target_t[ix], **lineage)
            segments.append(seg)
    return segments, {"recording_id": rec.recording_id, "reference_clock": reference, "cuts": cuts,
                      "empirical_alignment": alignment,
                      "dropped": dropped, "segments": len(segments), "frames": sum(len(s.t_ns) for s in segments),
                      "source_duration_s": max(0.0, float(end - start) / 1e9)}
