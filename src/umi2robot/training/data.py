"""Bounded episode cache and causal, same-anchor relative trajectory samples."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import bisect
import json
import os

import numpy as np

from ..configuration import atomic_json, read_json, sha256_file
from ..geometry.rotations import rot6d_to_rotmat, rotmat_to_rot6d
from .views import relative_targets
from ..schema.hands import PER_HAND, blocks, unblocks


CACHE_LAYOUT = "hands-v1"
CACHE_DECODE_THREADS = 8   # cache building runs in one process; videos are decoded sequentially per episode


def cache_dir(run_root, image_size=(64, 64), version=None) -> Path:
    """One cache directory per merged dataset version and preprocessing size.

    Split signatures and training caches of one version coexist. A new merged version (more data, another
    convert setting, other code) gets its own directory instead of colliding with the previous cache's
    identity; directories of old versions stay until removed.
    """
    base = Path(run_root) / "training_cache"
    if version:
        base = base / str(version)
    return base / f"{int(image_size[0])}x{int(image_size[1])}"


def prepare_cache(dataset_root, repo_id, out_dir, *, image_size=(64, 64), episodes=None):
    """Read the *published LeRobot dataset*, never a separate resampled copy.

    Cache one episode at a time. Individual .npy arrays remain memory mapped;
    full 500 GB images are neither loaded nor kept in RAM. Cache provenance
    binds the source metadata, export manifest and image processing settings.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import cv2
    from ..convert.writer import _episode_video_frames
    root, out = Path(dataset_root).resolve(), Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    info = read_json(root / "meta/info.json")
    from ..pipeline.state import digest_path
    source_fp = digest_path(str(root))
    # layout hands-v1: state/action (n, 10H), image (n, H, h, w, 3); older one-hand caches are not reused.
    identity = {"source_fp": source_fp, "image_size": list(image_size), "repo_id": repo_id, "layout": CACHE_LAYOUT}
    if (out / "cache.json").exists():
        prior = read_json(out / "cache.json")
        if prior["identity"] != identity:
            raise ValueError("Cache belongs to a different dataset/configuration; use a new output directory")
    else:
        # Claim the directory before the first episode, so an interrupted build keeps its identity guard.
        atomic_json(out / "cache.json", {"identity": identity, "episodes": []})
    ds = LeRobotDataset(repo_id=repo_id, root=root, video_backend="pyav", download_videos=False)
    hands, image_keys = dataset_hands(info["features"])
    export = read_json(root / "_umi2robot.json")
    selected = set(episodes) if episodes is not None else None
    records = []
    # SDK episode metadata carries global dataset offsets, even in multi-episode files.
    for e in export["episodes"]:
        ep = int(e["episode_index"])
        if selected is not None and ep not in selected:
            continue
        ep_dir = out / f"episode_{ep:06d}"
        meta = ds.meta.episodes[ep]
        start, end = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
        marker = ep_dir / "complete.json"
        if marker.exists():
            old = read_json(marker)
            if old.get("source_fp") == source_fp and old.get("length") == end-start and all((ep_dir/f"{k}.npy").is_file() and sha256_file(ep_dir/f"{k}.npy")==old.get("array_sha256",{}).get(k) for k in ("state","action","image")):
                old["path"] = str(ep_dir)          # verified bytes; the run directory may have moved since caching
                records.append(old)
                continue
            raise ValueError(f"Invalid existing cache episode: {ep_dir}")
        ep_dir.mkdir(exist_ok=True)
        n = end - start
        width = PER_HAND * len(hands)
        st = np.lib.format.open_memmap(ep_dir / "state.npy", mode="w+", dtype=np.float32, shape=(n, width))
        ac = np.lib.format.open_memmap(ep_dir / "action.npy", mode="w+", dtype=np.float32, shape=(n, width))
        images = np.lib.format.open_memmap(ep_dir / "image.npy", mode="w+", dtype=np.uint8,
                                          shape=(n, len(hands), image_size[1], image_size[0], 3))
        # Sequential video decoding needs the SDK's parquet rows and per-episode video metadata;
        # other readers keep the per-row path.
        fast = hasattr(ds, "hf_dataset") and hasattr(ds.meta, "get_video_file_path")
        video_keys = [key for key in image_keys if fast and info["features"][key]["dtype"] == "video"]
        for j, idx in enumerate(range(start, end)):
            # Numeric rows and still images through the same parquet rows the official reader uses.
            x = ds.hf_dataset[idx] if video_keys and len(video_keys) == len(image_keys) else ds[idx]
            st[j] = np.asarray(x["observation.state"])
            ac[j] = np.asarray(x["action"])
            for k, key in enumerate(image_keys):
                if key in video_keys:
                    continue
                im = np.asarray(x[key])
                if im.shape[0] == 3:
                    im = im.transpose(1, 2, 0)
                if np.issubdtype(im.dtype, np.floating):
                    im = np.clip(np.rint(im * 255), 0, 255).astype(np.uint8)
                images[j, k] = cv2.resize(im, tuple(image_size), interpolation=cv2.INTER_AREA)
        # Videos: decode each episode once, in order (the official reader returns uint8/255 of the same frames,
        # so the cached pixels are identical to per-row reads, without reopening and seeking per frame).
        for k, key in enumerate(image_keys):
            if key not in video_keys:
                continue
            got = 0
            for j, frame in _episode_video_frames(root / ds.meta.get_video_file_path(ep, key),
                                                  float(meta[f"videos/{key}/from_timestamp"]), n, ds.fps,
                                                  CACHE_DECODE_THREADS):
                images[j, k] = cv2.resize(frame, tuple(image_size), interpolation=cv2.INTER_AREA)
                got += 1
            if got != n:
                raise ValueError(f"{key}: decoded {got} of {n} frames for episode {ep}")
        st.flush(); ac.flush(); images.flush()
        del st, ac, images
        record = {"episode": ep, "segment_id": e["segment_id"], "length": n, "path": str(ep_dir),
                  "fps": info["fps"], "source_fp": source_fp, "hands": hands, "image_keys": image_keys,
                  "action_kind": e.get("source", {}).get("action_kind", e.get("source", {}).get("action_type", "future_state")),
                  "action_offset_frames": e.get("source", {}).get("action_offset_frames"),
                  "command_horizon_origin": e.get("source", {}).get("command_horizon_origin"),
                  "action_delay_ns": e.get("source", {}).get("action_delay_ns"),
                  "source": e.get("source", {})}
        record["array_sha256"]={k:sha256_file(ep_dir/f"{k}.npy") for k in ("state","action","image")}
        atomic_json(marker, record)
        records.append(record)
    # One index write: rewriting every record after each episode grew quadratically (each record carries about
    # 0.27 MB of provenance; the 1,926-episode V4 release slowed to hours). complete.json markers carry resume.
    atomic_json(out / "cache.json", {"identity": identity, "episodes": records})
    return {"identity": identity, "episodes": records}


def dataset_hands(features: dict) -> tuple[list[str], list[str]]:
    """Hands (state-block order) and their wrist image keys from a dataset's feature contract."""
    state = features.get("observation.state") or {"shape": [PER_HAND]}      # older contracts: one hand
    names = state.get("names") or []
    width = int(state["shape"][0])
    if width % PER_HAND:
        raise ValueError(f"State width {width} is not a multiple of {PER_HAND}")
    video = [k for k, v in features.items() if v.get("dtype") in ("video", "image")]
    if width == PER_HAND:
        if len(video) != 1:
            raise ValueError("A one-hand dataset needs exactly one wrist image stream")
        return ["right"], video
    hands = [str(n).split(".", 1)[0] for n in names[::PER_HAND]]
    if len(hands) != width // PER_HAND or len(set(hands)) != len(hands):
        raise ValueError(f"Cannot read the hand order from state names {names[:1]}...")
    keys = []
    for h in hands:
        match = [k for k in video if k.endswith(f".{h}_wrist")]
        if len(match) != 1:
            raise ValueError(f"Expected one wrist image for hand {h!r}, found {match}")
        keys.append(match[0])
    return hands, keys


def relative_pose(current, targets):
    """Arbitrary absolute targets, each hand expressed in that hand's own current TCP frame."""
    current, targets = np.asarray(current), np.asarray(targets)
    nh = current.shape[-1] // PER_HAND
    c, g = blocks(current, nh), blocks(targets, nh)          # (..., H, 10)
    r = rot6d_to_rotmat(c[..., 3:9])
    rt = np.swapaxes(r, -1, -2)
    dp = np.einsum("...ij,...j->...i", rt, g[..., :3] - c[..., :3])
    dr = rt @ rot6d_to_rotmat(g[..., 3:9])
    return unblocks(np.concatenate([dp, rotmat_to_rot6d(dr), g[..., 9:10]], axis=-1))


class TrajectoryDataset:
    """Causal history and multi-horizon targets without crossing episode boundaries."""
    def __init__(self, records, *, horizons=(1, 15, 30), history=2, stride=1, mode="vision", cache_size=2, state_fields=None):
        self.records = list(records)
        if any(isinstance(h,bool) or not isinstance(h,(int,np.integer)) or h<1 for h in horizons):
            raise ValueError("Horizons must be positive integer frame counts")
        self.horizons = tuple(int(h) for h in horizons)
        if len(set(self.horizons))!=len(self.horizons):
            raise ValueError("Duplicate horizons")
        if len({r["episode"] for r in self.records})!=len(self.records):
            raise ValueError("Duplicate episode records")
        self.history, self.stride, self.mode = int(history), int(stride), mode
        fields = ["relative_tcp", "gripper_width"] if state_fields is None else state_fields
        mapping={"relative_tcp":list(range(9)),"tcp_xyz":[0,1,2],"rot6d":list(range(3,9)),"gripper_width":[9]}
        if not isinstance(fields,list) or not fields or any(f not in mapping for f in fields):
            raise ValueError(f"Unsupported state_input {fields}; supported fields: {list(mapping)}")
        hand_sets = {tuple(r.get("hands", ["right"])) for r in self.records}
        if len(hand_sets) > 1:
            raise ValueError(f"All episodes must use the same hands, got {sorted(hand_sets)}")
        self.hands = list(hand_sets.pop()) if hand_sets else ["right"]
        # The same fields for every hand, hand blocks in order.
        self.state_indices=[PER_HAND*h + i for h in range(len(self.hands)) for f in fields for i in mapping[f]]
        if len(set(self.state_indices))!=len(self.state_indices):
            raise ValueError("Overlapping state_input fields")
        self.state_dim=self.history*len(self.state_indices)
        if not self.horizons or min(self.horizons) < 1 or history < 2 or stride < 1:
            raise ValueError("Positive horizons/stride and at least two history frames are required")
        if mode not in ("vision", "state"):
            raise ValueError("mode must be vision or state")
        self.cache_size = int(cache_size)
        if self.cache_size<1:
            raise ValueError("cache_size must be positive")
        self._arrays = OrderedDict()
        self.counts=[]
        for r in self.records:
            kind=r.get("action_kind","future_state")
            if kind not in ("future_state","command","command_target","target_pose","target"):
                raise ValueError(f"Unknown action semantics {kind}")
            origin=0
            if kind!="future_state":
                origin=r.get("command_horizon_origin")
                if origin!=1:
                    raise ValueError("Command targets require explicit command_horizon_origin=1 (first slot is current command)")
            self.counts.append(max(0,(int(r["length"])-max(self.horizons)+origin-history)//stride+1))
        self.cumulative = np.cumsum(self.counts).tolist()
        self.stats = None

    def __len__(self):
        return self.cumulative[-1] if self.cumulative else 0

    def arrays(self, i):
        if i not in self._arrays:
            path = Path(self.records[i]["path"])
            self._arrays[i] = {k: np.load(path / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in ("state", "action", "image")}
            while len(self._arrays) > self.cache_size:
                self._arrays.popitem(last=False)
        self._arrays.move_to_end(i)
        return self._arrays[i]

    def locate(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        i = bisect.bisect_right(self.cumulative, idx)
        offset = idx - (self.cumulative[i-1] if i else 0)
        return i, self.history - 1 + offset * self.stride

    def raw(self, idx, include_images=True):
        i, t = self.locate(idx)
        a = self.arrays(i)
        state = a["state"]
        history = relative_pose(state[t], state[t-self.history+1:t+1]).astype(np.float32)[:,self.state_indices].reshape(-1)
        # UMI targets are future measured states. Robot command targets remain commands,
        # indexed by explicit desired horizon; no accidental double +1 offset.
        kind = self.records[i].get("action_kind", "future_state")
        if kind != "future_state":
            # Slot 1 is the command stored at t. The source's physical target
            # delay remains separate; it must never be rewritten as index +1.
            ids = np.asarray(self.horizons) + t - self.records[i]["command_horizon_origin"]
            targets = a["action"][ids]
        else:
            targets = state[np.asarray(self.horizons) + t]
        target = relative_pose(state[t], targets).astype(np.float32)
        images = None
        if include_images:
            im = np.asarray(a["image"][t-self.history+1:t+1]).copy()
            if im.ndim == 5 and im.shape[1] == 1:              # one hand: keep (history, 3, h, w)
                im = im[:, 0]
            # One hand: (history, 3, h, w), as before; several hands: (history, hands, 3, h, w).
            images = (im.transpose(0, 3, 1, 2) if im.ndim == 4 else im.transpose(0, 1, 4, 2, 3)).astype(np.float32) / 255
        return history, images, target

    def __getitem__(self, idx):
        h, image, target = self.raw(idx)
        if self.stats:
            h = (h - self.stats["state_mean"]) / self.stats["state_std"]
            target = (target - self.stats["target_mean"]) / self.stats["target_std"]
        return {"state": np.asarray(h, np.float32), "image": image, "target": np.asarray(target, np.float32), "index": idx}

    def fit_stats(self, max_samples=None):
        """Streaming moments of the final model representation, training split only."""
        if not len(self):
            raise ValueError("No trainable windows")
        # Optional bounded statistics sampling is deterministic and declared in metadata.
        if max_samples is not None and (isinstance(max_samples,bool) or not isinstance(max_samples,int) or max_samples<1):
            raise ValueError("stats_max_samples must be a positive integer")
        ids = range(len(self)) if max_samples is None else np.unique(np.linspace(0, len(self)-1, min(len(self), max_samples), dtype=int))
        n = 0
        sums = squares = None
        for i in ids:
            h, _, y = self.raw(int(i),include_images=False)
            value = np.concatenate([h.ravel(), y.ravel()]).astype(np.float64)
            if not np.isfinite(value).all():
                raise ValueError("Non-finite training input/target")
            if sums is None:
                sums, squares = np.zeros_like(value), np.zeros_like(value)
            sums += value; squares += value * value; n += 1
        mean = sums / n
        std = np.sqrt(np.maximum(0, squares/n - mean*mean))
        std = np.maximum(std, 1e-4)
        k = self.state_dim
        return {"state_mean": mean[:k].astype(np.float32), "state_std": std[:k].astype(np.float32),
                "target_mean": mean[k:].reshape(len(self.horizons),-1).astype(np.float32),
                "target_std": std[k:].reshape(len(self.horizons),-1).astype(np.float32),
                "count": n, "available_windows": len(self), "episodes": [int(r["episode"]) for r in self.records]}
