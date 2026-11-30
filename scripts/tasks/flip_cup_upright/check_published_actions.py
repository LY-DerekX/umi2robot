"""Check next-TCP action labels against adjacent observations within every published episode."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from umi2robot.configuration import atomic_json

run = Path(sys.argv[1]).resolve()
release = json.loads((run / "summary.json").read_text())
assert release["status"] == "released"
root = Path(release["merged_root"])
info = json.loads((root / "meta/info.json").read_text())
assert info["codebase_version"] == "v3.0" and info["fps"] == 30
keys = ("episode_index", "frame_index", "source.timestamp_ns", "observation.state", "action")
chunks = defaultdict(list)
for path in sorted((root / "data").glob("chunk-*/file-*.parquet")):
    data = pq.read_table(path, columns=list(keys))
    episodes = data["episode_index"].to_numpy()
    frames = data["frame_index"].to_numpy()
    times = data["source.timestamp_ns"].to_numpy()
    state, action = (np.asarray(data[k].to_pylist(), dtype=np.float32) for k in keys[-2:])
    for ep in np.unique(episodes):
        idx = episodes == ep
        chunks[int(ep)].append((frames[idx], times[idx], state[idx], action[idx]))

assert sorted(chunks) == list(range(info["total_episodes"]))
width_columns = [9, 19]
position_columns = [0, 1, 2, 10, 11, 12]
rotation_columns = [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18]
results = []
for ep, blocks in sorted(chunks.items()):
    frames, times, state, action = (np.concatenate(c, axis=0) for c in zip(*blocks))
    times = times.reshape(-1)
    n = len(frames)
    assert n > 1 and np.array_equal(frames, np.arange(n)), (ep, n)
    assert state.shape == action.shape == (n, 20)
    assert np.isfinite(state).all() and np.isfinite(action).all(), ep
    time_err_ns = float(np.max(np.abs(np.diff(times) - 1e9 / info["fps"])))
    assert time_err_ns <= 1, (ep, time_err_ns)
    diff = np.abs(action[:-1] - state[1:])
    max_xyz = float(diff[:, position_columns].max())
    max_rot = float(diff[:, rotation_columns].max())
    max_width = float(diff[:, width_columns].max())
    assert max(max_xyz, max_rot, max_width) <= 1e-4, (ep, max_xyz, max_rot, max_width)
    results.append(dict(episode_index=ep, frames=n, adjacent_pairs=n-1, grid_max_error_ns=time_err_ns,
                        xyz_max_abs_difference_m=max_xyz, rot6d_max_abs_difference=max_rot,
                        opening_max_abs_difference_m=max_width))
assert sum(r["frames"] for r in results) == info["total_frames"]
atomic_json(run / "action_readback.json", dict(merged_version=release["merged_version"],
            checked_adjacent_pairs=sum(r["adjacent_pairs"] for r in results), episodes=results,
            terminal_action_check="Last action has no next observation within the episode; source round-trip is checked in L2."))
print(len(results), info["total_frames"], sum(r["adjacent_pairs"] for r in results),
      max(r["xyz_max_abs_difference_m"] for r in results))
