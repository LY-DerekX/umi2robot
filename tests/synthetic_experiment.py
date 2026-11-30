"""Small synthetic experiments shared by regression tests (imported, not collected)."""
from pathlib import Path

import yaml

from umi2robot.configuration import config_path, read_yaml
from umi2robot.testing.synthetic import create_fixture


def experiment(tmp_path, episodes=2, frames=100, hands=None, workers=1, name="experiment.yaml", **extra):
    """The `umi2robot demo` settings: synthetic clock reference, 64x64 images, 40 ms opening span."""
    raw = create_fixture(Path(tmp_path) / "raw", episodes=episodes, frames=frames, hands=hands)
    cfg = {"id": "crosscheck", "source": {"name": "synthetic"}, "data": {"root": raw},
           "convert": read_yaml(config_path("convert/default.yaml")), "qc": read_yaml(config_path("qc/thresholds.yaml")),
           "workers": workers, **extra}
    cfg["convert"]["clock"]["reference"] = "synthetic_clock"
    cfg["convert"]["image"]["size"] = [64, 64]
    cfg["convert"]["interpolation"]["width_max_span_ms"] = 40
    cfg["qc"]["thresholds"]["L1"]["interp_span"]["width_max_ms"] = 40
    p = Path(tmp_path) / name
    p.write_text(yaml.safe_dump(cfg))
    return p


def count_dirs(path):
    """Published artifact directories (no staging, quarantine or AppleDouble entries)."""
    path = Path(path)
    if not path.is_dir():
        return 0
    return sum(1 for d in path.iterdir() if d.is_dir() and not d.name.startswith(".")
               and ".tmp-" not in d.name and ".stale-" not in d.name)
