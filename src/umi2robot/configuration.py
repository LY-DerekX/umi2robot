"""Configuration paths and atomic, portable run metadata."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import yaml


def config_path(relative: str) -> Path:
    candidates = [Path.cwd() / "configs" / relative,
                  Path(__file__).resolve().parents[2] / "configs" / relative,
                  Path(__file__).parent / "resources" / "configs" / relative]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Configuration not found: {relative}")


def resolve_path(value: str, base: str | Path | None = None) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if p.is_absolute():
        return p
    base = Path(base or Path.cwd()).resolve()
    for root in (base, *base.parents):
        q = root / p
        if q.exists():
            return q
    if str(p).startswith("configs/"):
        return config_path(str(p)[8:])
    if p.parts and p.parts[0] == "evidence":
        packaged = Path(__file__).parent / "resources" / p
        if packaged.exists():
            return packaged
    return base / p


def resolve_source_paths(source: dict, source_parent, other_parent=None) -> dict:
    """A source configuration with its path-valued fields made absolute, the way a run records it.

    ``tcp_model_file`` is looked up from the source file's directory, ``robot``/``robot_config``/``labels`` from
    ``other_parent`` (the experiment file's directory in a run). ``root`` is left alone: where the data sits does
    not change what it means.
    """
    out = dict(source)
    for key in ("robot", "robot_config", "labels"):
        if out.get(key) and isinstance(out[key], str):
            out[key] = str(resolve_path(out[key], other_parent or source_parent))
    if out.get("tcp_model_file"):
        out["tcp_model_file"] = str(resolve_path(out["tcp_model_file"], source_parent))
    return out


def resolve_convert_paths(convert: dict, convert_parent) -> dict:
    """A conversion configuration with the basis file of its empirical alignment made absolute."""
    out = dict(convert)
    alignment = out.get("empirical_alignment")
    if isinstance(alignment, dict) and alignment.get("basis"):
        out["empirical_alignment"] = {**alignment, "basis": str(resolve_path(alignment["basis"], convert_parent))}
    return out


def read_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        result = yaml.safe_load(f)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a mapping: {path}")
    return result


def jsonable(obj):
    if dataclasses.is_dataclass(obj):
        return jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist"):
        return jsonable(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def atomic_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(jsonable(value), f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


APPLEDOUBLE_MAGIC = b"\x00\x05\x16\x07"


def is_filesystem_metadata(path) -> bool:
    """Finder's ``.DS_Store``, or a genuine macOS AppleDouble companion (``._name`` holding extended attributes on
    exFAT/FAT/SMB), recognised by its magic number.

    These appear and disappear with the volume and the app that touched a file, not with its content. A ``._name``
    file without the magic is content: the pinned SDK globs ``*/*.parquet`` and would read it, so it stays hashed.
    """
    p = Path(path)
    if p.name == ".DS_Store":
        return True
    if not p.name.startswith("._"):
        return False
    try:
        with open(p, "rb") as f:
            return f.read(4) == APPLEDOUBLE_MAGIC
    except OSError:
        return False


def code_fingerprint(root: str | Path | None = None) -> str:
    h = hashlib.sha256()
    root = Path(root) if root is not None else Path(__file__).parent
    # rglob("*.py") also matches AppleDouble companions such as ._cli.py on the exFAT checkout; hashing them
    # gave the same commit a different identity on another volume or after dot_clean.
    for p in sorted(p for p in root.rglob("*.py") if not is_filesystem_metadata(p)):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()
