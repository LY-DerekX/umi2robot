"""TCP model usage contracts, separate from numerical transform evaluation.

An approximate model can be useful for a scoped offline experiment without
becoming a physically calibrated transform. Older models without these explicit
claim fields keep their existing behavior.
"""
from __future__ import annotations

import re

from ..configuration import read_json, resolve_path


def load_tcp_model(config: dict, base_dir=None) -> dict:
    """Load an inline model or a referenced JSON model, never silently choose both."""
    inline = config.get("tcp_model") or {}
    path = config.get("tcp_model_file")
    if not isinstance(inline, dict):
        raise ValueError("tcp_model must be a mapping")
    if path is None:
        return dict(inline)
    if not isinstance(path, str) or not path.strip():
        raise ValueError("tcp_model_file must be a nonempty JSON path")
    if inline:
        raise ValueError("Configure tcp_model or tcp_model_file, not both")
    model = read_json(resolve_path(path, base_dir))
    if not isinstance(model, dict) or not model:
        raise ValueError("tcp_model_file must contain a nonempty model mapping")
    return model


def is_approximate_tcp(model: dict) -> bool:
    """Explicitly uncalibrated models cannot gain calibrated status via metadata."""
    if not isinstance(model, dict):
        return False
    status = str(model.get("status", "")).strip().lower()
    children = model.get("hands") or {}
    return (model.get("physically_calibrated") is False
            or status.startswith("approximate")
            or status in {"candidate", "uncalibrated", "estimated", "proxy"}
            or (isinstance(children, dict) and any(is_approximate_tcp(child) for child in children.values())))


def validate_tcp_usage(model: dict, recording_id: str, device_version: str,
                       allow_approximate=False, *, hands=None, source_sha256=None) -> None:
    """Check declared scope and usage; raises before a scoped transform is applied.

    ``source_sha256`` must be the adapter-verified raw-file content hash, not a
    manifest assertion or the pipeline's unrelated source fingerprint.
    """
    if not isinstance(model, dict):
        raise ValueError("TCP model must be a mapping")
    if not isinstance(allow_approximate, bool):
        raise ValueError("allow_approximate_tcp must be a boolean")
    selected = list(hands or [])

    def check_scope(item, applied_hands):
        if "physically_calibrated" in item and not isinstance(item["physically_calibrated"], bool):
            raise ValueError("TCP physically_calibrated must be a boolean")
        for field, actual in (("recording_id", recording_id), ("device_version", device_version)):
            if field in item:
                expected = item[field]
                if not isinstance(expected, str) or not expected.strip() or expected != actual:
                    raise ValueError(f"TCP {field} scope mismatch: expected {expected!r}, got {actual!r}")
        if "source_sha256" in item:
            expected = item["source_sha256"]
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError("TCP source_sha256 must be a lowercase SHA256 digest")
            if source_sha256 != expected:
                raise ValueError("TCP source_sha256 scope does not match adapter-verified source content")
        if "applicable_hands" in item:
            permitted = item["applicable_hands"]
            if (not isinstance(permitted, list) or not permitted
                    or any(not isinstance(h, str) or not h.strip() for h in permitted)
                    or len(set(permitted)) != len(permitted)):
                raise ValueError("TCP applicable_hands must be a nonempty list of distinct hands")
            if applied_hands and not set(applied_hands) <= set(permitted):
                raise ValueError("TCP applicable_hands scope does not cover the selected hands")

    check_scope(model, selected)
    children = model.get("hands") or {}
    if not isinstance(children, dict):
        raise ValueError("TCP hands must be a mapping")
    for hand in selected:
        if children:
            if hand not in children or not isinstance(children[hand], dict):
                raise ValueError(f"TCP model does not cover hand {hand!r}")
            check_scope(children[hand], [hand])
    if is_approximate_tcp(model) and not allow_approximate:
        raise ValueError("Approximate TCP requires explicit allow_approximate_tcp for offline use; it is not physical calibration")
