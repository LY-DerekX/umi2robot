"""Regression for the reference-frame and physical claim of the released V3 candidate."""
import json
from pathlib import Path

import numpy as np
import pytest

from umi2robot.convert.prepare import tcp_transforms
from umi2robot.geometry.tcp_contract import validate_tcp_usage

ROOT = Path(__file__).resolve().parents[1]


def test_v3_reference_is_applied_in_cad_axes_at_camera0():
    model = json.loads((ROOT / "configs/tcp/realomni_v3_recovered_candidate.json").read_text())
    angle = np.deg2rad(15)
    pad_axes = [[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]]
    for hand in ["left", "right"]:
        t = tcp_transforms(model, [0, .05, .1033], hand)
        np.testing.assert_allclose(t[:, :3, :3], np.tile(pad_axes, (3, 1, 1)), atol=1e-8)
        np.testing.assert_allclose(t[1, :3, 3], [.098751, .000149, -.042606], atol=1e-6)
        assert t[0, 0, 3] > t[1, 0, 3] > t[2, 0, 3]
    assert model["physically_calibrated"] is False
    assert model["uncertainty"]["physical_accuracy_bound_mm"] is None
    with pytest.raises(ValueError, match="device_version"):
        validate_tcp_usage(model, "other", "V4", True, hands=["left", "right"])


def test_gray_edge_control_supports_the_blue_background_recording():
    evidence = json.loads((ROOT / "evidence/sources/realomni_v3_recovered_geometry.json").read_text())
    sample = next(s for s in evidence["samples"] if s["path"].endswith("/00884.mcap"))
    assert sample["fitted"]["median_error_at_400px"] > 8
    for hand in sample["gray_outline_check"]:
        assert hand["visible_pad_outlines"] > 0
        assert hand["median_outline_mean_distance_px"] < min(4, hand["control_minus12_px"], hand["control_plus12_px"])
