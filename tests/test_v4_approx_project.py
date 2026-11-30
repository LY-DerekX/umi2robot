"""The shipped candidate, timing convention and resumable pipeline agree."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from umi2robot.acceptance.config import configuration_fingerprint, validate
from umi2robot.adapters.mcap import list_mcaps
from umi2robot.configuration import config_path, read_json, read_yaml, sha256_file
from umi2robot.convert.prepare import tcp_transforms
from umi2robot.geometry.tcp_contract import load_tcp_model
from umi2robot.pipeline import jobs
from umi2robot.pipeline.evidence import expected_versions
from synthetic_experiment import experiment


def test_shipped_v4_candidate_and_alignment_have_one_consistent_contract():
    cfg = jobs.load_experiment(config_path("experiments/realomni_known_v4_d984ac_approx.yaml"))
    model = load_tcp_model(cfg["source"])
    alignment = cfg["convert"]["empirical_alignment"]
    evidence = read_json(alignment["basis"])
    assert model["physically_calibrated"] is False
    assert cfg["convert"]["allow_approximate_tcp"] is True
    assert cfg["qc"]["thresholds"]["L0"]["tcp"]["allow_approximate"] is True
    with config_path("manifests/realomni_known_v4_d984ac.csv").open(newline="") as stream:
        [row] = list(csv.DictReader(stream))
    assert row["published_recording_id"] == model["recording_id"]
    assert row["sha256"] == model["source_sha256"]
    for key in ("recording_id", "device_version", "source_sha256"):
        assert model[key] == alignment[key] == evidence[key]
    offsets = alignment["offsets_ns"]
    assert offsets == evidence["alignment"]["offsets_ns"]
    # An image and its matching encoder sample must have the same effective time.
    assert offsets["image.left"] - offsets["width.left"] == -50_000_000
    assert offsets["image.right"] - offsets["width.right"] == -45_000_000
    np.testing.assert_allclose(tcp_transforms(model, np.array([0.05]))[0, :3, 3],
                               [0.094277037, -0.000628982, -0.041344078], atol=1e-6, rtol=0)
    versions = expected_versions("realomni", cfg["source"], ["V4", "unknown"])
    assert versions["tcp_params:V4"] is None and versions["tcp_params:unknown"] is None
    assert all(v != "MISSING" for v in jobs.source_dependencies(cfg["source"]).values())
    acceptance = config_path("acceptance/acc-v4-approx-0.1.yaml")
    ac = read_yaml(acceptance)
    assert not validate(ac)
    assert ac["scope"]["purpose"] == cfg["qc"]["purpose"]
    assert ac["scope"]["data"] == cfg["id"] and ac["frozen"] is False
    assert configuration_fingerprint(str(acceptance))[0]


def test_published_recording_survives_root_move_only_for_original_bytes(tmp_path):
    first_root = tmp_path / "original"
    first_root.mkdir()
    raw = first_root / "example.mcap"
    raw.write_bytes(b"fixture recording")
    manifest = tmp_path / "manifest.csv"
    published = "3b25dc72634f9ee1be72"
    manifest.write_text(f"path,sha256,published_recording_id\n{raw.name},{sha256_file(raw)},{published}\n")
    [ref] = list_mcaps(first_root, manifest)
    assert jobs._recording_id(ref) == published
    [ordinary] = list_mcaps(first_root)
    assert jobs._recording_id(ordinary) == jobs.fingerprint("mcap", str(raw), {})
    moved = first_root.rename(tmp_path / "moved")
    [ref] = list_mcaps(moved, manifest)
    assert jobs._recording_id(ref) == published
    [ordinary_after_move] = list_mcaps(moved)
    assert jobs._recording_id(ordinary_after_move) != jobs._recording_id(ordinary)
    (moved / raw.name).write_bytes(b"changed recording")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        list_mcaps(moved, manifest)


def test_published_recording_rejects_unsafe_or_colliding_identity(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    raw = root / "one.mcap"
    raw.write_bytes(b"fixture")
    digest = sha256_file(raw)
    published = "3b25dc72634f9ee1be72"
    manifest = tmp_path / "manifest.csv"
    for path, sha, rid, message in [
        (raw.name, digest, "../unsafe", "Invalid published_recording_id"),
        (raw.name, "", published, "requires a full lowercase SHA256"),
        ("../outside.mcap", digest, published, "escapes source root"),
        (str(raw), digest, published, "requires a relative path"),
    ]:
        manifest.write_text(f"path,sha256,published_recording_id\n{path},{sha},{rid}\n")
        with pytest.raises(ValueError, match=message):
            list_mcaps(root, manifest)
    other = root / "two.mcap"
    other.write_bytes(raw.read_bytes())
    manifest.write_text(f"path,sha256,published_recording_id\none.mcap,{digest},{published}\ntwo.mcap,{digest},{published}\n")
    with pytest.raises(ValueError, match="Duplicate recording ID"):
        list_mcaps(root, manifest)
    ordinary_id = jobs.fingerprint("mcap", str(other), {})
    manifest.write_text(f"path,sha256,published_recording_id\none.mcap,{digest},{ordinary_id}\ntwo.mcap,,\n")
    with pytest.raises(ValueError, match="Duplicate recording ID"):
        list_mcaps(root, manifest)


def test_model_file_resolves_relative_to_source_file_not_experiment(tmp_path):
    folder = tmp_path / "source_configs" / "params"
    folder.mkdir(parents=True)
    model = folder / "model.json"
    model.write_text('{"translation_m":[0,0,0],"rotation_xyzw":[0,0,0,1]}')
    source = folder.parent / "source.yaml"
    source.write_text("name: synthetic\ntcp_model_file: params/model.json\n")
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump({"source": str(source), "convert": {}, "qc": {},
                                    "data": {"root": str(tmp_path)}}))
    cfg = jobs.load_experiment(path)
    assert cfg["source"]["tcp_model_file"] == str(model)
    assert load_tcp_model(cfg["source"])["translation_m"] == [0, 0, 0]


def test_alignment_evidence_edit_invalidates_preparation_on_resume(tmp_path):
    path = experiment(tmp_path, episodes=1, frames=100)
    raw = read_yaml(path)
    ref = jobs.adapter_for(raw["source"]).list_recordings(raw["data"]["root"])[0]
    rid = jobs._recording_id(ref)
    basis = tmp_path / "alignment_basis.json"
    basis.write_text(json.dumps({"revision": 1}))
    raw["convert"]["empirical_alignment"] = {
        "version": "fixture-time-1", "status": "estimated_relative_alignment",
        "recording_id": rid, "device_version": "synthetic-v1", "basis": str(basis),
        "offsets_ns": {"image.right": -20_000_000},
    }
    path.write_text(yaml.safe_dump(raw))
    run = tmp_path / "run"
    first = jobs.run_experiment(str(path), run_dir=str(run), until="prepare", limit=1)
    assert first["counts"] == {"prepared": 1}
    norm = run / "normalized" / rid / "_provenance.json"
    normalized_before = sha256_file(norm)
    prep = run / "segments" / rid
    before = read_json(prep / "_provenance.json")
    before_correction = read_json(prep / "preparation.json")["empirical_alignment"]["correction_version"]
    basis.write_text(json.dumps({"revision": 2}))
    resumed = jobs.run_experiment(run_dir=str(run), until="prepare")
    assert resumed["counts"] == {"prepared": 1}
    assert sha256_file(norm) == normalized_before
    assert read_json(prep / "_provenance.json")["config_fp"] != before["config_fp"]
    assert read_json(prep / "preparation.json")["empirical_alignment"]["correction_version"] != before_correction
