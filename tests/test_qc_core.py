import pytest

from umi2robot.qc.core import (ERROR, FAIL, INSUFFICIENT, NA, PASS, WARN, CheckResult, StagePolicy, evaluate,
                                 load_policy, reasons, worst)

POLICY = StagePolicy(stage="L1", purpose="test", required=frozenset({"a", "b", "c"}), critical=frozenset({"a", "b"}),
                     na_exempt=frozenset({"c"}), diagnostic=frozenset({"d"}), version="t")


def r(i, s, fix=False):
    return CheckResult(id=i, status=s, summary=f"{i} {s}", correctable=fix)


def test_default_policy_loads_from_an_installed_package_layout(tmp_path):
    # A wheel ships configs as umi2robot/resources/configs; the QC default looked beside a
    # source checkout instead, so load_policy()/load_thresholds() failed after installation.
    import os, shutil, subprocess, sys
    from pathlib import Path
    import umi2robot
    from umi2robot.configuration import config_path
    site = tmp_path / "site"
    shutil.copytree(Path(umi2robot.__file__).parent, site / "umi2robot",
                    ignore=shutil.ignore_patterns("__pycache__", "resources"))
    shutil.copytree(config_path("qc/thresholds.yaml").parents[1], site / "umi2robot/resources/configs")
    code = "from umi2robot.qc.core import load_policy; print(load_policy('L1').version)"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(site), "PYTHONDONTWRITEBYTECODE": "1"})
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.startswith("qc-0.2+")


def all_pass(**override):
    st = {"a": PASS, "b": PASS, "c": PASS, **override}
    return [r(k, v) for k, v in st.items() if v is not None]


# 评审给出的反例：这些情况过去都会得到“可直接使用”
def test_no_results_is_not_releasable():
    v = evaluate([], POLICY)
    assert v.verdict == "incomplete" and v.decision == "hold" and v.missing == ["a", "b", "c"]


def test_missing_required_check_is_incomplete():
    v = evaluate(all_pass(c=None), POLICY)
    assert v.verdict == "incomplete" and v.missing == ["c"]


def test_required_na_needs_exemption():
    assert evaluate(all_pass(a=NA), POLICY).verdict == "incomplete"     # a 不在豁免名单
    assert evaluate(all_pass(c=NA), POLICY).verdict == "pass"           # c 在豁免名单


@pytest.mark.parametrize("status", [INSUFFICIENT, ERROR])
def test_insufficient_or_error_is_incomplete(status):
    assert evaluate(all_pass(b=status), POLICY).verdict == "incomplete"


def test_correctable_failure_is_held_not_released():
    v = evaluate([r("a", FAIL, fix=True), r("b", PASS), r("c", PASS)], POLICY)
    assert v.verdict == "fixable" and v.decision == "hold"


def test_blocking_failure_wins_over_missing():
    v = evaluate([r("a", FAIL)], POLICY)
    assert v.verdict == "fail" and v.decision == "drop"


def test_noncritical_failure_is_warning():
    v = evaluate(all_pass(c=FAIL), POLICY)
    assert v.verdict == "warn" and v.decision == "release" and v.warnings


def test_diagnostics_never_gate():
    v = evaluate(all_pass() + [r("d", FAIL), r("x", ERROR)], POLICY)
    assert v.verdict == "pass" and len(v.diagnostics) == 2


def test_duplicate_results_are_rejected():
    with pytest.raises(ValueError):
        evaluate(all_pass() + [r("a", PASS)], POLICY)


def test_policy_must_be_consistent():
    with pytest.raises(ValueError):
        StagePolicy("L1", "t", frozenset(), frozenset(), frozenset(), frozenset(), "t")
    with pytest.raises(ValueError):
        StagePolicy("L1", "t", frozenset({"a"}), frozenset({"z"}), frozenset(), frozenset(), "t")
    with pytest.raises(ValueError):
        StagePolicy("L1", "t", frozenset({"a"}), frozenset(), frozenset(), frozenset({"a"}), "t")


def test_reasons_and_worst():
    v = evaluate([r("a", FAIL), r("c", WARN)], POLICY)
    assert reasons(v)[0].startswith("a")
    assert worst(["pass", "fixable", "warn"]) == "fixable"
    assert worst([]) == "incomplete"


def test_policy_file_loads_for_every_stage():
    for stage in ("L0", "L1", "L2"):
        p = load_policy(stage)
        assert p.required and p.version.startswith("qc-0.2+")


# 第二轮评审反例：必需检查只给“信息”，过去会被当成通过
def test_info_on_required_check_is_not_a_pass():
    from umi2robot.qc.core import INFO
    v = evaluate(all_pass(a=INFO), POLICY)
    assert v.verdict == "incomplete" and v.decision == "hold" and v.insufficient == ["a"]


def test_info_on_real_l1_policy():
    from umi2robot.qc.core import INFO
    p = load_policy("L1")
    res = [CheckResult(c, INFO if c == "l1_values" else PASS, "") for c in sorted(p.required)]
    assert evaluate(res, p).verdict == "incomplete"
