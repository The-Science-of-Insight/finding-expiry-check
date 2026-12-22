"""Tests for finding_retest: it must reproduce the case study's rules and planned sample sizes exactly.

Run: python test_finding_retest.py   (or pytest)"""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

inv = load_study()
import finding_expiry_check as fr

HERE = os.path.dirname(os.path.abspath(__file__))


def test_plan_reproduces_round4():
    res = json.load(open(os.path.join(HERE, "results.json")))["results"]["R4"]
    for kind, f in inv.FINDINGS.items():
        for m in (2, 3, 8):
            got = fr.plan_items(f["p"], f["d"], m, kind=f["type"], base=f.get("base"))
            assert got == inv.plan_n(kind, m) == res[kind][f"N{m}"]["n"], (kind, m, got)
    assert fr.plan_items(0.157, 0.0, 3, kind="contrast", base=0.75) == 1140


def test_p_expired_and_se_match_investigation():
    for e in (0.0, 0.1, 0.3, 0.5, 1.0):
        for se in (0.0, 0.05, 0.2, 0.4):
            for m in (2, 3, 8):
                assert abs(fr.p_expired(e, se, m) - inv.p_expired(e, se, m)) < 1e-12
    for kind, f in inv.FINDINGS.items():
        for n in (25, 400):
            assert abs(fr._se_e_planned(f["type"], 0.5, n, f["p"], f["d"], f.get("base")) - inv.se_e(kind, 0.5, n)) < 1e-12


def test_verdicts_match_round3_claim_by_claim():
    rng = np.random.default_rng(5)
    for m in (2, 3, 8):
        for se in (0.05, 0.2):
            for e_true in (0.1, 0.3, 0.5):
                e = e_true + se * rng.standard_normal((60, m))
                three, point = inv.three_way(e, se), inv.point_rule(e)
                for i in range(60):
                    # a reference of 1 and null of 0 make value equal to relative effect
                    rep = fr.assess(1.0, 0.0, {f"m{j}": {"value": e[i, j], "se": se} for j in range(m)})
                    assert rep.point_verdict == ("expired" if point[i] else "not expired")
                    assert rep.interval_verdict == {1: "expired", 0: "not expired", -1: "undetermined"}[three[i]]


def test_counts_and_contrasts():
    rep = fr.assess(0.55, 0.0, {"a": {"successes": 3, "trials": 120}, "b": {"successes": 9, "trials": 120},
                                "c": {"value": 0.30, "se": 0.02}})
    assert abs(rep.models[0]["e"] - (3 / 120) / 0.55) < 1e-12
    assert rep.point_verdict == "expired" and rep.in_zone == 2 and rep.needed == 2
    assert "point verdict" in rep.summary() and rep.to_dict()["tool"].startswith("finding_retest")
    # contrast in the reference's direction; a reference below the null works too
    rep = fr.assess(0.157, 0.0, {"x": {"successes_a": 75, "trials_a": 100, "successes_b": 70, "trials_b": 100},
                                 "y": {"successes_a": 75, "trials_a": 100, "successes_b": 74, "trials_b": 100}})
    assert abs(rep.models[0]["e"] - 0.05 / 0.157) < 1e-12
    assert rep.interval_verdict == "undetermined" and rep.warnings   # 100 items is too few
    rep = fr.assess(-0.3, 0.0, {"a": {"value": -0.29, "se": 0.01}, "b": {"value": -0.31, "se": 0.01}})
    assert rep.point_verdict == "not expired" and rep.interval_verdict == "not expired"


def test_rejects_bad_input():
    bad = [lambda: fr.assess(0.5, 0.5, {"a": {"value": 0.1, "se": 0.1}}),
           lambda: fr.assess(0.5, 0.0, {}),
           lambda: fr.assess(0.5, 0.0, {"a": {"value": 0.1}}),
           lambda: fr.assess(0.5, 0.0, {"a": {"value": 0.1, "se": -1}}),
           lambda: fr.assess(0.5, 0.0, {"a": {"successes": 5, "trials": 3}}),
           lambda: fr.assess(0.5, 0.0, {"a": {"successes": 1.5, "trials": 3}}),
           lambda: fr.assess(0.5, 0.0, {"a": {"value": "x", "se": 0.1}}),
           lambda: fr.assess(0.5, 0.0, {"a": {"value": float("nan"), "se": 0.1}}),
           lambda: fr.assess(0.5, 0.0, [("a", {"value": 0, "se": 0}), ("a", {"value": 0, "se": 0})]),
           lambda: fr.plan_items(0.5, 0.0, 1),
           lambda: fr.plan_items(0.5, 0.0, 3, kind="ratio"),
           lambda: fr.plan_items(0.157, 0.0, 3, kind="contrast"),
           lambda: fr.plan_items(1.5, 0.0, 3),
           lambda: fr.p_expired(0.1, -0.1, 3)]
    for f in bad:
        try:
            f()
        except ValueError:
            continue
        raise AssertionError("accepted bad input")
    rep = fr.assess(0.55, 0.0, {"a": {"successes": 0, "trials": 50}})
    assert any("two" in w for w in rep.warnings) and any("standard error of 0" in w for w in rep.warnings)


def test_zero_and_tiny_counts_do_not_overstate_reliability():
    # zero counts: the observed standard error is 0, so reliability comes from the standard error at the cut-off
    rep = fr.assess(0.55, 0.0, {"a": {"successes": 0, "trials": 50}, "b": {"successes": 0, "trials": 50}})
    at_cut = (0.11 * 0.89 / 50) ** 0.5 / 0.55
    assert all(abs(m["se_e"] - at_cut) < 1e-12 for m in rep.models)
    assert abs(rep.chance_detect_e10 - fr.p_expired(0.1, at_cut, 2)) < 1e-12
    assert rep.chance_detect_e10 < 0.9 and any("too imprecise" in w for w in rep.warnings)
    # a value given with a standard error of 0: reliability is not stated, with a warning
    rep = fr.assess(0.55, 0.0, {"a": {"value": 0.0, "se": 0.0}, "b": {"value": 0.0, "se": 0.0}})
    assert rep.chance_detect_e10 is None and rep.chance_false_e50 is None
    assert any("cannot state" in w for w in rep.warnings) and "not stated" in rep.summary()
    # tiny counts: warned as rough, and the interval no longer claims certainty
    rep = fr.assess(0.55, 0.0, {"a": {"successes": 0, "trials": 5}, "b": {"successes": 0, "trials": 5}})
    assert rep.interval_verdict == "undetermined" and any("rough" in w for w in rep.warnings)
    # a contrast with one rate at 1
    rep = fr.assess(0.157, 0.0, {"x": {"successes_a": 40, "trials_a": 40, "successes_b": 39, "trials_b": 40},
                                 "y": {"successes_a": 40, "trials_a": 40, "successes_b": 40, "trials_b": 40}})
    assert all(m["se_e"] > 0 for m in rep.models) and any("too imprecise" in w for w in rep.warnings)
    # ample counts away from 0 and 1 keep the observed standard error and no rough warning
    rep = fr.assess(0.55, 0.0, {"a": {"successes": 30, "trials": 300}, "b": {"successes": 20, "trials": 300}})
    assert not any("rough" in w or "cannot" in w for w in rep.warnings)
    assert abs(rep.models[0]["se_e"] - (0.1 * 0.9 / 300) ** 0.5 / 0.55) < 1e-12


def test_small_counts_use_the_larger_standard_error():
    # 1 of 25 on two models: the observed standard error alone would give a confident 'expired' interval
    # verdict; with fewer than 30 items the tool uses the larger of it and the cut-off standard error
    obs = (0.04 * 0.96 / 25) ** 0.5 / 0.55
    at_cut = (0.11 * 0.89 / 25) ** 0.5 / 0.55
    assert (0.04 / 0.55) + 1.645 * obs <= 0.2 < (0.04 / 0.55) + 1.645 * at_cut
    rep = fr.assess(0.55, 0.0, {"a": {"successes": 1, "trials": 25}, "b": {"successes": 1, "trials": 25}})
    assert rep.interval_verdict == "undetermined"
    assert all(abs(m["se_e"] - at_cut) < 1e-12 and m["zone"] == "undetermined" for m in rep.models)
    assert abs(rep.chance_detect_e10 - fr.p_expired(0.1, at_cut, 2)) < 1e-12
    # the observed standard error is kept when it is the larger one
    rep = fr.assess(0.55, 0.0, {"a": {"successes": 12, "trials": 25}, "b": {"successes": 12, "trials": 25}})
    assert abs(rep.models[0]["se_e"] - (0.48 * 0.52 / 25) ** 0.5 / 0.55) < 1e-12


def test_contrast_base_of_0_or_1_keeps_its_variance():
    # condition-a rate 40 of 40: the base is moved half a count inward, so its variance is not dropped
    got = fr._se_e_at_cut({"kind": "contrast", "base": 1.0, "na": 40, "nb": 40}, 0.157, 0.0)
    b, q2 = 1 - 0.5 / 40, 1 - 0.2 * 0.157
    assert abs(got - ((b * (1 - b) + q2 * (1 - q2)) / 40) ** 0.5 / 0.157) < 1e-12
    assert got > (q2 * (1 - q2) / 40) ** 0.5 / 0.157
    # a base away from 0 and 1 is unchanged, so the planner and the tool agree
    got = fr._se_e_at_cut({"kind": "contrast", "base": 0.75, "na": 400, "nb": 400}, 0.157, 0.0)
    assert abs(got - fr._se_e_planned("contrast", 0.2, 400, 0.157, 0.0, 0.75)) < 1e-12


def test_value_with_zero_se_is_undetermined():
    for v in (0.0, 0.5):
        rep = fr.assess(0.55, 0.0, {"a": {"value": v, "se": 0.0}, "b": {"value": v, "se": 0.0},
                                    "c": {"value": v, "se": 0.0}})
        assert rep.interval_verdict == "undetermined" and rep.chance_detect_e10 is None
        assert all(m["zone"] == "undetermined" for m in rep.models)
    # one such model among well-measured ones still blocks a confident interval verdict
    rep = fr.assess(0.55, 0.0, {"a": {"value": 0.0, "se": 0.01}, "b": {"value": 0.0, "se": 0.01},
                                "c": {"value": 0.0, "se": 0.0}})
    assert rep.interval_verdict == "undetermined" and any("cannot state" in w for w in rep.warnings)


def test_plan_warns_when_rough():
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert fr.plan_items(0.55, 0.0, 8) == 6
        assert any(issubclass(w.category, fr.RoughPlanWarning) for w in caught)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert fr.plan_items(0.157, 0.0, 3, kind="contrast", base=0.75) == 1140
        assert not any(issubclass(w.category, fr.RoughPlanWarning) for w in caught)


def test_cli():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.csv")
        with open(p, "w") as f:
            f.write("model,successes,trials\na,2,200\nb,4,200\nc,60,200\n")
        out = subprocess.run([sys.executable, fr.__file__, p, "--reference", "0.55",
                              "--null", "0", "--json"], capture_output=True, text=True)
        assert out.returncode == 0 and json.loads(out.stdout)["point_verdict"] == "expired"
        out = subprocess.run([sys.executable, fr.__file__, "--plan", "--reference", "0.157",
                              "--null", "0", "--models", "3", "--kind", "contrast", "--base", "0.75"],
                             capture_output=True, text=True)
        assert out.returncode == 0 and "1140" in out.stdout and "warning" not in out.stdout
        out = subprocess.run([sys.executable, fr.__file__, "--plan", "--reference", "0.55",
                              "--null", "0", "--models", "8", "--json"], capture_output=True, text=True)
        assert out.returncode == 0 and json.loads(out.stdout)["warnings"]
        out = subprocess.run([sys.executable, fr.__file__, p, "--reference", "0.5",
                              "--null", "0.5"], capture_output=True, text=True)
        assert out.returncode == 2 and "differ" in out.stderr


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for f in fns:
        try:
            f()
            passed += 1
            print("ok  ", f.__name__)
        except Exception as exc:
            print("FAIL", f.__name__, repr(exc))
    print(f"{passed} passed, {len(fns) - passed} failed")
    sys.exit(0 if passed == len(fns) else 1)
