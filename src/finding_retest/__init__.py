"""finding_retest: decide whether a published finding about AI models has expired on the models you use,
and plan how many test items a retest needs before its verdict means anything.

Version 0.1.0, prototype. From the Agentic Evals case study of December 11, 2026 (our own simulations,
not peer reviewed).

What it does
  Given the value a paper reported (reference), the value that would mean no effect (null) and your
  retest result on each model, it computes each model's relative effect e = (y - null) / (reference - null)
  with its standard error, and gives two verdicts:
    * point_verdict: the rule of Queen and Zou (2026). A model is in the expiration zone when its point
      estimate e <= 0.2; the finding is "expired" when at least two models, and at least half of the
      models, are in the zone; otherwise "not expired".
    * interval_verdict: the same count, but a model counts as in the zone only when its one-sided upper
      bound e + z * se <= 0.2, and as out of the zone only when its lower bound e - z * se > 0.2. The
      verdict is "expired", "not expired" or "undetermined" when the intervals cannot decide.
  It also reports, from the precision of your data, the chance that the point rule would call the finding
  expired if it truly kept 10% of its effect (should be high) or 50% (should be low). When a model's
  standard error is 0, a rate is 0 or 1, or a model has fewer than about 30 items (per condition), the
  observed standard error is not trusted: for that model's interval and for the reliability statement
  the tool uses the larger of the observed standard error and the standard error the counts would have
  at the cut-off (as plan_items computes it), and warns. For a contrast whose condition-a rate is 0 or 1,
  that rate is first moved half a count away from 0 or 1 so its variance is not zero. When the standard
  error at the cut-off cannot be computed (a value given with a standard error of 0), the tool states no
  reliability, marks that model undetermined and returns an interval verdict of "undetermined".
  plan_items() returns the smallest number of items per model (per condition for a contrast) for which
  the point rule detects a finding that kept 10% of its effect at least 90% of the time and calls a
  finding that kept 50% expired at most 5% of the time. Below about 30 items it issues a
  RoughPlanWarning: treat such a size as a lower bound.

When to trust it
  * Your retest measures the same quantity as the paper, on items scored independently, and you give
    either counts (successes and trials) or a standard error you trust (for paired designs, give the
    paired standard error; the count formulas assume independent samples and overstate it).
  * The normal approximation holds: in the case study its predictions were within 7.5 points of
    binomial simulation at 25 items per condition and within 4.1 points from 50 items up.
When not to trust it
  * Counts of 0 or of all trials give an observed standard error of 0, and small counts give an
    unreliable one; the tool uses the larger of it and the standard error at the cut-off and warns.
    Even so, results under about 30 items are rough.
  * The interval verdict judges each model on its own one-sided 95% bound and never pools evidence
    across models; with several models it can abstain where pooled data would decide (case study round 3).
  * It says nothing about why a finding changed: patching against a published test, memorized items, or
    a real change in behavior all look the same. Retest on freshly written items as well.
  * The 0.2 cut-off and the "half of the models" count are conventions from one paper, not error rates.
  * Models that differ from one another are treated as independent noisy measurements of one effect;
    the case study did not test panels whose true effects differ by model.

Usage
  from finding_retest import assess, plan_items
  rep = assess(reference=0.55, null=0.0,
               models={"model-a": {"successes": 3, "trials": 120},
                       "model-b": {"successes": 9, "trials": 120},
                       "model-c": {"value": 0.04, "se": 0.02}})
  print(rep.summary())
  plan_items(reference=0.157, null=0.0, n_models=3, kind="contrast", base=0.75)   # 1140 per condition

  Contrast results take {"successes_a", "trials_a", "successes_b", "trials_b"}: the effect is rate a minus
  rate b, in the same direction as the reference.

  Command line, on a CSV with a model column and either value,se or successes,trials or
  successes_a,trials_a,successes_b,trials_b:
    python finding_retest.py retest.csv --reference 0.55 --null 0
    python finding_retest.py --plan --reference 0.157 --null 0 --models 3 --kind contrast --base 0.75
"""
import csv
import json
import math
import sys
import warnings
from dataclasses import dataclass, field

__version__ = "0.1.0"
CUT = 0.2
Z = 1.645


def _ncdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def needed(n_models):
    """Models in the zone needed to call a finding expired: at least two and at least half."""
    return max(2, -(-n_models // 2))


def p_expired(e_true, se, n_models, cut=CUT):
    """Chance that the point rule calls a finding expired when every model's true relative effect is
    e_true and each is measured with standard error se (normal approximation)."""
    if se < 0 or n_models < 1:
        raise ValueError("se must be >= 0 and n_models >= 1")
    pz = (1.0 if e_true <= cut else 0.0) if se == 0 else _ncdf((cut - e_true) / se)
    need = needed(n_models)
    return float(sum(math.comb(n_models, k) * pz ** k * (1 - pz) ** (n_models - k)
                     for k in range(need, n_models + 1)))


def _num(x, name):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {x!r}")
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    return v


def _count(r, s_key, t_key, name):
    s, t = _num(r[s_key], f"{name}.{s_key}"), _num(r[t_key], f"{name}.{t_key}")
    if t <= 0 or s < 0 or s > t or s != int(s) or t != int(t):
        raise ValueError(f"{name}: need whole numbers with 0 <= {s_key} <= {t_key} and {t_key} > 0")
    return s / t, t


def measure(r, name):
    """(value, se, warning, info) for one model's result dictionary. info holds the counts (or None for a
    value with a standard error), so assess() can compute the standard error implied at the cut-off."""
    if not isinstance(r, dict):
        raise ValueError(f"{name}: result must be a dict")
    keys = set(r)
    if {"successes_a", "trials_a", "successes_b", "trials_b"} <= keys:
        pa, na = _count(r, "successes_a", "trials_a", name)
        pb, nb = _count(r, "successes_b", "trials_b", name)
        se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
        warn = (f"{name}: a rate of 0 or 1 makes the standard error too small; the tool uses the larger of it and "
                "the standard error at the cut-off") if {pa, pb} & {0.0, 1.0} else None
        return pa - pb, se, warn, {"kind": "contrast", "base": pa, "na": na, "nb": nb}
    if {"successes", "trials"} <= keys:
        q, n = _count(r, "successes", "trials", name)
        warn = (f"{name}: a rate of 0 or 1 gives a standard error of 0; the tool uses the standard error at the "
                "cut-off instead") if q in (0.0, 1.0) else None
        return q, math.sqrt(q * (1 - q) / n), warn, {"kind": "rate", "n": n}
    if {"value", "se"} <= keys:
        v, se = _num(r["value"], f"{name}.value"), _num(r["se"], f"{name}.se")
        if se < 0:
            raise ValueError(f"{name}: se must be >= 0")
        return v, se, None, None
    raise ValueError(f"{name}: give value and se, successes and trials, or successes_a, trials_a, successes_b, trials_b")


SMALL = 30   # items per model (per condition) below which normal-approximation statements are rough


def _se_e_at_cut(info, reference, null, cut=CUT):
    """Standard error of the relative effect that a model measured with these counts would have if its true
    relative effect sat at the cut-off (what plan_items uses). None when it cannot be computed. For a contrast,
    the observed condition-a rate is the base; a base of 0 or 1 (and a cut-off rate of 0 or 1) is moved half a
    count inward (0.5 / n from the edge) so that its variance is not zero."""
    if info is None:
        return None
    scale = reference - null
    if info["kind"] == "rate":
        q = null + cut * scale
        if not 0 <= q <= 1:
            return None
        return math.sqrt(q * (1 - q) / info["n"]) / abs(scale)
    q2 = info["base"] - cut * scale
    if not 0 <= q2 <= 1:
        return None
    b = min(max(info["base"], 0.5 / info["na"]), 1 - 0.5 / info["na"])
    q2 = min(max(q2, 0.5 / info["nb"]), 1 - 0.5 / info["nb"])
    return math.sqrt(b * (1 - b) / info["na"] + q2 * (1 - q2) / info["nb"]) / abs(scale)


@dataclass
class Report:
    reference: float
    null: float
    models: list
    point_verdict: str
    interval_verdict: str
    in_zone: int
    needed: int
    chance_detect_e10: object      # float, or None when reliability cannot be stated
    chance_false_e50: object
    warnings: list = field(default_factory=list)

    def to_dict(self):
        d = dict(self.__dict__)
        d["tool"] = f"finding_retest {__version__}"
        return d

    def summary(self):
        lines = [f"finding_retest {__version__}: reference {self.reference:g}, null {self.null:g}, {len(self.models)} models",
                 f"  point verdict (Queen and Zou rule): {self.point_verdict} ({self.in_zone} of {len(self.models)} in the zone; {self.needed} needed)",
                 f"  interval verdict: {self.interval_verdict}"]
        if self.chance_detect_e10 is None:
            lines.append("  reliability of the point verdict: not stated (see warnings)")
        else:
            lines.append(f"  with this precision the point rule would catch a finding that kept 10% of its effect "
                         f"{100 * self.chance_detect_e10:.0f}% of the time, and wrongly expire one that kept 50% "
                         f"{100 * self.chance_false_e50:.0f}% of the time")
        for m in self.models:
            lines.append(f"  {m['model']}: e = {m['e']:.2f} (se {m['se_e']:.2f}, {m['zone']})")
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def assess(reference, null, models, cut=CUT, z=Z):
    """Relative effects and verdicts for one finding. models: {name: result dict} or a list of
    (name, result dict) pairs."""
    reference, null = _num(reference, "reference"), _num(null, "null")
    if reference == null:
        raise ValueError("reference and null must differ")
    items = list(models.items()) if isinstance(models, dict) else list(models)
    if not items:
        raise ValueError("give at least one model")
    names = [str(n) for n, _ in items]
    if len(set(names)) != len(names):
        raise ValueError("model names must be unique")
    scale = reference - null
    rows, warns = [], []
    small, unknown = False, False
    for name, r in items:
        y, se, w, info = measure(r, str(name))
        if w:
            warns.append(w)
        e, se_e = (y - null) / scale, se / abs(scale)
        at_cut = _se_e_at_cut(info, reference, null, cut)
        tiny = info is not None and min(info.get("n", math.inf), info.get("na", math.inf),
                                        info.get("nb", math.inf)) < SMALL
        small = small or tiny
        flagged = tiny or se_e == 0 or w is not None   # observed standard error not trusted
        if flagged and at_cut is not None:
            se_e = max(se_e, at_cut)   # the larger of the observed and the cut-off standard error
        if flagged and at_cut is None:
            unknown = True             # precision cannot be judged: no interval verdict for this model
            zone = "undetermined"
        elif e + z * se_e <= cut:
            zone = "in zone"
        elif e - z * se_e > cut:
            zone = "out of zone"
        else:
            zone = "undetermined"
        rows.append({"model": str(name), "value": y, "se": se, "e": e, "se_e": se_e,
                     "point_in_zone": e <= cut, "zone": zone})
    m = len(rows)
    need = needed(m)
    k = sum(r["point_in_zone"] for r in rows)
    k_in = sum(r["zone"] == "in zone" for r in rows)
    k_out = sum(r["zone"] == "out of zone" for r in rows)
    point = "expired" if k >= need else "not expired"
    if unknown:
        interval = "undetermined"
    elif k_in >= need:
        interval = "expired"
    elif m - k_out < need:
        interval = "not expired"
    else:
        interval = "undetermined"
    if m < 2:
        warns.append("one model can never meet the expiry rule (it needs at least two); the verdict is always not expired")
    if small:
        warns.append(f"fewer than {SMALL} items per model (per condition) for at least one model: the normal "
                     "approximation is rough and the verdicts and reliability statements are rough")
    det = fal = None
    if unknown:
        warns.append("cannot state how reliable the point verdict is: a standard error is 0 or the counts are "
                     "tiny, and the standard error at the cut-off cannot be computed from the inputs given; "
                     "the interval verdict is undetermined; treat both verdicts as too imprecise to rely on")
    else:
        # se_e already holds, for every model whose observed standard error is not trusted, the larger of the
        # observed standard error and the one implied at the cut-off (as plan_items computes it).
        typical = sorted(r["se_e"] for r in rows)[m // 2]
        det, fal = p_expired(0.1, typical, m, cut), p_expired(0.5, typical, m, cut)
        if det < 0.9 or fal > 0.05:
            warns.append("the data are too imprecise for the point verdict to be reliable; see plan_items()")
    return Report(reference, null, rows, point, interval, k, need, det, fal, warns)


class RoughPlanWarning(UserWarning):
    """plan_items() returned fewer than about 30 items per model, where the normal approximation is rough."""


def _se_e_planned(kind, e_true, n, reference, null, base):
    scale = abs(reference - null)
    if kind == "rate":
        q = null + e_true * (reference - null)
        if not 0 <= q <= 1:
            raise ValueError("for kind 'rate', reference and null must be rates between 0 and 1")
        return math.sqrt(q * (1 - q) / n) / scale
    q2 = base - e_true * (reference - null)
    if not 0 <= q2 <= 1:
        raise ValueError("base minus the effect must stay between 0 and 1")
    return math.sqrt(base * (1 - base) / n + q2 * (1 - q2) / n) / scale


def plan_items(reference, null, n_models, kind="rate", base=None, lo=0.1, hi=0.5, detect=0.9, false=0.05,
               cap=10 ** 7):
    """Smallest items per model (per condition for a contrast) for the point rule to detect a finding that
    kept `lo` of its effect with chance >= detect and to expire one that kept `hi` with chance <= false.
    Returns None when even `cap` items do not suffice. Issues a RoughPlanWarning when the answer is below
    about 30 items, where the normal approximation behind it is rough (check by simulation or add items)."""
    reference, null = _num(reference, "reference"), _num(null, "null")
    if reference == null:
        raise ValueError("reference and null must differ")
    if kind not in ("rate", "contrast"):
        raise ValueError("kind must be 'rate' or 'contrast'")
    if kind == "rate" and not (0 <= reference <= 1 and 0 <= null <= 1):
        raise ValueError("for kind 'rate', reference and null must be rates between 0 and 1")
    if kind == "contrast":
        if base is None:
            raise ValueError("a contrast needs base, the rate in condition a")
        base = _num(base, "base")
        if not 0 <= base <= 1:
            raise ValueError("base must be between 0 and 1")
    if not isinstance(n_models, int) or isinstance(n_models, bool) or n_models < 2:
        raise ValueError("n_models must be a whole number >= 2 (one model can never meet the rule)")
    if not (lo < CUT < hi):
        raise ValueError("lo must be below 0.2 and hi above it")

    def ok(n):
        return (p_expired(lo, _se_e_planned(kind, lo, n, reference, null, base), n_models) >= detect and
                p_expired(hi, _se_e_planned(kind, hi, n, reference, null, base), n_models) <= false)

    a, b = 1, 4
    while not ok(b):
        a, b = b, b * 2
        if b > cap:
            return None
    while b - a > 1:
        mid = (a + b) // 2
        if ok(mid):
            b = mid
        else:
            a = mid
    if b < SMALL:
        warnings.warn(f"plan_items: {b} items per model is below about {SMALL}, where the normal approximation "
                      "is rough; treat it as a lower bound and check by simulation", RoughPlanWarning, stacklevel=2)
    return b


def _read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "model" not in rows[0]:
        raise ValueError("the CSV needs a header with a model column")
    out = []
    for r in rows:
        d = {k.strip(): v for k, v in r.items() if k and k.strip() != "model" and v not in (None, "")}
        out.append((r["model"], d))
    return out


def cli(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Has a published finding expired on your models?")
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--reference", type=float, required=True)
    ap.add_argument("--null", type=float, required=True)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--models", type=int, default=3)
    ap.add_argument("--kind", default="rate")
    ap.add_argument("--base", type=float)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.plan:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RoughPlanWarning)
                n = plan_items(a.reference, a.null, a.models, a.kind, a.base)
            notes = [str(w.message) for w in caught if issubclass(w.category, RoughPlanWarning)]
            if a.json:
                print(json.dumps({"items_per_model": n, "warnings": notes}))
            else:
                print(f"items per model{' per condition' if a.kind == 'contrast' else ''}: {n}")
                for t in notes:
                    print(f"  warning: {t}")
            return 0
        if not a.csv:
            ap.error("give a CSV, or --plan")
        rep = assess(a.reference, a.null, _read_csv(a.csv))
        print(json.dumps(rep.to_dict(), indent=1) if a.json else rep.summary())
        return 0
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
