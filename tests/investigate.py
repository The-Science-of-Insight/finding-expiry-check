"""Active synthesis: our own investigation for Agentic Evals, issue 21 (2026-12-11), bounded at four rounds.

Candidate: "Published findings, techniques, detectors and trained judges lose ground as models turn over"
(theme finding-durability; Queen and Zou, 2612.14811). Our own simulations, not peer reviewed, not evidence
for the theme's grade.

Opening question: when a team retests a published finding on a handful of current models with the small
samples a cheap retest affords, how far can it trust the expired verdict that the per-model point-estimate
rule gives, and what would make that verdict reliable? Each round's question was chosen after reading the
previous round's result; every round is reported.

The expiry rule follows Queen and Zou: a model's relative effect is e = (y - d) / (p - d), where p is the
published value and d the no-effect value; a model is in the expiration zone when its point estimate
e <= 0.2; a finding is expired when at least two models, and at least half of the recent models, are in it.

Run everything:   python investigate.py
Run one round:    python investigate.py R3
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)
"""
import json, math, sys, time
import numpy as np

SEED, SCALE = 20261211, 1.0
N_RECENT = 8
FINDINGS = {"rate": {"type": "rate", "p": 0.55, "d": 0.0},
            "contrast": {"type": "contrast", "p": 0.157, "d": 0.0, "base": 0.75},
            "small_contrast": {"type": "contrast", "p": 0.046, "d": 0.0, "base": 0.5}}
R1_KINDS = ("rate", "contrast")


def reps(n):
    return max(50, int(n * SCALE))


def measure(rng, kind, e_true, n, shape):
    """Measured relative effect e for each simulated model: shape (sims, models)."""
    f = FINDINGS[kind]
    if f["type"] == "rate":
        prob = np.clip(f["d"] + e_true * (f["p"] - f["d"]), 0, 1)
        y = rng.binomial(n, prob, size=shape) / n
        return (y - f["d"]) / (f["p"] - f["d"])
    a = rng.binomial(n, f["base"], size=shape) / n
    b = rng.binomial(n, np.clip(f["base"] - e_true * f["p"], 0, 1), size=shape) / n
    return (a - b) / f["p"]


def point_rule(e, cut=0.2):
    k = (e <= cut).sum(axis=1)
    m = e.shape[1]
    return (k >= 2) & (2 * k >= m)


def r1(rng):
    out = {}
    sims = reps(2000)
    for kind in R1_KINDS:
        out[kind] = {}
        for n in (25, 50, 100, 200, 400):
            row = {}
            for e_true in (0.0, 0.1, 0.5, 1.0):
                e = measure(rng, kind, e_true, n, (sims, N_RECENT))
                row[f"e{int(e_true*100)}"] = float(point_rule(e).mean())
            out[kind][f"n{n}"] = row
    return out


def ncdf(z):
    z = np.asarray(z, dtype=float)
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def se_e(kind, e_true, n):
    """Standard error of one model's measured relative effect, before any data are collected."""
    f = FINDINGS[kind]
    if f["type"] == "rate":
        q = f["d"] + e_true * (f["p"] - f["d"])
        return math.sqrt(q * (1 - q) / n) / abs(f["p"] - f["d"])
    q2 = f["base"] - e_true * f["p"]
    return math.sqrt(f["base"] * (1 - f["base"]) / n + q2 * (1 - q2) / n) / abs(f["p"])


def p_expired(e_true, se, n_models, cut=0.2):
    """Normal-approximation chance that the point rule calls the finding expired."""
    pz = (1.0 if e_true <= cut else 0.0) if se == 0 else float(ncdf((cut - e_true) / se))
    need = max(2, -(-n_models // 2))
    return float(sum(math.comb(n_models, k) * pz ** k * (1 - pz) ** (n_models - k) for k in range(need, n_models + 1)))


def r2(rng):
    out = {"check": {}, "grid": {}}
    r1res = r1(np.random.default_rng([SEED, 1]))   # the same draws as the reported R1
    diffs, big = [], []
    for kind in R1_KINDS:
        for n in (25, 50, 100, 200, 400):
            for e_true in (0.0, 0.1, 0.5, 1.0):
                pred = p_expired(e_true, se_e(kind, e_true, n), N_RECENT)
                diffs.append(abs(pred - r1res[kind][f"n{n}"][f"e{int(e_true*100)}"]))
                if n >= 50:
                    big.append(diffs[-1])
    out["check"]["max_abs_diff"] = float(max(diffs))
    out["check"]["max_abs_diff_n50plus"] = float(max(big))
    out["check"]["mean_abs_diff"] = float(np.mean(diffs))
    out["check"]["se_contrast_n100_e50"] = se_e("contrast", 0.5, 100)
    out["check"]["se_rate_n25_e50"] = se_e("rate", 0.5, 25)
    sims = reps(4000)
    for m in (2, 3, 8):
        out["grid"][f"N{m}"] = {}
        for se in (0.05, 0.1, 0.2, 0.3, 0.4):
            row = {}
            for e_true in (0.1, 0.3, 0.5, 1.0):
                e = e_true + se * rng.standard_normal((sims, m))
                row[f"e{int(e_true*100)}"] = float(point_rule(e).mean())
            out["grid"][f"N{m}"][f"se{int(se*100)}"] = row
    return out


def three_way(e, se, cut=0.2, z=1.645):
    """Interval-aware verdict per simulated claim: 1 expired, 0 not expired, -1 undetermined."""
    m = e.shape[1]
    need = max(2, -(-m // 2))
    k_in = (e + z * se <= cut).sum(axis=1)
    k_out = (e - z * se > cut).sum(axis=1)
    v = np.full(e.shape[0], -1)
    v[k_in >= need] = 1
    v[(k_in < need) & (m - k_out < need)] = 0
    return v


def r3(rng):
    out = {}
    sims = reps(4000)
    for m in (2, 3, 8):
        out[f"N{m}"] = {}
        for se in (0.05, 0.1, 0.2, 0.3, 0.4):
            row = {}
            for e_true in (0.1, 0.3, 0.5):
                e = e_true + se * rng.standard_normal((sims, m))
                truth = 1 if e_true <= 0.2 else 0
                v = three_way(e, se)
                pr = point_rule(e).astype(int)
                row[f"e{int(e_true*100)}"] = {"wrong": float(((v >= 0) & (v != truth)).mean()),
                                               "undetermined": float((v < 0).mean()),
                                               "point_wrong": float((pr != truth).mean())}
            out[f"N{m}"][f"se{int(se*100)}"] = row
    cells = [c for g in out.values() for row in g.values() for c in row.values()]
    out["max_wrong"] = max(c["wrong"] for c in cells)
    out["max_point_wrong"] = max(c["point_wrong"] for c in cells)
    return out


def meets(kind, n, m, lo=0.1, hi=0.5, detect=0.9, false=0.05):
    return p_expired(lo, se_e(kind, lo, n), m) >= detect and p_expired(hi, se_e(kind, hi, n), m) <= false


def plan_n(kind, m, cap=10 ** 6):
    """Smallest items per model (per condition for a contrast) meeting the bar, by doubling then bisection."""
    lo, hi = 1, 4
    while not meets(kind, hi, m):
        lo, hi = hi, hi * 2
        if hi > cap:
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if meets(kind, mid, m):
            hi = mid
        else:
            lo = mid
    return hi


def r4(rng):
    out = {}
    sims = reps(4000)
    worst = 0.0
    for kind in FINDINGS:
        out[kind] = {}
        for m in (2, 3, 8):
            n = plan_n(kind, m)
            d10 = float(point_rule(measure(rng, kind, 0.1, n, (sims, m))).mean())
            f50 = float(point_rule(measure(rng, kind, 0.5, n, (sims, m))).mean())
            worst = max(worst, 0.9 - d10, f50 - 0.05)
            out[kind][f"N{m}"] = {"n": n, "detect_e10": d10, "expired_e50": f50,
                                  "se_e10": se_e(kind, 0.1, n)}
            # Added after independent review 3, after the run: the predicted chance (normal approximation,
            # no new random draws) that a finding keeping 30% of its effect, just above the cut-off, is called
            # expired at the planned size. It does not change any earlier number.
            out[kind][f"N{m}"]["expired_e30_pred"] = p_expired(0.3, se_e(kind, 0.3, n), m)
    e30 = {m: [out[k][f"N{m}"]["expired_e30_pred"] for k in FINDINGS] for m in (2, 3, 8)}
    out["e30_pred"] = {f"N{m}": {"min": float(min(v)), "max": float(max(v))} for m, v in e30.items()}
    out["worst_shortfall"] = float(worst)
    return out


ROUNDS = {"R1": r1, "R2": r2, "R3": r3, "R4": r4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}, "seconds": {}}
    t_all = time.time()
    for k in which:
        t0 = time.time()
        out["results"][k] = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        out["seconds"][k] = round(time.time() - t0, 2)
    out["runtime_seconds"] = round(time.time() - t_all, 1)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
