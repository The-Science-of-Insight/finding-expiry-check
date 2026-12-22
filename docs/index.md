# finding-expiry-check

[![CI](https://github.com/The-Science-of-Insight/finding-expiry-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/finding-expiry-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-finding-expiry-check.svg)](https://pypi.org/project/soi-finding-expiry-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/finding-expiry-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**Simulated cheap retests often misjudge whether findings with small published effects expired.**

finding_retest is a Python tool: given a finding's published and no-effect values and per-model retest counts (or values with standard errors), it returns the expiry verdict, an interval verdict that can say undetermined, the point verdict's chances of catching findings that kept a tenth and expiring those that kept half, and items needed. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `finding_retest`. Import it as `finding_expiry_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Agentic evaluation case study (2026-12-11): [overview](https://insight.agenticstandardmodel.ai/evals/2026-12-11/case/) · [paper](https://insight.agenticstandardmodel.ai/evals/2026-12-11/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/evals/2026-12-11/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/evals/2026-12-11/case/graph/).

## Install

```bash
pip install soi-finding-expiry-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import finding_expiry_check
```

```bash
finding-expiry-check --help          # or: python -m finding_expiry_check --help
```

| Function |
|---|
| `needed(n_models)` |
| `p_expired(e_true, se, n_models, cut=CUT)` |
| `measure(r, name)` |
| `assess(reference, null, models, cut=CUT, z=Z)` |
| `plan_items(reference, null, n_models, kind="rate", base=None, lo=0.1, hi=0.5, detect=0.9, false=0.05, cap=10 ** 7)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
finding_retest: decide whether a published finding about AI models has expired on the models you use,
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
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/finding-expiry-check/](https://the-science-of-insight.github.io/finding-expiry-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
