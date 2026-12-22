"""Benchmark case for finding_retest: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import finding_expiry_check as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    models = {f"m{i}": {"successes_a": int(rng.integers(n // 2, n)), "trials_a": n,
                        "successes_b": int(rng.integers(0, n // 2)), "trials_b": n} for i in range(5)}
    return lambda: tool.assess(0.3, 0.0, models)
