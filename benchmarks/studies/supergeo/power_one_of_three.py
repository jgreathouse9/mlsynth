"""The one-in-three lottery's test against the t form that states its minimum detectable effect.

A design of groups of three treats one supergeo of each group. Its test lists the 3^K assignments and rejects when at most
alpha of them reach the statistic of the one that was run. ``mlsynth.utils.pangeo_helpers.power`` states the effect that
test detects with a given power as ``t(1 - alpha/2) + t(power)`` standard errors, at 2K - 2 degrees of freedom. This script
measures the test's own number of standard errors and prints its ratio to that form.

Each supergeo's change is Gaussian and independent. The even rows give every group the same weight and every supergeo the
same noise. The uneven rows draw the weights from a Dirichlet distribution and give each supergeo the noise of one or two
markets at random; they print the least and the largest ratio of five draws. For one set of noise the test's decision is
computed at every effect in one pass, so a power is monotone in the effect and its root is found by bisection.

    python benchmarks/studies/supergeo/power_one_of_three.py            # about a minute

The output is kept in ``power_one_of_three_results/gaussian.log``.
"""
import argparse
import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import t

from mlsynth.utils.pangeo_helpers import one_of_three

GROUPS = (3, 4, 5, 6, 8, 12, 20)
CASES = ((0.05, 0.8), (0.05, 0.9), (0.1, 0.8), (0.02, 0.8))


def multiplier(k, alpha, power, uneven, rng, draws, patterns=4000):
    """The effect the test detects with ``power``, in standard errors: infinite when it cannot reject at ``alpha``."""
    J = one_of_three.assignments(k, rng=rng, draws=patterns)[0]
    w = rng.dirichlet(np.full(k, 4.0)) if uneven else np.full(k, 1.0 / k)
    sd = rng.choice([1.0, math.sqrt(0.5)], size=(k, 3)) if uneven else np.ones((k, 3))
    x = rng.normal(size=(draws, k, 3)) * sd
    table = (1.5 * x - 0.5 * x.sum(axis=2, keepdims=True)) * w[:, None]
    hot = np.zeros((len(J), 3 * k))
    hot[np.arange(len(J))[:, None], 3 * np.arange(k) + J] = 1.0
    A, B = table.reshape(draws, -1) @ hot.T, one_of_three.kept(w, J)
    se = math.sqrt(float((w ** 2 * (sd[:, 0] ** 2 + (sd[:, 1] ** 2 + sd[:, 2] ** 2) / 4)).sum()))

    def rejects(h):
        s = np.abs(A + h * se * B)
        return float(np.mean((s >= s[:, :1] * (1 - 1e-12)).mean(axis=1) <= alpha))
    return brentq(lambda h: rejects(h) - power, 0.0, 60.0, xtol=0.01) if rejects(60.0) > power else math.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=3000)
    args = ap.parse_args()
    print(f"ratio of the test's own multiplier to t(1 - alpha/2) + t(power) at 2K - 2 df, {args.draws} draws")
    for alpha, power in CASES:
        for k in GROUPS:
            rng = np.random.default_rng([k, int(1000 * alpha), int(100 * power)])
            if math.floor(alpha * (3 ** k if k <= one_of_three.EXACT_GROUPS else 4000)) < 1:
                print(f"alpha {alpha} power {power} groups {k:2d}: cannot reject", flush=True)
                continue
            form = t.ppf(1 - alpha / 2, 2 * k - 2) + t.ppf(power, 2 * k - 2)
            even = multiplier(k, alpha, power, False, rng, args.draws) / form
            rough = [multiplier(k, alpha, power, True, rng, args.draws) / form for _ in range(5)]
            print(f"alpha {alpha} power {power} groups {k:2d}: form {form:.2f}, even {even:.3f}, "
                  f"uneven {min(rough):.3f} to {max(rough):.3f}", flush=True)


if __name__ == "__main__":
    main()
