"""The k-means objective on PANGEO's rows bounds a stratum's pairs design (a check of the identity in the roadmap's
phase 4b; no library code).

Rows: each market's path on the estimation window with its level removed. Under the default cost a pair of markets
costs the residual sum of squares of their gap after its mean is removed, which is the squared distance between
their rows. The squared distances over all pairs of a stratum of n markets sum to n W, W the within-stratum sum of
squares about the centroid, so a perfect matching drawn at random costs n W / (n - 1) on average and the optimal
pairs design costs no more. The script enumerates every perfect matching of two small strata and prints the mean,
n W / (n - 1) and the optimum.
python strata_bound.py"""
import numpy as np


def matchings(left, cost):
    """The cost of every perfect matching of the markets in ``left``."""
    if not left:
        yield 0.0
        return
    a = left[0]
    for b in left[1:]:
        rest = [u for u in left if u not in (a, b)]
        for c in matchings(rest, cost):
            yield cost[a, b] + c


rng = np.random.default_rng(0)
for n, T in ((8, 12), (10, 30)):
    X = rng.normal(size=(n, T)).cumsum(axis=1) + 50.0 * rng.normal(size=(n, 1))   # paths at very different levels
    gap = X[:, None, :] - X[None, :, :]
    cost = ((gap - gap.mean(axis=2, keepdims=True)) ** 2).sum(axis=2)             # the pair cost, from the raw paths
    rows = X - X.mean(axis=1, keepdims=True)                                      # level removed
    assert np.allclose(cost, ((rows[:, None, :] - rows[None, :, :]) ** 2).sum(axis=2))
    W = float(((rows - rows.mean(axis=0)) ** 2).sum())
    costs = np.fromiter(matchings(list(range(n)), cost), float)
    assert np.isclose(costs.mean(), n * W / (n - 1)) and costs.min() <= n * W / (n - 1)
    print(f"n = {n}: {costs.size} matchings, mean cost {costs.mean():.6f}, n W / (n - 1) = {n * W / (n - 1):.6f}, "
          f"optimum {costs.min():.6f} ({costs.min() / (n * W / (n - 1)):.2f} of the bound)")
