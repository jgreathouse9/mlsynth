"""How many pairs to exclude, chosen out of sample: Trimmed Match Design's choice on its example geos.

``python -m benchmarks.studies.supergeo.exclusion_cv <example_data_for_design.csv>`` prints the tables of the
README's "Choosing the count" (section "Pair exclusion"). The CSV is the package's
``trimmed_match/example_datasets/example_data_for_design.csv``.

Trimmed Match Design (google/trimmed_match at 0be85523) scores a nested sequence of pairings, from none dropped to
all but 10 pairs, on an evaluation window, and recommends the one of least cost-adjusted RMSE: the RMSE of the
iROAS estimate over the share of the window's spend in the experiment (``util.create_output_table``). By default
it forms the pairs on the design data without the evaluation window (``use_cross_validation=True``) and the design
it recommends keeps those pairs; with ``use_cross_validation=False`` it forms them on both.

Each split here has design data, a validation window V, and a test window T of as many days right after it, which
no rule sees. The rules for the count (the number of pairs dropped):

- ``cv``: the designs formed before V, the count of least criterion on V (Trimmed Match Design's default), then
  the design formed on every day before T with that count;
- ``in_v``: the designs formed on every day before T, the count of least criterion on V
  (``use_cross_validation=False``);
- ``in_design``: the same designs, the count of least criterion on every day before T, all of it in sample;
- ``none``: no pair dropped;
- ``oracle``: the count of least criterion on T, in hindsight.

``cv_kept`` is Trimmed Match Design's recommended design itself: the designs formed before V, at the cv count.
Each rule's outcome is the criterion of its design on T over that of the full pairing formed before T.

The criterion is the cost-adjusted RMSE in closed form for the ratio estimator. At a fixed budget B its RMSE is
sqrt(sum_k D_k^2) / B (Chen et al. 2023, eq. 3), D_k pair k's response difference over the window, so the
cost-adjusted RMSE is sqrt(sum_k D_k^2) / S up to a constant of the window, S the kept geos' spend. Trimmed Match
Design simulates the Trimmed Match estimator's RMSE instead, whose trimming already discounts the worst pairs.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import exclusion

DESIGN_START = "2020-01-01"
FIRST_VALIDATION = "2020-06-02"
STRIDE_DAYS = 14
WINDOW_DAYS = 28
MIN_PAIRS = 10            # Trimmed Match Design's _MIN_NUM_PAIRS
SPEND_TOLERANCE = 1e-10   # Trimmed Match Design's _SPEND_TOLERANCE
RULES = ("cv", "in_v", "in_design", "none", "oracle")
AGAINST = ("in_v", "in_design", "none", "cv_kept")
_DAY = pd.Timedelta(days=1)


def panels(df):
    """Geos by dates of the response and of the spend (the example data's ``cost``), geos sorted. Raises
    ValueError naming the first geo and date whose response or cost is missing or not finite."""
    out = []
    for col in ("response", "cost"):
        P = df.pivot(index="geo", columns="date", values=col).sort_index()
        bad = ~np.isfinite(P.to_numpy(float))
        if bad.any():
            g, d = np.argwhere(bad)[0]
            raise ValueError(f"the panel's {col} is missing or not finite for geo {P.index[g]} on "
                             f"{P.columns[d].date()}")
        out.append(P)
    return tuple(out)


def _days(value, name):
    """A positive integer number of days (a bool is not one), or ValueError naming it."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer number of days, not {value!r}")
    return int(value)


def splits(dates, first=FIRST_VALIDATION, stride=STRIDE_DAYS, days=WINDOW_DAYS, start=DESIGN_START):
    """The rolling splits of the panel's dates: a validation window of ``days`` days from ``first`` and every
    ``stride`` days after, each followed by a test window of ``days`` days, while the test window ends by the last
    date. Each split is a dict of (first day, last day) windows: ``before_v`` (``start`` to the day before the
    validation window), ``v``, ``before_t`` (``start`` to the day before the test window) and ``t``.

    Raises ValueError when ``days`` or ``stride`` is not a positive integer, when the validation window starts
    on or before ``start`` (no design day), when no split fits, and when a day from ``start`` to the last test
    window is missing from ``dates``."""
    days, stride = _days(days, "days"), _days(stride, "stride")
    start, first = pd.Timestamp(start), pd.Timestamp(first)
    if first <= start:
        raise ValueError(f"a validation window from {first.date()} leaves no design day from {start.date()}")
    dates = pd.DatetimeIndex(dates)
    if len(dates) == 0:
        raise ValueError("no split fits: the panel has no dates")
    last, out, v0 = dates.max(), [], first
    while v0 + (2 * days - 1) * _DAY <= last:
        t0 = v0 + days * _DAY
        out.append(dict(before_v=(start, v0 - _DAY), v=(v0, t0 - _DAY), before_t=(start, t0 - _DAY),
                        t=(t0, t0 + (days - 1) * _DAY)))
        v0 += stride * _DAY
    if not out:
        raise ValueError(f"no split fits: a validation and a test window of {days} days from {first.date()} end "
                         f"after the last date, {last.date()}")
    missing = pd.date_range(start, out[-1]["t"][1]).difference(dates)
    if len(missing):
        raise ValueError(f"the panel is missing {len(missing)} day(s) from {start.date()} to the last test "
                         f"window, the first {missing[0].date()}")
    return out


def totals(P, window):
    """Each geo's total of the panel over the window, its first and last days included. The rows are summed
    contiguous (numpy sums a contiguous row pairwise and a strided one term by term), so the same data give the
    same totals to the bit whatever the frame's memory layout."""
    lo, hi = window
    cols = P.columns
    return np.ascontiguousarray(P.loc[:, (cols >= lo) & (cols <= hi)].to_numpy(float)).sum(1)


def criterion(y, s, pairs):
    """Trimmed Match Design's cost-adjusted RMSE (``rmse / (experiment_spend / total_spend)``) in closed form for
    the ratio estimator, up to a constant of the window: sqrt(sum over the pairs of (y_a - y_b)^2) over the spend
    of the pairs' geos, y and s each geo's response and spend over the window. Infinite when that spend is below
    1e-10, a pairing Trimmed Match Design skips."""
    a = np.array([p[0] for p in pairs], dtype=int)
    b = np.array([p[1] for p in pairs], dtype=int)
    spend = s[a].sum() + s[b].sum()
    if not spend >= SPEND_TOLERANCE:
        return np.inf
    return float(np.linalg.norm(y[a] - y[b]) / spend)


def choose(curve):
    """The count of pairs dropped at the least value of a criterion curve indexed by it, the fewest among ties
    (Trimmed Match Design's ``idxmin`` over its pairings, in order from none dropped). Raises ValueError when no
    value is finite."""
    c = np.asarray(curve, dtype=float)
    if not np.isfinite(c).any():
        raise ValueError("no pairing to choose from: none was scored, or every one has spend below 1e-10")
    return int(np.argmin(c))


def family(z, method, min_pairs=MIN_PAIRS):
    """The designs of the markets with totals z that drop 0, 1, ..., n // 2 - min_pairs pairs by ``method``
    (``exclusion.design_excluding``), each as its kept pairs. Raises ValueError when the markets form fewer than
    min_pairs pairs."""
    return [exclusion.design_excluding(totals=z, drop_pairs=k, method=method, min_pairs=min_pairs)["pairs"]
            for k in range(max(len(z) // 2 - min_pairs, 0) + 1)]


def designs(R, split, method, min_pairs=MIN_PAIRS):
    """The two families of one split, formed on the responses: G before the validation window and F before the
    test window."""
    return (family(totals(R, split["before_v"]), method, min_pairs),
            family(totals(R, split["before_t"]), method, min_pairs))


def split_curves(R, S, split, G, F):
    """Each rule's criterion curve over the count dropped, for one split and its families (``designs``): ``cv``
    is G on the validation window, ``in_v`` F on it, ``in_design`` F on every day before the test window,
    ``test`` F on the test window, and ``cv_kept`` G on the test window."""
    def curve(fam, window):
        y, s = totals(R, split[window]), totals(S, split[window])
        return np.array([criterion(y, s, p) for p in fam])

    return dict(cv=curve(G, "v"), in_v=curve(F, "v"), in_design=curve(F, "before_t"), test=curve(F, "t"),
                cv_kept=curve(G, "t"))


def shared(G, F, k):
    """How far a count carries from one family to the other: the number of pairs kept at count k that G and F
    both keep, and the number of pairs their full pairings both hold."""
    return len(set(G[k]) & set(F[k])), len(set(G[0]) & set(F[0]))


def outcome(curves):
    """The count each rule picks, and the test criterion of its design over the full pairing's. cv, in_v,
    in_design and oracle pick the least of their curves (the oracle of ``test``), none drops no pair; cv_kept is
    the cv count on the designs formed before the validation window. Raises ValueError when the full pairing's
    test criterion is zero or infinite."""
    k = dict(cv=choose(curves["cv"]), in_v=choose(curves["in_v"]), in_design=choose(curves["in_design"]), none=0,
             oracle=choose(curves["test"]))
    test = curves["test"]
    base = test[0]
    if not (np.isfinite(base) and base > 0):
        raise ValueError(f"the full pairing's criterion on the test window is {base}: no ratio is defined")
    rel = {r: float(test[k[r]] / base) for r in RULES}
    rel["cv_kept"] = float(curves["cv_kept"][k["cv"]] / base)
    return k, rel


def study(R, S, split_list, methods=exclusion.METHODS, min_pairs=MIN_PAIRS):
    """One row per split and method, in that order: the validation window's first day, the method, each rule's
    count (``k``) and ratio on the test window (``test``), and the pairs the two families share at the cv count
    and in full (``shared``)."""
    rows = []
    for s in split_list:
        for m in methods:
            G, F = designs(R, s, m, min_pairs)
            k, rel = outcome(split_curves(R, S, s, G, F))
            rows.append(dict(v_start=s["v"][0], method=m, k=k, test=rel, shared=shared(G, F, k["cv"])))
    return rows


def _stats(values):
    v = np.asarray(values, dtype=float)
    return float(np.median(v)), float(v.min()), float(v.max())


def summary(rows):
    """Per method: the (median, min, max) over the windows of each rule's ratio (``ratio``) and count
    (``count``), the windows where each ratio is above none's 1 (``above_none``), and for cv against each other
    rule the windows where cv's ratio is lower, equal and higher (``cv_against``)."""
    out = {}
    for m in dict.fromkeys(r["method"] for r in rows):
        mine = [r for r in rows if r["method"] == m]
        against = {}
        for r in AGAINST:
            pairs = [(x["test"]["cv"], x["test"][r]) for x in mine]
            against[r] = (sum(a < b for a, b in pairs), sum(a == b for a, b in pairs), sum(a > b for a, b in pairs))
        out[m] = dict(ratio={r: _stats([x["test"][r] for x in mine]) for r in RULES + ("cv_kept",)},
                      count={r: _stats([x["k"][r] for x in mine]) for r in RULES},
                      above_none={r: sum(x["test"][r] > 1 for x in mine) for r in RULES + ("cv_kept",)},
                      cv_against=against)
    return out


def main(argv):  # pragma: no cover - the script's printing; its numbers are tested through study and summary
    R, S = panels(pd.read_csv(argv[0], parse_dates=["date"]))
    rows = study(R, S, splits(R.columns))
    half = len(R) // 2
    print(f"{len(R)} geos, {len(rows) // 2} splits; counts and ratios by rule: " + " ".join(RULES) + " (cv_kept)")
    for r in rows:
        ks = " ".join(f"{r['k'][x]:3d}" for x in RULES)
        ts = " ".join(f"{r['test'][x]:.3f}" for x in RULES + ("cv_kept",))
        at_k, full = r["shared"]
        print(f"{r['v_start'].date()} {r['method']:8s} k {ks}   ratio {ts}   shared at the cv count "
              f"{at_k}/{half - r['k']['cv']}, in full {full}/{half}")
    for m, o in summary(rows).items():
        print(f"\n{m}: rule  ratio median [min, max]  above 1  count median [min, max]")
        for x in RULES + ("cv_kept",):
            med, lo, hi = o["ratio"][x]
            cnt = o["count"].get(x, o["count"]["cv"])
            print(f"  {x:9s}  {med:.3f} [{lo:.3f}, {hi:.3f}]  {o['above_none'][x]:2d}  "
                  f"{cnt[0]:.1f} [{cnt[1]:.0f}, {cnt[2]:.0f}]")
        print("  cv against (lower, equal, higher): "
              + ", ".join(f"{x} {o['cv_against'][x]}" for x in AGAINST))


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
