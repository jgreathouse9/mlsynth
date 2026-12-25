import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import distance_term as dt
from mlsynth.utils.pangeo_helpers import distance as lib

ROOT = Path(__file__).resolve().parents[3]


def _points(seed, n):
    rng = np.random.default_rng(seed)
    return lib.chord_coordinates(rng.uniform(25, 49, n), rng.uniform(-124, -67, n))


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 14), alpha=st.sampled_from([2.0, 1.0, 0.5]))
def test_embed_reproduces_the_powered_distances(seed, n, alpha):
    xyz = _points(seed, n)
    Phi, ratio = dt.embed(xyz, alpha)
    s_d = lib.distance_scale(xyz)
    want = (np.linalg.norm(xyz[:, None] - xyz[None], axis=2) / s_d) ** alpha
    got = ((Phi[:, None] - Phi[None]) ** 2).sum(axis=2)
    assert np.allclose(got, want, atol=1e-7)
    assert ratio > -1e-9                       # a power of at most 2 has such columns


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), data=st.data())
def test_the_square_is_the_librarys_term_between_the_halves_centres(seed, data):
    n = 10
    xyz = _points(seed, n)
    Phi, _ = dt.embed(xyz, 2.0)
    order = data.draw(st.permutations(range(n)))
    a = list(order[:data.draw(st.integers(1, 3))])
    b = list(order[5:5 + data.draw(st.integers(1, 3))])
    between = float(((Phi[a].mean(axis=0) - Phi[b].mean(axis=0)) ** 2).sum())
    assert between == pytest.approx((lib.centroid_distance(xyz, a, b) / lib.distance_scale(xyz)) ** 2, rel=1e-7)
    # and it is the energy distance of the halves under the squared distances
    G = ((Phi[:, None] - Phi[None]) ** 2).sum(axis=2)
    energy = G[np.ix_(a, b)].mean() - G[np.ix_(a, a)].mean() / 2 - G[np.ix_(b, b)].mean() / 2
    assert between == pytest.approx(energy, rel=1e-7, abs=1e-10)


def test_aa_variance_is_the_squared_changes_over_the_squared_count():
    Y = np.array([[1.0, 1.0, 4.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.0, 0.0, 1.0]])
    # the first pair's gap moves from 0 to 3, the second's from 2 to 1
    assert dt.aa_variance(Y, [([0], [1]), ([2], [3])], t_pre=2) == pytest.approx((9.0 + 1.0) / 4.0)
    assert dt.aa_variance(Y, [([0, 2], [1, 3])], t_pre=2) == pytest.approx(1.0)


def test_mean_km_of_two_points_a_quarter_turn_apart():
    xyz = lib.chord_coordinates(np.array([0.0, 0.0]), np.array([0.0, 90.0]))
    assert dt.mean_km(xyz, [([0], [1])]) == pytest.approx(lib.EARTH_RADIUS_KM * np.sqrt(2.0))


def test_smoke_run(tmp_path):
    out = tmp_path / "log"
    dt.run(ROOT, out, n=8, q=1, reps=2, worlds={"C new shock": dt.WORLDS["C new shock"]}, ks=(0.1, 30.0),
           alphas=(2.0,))
    lines = out.read_text().splitlines()
    assert lines[0] == "# n=8 Q=1 reps=2" and lines[-1] == "# done"
    rows = [json.loads(x) for x in lines if x.startswith("{")]
    assert [(r["alpha"], r["k"]) for r in rows] == [("plain", 0.0), (2.0, 0.1), (2.0, 30.0)]
    assert rows[0]["rel"] == 1.0 and all(np.isfinite(r["rel"]) and r["rel"] > 0 for r in rows)
    assert rows[2]["km"] <= rows[1]["km"] <= rows[0]["km"]        # a heavier term draws the halves together
    text = dt.show([out])
    assert "8 markets, halves of at most 1" in text and "C new shock" in text and "power 2.0  k 0.1 30" in text
    empty = tmp_path / "empty"
    empty.write_text("# nothing\n")
    assert dt.show([empty]).endswith("no rows")


def test_run_refuses_more_markets_than_the_panel_holds(tmp_path):
    with pytest.raises(ValueError, match="the panel holds"):
        dt.run(ROOT, tmp_path / "log", n=10_000, q=1, reps=1)


def test_variogram_reports_both_series():
    lines = dt.variogram(ROOT, columns=("tmax_c",))
    assert lines[0].startswith("tmax_c n markets")
    slopes = [float(x.rsplit(" ", 1)[1]) for x in lines if "log-log slope" in x]
    assert len(slopes) == 4 and all(0.0 < s < 2.0 for s in slopes)


def test_main_refuses_a_malformed_command():
    with pytest.raises(SystemExit):
        dt.main(["run", "only-a-root"])
