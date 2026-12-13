"""The volume tree's step rules (:mod:`mlsynth.utils.pangeo_helpers.vtree`): the defaults, and the measurement they
rest on, pinned at small arms.

A node's volume steps start with the step factor at ``STEP_START`` = 0.1, multiply it by ``STEP_RAISE`` = 1.3 after a
green step and by ``STEP_CUT`` = 0.5 after ``RED_RUN`` = 2 red steps in a row, and stop after ``ITERATIONS`` = 50.
The tree held Barahona and Anbil's values (1.1, and 0.66 after 20) before. Every rule gives a rigorous bound, so the
rules decide how high a node's bound gets in its steps, and through that how many nodes the tree places and how many
groups it prices, and nothing else (``test_pangeo_vtree_fused.py`` holds the answer to that under any rules). Proving
from the optimum, the work counts compared here are a function of the arm alone: the same on any machine.
"""
from __future__ import annotations

import numpy as np
import pytest

from mlsynth.utils.pangeo_helpers import columns, vtree

from _vtree_reference import PAPER_RULES

_NAMES = ("STEP_START", "STEP_RAISE", "STEP_CUT", "RED_RUN")


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q, min_pairs=1):
    pool = columns.score_columns(np.arange(n), _panel(seed, n), Q)
    k = columns.min_groups(n, Q, min_pairs)
    return pool, columns.root_lp(pool, k), k


def _from_the_optimum(pool, root, k):
    """The optimum's upper bound, and the rows the root's reduced costs keep under it."""
    best = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9)
    assert best.status == "proved"
    z = float(best.upper)
    return z, np.flatnonzero(np.asarray(root.reduced_costs) <= z - root.bound)


def test_the_default_rules():
    assert (vtree.STEP_START, vtree.STEP_RAISE, vtree.STEP_CUT, vtree.RED_RUN) == (0.1, 1.3, 0.5, 2)
    assert vtree.ITERATIONS == 50
    assert vtree._step_rules() == (0.1, 1.3, 0.5, 2)


@pytest.mark.parametrize("seed", range(6))
def test_the_default_rules_prove_from_the_optimum_with_less_work_than_the_papers(monkeypatch, seed):
    # Measured on these arms and on eighteen more (16 to 28 units, six seeds each): less work on every one, 1.93
    # against 2.47 million group visits in all. The seven bench arms of the module docstring are the end-to-end
    # measurement; these pin its direction where a test can afford to run it.
    pool, root, k = _arm(seed, 20, 2)
    z, keep = _from_the_optimum(pool, root, k)
    ours = vtree.search(pool, root, keep, k, z, 10**9)
    for name, value in zip(_NAMES, PAPER_RULES):
        monkeypatch.setattr(vtree, name, value)
    theirs = vtree.search(pool, root, keep, k, z, 10**9)
    # The tree can meet the optimum again on another path and keep it, its cost summed in another order.
    assert ours.status == theirs.status == "proved"
    assert abs(ours.upper - z) <= 1e-12 * abs(z) and abs(theirs.upper - z) <= 1e-12 * abs(z)
    assert ours.work < theirs.work


@pytest.mark.parametrize("seed", range(3))
def test_the_default_and_the_papers_rules_reach_the_same_design_with_no_incumbent(monkeypatch, seed):
    pool, root, k = _arm(seed, 16, 2)
    ours = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9)
    for name, value in zip(_NAMES, PAPER_RULES):
        monkeypatch.setattr(vtree, name, value)
    theirs = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9)
    assert ours.status == theirs.status == "proved"
    assert sorted(ours.rows.tolist()) == sorted(theirs.rows.tolist())
    assert abs(ours.upper - theirs.upper) <= 1e-12 * abs(ours.upper)
