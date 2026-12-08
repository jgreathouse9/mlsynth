"""Study models pinned to one HiGHS thread, run after HiGHS's thread scheduler was built at another count.

HiGHS 1.16 (the version CI installs) keeps one thread scheduler per thread, built by the first run on that thread at
the count the run asks for (the option ``threads``; 0 asks for HiGHS's default count). A later model on the same
thread whose ``threads`` is non-zero and differs from that count is refused before it starts: ``run()`` returns
``kError``, the model status stays 'Not Set', and HiGHS logs "Option 'threads' is set to 1 but the scheduler has
already been initialized to use 2 threads". The study models pin one thread (certify_exact's root master, the bcp,
bnp and rank1 masters, and dsr's partition MIP), so a run at another count earlier on the same thread left them
unsolved. On pull request 1278 two CI shards failed that way in test_verify_nb ("the root's master LP was not solved:
Not Set") once a new test module put a default-count HiGHS run earlier on the same pytest worker. sg.run_highs
rebuilds the scheduler when HiGHS refuses a run and runs the model once more.
"""
import threading

import highspy
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from . import certify_exact as ce, dsr, sg


class _Counted(highspy.Highs):
    """A HiGHS model that counts its runs."""

    def __init__(self):
        super().__init__()
        self.runs = 0

    def run(self):
        self.runs += 1
        return super().run()


def _lp(costs, threads):
    """min c'x subject to sum(x) = 1 and 0 <= x <= 1, pinned to `threads` (0 asks for HiGHS's default count). Its
    optimum is min(c), at a vertex x = e_j."""
    h = _Counted(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", threads)
    m = len(costs); idx = np.arange(m, dtype=np.int32)
    h.addVars(m, np.zeros(m), np.ones(m))
    h.changeColsCost(m, idx, np.asarray(costs, float))
    h.addRow(1.0, 1.0, m, idx, np.ones(m))
    return h


def _build_scheduler(threads):
    """Leave this thread's HiGHS scheduler built at `threads`: rebuild it, then run a model at that count."""
    highspy.Highs.resetGlobalScheduler(True)
    assert _lp([1.0, 2.0], threads).run() == highspy.HighsStatus.kOk


class _Refused:
    """A model every run of which HiGHS refuses before it starts."""

    def __init__(self):
        self.runs = 0

    def run(self):
        self.runs += 1
        return highspy.HighsStatus.kError

    def getModelStatus(self):
        return highspy.HighsModelStatus.kNotset

    def modelStatusToString(self, status):
        return "Not Set"

    def setOptionValue(self, name, value):
        pass

    def clearSolver(self):
        pass

    def addCols(self, *args):
        pass


def test_highs_refuses_a_pinned_model_after_a_run_at_another_count():
    """The refusal the fix answers, reproduced. After a two-thread run a one-thread model on the same thread is not
    solved, while one at the default count runs on the scheduler it finds, and one on another thread runs on that
    thread's own scheduler. Every other test here rests on the first of the three."""
    _build_scheduler(2)
    h = _lp([3.0, 1.0], 1)
    assert h.run() == highspy.HighsStatus.kError
    assert h.getModelStatus() == highspy.HighsModelStatus.kNotset
    assert _lp([3.0, 1.0], 0).run() == highspy.HighsStatus.kOk
    out = {}
    worker = threading.Thread(target=lambda: out.update(status=_lp([3.0, 1.0], 1).run()))
    worker.start(); worker.join()
    assert out["status"] == highspy.HighsStatus.kOk


def test_a_pinned_model_solves_after_a_run_at_another_count():
    """Smoke: run_highs solves the refused model, with one more run."""
    _build_scheduler(2)
    h = _lp([3.0, 1.0, 2.0], 1)
    assert sg.run_highs(h) == highspy.HighsStatus.kOk
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    assert h.getInfo().objective_function_value == 1.0 and h.runs == 2


def test_the_masters_solve_after_a_run_at_another_count():
    """sg.run_lp, which runs the master LPs (certify_exact's root, bcp, bnp, rank1), solves a pinned model with one more
    run: the refusal is not taken for a presolve failure, whose retry clears the solver and its warm basis."""
    _build_scheduler(2)
    h = _lp([3.0, 1.0, 2.0], 1)
    assert sg.run_lp(h) == "Optimal"
    assert h.getInfo().objective_function_value == 1.0 and h.runs == 2


def test_the_root_is_the_same_after_a_run_at_another_count():
    """certify_exact's root column generation, the path that failed on pull request 1278, gives after a two-thread run
    the root it gives on a scheduler built at one thread."""
    z = np.random.default_rng(0).lognormal(0, 1, 7) * 100
    _build_scheduler(1)
    want = ce._root(z, 2, 4)
    _build_scheduler(2)
    got = ce._root(z, 2, 4)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[2], want[2])
    assert (got[1], got[3]) == (want[1], want[3])


def test_the_partition_mip_solves_after_a_run_at_another_count():
    """dsr.solve_partition, the repair MIP, returns the optimal partition after a two-thread run, not (None, inf)."""
    cols = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
    costs = [1.0, 1.0, 0.5, 0.5, 3.0, 3.0]          # the three partitions cost 2.0, 1.0 and 6.0
    _build_scheduler(2)
    pick, val, status = dsr.solve_partition(cols, costs, 4, return_status=True)
    assert sorted(pick.tolist()) == [2, 3] and val == 1.0 and status == "Optimal"


def test_the_scheduler_is_rebuilt_only_when_a_run_is_refused(monkeypatch):
    """A model at the scheduler's own count, or at the default count, runs once with no rebuild. A refused one costs one
    rebuild, which waits for the old scheduler's workers to stop, and one more run."""
    _build_scheduler(1)
    calls, real = [], highspy.Highs.resetGlobalScheduler

    def spy(blocking):
        calls.append(blocking)
        real(blocking)

    monkeypatch.setattr(highspy.Highs, "resetGlobalScheduler", staticmethod(spy))
    for threads in (1, 0):
        h = _lp([2.0, 1.0], threads)
        assert sg.run_highs(h) == highspy.HighsStatus.kOk and h.runs == 1
    assert calls == []
    h = _lp([2.0, 1.0], 2)
    assert sg.run_highs(h) == highspy.HighsStatus.kOk
    assert h.runs == 2 and calls == [True] and h.getInfo().objective_function_value == 1.0


def test_a_refusal_that_persists_is_reported(monkeypatch):
    """A refusal the rebuild does not cure is returned after one more run, not retried without end; run_lp reports its
    status and the root master raises on it."""
    calls = []
    monkeypatch.setattr(highspy.Highs, "resetGlobalScheduler", staticmethod(calls.append))
    h = _Refused()
    assert sg.run_highs(h) == highspy.HighsStatus.kError and h.runs == 2 and calls == [True]
    assert sg.run_lp(_Refused()) == "Not Set"
    master = ce._Master(3, True)
    master.h = _Refused()
    with pytest.raises(RuntimeError, match="the root's master LP was not solved: Not Set"):
        master.solve([(0, 1, 2)], [1.0])


def test_an_infeasible_model_is_reported_after_the_rebuild():
    """The rebuild runs the model; it does not make one without a solution look solved."""
    _build_scheduler(2)
    h = _lp([1.0, 2.0], 1)
    h.changeRowBounds(0, 3.0, 3.0)                  # sum(x) = 3 over two columns at most 1
    assert sg.run_lp(h) == "Infeasible"


@settings(max_examples=40, deadline=None)
@given(earlier=st.lists(st.integers(0, 3), max_size=4),
       costs=st.lists(st.integers(-1000, 1000), min_size=1, max_size=6),
       threads=st.integers(0, 3))
def test_a_model_reaches_its_optimum_whatever_ran_before(earlier, costs, threads):
    """Whatever HiGHS ran earlier on the thread, at whatever counts, a model at any count run through run_lp reaches its
    optimum min(c), with at most one more run."""
    highspy.Highs.resetGlobalScheduler(True)
    for t in earlier:
        _lp([1.0, 2.0], t).run()                    # refused or not: what matters is the scheduler it leaves
    h = _lp(costs, threads)
    assert sg.run_lp(h) == "Optimal"
    assert h.getInfo().objective_function_value == min(costs) and h.runs <= 2
