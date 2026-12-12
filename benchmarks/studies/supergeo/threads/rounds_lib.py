"""Spike: the proof in deterministic rounds of subtree tasks (README, "Deterministic rounds").

``rounds(pool, root, keep, k, best_up, B, cap, ...)``: the open tasks are kept in the serial tree's depth-first
order; each round takes the first B and runs every one with the bound the round began with, for at most ``cap``
nodes (:func:`ptree.kernel`); when the round ends the bounds are merged in task order, and a task stopped by its cap
is replaced, in place, by its frontier. A round's tasks and inputs depend on nothing a thread does, so the nodes,
the design and the bound are the same for any thread count.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from mlsynth.utils.pangeo_helpers import cover, vtree
import ptree

E = np.zeros(0, dtype=np.int64)


def rounds(pool, root, keep, k, best_up, B, cap, threads=1, path_rule="open", allow_rule="open", table=None,
           on_task=None, limit_rule="past_path", max_rounds=None):
    """Returns ``dict(upper, rows, nodes, rounds, tasks, capped, mis_path, mis_allow, busy)``. ``rows`` are pool
    rows of the best design found (empty when none below ``best_up``); ``table`` is the covered-set table's
    capacity (the library's when None, 0 for none); ``on_task(task, best, out)`` sees every task as it is merged; ``max_rounds`` raises
    RuntimeError past that many rounds (the tests' guard against a schedule that hands a task back unchanged)."""
    for name, value in (("B", B), ("cap", cap), ("threads", threads)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer; got {value!r}.")   # 0 would never finish a task
    n = int(pool.unit_indices.size)
    keep = np.asarray(keep, dtype=np.int64)
    mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    gm = ptree._group_masks(mem, ptree._words(n))
    clo = np.ascontiguousarray(pool.cost_lo[keep], dtype=float)
    cup = np.ascontiguousarray(pool.cost_up[keep], dtype=float)
    pi0 = np.ascontiguousarray(root.pi, dtype=float)
    s0 = float(max(root.sigma, 0.0))
    tcap = int(vtree.TABLE_ENTRIES if table is None else table)
    kern = ptree.kernel(path_rule, allow_rule, limit_rule)

    def run(task, best):
        import time
        t = time.perf_counter()
        out = kern(task[0], task[1], mem, gm, clo, cup, n, int(k), pi0, s0, float(best), vtree.ITERATIONS, True,
                   int(cap), cover.new_progress(), 1 << 30, float(vtree.PRICING_KAPPA), 0.0, 0.0, tcap,
                   int(vtree.TABLE_START), vtree._WORK_NONE)
        return out, time.perf_counter() - t
    tasks, best, design = [(E, E)], float(best_up), E
    st = dict(nodes=0, rounds=0, tasks=0, capped=0, mis_path=0, mis_allow=0, busy=0.0)
    with ThreadPoolExecutor(int(threads)) as ex:
        while tasks:
            batch, tasks = tasks[:B], tasks[B:]
            st["rounds"] += 1
            if max_rounds is not None and st["rounds"] > max_rounds:
                raise RuntimeError(f"more than {max_rounds} rounds: the tasks are not being used up.")
            outs = list(ex.map(lambda task, b=best: run(task, b), batch))
            new = []
            for task, (out, secs) in zip(batch, outs):
                fdep, fpath, foff, fcand, mp, ma, status, up, des, nd, _, _ = out
                if on_task is not None:
                    on_task(task, best, out)
                st["nodes"] += int(nd)
                st["tasks"] += 1
                st["mis_path"] += int(mp)
                st["mis_allow"] += int(ma)
                st["busy"] += secs
                if up < best:
                    best, design = float(up), keep[des]
                if status == 1:
                    st["capped"] += 1
                    for q in range(fdep.size):
                        new.append((fpath[q, :fdep[q]].copy(), fcand[foff[q]:foff[q + 1]].copy()))
            tasks = new + tasks
    return dict(upper=best, rows=design, **st)
