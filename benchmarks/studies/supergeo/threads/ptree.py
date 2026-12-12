"""Spike: the volume tree as a task, for the proof on threads (README, "Deterministic rounds").

``kernel(path_rule, allow_rule)`` compiles ``vtree._tree`` with three additions, from the library's source at import:
a forced path (``path``: at depth d < len(path) the only candidate is ``path[d]``), a candidate set at the path's end
(``allow``; empty for every candidate), and, when the tree stops at its node cap, its frontier: for each depth with
candidates left, the path to it and those candidates. Each rule is ``"open"`` or ``"candidates"``:

``"open"``        the forced group, or the allowed groups, are taken from the node's open groups. The allowed groups
                  were the candidates of the unit the node branched on when the task was cut, so they hold that unit,
                  and one of them is in every cover of the subtree the task stands for.
``"candidates"``  they are taken from the candidates of the unit the node branches on now. This is the defect the
                  root-cause analysis in README.md found: a node bounded under a lower incumbent can branch on
                  another unit, and the task then loses covers. Kept so the tests can show it failing.

``limit_rule`` is ``"past_path"`` (the node cap counts the nodes placed past the path and is checked only at and
below its end, so the forced steps are always replayed and a task with a cap of 1 still places one node of its
own; counting the replayed nodes against the cap hands a task back unchanged, for ever) or ``"all"`` (checked at every depth: a task whose path is as long as its cap stops inside the
path, where it has no frontier, and its subtree is lost; the third defect of the analysis).

The kernel also counts, for the analysis, the nodes at which the unit branched on now is not in the forced group
(``mis_path``) or not in every allowed group (``mis_allow``). Returns
``(fdep, fpath, foff, fcand, mis_path, mis_allow, status, best, design, nodes, lowest, work)``.
"""
import inspect
import numpy as np
from numba import njit
from mlsynth.utils.pangeo_helpers import vtree
from mlsynth.utils.pangeo_helpers.vtree import (_volume, _bound_at, _low, _up, _slot, _grow, _gam, _has,  # noqa: F401
                                                 _gap_target, _group_masks, _words, P_TOTAL, P_NODES, P_INCUMBENT,
                                                 P_DEPTH, P_ROOT_DONE, P_ROOT_TOTAL)
_ETA = vtree._ETA
_TAKE = {"open": ("take = j == path[d]", "take = amark[j] == 1"),
         "candidates": ("take = _has(gm[j], g0) and j == path[d]", "take = _has(gm[j], g0) and amark[j] == 1")}
_FRONTIER = '''        ncand[d] = m
    fn = 0                                     # the frontier: per depth with candidates left, the path and they
    ftot = 0
    if status == 1:
        for dd in range(d, plen - 1, -1):
            if cpos[dd] < ncand[dd]:
                fn += 1
                ftot += ncand[dd] - cpos[dd]
    fdep = np.empty(fn, dtype=np.int64)
    foff = np.zeros(fn + 1, dtype=np.int64)
    fcand = np.empty(ftot, dtype=np.int64)
    fpath = np.empty((fn, D + 1), dtype=np.int64)
    if status == 1:
        q = 0
        for dd in range(d, plen - 1, -1):
            if cpos[dd] < ncand[dd]:
                fdep[q] = dd
                for e in range(dd):
                    fpath[q, e] = chosen[e]
                c0 = foff[q]
                for i in range(cpos[dd], ncand[dd]):
                    fcand[c0] = cbuf[coff[dd] + i]
                    c0 += 1
                foff[q + 1] = c0
                q += 1
    return fdep, fpath, foff, fcand, mis_path, mis_allow,'''


def _source(path_rule, allow_rule, limit_rule):
    src = inspect.getsource(vtree._tree.py_func)
    src = src[src.index("def _tree("):]

    def sub(a, b):
        nonlocal src
        assert src.count(a) == 1, (a, src.count(a))
        src = src.replace(a, b)
    sub("def _tree(mem, gm, clo, cup, n, k, pi0, s0, best0, T,",
        "def _tree_task(path, allow, mem, gm, clo, cup, n, k, pi0, s0, best0, T,")
    sub("    best = best0\n", "    best = best0\n    plen = path.size\n    mis_path = 0\n    mis_allow = 0\n"
        "    amark = np.zeros(C, dtype=np.int8)\n    for i in range(allow.size):\n        amark[allow[i]] = 1\n")
    sub("        m = 0\n        for i in range(nopen[d]):\n            j = buf[off[d] + i]\n            if _has(gm[j], g0):\n",
        f"""        if d < plen:
            if not _has(gm[path[d]], g0):
                mis_path += 1
        elif d == plen:
            for i in range(allow.size):
                if not _has(gm[allow[i]], g0):
                    mis_allow += 1
                    break
        m = 0
        for i in range(nopen[d]):
            j = buf[off[d] + i]
            if d < plen:
                {_TAKE[path_rule][0]}
            elif d == plen and allow.size > 0:
                {_TAKE[allow_rule][1]}
            else:
                take = _has(gm[j], g0)
            if take:
""")
    if limit_rule == "past_path":
        sub("            if nodes >= node_limit or work >= work_limit:\n",
            "            if d >= plen and (nodes - plen >= node_limit or work >= work_limit):\n")
    sub("        ncand[d] = m\n    return", _FRONTIER)
    return src


_KERNELS = {}


def kernel(path_rule="open", allow_rule="open", limit_rule="past_path"):
    key = (path_rule, allow_rule, limit_rule)
    if key not in _KERNELS:
        ns = dict(globals())
        exec(compile(_source(*key), "ptree_task_" + "_".join(key), "exec"), ns)
        _KERNELS[key] = njit(nogil=True)(ns["_tree_task"])
    return _KERNELS[key]
