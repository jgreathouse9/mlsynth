"""Baseline, not a valid candidate: the root LP's floating-point optimum, which the rigorous bound L rounds down
from. It shows how much of the gap separates L from the LP's own value (rounding and the duals' slack)."""


def bound(inst):
    return inst.lp_value
