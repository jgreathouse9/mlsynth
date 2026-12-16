"""Baseline: the root LP's rigorous Lagrangian bound L. Closes 0% of the root gap by definition."""


def bound(inst):
    return inst.root_bound
