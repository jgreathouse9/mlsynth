"""The design an experiment ran, read back from a table when the experiment is analysed.

The coins are tossed once, when the design is made, and the analysis has to read the halves they treated: the sign-flip
test holds because the assignment was drawn before the outcomes, whichever weeks chose the groups, and it says nothing
about an assignment nobody ran. An analysis run that made the design again read the launched one only when every row it
was given was as the design run had it. Weeks that arrive between the design and the launch are pre-period rows too, and
with them the groups and the treated halves come out otherwise, for two reasons. The cheapest design is cheapest by
little, so a few more weeks make another one so, and its new groups are tossed afresh. And the k-th coin goes to the k-th
group in the order of their first markets, so a group that did not change can be dealt another coin. Designed on 48 weeks
and launched four weeks later, on 24 simulated panels of 48 markets, 48 of the 288 launched groups were found again, 2 of
them with the other half treated; a median of 18 markets changed sides, and the median estimate was 0.25 of the true
effect, against 1.02 off the launched design (``benchmarks/studies/supergeo/launched.py``).

So the launched design is an input. ``PangeoResults.design_table`` writes it, one row a market, and
``PANGEOConfig.launched_design`` takes it back. This module reads the table (:func:`read_table`, which refuses a table
that is not a design before any panel is seen) and places it on the panel (:func:`place`, which refuses one that does not
fit, by the market's name). :mod:`.launched_design` builds the result.

The columns. ``unit`` is the market, ``group`` its pair or group of three and ``status`` is ``"treatment"``,
``"control"`` or ``"excluded"``; a market left out has no group. ``part`` says which of the group's supergeos holds the
market. It can be left out for pairs, whose two halves the status tells apart, and is needed for groups of three, whose
two untreated supergeos it does not. ``arm`` can be left out: it is checked against the panel's. The names of the groups
and of the parts are labels and the order of the rows says nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...exceptions import MlsynthDataError

COLUMNS = ("unit", "arm", "group", "part", "status")
STATUSES = ("treatment", "control", "excluded")


@dataclass(frozen=True)
class LaunchedGroup:
    """One group of the table: its label, its arm (None when the table names no arms), its treated supergeo's markets
    and those of each supergeo that was not treated."""

    label: Any
    arm: Any
    treated: Tuple[Any, ...]
    untreated: Tuple[Tuple[Any, ...], ...]

    @property
    def units(self) -> Tuple[Any, ...]:
        """Every market of the group."""
        return self.treated + tuple(u for side in self.untreated for u in side)


@dataclass(frozen=True)
class PlacedArm:
    """One arm's launched groups as rows of the panel.

    ``groups`` holds, for each, its label, its supergeos' rows in the order of their first markets, and which of them
    was treated; ``excluded`` the rows of the markets left out."""

    groups: List[Tuple[Any, List[np.ndarray], int]] = field(default_factory=list)
    excluded: List[int] = field(default_factory=list)


def _named(units: Sequence[Any]) -> str:
    """Up to five of ``units``, as an error names them."""
    return ", ".join(map(repr, list(units)[:5])) + (" ..." if len(units) > 5 else "")


def _label(g: Any) -> str:
    """A group's label as the table shows it: a whole number read back from a file as 3.0 is 3."""
    return str(int(g)) if isinstance(g, float) and g.is_integer() else str(g)


def _supergeos(rows: pd.DataFrame) -> int:
    """Raises unless the group's rows are one treated supergeo and one or two others; returns how many it has."""
    sides = rows.groupby("part", sort=False, observed=True)["status"].nunique()
    if (sides > 1).any():
        raise ValueError(f"part {sides[sides > 1].index[0]!r} holds both treated and control markets")
    treated = rows.loc[rows["status"] == "treatment", "part"].nunique()
    if treated != 1:
        raise ValueError(f"{treated} of its supergeos are treated, and a launched group has one that is")
    if len(sides) not in (2, 3):
        raise ValueError(f"it has {len(sides)} supergeo(s), and a group is a pair or a group of three (with three, "
                         "the 'part' column tells the untreated ones apart)")
    return len(sides)


def read_table(table: pd.DataFrame) -> Tuple[List[LaunchedGroup], List[Any]]:
    """The table's groups, in the order they first appear, and the markets it leaves out.

    Raises
    ------
    ValueError
        If the table is not a design: a column missing or unknown, no group, a market named twice or not at all, a
        status outside :data:`STATUSES`, a placed market with no group, part or arm, a market both left out and in a
        group, or a group that is not one treated supergeo and one or two untreated ones of one arm.
    """
    missing = [c for c in ("unit", "group", "status") if c not in table.columns]
    unknown = [c for c in table.columns if c not in COLUMNS]
    if missing or unknown:
        raise ValueError(f"launched_design has the columns {list(COLUMNS)} ('arm' and 'part' may be left out)"
                         + (f"; {missing} missing" if missing else "")
                         + (f"; {unknown} not among them" if unknown else "") + ".")
    if table.empty:
        raise ValueError("launched_design holds no market.")
    t = table.reset_index(drop=True)
    if t["unit"].isna().any():
        raise ValueError(f"launched_design: row {int(t.index[t['unit'].isna()][0])} names no market.")
    twice = t.loc[t["unit"].duplicated(), "unit"].unique()
    if len(twice):
        raise ValueError(f"launched_design: {_named(twice)} has more than one row.")
    odd = t.loc[~t["status"].isin(STATUSES)]
    if len(odd):
        raise ValueError(f"launched_design: {_named(odd['unit'].tolist())} has status "
                         f"{odd['status'].iloc[0]!r}, not one of {list(STATUSES)}.")
    out, placed = t[t["status"] == "excluded"], t[t["status"] != "excluded"]
    for col in ("group", "part", "arm"):
        if col in t.columns:
            blank = placed.loc[placed[col].isna(), "unit"].tolist()
            if blank:
                raise ValueError(f"launched_design: {_named(blank)} has no {col}.")
            if col != "arm" and out[col].notna().any():
                raise ValueError(f"launched_design: {_named(out.loc[out[col].notna(), 'unit'].tolist())} is excluded "
                                 f"and has a {col}.")
    if placed.empty:
        raise ValueError("launched_design holds no group: every market is excluded.")
    if "part" not in t.columns:
        placed = placed.assign(part=placed["status"])
    groups, first = [], None
    for label, rows in placed.groupby("group", sort=False, observed=True):
        try:
            k = _supergeos(rows)
            if first is not None and k != first[1]:
                raise ValueError(f"it has {k} supergeos and group {first[0]} has {first[1]}; an experiment's groups "
                                 "are all pairs or all groups of three")
            if "arm" in rows.columns and rows["arm"].nunique() > 1:
                raise ValueError(f"its markets are of more than one arm: {_named(rows['arm'].unique())}")
        except ValueError as exc:
            raise ValueError(f"launched_design, group {_label(label)}: {exc}.") from None
        first = first or (_label(label), k)
        sides = {part: tuple(side["unit"]) for part, side in rows.groupby("part", sort=False, observed=True)}
        treated = rows.loc[rows["status"] == "treatment", "part"].iloc[0]
        groups.append(LaunchedGroup(
            label=label, arm=rows["arm"].iloc[0] if "arm" in rows.columns else None, treated=sides.pop(treated),
            untreated=tuple(sides.values())))
    return groups, out["unit"].tolist()


def supergeos_of(table: pd.DataFrame) -> int:
    """How many supergeos the table's groups have, 2 or 3."""
    return 1 + len(read_table(table)[0][0].untreated)


def place(table: pd.DataFrame, unit_names: Sequence[Any], arm_of: Dict[Any, Any]) -> Dict[Any, PlacedArm]:
    """The table's groups as rows of the panel, by arm in the panel's order.

    ``unit_names`` are the panel's markets in row order and ``arm_of`` each one's arm. A market the table leaves out may
    be absent from the panel; nothing reads it.

    Raises
    ------
    MlsynthDataError
        If a launched market is not in the panel, the table does not place a panel market, a group's markets are not all
        of the arm the table gives it, or an arm has no group. The message names the markets.
    """
    groups, excluded = read_table(table)
    row = {u: i for i, u in enumerate(unit_names)}
    absent = [(u, g) for g in groups for u in g.units if u not in row]
    if absent:
        text = [isinstance(u, str) for u in row]
        other = [isinstance(u, str) for g in groups for u in g.units]
        hint = ""
        if all(text) != all(other) and any(text) != any(other):
            hint = (" The panel's markets are text and the table's are not, or the reverse: read the table with the "
                    "panel's type (pd.read_csv(..., dtype={'unit': str})).")
        raise MlsynthDataError(
            f"launched_design: {len(absent)} launched market(s) are not in the panel: "
            + ", ".join(f"{u!r} (group {_label(g.label)})" for u, g in absent[:5])
            + (" ..." if len(absent) > 5 else "") + "." + hint)
    named = {u for g in groups for u in g.units} | set(excluded)
    unplaced = [u for u in unit_names if u not in named]
    if unplaced:
        raise MlsynthDataError(
            f"launched_design does not place {len(unplaced)} of the panel's markets: {_named(unplaced)}. Give each a "
            "group, or status 'excluded' if the experiment left it out.")
    arms: Dict[Any, PlacedArm] = {arm: PlacedArm() for arm in dict.fromkeys(arm_of[u] for u in unit_names)}
    for g in groups:
        own = list(dict.fromkeys(arm_of[u] for u in g.units))
        if len(own) > 1 or (g.arm is not None and own[0] != g.arm):
            raise MlsynthDataError(
                f"launched_design, group {_label(g.label)}: its markets are of arm {_named(own)} in the panel"
                + (f", not {g.arm!r}." if g.arm is not None else ", and a group is of one arm."))
        parts = [np.sort([row[u] for u in side]) for side in (g.treated, *g.untreated)]
        order = sorted(range(len(parts)), key=lambda k: parts[k][0])
        arms[own[0]].groups.append((g.label, [parts[k] for k in order], order.index(0)))
    for u in excluded:
        if u in row:
            arms[arm_of[u]].excluded.append(row[u])
    empty = [arm for arm, placed in arms.items() if not placed.groups]
    if empty:
        raise MlsynthDataError(f"launched_design: arm(s) {_named(empty)} of the panel have no group.")
    return arms


def join_strata(cells: Dict[Any, np.ndarray], groups: Sequence[Tuple[Any, List[np.ndarray], int]],
                merge: bool) -> Tuple[List[Any], Dict[Any, int], Dict[Any, List[Any]]]:
    """Each launched group's stratum, the strata's sizes, and the strata joined to hold a group.

    ``cells`` is one arm's strata as rows of the panel, in the strata's order. A group inside one stratum has its label.
    With ``merge`` (``small_strata="merge"``) a design may hold groups that cross strata, those merged for being too
    small to hold a pair, and the strata such a group touches are joined under the tuple of their labels, as
    :func:`.strata.merge_small_cells` names them. Returns the groups' labels, ``{label: markets}`` and
    ``{joined label: [labels]}``.

    Raises
    ------
    MlsynthDataError
        If a group crosses strata and ``merge`` is off.
    """
    stratum = {int(i): label for label, rows in cells.items() for i in rows}
    home = {label: label for label in cells}              # a stratum -> the first stratum of those it is joined with
    touched = []
    for label, parts, _ in groups:
        labels = [s for s in cells if s in {stratum[int(i)] for part in parts for i in part}]
        if len(labels) > 1 and not merge:
            raise MlsynthDataError(f"launched_design, group {_label(label)} crosses the strata {_named(labels)}. If the "
                                   "design run merged them, pass its small_strata='merge'.")
        touched.append(labels[0])
        joined = {home[s] for s in labels}
        first = next(s for s in cells if s in joined)
        home = {s: first if h in joined else h for s, h in home.items()}
    members: Dict[Any, List[Any]] = {}
    for s in cells:
        members.setdefault(home[s], []).append(s)
    name = {h: h if len(labels) == 1 else tuple(labels) for h, labels in members.items()}
    sizes = {name[h]: int(sum(cells[s].size for s in labels)) for h, labels in members.items()}
    return ([name[home[s]] for s in touched], sizes,
            {name[h]: labels for h, labels in members.items() if len(labels) > 1})


def table_of(given: Any) -> Optional[pd.DataFrame]:
    """The table of ``launched_design``: the table itself, or the design run's results' ``design_table``; None for
    anything else."""
    table = given if isinstance(given, pd.DataFrame) else getattr(given, "design_table", None)
    return table if isinstance(table, pd.DataFrame) else None
