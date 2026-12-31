"""Plot helper for PANGEO.

Draws ``PangeoResults.series``: for each arm, the treated aggregate against its augmented-DiD counterfactual (Li &
Van den Bulte 2022). For a design-only fit the two cover the pre-period, and their distance is how far the arm's
halves were from parallel. With post rows they run on through the post-period, where their distance is the
per-period effect. One subplot per arm.

The plot computes nothing: every line on it is an array on the result (:mod:`.series`). It returns its figure, and
showing or saving it is the caller's choice (``show``, ``save``).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Union

import numpy as np

from ...exceptions import MlsynthDataError
from .structures import PangeoResults

logger = logging.getLogger(__name__)


def plot_pangeo(
    results: PangeoResults,
    treated_color: str = "red",
    counterfactual_color: str = "black",
    save: Union[bool, str] = False,
    outcome_label: str = "Outcome",
    show: bool = True,
) -> Optional["matplotlib.figure.Figure"]:
    """Draw each arm's treated aggregate against its counterfactual and return the figure.

    Parameters
    ----------
    results : PangeoResults
        A fit's result, with its ``series``.
    treated_color, counterfactual_color : str
        The two lines' colours.
    save : bool or str
        A file name to write the figure to (``.png`` when it has no extension), or ``True`` for
        ``PANGEO_design.png``. The path written is logged at INFO. A saved figure opens no window.
    outcome_label : str
        The vertical axis's label.
    show : bool
        Open a window on the figure. ``False`` returns it unshown.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure; ``None`` for a result with no arm.

    Raises
    ------
    MlsynthDataError
        The result has arms and no ``series``.
    """
    import matplotlib.pyplot as plt

    designs = results.arm_designs
    n = len(designs)
    if n == 0:
        return None
    series = results.series
    if series is None:
        raise MlsynthDataError(
            "PANGEO: plot_pangeo draws results.series, and this result has none. PANGEO.fit() fills it; for a result "
            "assembled another way, compute it with pangeo_helpers.design_series and attach it.")
    effects = results.effects

    fig, axes = plt.subplots(1, n, figsize=(min(5 * n, 15), 4), squeeze=False)
    for ax, (arm, d) in zip(axes[0], designs.items()):
        level = series.arms[arm]
        est = effects.arms.get(arm) if effects is not None else None
        if est is not None:
            title = f"Arm {arm}  (ATT={est.att_pct:.1f}%, p={est.p_value:.3f})"
        else:
            title = f"Arm {arm}  (R²={d.mean_parallelism_r2:.3f})"

        x = np.arange(level.treated.size)
        ax.plot(x, level.treated, color=treated_color, lw=1.6,
                label="Treated (observed)")
        ax.plot(x, level.counterfactual, color=counterfactual_color, lw=1.6,
                ls="--", label="Augmented-DiD counterfactual")
        if series.n_post:
            ax.axvline(series.n_pre - 0.5, color="grey", ls=":", lw=1.0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Period")
        ax.grid(ls="--", alpha=0.4)
        ax.legend(fontsize=8, loc="best")
    axes[0, 0].set_ylabel(outcome_label)
    title = ("PANGEO: observed treated vs augmented-DiD counterfactual"
             if effects is not None
             else "PANGEO design: treated vs counterfactual (pre-period fit)")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()

    if save:
        fname = save if isinstance(save, str) else "PANGEO_design.png"
        if not os.path.splitext(fname)[1]:
            fname += ".png"
        fig.savefig(fname, dpi=120, bbox_inches="tight")
        logger.info("Plot saved to: %s", os.path.abspath(fname))
        plt.close(fig)
    elif show:
        plt.show()
    return fig
