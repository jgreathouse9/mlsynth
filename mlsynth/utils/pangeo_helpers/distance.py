"""The distance between a pair's halves as a cost term (PANGEO's ``coordinates`` and ``distance_weight``).

A market's position is its latitude and longitude. Each is mapped to the point of the unit sphere it names,

.. math:: \\mathbf u_i = (\\cos\\phi_i\\cos\\lambda_i,\\ \\cos\\phi_i\\sin\\lambda_i,\\ \\sin\\phi_i),

for latitude :math:`\\phi_i` and longitude :math:`\\lambda_i`. A half's centre is the mean of its markets' points,
weighted as the half's outcome is, :math:`\\bar{\\mathbf u}_A`, and a pair with halves :math:`A` and :math:`B` pays

.. math:: \\omega_d\\, \\frac{\\lVert \\bar{\\mathbf u}_A - \\bar{\\mathbf u}_B \\rVert^2}{s_d^2},
   \\qquad s_d^2 = \\frac1N \\sum_i \\lVert \\mathbf u_i - \\bar{\\mathbf u} \\rVert^2,

beside its trajectory cost: the squared straight-line distance between the centres, in units of the root mean square
distance :math:`s_d` of the panel's markets from their own centre. Between two markets the straight line is the
chord :math:`2\\sin(\\theta/2)` of the great-circle angle :math:`\\theta`, 0.4% short of the arc at 2,000 km and
1.6% short at 4,000 km.

Why the squared distance between centres. Suppose a period's outcomes carry a shock that varies over the map and is
linear across the region, :math:`\\eta(\\mathbf u) = a + \\mathbf g^\\top \\mathbf u`, with a random gradient
:math:`\\mathbf g` of mean zero and covariance :math:`\\sigma_g^2 \\mathbf I`. A half's weighted mean of a linear
function is the function at the half's weighted centre, so the shock moves the gap between the halves by
:math:`\\mathbf g^\\top(\\bar{\\mathbf u}_A - \\bar{\\mathbf u}_B)`, with variance
:math:`\\sigma_g^2 \\lVert \\bar{\\mathbf u}_A - \\bar{\\mathbf u}_B \\rVert^2`. The level :math:`a` cancels. The
term is that variance up to the constant :math:`\\omega_d / (\\sigma_g^2 s_d^2)`; summed over the :math:`T_E`
periods the trajectory cost sums over, it is the term at :math:`\\omega_d = T_E \\sigma_g^2 s_d^2`. The linear
form is the leading term of any shock that is smooth at the scale of the distances between halves; a shock whose
correlation dies out within a pair's distance adds a variance that stops growing with distance, and the square then
overstates what far halves pay.

The same number is the part of the mean squared distance between the halves' markets that lies between the halves:
for equal weights, the mean of :math:`\\lVert \\mathbf u_i - \\mathbf u_j \\rVert^2` over :math:`i \\in A`,
:math:`j \\in B` is :math:`\\lVert \\bar{\\mathbf u}_A - \\bar{\\mathbf u}_B \\rVert^2` plus each half's mean squared
distance from its own centre.

A squared difference of two halves' means, summed over three coordinates with one scale and one weight, is the
covariate penalty of :func:`.parallelism.covariate_imbalance` on three columns. :func:`cost_columns` returns those
columns, and every solver that takes covariates (the scorer and its rigorous bounds, the matcher, the streamed
search, the strata) takes the term through them unchanged. A distance that is not between points (driving time, a
table of costs between markets) is not a squared difference of means and does not enter this way.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .parallelism import _wavg

#: The Earth's mean radius in kilometres: a distance on the unit sphere times this is reported in kilometres.
EARTH_RADIUS_KM = 6371.0088


def chord_coordinates(latitude, longitude) -> np.ndarray:
    """The points of the unit sphere at ``latitude`` and ``longitude`` (degrees, one of each a point), shape
    ``(N, 3)``. The distance between two rows is the chord ``2 sin(theta / 2)`` of the great-circle angle."""
    lat = np.radians(np.asarray(latitude, dtype=float))
    lon = np.radians(np.asarray(longitude, dtype=float))
    if lat.ndim != 1 or lat.shape != lon.shape:
        raise ValueError("chord_coordinates needs one longitude for each latitude, each a flat list.")
    c = np.cos(lat)
    return np.column_stack([c * np.cos(lon), c * np.sin(lon), np.sin(lat)])


def distance_scale(xyz: np.ndarray) -> float:
    """The root mean square distance of the points ``xyz`` from their centre, the unit the term measures distance
    in. 1 when the points coincide (to 1e-12), where every distance is 0 and the term is 0 at any scale."""
    xyz = np.asarray(xyz, dtype=float)
    s = float(np.sqrt(np.mean(np.sum((xyz - xyz.mean(axis=0)) ** 2, axis=1))))
    return s if s > 1e-12 else 1.0


def centroid_distance(xyz: np.ndarray, side_a, side_b, unit_weights: Optional[np.ndarray] = None) -> float:
    """The straight-line distance on the unit sphere between the centres of halves ``side_a`` and ``side_b`` (rows
    of ``xyz``), each centre the mean of its markets' points weighted by ``unit_weights`` (equal without)."""
    return float(np.linalg.norm(_wavg(xyz, side_a, unit_weights) - _wavg(xyz, side_b, unit_weights)))


def cost_columns(xyz: np.ndarray, weight: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The term as covariate columns: the points ``xyz``, their one scale three times, and ``weight`` three times.
    The covariate penalty on them is ``weight (d / s_d)^2`` (module docstring)."""
    return xyz, np.full(3, distance_scale(xyz)), np.full(3, float(weight))
