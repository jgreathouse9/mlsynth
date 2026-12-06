# Sources

This study cites no external result. Every quantity it measures is defined in
the repository:

- the noise and the stop at two noises: `mlsynth/utils/pangeo_helpers/noise.py`
  and phase 5g, item 2 of `benchmarks/studies/supergeo/PANGEO_ROADMAP.md`
  (built in #1245);
- the searches: `mlsynth/utils/syndes_helpers/branch.py`,
  `mlsynth/utils/syndes_helpers/per_unit_exact.py` and
  `mlsynth/utils/marex_helpers/branch.py`, as shipped on main at `67bcab6d`;
- the panels: `benchmarks/studies/syndes_global_bnb/quality.py`,
  `benchmarks/studies/marex_bnb/panels.py` and
  `benchmarks/studies/syndes_per_unit_exact/run.py`.

The jackknife standard error is computed as `noise.py` computes it, and
`test_measure.py` checks it against the standard error of the mean, the case
where the two agree exactly.
