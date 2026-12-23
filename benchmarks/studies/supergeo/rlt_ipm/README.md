# Solvers for the pair-product relaxation, and the stall RCA

Study scripts for solving the pair-product (first-level RLT) relaxation of
PANGEO's column LP, and for the root-cause analysis of why the
support-restricted interior point stalled at 24 markets. The findings are in
`../PANGEO_ROADMAP.md`, section "Measured: solving the pair relaxation, and the
restricted interior point's stall", and the sources in `../SOURCES.md`. No
library code is changed.

Every script takes the path of a checkout of this repository (`<wt>`) and builds
the same LP: `make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60,
seed=0)`, design window the first 42 periods, Q = 2, the groups whose root
reduced cost fits in the gap to the optimum and the disjoint pairs of them whose
reduced costs fit together. All single-threaded (OMP, OpenBLAS, MKL and numba at
1 thread), on 4-core containers. The optima: 20 markets 5.0738116454, 24
4.5336033175, 30 4.3834205759, 40 4.8890564695 (`columns.solve_exact`).

| script | what it measures |
| --- | --- |
| `rlt_scale.py <wt> <n> <solver> <time_limit> [opt=val ...]` | builds the LP (vectorised), solves it with highspy (`simplex`, `ipm`, `pdlp`) or Clarabel (`clarabel`), and forms the weak-duality bound from the returned duals |
| `pge.py <wt> <out.json> 40` | the pair-gap elementary inequalities (the relaxation's projection that needs no pair variables) |
| `rlt_lag.py`, `rlt_da.py` | the Lagrangian bound by blocks: subgradient and volume steps, and a monotone dual ascent (negative results) |
| `rlt_bundle_box.py <wt> <out.json> <iterations> <D0> [seconds]`, `rlt_bundle_l1.py <wt> <out.json> <iterations> <w0> [seconds]` | a disaggregated bundle on the same blocks, LP master in highspy kept across iterations: l-infinity box trust region (Liu 2019), and an l1 proximal term; one line per iteration on stdout (negative results; runs used D0 = 0.05, w0 = 0.1 and 0.02, seconds 3000 and 2400) |
| `rlt_hg.py <wt> <n> <Q> <passes> <share> <out.json>` | the dual ascent of Adams, Guignard, Hahn and Hightower (2007, Steps 2a, 3b and 3c) on the same blocks, each pair's copies pooled before a block is solved (negative result; arms 20:4 and 40:2) |
| `node_lp.py <wt> <n> <Q> <seed> <depth> <out.json> run\|check [arms]` | proof-tree nodes from the optimum under the root duals, the LP over the groups left (every node, or at one depth with its duals inherited), DeLuxing's restricted LP and Lemma 1's rows; no library search (negative result, roadmap phase 5g item 6) |
| `node_lp_vtree.py <wt> <dir> <out.json>` | the library's volume tree on the same arms, at 50 steps with and without fixing and at 0 steps |
| `sparse_ipm.py`, `sparse_ipm2.py` | the support-restricted interior point with pair pricing (Zanetti and Gondzio), first and second version; `sparse_ipm2.py` writes a MOSEK-style log to a file |
| `sparse_ipm_rca.py` | `sparse_ipm2.py` with the RCA's switches: `SHIFT=maxdiag\|diagrel`, `GUARD=0\|1`, `LEAVE=off`, `LEAVE_CAP=f`, `FR=<npz>`, `DUMP_AT`/`DUMP_PREFIX`; per-iteration linear-system residuals at DEBUG |
| `iter_cost.py` | one iteration's time by step at 24 markets |
| `rca24_restricted.py <wt> <dump.npz>` | the frozen support's restricted LP (HiGHS) and the rank of A_J |
| `rca24_direction.py <wt> <dump.npz> ...` | the Newton direction recomputed with six solve variants |
| `rca_rank.py <wt> <n>` | the rank of the full standard-form LP |
| `rca_presolve.py <wt> <n>` | singleton-row and forcing-constraint presolve, rank and strict feasibility after it |
| `rca_facial.py <wt> <n> <out.npz>` | primal-side facial reduction (uncertified; at 24 markets it removed feasible columns) |
| `rca_facial2.py <wt> <n> <out.npz>` | dual-side facial reduction with exposing-vector certificates (`HIGHS_LOG=<file>` for the solver's log) |
| `run_general.sh <wt> <python> <out> <n> <seed>` | step 1 after the RCA, for one arm: the HiGHS reference, the certified facial reduction, and the working configuration on the face and on the unreduced LP; one summary line per step in `<out>/summary.log` |
| `run_scaling.sh <wt> <python> <out> <g> <p> [...]` | step 2, criterion 3: for each pair of factors, the reference and the fixed configuration on the unreduced LP, one line per LP in `<out>/scaling.log` |
| `pair_cg.py <wt> <n> <ref> <log> [init] [enter] [age] [M] [rounds]` | pair generation between solves: the restricted LP by HiGHS's interior point to a tolerance that follows the gap, every pair priced after each solve, pairs leaving after `age` rounds at zero |
| `rlt_rowgen.py <wt> <n> <ref> <log> [ENTER=2000] [M=100] [SEED_S=root\|none]` | rows and pairs generated together: one surrogate row per group, its full block added when violated, pairs priced each round; one line per round to the log (negative result: the blocks of nearly every group enter) |
| `market_pair_blocks.py <wt> <n> <share\|gap> <seconds>` | the bound of a Lagrangian whose blocks are pairs of markets, with prices on single groups only, by separated clique rows |
| `benders_pairs.py <wt> <n> <ref> <log> [rounds] [seconds]` | the relaxation's bound by cuts in the group variables (Benders decomposition, the pair variables as the subproblem); lists no pair, so it runs where the LP cannot be built. `NORM=l1\|box`, `SEP_SOLVER=simplex\|ipm`, `INOUT=<lam>`, `CHECK=1` (every cut tested on the pair LP's solution), `SAVE_CUTS=<npz>`, `Z_UPPER=<cost>` for an arm with no proved optimum |
| `cut_tree.py <wt> <n> <cuts.npz> <log> [node_limit]` | the saved cuts carried into the gated search and the volume tree as shifted costs, and elimination alone; `SURVIVORS=<npz>` adds elimination at the pair LP's duals (written by `rlt_scale.py` under `SAVE_SURVIVORS=<npz>`) |
| `lp_tree.py <wt> <n> <cuts.npz> <log> [node_limit]` | a proof tree bounded by HiGHS at every node, with the saved cuts as rows of each node's LP |
| `halves.py <wt> <n> <z> <log> [node_limit]` | a proof tree that branches on halves (one or two markets), bounded by HiGHS at every node, its leaves (every half fixed) solved by minimum-weight perfect matching; `BRANCH=multi\|binary`, and `GROUP=1` also runs `lp_tree.py`'s tree with no cuts on the same LP code (negative result) |


`GROUP_GAP_FACTOR=<g>` and `PAIR_GAP_FACTOR=<p>` (default 1) keep the groups, and the pairs, whose reduced costs fit in that multiple of the gap: weaker but valid relaxations with more pairs per row.

`PANEL_SEED=<s>` (default 0) selects the panel seed for every script that builds the LP through `rlt_scale.py`; for a seed other than 0 the optimum comes from `columns.solve_exact`.

The RCA's runs, in the order the ladder used them (24 markets, reference value
4.344031 from HiGHS simplex on the full LP):

```
# the stall, reproduced, with state dumps
DUMP_AT="40,50,53,55,58,62,65" DUMP_PREFIX=rca24 python -u sparse_ipm_rca.py <wt> 24 4.344031 rca24.log 0.5 0.1 0.001 0.25 66
python -u rca24_restricted.py <wt> rca24_53.npz
python -u rca24_direction.py <wt> rca24_40.npz rca24_53.npz rca24_58.npz
# the ablation arms (log arguments: init 0.5, enter cap 0.1 m, enter tolerance 1e-3, cheap share 0.25, 200 iterations)
SHIFT=diagrel GUARD=0                 python -u sparse_ipm_rca.py <wt> 24 4.344031 A1.log 0.5 0.1 0.001 0.25 200
SHIFT=maxdiag GUARD=1                 ... A2.log ...
SHIFT=diagrel GUARD=1                 ... A3.log ...
SHIFT=diagrel GUARD=1 LEAVE=off       ... A4.log ...
SHIFT=diagrel GUARD=1 LEAVE_CAP=0.02  ... A5.log ...
SHIFT=diagrel GUARD=0 LEAVE=off       ... A6.log ...
# facial reduction, certified, then the original and the fixed settings on the face
HIGHS_LOG=fr2_24_highs.log python -u rca_facial2.py <wt> 24 fr2_24.npz
FR=fr2_24.npz                                          python -u sparse_ipm_rca.py <wt> 24 4.344031 face_orig.log 0.5 0.1 0.001 0.25 200
FR=fr2_24.npz SHIFT=diagrel GUARD=1 LEAVE_CAP=0.02     ... face_fixed.log ...
FR=fr2_24.npz SHIFT=diagrel GUARD=1 LEAVE=off          ... face_fixed_noleave.log ...
```


The runs after the RCA (the roadmap's subsections "After the RCA" to "What the
bound does for the proof"):

```
# other arms and seeds (one line per step in <out>/summary.log)
bash run_general.sh <wt> <python> <out> <n> <seed>          # n, seed: 20 0; 24 0 1 2; 30 0 1 2
# the support as pairs grow (24 markets): group and pair factors 1 1, 1 1.5, 1 2, 1.25 1.25, 1.5 1.5, 1.75 1.75
bash run_scaling.sh <wt> <python> <out> 1 1 1 1.5 1 2 1.25 1.25 1.5 1.5 1.75 1.75
python -u pair_cg.py <wt> 24 4.344031 cg24_keep.log 0.5 0.1 1000000     # no pair leaves
python -u pair_cg.py <wt> 24 4.344031 cg24_age2.log 0.5 0.1 2           # leaves after 2 rounds at zero
# the dual ascent with complementary splits (share 0.7; also 0.5, 0.9, 1.0 at 20 markets)
python -u rlt_hg.py <wt> 20 4 15 0.7 hg20.json
python -u rlt_hg.py <wt> 40 2 6 0.7 hg40.json
# node bounds (n 12: Q 2 3, seeds 0-4, depths 0-3, arms ABCRDE; n 16 and 20: Q 2 3, seeds 0-9, depths 1 2)
python -I node_lp.py <wt> 12 2 0 1 out.json check ABCRDE      # validity: every arm reaches a design of cost z
python -I node_lp.py <wt> 20 3 0 1 r_20_3_0_1.json run ABCDE
python -I node_lp_vtree.py <wt> <dir of r_*_1.json> vt.json
# the cut loop
CHECK=1 python -u benders_pairs.py <wt> 20 5.0738116454 b20.log 2000 300
CHECK=1 python -u benders_pairs.py <wt> 24 4.344031 b24.log 2000 3600
python -u benders_pairs.py <wt> 40 4.623153 b40.log 2000 5400
NORM=box python -u benders_pairs.py <wt> 24 4.344031 b24_box.log 300 3600
INOUT=0.5 python -u benders_pairs.py <wt> 40 4.623153 b40_io.log 2000 5400
SEP_SOLVER=ipm python -u benders_pairs.py <wt> 40 4.623153 b40_ipm.log 400 1500
Z_UPPER=9.0415505 SEP_SOLVER=ipm python -u benders_pairs.py <wt> 120 nan b120.log 600 6000
# what the cuts do to the proof
SAVE_CUTS=cuts24.npz python -u benders_pairs.py <wt> 24 4.344031 b24.log 300 3000
SAVE_CUTS=cuts40.npz python -u benders_pairs.py <wt> 40 4.623153 b40.log 200 3000
SAVE_SURVIVORS=surv24.npz python -u rlt_scale.py <wt> 24 ipm 800
CUTS=0,25,50,100,200,300 SURVIVORS=surv24.npz python -u cut_tree.py <wt> 24 cuts24.npz t24.log
CUTS=0,25,50,100,125 python -u cut_tree.py <wt> 40 cuts40.npz t40.log
CUTS=0,25,100,300 python -u lp_tree.py <wt> 24 cuts24.npz lp24.log
CUTS=0,25,50,100,200 python -u lp_tree.py <wt> 40 cuts40.npz lp40.log
# the search over halves, from the optima above
GROUP=1 python -u halves.py <wt> 24 4.5336033175 h24.log
GROUP=1 python -u halves.py <wt> 40 4.8890564695 h40.log
BRANCH=binary python -u halves.py <wt> 24 4.5336033175 b24.log
BRANCH=binary python -u halves.py <wt> 40 4.8890564695 b40.log
```

The Mediterranean arm of the first table is not built by these scripts: it is
`rlt_scale.py` with the panel replaced by the 26 never-treated units with
`mediterranean == 1` of `data/RawData/hotelex.csv`
(github.com/jgreathouse9/GSUmetricspolicy, commit 2702b63), periods 188 to 239,
outcome `indexed_price`, unit `id`, every period in the design window.
