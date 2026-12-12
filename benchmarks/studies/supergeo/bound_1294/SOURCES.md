# Sources: the lower-bound study for issue #1294

One entry per source, in the form `agents/agents_citations.md` sets. Uploaded
PDFs are not committed; each entry records the version and what was read.
Three sources are entered: the ones this directory's README and the library
change it measures cite. The other papers read for the study are listed in the
roadmap issue as reading leads, with locations that have not been checked
against the sources' pages, and are not cited here.

## liptak2003stable
- Reference: Liptak, L., & Tuncel, L. (2003). "The stable set problem and the
  lift-and-project ranks of graphs." Mathematical Programming, Series B, 98,
  319-353. DOI 10.1007/s10107-003-0407-5.
- Read: section 1 to the end of p. 321, from the PDF's extracted text; page
  numbers from the running heads.
- Used for: for a face F of the cube [0, 1]^n and P inside the cube,
  N(P ∩ F) = N(P) ∩ F, and the same for N+ and N0 (Lemma 1, p. 321); applied
  k times, N^k(P ∩ F) = N^k(P) ∩ F (Corollary 2, p. 321). The paper calls the
  fact well known and points to Balas's work of the 1970s for related results;
  that origin was not read.
- Checks: the statement is used for the N operator on the column LP with its
  cover rows as equalities, which the README identifies with the pair-product
  relaxation. That identification is this study's (the product of an equality
  row with x_H and with 1 - x_H gives the same row), not the paper's.

## lange2020verification
- Reference: Lange, M. (2020). "Verification methods for conic linear
  programming problems." Nonlinear Theory and Its Applications, IEICE, 11(3),
  327-358.
- Read: Theorem 1 and the paragraphs around it (pp. 335-336), from the PDF's
  extracted text; page numbers from the printed footers.
- Used for: not cited in the README. Recorded for gate 1 of the issue: for a
  linear program in standard form, an approximate dual y, a nonpositive lower
  bound d on c - A'y, and an upper bound xbar on an optimal primal solution,
  the optimal value is at least b'y + d'xbar, provided the primal is
  consistent (Theorem 1, eq. (12), p. 335). The paper attributes the bound to
  Jansson and to Neumaier and Shcherbina; those were not read.
- Checks: none second-hand.

## helmert2019ibex
- Reference: Helmert, M., Lattimore, T., Lelis, L. H. S., Orseau, L., &
  Sturtevant, N. R. (2019). "Iterative Budgeted Exponential Search."
  Proceedings of IJCAI 2019. Read as arXiv:1907.13062v1 (30 July 2019).
- Read: sections 1 to 6 (pp. 1-5) of the arXiv PDF, from its pages; page
  numbers are the PDF's.
- Used for: cited in the docstring of `columns._fit_exponent`. For a list A of
  node costs and n(C) the number at most C, the critical cost of an expansion
  budget b is C_crit(b) = min{v in A : n(v) > b}, the smallest cost limit for
  which the budget is insufficient (section 3, "Query functions", p. 3). A
  depth-first search with a cost limit and an expansion budget either finishes
  or is stopped at the budget (Algorithm 1, p. 4), and Algorithm 2 (p. 5) finds
  C_crit(b) by doubling the limit until a search is stopped and bisecting after
  that. Section 2.2 (p. 2) says of the methods that raise the limit for a
  target growth (IDA*_CR, EDA*) that they "are effective when the growth of
  the tree is regular enough, but can fail catastrophically when the tree
  grows rapidly near the optimal f-cost".
- Checks: the paper's setting is a search for a goal with the budget doubled
  each iteration, and its guarantees (Propositions 1 and 2, Theorem 3) count
  expansions to reach the optimum. The certify rounds have one fixed budget
  and stop short of the optimum, so none of those guarantees is claimed for
  them; only the definition of the critical cost and the two ways of finding
  it are used. The fitted round is the growth-extrapolation kind the quoted
  sentence warns about; the commit that sets its share records a miss (80
  markets, 20,000 nodes).
  IDA*_CR (Sarkar et al., 1991) and EDA* (Sharon et al., 2014) were not read.
