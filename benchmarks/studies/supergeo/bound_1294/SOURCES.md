# Sources: the lower-bound study for issue #1294

One entry per source, in the form `agents/agents_citations.md` sets. Uploaded
PDFs are not committed; each entry records the version and what was read. Two
sources are entered: the ones this directory's README cites. The other papers
read for the study are listed in the roadmap issue as reading leads, with
locations that have not been checked against the sources' pages, and are not
cited here.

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
