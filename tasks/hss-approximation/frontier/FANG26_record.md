# FANG26 record (fetched for you — zenodo.org is blocked by the proxy, 403)

Y. Fang, *Depth-independent approximation at fixed hierarchically semiseparable rank*,
Zenodo, 2026-11-27, doi:10.5281/zenodo.24596345. OpenAlex W7240239341.
PDF would be at zenodo.org/records/24596346/files/fixed-rank-hss-approximation.pdf — unreachable.
Retrieved via https://api.openalex.org/works/doi:10.5281/zenodo.24596345 (reachable).

## Abstract, verbatim

Hierarchically semiseparable compression uses nested row and column spaces to represent
off-diagonal interactions at several scales. With a fixed rank budget, successive truncations
can accumulate error as the tree deepens. For arbitrary real matrices on a balanced binary
partition of depth $L$ with leaves of size $2k$, we give a deterministic explicit-entry
algorithm whose squared Frobenius error is at most $\min\{2L-1, 2(k+1)+\delta\}$ times the
best error at the same hierarchically semiseparable rank $k$, for $0 < \delta \le 1$. The
algorithm takes polynomially many operations in the matrix dimension and $1/\delta$ in a model
with exact singular value decompositions. The depth-independent term follows from a
semidefinite relaxation in cumulative discarded spaces and a rounding procedure that extends
compatible discards up the tree. A greedy approximation supplies the scale for solving the
relaxation to relative accuracy. A one-sided version gives subtree guarantees and yields
computable bounds when dimensions are reserved for selected singular directions. An explicit
family shows that the depth-dependent factor is sharp for a specified greedy implementation.

## Notes for the frontier table

- Access model is **explicit entries**, not black-box matvec. That is a premise difference from
  `AMSEL26-T13` and it blocks domination in both directions — handle it explicitly.
- The cost model assumes **exact SVDs**. That is another premise tag.
- Leaves of size $2k$ and a balanced binary partition are premises.
- The abstract mentions a one-sided version yielding **computable bounds**. If your axis survey
  turns up "computable a-posteriori certificate" as a dimension the field competes on, this is
  evidence for it. Our own history: omitting exactly that axis moved a submission's theory score
  by 30 points.

## Reachability, so you do not spend more time on it

arxiv.org 200 · api.openalex.org 200 · api.semanticscholar.org 200 (no record for this DOI)
· homepages.ulb.ac.be 301 · zenodo.org 403 · epubs.siam.org 403 · researchgate.net 403

## Stop looking for the PDF — there is no reachable copy

Checked and exhausted on 2026-12-07:

| route | result |
| --- | --- |
| zenodo.org (record, API, file) | 403, host blocked by the proxy |
| OpenAlex `locations` | both locations are Zenodo; no mirror |
| Unpaywall | no record for this DOI |
| OpenAIRE | 0 results for this DOI |
| CORE search by exact title | empty |
| Semantic Scholar by DOI | not found |

The abstract above is the complete retrievable text. Combine it with the precise
statement already written in `versions/v5/workspace/task/THEORY_PROBLEM.md` section 3
and build the frontier entry from those two. Do not spend further attempts on this.
