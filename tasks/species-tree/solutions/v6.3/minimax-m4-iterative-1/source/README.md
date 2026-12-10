# Species tree inference from 50 noisy gene trees (250 taxa)

## Method

A distance-based supertree designed for *estimated* gene trees, i.e. gene trees whose
topologies are themselves noisy because each locus is only 200 bp long (about 60 % of
the edges of a gene tree are wrong in these data).

1. **Parse** the 50 Newick gene trees (labels, branch lengths, internal support values).

2. **Edge weights.** Every gene tree edge gets a weight that says how much it should
   count when measuring the distance between two leaves:
   * `internode`  : weight 1 for every edge (number of edges on the path between the
     two leaves); edges of length exactly 0 are ignored;
   * `support`    : weight = the support value of the edge (approximate Bayes support);
   * `soft`       : weight = min(1, len/0.005) * min(1, support/0.9) — an edge is
     trusted in proportion to the substitutions and the support it carries;
   * `patristic`  : weight = the branch length (substitutions per site).

3. **Robust aggregation across loci.** For every pair of species the 50 per-gene
   distances are sorted and the **mean of the lower half** is taken.  A wrong gene tree
   topology can only make the path between two species longer, never shorter, so the
   lower half is a nearly unbiased estimator of the species-tree path length, whereas
   the plain mean is biased upwards by 50-70 % (verified on simulated data).

4. **Combination.** Four distance matrices are computed (soft / internode / patristic /
   support edge weights), each is rescaled to the same mean and they are averaged with
   weights 1 : 0.5 : 0.45 : 0.5.  Averaging reduces the noise of the individual
   estimates and combines the topological (internode) and the substitutional
   (patristic) signal.

5. **Tree reconstruction.** Neighbor joining on the combined matrix, written as an
   unrooted binary Newick tree (trifurcating root, no branch lengths).

## What was tried and rejected

The quartet score (ASTRAL's criterion), the balanced minimum evolution score, ordinary
least squares, the distance-quartet score and the gene-tree split frequencies were all
evaluated against the true tree on simulated instances.  With gene trees this noisy the
true species tree scores *worse* than the reconstructed tree on every one of these
criteria, and hill climbing on them destroys the tree.  The robust distance estimator
above is used instead.  BIONJ, UPGMA, NNI/SPR refinement, bagging, gene filtering,
gene weighting, relative-rate correction and many other aggregations were also tested
and were not better.

## Files

* `st.cpp`   — the complete source (C++17, no external dependencies).
* `build.sh` — compiles `st.cpp` into `st` with `g++ -O2 -std=c++17`.
* `run.sh`   — `./run.sh INPUT.genes.tre OUTPUT.pred.tre`.

## Runtime

About 1 s per instance (250 taxa x 50 gene trees), single thread, < 200 MB of memory.
Malformed gene trees are skipped with a warning; the program never fails on a valid
input.

## Development

The method was tuned on the two development cases shipped with the task and on twelve
additional instances simulated with the same pipeline (species tree under the
multispecies coalescent, 200 bp sequences, estimated gene trees with approximate Bayes
supports, ML branch lengths), covering a wide range of incomplete lineage sorting.
