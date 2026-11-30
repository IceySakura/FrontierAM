# Species Tree Inference from Gene Trees

## Method

The program infers a species tree from 50 unrooted gene trees.  The data are
extremely noisy: individual gene trees miss roughly 64% of the true splits,
both because of incomplete lineage sorting (ILS) and because each gene tree is
estimated from only 200 bp.  The method therefore combines a robust global
distance signal with a conservative local split-support refinement.

1. **Parsing and unrooting.**  Every gene tree is parsed and converted into an
   unrooted binary graph.  The serialisation root is suppressed, so the graph
   is the true unrooted tree.

2. **Robust edge weighting.**  For every internal vertex the three incident
   subtrees are extracted.  An edge weight is derived from the estimated gene
   tree branch length:
   `w = min(1, length / 0.005)`.
   Edges whose estimated length is essentially zero are arbitrary resolutions
   produced by the tree estimator and receive weight zero, while well-supported
   edges keep unit weight.  This removes most of the gene-tree estimation noise
   while retaining the coalescent signal.

3. **Weighted topological distance.**  The weighted topological distance
   between every pair of taxa is accumulated over all genes.  Under the
   multi-species coalescent this distance is a noisy linear function of the
   species-tree distance, so it carries a consistent topological signal even
   under high ILS.

4. **Neighbour joining.**  A neighbour-joining tree is built from the averaged
   distance matrix.  This gives a globally consistent backbone.

5. **Conservative split-support refinement.**  For every internal edge of the
   NJ tree the two alternative NNI resolutions are scored by the total
   branch-length-weighted support of the resulting split among the gene trees.
   A move is accepted only when it improves the support by at least one
   full-weight gene edge.  The threshold suppresses the many marginal, locally
   attractive but globally wrong swaps that the raw split counts would
   otherwise make.  Sweeps are repeated until no move passes the threshold.

Only the input file is used; no external data, network access or
instance-specific parameters are involved.  The program is single-threaded and
uses a few megabytes of memory.

## Files

- `infer.cpp` - complete C++ implementation (standard library only).
- `refine.hpp` - tree/split refinement helpers.
- `build.sh` - offline build script (one `g++ -O2` invocation).
- `run.sh` - entry point: `./run.sh INPUT OUTPUT`.

## Running

```sh
./build.sh            # optional; run.sh builds automatically if needed
./run.sh /path/to/genes.tre /path/to/pred.tre
```

Runtime is well under one second per instance on a single core.
