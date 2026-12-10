# Species tree from noisy gene trees (250 taxa)

## What it does

`spp` reads the 50 estimated gene trees (one Newick per line) and writes one
unrooted binary species tree over the same 250 leaf labels.

Method (all implemented from scratch in `spp.cpp`; no external code, no
network, no third-party libraries):

1. **Parse** every gene tree and turn each internal edge into a *split* (bit
   set of the leaves on the side that does not contain the outgroup `0`).
   Each split keeps its branch length and its approximate Bayesian support.
2. **Weight** every gene split with the maximum-likelihood weight of a noisy
   three-state observation, `w = log(2p/(1-p))`, where `p` is the probability
   that a quartet induced by that split is resolved the same way in the
   species tree.  `p` comes from a fixed table indexed by the support value
   and the branch length (see *Calibration*).  Splits without a reported
   support (or without a branch length) fall back to the corresponding
   marginal table.
3. **Score** each distinct split by the total weight of the gene-tree edges
   that carry it, and build the species tree greedily: splits are taken in
   decreasing score and kept whenever they are compatible with all splits
   already kept (maximum-weight compatible subset).  The remaining
   polytomies are resolved arbitrarily, which never removes a kept split.
4. **Output** a Newick tree rooted at an internal trifurcation.

The program is single threaded and deterministic; no randomness is used in
inference.  Typical run time is well under one second per instance.

The source also contains (a) the calibration mode used offline during
development (`--calib truth.tre`, Monte-Carlo estimate of the support/length
-> `p` table) and (b) an NNI hill-climbing refinement on a normalised
edge-based quartet score, which is disabled in the shipped configuration
(exhaustive experiments on the development instances showed it to hurt).

## Calibration

The support/length -> `p` table was estimated once, offline, from the two
development instances shipped in `samples/`: for every gene-tree split, 40
random quartets induced by it were drawn and scored against the development
truth tree.  The resulting table is hard-coded as constants in `spp.cpp`
(`PW`, `PWL`, `PWS`).  Nothing is fitted per instance, and no instance
fingerprinting, cross-instance caching or communication is performed.

## Build / run

Dependencies: a C++17 compiler (`g++`), POSIX shell.

```sh
./build.sh                 # compiles spp.cpp -> ./spp   (optional; binary is built once by the evaluator)
./run.sh /abs/in/genes.tre /abs/out/pred.tre
```

`run.sh` takes the input and output paths, writes exactly one Newick tree
terminated by `;` to the output path and exits 0.  Diagnostics go to stderr.

Development self-check:

```sh
dev=/workspace/samples
./run.sh "$dev/cases/001/genes.tre" "$PWD/pred.tre"
python3 "$dev/check_rf.py" "$dev/cases/001/truth.tre" "$PWD/pred.tre"
```

Measured on the two development instances: normalized RF error 0.174
(43/247 missed splits) and 0.255 (63/247).
