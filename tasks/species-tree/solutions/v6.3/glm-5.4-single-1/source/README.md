# Species-tree inference from estimated gene trees

## Method

The program infers an unrooted binary species tree from 50 estimated gene
trees, each covering the same 250 taxa (outgroup `0`, ingroups `1`..`249`).

1. **Parse** each gene tree and extract every internal-edge split as an
   unrooted bipartition. Splits are oriented so that the represented side does
   not contain the outgroup.
2. **Weight every gene-tree edge** by `support^1.5` (missing supports use the
   neutral value 0.5). Supports are the only reliability signal used; branch
   lengths are read but not used in the default objective.
3. **Weighted consensus**: accumulate the weights of each split over the 50
   genes and greedily select the highest-weight splits that are pairwise
   compatible (a laminar family), until the tree is resolved.
4. **Local refinement**: starting from the greedy tree, perform NNI moves that
   increase the total weight of the splits displayed by the tree. The tree is
   kept fully binary at all times.
5. **Write** one Newick tree with a trifurcating root. The output is
   deterministic; no random seed is required.

The implementation is a single C++17 file (`species.cpp`), uses only the
standard library, and runs in well under a second on the 250-taxon instances.

## Dependencies

- A C++17 compiler (`g++`).
- POSIX `sh` for the wrapper scripts.
- Python 3 is only needed for the provided sample checker, not at runtime.

## Build

```sh
./build.sh
```

## Run

```sh
./run.sh /absolute/input/genes.tre /absolute/output/pred.tre
```

The program reads the gene trees, writes one semicolon-terminated Newick tree
to the output path, and exits 0 on success. Diagnostics go to standard error.

## Files

- `species.cpp` - inference source.
- `build.sh` - offline build (no arguments).
- `run.sh` - entry point used by the evaluator.
- `README.md` - this file.
