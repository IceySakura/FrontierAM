# Species tree inference from 50 estimated gene trees (250 taxa)

## Usage
```sh
./build.sh          # optional: compiles src/species_tree.cpp with g++ (offline, ~2 s)
./run.sh /absolute/path/genes.tre /absolute/path/pred.tre
```

`run.sh` compiles the binary on first use if it is missing, so running `build.sh`
in advance is not required.  The program writes one unrooted binary Newick tree
covering exactly the taxa of the input and exits; a full instance takes about
0.2 s and a few tens of MB, far inside the 135 s / 4 GiB budget.  Diagnostics go
to stderr.

## Method

1. **Rooting the gene trees.**  Leaf `0` is the outgroup, so every gene tree is
   rooted on the pendant edge of that leaf.  For every gene tree and every pair
   of taxa the most recent common ancestor (MRCA) is located and its depth from
   the root is recorded twice: as the accumulated branch length and as a count
   of nodes.  Both are computed with a post-order block fill in O(n²) per gene.

2. **Per-gene standardisation.**  Each per-gene matrix is z-scored over all taxon
   pairs *before* averaging.  This step is worth more than everything else
   combined: the 50 loci have very different absolute depths and rates (the
   total tree length varies several-fold between loci), and removing that
   per-locus affine component removes most of the noise.  The two averaged
   matrices are standardised once more and combined with weights 2.5 (branch
   length depth) and 1 (node depth) into a distance matrix: a larger mean MRCA
   depth means more recent common ancestry, i.e. a smaller distance.

3. **Tree building.**  Standard Neighbour-Joining (Saitou & Nei 1987) on the
   combined matrix, then the tree is re-rooted on the outgroup's pendant edge and
   written out.

Under the multispecies coalescent the expected intralocus coalescence depth of a
pair of taxa is a monotone function of the age of their MRCA in the species tree,
which is why the mean MRCA depth is a valid distance for recovering the species
tree; that statistic is the basis of STAR / NJst (Liu et al. 2010, Liu & Yu 2011).
The per-locus standardisation is added here because of the large rate variation
between the 200 bp loci.

The source also contains (disabled by default, selected with environment
variables, not used for the submitted configuration) a quartet/triplet NNI local
search, a least-squares ultrametric NNI search, a BIONJ-style variance-weighted
agglomeration and a "collapse and rebuild" divide-and-conquer step.  All of them
were evaluated on the two development instances and on the public feedback set;
none of them improved the public score, so the submitted configuration keeps the
plain normalised-depth NJ pipeline.

## Dependencies
POSIX shell and a C++ compiler (g++), both part of the offline image.  No network
access, no external data, no randomness (so runs are deterministic).

## Files
- `src/species_tree.cpp` – complete source, single translation unit
- `build.sh` – compiles it (`g++ -O2`)
- `run.sh` – entry point
