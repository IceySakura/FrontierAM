# Cached Endorsed Public Dataset Provenance (`galerkin-amg-v3`)

Downloaded and verified on 2026-12-07.

## 1. SPE10 Model 2 Permeability Field (`spe10_model2_permx.npz`)

- **Citation**: M. A. Christie & M. J. Blunt, *Tenth SPE Comparative Solution Project: A Comparison of Upscaling Techniques*, SPE Reservoir Evaluation & Engineering **4**(4) (2001) 308–317.
- **Public-domain source**: OPM `opm-data` mirror of the SPE10 Model 2 dataset (`https://raw.githubusercontent.com/OPM/opm-data/master/spe10model2/SPE10MODEL2_PERM.INC`; original SPE CSP portal `https://www.spe.org/web/csp/datasets/set02.htm`).
- **Raw file SHA-256**: `1829e331b64d2efb416fc40f4d68388087a11e4f7ff5ac6866eb8f1a88f8993d` (`57,946,924` bytes).
- **Cached file**: `spe10_model2_permx.npz` (`5,935,197` bytes, SHA-256 `c5a5ee40e4a17a61b0d7cb9306ffdf604dc1aae40cff785cc54ed66dde191980`), containing lossless `float64` array `permx` of shape `(60, 220, 85)` in Fortran order (`PERMX == PERMY` on all `1,122,000` cells; cell dimensions `dx = 20 ft, dy = 10 ft, dz = 2 ft`).
- **Usage**: Family `spe10_channel_2d` extracts contiguous `60 x ny` slices (`ny in {36, 48, 60, 75, 90, 108}`) from the 50 Upper Ness fluvial channelized layers (layers 36–85, 0-indexed `35..84`), discretizes with exact two-point flux approximation (TPFA) harmonic-mean face transmissibilities using the physical `dx = 20 ft, dy = 10 ft` cell aspect ratio (`0.5` in x, `2.0` in y), applies standard SPE10 five-spot corner/center well Dirichlet pins (`2 * k`), and applies a hidden random symmetric permutation.

## 2. SuiteSparse Matrix Collection Real Graphs (`suitesparse_mesh24.npz`)

- **Citation**: T. A. Davis & Y. Hu, *The University of Florida Sparse Matrix Collection*, ACM Trans. Math. Softw. **38**(1) (2011) Article 1; graph Laplacian conversion and benchmark corpus following O. E. Livne & A. Brandt, *Lean Algebraic Multigrid (LAMG): Fast Graph Laplacian Linear Solver*, SIAM J. Sci. Comput. **34**(4) (2012) B499–B522 (§5.1).
- **Source URL pattern**: `https://sparse.tamu.edu/MM/<Group>/<Name>.tar.gz`.
- **Selection rule**: Non-duplicate, non-random real-world SuiteSparse graphs/meshes/power grids/road networks whose largest connected component satisfies `1900 <= n_lcc <= 6700`, `2.5 <= avg_deg <= 10`, and bounded maximum degree `max_deg <= 19` (excluding extreme star/super-hub graphs where pairwise aggregation suffers catastrophic fill-in or exceeds the cycle-work budget under the weak anchor `r1/weak`), stratified into 6 size buckets of 4 distinct graphs each (24 graphs total).
- **Cached file**: `suitesparse_mesh24.npz` (`533,245` bytes, SHA-256 `e4e56d3e5f7a82847534278a7b0fae2cf78badeed90654fc3bea873c7d1a66da`), storing the exact upper-triangular positive-weighted undirected adjacency edge list of the largest connected component for all 24 graphs. Per-graph archive SHA-256 hashes are recorded in `suitesparse_manifest.json`.
- **Conversion to SWCDDM**: Following Livne & Brandt (2012 §5.1), discard self-loops, take absolute off-diagonal weights (unit weight for pattern/binary graphs), symmetrize directed graphs by summing both directions (halving already-symmetric matrices), extract the largest connected component, form the exact graph Laplacian `L = D - W`, add sparse Dirichlet boundary pins (`max(5, round(0.005 * n))` seed-selected vertices pinned with weight equal to their weighted degree), and apply a hidden random symmetric permutation.

| # | Bucket | SuiteSparse ID | LCC `n` | Undirected edges | Avg deg | Max deg | Description |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | `AG-Monien/netz4504` | 1961 | 2578 | 2.63 | 8 | 2D/3D unstructured FEM mesh graph |
| 1 | 0 | `DIMACS10/delaunay_n11` | 2048 | 6127 | 5.98 | 13 | 2D Delaunay triangulation graph |
| 2 | 0 | `HB/blckhole` | 2121 | 6370 | 6.01 | 19 | 3D structural connectivity graph |
| 3 | 0 | `HB/lshp2233` | 2233 | 6552 | 5.87 | 6 | L-shaped thermal finite-element mesh |
| 4 | 1 | `AG-Monien/diag` | 2559 | 4092 | 3.20 | 4 | 2D unstructured FEM mesh graph |
| 5 | 1 | `HB/lshp2614` | 2614 | 7683 | 5.88 | 6 | L-shaped thermal finite-element mesh |
| 6 | 1 | `Gleich/minnesota` | 2640 | 3302 | 2.50 | 5 | Minnesota planar road network |
| 7 | 1 | `HB/dwt_2680` | 2680 | 11173 | 8.34 | 18 | Structural engineering finite-element mesh |
| 8 | 2 | `HB/sstmodel` | 2730 | 9702 | 7.11 | 17 | Structural connectivity graph |
| 9 | 2 | `Bai/pde2961` | 2961 | 5812 | 3.93 | 4 | 2D PDE discretization graph |
| 10 | 2 | `HB/lshp3025` | 3025 | 8904 | 5.89 | 6 | L-shaped thermal finite-element mesh |
| 11 | 2 | `AG-Monien/grid2_dual` | 3136 | 6112 | 3.90 | 4 | Dual of 2D unstructured mesh graph |
| 12 | 3 | `AG-Monien/grid2` | 3296 | 6432 | 3.90 | 5 | 2D unstructured mesh graph |
| 13 | 3 | `HB/lshp3466` | 3466 | 10215 | 5.89 | 6 | L-shaped thermal finite-element mesh |
| 14 | 3 | `DIMACS10/delaunay_n12` | 4096 | 12264 | 5.99 | 14 | 2D Delaunay triangulation graph |
| 15 | 3 | `AG-Monien/airfoil1` | 4253 | 12289 | 5.78 | 9 | 2D airfoil finite-element graph (Livne & Brandt 2012 Fig. 8) |
| 16 | 4 | `AG-Monien/3elt` | 4720 | 13722 | 5.81 | 9 | 3-element airfoil finite-element mesh graph |
| 17 | 4 | `DIMACS10/uk` | 4824 | 6837 | 2.83 | 3 | 2D unstructured FEM graph (Walshaw/DIMACS10) |
| 18 | 4 | `Newman/power` | 4941 | 6594 | 2.67 | 19 | Western US electrical power grid |
| 19 | 4 | `HB/bcspwr10` | 5300 | 8271 | 3.12 | 13 | Eastern US electrical power grid |
| 20 | 5 | `AG-Monien/ukerbe1` | 5981 | 7852 | 2.63 | 8 | 2D unstructured finite-element graph |
| 21 | 5 | `Pothen/barth4` | 6019 | 17473 | 5.81 | 12 | 2D CFD unstructured finite-element mesh |
| 22 | 5 | `Alemdar/Alemdar` | 6240 | 18168 | 5.82 | 9 | 2D finite-element mesh |
| 23 | 5 | `Pothen/barth` | 6691 | 19748 | 5.90 | 12 | 2D CFD unstructured finite-element mesh |
