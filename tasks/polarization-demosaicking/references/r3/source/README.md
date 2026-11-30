# polarization-demosaicking reference r3 (50-point anchor, frozen 2026-11-30)

LEIC (Liu et al. 2024; the authors' LEPD/LEIC code) reimplemented in numpy only, with the maintainer reference's mirror
extension; outputs equal the maintainer's Python port to 1e-13 at the authors' parameters. Parameters tuned on the 16
held-out feedback scenes by coordinate descent (../SELECTION.md): gradient classifier temperature 0.5 (author 1),
neighbour/orthogonal weight ratio 1 (author sqrt 2); correction gain, second-order multiplier and kernel as the author.
