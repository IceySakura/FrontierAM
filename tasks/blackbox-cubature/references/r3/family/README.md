# Per-family reference of blackbox-cubature v3.8

One program, one human method per hidden family (`analysis/FAMILY_BASELINES.md` section 5). The grading driver tells
only this reference the instance's family (`family` in the init message, `--reveal-family`); every parameter of the
instance (direction, centre, subspace, threshold) is still estimated from queries within the same budget and time limit.

| Families | Method (`solution.py`) |
| --- | --- |
| H3t, C1t, C5 | `rareis`: adaptive importance sampling from conditional samples (Au and Beck 1999) |
| lv_digital | `tailpre2`: preintegration along the mean of the conditional law, jump located on every line |
| all others | `gpca`: GPCA-RQMC (Xiao and Wang 2019), the reference of v3.1 to v3.7 |

The other methods in `solution.py` (`preint`, `preint0`, `tailpre`, `ds`, `ceis`) are the candidates that were measured
and not chosen. `method.txt` next to `solution.py`, if present, forces one method (candidate measurements);
`../local_check.py` compares methods in-process on the samples and feedback instances.
