"""Polarization-mosaic demosaicking: reconstruct the 0/45/90/135 degree intensity images
from a single-channel 2x2 polarization mosaic.

Model
-----
Let x_k be the four planes and decompose

    S = (x_0 + x_45 + x_90 + x_135) / 4        D_k = x_k - S     (sum_k D_k = 0)

The mosaic measures one plane per pixel, so with p(i,j) the 2x2 parity

    raw(i,j) = S(i,j) + D_{p(i,j)}(i,j)

Hence each of the four parity sub-grids is a *different phase sample of the same smooth
field S*, perturbed only by the small deviation of that parity's plane.  Therefore

  * separately upsampling the four sub-grids and averaging cancels the D terms and the
    phase-dependent interpolation error, giving a good full-resolution estimate of S
    (the average of four differently-phased interpolations has about half the error of one);
  * D_k is observed exactly on its own sub-grid and is upsampled from its own samples;
  * one refinement pass feeds the reconstruction back into S: the mean of the four
    reconstructed planes is a second estimate of S, because the independently interpolated
    deviations do not sum to zero and their mean is exactly the shared error that the
    constraint sum_k D_k = 0 says must vanish.

The estimate is x_k = S + D_k, with the observed sample written back at the plane's own
pixels (exact there, so 1/4 of each plane has zero error).

Scene adaptation
----------------
How much D should be smoothed, and how much the refinement should be trusted, depend on
whether the plane deviations are noise-like or carry real structure -- this varies between
scenes.  Both are driven by one mosaic-only statistic: the correlation between the
horizontally adjacent sub-grids.  Low correlation means the planes genuinely disagree
(structured deviations), so D is kept sharp and the refinement is weighted down; high
correlation means the deviations are mostly noise, so D is smoothed and the refinement is
trusted fully.  The mapping is continuous, so intermediate scenes get intermediate
treatment.  A high floor (_TMIN) keeps most of the smoothing even for the most structured
scenes: smoothing the deviations costs little there, whereas a sharp kernel loses a lot in
the noisy regime, which is the more common case.
"""
import numpy as np

# parity (row % 2, col % 2) -> sub-band index
#   (0,0) -> 90 deg, (0,1) -> 45 deg, (1,0) -> 135 deg, (1,1) -> 0 deg
_SUBPOS = [(0, 0), (0, 1), (1, 0), (1, 1)]
_PLANE_OF_SUB = [2, 1, 3, 0]        # output channel order is (0, 45, 90, 135)

_CAT = (-1 / 16, 9 / 16, 9 / 16, -1 / 16)                    # Catmull-Rom half-phase
_SHARP = _CAT
_SMOOTH = (1 / 8, 3 / 8, 3 / 8, 1 / 8)
_LO, _HI = 0.968, 0.978                                     # scene-statistic thresholds
_TMIN = 0.85                                                  # floor on the smoothing amount


def _up(X, oy, ox, c, N):
    """Upsample a sub-band (spacing 2, origin (oy, ox)) to an N x N grid.

    Rows/columns that fall on a sample reproduce it exactly; the others use the 4-tap
    kernel `c` = (w[-1], w[0], w[+1], w[+2]) around the two enclosing samples.
    """
    X = np.asarray(X, dtype=np.float64)
    m = X.shape[0]
    w0, w1, w2, w3 = c
    pad = 3
    P = np.empty((m + 2 * pad, m))
    P[pad:pad + m] = X
    for i in range(pad):                      # edge replicate
        P[pad - 1 - i] = X[min(i, m - 1)]
        P[pad + m + i] = X[max(m - 1 - i, 0)]
    # half-phase kernel: taps at sample offsets -1, 0, +1, +2 -> padded rows pad-1 .. pad+2
    Hc = (w0 * P[pad - 1:pad - 1 + m] + w1 * P[pad:pad + m]
          + w2 * P[pad + 1:pad + 1 + m] + w3 * P[pad + 2:pad + 2 + m])
    T = np.empty((N, m))
    if oy == 0:
        T[0::2] = X
        T[1::2] = Hc
    else:
        T[1::2] = X
        T[2::2] = Hc[:m - 1]
        T[0] = X[0]
    P2 = np.empty((N, m + 2 * pad))
    P2[:, pad:pad + m] = T
    for i in range(pad):
        P2[:, pad - 1 - i] = T[:, min(i, m - 1)]
        P2[:, pad + m + i] = T[:, max(m - 1 - i, 0)]
    Hc2 = (w0 * P2[:, pad - 1:pad - 1 + m] + w1 * P2[:, pad:pad + m]
           + w2 * P2[:, pad + 1:pad + 1 + m] + w3 * P2[:, pad + 2:pad + 2 + m])
    Q = np.empty((N, N))
    if ox == 0:
        Q[:, 0::2] = T
        Q[:, 1::2] = Hc2
    else:
        Q[:, 1::2] = T
        Q[:, 2::2] = Hc2[:, :m - 1]
        Q[:, 0] = T[:, 0]
    return Q


def _rebuild(rawd, subs, S, cD, H, W):
    """x_k = S + D_k for every plane, given the current estimate of S."""
    Ds = []
    for k in range(4):
        r, c = _SUBPOS[k]
        Ds.append(_up(subs[k] - S[r::2, c::2], r, c, cD, H))
    out = np.empty((4, H, W))
    for k in range(4):
        r, c = _SUBPOS[k]
        xk = S + Ds[k]
        xk[r::2, c::2] = subs[k]              # exact where the plane is observed
        out[_PLANE_OF_SUB[k]] = xk
    return out


def reconstruct(raw):
    """raw: (H, W) uint8 mosaic -> (4, H, W) float32 planes (0, 45, 90, 135) degrees."""
    rawd = np.asarray(raw, dtype=np.float64)
    H, W = rawd.shape
    subs = [rawd[0::2, 0::2], rawd[0::2, 1::2], rawd[1::2, 0::2], rawd[1::2, 1::2]]

    # --- estimate of S = mean of the four planes, at full resolution -------------
    U = [_up(subs[k], _SUBPOS[k][0], _SUBPOS[k][1], _CAT, H) for k in range(4)]
    S = (U[0] + U[1] + U[2] + U[3]) * 0.25

    # --- scene statistic: do the planes agree at one-pixel separation? -----------
    a = subs[0].ravel()
    b = subs[1].ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    corr = float((a * b).sum() / den) if den > 0 else 1.0
    t = min(max((corr - _LO) / (_HI - _LO), 0.0), 1.0)     # 0 = structured, 1 = noise-like
    t = _TMIN + (1.0 - _TMIN) * t
    cD = [(1.0 - t) * x + t * y for x, y in zip(_SHARP, _SMOOTH)]

    # --- first pass, then one refinement pass of S ------------------------------
    out = _rebuild(rawd, subs, S, cD, H, W)
    if t > 0.0:
        S = (1.0 - t) * S + t * out.mean(axis=0)
        out = _rebuild(rawd, subs, S, cD, H, W)

    return out.astype(np.float32)
