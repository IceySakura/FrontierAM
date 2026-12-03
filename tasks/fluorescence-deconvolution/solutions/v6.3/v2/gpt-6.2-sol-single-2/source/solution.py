"""Single-case fluorescence reconstruction entry point."""
import os
import sys
import time

START = time.monotonic()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np


def deadline():
    hard = START + 1.225
    try:
        hard = min(hard, float(os.environ["DECONV_DEADLINE_MONOTONIC"]))
    except (KeyError, ValueError, OverflowError):
        pass
    return hard - .175


def recover(y, psf, stop):
    if time.monotonic() >= stop - .235:
        return y.copy()

    from features import features
    from infer import Inference, symmetries

    f, scale, blur, law, reg = features(y, psf, dlimit=stop-.09,
                                        return_extra=True)
    if y.shape != (32, 32, 32) or time.monotonic() > stop-.07:
        return f[0] * scale
    net = Inference(os.path.join(HERE, "reconstruction_a.npz"))
    recon = symmetries(f, net, count=4, deadline=stop - .016) * scale
    current = recon

    if time.monotonic() < stop - .135:
        from cascade import features_c

        f_c = features_c(y, psf, f, scale, blur, law, reg, recon, stop - .086)

        if time.monotonic() < stop - .067:
            from voxel import VoxInference

            v_model = VoxInference(os.path.join(HERE, "reconstruction_d.npz"))
            remaining = stop - time.monotonic()
            d = v_model.predict(f_c, count=4 if remaining > .108 else 2,
                                deadline=stop - .017)
            if d is not None and np.isfinite(d).all():
                current = .12 * recon + .88 * scale * d

    if time.monotonic() < stop - .19:
        from variant import features_b

        f_b, b_scale = features_b(y, psf, prep=(blur, law), dlimit=stop-.085)
        b_net = Inference(os.path.join(HERE, "reconstruction_b.npz"))
        passes = []
        b = symmetries(f_b, b_net, count=4, deadline=stop - .016, state=passes)
        if passes[0] > 0 and np.isfinite(b).all():
            weight = .24
            current = (1.-weight) * current + (weight * b_scale) * b

    if time.monotonic() < stop - .018:
        # A small DC correction uses the whole volume, so it cannot fit
        # individual photon fluctuations.
        blurred = np.maximum(blur.fwd(current), 0)
        mu = np.interp(blurred, law.t, law.m)
        dm = np.interp(blurred, law.t, law.dm)
        offset = .72 * np.mean(y-mu) / np.mean(dm * blur.flat)
        bound = float(scale)*.024
        current += np.float32(np.clip(offset, -bound, bound))
    return current


def main():
    stop = deadline()
    with np.load(sys.argv[1], allow_pickle=False) as data:
        y, psf = data["observed"], data["psf"]
    peak = float(y.max())
    if peak == 0.0:
        x = np.zeros_like(y, dtype=np.float32)
    else:
        rescale = peak if (peak < .10 or peak > 8.) else 1.
        if rescale != 1.0:
            y = (y.astype(np.float64) / rescale).astype(np.float32)
        try:
            x = recover(y, psf, stop)
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
            # If the inverse problem is numerically degenerate, preserve a
            # valid low-variance estimate.
            x = np.full_like(y, np.mean(y))
        np.nan_to_num(x, copy=False, nan=0., posinf=0., neginf=0.)
        np.maximum(x, 0, out=x)
        if rescale != 1.0:
            x = (x.astype(np.float64) * rescale)
    with open(sys.argv[2], "wb") as dst:
        np.save(dst, x, allow_pickle=False)


if __name__ == "__main__":
    main()
