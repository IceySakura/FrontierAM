import sys
import time

T0 = time.monotonic()

import numpy as np  # noqa: E402

from protocol import Session  # noqa: E402
import cubature  # noqa: E402


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def main():
    s = Session()
    est = cubature.solve(s.query, s.d, s.budget, s.seed, time_limit=s.time_limit, t0=T0, log=log)
    if not np.isfinite(est):
        est = 0.0
    s.result(est)


if __name__ == '__main__':
    main()
