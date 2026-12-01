# Conic solver submission

Run:

```sh
./run.sh --input INPUT.npz --output OUTPUT.npz
```

Dependencies: Python 3.12, NumPy 2.3.5, SciPy 1.16.3 (including the bundled
HiGHS 1.8.0 interface). The native helpers link the copy of SciPy's OpenBLAS
runtime stored in `lib/`; `build.sh` compiles them with the preinstalled g++.
No network access or package installation is needed.

Method:
- Zero/nonnegative LP and QP instances are solved with HiGHS. A small
  diagonal regularization makes singular PSD Hessians tractable; dual slacks
  are recovered from the active constraint set, with an active-set KKT polish
  and Farkas/recession certificates when needed.
- SOC and exponential instances use HiGHS-based outer-approximation cutting
  planes. Small SOC instances can also use a native homogeneous primal-dual
  interior-point method with Nesterov-Todd scaling.
- PSD instances use a native interior-point path for small orders and a
  Python sparse/dense homogeneous interior-point fallback.
- Conic infeasibility certificates are produced by separate Farkas systems
  and, for SOC, dual-cone cutting planes.

The solver writes the required NPZ status/vectors and uses the public
mathematical acceptance conditions internally before returning a result.
