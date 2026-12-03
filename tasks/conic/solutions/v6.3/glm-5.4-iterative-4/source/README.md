# Conic solver

Solves

    min 0.5 x'Px + q'x + c0    s.t.    Ax + s = b,   s in K

where K is a product of zero, nonnegative, second-order, positive
semidefinite and exponential cone blocks, given in the NPZ schema described in
the task statement.

## Usage

    ./run.sh --input INPUT.npz --output OUTPUT.npz

`run.sh` execs `python solver.py`, so the whole run is a single process.
Dependencies: Python 3.12 with numpy (both preinstalled). `scipy` is imported
lazily and only for the pure LP path, so conic instances do not pay its
startup cost. There is no build step (`build.sh` is not needed).

## Method

**Linear problems (P = 0, only zero and nonnegative cones).**  Solved with
HiGHS through `scipy.optimize.linprog`.  The zero rows become equalities and
the nonnegative rows become `A_C x <= b_C`; the returned multipliers are
mapped back to `z` in the original row order.

**General conic problems.**  A primal-dual interior point method.  Zero-cone
rows are treated as equalities (`s_E = 0`, `z_E` free), the remaining rows
carry a logarithmically homogeneous barrier `f` with parameter `nu`, and the
perturbed optimality condition is `z_C + mu * grad f(s_C) = 0`.  With
`W = mu * hess f(s_C)` the Newton step solves

    dz + W ds = -(z + mu_t grad f(s)),
    P dx + A'dz = -rd,      A dx + ds = -rp,

which after elimination becomes the symmetric system

    (P + A_C' W A_C) dx + A_E' dz_E = rhs,      A_E dx = -rp_E.

The cone Hessian is assembled exactly: a diagonal part plus a rank-one term per
second-order block, a dense 3x3 factor per exponential block and an
eigenvalue-weighted dense block per PSD block.  The equality rows are handled
by a nullspace factorisation of `A_E`, which stays consistent when `A_E` is
rank deficient, and `dz_E` is recovered from the dual block by least squares.
Step lengths use the exact cone boundary for every block type, with a
feasibility backtracking safeguard so an iterate never leaves the cone.

**Infeasibility certificates.**  When HiGHS reports primal or dual
infeasibility, an explicit Farkas certificate is computed by solving a small
auxiliary LP (`max -(b/||b||)'z` subject to `A'z = 0`, `z in K*`, `||z||_inf
<= 1` for the primal case), then verified against the checker's own
conditions before being returned.

**Robustness.**  A wall-clock deadline stops the interior point loop early and
returns `unresolved` rather than being killed at the instance limit; the best
iterate by a normalised merit function is kept, and the dual variable on the
zero rows is polished by least squares (it is unconstrained).

## References

- Nesterov, Yu. & Todd, M., "Primal-dual interior point methods for
  self-scaled cones", SIAM J. Optim. 8 (1998) 324-364.
- Andersen, E.D. & Ye, Y., "On a homogeneous algorithm for the monotone
  complementarity problem", Math. Programming 84 (1999) 375-399.
- O'Donoghue, B., Chu, E., Parikh, N. & Boyd, S., "Conic optimization via
  operator splitting and homogeneous self-dual embedding", J. Optim. Theory
  Appl. 169 (2016) 1042-1068.
- Huangfu, Q. & Hall, J.A.J., "Parallelising the dual revised simplex
  method", Math. Programming Comput. 10 (2018) 119-142 (HiGHS, used for the
  pure LP path).
