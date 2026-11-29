# Softened gravitational acceleration

Build offline with `./build.sh`, then run `./solve INPUT OUTPUT`. The build uses
the system C++17 compiler and targets the specified Linux x86-64 CPU with AVX2
and FMA. The executable uses one process and one thread.

The solver uses an adaptive dual tree. Near interactions use the softened
particle force directly. Far interactions use Cartesian Taylor expansions,
with a compact harmonic basis for the higher degrees where appropriate. The
lower degrees account for the Plummer softening in that same expansion.

`GALAXY_CPU_LIMIT_S` sets the budget for the interaction planner and deadline
checks. `GALAXY_RUN_SEED` controls deterministic sampling of the planner's
workload. The solver reads only the current input and writes binary64
accelerations in input order. It keeps no state between calls.
