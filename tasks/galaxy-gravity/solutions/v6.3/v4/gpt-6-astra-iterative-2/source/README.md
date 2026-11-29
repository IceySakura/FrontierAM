# Gravitational Acceleration Solver

Build offline with `./build.sh`, then run:

```sh
./solve INPUT OUTPUT
```

The build uses GCC and the Python standard library. The executable is a
single-process, single-threaded Linux amd64 program using AVX2 and FMA.
Input and output follow the headerless little-endian double-precision formats
in the problem statement.

The solver uses an adaptive spatial tree, direct softened interactions, and
high-order Cartesian multipole and local expansions. Distant interactions can
use a trace-reduced harmonic expansion together with a separately evaluated
Plummer-softening correction. Both near and far calculations therefore use
the specified gravitational model, with G=1 and epsilon=0.01.

Multipole error estimates control the interaction lists. With
`GALAXY_CPU_LIMIT_S` set, the program measures kernel throughput, estimates the
remaining work, and adjusts its accuracy parameters to the supplied budget.
The program uses no randomness, network access, or cross-invocation state.

`GALAXY_VERBOSE=1` enables timing and memory diagnostics on standard error.
