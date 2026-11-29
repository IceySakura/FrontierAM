# Gravitational Acceleration

Build offline with `./build.sh`, then run `./solve INPUT OUTPUT`.
The only build dependency is the installed C++17 compiler.

The program uses a single CPU thread and inherited CPU affinity. It reads
little-endian `(mass, x, y, z)` doubles and writes little-endian acceleration
triples in the original particle order. The gravitational constant is 1 and
the Plummer softening length is 0.01 for both near and far interactions.

The solver uses a spatial tree, normalized Cartesian multipoles, exact
vectorized nearby interactions, and per-input CPU-budget calibration.
`fixed_shifts.h` is generated source; `generate_shifts.py` can reproduce it,
but Python is not needed for building or running the submission.
