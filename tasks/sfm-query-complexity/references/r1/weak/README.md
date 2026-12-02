# Weak Human Reference (`r1/weak` — 0-point anchor)

**Method (`Weak-RandLocal`)**: Evaluates $\emptyset$ and $V$, performs $1n$ random multi-density subset probes ($p \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$), and then runs greedy 1-opt single-element flip coordinate descent with random restarts until exhausting the query budget `budget`.

Completely self-contained (stdlib + NumPy only) and uses batched `eval_bits` JSON-lines queries.
