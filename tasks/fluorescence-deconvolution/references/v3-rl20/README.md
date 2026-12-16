# RL20 for fluorescence-deconvolution v3

This is the classical Richardson (1972) / Lucy (1974) algorithm from the supplied `runtime/references/rl20`.
The original feedback run missed the 1.25 s deadline on one of 96 cases. Before any model attempt, replace the
implementation, not the method: import only `scipy.fft` and compute the two PSF transforms once per input. Keep
float32, the original mean initialization, the same two zero-extended `same` convolutions, the `1e-7` denominator
floor, nonnegative projection and all 20 iterations. No regularization, early stopping or tuning.

Invoke `python3 -I -B solution.py INPUT.npz OUTPUT.npy`. Compare with the supplied implementation on the 32
public examples before using this pair. Remeasure both anchors separately on the 96 feedback and 192 scored
volumes; do not substitute the mean on a successful subset.
