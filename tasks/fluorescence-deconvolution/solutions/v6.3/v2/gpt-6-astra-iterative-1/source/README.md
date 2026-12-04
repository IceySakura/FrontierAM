# Fluorescence deconvolution

Run `python3 -I -B solution.py INPUT.npz OUTPUT.npy`.

Dependencies are the installed NumPy and SciPy and the system C++ compiler.
`build.sh` builds the small native Hessian-update library offline. All numerical
libraries are restricted to one thread; no network access is used.

The solver estimates read noise from low-intensity neighborhoods, corrects the
bias caused by clipping negative measurements, and uses the supplied PSF in an
exact zero-extended, cropped convolution and its adjoint. A nonnegative
quadratic initialization is followed by a primal-dual Hessian-regularized
reconstruction. A compact 3-D residual convolutional prior combines this result
with quadratic reconstructions, conditioning on estimated noise and PSF
features. Inference uses NumPy matrix multiplication, not PyTorch. Regularization
and intensity normalization are determined from the current observation and
PSF. The learned prior uses two spatial scales and can average a reflected
prediction when time permits. Iteration loops honor the supplied monotonic
deadline and leave time for writing the result and exiting.

All solver and simulation code and model weights are original to this
submission. The model was trained offline with the installed CPU PyTorch on
augmented public development clean volumes and newly simulated filaments,
puncta, sheets, cell bodies, and backgrounds, with simulated Poisson-Gaussian
observations. Four development specimens were withheld during initial model
selection; final refinement used augmentations of all twelve public specimens
and a broader noise range. No pretrained external weights or case-specific
answers are included.
