# fluorescence-deconvolution v2 reference r4 (50-point anchor)

Deep unfolded model-based 3D fluorescence deconvolution (`MoDL-USRNet-3D`) in pure NumPy (no PyTorch or SciPy required at runtime).

- **Method**: Neyman-Pearson white-noise null check (Kay 1998), blind de-censored Poisson-Gaussian noise estimation (Foi et al., *IEEE TIP* 2008), Tobit EM zero-censoring imputation (Tobin 1958; Dempster, Laird & Rubin 1977), exact zero-boundary Multi-Shift Conjugate Gradient Wiener bank (`8` iterations, 5 Tikhonov scales; Jegerlehner 1996; Frommer 2003; Dong, Roth & Schiele, *NeurIPS* 2020), 2-stage deep unfolded Tobit-heteroscedastic weighted CG (`4` CG iterations) + weight-shared Space-to-Depth FiLM 3D Residual U-Net (`cs=(16,32,48,64)`, `blocks=(1,1,2)`; Aggarwal et al., *IEEE TMI* 2019; Zhang et al., *CVPR* 2020 & *TPAMI* 2022; Weigert et al., *Nature Methods* 2018; Shi et al., *CVPR* 2016; Perez et al., *AAAI* 2018), with 2-fold joint `(volume, PSF)` axial-flip geometric self-ensemble (Lim et al., *CVPRW* 2017).
- **Weights**: `modl_usr_2s_m.npz` (float32, 947,896 parameters, 3,810,615 bytes = 3.81 MB ≤ 5 MB), trained strictly on 8,000 synthetic 3D fluorescence volumes simulated from the public v2 problem specification (see `../README.md` and `../training/`).
- **Public v2 score**: `E = 0.1295` (`samples = 0.1194`, `feedback = 0.1307`, `E_raw = 0.1295`) vs r3 `0.2779 / 0.2640 / 0.2797`.
- **Fresh-process timing (1 core, 36 runs)**: mean `0.696 s`, max `0.779 s`, `0/36` over 1.0 s.

Usage: `python3 -I -B solution.py INPUT.npz OUTPUT.npy`
