# Reproducibility

Run `python reproduce_figures.py --figure all`. The seven output filenames are `figure_1` through `figure_7`.

| Figure | Calculation and input |
|---|---|
| 1 | Future capture-boundary response on the three radial grids; absolute coarse/fine and medium/fine differences evaluated at the same 32 angles. |
| 2 | First-order observer screen, Eq. (79): direction cosines from the evaluated fine-grid critical-angle response at t/M=20; remove its dipole for the recentered shape. |
| 3 | Time-angle grid of the computed medium-grid past critical-angle response (8 times, 32 angles); nearest-cell display, no interpolated measurements. |
| 4 | Pointing dipole and Fermi-Walker pointing, intrinsic shape norm from Eq. (71) using the medium-grid Fourier coefficients. |
| 5 | Eqs. (81)-(86): optically thin spherical free-fall intensity, logarithmic critical completion, circular Gaussian radial convolution and ridge search. |
| 6 | Evaluated first-order ridge coefficients and norms for the separatrix, source-Doppler and complete transfer models; sensitivity to excluded critical bands. |
| 7 | Stationary finite-optical-depth transfer and Gaussian convolution; evaluated first-order ridge coefficients and critical-band sensitivity for the reported opacity amplitudes. |

`reference/evaluated_quantities.json` contains the numerical inputs for the time-dependent figures. These are deterministic outputs of the model in the paper, not independently measured data. They are supplied to reproduce the figure-level transformations; regenerating the time-dependent inputs requires the field, ray and transfer calculations described in Methods.

The stationary model uses M=1, Q/M=0.8, a=1, observer radius 12M, spherical free-fall emissivity proportional to r^-2, and circular Gaussian PSF. The stationary evaluator uses 192 Gauss-Legendre nodes, side-specific logarithmic completion matched at relative critical offset 1e-4, and the stated resolution ratios. The finite-depth calculation uses the reported opacity amplitudes and 900 radial segments with separate spline integration on the two sides of the critical radius. The grid and normalization are explicit in the source.

Run `python -m unittest discover -s tests -v` for checks. The stationary ridge biases at the five resolutions are approximately 1.13%, 2.12%, 3.89%, 8.28%, 13.99%.
