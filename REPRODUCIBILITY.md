# Reproducibility

This repository provides the reference calculations associated with **Time-resolved geometric shadows of axially perturbed charged dilaton black holes**.

## Result-to-equation map

| Paper output | Public calculation | Paper equations / values |
|---|---|---|
| Observer-plane critical curve | stationary circle, observer-frame curve, recentered intrinsic curve | Eqs. (58), (79), Table III fine-grid coefficients |
| Pointing and intrinsic-shape diagnostic | |A1| and S_shape at selected published times | Eq. (71), Table III |
| Stationary radiative profile | optically thin intensity near the critical curve | Eqs. (81)-(84) |
| Gaussian-resolution response | convolved radial profile, resolved image, ridge displacement | Eqs. (85)-(86) |

## Commands

Generate all supported outputs:

```bash
python reproduce_figures.py --figure all
```

Generate one calculation group:

```bash
python reproduce_figures.py --figure 5
```

Run the numerical checks:

```bash
python -m unittest discover -s tests -v
```

## Numerical checks

For (M=1), (Q/M=0.8), (a=1), and (r_o/M=12), the reference tests verify:

- (r_{m ph}/M=2.87474277112);
- (b_c/M=4.59486313761);
- (alpha_c=0.36746889731) rad;
- (ho_c=0.35925445989);
- (kappa M^2=0.43232208823);
- (C_{log}=0.02986516404).

The finite-resolution calculation reproduces the reported outward ridge displacement across the five stated FWHM-to-diameter ratios. The calculated fractional biases are recorded in `reference/fig05_ridge_biases.csv`.

The scripts use deterministic quadrature and sampling. No network access or runtime downloads are required.

## Output

By default, outputs are written under `output/`. Numerical reference values are stored under `reference/`.
