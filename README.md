# Time-resolved geometric shadows of axially perturbed charged dilaton black holes

Reference code accompanying the paper **Time-resolved geometric shadows of axially perturbed charged dilaton black holes**.

**Author:** Al Rey Villagracia  
**Affiliation:** Department of Physics, De La Salle University, Manila, Philippines 0922  
**Email:** al.villagracia@dlsu.edu.ph

## Overview

The software evaluates the equations and published coefficients reported in the paper and reproduces the corresponding observer-plane geometry, harmonic diagnostics, and stationary radiative calculations.

The current reference calculations reproduce:

- the observer-plane critical-curve reconstruction from Eqs. (58) and (79), using the published fine-grid harmonic coefficients;
- the pointing and intrinsic-shape diagnostic from Eq. (71) and Table III;
- the stationary optically thin profile and Gaussian-resolution ridge displacement from Eqs. (81)-(86).

## Requirements

Python 3.12 with NumPy, SciPy, and Matplotlib.

Using conda:

```bash
conda env create -f environment.yml
conda activate p3b-reference
```

or:

```bash
python -m pip install -r requirements.txt
```

## Reproduce the calculations

```bash
python reproduce_figures.py --figure all
```

Individual calculation groups can be generated with `--figure 2`, `4`, or `5`.

The script writes PNG, PDF, and SVG output files to `output/`. The stationary radiative calculation also writes the finite-resolution ridge locations and fractional biases to CSV.

## Validation

```bash
python -m unittest discover -s tests -v
```

The tests verify the published photon-orbit geometry, critical angle, logarithmic critical coefficient, harmonic reconstruction, shape norm, and positivity and finiteness of the stationary intensity away from the critical singularity.

Reference values used by the tests are recorded in `reference/reference_values.json`.

## Citation

Citation metadata is provided in `CITATION.cff`. The version-specific software DOI associated with the paper will be added after the archival release is created.

## License

Software in this repository is distributed under the BSD-3-Clause license unless a file explicitly states otherwise. Third-party components retain their original licenses and attribution requirements.
