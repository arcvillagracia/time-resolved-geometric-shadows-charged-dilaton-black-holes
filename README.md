# Time-resolved geometric shadows of axially perturbed charged dilaton black holes

Reference code accompanying the paper by Al Rey Villagracia, Department of Physics, De La Salle University, Manila, Philippines 0922 (al.villagracia@dlsu.edu.ph). The software evaluates the stationary EMD geometry and radiative transfer equations, and reconstructs the seven figures from the reported equations and associated evaluated quantities. The time-dependent response and transfer coefficients are supplied as numerical inputs; the stationary radiative profiles and resolution-dependent ridges are evaluated by the included equations.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python reproduce_figures.py --figure all` or choose a figure number 1 through 7. Outputs are written to `output/` in PDF, PNG and SVG format. See `REPRODUCIBILITY.md` for the input definitions and checks.

Citation metadata is provided in `CITATION.cff`. The version-specific DOI will be added after archival release. See `LICENSE` for licensing terms.
