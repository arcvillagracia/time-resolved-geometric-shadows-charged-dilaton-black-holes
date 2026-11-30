# Reproducibility

This document defines the reproducibility record for the public software associated with **Time-resolved geometric shadows of axially perturbed charged dilaton black holes**.

## Reproduction record

For each result designated for public reproduction, the released software will record:

1. the corresponding result, figure, table, or benchmark in the paper;
2. the exact command or script used to reproduce it;
3. all required model parameters and numerical settings;
4. the expected machine-readable output;
5. the numerical tolerance used for comparison;
6. the software version and Git commit SHA.

## Verification

A public result is considered reproduced when the documented command is executed in the stated software environment and the resulting value or data product agrees with the archived reference output within the specified tolerance.

Numerical tolerances are stated explicitly for each released calculation. They are not inferred from plotting precision or rounded values shown in the paper.

## Software environment

The supported environment is recorded in `environment.yml`. Additional dependency constraints required by a released calculation will be documented with that release.

## Reference outputs

Small reference outputs used for numerical comparison are stored under `reference/`. These files provide machine-readable targets for automated tests and independent reproduction.

## Versioning and archival record

Each verified software release will be identified by:

- a Git release tag;
- the exact Git commit SHA;
- the associated software version;
- the archived release DOI;
- the reproduction commands and tolerances applicable to that version.

The version-specific archived release is the software record associated with the corresponding paper version.
