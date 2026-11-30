# Reproducibility

## Purpose

This repository will provide a compact public reference implementation for evaluating the model defined in the paper and reproducing the principal numerical results designated for public verification.

## Current state

The repository is scaffolded only. No scientific implementation or publication values have yet been certified for release.

## Release gate

Before the first archival release, the public package must:

1. implement the equations and observables required for the designated principal results;
2. declare all numerical parameters, conventions, and tolerances used by the public calculations;
3. map each designated paper result to a deterministic reproduction command;
4. include expected machine-readable outputs;
5. pass the public validation tests in a clean environment;
6. reproduce the publication values within the stated tolerances;
7. pass a clean-export audit for secrets, private paths, restricted data, internal identifiers, and unintended private code;
8. record the exact Git commit SHA and tagged release;
9. archive that verified release in a DOI-minting repository.

## Public and private boundary

The public package must be scientifically sufficient for the published claims it is designated to reproduce. It does not need to expose performance-only optimizations, exploratory research branches, unpublished extensions, or internal diagnostics that are unnecessary for those results.

If a private algorithm is required for a central published claim, the public reference package must independently reproduce that result or expose enough of the required method for independent verification.
