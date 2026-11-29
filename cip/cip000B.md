---
author: "Neil Lawrence"
created: "2026-11-29"
id: "000B"
last_updated: "2026-11-29"
status: "Accepted"
compressed: false
related_requirements: []
related_cips: ["0003", "0007"]
tags:
- cip
- tolerances
- testing
- conformance
- numerical-analysis
title: "Tolerance framework for GP conformance and posterior comparisons"
---

# CIP-000B: Tolerance framework for GP conformance and posterior comparisons

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted
- [ ] In Progress
- [ ] Implemented
- [ ] Closed

## Summary

Introduce a structured, scientifically-derived tolerance framework for `gp-scuderia`, modeled on `tests/tolerance_framework.py` in `qig-code` (CIP-0004). Replace ad-hoc per-fixture and per-script tolerance literals with named tolerance categories grounded in numerical error analysis: exact linear algebra, deterministic approximate inference, analytical vs finite-difference gradients, deterministic quadrature, and stochastic (MCMC / importance-sampling) posterior comparisons.

## Motivation

- **Tolerances are currently scattered and ad hoc.** Individual goldens, check scripts (`scripts/check_inla_hyperparameters.py`, `scripts/check_mcmc.py`), and the conformance harness each pick their own `atol`/`rtol` or moment tolerances without a shared vocabulary or error-budget rationale.
- **Deterministic and stochastic methods have fundamentally different error profiles.** Running GPy's `INLAHyperparameters` importance design against `examples/inla/laplace_bernoulli_inla.yaml` exposed this directly: the grid design matches the quadrature reference to `0.010` on latent variance, while the importance design has `0.073` at `n=500` (ESS 376), `0.213` at `n=1000`, `0.189` at `n=2000`, and `0.053` at `n=5000` (ESS 2552, 47s). A single fixed tolerance (`0.05`) written for deterministic quadrature does not distinguish a healthy Monte Carlo estimator from a broken implementation.
- **Cross-framework comparisons accumulate known, bounded numerical differences.** Cholesky jitter conventions, float32 vs float64 backends, finite-difference gradient checks (rounding amplification \(O(\varepsilon_{\text{mach}} / h^2)\)), variational bounds, and posterior Monte Carlo standard errors all have derivable error scales. Naming those categories prevents both overly loose fudge factors and brittle false failures.
- **Prior art exists.** `~/lawrennd/qig-code/tests/tolerance_framework.py` provides a clean pattern: named categories (`A` through `F`, plus sub-categories for finite differences and coarse quadrature), a mapping from operation type to category, and helper assertions that report the category and rationale on failure.

## Detailed Description

### Proposed Tolerance Categories for GP Conformance

Exact numerical values will be refined during implementation and backed by precision analysis, but the category structure should separate the distinct error regimes in `gp-scuderia`:

| Category | Regime | Typical GP operations | Indicative scale |
|---|---|---|---|
| **A** | Exact linear algebra / closed-form | Kernel matrix evaluation, exact GP log marginal likelihood, exact predictive mean/variance (float64, matched jitter) | `rtol=1e-10, atol=1e-12` |
| **B** | Sparse / deterministic variational bounds | DTC, FITC, PITC, VFE bounds, \(\psi\)-statistics, induced-point predictions | `rtol=1e-6, atol=1e-8` |
| **C** | Iterative deterministic inference | Laplace approximation (Newton-Raphson mode finding), EP | `rtol=1e-5, atol=1e-6` |
| **D** | Analytical vs finite-difference gradients | `gradient` vs `gradient_fd` across adapters (bounded by \(O(\varepsilon_{\text{mach}} / h^2)\)) | `rtol=1e-4, atol=1e-5` |
| **E** | Deterministic hyperparameter quadrature | INLA grid / CCD integration over low-dimensional hyperparameters | `rtol=1e-2, atol=5e-2` (or moment-specific) |
| **F** | Stochastic posterior estimation | HMC / NUTS / importance sampling (MCMC goldens, INLA importance design) | Scaled by Monte Carlo standard error (MCSE) and ESS, e.g., \(k \cdot \text{MCSE}\) plus a minimum ESS gate |

### Key Design Elements

1. **Central module** (`python/gp_scuderia/tolerances.py`): defines the categories, `select_tolerance_category(operation_type)`, and comparison helpers that emit the category name, observed error, threshold, and (for Category F) ESS / MCSE diagnostics on failure.
2. **ESS- and MCSE-aware stochastic checks**: for Category F (MCMC and importance sampling), tolerances should be expressed in terms of effective sample size and Monte Carlo standard error rather than a fixed deterministic `atol`, with an explicit minimum ESS floor so degenerate samplers cannot pass by accident.
3. **Wire-format / golden integration**: allow goldens (`x-reference.tolerance`) to reference a named category or declare explicit overrides with a documented reason, while remaining backward-compatible with existing numeric tolerance blocks.
4. **Precision analysis note**: document the error-budget derivation for each category (analogous to `docs/cip0004_precision_analysis.md` in `qig-code`).

## Implementation Plan

1. Audit all existing tolerance literals across `python/gp_scuderia/`, `scripts/`, and `examples/`.
2. Define the GP tolerance categories and error-budget derivations.
3. Implement `python/gp_scuderia/tolerances.py` with unit tests.
4. Migrate the conformance harness, gradient checks, MCMC checks, and `scripts/check_inla_hyperparameters.py` (including the importance design) to use the framework.
5. Update golden documentation and CI checks to report tolerance categories.

## Backward Compatibility

Existing golden YAML files with numeric `tolerance` blocks will continue to work. Named categories and MCSE-based checks are additive.

## Testing Strategy

- Unit tests for category selection, deterministic comparisons, and MCSE/ESS stochastic gates (including failure-path tests for low ESS and out-of-tolerance values).
- Regression run of the full conformance suite and oracle checks to confirm no silent loosening of existing tolerances.

## Implementation Status

- [ ] Audit existing tolerances across harness, scripts, and goldens
- [ ] Draft precision analysis for each GP tolerance category
- [ ] Implement `python/gp_scuderia/tolerances.py` and unit tests
- [ ] Migrate conformance harness and INLA/MCMC check scripts
- [ ] Document usage in formal docs

## References

- `~/lawrennd/qig-code/tests/tolerance_framework.py` (qig-code CIP-0004)
- `backlog/features/2026-11-29_inla-hyperparameter-comparison.md`
- `scripts/check_inla_hyperparameters.py`
