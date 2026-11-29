---
id: "2026-11-29_inla-hyperparameter-comparison"
title: "Compare INLA-style hyperparameter integration against an HMC or quadrature reference"
status: "Proposed"
priority: "Low"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0007"]
owner: "Neil Lawrence"
dependencies: ["2026-11-29_mcmc-wire-format", "2026-11-26_non-gaussian-likelihoods"]
tags:
- backlog
- interop
- inference
- inla
---

# Task: Compare INLA-style hyperparameter integration against an HMC or quadrature reference

## Description

GPy's `INLAHyperparameters` (GPy CIP-0015, `GPy/inference/hyperparameters/inla.py`) integrates over GP hyperparameters for Laplace models: a Laplace fit at each of a set of hyperparameter values, weighted by the hyperparameter posterior, with predictions mixed by the law of total variance. It uses dense covariances and mixes moments only.

R-INLA is deferred in CIP-0007 because its GP route is a sparse-precision SPDE mesh model, which the wire format cannot name. This task covers what can be compared now: the hyperparameter-integration scheme itself, on a shared dense-kernel model, against a posterior reference that does not depend on any INLA implementation.

Metrics are the hyperparameter posterior means and standard deviations, and the latent predictive mean and variance, with the reference being dense quadrature (d <= 3) or HMC / importance sampling (d >= 4), as in GPy `cip/cip0015/check_high_dim.py`. The statistical tolerances follow the MCMC golden design: Monte Carlo error from an independent chain.

An R-INLA adapter is out of scope until a mesh or precision-matrix tag exists. Record the blocker in the framework file if one is added later.

## Acceptance Criteria

- [ ] A wire-format fixture for a Laplace model with hyperparameter priors on all free parameters (priors are load-bearing in GPy CIP-0015)
- [ ] A posterior-valued golden with tolerances from an independent reference chain
- [ ] GPy's `INLAHyperparameters` run against it, reporting effective sample size for the importance design
- [ ] Other frameworks refuse the tag explicitly
- [ ] Decision recorded on whether an R-INLA adapter needs a mesh tag or can be dropped

## Implementation Notes

- Reuse `cip/cip0015/` check scripts and notebook in GPy as the starting reference code.
- Depends on the posterior-golden machinery in `2026-11-29_mcmc-wire-format`.

## Related

- CIP: 0007 (INLA moved from Excluded to Deferred)
- GPy CIP-0015: INLA-style hyperparameter integration for Laplace GP models

## Progress Updates

### 2026-11-29
Task created with Proposed status, following the decision to defer R-INLA in CIP-0007 and the discovery that GPy has an INLA-style wrapper.
