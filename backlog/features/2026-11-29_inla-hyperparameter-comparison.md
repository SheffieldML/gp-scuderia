---
id: "2026-11-29_inla-hyperparameter-comparison"
title: "Compare INLA-style hyperparameter integration against an HMC or quadrature reference"
status: "In Progress"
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

- [x] A wire-format fixture for a Laplace model with hyperparameter priors on all free parameters (priors are load-bearing in GPy CIP-0015)
- [x] A posterior-valued golden with tolerances from an independent reference chain
- [x] GPy's `INLAHyperparameters` run against it, reporting effective sample size for the importance design (grid and importance both run; ESS reported below)
- [x] Other frameworks refuse the tag explicitly
- [x] Decision recorded on whether an R-INLA adapter needs a mesh tag or can be dropped

## Implementation Notes

- Reuse `cip/cip0015/` check scripts and notebook in GPy as the starting reference code.
- Depends on the posterior-golden machinery in `2026-11-29_mcmc-wire-format`.

## Related

- CIP: 0007 (INLA moved from Excluded to Deferred)
- GPy CIP-0015: INLA-style hyperparameter integration for Laplace GP models

## Progress Updates

### 2026-11-29
Task created with Proposed status, following the decision to defer R-INLA in CIP-0007 and the discovery that GPy has an INLA-style wrapper.

### 2026-11-29 (started)
Branch `cip0007-inla-comparison`. Added `scripts/check_inla_hyperparameters.py`: an independent numpy/scipy reference (Bernoulli, RBF, LogGaussian priors on both hyperparameters, Laplace marginal from Rasmussen and Williams Alg 3.1, dense 81x81 quadrature in u = log theta, edge mass 1.6e-07). `--gpy` runs GPy's unreleased `INLAHyperparameters` (needs a source checkout of GPy on `PYTHONPATH`; release 1.13.2 does not have it) against it. First result, 25 points, 8 test inputs, maximum errors in the latent predictive mean and variance:

| Design | Points | Mean | Variance | Hyperparameter mean error (sd) |
|---|---|---|---|---|
| MAP plug-in | 1 | 0.308 | 0.844 | n/a |
| Grid | 155 | 0.010 | 0.010 | 0.01 |
| CCD | 9 | 0.111 | 0.986 | 0.39 |
| Importance | 500 | 0.016 | 0.073 | 0.07 |

This agrees with GPy's own CIP-0015 findings (CCD is coarse), now against a reference that shares no code with GPy. Not yet done: wire-format fixture, posterior-valued golden, refusals in other frameworks, R-INLA decision. BLAS threading must be set to 1 for the reference (about 100x slower otherwise).

### 2026-11-29 (wire format)
Design: not a new `inference` value. A Laplace model gains an optional `integrate` block
(`method: nested_laplace`, `target: [kernel.lengthscale, ...]`). Each target needs a
`prior.log_gaussian {mu, sigma}` in the `priors` of its node (log theta is Normal), and the document's
values for targets are only a starting point. The result is a posterior, so the golden
(`examples/inla/laplace_bernoulli_inla.yaml`) stores latent mean and variance and hyperparameter
means and sds from the independent quadrature in `scripts/check_inla_hyperparameters.py`
(regenerate with `scripts/make_inla_golden.py`), with tolerances 0.05 on latent moments and 0.25 sd on
hyperparameter means. The design (grid, CCD, importance) is a property of the runner, not the model, so it is
not on the wire. Registry capability `laplace_nested` (GPy only); schema rules and cross-field checks
in `scripts/validate.py`; six invalid fixtures. GPy adapter `reference()` runs the grid design and agrees to
0.010 (moments) and 0.014 sd (hyperparameter means); it refuses on GPy releases without
`GPy.inference.hyperparameters`. GPc refuses explicitly; GPflow, GPJax, GPyTorch, GPmat and the R adapters
already refuse non-Gaussian likelihoods.

Decision on R-INLA: dropped as a comparison target for this format. Its GP route is an SPDE/GMRF mesh
model with a sparse precision, so the dense-kernel wire model has no equivalent document. Revisit only if
a mesh or precision tag is wanted for its own sake.

### 2026-11-29 (importance design)
GPy 1.15 source `INLAHyperparameters` run on the golden's data and priors (`examples/inla/laplace_bernoulli_inla.yaml`),
compared with the golden's stored reference. Errors are maximum absolute values over the 8 test inputs; the hyperparameter error is in units of the reference sd.

| Design | Points | ESS | Latent mean error | Latent variance error | Hyperparameter mean error (sd) |
|---|---|---|---|---|---|
| Grid | 155 | 10.5 | 0.010 | 0.010 | 0.01 |
| Importance | 500 | 376.1 | 0.016 | 0.073 | 0.07 |

The importance design passes the golden's latent-mean tolerance (0.05) and hyperparameter tolerance (0.25 sd) with a large margin.
It does not meet the latent-variance tolerance (0.05): the largest error, 0.073, is at the last test input (x = 3.5), where the
variance is 2.29. The other seven test inputs have variance errors between 0.003 and 0.050. ESS is 376 of 500 draws, well above the GPy warning threshold of 20, so this
is not a degenerate proposal. The miss is at the tails, not from sampling noise on the central moments.

Not done: the golden does not gate the importance design. Options are to widen the latent-variance tolerance for the importance design
only (with the reason recorded in the golden), raise `--n-samples`, or keep the design out of the gate. This needs a decision before the
golden gates it; the grid design already passes.
