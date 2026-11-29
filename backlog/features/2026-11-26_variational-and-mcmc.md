---
id: "2026-11-26_variational-and-mcmc"
title: "Variational and MCMC approximations in the wire format"
status: "Abandoned"
priority: "High"
created: "2026-11-26"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0001", "0008"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- interop
---

# Task: Variational and MCMC approximations in the wire format

## Description

Implement the design in CIP-0001 ("Variational and MCMC approximations"): `inference: vi` with a `variational` block, and `inference: mcmc` with `prior` and `mcmc` blocks. GPc, GPy and GPmat refuse them with `UnsupportedByFramework`; GPflow, GPJax and GPyTorch adapters are the first to realise them.

## Acceptance Criteria

- [ ] Schema accepts `vi` and `mcmc` with their blocks, and rejects them for Gaussian likelihoods where the posterior is exact
- [ ] Golden `vi_bernoulli` (GPflow oracle) with `elbo`, predictive moments and the quadrature rule
- [ ] Golden `vi_gaussian_z_equals_x` whose ELBO equals the collapsed bound
- [ ] Golden `mcmc_hyperparameters` with Monte Carlo error tolerances from an independent chain
- [ ] Negative fixtures for each new rule
- [ ] Registry moves `reserved_inference` entries into `types` once verified
- [ ] GPc, GPy and GPmat adapters refuse the tags explicitly

## Related

- CIP: 0001 (gp-scuderia)

## Progress Updates

### 2026-11-26

Design written into CIP-0001 and tags reserved in the registry. No schema change yet.

### 2026-11-29
Raised to High and In Progress: CIP-0008 (deep GP tier) depends on the `vi` half. Read the CIP-0001 design. The `vi` and `mcmc` halves are independent: `vi` needs a GPflow oracle and an ELBO golden, `mcmc` needs an independent chain and statistical tolerances. The deep GP chain needs only `vi` (single layer), so the plan is to do `vi` first (schema, `vi_gaussian_z_equals_x` as the deterministic gate, then `vi_bernoulli`) and leave `mcmc` until after. Nothing implemented yet; the next step is the schema change and the `vi_gaussian_z_equals_x` golden, which needs `.venv-gpflow` from `ci/pinned-gpflow.txt`.

### 2026-11-29 (split)
Abandoned in favour of two tasks, because the halves are independent: `2026-11-29_vi-wire-format` (needed by CIP-0008) and `2026-11-29_mcmc-wire-format`. The acceptance criteria moved to those tasks. One criterion changed: the first golden below needs `inference: vi` to be valid for a Gaussian likelihood (the `vi_gaussian_z_equals_x` golden cross-checks the VI path against the collapsed bound), so the "reject for Gaussian likelihoods" rule applies to `laplace` only.
