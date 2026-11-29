---
id: "2026-11-29_vi-wire-format"
title: "Variational inference in the wire format (inference: vi)"
status: "In Progress"
priority: "High"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0001", "0008"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- interop
---

# Task: Variational inference in the wire format (inference: vi)

## Description

`inference: vi` with a `variational` block (CIP-0001 design). GPflow is the oracle. GPc, GPy and GPmat refuse the tag explicitly. CIP-0008 (deep GP) depends on the single-layer case.

## Acceptance Criteria

- [x] Schema accepts `vi` with its `variational` block (family, whiten, q_mean, q_chol), checks q_mean and q_chol sizes in `validate.py`, and keeps `laplace` forbidden for Gaussian likelihoods
- [x] Golden `vi_gaussian_z_equals_x` (GPflow oracle): its ELBO equals the collapsed bound, checked against an independent numpy computation
- [x] Golden `vi_bernoulli` (GPflow oracle) with `elbo`, predictive moments and the quadrature rule
- [x] Negative fixtures for each new rule
- [x] GPy and GPc adapters refuse `vi` explicitly, with a test
- [ ] Registry moves `vi` from `reserved_inference` into the schema once a second framework round-trips a document

## Related

- CIP: 0001 (gp-scuderia), design section "Variational and MCMC approximations"; CIP-0008 (depends on this)
- Supersedes `2026-11-26_variational-and-mcmc`

## Progress Updates

### 2026-11-29
Split from `2026-11-26_variational-and-mcmc`.

### 2026-11-29 (schema and goldens)
Schema, `validate.py` size rules, five negative fixtures and the two goldens in `examples/vi/` are in (`scripts/make_vi_goldens.py`, GPflow oracle). Both goldens are asserted at generation against independent numpy computations. Two findings: GPflow's default probit link is `(1 - 2e-3) Phi + 1e-3`, so the Bernoulli golden uses exact Phi; and a whitened q depends on how K_uu is factorised and jittered, so the goldens use `whiten: false` until a convention is stated. Refusal by GPy, GPc, GPmat and the others follows from `frameworks/*.yaml` not listing `vi` (the harness gate); the goldens sit in `examples/vi/` so existing loops do not scan them. Remaining: a GPflow `vi` adapter (second implementation) before `vi` moves into the registry `types`.

### 2026-11-29 (GPflow adapter)
`gpflow_adapter.vi_reference` realises `dtcvar` + `vi` + `whiten: false` as SVGP at the stored q (K_uu jitter 1e-10, exact probit link). `from_wire` and `gradient` refuse inference-tagged documents. `scripts/check_vi.py` (CI step in the gpflow job) checks the adapter against the goldens, an independent numpy ELBO, and the refusals. GPflow is the oracle, so adapter-versus-golden is a regression check; the independent numpy ELBO is the real verification. Not done: `frameworks/gpflow.yaml` does not yet declare `vi`, because the runner contract (`result.schema.json`, `compare.py`) has no `elbo` result; and a second framework (GPyTorch or GPJax) must reproduce the goldens before `vi` moves into the registry `types`.

### 2026-11-29 (elbo result, GPyTorch and GPJax adapters)
The result contract gains an additive `elbo` (alternative to `log_likelihood`, required for `vi` goldens); `compare.py` scans `examples/vi/` and compares `latent_mean`/`latent_var` when present. The capability gate tags collapsed sparse documents with the option `collapsed`, so GPyTorch declares `dtcvar` with no options and claims SVGP only for `vi`. GPyTorch and GPJax reproduce both goldens within 1e-6. Three upstream quirks needed overrides: GPyTorch's unwhitened strategy adds a hard-coded 1e-3 jitter to K_uu; its `log_normal_cdf` is a rational approximation (2.3e-4 ELBO error); GPJax's probit link squeezes probabilities by 1e-3. `check_vi.py` now takes the framework name; CI runs it for all three. GPy now refuses `vi` as `UnsupportedByFramework`. `check_runner_contract.py` fails with a KeyError at baseline as well; not caused by this work. Remaining: decide whether `vi` moves into registry `types`.
