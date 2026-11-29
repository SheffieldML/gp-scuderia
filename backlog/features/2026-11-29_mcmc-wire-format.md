---
id: "2026-11-29_mcmc-wire-format"
title: "MCMC in the wire format (inference: mcmc)"
status: "Proposed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0001"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- interop
---

# Task: MCMC in the wire format (inference: mcmc)

## Description

`inference: mcmc` with `prior` and `mcmc` blocks (CIP-0001 design). Goldens are statistical: posterior mean and variance with Monte Carlo standard error from an independent chain. Not needed by CIP-0008.

## Acceptance Criteria

- [ ] Schema accepts `mcmc` with `prior` and `mcmc` blocks
- [ ] Golden `mcmc_hyperparameters` with Monte Carlo error tolerances from an independent chain
- [ ] Negative fixtures for each new rule
- [ ] GPy, GPc and GPmat adapters refuse the tag explicitly

## Related

- CIP: 0001 (gp-scuderia), design section "Variational and MCMC approximations"
- Supersedes `2026-11-26_variational-and-mcmc`

## Progress Updates

### 2026-11-29
Split from `2026-11-26_variational-and-mcmc`.
