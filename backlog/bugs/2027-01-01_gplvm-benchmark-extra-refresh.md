---
id: "2027-01-01_gplvm-benchmark-extra-refresh"
title: "The GPy GP-LVM timings count a refresh of a half-configured model"
status: "In Progress"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "bugs"
related_cips: ["0011"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gpy
- gplvm
- timing
---

# Task: The GPy GP-LVM timings count a refresh of a half-configured model

## Description

The GPy adapter sets the noise variance of a Bayesian GP-LVM while updates are on, then
sets the jitter and refreshes the model. Setting the noise therefore starts an update
that the last one replaces.

That update costs more in GPy 1.20 than in 1.16.1. GPy 1.16.1 kept old gradients after a
change to the noise variance alone, which was a bug (GPy #1445). GPy 1.20 computes them
again. So `pair` reports 1.20 as about 1.1 times slower, when one optimiser step takes
the same time in both.

## Acceptance Criteria

- [x] The adapter computes the model once, with every parameter set
- [x] Bound, psi statistics and gradients are unchanged in GPy 1.13.2, 1.16.1 and 1.20
- [x] `pair` shows the GP-LVM timings of 1.20 within the 1.10 limit of 1.16.1

## Implementation Notes

The adapter now gives the noise variance and the jitter to the constructor. The number of
inferences for each model goes from 2 to 1 in 1.13.2 and 1.16.1, and from 3 to 1 in 1.20.
Results have the same bits in all three. `check_latent_ops.py` checks the count and the
noise variance.

Turning updates off while the parameters are set is not a safe alternative. GPy loses a
value set with updates off when they are turned on again, so the model keeps the default
noise variance of 1.0.

`pair`, GPy 1.20 against 1.16.1, macOS, one thread, 7 rounds, for the four GP-LVM timings:
1.08 to 1.11 before (three over the limit), 1.00 to 1.02 after (none over).

## Related

- CIP: 0011
