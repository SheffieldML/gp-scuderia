---
id: "2026-12-28_gpc-sparse-and-latent-benchmarks"
title: "GPc cannot be compared on the sparse and GP-LVM benchmarks"
status: "Completed"
priority: "High"
created: "2026-12-28"
last_updated: "2026-12-28"
category: "bugs"
related_cips: ["0005", "0006", "0011"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- benchmarks
- gpc
- sparse
- gplvm
---

# Task: GPc cannot be compared on the sparse and GP-LVM benchmarks

## Description

GPc's CI compares GPyc with GPy 1.16.0 through gp-scuderia, but has to leave out the
sparse benchmarks and the Bayesian GP-LVM. Three causes are in this repo:

1. `benchmarks generate` labels sparse documents (`dtcvar`, `fitc`) `models.gp_regression`.
   The registry has `models.sparse_gp_regression` for these. GPc refuses the wrong label.
2. GPc adds no jitter to Kuu, and GPy does. The difference is a convention, and is not
   recorded for GPc. The existing notes for other frameworks say GPy uses 1e-8, which may
   not hold for GPy 1.16.0.
3. `frameworks/gpc.yaml` does not declare `bound` and `psi`, which GPc provides. With them
   declared, `psi_statistics__linear` fails because GPc returns psi0 as n x 1 where the
   reference has length n: the comparison broadcasts the two to n x n.

## Acceptance Criteria

- [x] Sparse documents are generated as `models.sparse_gp_regression`, and the other adapters accept them
- [x] Each sparse GPc difference checked against an independent dense calculation, then recorded as `known`
- [x] The Kuu jitter stated in the existing notes is correct for each GPy reference
- [x] `gpc` declares `bound` and `psi`; shapes are compared explicitly, and a wrong shape fails
- [x] `compare gpc` and `benchmarks run gpc` (pr tier) pass, and a planted error fails
- [x] No tolerance changed

## Related

- CIP: 0005, 0006, 0011

## Progress Updates

### 2026-12-28

Task created. Found by GPc's comparison with GPy 1.16.0 (GPc CIP-0066).

**Label.** Only the `type` of the 20 sparse pr-tier documents changes. GPy, GPflow, GPJax, GPyTorch
and mlai accept them. GPmat and GPML were not run (Octave does not start on the machine used); their
readers list the type, and the sparse goldens already use it.

**Jitter.** Every sparse case of `size_accuracy` and `sparse_properties` was compared with a dense
n x n NumPy calculation at Kuu jitters 0, 1e-8 and 1e-6 (log likelihood, mean and variance).

| | Kuu jitter | Agreement with NumPy |
|---|---|---|
| `gpy@1.13.2` | VarDTC 1e-8, FITC 1e-6 | 4e-9 |
| `gpy@1.16.0` | 1e-6 for both | 3e-9 |
| GPc, Kuu factorises (M up to 128) | none | 2e-9 |
| GPc, Kuu does not factorise (M = 512) | 1e-6 times the mean diagonal of Kuu | 6e-12 |

- At M = 256 Kuu is singular to rounding. Inputs that differ by 4e-16 decide whether GPc adds
  jitter, so these two cases, and DTCVar's monotonicity in M, are `intermittent`.
- The 1e-8 in the older notes is right for `gpy@1.13.2`, the only reference those entries apply
  to, but not for `gpy@1.16.0`. They now name the release. GPy 1.16.0's own VarDTC default is still 1e-8; the
  adapter sets 1e-6.
- `fixed_by: kuu_jitter` alone cannot record GPc's differences: it switches an entry off for GPy
  1.16.0, where they are largest. Entries can now say `introduced_by`, the opposite condition.
- `known` also passed refusals, errors and crashes, so the wrong label would have been reported as
  known. Only a mismatch can now be known.

**Shapes.** The `psi` comparison requires equal shapes. The GPc adapter converts GPc's n x 1 psi0.

**Result.** `compare gpc` and `benchmarks run gpc --tier pr` pass against both GPy references, from
the checkout and (1.16.0) from the installed wheel. Adding 1e-3 to the log likelihood, bound or psi0,
or removing the psi0 conversion, fails both commands. The old label fails the benchmarks.

Not changed: a `known` case has no limit on its size, so a new error inside one is caught only by the
goldens and the other cases. Predictive means and variances are still compared without a shape check.
