---
id: "2026-12-30_paired-timing"
title: "Paired timing of two versions of a framework"
status: "In Progress"
priority: "High"
created: "2026-12-30"
last_updated: "2026-12-30"
category: "features"
related_cips: ["0011", "0005"]
owner: "Neil Lawrence"
dependencies: ["2026-12-27_installable-package"]
tags:
- backlog
- timing
- benchmarks
---

# Task: Paired timing of two versions of a framework

## Description

CIP-0011 steps 4 and 5: time the gradient, close two gaps in the timing cases, and add
`gp-scuderia pair`, which alternates between a base and a subject environment. GPy's 1.20
performance gate (GPy `CIP-001F`) needs both, and decides on 2027-01-11 whether to keep that gate.

## Acceptance Criteria

- [x] `operations` in the timing benchmarks, with the gradient timed separately
- [x] GPML and GPmat runners time the gradient when asked for it, not the evaluation
- [x] `pr` tier for `gplvm_timing`, and a coregionalized timing benchmark
- [x] `pair` alternates, reports an interval, checks accuracy and has an opt-in limit
- [x] Noise measured on GitHub-hosted runners with a self-pair
- [ ] Noise measured again with one thread, and repeated
- [ ] Tolerance and machine chosen from that measurement
- [ ] Released, so that GPy can pin it

## Related

- CIP: 0011, 0005

## Progress Updates

### 2026-12-30

Built on a branch. The scheduled workflow gains a `noise` job, which can be started by hand.

First noise run on a hosted runner (4 logical CPUs, all threads, 11 rounds, GPy 1.16.0 with itself). Ranges
are over the cases of each kind.

| Cases | Median ratio | Ratio in single rounds |
|---|---|---|
| Exact | 1.00 to 1.02 | 0.92 to 1.06 |
| GP-LVM | 0.99 to 1.04 | 0.90 to 1.59 |
| Coregionalized | 0.95 to 0.99 | 0.60 to 1.34 |
| Laplace | 0.88 to 1.00 | 0.45 to 6.43 |
| Sparse | 0.75 to 1.45 | 0.24 to 4.59 |

No useful limit is possible for sparse and Laplace cases at this setting. They were also slow for their
size. NumPy and SciPy each load an OpenBLAS with four threads, so the two may compete for the CPUs. The
`noise` job now runs with one thread as well, on the same machine, to test this.
