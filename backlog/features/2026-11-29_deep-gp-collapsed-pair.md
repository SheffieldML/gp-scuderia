---
id: "2026-11-29_deep-gp-collapsed-pair"
title: "PyDeepGP and deepGP-matlab (collapsed-bound pair)"
status: "Proposed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0008"]
owner: "Neil Lawrence"
dependencies: ["2026-11-29_deep-gp-checks"]
tags:
- backlog
- cip0008
---

# Task: PyDeepGP and deepGP-matlab (collapsed-bound pair)

## Description

Add PyDeepGP (`SheffieldML/PyDeepGP`, git-pinned commit, not on PyPI) and `deepGP-matlab` (`SheffieldML/deepGP`) through Octave, with vargplvm, GPmat, Netlab, Isomap, L2_distance and keep.m pinned. Test Octave compatibility first; the repository was last pushed in 2021 and may need patching. Add the collapsed-bound check between the two, and include PyDeepGP in the prediction check.

## Acceptance Criteria

- [ ] Octave compatibility of `deepGP-matlab` tested and the outcome recorded
- [ ] Both packages pinned
- [ ] Collapsed-bound agreement between them reported
- [ ] Neither is compared on the bound against the doubly stochastic packages

## Related

- CIP: 0008 (gp-scuderia), step 7

## Progress Updates

### 2026-11-29
Created from the accepted CIP-0008.
