---
id: "2026-12-29_worked-example"
title: "Worked example: two toolboxes that disagree, and why"
status: "Proposed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "documentation"
related_cips: ["0005", "000E"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_readme-default-reference"]
tags:
- backlog
- documentation
- onboarding
---

# Task: Worked example: two toolboxes that disagree, and why

## Description

The documentation describes the format, the runners and the CIPs, but nothing takes a newcomer through one
comparison. Add a short page that starts from a disagreement between two toolboxes and explains it, so that
the reader sees what the project is for before meeting its design documents.

Suggested case: the jitter that toolboxes add to `Kuu` in a sparse GP. GPflow adds 1e-6 and GPy 1.13.2 adds
1e-8. On the benchmark case `sparse_properties__dtcvar_64` their log likelihoods differ by about 2.0, for the same
data, parameters and inducing inputs. Neither has a wrong formula: at M = 16, each matches an independent NumPy
calculation at its own jitter. With the `gpy@1.16.0` profile, which uses 1e-6, the difference is no longer
expected.

## Acceptance Criteria

- [ ] `docs/worked-example.md` shows a model file, the commands, the output and the explanation, in that order
- [ ] Every number comes from a run, with the framework versions stated
- [ ] A reader can reproduce it with two Python environments and the commands given
- [ ] It shows the same model agreeing once the convention matches
- [ ] It shows one refusal, and says why refusing is better than substituting (GPyTorch and `kern.white`)
- [ ] It can be followed without reading a CIP
- [ ] The README links to it near the top

## Implementation Notes

- Keep it to about a page. Use `gp-scuderia benchmarks generate` and `run`, as in the README section on using
  the package from another project.
- Confirm the figures above before relying on them. They come from
  `2026-12-28_known-excuses-nan` and the `known` entries in `benchmarks/sparse_properties.yaml`.
- Better written after the first tag, so that the install command can name a version.

## Related

- CIP: 0005, 000E
- Backlog: 2026-12-29_readme-default-reference, 2026-12-28_known-excuses-nan
- Documentation: `README.md`, `docs/benchmarks.md`

## Progress Updates

### 2026-12-29

Task created.
