---
id: "2026-12-30_weekly-workflow-lacks-julia"
title: "The weekly benchmarks never install Julia"
status: "In Progress"
priority: "Medium"
created: "2026-12-30"
last_updated: "2026-12-30"
category: "bugs"
related_cips: ["000A", "0005"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- julia
- ci
---

# Task: The weekly benchmarks never install Julia

## Description

`benchmarks-scheduled.yml` takes its jobs from the generated matrix, which includes the Julia frameworks,
but has no step that installs Julia. The `juliagps` and `gaussianprocesses` jobs fail within seconds, so
the workflow fails every week and there are no weekly Julia results. `conformance.yml` has the steps.

## Acceptance Criteria

- [x] The weekly workflow installs Julia and its packages as `conformance.yml` does
- [ ] Both Julia jobs run the scheduled tier on GitHub

## Related

- CIP: 000A, 0005
