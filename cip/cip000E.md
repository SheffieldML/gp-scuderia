---
author: "Neil Lawrence"
created: "2026-11-30"
id: "000E"
last_updated: "2026-12-14"
status: "In Progress"
compressed: false
related_requirements: []
related_cips: ["0005", "000B", "000D", "0010"]
tags:
- cip
- references
- profiles
- conformance
- versioning
- interoperability
title: "Declarable, versioned reference distributions and named reference profiles"
---

# CIP-000E: Declarable, versioned reference distributions and named reference profiles

> **Identifiers.** CIP numbers are local to each repository. `GPy`'s `cip/cip000E.md` uses `CIP-000E` for an unrelated topic (Cython hygiene and direction). Cross-repository references in this document name the repository explicitly.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted
- [x] In Progress
- [ ] Implemented
- [ ] Closed

## Summary

`gp-scuderia` already uses a reference library, but that reference is implicit, inconsistent across goldens, and pinned to an old release. This CIP makes reference distributions explicit, structured, and versioned without weakening the repository's "no normative framework" principle for model semantics.

We separate two meanings of "normative": the wire format remains authoritative for what a model means, while each conformance run declares *which versioned reference distribution* it compares numbers against. Goldens gain structured, keyed `x-reference` entries (allowing multiple reference distributions to coexist side by side), named reference profiles declare pinned environments and oracle conventions, regeneration rules prevent a framework revision under test from checking itself, and library-independent checks remain mandatory gates on every declared reference distribution.

## Motivation

- **GPy is hard-wired as the implicit reference, and the pin is stale.** `README.md` labels GPy `(oracle)`, `frameworks/gpy.yaml` gives it a dedicated oracle role, `.github/workflows/conformance.yml` builds the `oracle` job from `ci/pinned-gpy.txt`, and `scripts/benchmarks.py` imports `gpy_adapter` directly. `ci/pinned-gpy.txt` pins `GPy==1.13.2` (`numpy==1.26.4`, `scipy==1.12.0`). That pin predates GPy 1.15 and the 1.16 release candidates, so the reference lags the GPy work we need to verify.
- **The `oracle` field in golden files is free text and mixed.** Across the 23 current goldens in `examples/`, `x-reference.oracle` holds at least six incompatible strings: `GPy`, `GPy (cross-checked: numpy Laplace, Rasmussen and Williams Alg 3.1/3.2)`, `GPflow SVGP`, `numpy reference gp_scuderia.linear_basis (CIP-0009)`, `numpy reparameterised whitened bound with frozen eps (scripts/make_deep_goldens.py)`, and a prose description of dense quadrature in `examples/inla/laplace_bernoulli_inla.yaml`. None records a package version, numerical stack version, or pinned environment.
- **There is an unresolved tension in the repository contract.** `README.md` states "no normative framework" alongside "GPy (oracle)". Without separating *semantic authority* (what a wire document means) from *numerical reference* (which release's outputs a run compares against), declaring a reference distribution looks like contradicting the framework-neutral design.
- **Downstream parity suites need a single mechanism.** `GPy` `CIP-0010` (Workstream C) plans a golden-value corpus for checking GPy 1.20 and a future GPy 2 against GPy 1. Building a separate `.npz` and JSON corpus inside GPy duplicates `gp-scuderia`'s goldens, adapters, tolerances, and gradient checks. A declared `gpy@1.16.0` reference profile turns GPy's golden corpus into a consumer of `gp-scuderia` rather than a parallel system.
- **The groundwork is already under way.** `CIP-000D` (proposed on 2026-11-30) separates oracle policy (such as jitter conventions) from model-loading code (`loaders/`). This CIP builds directly on that split.

## Detailed Description

### 1. Separating two meanings of "normative"

We distinguish two roles that are currently conflated:

1. **Semantic authority (wire format).** `schemas/model.schema.json`, `registry/types.yaml`, and `docs/overview.md` define what a document means: units, parameterisations, likelihood links, mean and normalizer semantics, and what counts as a refusal. **No framework is normative here.** Every toolbox converts wire parameters at its boundary and refuses unsupported features rather than substituting silently.
2. **Numerical reference distribution (declarable).** A conformance or parity run compares a framework's computed outputs against recorded values produced by a named, versioned reference distribution — for example `gpy@1.16.0`, `gpflow@2.11.2`, or a library-independent numerical method (`independent@quadrature`, `independent@linear_basis`).

Keeping these roles distinct preserves the `README.md` principle while letting users and CI declare exactly whose numbers a run checks against.

### 2. Structured, versioned reference records in goldens

Each golden separates evaluation inputs from expected outputs using two `x-*` extension blocks: `x-query` holds the shared query inputs (`Xnew`, and `frozen_eps` for deterministic deep-GP checks), while `x-reference` becomes a pure mapping from reference identifier (`<name>@<version>` for a library distribution, or `independent@<method>` for a library-independent reference) to its structured reference record. Recording `x-query` once ensures every reference distribution on the same golden evaluates the exact same query points and allows documents without stored reference values (such as generated benchmark tasks) to declare query points cleanly.

```yaml
x-query:
  Xnew: [[-1.5], [0.5], [3.0]]
x-reference:
  gpy@1.16.0:
    oracle:
      framework: gpy
      version: "1.16.0"
      numpy: "2.1.3"
      scipy: "1.14.1"
      convention: gpy-default
      jitter: {exact: 1.0e-08, vardtc_kuu: 1.0e-06, fitc_kuu: 1.0e-06}
      profile: gpy@1.16.0
    log_likelihood: -5.057372431473991
    mean: [-0.06972589070470193, 0.4518935659782553, 0.07030569162611214]
    var: [0.33610809407586983, 0.33441675341328236, 0.5399552012698005]
    gradient:
      kernel.parts.0.variance: ...
      kernel.parts.0.lengthscale: ...
      kernel.parts.1.variance: ...
      likelihood.variance: ...
    tolerance:
      category: A                  # CIP-000B named category (or explicit per-field bounds with rationale)
  gpy@1.13.2:
    oracle:
      framework: gpy
      version: "1.13.2"
      numpy: "1.26.4"
      scipy: "1.12.0"
      convention: gpy-legacy
      jitter: {exact: 1.0e-08, vardtc_kuu: 1.0e-08, fitc_kuu: 1.0e-06}
      profile: gpy@1.13.2
    log_likelihood: -5.057372431473991
    mean: [-0.06972589070470193, 0.4518935659782553, 0.07030569162611214]
    var: [0.33610809407586983, 0.33441675341328236, 0.5399552012698005]
    tolerance:
      log_likelihood: 1.0e-04
      mean: 1.0e-07
      var: 1.0e-05
```

For goldens whose reference is a library-independent numerical computation (such as dense quadrature for `examples/inla/laplace_bernoulli_inla.yaml` or exact linear-basis algebra for `examples/ftc_linear_*.yaml`), the `oracle` object records `kind: independent`, the generator script, the method, and the numerical stack versions:

```yaml
x-query:
  Xnew: [[-3.5], [-2.5], [-1.5], [-0.5], [0.5], [1.5], [2.5], [3.5]]
x-reference:
  independent@quadrature:
    oracle:
      kind: independent
      method: dense_quadrature
      generator: scripts/check_inla_hyperparameters.py
      numpy: "2.1.3"
      scipy: "1.14.1"
      details: {grid_points: 6441, boundary_mass: 2.0e-07}
    latent_mean: [...]
    latent_var: [...]
    hyperparameters:
      lengthscale: {mean: 0.770647, sd: 0.865013}
      variance: {mean: 2.871803, sd: 2.906112}
    tolerance:
      category: E
```

Key properties of this structure:

- **Side-by-side coexistence.** `gpy@1.13.2` and `gpy@1.16.0` (or `gpflow@2.11.2` and `independent@quadrature`) can sit next to each other in the same golden. Any numerical drift between releases — for example, a change in default `K_uu` jitter or a bug fix — is directly visible in version control rather than overwritten in place.
- **Gradients are first-class.** Reference records may carry wire-unit `gradient` dictionaries (as specified in `CIP-0005`), enabling a parity profile such as `gpy@1.16.0` to verify log likelihoods, predictions, and analytical gradients in one pass.
- **Tolerance governance.** Every reference record's `tolerance` block conforms to `CIP-000B` (a named category `A`–`F` or explicit per-metric bounds with documented error-budget rationale).

### 3. Named reference profiles

A new `references/` directory holds one declarative YAML file per named reference profile, validated by a JSON Schema (`schemas/reference_profile.schema.json`). Each profile declares the reference distribution, its pinned environment, its oracle convention (defined under `CIP-000D`), the operations it covers, and the golden set it applies to.

```yaml
# references/gpy-1.16.0.yaml
id: gpy@1.16.0
description: GPy 1.16.0 parity reference for GPy 1.20, future GPy 2, and cross-framework conformance
status: active                  # active | previous | lts | retired
oracle:
  framework: gpy
  version: "1.16.0"
  install: ci/pinned-gpy-1.16.0.txt
  python: "3.11"
  convention: gpy-default       # resolved via CIP-000D oracle policy
operations: [log_likelihood, predict, gradient]
goldens:
  include:
    - examples/*.yaml
    - examples/latent/*.yaml
  exclude:
    - examples/ftc_linear_profiled.yaml
    - examples/ftc_linear_flat_prior.yaml
    - examples/ftc_linear_gaussian_prior.yaml
    - examples/ftc_linear_gaussian_prior_diag.yaml
    - examples/ftc_linear_quadratic_profiled.yaml
independent_checks:
  - gradient_fd                 # central finite differences (CIP-0005)
  - laplace_independent         # Rasmussen and Williams Alg. 3.1/3.2
  - sparse_properties           # DTCVar lower bound and nested inducing sets
```

Other declared profiles follow the same contract:

- `references/gpy-1.13.2.yaml` (`status: previous`) — makes the existing `ci/pinned-gpy.txt` (`GPy==1.13.2`) explicit during the transition to `gpy@1.16.0`.
- `references/gpflow-2.11.2.yaml` (`status: active`) — formalises the GPflow SVGP reference already used by `examples/vi/*.yaml`.
- `references/independent.yaml` (`status: active`) — covers library-independent references (INLA dense quadrature, exact linear-basis algebra, frozen-noise deep GP bound).
- `references/default.yaml` — defines the central default profile mapping used when `--against` is omitted, via ordered `select` rules so goldens stay purely factual and default promotions are a one-line reviewed diff:

```yaml
# references/default.yaml
id: default
description: Default reference profile per golden when compare.py --against is omitted
select:
  - {match: "examples/vi/*.yaml", profile: gpflow@2.11.2}
  - {match: "examples/inla/*.yaml", profile: independent@quadrature}
  - {match: "examples/deep/deep_two_layer.yaml", profile: independent@deep_frozen_eps}
  - {match: "examples/ftc_linear_*.yaml", profile: independent@linear_basis}
  - {match: "examples/**/*.yaml", profile: gpy@1.16.0}
```

**CLI and harness integration.**

- `scripts/compare.py <framework> --against <profile>` compares `<framework>` against the reference entries matching `<profile>` (for example `python scripts/compare.py gpy --against gpy@1.16.0`).
- When `--against` is omitted, `compare.py` resolves each golden's profile through `references/default.yaml`, preserving current day-to-day usage while recording the resolved profile ID in the result JSON (`reference_profile: "gpy@1.16.0"`).
- `scripts/benchmarks.py generate --profile <profile>` generates benchmark references using the declared profile rather than importing `gpy_adapter` unconditionally.
- A framework under test — including GPy `main` (1.20), a future GPy 2, GPflow, GPc, GPmat, R, or Julia — is passed as the subject to `compare.py`, completely decoupled from which distribution wrote the reference numbers.

### 4. Regeneration rules

To close the circularity risk of a development branch checking itself:

1. **Script-only generation.** Reference entries in `examples/**/*.yaml` and their `.json` twins are written only by a single generator entry point (`scripts/make_references.py --profile <id>`), never edited by hand.
2. **Pinned environment enforcement.** Before writing any number, the generator inspects the installed versions of the declared framework and its numerical dependencies (`numpy`, `scipy`, and any pinned packages listed in the profile's `install` file). If the installed version does not match the profile's declared `version` (for example, an editable `main` checkout or a dirty dev version when generating `gpy@1.16.0`), the generator refuses to run.
3. **Separation from the system under test.** CI jobs that test a framework against `--against <profile>` run read-only against checked-in goldens and never invoke regeneration. In particular, GPy `main` CI pins a `gp-scuderia` release (or commit) and executes `compare.py gpy --against gpy@1.16.0`; it cannot regenerate `gpy@1.16.0`.
4. **Recorded provenance.** Every generated reference block records the installed versions, convention name, jitter settings, and profile ID. `scripts/validate.py` verifies that every reference key in a golden corresponds to a declared profile in `references/` and carries required provenance fields.

### 5. Independent checks that depend on no GP library

Declaring a library release as a reference distribution states a *parity target*, not mathematical infallibility. If a reference distribution contains a bug — as GPy did with the `EQ_ODE1` sign error and the EP hang — treating that library as unexamined truth would freeze the bug into the conformance suite. **gp-scuderia CIP-0010** (EP on the wire) therefore requires EP goldens against `gpy@1.16.0` (post parity fix) plus GPML `infEP`, not against the legacy `1.13.2` pin alone.

Therefore, library-independent checks stay mandatory and run against every declared reference distribution at generation time and in CI:

- **Central finite-difference gradients** (`scripts/check_gradient.py`, `CIP-0005`): every analytical gradient stored in a reference record must agree with central differences of the reference's own log likelihood within the `CIP-000B` Category D bound.
- **Rasmussen and Williams Algorithms 3.1 and 3.2** (`scripts/check_laplace_independent.py`): pure NumPy/SciPy Laplace approximation cross-checks every Laplace golden.
- **Dense numerical integration and Gauss-Hermite quadrature** (`scripts/check_inla_hyperparameters.py`, `gauss_hermite_psi` in `scripts/benchmarks.py`): independent quadrature verifies INLA hyperparameter posteriors and Bayesian GP-LVM \(\psi\)-statistics.
- **Exact linear-basis algebra and frozen-noise bounds** (`gp_scuderia.linear_basis`, `scripts/make_deep_goldens.py`): pure NumPy implementations check universal kriging and deep-GP reparameterised bounds.
- **Structural GP invariants** (`scripts/check_sparse_properties.py`, `CIP-0005`): DTCVar lower-bound inequality and monotonicity under nested inducing sets hold independently of any library.

When a declared library reference disagrees with an independent check, the discrepancy must be surfaced explicitly (as a known-issue record with an upstream bug link) rather than masked by loosening tolerances.

### Cross-repository alignment

- **GPy (`CIP-0010` Workstream C).** Once this CIP is accepted, `GPy/cip/cip0010.md` should be amended so Workstream C (Golden-value corpus) points to `gp-scuderia`'s `gpy@1.16.0` reference profile rather than building a separate `.npz` + JSON corpus inside GPy. GPy 1.20 CI (and later GPy 2 CI) pins a `gp-scuderia` release and runs `compare.py gpy --against gpy@1.16.0` covering log likelihoods, predictions, and gradients.
- **GPflow and other ecosystems.** Variational goldens (`examples/vi/*.yaml`) already rely on GPflow SVGP; declaring `gpflow@2.11.2` makes that explicit and shows that `gp-scuderia` is not GPy-centric while keeping GPy's parity role intact.

### Risks and mitigations

| Risk | Mitigation |
|---|---|
| **Reference proliferation.** Accumulating many historical reference sets bloats golden files and CI matrices. | **Retirement rule:** keep at most two moving library releases per declared reference framework — `active` (current) and `previous` — alongside active `independent@*` references and explicitly tagged `lts` parity baselines (such as `gpy@1.16.0` once `gpy@1.20.0` exists). Retiring an older release requires an explicit commit once downstream CI consumers have migrated. |
| **Silent tolerance loosening.** Updating a reference distribution creates pressure to widen tolerances so mismatches pass. | **Governed by `CIP-000B`:** every reference record uses named `CIP-000B` tolerance categories or explicit overrides with error-budget rationale. Add a CI check (`scripts/check_reference_profiles.py`) that flags any tolerance widening on golden diffs unless explicitly justified. |
| **Dependency on `CIP-000D`.** Oracle policy (jitter conventions) currently lives inside `gpy_adapter.py`'s model-loading code (`_CONVENTION`, `_exact_inference`, `_vardtc_inference`, `_fitc_inference`). | **Explicit ordering:** `CIP-000D` must land before implementing profile-driven oracle selection (Phase 2 onward). Schema and profile specification work (Phase 1) can be reviewed in parallel, but adapter wiring waits on `CIP-000D`. |
| **Preserving library bugs as ground truth.** Declaring `gpy@1.16.0` as a reference could protect bugs in GPy 1.16.0. | **Independent checks stay mandatory** (Section 5) and run against every declared reference distribution; mismatches against independent checks cannot be silenced by widening tolerances. |

## Implementation Plan

1. **Prerequisite (`CIP-000D`).** Complete `CIP-000D` so oracle policy (jitter conventions) is cleanly separated from model loaders.
2. **Schemas and profile registry.** Add `schemas/reference_profile.schema.json` and extend `scripts/validate.py` to validate both `references/*.yaml` (including `references/default.yaml`) and structured `x-reference` blocks in `examples/**/*.yaml`. Add `scripts/check_reference_profiles.py` to enforce the retirement rule (at most `active` + `previous` per framework, plus explicit `lts` baselines), verify that every golden matches a `references/default.yaml` rule pointing to an existing non-retired reference block, and detect unannotated tolerance widening.
3. **Initial reference profiles.** Create `references/gpy-1.13.2.yaml` (`status: previous`, pointing to `ci/pinned-gpy.txt`), `references/gpy-1.16.0.yaml` (`status: active`, pointing to a new `ci/pinned-gpy-1.16.0.txt` once GPy 1.16.0 is released), `references/gpflow-2.11.2.yaml` (`status: active`), `references/independent.yaml` (`status: active`), and `references/default.yaml`.
4. **Cross-language runner and export support for `x-query`.** Update `schemas/task.schema.json` and all five language runners to read `Xnew` (and `frozen_eps` where applicable) from `x-query` with a transitional fallback to `x-reference`: Python (`python/gp_scuderia/run.py`, `_common.py`, `gpc_adapter.py`, `gpy_adapter.py`), Octave (`octave/gpml/gpmlReference.m`, `octave/gpmat/runGpmat.m`, `octave/gpscuderia/gpscuderiaEvalQuiet.m`, `gpscuderiaFromModel.m`), R (`R/gpscuderia/gaussian.R`), Julia (`julia/GPScuderia/gaussian.jl`), and C++ (`GPc/testInterchange.cpp`, `GPc/CInterchange.cpp`). Exporters (`to_wire` / `gpscuderiaFromModel.m` / `CInterchange`) strip both `x-query` and `x-reference`.
5. **Unified generator with environment guards.** Update `scripts/make_references.py` (and fold or wire `make_vi_goldens.py`, `make_inla_golden.py`, `make_deep_goldens.py`, `make_linear_basis_goldens.py`) to accept `--profile <id>`, verify installed versions against the profile pin, run the profile's `independent_checks`, write `x-query`, and emit structured `x-reference.<id>` entries (including wire-unit gradients where supported).
6. **Harness and CLI (`--against`).** Add `--against <profile>` to `scripts/compare.py` and `--profile <id>` to `scripts/benchmarks.py`, reading `x-query` and structured `x-reference` entries (with backward-compatible fallback for legacy flat blocks during migration) and recording `reference_profile` in result JSON files.
7. **Migrate goldens and CI.** Migrate all 23 existing goldens to `x-query` plus structured `x-reference` records (initially with `gpy@1.13.2`, `gpflow@2.11.2`, and `independent@*`, then adding `gpy@1.16.0` alongside `gpy@1.13.2` once GPy 1.16.0 ships). Update `.github/workflows/conformance.yml` so the oracle job uses declared profiles rather than a hard-coded `ci/pinned-gpy.txt`.
8. **Documentation and downstream handoff.** Update `README.md` and `docs/overview.md` to reflect the separation between wire-format authority and declarable reference distributions. Coordinate the `GPy` `CIP-0010` Workstream C amendment so GPy 1.20 CI pins `gp-scuderia` and runs `compare.py gpy --against gpy@1.16.0`.

## Backward Compatibility

- **Wire format unchanged.** `schema_version` remains `"0.1"`. All changes sit under the `x-query` and `x-reference` extension fields (both permitted by `patternProperties: {"^x-": {}}`) and new repository-level `references/` files.
- **Transitional dual-read support.** All five language runners read `x-query` first and fall back to `x-reference.Xnew` / `x-reference.frozen_eps` until all 23 goldens are migrated in Phase 7. Likewise, `scripts/compare.py`, `scripts/conformance_gpy.py`, and other check scripts continue reading legacy flat `x-reference` blocks (identified by a scalar `oracle` field) during the transition.
- **Default CLI behaviour preserved.** Running `python scripts/compare.py <framework>` without `--against` resolves each golden through `references/default.yaml`, keeping existing local workflows working.
- **Result schema.** Adding an optional `reference_profile` string field to `compare.py` output JSON is additive; existing report consumers remain compatible.

## Testing Strategy

- **Schema and provenance checks.** `scripts/validate.py` rejects goldens whose `x-reference` key is undeclared in `references/`, lacks version metadata, or omits required provenance fields.
- **Coexistence and drift visibility.** A unit test constructs a golden carrying both `gpy@1.13.2` and `gpy@1.16.0` with distinct values and confirms `compare.py --against gpy@1.13.2` and `compare.py --against gpy@1.16.0` select the respective block and report deviations independently.
- **Regeneration guard (negative test).** Invoking `scripts/make_references.py --profile gpy@1.16.0` in an environment with a mismatched GPy version (such as `1.13.2` or an unpinned dev install) must exit non-zero without modifying golden files.
- **Retirement rule and default mapping check.** `scripts/check_reference_profiles.py` fails if a framework declares more than two moving non-retired profiles (`active` + `previous`, excluding explicitly tagged `lts` baselines), or if any golden fails to resolve to an existing non-retired block via `references/default.yaml`.
- **Tolerance loosening gate.** A negative test that widens a tolerance under `x-reference.<id>.tolerance` without an explicit `CIP-000B` category/override rationale fails the profile check.
- **Independent checks on reference profiles.** Every profile's `independent_checks` (finite-difference gradients, Rasmussen and Williams Laplace, dense quadrature, sparse bounds) run in CI and fail the build if a declared reference disagrees with them.

## Related Requirements

None yet in `gp-scuderia`. Cross-repository: feeds `GPy` `REQ-0001` (GPy1 scripts run under the successor compatibility layer) via `GPy` `CIP-0010` Workstream C.

## Implementation Status

- [x] Prerequisite: `CIP-000D` landed for GPy (loaders separated from oracle policy; other frameworks deferred)
- [x] Reference profile schema (`schemas/reference_profile.schema.json`) and validation checks
- [x] Initial profiles in `references/` (`gpy-1.13.2`, `gpy-1.16.0` placeholder, `gpflow-2.11.2`, `independent@*`, `default`)
- [x] Cross-language runners (Python, Octave, R, Julia) and export strippers updated for `x-query` with fallback
- [ ] C++ `GPc` dual-read for `x-query` (separate repository; deferred)
- [x] Unified `scripts/make_references.py --profile` with pinned-environment guard
- [x] `compare.py --against <profile>` and `benchmarks.py --profile` support
- [x] Migrate 23 goldens to `x-query` + structured `x-reference` records and update CI workflow
- [x] Update `README.md` / `docs/overview.md`
- [ ] Coordinate `GPy` `CIP-0010` Workstream C amendment (after `gpy@1.16.0` goldens exist)
- [ ] Populate `gpy@1.16.0` reference numbers once GPy 1.16.0 is released and pinned

## Open Questions

### Decided

1. **Directory name.** `references/` (aligned with `frameworks/` and `benchmarks/`).
2. **Placement of shared query inputs (`Xnew`, `frozen_eps`).** Sibling top-level `x-query` block (`x-query: {Xnew: ..., frozen_eps: ...}` beside a pure `x-reference: {<profile_id>: {...}}` mapping). Keeps evaluation inputs cleanly separated from expected outputs and lets documents carry query points without stored reference values; runners across all five languages read `x-query` with a transitional fallback to `x-reference`.
3. **Default when `--against` is omitted.** Defined centrally in `references/default.yaml` via ordered `select` rules, keeping goldens purely factual and making default promotions a one-line reviewed diff. Validated by `scripts/check_reference_profiles.py`.
4. **Gradient storage scope.** Store wire-unit `gradient` vectors in every golden whose profile includes `gradient` and whose model supports analytical wire-unit gradients (excluding non-differentiable or moment-only goldens such as INLA hyperparameter posteriors).
5. **Retirement window exceptions.** Support an explicit `status: lts` tag for long-term parity targets (such as `gpy@1.16.0` once `gpy@1.20.0` exists) so GPy 1 parity is not forcibly retired under the `active` + `previous` rule.

## References

- `cip/cip0005.md` — first benchmark suite and wire-unit gradient agreement
- `cip/cip000B.md` — tolerance framework for GP conformance and posterior comparisons
- `cip/cip000D.md` — self-contained loaders separating oracle policy from model loading (prerequisite)
- `cip/cip0003.md` — declarative framework files and process-level runner contract
- `README.md`, `frameworks/gpy.yaml`, `ci/pinned-gpy.txt`, `.github/workflows/conformance.yml` — current implicit GPy oracle wiring
- `scripts/compare.py`, `scripts/make_references.py`, `scripts/benchmarks.py`, `scripts/check_gradient.py`, `scripts/check_laplace_independent.py`, `scripts/check_inla_hyperparameters.py`
- `GPy` `cip/cip0010.md` — GPy2 readiness (Workstream C: Golden-value corpus, to be amended to reference `gpy@1.16.0`)
