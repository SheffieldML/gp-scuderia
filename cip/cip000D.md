---
author: "Neil Lawrence"
created: "2026-11-30"
id: "000D"
last_updated: "2026-12-01"
status: "In Progress"
compressed: false
related_requirements: []
related_cips: ["0003", "0005", "0007", "000A"]
tags:
- cip
- adapters
- loaders
- interoperability
- architecture
title: "Self-contained loaders: optional host-package providers beside gp-scuderia fallbacks"
---

# CIP-000D: Self-contained loaders: optional host-package providers beside gp-scuderia fallbacks

> **Identifiers.** CIP numbers are local to each repository. GPc's `cip/cip000C.md` uses `CIP-000C` for an unrelated topic (finishing ARD stubs). Cross-repository references in this document name the repository explicitly.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted
- [x] In Progress
- [ ] Implemented
- [ ] Closed

## Summary

Each framework adapter in `gp-scuderia` currently mixes three things in one file: the mapping from the wire document to the framework's native model (the **loader**), the oracle policy that makes the framework's numbers reproducible (the **oracle**), and the runner contract (the **harness**). This CIP separates the loader into a self-contained module with a small, stated contract. A host package (GPy, GPc, later others) may provide its own loader. The harness uses the host loader when it is importable and falls back to the `gp-scuderia` copy otherwise.

The host loader is an **opportunity, not a dependency.** `gp-scuderia` installs, runs and passes its full conformance suite with no host loader present. A host loader is accepted only when it reproduces the same goldens and the same refusals as the fallback.

## Motivation

- **The loaders describe the wire format, and the wire format belongs to no single toolbox.** GPc already reads and writes it from C++ (GPc `cip/cip0016.md`, decision 10). GPy has a `to_wire` and `from_wire` only inside `gp-scuderia` (`python/gp_scuderia/gpy_adapter.py`). A user of GPy has to install `gp-scuderia` to read a golden.
- **The current adapters are hard to move.** Each adapter imports `UnsupportedByFramework`, `target_transform` and other helpers from `_common.py`, and some import `params.py`, `kernel_form.py` or `linear_basis.py`. A file copied into another package stops importing.
- **Oracle policy leaks into the loader.** The GPy `from_wire` calls `_exact_inference()`, `_vardtc_inference()` and `_fitc_inference()`, which read the module-level `_CONVENTION` dictionary (`gpy_adapter.py` lines 157–237 and 278–316). A loader cannot move into GPy while it depends on that global state.
- **We want the opportunity without the risk.** A host package that adopts a loader should gain the wire format for free. A host that declines should not be penalised, and gp-scuderia should not depend on the host's release schedule.

This follows the interoperability tenet (speak the formats the community already uses) and the composition tenet (extend by fulfilling a contract, not by rewriting the harness).

## Detailed Description

### Three roles in each adapter

Classification from reading `python/gp_scuderia/gpy_adapter.py`. The other adapters are classified in the implementation audit (Phase 1).

| Role | GPy functions | Moves to a loader module? |
|---|---|---|
| **Loader** (wire ↔ native) | `_KERN`, `_TAG`, `_kern_from_wire`, `_FixedStandardize`, `_BasisMean`, `_target_transform`, `_NONGAUSS`, `_laplace_from_wire`, `from_wire` (278–316), `WireExportError`, `_kern_to_wire`, `_index_column`, `_laplace_to_wire`, `to_wire` (377–440) | Yes |
| **Oracle policy** (reproducible numbers) | `convention`, `_golden_convention`, `oracle_jitter`, `FEATURES`, `LEGACY_EXACT_JITTER`, `KUU_JITTER`, `_CONVENTION`, `_exact_inference`, `_vardtc_inference`, `_fitc_inference` | No. Stays in gp-scuderia. |
| **Harness and reference** | `reference`, `gradient`, `gradient_fd`, `bound`, `psi`, `_integrate_reference`, `_linear_basis_reference`, `_laplace_reference`, `_latent_from_wire` | No. `_latent_from_wire` is loader-shaped but hard-codes a bound jitter, so it stays until Phase 2 settles that. |

### The loader contract

A loader is one Python module. Its contract is:

1. **`from_wire(doc, *, inference=None)`** returns a native model built from a wire document. `inference` is an optional mapping from `"exact"`, `"vardtc"` and `"fitc"` to factories that return the framework's inference object. When it is `None`, the framework's own defaults apply. Conventions (jitters) reach the loader only through this argument, never through module state.
2. **`to_wire(model)`** (optional, where the framework can export) returns a wire document. It raises `WireExportError`, a subclass of `ValueError`, for anything the format cannot carry exactly.
3. **Refusals.** Unsupported features raise `Refused`, a subclass of `NotImplementedError` with a `refusal` attribute holding the reason string. The harness treats any exception with a `refusal` attribute as a refusal. This avoids a dependency on a `gp_scuderia` class, so a host can define its own.
4. **Isolation.** A loader module imports only the standard library, `numpy`, and the framework it wraps. It does not import from `gp_scuderia`. `scripts/check_loader_isolation.py` enforces this.

### Provider selection

Each framework adapter selects its loader once, at import time:

```text
host = importlib.import_module(<host module>) if importable else None
loader = host if host is not None else fallback_loader
```

The selection lives in the adapter, so the harness keeps calling `entry: gp_scuderia.<name>_adapter:reference` and CIP-0003's runner contract is unchanged. The one harness change is that a result records which provider produced it, as an optional top-level field `provider: host | fallback` in `gp-scuderia-result/2`. This is additive and does not change the schema version.

A framework file may pin the provider for CI through an optional block:

```yaml
loader:
  host: gpy.interchange        # module name the host would expose; optional
  provider: auto               # auto | host | fallback; default auto
```

CI runs `provider: fallback` on every pull request. Where a host loader exists, CI also runs `provider: host`. Where it does not, that job reports "host not available" rather than failing.

### GPy

- The loader module is `python/gp_scuderia/loaders/gpy_loader.py`. It holds the loader roles from the table above.
- `gpy_adapter.py` imports it, passes the convention-aware inference factories into `from_wire`, and re-exports `from_wire`, `to_wire`, `WireExportError` and `_BasisMean` under their existing names.
- GPy's own repository is unchanged by this CIP. A GPy maintainer may vendor the file or write an equivalent. That is a decision for the GPy repository, under its own CIP, and gp-scuderia does not wait for it.

### GPc

- GPc already has a host loader: `gpc.interchange.from_wire`, `to_wire` and `reference`, with the mapping in C++ (`CInterchange`). Phase A of GPc CIP-0016 is complete.
- `gpc_adapter.py` is therefore a shim. Its `kernel_form` rewrite (for `mean.linear_basis`) and its refusal of `kern.linear` are loader-shaped logic that the C++ reader does not yet have. They stay in the adapter for now. `kernel_form` is pure algebra, so GPc may add its own copy to the C++ reader under GPc's own CIP. The two copies are then checked against the same goldens (see Open Questions, resolved item 3).
- GPc has no fallback loader. GPc is the framework, so its provider is always `host`.

### Vendoring (optional, for host repositories)

A host that copies a loader file records the source path and hash in a header comment. `scripts/check_loader_isolation.py --vendored <path>` reports drift from the `gp-scuderia` source. Drift is a warning, not a failure. The host owns its copy.

### Circularity risk

The goldens' `x-reference` blocks come from GPy's own reference path. After extraction, the loader shares no code with that path, but both still depend on GPy. Agreement between a host loader and the goldens shows that the wire document means the same thing to both, and nothing more. The independent numpy implementation described in GPc CIP-0016 (agreeing with GPy to 4e-8) remains the external check on GPy itself.

## Implementation Plan

1. **Audit.** Classify every top-level function in each Python adapter (GPy, GPflow, GPJax, GPyTorch, GPflux, GPc, mlai) as loader, oracle or harness. Record the table in this CIP.
2. **Contract.** Add `python/gp_scuderia/loaders/__init__.py` with the `Refused` class, the `WireExportError` class, and the isolation rule. Document the contract in `docs/adding-a-framework.md`.
3. **GPy extraction.** Move the GPy loader roles into `loaders/gpy_loader.py`. Pass inference factories as an argument. Keep `compare.py` output identical, cell for cell, as the framework-files work did.
4. **Provider selection and recording.** Add the selector to `gpy_adapter.py`, the optional `loader` block to `frameworks/gpy.yaml` and the schema, and the `provider` field to results.
5. **Isolation check.** Add `scripts/check_loader_isolation.py`, and run it in CI.
6. **Simulated host.** Test the host path inside gp-scuderia: import `gpy_loader` under an alias and run the conformance suite with `provider: host`. This verifies the path without any change to GPy.
7. **GPc.** Record `provider: host` for GPc. Keep `kernel_form` in gp-scuderia as the fallback. Raise GPc's own copy as a GPc decision, checked against the same `ftc_linear_*` goldens.
8. **Other frameworks.** Repeat steps 3–5 for GPflow, GPJax, GPyTorch and GPflux, in a follow-up CIP once GPy is complete. Mlai delegates to `mlai.gp_io` and needs no extraction.

## Backward Compatibility

- Wire format unchanged (schema `0.1`).
- `gp_scuderia.gpy_adapter` keeps every existing public name by re-export.
- Result files gain an optional `provider` field. Readers that ignore unknown fields are unaffected.
- `scripts/compare.py` output must be identical before and after Phase 3.

## Testing Strategy

- **Parity.** For each golden, the fallback and host providers both reproduce `x-reference` within the golden's tolerance (the CIP-000B categories once accepted). Their refusal sets are identical, and both match `tests/expected_refusals.yaml`.
- **Regression.** The `compare.py` table before and after extraction is identical, cell for cell.
- **Isolation.** `scripts/check_loader_isolation.py` passes on every loader module.
- **Host path without a host.** The simulated host from step 6 exercises the host branch in gp-scuderia's own CI.
- **Negative.** A deliberately broken loader (for example one that drops a jitter argument) must fail the parity test. This shows the test has teeth.

## Implementation Status

- [x] Audit each adapter's functions into loader, oracle and harness roles
- [x] Define the loader contract and `Refused` / `WireExportError` classes
- [x] Extract `loaders/gpy_loader.py` with inference factories as arguments
- [x] Add provider selection, the `loader` framework block, and result `provider` field
- [x] Add `scripts/check_loader_isolation.py` and run it in CI
- [ ] Test the simulated host path and the negative case
- [ ] Record GPc as a host-only provider (deferred; GPc remains host-side)
- [x] Document the contract in `docs/adding-a-framework.md`
- [ ] Extract remaining framework adapters beyond GPy (deferred per CIP scope)

## Open Questions

Decided:

1. **Replace or run beside? Beside.** A host loader runs beside the fallback. The fallback is always tested, and a host loader is never the only path.
3. **Where does `kernel_form` live? In both.** `kernel_form` is exact algebra with no numerical convention in it, so duplicating it is safe. gp-scuderia keeps it as the fallback loader and as the specification the goldens are checked against. GPc's host reader gains its own copy if and when GPc chooses to accept `mean.linear_basis` natively. The two copies must agree on the same inputs, which the parity tests check on the `ftc_linear_*` goldens. Until GPc has a native copy, the GPc adapter keeps calling gp-scuderia's `kernel_form`.
4. **Export in the host. Yes.** GPy's `to_wire` is offered as a host export, because export and import are one contract. The oracle stays in gp-scuderia.

Resolved:

2. **Number collision.** Resolved by renumbering this proposal to `CIP-000D`, the next free number here. `CIP-000C` in GPc is unrelated.

## References

- `cip/cip0003.md` - declarative framework files and the process-level runner contract
- `cip/cip0005.md` - the first benchmark suite, which the parity tests extend
- `cip/cip0007.md` - R frameworks, showing that a new language needs a runner and an adapter, not a harness change
- `cip/cip000A.md` - the Julia adapter as a worked example of a thin shared helper
- `cip/cip000B.md` - tolerance categories that parity tests depend on
- `docs/adding-a-framework.md` - the current adapter checklist
- GPc `cip/cip0016.md` - shared interchange, C++ canonical reader and writer
- `python/gp_scuderia/gpy_adapter.py` and `python/gp_scuderia/gpc_adapter.py` - the code this CIP reorganises
