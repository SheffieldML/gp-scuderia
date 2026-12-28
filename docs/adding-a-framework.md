# Adding a framework

Every framework in `gp-scuderia` is described by a declarative file under `frameworks/<name>.yaml` and executed through a uniform process-level runner contract. Adding a framework requires no edits to the CI workflow or the comparison harness (unless introducing a new runner language).

## 1. Declarative framework file

Create `frameworks/<name>.yaml` conforming to `schemas/framework.schema.json`. Example (`frameworks/gpflow.yaml`):

```yaml
name: gpflow
runners:
  - id: python
    kind: python
    entry: gp_scuderia.gpflow_adapter:reference
    install: {pinned: ci/pinned-gpflow.txt, latest: ci/latest-gpflow.txt}
    versions: [gpflow, tensorflow, tensorflow-probability, numpy]
ci:
  modes: [pinned, latest]     # latest runs on the weekly schedule only
  unsupported_check: true     # refused features are tested explicitly
capabilities:
  approximations: [ftc, dtcvar]
  kernels: [rbf, matern32, matern52, white, bias, linear, add, prod]
  likelihoods: [gaussian, bernoulli]
  inference: [exact, vi]
  extras: [mean.constant, normalizer.center, normalizer.standardize]
operations: [gradient]
```

Key fields:

- `runners`: `kind` is one of `python`, `octave`, `r`, or `julia`.
  - `python` runners specify `entry: module:function` and `install: {pinned, latest}` pip requirement files.
  - `octave` runners specify `script` (under `octave/`), `env` (environment variable pointing to the checkout, e.g. `GPMAT`, `GPML`), and a `fetch` block for `scripts/ci_fetch.py`.
  - `r` runners specify `script` (under `R/`) and `install: {pinned, latest}` package lists (`ci/pinned-r.txt`, `ci/latest-r.txt`).
  - `julia` runners specify `script` (under `julia/`) and `install: {pinned, latest}` package lists (`ci/pinned-julia.txt`, `ci/latest-julia.txt`).
- `ci`: `modes` (`[pinned]` or `[pinned, latest]`), `unsupported_check` (boolean), or `job: true` for frameworks that run in a bespoke CI job (such as `gpc`, which compiles C++ from source).
- `capabilities`: exact set of supported `approximations`, `kernels`, `likelihoods`, `inference`, and `extras`. Optional `models` (e.g. `[deep_gp]`) opts the framework into tier-specific workflows such as `deep.yml`.
- `operations`: optional operations beyond `reference` (`gradient`, `bound`, `psi`).

`scripts/check_framework_files.py` validates every `frameworks/*.yaml` against `schemas/framework.schema.json` and derives the set of goldens each framework is expected to refuse, checking both directions against `tests/expected_refusals.yaml`.

## 2. Runner contract

`scripts/harness.py` invokes every runner through a file-based process boundary (`GPSCUDERIA_TASK` in, `GPSCUDERIA_OUT` out, `GPSCUDERIA_ROOT` set to the repository root):

- **Task file (`gp-scuderia-task/1`, `/2`, or `/3`):**
  ```json
  {
    "schema": "gp-scuderia-task/2",
    "tasks": [
      {"name": "ftc_rbf_white", "golden": "/path/to/ftc_rbf_white.json", "operations": ["gradient"]}
    ]
  }
  ```
  The harness selects the lowest schema version needed by the batch: `1` for `reference` only, `2` when `operations` includes `gradient`, and `3` when `operations` includes `bound` or `psi`. Timing tasks include a `timing` object with repeat/warmup parameters.
- **Result file (`gp-scuderia-result/2`):**
  ```json
  {
    "schema": "gp-scuderia-result/2",
    "results": {
      "ftc_rbf_white": {"log_likelihood": -12.34, "mean": [...], "var": [...]},
      "fitc_matern52": {"refused": "FITC is not realised by this framework"}
    }
  }
  ```
  Each task entry must be one of:
  - A numeric result (`log_likelihood` or `elbo`, `mean`, `var`, and optionally `latent_mean`, `latent_var`, `gradient`, `psi0`/`psi1`/`psi2`, `timing`).
  - `psi0` has length n, `psi1` is n x m and `psi2` is m x m (summed over points). Shapes are compared exactly, so an adapter converts its framework's own layout.
  - `{"refused": "<reason>"}` when a model feature is unsupported (Python adapters raise `UnsupportedByFramework`; Octave raises `gpscuderia:unsupported`; R and Julia call their shared `refuse(...)` helper).
  - `{"error": "<message>"}` for unexpected runtime failures.
- **Crash isolation:** if the runner process crashes on a batch, `scripts/harness.py` retries tasks one by one so a single crash cannot hide the remaining results.
- **Thread control:** for single-thread timing (`threads=1`), the harness sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `JULIA_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `TF_NUM_INTRAOP_THREADS`, `TF_NUM_INTEROP_THREADS`, and `XLA_FLAGS`.

Verify contract compliance with `python scripts/check_runner_contract.py`.

## 3. Generated CI matrix

`scripts/ci_matrix.py` reads `frameworks/*.yaml` and emits the GitHub Actions job matrix consumed by `.github/workflows/conformance.yml`, `.github/workflows/benchmarks-scheduled.yml`, and `.github/workflows/deep.yml`:

```bash
python scripts/ci_matrix.py                  # pinned jobs for PRs
python scripts/ci_matrix.py --latest         # pinned + latest for scheduled runs
python scripts/ci_matrix.py --models deep_gp # frameworks declaring models: [deep_gp]
```

Latest-mode jobs run with `continue-on-error: true` so upstream releases report drift without breaking PR builds.

## 4. Loader contract (CIP-000D)

A **loader** is a self-contained module that maps a wire document to a framework's
native model (and optionally back). Oracle policy (jitters, conventions) stays in
the adapter; the harness keeps calling `entry: gp_scuderia.<name>_adapter:reference`.

Contract:

1. `from_wire(doc, *, inference=None)` returns a native model. `inference` is an
   optional mapping from `"exact"`, `"vardtc"` and `"fitc"` to zero-argument
   factories. When `None`, the framework's own defaults apply. Conventions reach
   the loader only through this argument.
2. `to_wire(model)` (optional) returns a wire document, or raises `WireExportError`.
3. Unsupported features raise `Refused` (or any exception with a `refusal`
   attribute). The process runner turns that into `{"refused": ...}`.
4. Isolation: a loader imports only the standard library, numpy, and the framework
   it wraps. `scripts/check_loader_isolation.py` enforces this.

GPy's fallback lives at `python/gp_scuderia/loaders/gpy_loader.py`. A host package
may expose the same surface (for example `gpy.interchange`); set
`GPSCUDERIA_LOADER_PROVIDER` to `host`, `fallback`, or `auto` (default). The
framework file may document the host module:

```yaml
loader:
  host: gpy.interchange
  provider: auto
```

## 5. Checklist for a new framework

1. Add the adapter under `python/gp_scuderia/`, `octave/`, `R/`, or `julia/`. Convert wire parameters at the boundary and refuse unsupported features cleanly (never substitute). Prefer a `loaders/<name>_loader.py` when the mapping can stand alone (CIP-000D).
2. Add pinned (and optionally latest) install manifests under `ci/`.
3. Add `frameworks/<name>.yaml` declaring exact capabilities, runner, and CI settings.
4. Add the framework key to every entry in `registry/types.yaml` (using `null` where no native equivalent exists).
5. Add the framework's derived refusals to `tests/expected_refusals.yaml`.
6. Run `python scripts/validate.py`, `python scripts/check_framework_files.py`, `python scripts/check_runner_contract.py`, `python scripts/check_loader_isolation.py` (if a loader exists), and `python scripts/compare.py <name>`.
7. Document framework-specific parameter conversions and known numerical deviations under `docs/`.
