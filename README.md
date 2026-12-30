# gp-scuderia

Shared, framework-neutral **model interchange** and **conformance suite** for Gaussian process toolboxes across Python, C++, Octave/MATLAB, R, and Julia.

- **YAML primary**, JSON isomorphic (same abstract tree, validated by JSON Schema 0.1)
- **Portable type tags** derived from GPy class names (`GPy.kern.RBF` → `kern.rbf`)
- **Wire format is semantically authoritative; numerical references are declarable**: every toolbox converts wire parameters (natural, positive, untransformed) at its boundary and refuses unsupported features rather than substituting silently. Conformance compares against named reference profiles under `references/` (CIP-000E), not an implicit framework monopoly
- **Declarative framework files** (`frameworks/*.yaml`) drive the CI matrix, expected refusals, and benchmarks across 14 frameworks

## Frameworks in CI

| Language | Frameworks |
|----------|------------|
| Python | [GPy](https://github.com/SheffieldML/GPy) (default `gpy@1.13.2` reference profile), [GPflow](https://github.com/GPflow/GPflow), [GPyTorch](https://gpytorch.ai), [GPflux](https://github.com/secondmind-labs/GPflux), [GPJax](https://github.com/JaxGaussianProcesses/GPJax), [mlai](https://github.com/lawrennd/mlai) |
| C++ / Python | [GPc](https://github.com/SheffieldML/GPc) |
| Octave / MATLAB | [GPmat](https://github.com/SheffieldML/GPmat), [GPML](http://gaussianprocess.org/gpml/code/matlab/doc/) |
| R | [kergp](https://cran.r-project.org/package=kergp), [DiceKriging](https://cran.r-project.org/package=DiceKriging), [GauPro](https://cran.r-project.org/package=GauPro) |
| Julia | [AbstractGPs + KernelFunctions](https://github.com/JuliaGaussianProcesses/AbstractGPs.jl) (`juliagps`), [GaussianProcesses.jl](https://github.com/STOR-i/GaussianProcesses.jl) (`gaussianprocesses`) |

GPc tracks its side of the interchange under [REQ-000A](https://github.com/SheffieldML/GPc/blob/main/requirements/req000A_shared-model-interchange.md) / [CIP-0016](https://github.com/SheffieldML/GPc/blob/main/cip/cip0016.md).

## Layout

| Path | Role |
|------|------|
| `schemas/` | JSON Schema for interchange documents (`model.schema.json`), framework files, and benchmarks |
| `registry/types.yaml` | Portable tag ↔ native type and parameter map for each framework |
| `frameworks/` | Declarative capability, runner, and CI specification for each framework |
| `examples/` | Golden `.yaml` models and `.json` twins: exact/sparse/Laplace at root, plus `vi/`, `inla/`, `latent/`, `deep/` |
| `references/` | Named reference profiles (`gpy@…`, `gpflow@…`, `independent@…`) and `default.yaml` selection rules (CIP-000E) |
| `benchmarks/` | Declarative accuracy, gradient, sparse-property, GP-LVM, and timing benchmark definitions |
| `python/gp_scuderia/` | Python adapters, process runner, shared helpers, and the `gp-scuderia` commands (`cli/`) |
| `octave/`, `R/`, `julia/` | Octave (GPmat, GPML), R (kergp, DiceKriging, GauPro), and Julia (AbstractGPs, GaussianProcesses) runners |
| `tests/` | Valid, invalid, and cross-field fixtures; `expected_refusals.yaml` snapshot |
| `scripts/` | Checkout entry points: validation (`validate.py`, `check_framework_files.py`), conformance (`compare.py`), benchmarks (`benchmarks.py`), CI matrix (`ci_matrix.py`) |
| `docs/` | Formal documentation |
| `cip/`, `backlog/` | Design proposals (CIPs) and active implementation tasks |

## Documentation

- [Wire format overview](docs/overview.md) — encodings, units, parameter conversions, mean/normalizer semantics, multi-output, Laplace, VI, INLA `integrate`, GP-LVM, and deep GPs
- [Adding a framework](docs/adding-a-framework.md) — declarative framework files, runner contract, CI matrix generation, and refusal checks
- [Benchmark suite](docs/benchmarks.md) — accuracy, gradient, sparse-property, GP-LVM, deep, and timing benchmarks across tiers
- [R frameworks](docs/r-frameworks.md) — `kergp`, `DiceKriging`, `GauPro`, and INLA hyperparameter comparison notes
- [Julia frameworks](docs/julia-frameworks.md) — `AbstractGPs`/`KernelFunctions`, `GaussianProcesses.jl`, and GPy round-trip notes

## Type tags

Strip the `GPy.` prefix and lowercase:

| GPy `class` | Portable `type` |
|-------------|-----------------|
| `GPy.kern.RBF` | `kern.rbf` |
| `GPy.kern.White` | `kern.white` |
| `GPy.kern.Add` | `kern.add` |
| `GPy.likelihoods.Gaussian` | `likelihoods.gaussian` |
| `GPy.models.GPRegression` | `models.gp_regression` |

Writers emit portable tags. Readers may accept full `GPy.*` strings as aliases.

## Running checks locally

```bash
# Schema, registry, and negative fixtures (needs pyyaml, jsonschema)
python scripts/validate.py

# Framework declarations and expected refusal snapshot
python scripts/check_framework_files.py

# Runner process contract (crash isolation, refusal passthrough)
python scripts/check_runner_contract.py

# Compare a framework against the goldens (from its environment)
python scripts/compare.py gpflow

# Generate and run benchmarks
python scripts/benchmarks.py generate --out bench-data
python scripts/benchmarks.py run gpflow --data bench-data
```

## Using it from another project

`gp-scuderia` installs as a Python package that includes the goldens, reference profiles and benchmark definitions, so pinning a version pins the numbers you are compared with. It never installs a framework: install the one under test beside it. Releases are tagged `vX.Y.Z`, and [`CHANGELOG.md`](CHANGELOG.md) lists what each one changes.

```bash
pip install "gp-scuderia @ git+https://github.com/SheffieldML/gp-scuderia@v0.1.0"

gp-scuderia compare gpy --against gpy@1.16.0   # likelihoods, predictions, gradients, GPLVM bound and psi
gp-scuderia pins gpy@1.16.0                    # the install file that reference was made with
```

The goldens are small (5 to 8 points). To compare two versions of a framework at realistic sizes, generate the references with the old version and run the new one against them. Install `gp-scuderia` in both environments:

```bash
base/bin/gp-scuderia    benchmarks generate --out data --tier pr   # needs GPy, which writes the references
subject/bin/gp-scuderia benchmarks run gpy --data data
```

To compare their speed on the same data, use `pair` (after `v0.1.0`), described in [`docs/benchmarks.md`](docs/benchmarks.md#comparing-the-speed-of-two-versions).

The installed package covers frameworks with a Python runner. Octave, R and Julia runners need a checkout, as does regenerating references.

## Status

Schema **0.1** is live across 14 frameworks in GitHub Actions (`conformance.yml`, `benchmarks-scheduled.yml`, `deep.yml`). Additive optional fields remain on 0.1 until the schema is tagged stable; breaking removals or renames will bump `schema_version`. Active design work lives in `cip/`.

## License

BSD-3-Clause (aligned with SheffieldML GP toolboxes), unless noted otherwise when published to GitHub.
