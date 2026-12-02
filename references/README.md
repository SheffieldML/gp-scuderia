# Reference profiles (CIP-000E)

Each YAML file (except `default.yaml`) declares one named numerical reference
distribution. Profile ids use `<framework>@<version>` or `independent@<method>`.

| File | Profile id | Role |
|---|---|---|
| `gpy-1.13.2.yaml` | `gpy@1.13.2` | previous (current goldens) |
| `gpy-1.16.0.yaml` | `gpy@1.16.0` | active (once GPy 1.16.0 ships) |
| `gpflow-2.11.2.yaml` | `gpflow@2.11.2` | active (variational goldens) |
| `independent-quadrature.yaml` | `independent@quadrature` | INLA dense quadrature |
| `independent-linear-basis.yaml` | `independent@linear_basis` | CIP-0009 exact algebra |
| `independent-deep-frozen-eps.yaml` | `independent@deep_frozen_eps` | frozen-noise deep GP |
| `default.yaml` | `default` | ordered `--against` defaults |

`scripts/check_reference_profiles.py` enforces the retirement rule and that every
golden resolves through `default.yaml` to a non-retired profile.
