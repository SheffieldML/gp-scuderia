# Security Policy

## Supported Versions

gp-scuderia has no tagged releases. Security fixes are applied to `main`,
which carries wire schema 0.1.

## Scope

gp-scuderia exists so that people can exchange Gaussian process models as
documents. Readers will therefore often open documents written by someone
else. Please report any way in which reading a document, or running the
conformance harness on one, can execute code, read or write files, or reach
the network beyond what the document format describes. For example:

- a reader that evaluates or imports a name taken from a document, instead of
  looking the `type` tag up in a fixed set of known tags;
- a loader or adapter that deserializes document content with an unsafe
  mechanism.

The harness also imports modules named by the operator (the `--entry`
argument of `python/gp_scuderia/run.py` and the `GPSCUDERIA_LOADER_HOST`
environment variable). Those values come from whoever runs the harness, not
from a document, so we treat them as trusted input.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue that describes a newly
discovered vulnerability.

Open a public issue titled "Security contact request" with no technical
details. A maintainer will reply and arrange a private channel for the
report. Include, once you have a private channel, a description, the affected
files or commit, and a minimal proof of concept if you have one.

We aim to acknowledge reports promptly, fix `main`, and credit reporters who
want credit.
