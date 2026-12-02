"""Self-contained wire loaders (CIP-000D).

A loader maps a wire document to a framework's native model (and optionally
back). It imports only the standard library, numpy, and the framework it wraps.
Conventions such as jitters reach `from_wire` only through an optional
`inference` mapping of factories; never through module state.
"""


class Refused(NotImplementedError):
    """The wire document describes something this loader cannot realise exactly.

    `refusal` holds the reason string. Harnesses treat any exception with a
    `refusal` attribute as a refusal, so a host package can define its own
    subclass without depending on gp_scuderia.
    """

    def __init__(self, reason):
        super().__init__(reason)
        self.refusal = reason


class WireExportError(ValueError):
    """The native model cannot be described exactly by the wire format."""
