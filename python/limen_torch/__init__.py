"""PyTorch integration for the Limen-Neural Rust crates."""

from ._core import EmbeddingRateEncoder, NeuromodNetwork, spike_count, version

__version__ = version()

__all__ = [
    "EmbeddingRateEncoder",
    "NeuromodNetwork",
    "__version__",
    "spike_count",
    "version",
]
