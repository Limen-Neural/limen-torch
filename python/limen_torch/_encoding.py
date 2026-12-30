"""PyTorch adapters for native axon-encoder preprocessing."""

from typing import TYPE_CHECKING

from ._core import encode_latency as _encode_latency_native

if TYPE_CHECKING:
    import torch


def encode_latency(
    input: "torch.Tensor",
    max_latency: int,
    input_range: tuple[float, float] = (0.0, 1.0),
) -> "torch.Tensor":
    """Encode a CPU ``[batch, channels]`` tensor as time-major spike trains.

    The returned float32 tensor has shape ``[max_latency + 1, batch, channels]``.
    Encoding is detached from autograd. See the README for range and copy semantics.
    """
    import torch

    if not isinstance(input, torch.Tensor):
        raise TypeError("input must be a torch.Tensor")
    if input.device.type != "cpu":
        raise ValueError("encode_latency supports CPU tensors only")
    if input.ndim != 2:
        raise ValueError(
            f"input must be 2-dimensional [batch, channels], got {input.ndim} dimensions"
        )

    # A contiguous float32 CPU tensor reaches NumPy without a copy. Other dtypes
    # and layouts are normalized here; Rust never mutates the input allocation.
    array = input.detach().to(dtype=torch.float32).contiguous().numpy()
    encoded = _encode_latency_native(array, max_latency, input_range)
    # The native result is freshly allocated; from_numpy only wraps that output.
    return torch.from_numpy(encoded)
