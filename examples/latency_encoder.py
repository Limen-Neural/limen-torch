"""Run after installing the wheel, PyTorch, and NumPy.

The dense output is the float32 ``[time, batch, neurons]`` input contract for
LIM-1673's batched neuromod LIF binding. No Python encoding logic lives here.
"""

import torch

from limen_torch import encode_latency

inputs = torch.tensor(
    [[0.0, 0.25, 0.5, 1.0], [1.0, 0.75, 0.5, 0.0]],
    dtype=torch.float32,
)
spikes = encode_latency(inputs, max_latency=4, input_range=(0.0, 1.0))

assert spikes.shape == (5, 2, 4)
assert spikes.dtype == torch.float32
assert not spikes.requires_grad
print(f"LIF-ready spikes: shape={tuple(spikes.shape)}, dtype={spikes.dtype}")
print(f"spike counts per batch/channel:\n{spikes.sum(dim=0)}")

# LIM-1673 consumes this tensor directly once its batched LIF API is available:
# spikes_out, membrane = lif_forward(spikes, initial_state=...)
