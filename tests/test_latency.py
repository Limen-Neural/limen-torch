"""Tests for the installed wheel's axon-encoder PyTorch binding."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

import limen_torch


def test_latency_matches_direct_rust_fixture_and_boundaries():
    inputs = torch.tensor(
        [[0.0, 0.25, 0.5, 1.0], [-1.0, 0.0, 1.0, 2.0]],
        dtype=torch.float32,
    )

    actual = limen_torch.encode_latency(inputs, max_latency=4)

    expected = torch.zeros((5, 2, 4), dtype=torch.float32)
    for batch_index, ticks in enumerate([[4, 3, 2, 0], [4, 4, 0, 0]]):
        for channel, tick in enumerate(ticks):
            expected[tick, batch_index, channel] = 1.0
    assert torch.equal(actual, expected)
    assert actual.shape == (5, 2, 4)
    assert actual.dtype == torch.float32
    assert actual.device.type == "cpu"


def test_latency_zero_window_nan_and_infinities_follow_upstream():
    inputs = torch.tensor([[0.0, 0.5, 1.0]])
    instant = limen_torch.encode_latency(inputs, max_latency=0)
    assert instant.shape == (1, 1, 3)
    assert torch.equal(instant, torch.ones_like(instant))

    nonfinite = torch.tensor([[float("nan"), float("-inf"), float("inf")]])
    encoded = limen_torch.encode_latency(nonfinite, max_latency=3)
    assert encoded[3, 0, 0] == 1.0
    assert encoded[3, 0, 1] == 1.0
    assert encoded[0, 0, 2] == 1.0
    assert encoded.sum() == 3.0


def test_latency_rejects_invalid_shapes_and_configuration():
    with pytest.raises(ValueError, match="2-dimensional"):
        limen_torch.encode_latency(torch.zeros(3), max_latency=4)
    with pytest.raises(ValueError, match="2-dimensional"):
        limen_torch.encode_latency(torch.zeros(1, 2, 3), max_latency=4)
    with pytest.raises(ValueError, match="range"):
        limen_torch.encode_latency(torch.zeros(1, 2), 4, input_range=(1.0, 1.0))
    with pytest.raises(OverflowError):
        limen_torch.encode_latency(torch.zeros(1, 2), -1)
    with pytest.raises(ValueError, match="CPU tensors only"):
        limen_torch.encode_latency(torch.zeros(1, 2, device="meta"), 4)
    with pytest.raises(TypeError, match="torch.Tensor"):
        limen_torch.encode_latency([[0.0, 1.0]], 4)


def test_latency_normalizes_layout_and_stops_at_autograd_boundary():
    source = torch.tensor(
        [[0.0, 99.0, 0.5, 99.0, 1.0, 99.0]],
        dtype=torch.float64,
        requires_grad=True,
    )[:, ::2]

    encoded = limen_torch.encode_latency(source, max_latency=2)

    assert encoded.shape == (3, 1, 3)
    assert encoded[2, 0, 0] == 1.0
    assert encoded[1, 0, 1] == 1.0
    assert encoded[0, 0, 2] == 1.0
    assert encoded.dtype == torch.float32
    assert not encoded.requires_grad
    assert encoded.grad_fn is None
    assert encoded.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
