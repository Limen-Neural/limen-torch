"""Python replay of hybrid-fusion's pinned Rust ANN-SNN-ANN fixture."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from limen_torch import EmbeddingRateEncoder, NeuromodNetwork, spike_count

CHANNELS = 4
TICKS = 5
SEED = 0x2208_5EED
TOKEN_IDS = (1, 3, 0)
FLOAT_TOLERANCE = {"rel": 1e-6, "abs": 1e-6}
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "ann_snn_ann_round_trip.json"
GOLDEN = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

TOKEN_TABLE = (
    (0.10, 0.20, 0.30, 0.40),
    (0.50, 0.15, 0.25, 0.35),
    (0.05, 0.45, 0.20, 0.10),
    (0.30, 0.30, 0.55, 0.20),
)
POSITION_TABLE = (
    (0.01, 0.02, 0.00, 0.03),
    (0.04, 0.00, 0.02, 0.01),
    (0.00, 0.03, 0.01, 0.02),
    (0.02, 0.01, 0.00, 0.04),
)
READOUT_WEIGHT = (
    (0.25, -0.50),
    (0.50, 0.75),
    (-0.25, 1.00),
    (0.80, -0.40),
)


def f32(value: float) -> float:
    """Round an operation to the Rust fixture's float32 precision."""

    return struct.unpack("=f", struct.pack("=f", value))[0]


def make_encoder() -> EmbeddingRateEncoder:
    return EmbeddingRateEncoder(CHANNELS, v_th=0.4)


def make_network() -> NeuromodNetwork:
    return NeuromodNetwork(CHANNELS, izh_neurons=1, seed=SEED)


def ann_signal() -> tuple[list[list[float]], list[float]]:
    hidden = [
        [f32(TOKEN_TABLE[token][col] + POSITION_TABLE[row][col]) for col in range(CHANNELS)]
        for row, token in enumerate(TOKEN_IDS)
    ]
    signal = []
    for col in range(CHANNELS):
        total = 0.0
        for row in range(len(TOKEN_IDS)):
            total = f32(total + hidden[row][col])
        signal.append(f32(total / len(TOKEN_IDS)))
    return hidden, signal


def ann_readout(readout: list[float]) -> list[float]:
    output = []
    for col in range(2):
        total = 0.0
        for channel in range(CHANNELS):
            product = f32(readout[channel] * READOUT_WEIGHT[channel][col])
            total = f32(total + product)
        output.append(total)
    return output


def run_round_trip(
    encoder: EmbeddingRateEncoder, network: NeuromodNetwork
) -> dict[str, object]:
    hidden, signal = ann_signal()
    stimuli = []
    spike_trace = []
    readout = [0.0] * CHANNELS

    for _tick in range(TICKS):
        stimulus = encoder.encode(signal)
        spikes = network.step_frozen(stimulus)
        decoded = spike_count(spikes, CHANNELS)
        readout = [f32(total + value) for total, value in zip(readout, decoded, strict=True)]
        stimuli.append(stimulus)
        spike_trace.append(spikes)

    return {
        "input_shape": [len(hidden), len(hidden[0])],
        "ann_signal": signal,
        "encoded_stimuli": stimuli,
        "spike_trace": spike_trace,
        "snn_readout": readout,
        "output_shape": [1, 2],
        "ann_output": ann_readout(readout),
    }


def assert_matches_golden(actual: dict[str, object]) -> None:
    assert actual["input_shape"] == GOLDEN["input_shape"]
    assert actual["ann_signal"] == pytest.approx(GOLDEN["ann_signal"], **FLOAT_TOLERANCE)

    stimuli = actual["encoded_stimuli"]
    spike_trace = actual["spike_trace"]
    assert isinstance(stimuli, list) and len(stimuli) == TICKS
    assert isinstance(spike_trace, list) and len(spike_trace) == TICKS
    for tick in range(TICKS):
        assert stimuli[tick] == pytest.approx(
            GOLDEN["encoded_stimuli"][tick], **FLOAT_TOLERANCE
        ), f"first divergent tick {tick}: encoded stimulus"
        assert spike_trace[tick] == GOLDEN["spike_trace"][tick], (
            f"first divergent tick {tick}: spike indices"
        )

    assert actual["snn_readout"] == pytest.approx(GOLDEN["snn_readout"], **FLOAT_TOLERANCE)
    assert actual["output_shape"] == GOLDEN["output_shape"]
    assert actual["ann_output"] == pytest.approx(GOLDEN["ann_output"], **FLOAT_TOLERANCE)


def test_ann_snn_ann_round_trip_matches_rust_fixture_without_learning():
    encoder = make_encoder()
    network = make_network()
    learning_before = network.learning_state()

    actual = run_round_trip(encoder, network)

    assert_matches_golden(actual)
    assert network.global_step == TICKS
    assert network.learning_state() == learning_before


def test_reset_and_reseed_reproduce_the_same_frozen_round_trip():
    encoder = make_encoder()
    network = make_network()
    learning_before = network.learning_state()
    first = run_round_trip(encoder, network)

    encoder.reset()
    network.reset()
    network.set_seed(SEED)
    assert network.global_step == 0
    assert network.seed == SEED
    replayed = run_round_trip(encoder, network)

    assert_matches_golden(replayed)
    assert replayed == first
    assert network.learning_state() == learning_before
