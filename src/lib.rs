//! PyO3 bindings for the `limen_torch` Python package.
//!
//! Native algorithms live in the upstream Limen-Neural crates; this crate only
//! exposes them to Python.

use axon_encoder::prelude::{
    EmbeddingEncoderConfig, EmbeddingRateEncoder as AxonEmbeddingRateEncoder,
};
use cortex_hybrid::snn::{
    AxonEncoder as CortexAxonEncoder, NeuromodNetwork as CortexNeuromodNetwork, SnnBackend,
    SnnDecoder, SnnEncoder, SnnStepOutput, SpikeCountDecoder,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Stateful four-channel-friendly ANN-to-SNN embedding rate encoder.
///
/// Each call advances `axon-encoder`'s membrane state by one tick. Use `reset`
/// before starting an independent sequence.
#[pyclass(module = "limen_torch._core")]
struct EmbeddingRateEncoder {
    inner: CortexAxonEncoder<AxonEmbeddingRateEncoder>,
    channels: usize,
}

#[pymethods]
impl EmbeddingRateEncoder {
    #[new]
    #[pyo3(signature = (channels, *, v_th = 0.4))]
    fn new(channels: usize, v_th: f32) -> PyResult<Self> {
        let encoder = AxonEmbeddingRateEncoder::try_new(channels, EmbeddingEncoderConfig { v_th })
            .map_err(value_error)?;
        Ok(Self {
            inner: CortexAxonEncoder::new(encoder),
            channels,
        })
    }

    #[getter]
    fn channels(&self) -> usize {
        self.channels
    }

    /// Encode one ANN signal into one stimulus tick.
    fn encode(&mut self, signal: Vec<f32>) -> PyResult<Vec<f32>> {
        self.inner
            .encode(&signal, self.channels)
            .map_err(value_error)
    }

    /// Clear the encoder's accumulated membrane state.
    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Seeded neuromod network with a learning-frozen evaluation path.
#[pyclass(module = "limen_torch._core")]
struct NeuromodNetwork {
    inner: CortexNeuromodNetwork,
}

#[pymethods]
impl NeuromodNetwork {
    #[new]
    #[pyo3(signature = (channels, *, izh_neurons = 1, seed = None))]
    fn new(channels: usize, izh_neurons: usize, seed: Option<u64>) -> PyResult<Self> {
        let network =
            CortexNeuromodNetwork::new(channels, izh_neurons, channels).map_err(value_error)?;
        Ok(Self {
            inner: match seed {
                Some(seed) => network.with_seed(seed),
                None => network,
            },
        })
    }

    #[getter]
    fn channels(&self) -> usize {
        self.inner.channels()
    }

    #[getter]
    fn global_step(&self) -> i64 {
        self.inner.network().global_step
    }

    #[getter]
    fn seed(&self) -> Option<u64> {
        self.inner.seed()
    }

    /// Restart the deterministic random stream from `seed`.
    fn set_seed(&mut self, seed: u64) {
        self.inner.set_seed(Some(seed));
    }

    /// Advance one tick without retaining plasticity-controlled updates.
    fn step_frozen(&mut self, stimulus: Vec<f32>) -> PyResult<Vec<usize>> {
        self.inner
            .step_frozen(&stimulus)
            .map(|output| output.spikes)
            .map_err(value_error)
    }

    /// Reset runtime state and rewind the seeded random stream.
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Return a value snapshot of every plasticity-controlled state field.
    fn learning_state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let network = self.inner.network();
        let weights: Vec<Vec<f32>> = network
            .neurons
            .iter()
            .map(|neuron| neuron.weights.clone())
            .collect();
        let thresholds: Vec<f32> = network
            .neurons
            .iter()
            .map(|neuron| neuron.threshold)
            .collect();
        let base_thresholds: Vec<f32> = network
            .neurons
            .iter()
            .map(|neuron| neuron.base_threshold)
            .collect();
        let decay_rates: Vec<f32> = network
            .neurons
            .iter()
            .map(|neuron| neuron.decay_rate)
            .collect();
        let eligibility_values: Vec<Vec<f32>> = network
            .neurons
            .iter()
            .map(|neuron| neuron.eligibility.iter().map(|trace| trace.value).collect())
            .collect();
        let eligibility_taus: Vec<Vec<f32>> = network
            .neurons
            .iter()
            .map(|neuron| neuron.eligibility.iter().map(|trace| trace.tau).collect())
            .collect();
        let stdp_config = vec![
            network.stdp_config.tau_eligibility,
            network.stdp_config.reward_lr,
            network.stdp_config.w_min,
            network.stdp_config.w_max,
        ];

        let state = PyDict::new(py);
        state.set_item("weights", weights)?;
        state.set_item("thresholds", thresholds)?;
        state.set_item("base_thresholds", base_thresholds)?;
        state.set_item("decay_rates", decay_rates)?;
        state.set_item("eligibility_values", eligibility_values)?;
        state.set_item("eligibility_taus", eligibility_taus)?;
        state.set_item("stdp_config", stdp_config)?;
        Ok(state.into_any().unbind())
    }
}

/// Decode one tick into per-channel spike counts.
#[pyfunction]
fn spike_count(spikes: Vec<usize>, channels: usize) -> PyResult<Vec<f32>> {
    SpikeCountDecoder
        .decode(&SnnStepOutput { spikes }, channels)
        .map_err(value_error)
}

/// Return the version of the installed `limen_torch` native extension.
///
/// With `detailed=True`, the string also reports the interpreter ABI and the
/// CPU-only build target.
#[pyfunction]
#[pyo3(signature = (detailed = false))]
fn version(detailed: bool) -> String {
    if detailed {
        format!(
            "limen_torch {} (CPython abi3 >= 3.10, CPU-only, {})",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::ARCH
        )
    } else {
        env!("CARGO_PKG_VERSION").to_string()
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EmbeddingRateEncoder>()?;
    m.add_class::<NeuromodNetwork>()?;
    m.add_function(wrap_pyfunction!(spike_count, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
