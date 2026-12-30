//! PyO3 bindings for the `limen_torch` Python package.
//!
//! Native algorithms live in the upstream Limen-Neural crates; this crate only
//! exposes them to Python.

use axon_encoder::{Encoder, encoders::LatencyEncoder};
use numpy::ndarray::{Array3, ArrayView2};
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const MAX_CHANNELS: usize = u16::MAX as usize + 1;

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

fn encode_latency_batch(
    input: ArrayView2<'_, f32>,
    max_latency: u64,
    input_range: (f32, f32),
) -> Result<Array3<f32>, String> {
    let shape = input.shape();
    let (batch_size, channels) = (shape[0], shape[1]);
    if channels > MAX_CHANNELS {
        return Err(format!(
            "input has {channels} channels; axon-encoder supports at most {MAX_CHANNELS}"
        ));
    }

    // Construct first so invalid ranges and unrepresentable windows fail before
    // allocating the dense output.
    let mut encoder =
        LatencyEncoder::try_new(max_latency, input_range).map_err(|error| error.to_string())?;
    let max_latency = usize::try_from(max_latency)
        .map_err(|_| "max_latency does not fit this platform".to_string())?;
    if max_latency > isize::MAX as usize {
        return Err("max_latency is too large for a dense output".to_string());
    }
    let ticks = max_latency
        .checked_add(1)
        .ok_or_else(|| "max_latency is too large for a dense output".to_string())?;
    ticks
        .checked_mul(batch_size)
        .and_then(|size| size.checked_mul(channels))
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| "encoded output is too large".to_string())?;

    let mut dense = Array3::zeros((ticks, batch_size, channels));
    for (batch_index, row) in input.outer_iter().enumerate() {
        let encoded = match row.as_slice() {
            Some(values) => encoder.encode(values),
            None => encoder.encode(&row.to_vec()),
        };
        for spike in encoded.spikes {
            let tick = usize::try_from(spike.timestamp.ticks())
                .map_err(|_| "spike timestamp does not fit this platform".to_string())?;
            dense[[tick, batch_index, usize::from(spike.channel)]] = 1.0;
        }
    }
    Ok(dense)
}

/// Encode a two-dimensional float32 NumPy array with axon-encoder's deterministic
/// latency encoder. The public Python wrapper handles PyTorch conversion.
#[pyfunction]
#[pyo3(signature = (input, max_latency, input_range = (0.0, 1.0)))]
fn encode_latency<'py>(
    py: Python<'py>,
    input: PyReadonlyArray2<'py, f32>,
    max_latency: u64,
    input_range: (f32, f32),
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let encoded = encode_latency_batch(input.as_array(), max_latency, input_range)
        .map_err(PyValueError::new_err)?;
    Ok(encoded.into_pyarray(py))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(encode_latency, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::array;

    #[test]
    fn latency_batch_matches_direct_rust_output_and_boundaries() {
        let input = array![[0.0, 0.25, 0.5, 1.0], [-1.0, 0.0, 1.0, 2.0]];
        let actual = encode_latency_batch(input.view(), 4, (0.0, 1.0)).unwrap();
        let expected_ticks = [[4, 3, 2, 0], [4, 4, 0, 0]];

        let mut expected = Array3::zeros((5, 2, 4));
        for (batch_index, row) in input.outer_iter().enumerate() {
            let mut direct = LatencyEncoder::try_new(4, (0.0, 1.0)).unwrap();
            let direct_output = direct.encode(row.as_slice().unwrap());
            assert_eq!(direct_output.spikes.len(), 4);
            for spike in direct_output.spikes {
                let channel = usize::from(spike.channel);
                let tick = spike.timestamp.ticks() as usize;
                assert_eq!(tick, expected_ticks[batch_index][channel]);
                expected[[tick, batch_index, channel]] = 1.0;
            }
        }

        assert_eq!(actual, expected);
        assert_eq!(actual.sum(), 8.0);
        assert_eq!(actual[[4, 0, 0]], 1.0, "zero input fires last");
        assert_eq!(actual[[0, 0, 3]], 1.0, "maximum input fires first");
        assert_eq!(actual[[4, 1, 0]], 1.0, "below-range input clamps low");
        assert_eq!(actual[[0, 1, 3]], 1.0, "above-range input clamps high");
    }

    #[test]
    fn latency_supports_empty_batches_and_zero_tick_windows() {
        let empty = ArrayView2::from_shape((0, 3), &[]).unwrap();
        assert_eq!(
            encode_latency_batch(empty, 4, (0.0, 1.0)).unwrap().shape(),
            &[5, 0, 3]
        );

        let input = array![[0.0, 0.5, 1.0]];
        let actual = encode_latency_batch(input.view(), 0, (0.0, 1.0)).unwrap();
        assert_eq!(actual.shape(), &[1, 1, 3]);
        assert_eq!(actual.sum(), 3.0);
    }

    #[test]
    fn latency_rejects_invalid_configuration() {
        let input = array![[0.0]];
        assert!(encode_latency_batch(input.view(), 4, (1.0, 1.0)).is_err());
        assert!(encode_latency_batch(input.view(), u64::MAX, (0.0, 1.0)).is_err());
        let too_many_channels = vec![0.0; MAX_CHANNELS + 1];
        let input = ArrayView2::from_shape((1, MAX_CHANNELS + 1), &too_many_channels).unwrap();
        assert!(encode_latency_batch(input, 4, (0.0, 1.0)).is_err());
    }
}
