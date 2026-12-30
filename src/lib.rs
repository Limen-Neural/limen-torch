//! PyO3 bindings for the `limen_torch` Python package.
//!
//! Native algorithms live in the upstream Limen-Neural crates; this crate only
//! exposes them to Python.

use pyo3::prelude::*;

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
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
