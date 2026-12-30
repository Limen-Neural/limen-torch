# limen-torch

PyTorch integration for Limen-Neural Rust crates, with reproducible spiking neural network training and hybrid ANN/SNN experiments.

`limen_torch` is a mixed Rust/Python package built with [PyO3](https://pyo3.rs) and [maturin](https://www.maturin.rs/). Bindings live in this repository so the upstream crates (`neuromod`, `axon-encoder`, ...) stay usable without Python. The wheel is CPU-only: no CUDA toolkit or runtime is required to build, install, or import it.

## Supported versions

| Component | Version |
| --- | --- |
| CPython | 3.10-3.15, GIL-enabled (`abi3-py310` stable-ABI wheel: one `cp310-abi3` wheel covers all; free-threaded 3.14t/3.15t builds need a separate wheel and are not covered) |
| Rust | 1.99.0+ (edition 2024); dev and CI toolchain pinned to 1.101.0 in `rust-toolchain.toml` |
| PyO3 | `=0.30.1` |
| maturin | `1.17.3` (pinned in the `pyproject.toml` build-system requirement and in CI) |
| CUDA | not required (CPU-only wheel) |

## Rust dependency pins

- `pyo3 = "=0.30.1"` with `features = ["abi3-py310"]`, `numpy = "=0.30.0"`, and `axon-encoder = "=0.6.0"` in `Cargo.toml`.
- The `extension-module` Cargo feature is opt-in: plain Cargo defaults omit it, while maturin builds and `maturin develop` (`[tool.maturin] features = ["extension-module"]`) and the CI Clippy command enable it. It leaves libpython unlinked so the wheel resolves Python symbols from the host interpreter.
- All transitive Rust crates are locked in `Cargo.lock`. CI and the commands below use `--locked`, so a dependency bump requires updating `Cargo.lock`.

## Build a release wheel

Requirements: Rust 1.101.0 (`rust-toolchain.toml` selects it) and Python 3.10+.

```bash
python -m pip install "maturin==1.17.3"
maturin build --release --locked --out dist
```

This produces a wheel such as `dist/limen_torch-0.1.0-cp310-abi3-manylinux_2_34_x86_64.whl`. The platform tag depends on the build host; the `cp310-abi3` ABI tag covers CPython 3.10-3.15.

## Install and test in a fresh environment outside the source tree

```bash
set -euo pipefail
workdir="$(mktemp -d)"
venv="$workdir/limen-torch-venv"
python -m venv "$venv"
"$venv/bin/python" -m pip install dist/limen_torch-*.whl pytest

smoke="$workdir/smoke"
mkdir -p "$smoke"
cp -R tests "$smoke/tests"
(cd "$smoke" && LIMEN_TORCH_WHEEL_SMOKE=1 "$venv/bin/python" -m pytest -q tests)
```

`tests/test_wheel.py` checks that `limen_torch` is imported from the venv's site-packages (not the checkout; enabled by `LIMEN_TORCH_WHEEL_SMOKE=1`), that the native `version()` function is callable, and that a malformed argument raises `TypeError`.

## Import and call the native function

```bash
set -euo pipefail
workdir="$(mktemp -d)"
venv="$workdir/limen-torch-venv"
python -m venv "$venv"
"$venv/bin/python" -m pip install dist/limen_torch-*.whl

"$venv/bin/python" -c 'import limen_torch; print(limen_torch.__version__); print(limen_torch.version(detailed=True))'
# 0.1.0
# limen_torch 0.1.0 (CPython abi3 >= 3.10, CPU-only, x86_64)

# A malformed argument raises a Python exception.
"$venv/bin/python" - <<'PY'
import limen_torch

try:
    limen_torch.version(detailed="not-a-bool")
except TypeError as exc:
    print(f"TypeError: {exc}")
PY
# TypeError: 'str' object is not an instance of 'bool'
```

## Latency encoding for PyTorch

Install the wheel with its optional PyTorch dependencies (or install `torch>=2.0` and `numpy>=1.24` separately):

```bash
wheel=(dist/limen_torch-*.whl)
python -m pip install "${wheel}[torch]"
```

`encode_latency` exposes `axon-encoder` 0.6.0's deterministic `LatencyEncoder`; no spike-generation logic is reimplemented in Python. It accepts a two-dimensional CPU tensor with shape `[batch, channels]` and returns float32 spikes with shape `[max_latency + 1, batch, channels]`, the time-major layout used by the batched LIF binding in LIM-1673. Each channel emits exactly one spike per presentation.

```python
import torch
from limen_torch import encode_latency

inputs = torch.tensor([[0.0, 0.25, 0.5, 1.0]])
spikes = encode_latency(inputs, max_latency=4, input_range=(0.0, 1.0))
assert spikes.shape == (4 + 1, 1, 4)
```

Input values are clamped to `input_range`. The lower bound fires at tick `max_latency`, the upper bound at tick `0`, and intermediate values are rounded to the nearest tick. Zero input therefore fires at the last tick rather than producing an all-zero trace. NaN also maps to the last tick; negative and positive infinity clamp to the lower and upper bounds. `max_latency=0` produces one tick with every channel spiking. No random seed is needed because this encoder is deterministic and stateless.

The input must be a CPU tensor and have exactly two dimensions; invalid shapes, ranges, devices, and channel counts above 65,536 raise Python exceptions. Input is detached from autograd and converted to contiguous float32: contiguous float32 CPU input reaches NumPy without a copy, while other dtypes or layouts are copied during normalization. The output is freshly allocated in Rust and wrapped with `torch.from_numpy`; it does not alias the input, does not require gradients, and has no autograd history.

Run `python examples/latency_encoder.py` from an installed wheel to produce and validate the LIF-ready tensor. LIM-1673 supplies the downstream LIF call separately.

## Development from the source tree

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install "maturin==1.17.3" pytest
maturin develop --release --locked
pytest -q tests

cargo fmt --all -- --check
cargo clippy --locked --all-targets --features extension-module -- -D warnings
```

## Continuous integration

`.github/workflows/ci.yml` runs on pushes and pull requests:

- **Rust lint**: `cargo fmt --check` and `cargo clippy -D warnings` on the pinned toolchain.
- **Release wheel build**: builds one release wheel with `--locked` and checks it has the expected `cp310-abi3` name before uploading it as a workflow artifact.
- **Wheel smoke** (Python 3.10 and 3.15): downloads that same wheel artifact, installs it into a fresh venv under `$RUNNER_TEMP` outside the checkout, copies `tests/` to another temp directory, and runs the smoke tests there with no CUDA and no PyTorch installed.
- **Encoder smoke** (Python 3.10): installs the same wheel with CPU PyTorch and NumPy, runs the direct-Rust fixture comparisons and PyTorch boundary tests, and executes the LIF-ready example outside the checkout.

## Package publication

Publication is manual. No workflow publishes to PyPI or crates.io. Build and verify the wheel as above, then upload it from a maintainer machine:

```bash
python -m pip install twine
twine upload dist/limen_torch-0.1.0-*.whl
```

Do not commit publishing credentials or add an automated publish job without an explicit decision to change this policy.
