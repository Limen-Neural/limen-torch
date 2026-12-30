"""Smoke tests for the installed `limen_torch` wheel.

These tests must run against a wheel installed into a fresh environment, not
against the repository's `python/` source directory.
"""

import os
import pathlib
import sys

import pytest

import limen_torch


@pytest.mark.skipif(
    os.environ.get("LIMEN_TORCH_WHEEL_SMOKE") != "1",
    reason="set LIMEN_TORCH_WHEEL_SMOKE=1 to assert the wheel, not the source tree, is imported",
)
def test_import_comes_from_installed_wheel():
    package_dir = pathlib.Path(limen_torch.__file__).resolve().parent
    assert package_dir.is_relative_to(pathlib.Path(sys.prefix).resolve()), package_dir


def test_native_version_function():
    assert isinstance(limen_torch.__version__, str)
    assert limen_torch.version() == limen_torch.__version__
    detailed = limen_torch.version(detailed=True)
    assert limen_torch.__version__ in detailed
    assert "CPU-only" in detailed


def test_native_function_rejects_malformed_argument():
    with pytest.raises(TypeError):
        limen_torch.version(detailed="not-a-bool")
    with pytest.raises(TypeError):
        limen_torch.version("unexpected")
