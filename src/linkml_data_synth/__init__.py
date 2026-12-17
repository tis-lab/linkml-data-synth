"""Aggregate-only profiles of LinkML-mapped data, and synthetic data drawn from them."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("linkml-data-synth")
except PackageNotFoundError:  # pragma: no cover - a source tree that was never installed; the tests run installed
    __version__ = "0.0.0"
