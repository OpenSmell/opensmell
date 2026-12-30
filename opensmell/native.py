"""Native Rust bindings for OpenSmell core.

Exposes deterministic Rust implementations from opensmell-rs:
- normalize_reading: per-channel [0,1] normalization with clipping flags
- feature_count: 28*c + c*(c-1)/2 + 4
- manifest: reproducibility manifest
- fit_power_law / invert_concentration / calibrate_quick: power-law calibration

Existing pure-Python API is untouched. Use `import opensmell.native as native`.
"""

from opensmell_native import *  # noqa: F401, F403

__all__ = [
    "normalize_reading",
    "feature_count",
    "manifest",
    "fit_power_law",
    "invert_concentration",
    "calibrate_quick",
]
