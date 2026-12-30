//! OpenSmell native bindings — PyO3 wrapper over opensmell-rs core.
//!
//! Exposed as `opensmell.native`. Existing pure-Python API is untouched.
//! This adds deterministic Rust implementations behind a single
//! `import opensmell.native as native`.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use opensmell_rs::{
    normalize_channel, normalize_reading, NormalizationParams, ReproducibilityManifest,
};

fn to_py_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Normalize readings to [0,1] with clipping flags.
#[pyfunction(name = "normalize_reading")]
fn py_normalize_reading(
    py: Python,
    reading: Vec<f64>,
    adc_max: Option<f64>,
    scale_max: Option<f64>,
    floor: Option<f64>,
) -> PyResult<PyObject> {
    let params = NormalizationParams {
        adc_max,
        scale_max,
        floor,
    };
    let (normalized, clipped) = normalize_channel(&reading, &params).map_err(to_py_err)?;

    let dict = PyDict::new(py);
    dict.set_item("normalized", normalized)?;
    dict.set_item("clipped", clipped)?;

    Ok(dict.to_object(py))
}

/// Feature count for a channel count: 28*c + c*(c-1)/2 + 4.
#[pyfunction(name = "feature_count")]
fn py_feature_count(n_channels: usize) -> usize {
    28 * n_channels + (n_channels * (n_channels - 1)) / 2 + 4
}

/// Build a reproducibility manifest.
#[pyfunction(name = "manifest")]
fn py_manifest(py: Python, device_id: Option<String>, session_id: Option<String>) -> PyObject {
    let mut m = ReproducibilityManifest::new();
    if let Some(d) = device_id {
        m = m.with_device(&d);
    }
    if let Some(s) = session_id {
        m = m.with_session(&s);
    }

    let dict = PyDict::new(py);
    dict.set_item("device_id", m.device_id).unwrap();
    dict.set_item("session_id", m.session_id).unwrap();
    dict.set_item("firmware_version", m.firmware_version).unwrap();
    dict.set_item("calibration_state", m.calibration_state).unwrap();
    dict.set_item("environment", m.environment).unwrap();
    dict.set_item("software_version", &m.software_version).unwrap();
    dict.set_item("feature_version", m.feature_version).unwrap();
    dict.set_item("model_version", m.model_version).unwrap();
    dict.set_item("input_hash", m.input_hash).unwrap();
    dict.set_item("output_hash", m.output_hash).unwrap();
    dict.set_item("timestamp_ms", m.timestamp_ms).unwrap();
    dict.set_item("unknown_fields", m.unknown_fields).unwrap();

    dict.to_object(py)
}

/// Fit power law rr = a * C^b (simple port).
#[pyfunction(name = "fit_power_law")]
fn py_fit_power_law(
    py: Python,
    rr: Vec<f64>,
    concentrations: Vec<f64>,
) -> PyResult<PyObject> {
    if rr.len() != concentrations.len() || rr.len() < 2 {
        return Err(PyValueError::new_err(
            "need at least 2 matching rr/concentration pairs",
        ));
    }
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_xy = 0.0_f64;
    let n = rr.len() as f64;

    for (&r, &c) in rr.iter().zip(concentrations.iter()) {
        if r <= 0.0 || c <= 0.0 {
            continue;
        }
        let x = c.ln();
        let y = r.ln();
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }

    let denom = n * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-12 {
        return Err(PyValueError::new_err(
            "concentrations have zero variance",
        ));
    }

    let b = (n * sum_xy - sum_x * sum_y) / denom;
    let log_a = (sum_y - b * sum_x) / n;
    let a = log_a.exp();

    let dict = PyDict::new(py);
    dict.set_item("a", a)?;
    dict.set_item("b", b)?;
    Ok(dict.to_object(py))
}

/// Invert concentration from rr: C = (rr / a)^(1/b).
#[pyfunction(name = "invert_concentration")]
fn py_invert_concentration(rr: f64, a: f64, b: f64) -> f64 {
    if a <= 0.0 || b.abs() < 1e-9 || rr <= 0.0 {
        return 0.0;
    }
    (rr / a).powf(1.0 / b)
}

/// Quick calibration from a single reference point (b = -0.5 nominal MOX).
#[pyfunction(name = "calibrate_quick")]
fn py_calibrate_quick(
    py: Python,
    rr_at_reference: f64,
    reference_ppm: f64,
) -> PyResult<PyObject> {
    if rr_at_reference <= 0.0 || reference_ppm <= 0.0 {
        return Err(PyValueError::new_err(
            "reference values must be positive",
        ));
    }
    let b = -0.5;
    let a = rr_at_reference / reference_ppm.powf(b);

    let dict = PyDict::new(py);
    dict.set_item("a", a)?;
    dict.set_item("b", b)?;
    Ok(dict.to_object(py))
}

/// Python module definition.
#[pymodule]
fn opensmell_native(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_normalize_reading, m)?)?;
    m.add_function(wrap_pyfunction!(py_feature_count, m)?)?;
    m.add_function(wrap_pyfunction!(py_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(py_fit_power_law, m)?)?;
    m.add_function(wrap_pyfunction!(py_invert_concentration, m)?)?;
    m.add_function(wrap_pyfunction!(py_calibrate_quick, m)?)?;
    Ok(())
}
