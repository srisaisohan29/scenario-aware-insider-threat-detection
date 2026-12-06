
from __future__ import annotations

import numpy as np

from preprocessor import MAX_LEN


THRESHOLDS: dict[str, float] = {
    "privilege_abuse": 0.85,
    "identity_theft":  0.70,
    "data_leakage":    0.59,
}
_DEFAULT_THRESHOLD = 0.50

CALIBRATION_TEMP: float = 1.2
CALIBRATION_SHIFT: float = 7.0



def _split_inputs(arr: np.ndarray) -> list[np.ndarray]:
    """
    Split a (MAX_LEN, 8) float array into the two model inputs:
      X_codes  = col 0            → int32  (1, MAX_LEN)
      X_meta   = cols 1-7         → float32 (1, MAX_LEN, 7)

    Must match training:
        X_tr_codes = X_tr[:, :, 0].astype('int32')
        X_tr_meta  = X_tr[:, :, 1:].astype('float32')
    """
    codes = arr[:, 0].astype("int32").reshape(1, MAX_LEN)
    meta  = arr[:, 1:].astype("float32").reshape(1, MAX_LEN, 7)
    return [codes, meta]


def _split_inputs_batch(arrays: list[np.ndarray]) -> list[np.ndarray]:
    n     = len(arrays)
    codes = np.zeros((n, MAX_LEN),    dtype=np.int32)
    meta  = np.zeros((n, MAX_LEN, 7), dtype=np.float32)
    for i, arr in enumerate(arrays):
        codes[i] = arr[:, 0].astype(np.int32)
        meta[i]  = arr[:, 1:].astype(np.float32)
    return [codes, meta]


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))





def predict_user(user_array: np.ndarray, model, model_name: str = "") -> dict:
    """Run inference on one (MAX_LEN, 8) array."""
    inputs = _split_inputs(user_array)
    raw    = model.predict(inputs, verbose=0)
    logit  = float(raw[0][0])  

    if model_name == "privilege_abuse":
        epsilon = 1e-7

        p_raw = _sigmoid(logit) 
        safe_p = np.clip(p_raw, epsilon, 1 - epsilon)
        raw_logit = np.log(safe_p / (1 - safe_p))

        calibrated_logit = (raw_logit - CALIBRATION_SHIFT) / CALIBRATION_TEMP
        prob = _sigmoid(calibrated_logit)
    else:
        prob = _sigmoid(logit)

    threshold = THRESHOLDS.get(model_name, _DEFAULT_THRESHOLD)
    return {
        "probability": round(prob, 4),
        "label":       "MALICIOUS" if prob >= threshold else "NORMAL",
        "threshold":   threshold,
    }



def predict_user_multi(arrays: list[np.ndarray], model, model_name: str = "") -> dict:
    threshold = THRESHOLDS.get(model_name, _DEFAULT_THRESHOLD)
    if not arrays:
        return {"probability": 0.0, "label": "NORMAL", "threshold": threshold, "n_sequences": 0}

    inputs      = _split_inputs_batch(arrays)
    raw         = model.predict(inputs, verbose=0)
    logits      = raw.flatten().astype(np.float64)
    probs       = 1.0 / (1.0 + np.exp(-logits))
    max_prob    = float(np.max(probs))
    return {
        "probability": round(max_prob, 4),
        "label":       "MALICIOUS" if max_prob >= threshold else "NORMAL",
        "threshold":   threshold,
        "n_sequences": len(arrays),
    }



def run_all_models(user_array: np.ndarray, models: dict) -> dict:
    results: dict = {}
    for name, model in models.items():
        try:
            results[name] = predict_user(user_array, model, model_name=name)
        except Exception as exc:
            results[name] = {"error": str(exc)}
    return results
