# ITDSTS Model Files

Place the following three Keras model files in this directory before starting the backend:

- `best_data_leakage.keras`
- `best_identity_theft.keras`
- `best_privilege_abuse.keras`

The backend will start in **degraded mode** if any file is missing,
and prediction endpoints will return HTTP 503 until all models are loaded.
