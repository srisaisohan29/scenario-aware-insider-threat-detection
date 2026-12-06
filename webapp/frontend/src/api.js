/**
 * api.js — All HTTP calls to the ITDSTS backend.
 *
 * This application is a strict Batch CSV Log Analysis Engine.
 * All live/session/single-event API calls have been removed.
 */

const BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/**
 * fetch() wrapper with an AbortController timeout.
 * Large CSV uploads can take several minutes on slow machines.
 * @param {string} url
 * @param {RequestInit} opts
 * @param {number} timeoutMs  default = 10 minutes
 */
async function fetchWithTimeout(url, opts = {}, timeoutMs = 10 * 60 * 1000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...opts, signal: controller.signal });
    return res;
  } catch (err) {
    if (err.name === 'AbortError') {
      throw new Error(
        'Request timed out after 10 minutes. The dataset may be too large — '
        + 'try uploading a smaller sample, or check the backend logs.'
      );
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

// ---------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------
export async function fetchHealth() {
  const res = await fetch(`${BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

// ---------------------------------------------------------------------------
// Batch CSV prediction
// ---------------------------------------------------------------------------
export async function predictFromCSVs(files) {
  const form = new FormData();
  if (files.logon)  form.append('logon_file',  files.logon);
  if (files.device) form.append('device_file', files.device);
  if (files.file)   form.append('file_file',   files.file);
  if (files.http)   form.append('http_file',   files.http);
  if (files.email)  form.append('email_file',  files.email);

  const res = await fetchWithTimeout(`${BASE}/predict/csv`, { method: 'POST', body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Prediction failed');
  }
  return res.json();
}

export async function predictFromCSVsSingle(files, modelName) {
  const form = new FormData();
  if (files.logon)  form.append('logon_file',  files.logon);
  if (files.device) form.append('device_file', files.device);
  if (files.file)   form.append('file_file',   files.file);
  if (files.http)   form.append('http_file',   files.http);
  if (files.email)  form.append('email_file',  files.email);
  form.append('model_name', modelName);

  const res = await fetchWithTimeout(`${BASE}/predict/csv/single`, { method: 'POST', body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Prediction failed');
  }
  return res.json();
}
