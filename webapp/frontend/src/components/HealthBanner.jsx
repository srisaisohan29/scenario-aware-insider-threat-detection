import { useEffect, useState } from 'react';
import { fetchHealth } from '../api';

const MODEL_LABELS = {
  data_leakage:    'Data Leakage',
  identity_theft:  'Identity Theft',
  privilege_abuse: 'Privilege Abuse',
};

export default function HealthBanner() {
  const [status, setStatus] = useState(null);   // 'ok' | 'degraded' | 'unavailable'
  const [models, setModels] = useState({});
  const [loading, setLoading] = useState(true);
  const [error, setError]   = useState(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const data = await fetchHealth();
        if (!cancelled) {
          setStatus(data.status);
          setModels(data.models || {});
        }
      } catch (err) {
        if (!cancelled) {
          setError('Backend unreachable');
          setStatus('unavailable');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  if (loading) {
    return (
      <div className="health-banner loading" role="status" aria-label="Checking model status">
        <div className="spinner" />
        <span>Connecting to backend…</span>
      </div>
    );
  }

  return (
    <div className={`health-banner ${status || 'unavailable'}`} role="status">
      <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2" style={{ flexShrink: 0 }}>
        <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
      </svg>

      <span style={{ fontWeight: 700 }}>Models:</span>

      {error ? (
        <span>{error}</span>
      ) : (
        Object.entries(MODEL_LABELS).map(([key, label]) => {
          const s = models[key] || 'unknown';
          const cls = s === 'loaded' ? 'loaded' : 'error';
          return (
            <span key={key} className={`model-pill ${cls}`}>
              {s === 'loaded' ? '✓' : '✗'} {label}
            </span>
          );
        })
      )}
    </div>
  );
}
