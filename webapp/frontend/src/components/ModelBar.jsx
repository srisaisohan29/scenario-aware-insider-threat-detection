import ThreatBadge from './ThreatBadge';

const MODEL_LABELS = {
  data_leakage:    'Data Leakage',
  identity_theft:  'Identity Theft',
  privilege_abuse: 'Privilege Abuse',
};

// Scenario-specific thresholds from notebook F1 optimisation
const MODEL_THRESHOLDS = {
  privilege_abuse: 0.32,
  identity_theft:  0.70,
  data_leakage:    0.59,
};

/**
 * ModelBar — A single row showing model name, animated probability bar, and badge.
 *
 * Props:
 *   modelKey    string  e.g. 'data_leakage'
 *   probability number  0..1
 *   label       string  'MALICIOUS' | 'NORMAL'
 *   threshold   number  (optional) scenario-specific decision threshold
 */
export default function ModelBar({ modelKey, probability, label, threshold }) {
  const pct = Math.round((probability ?? 0) * 100);
  const isMalicious = label === 'MALICIOUS';
  // Use threshold from backend response, fallback to known values, then 0.5
  const thresh = threshold ?? MODEL_THRESHOLDS[modelKey] ?? 0.5;
  const threshPct = Math.round(thresh * 100);

  return (
    <div className="prob-bar-wrap">
      <div className="prob-bar-meta">
        <span className="prob-bar-label">{MODEL_LABELS[modelKey] ?? modelKey}</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
          <span
            className="prob-bar-pct"
            style={{ color: isMalicious ? 'var(--red-400)' : 'var(--green-400)' }}
          >
            {pct}%
          </span>
          <ThreatBadge label={label} />
        </div>
      </div>
      <div className="prob-track" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
        <div
          className={`prob-fill ${isMalicious ? 'malicious' : 'normal'}`}
          style={{ width: `${pct}%` }}
        />
        {/* Threshold marker */}
        <div style={{
          position: 'absolute',
          left: `${threshPct}%`,
          top: 0,
          bottom: 0,
          width: '2px',
          background: 'rgba(255,255,255,0.35)',
          pointerEvents: 'none',
        }} title={`Decision threshold: ${threshPct}%`} />
      </div>
      <div style={{ fontSize: '0.6rem', color: 'var(--text-muted)', marginTop: '0.15rem', textAlign: 'right' }}>
        threshold: {threshPct}%
      </div>
    </div>
  );
}
