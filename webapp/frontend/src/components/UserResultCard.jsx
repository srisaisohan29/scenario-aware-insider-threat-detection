import ModelBar from './ModelBar';

/**
 * UserResultCard — Shows one user's threat analysis from all 3 models.
 *
 * Props:
 *   user_id      string
 *   event_count  number
 *   predictions  { data_leakage: {probability, label}, identity_theft: ..., privilege_abuse: ... }
 */
export default function UserResultCard({ user_id, event_count, predictions = {} }) {
  const hasThreat = Object.values(predictions).some(p => p.label === 'MALICIOUS');

  return (
    <article className="user-card fade-in" role="article" aria-label={`Threat analysis for ${user_id}`}>
      {/* Header */}
      <div className="user-card-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
          {hasThreat && (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="var(--red-400)" strokeWidth="2" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
          )}
          <span className="user-id">{user_id}</span>
        </div>
        <span className="event-count">{event_count} events</span>
      </div>

      {/* Model results */}
      <div className="user-card-body">
        {Object.keys(predictions).length === 0 ? (
          <p className="text-muted" style={{ fontSize: '0.82rem' }}>No prediction data.</p>
        ) : (
          ['data_leakage', 'identity_theft', 'privilege_abuse'].map(key => {
            const pred = predictions[key];
            if (!pred) return null;
            return (
              <ModelBar
                key={key}
                modelKey={key}
                probability={pred.probability}
                label={pred.label}
                threshold={pred.threshold}
              />
            );
          })
        )}
      </div>
    </article>
  );
}
