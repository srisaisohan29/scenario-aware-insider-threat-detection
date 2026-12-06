import { useState, useMemo, useEffect, useRef } from 'react';
import HealthBanner from '../components/HealthBanner';
import UploadPanel  from '../components/UploadPanel';
import UserResultCard from '../components/UserResultCard';
import { predictFromCSVs } from '../api';

const EMPTY_FILES = { logon: null, device: null, file: null, http: null, email: null };

const PROGRESS_STEPS = [
  { label: 'Uploading CSV files to backend…',           pct: 10 },
  { label: 'Parsing logon & device events…',            pct: 22 },
  { label: 'Parsing HTTP, file & email events…',        pct: 38 },
  { label: 'Building per-user event sequences…',        pct: 54 },
  { label: 'Running Data Leakage model…',               pct: 65 },
  { label: 'Running Identity Theft model…',             pct: 77 },
  { label: 'Running Privilege Abuse model…',            pct: 89 },
  { label: 'Assembling results — almost there…',        pct: 96 },
];

export default function Dashboard() {
  const [files,        setFiles]       = useState(EMPTY_FILES);
  const [loading,      setLoading]     = useState(false);
  const [results,      setResults]     = useState(null);
  const [error,        setError]       = useState(null);
  const [search,       setSearch]      = useState('');
  const [filter,       setFilter]      = useState('all');
  const [stepIdx,      setStepIdx]     = useState(0);
  const timerRef = useRef(null);

  // Cycle through progress steps while loading
  useEffect(() => {
    if (loading) {
      setStepIdx(0);
      timerRef.current = setInterval(() => {
        setStepIdx(i => Math.min(i + 1, PROGRESS_STEPS.length - 1));
      }, 3500);
    } else {
      clearInterval(timerRef.current);
    }
    return () => clearInterval(timerRef.current);
  }, [loading]);

  const currentStep = PROGRESS_STEPS[stepIdx];

  const allSelected = Object.values(files).every(Boolean);

  function handleFileChange(key, file) {
    setFiles(prev => ({ ...prev, [key]: file }));
    setError(null);
  }

  async function handleRun() {
    if (!allSelected) { setError('Please select all 5 CSV files before running detection.'); return; }
    setLoading(true);
    setError(null);
    setResults(null);
    try {
      const data = await predictFromCSVs(files);
      setResults(data.users || []);
    } catch (err) {
      setError(err.message || 'Prediction failed. Is the backend running?');
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    setFiles(EMPTY_FILES);
    setResults(null);
    setError(null);
    setSearch('');
    setFilter('all');
  }

  // Compute summary stats
  const stats = useMemo(() => {
    if (!results) return null;
    const malicious = results.filter(u =>
      Object.values(u.predictions || {}).some(p => p.label === 'MALICIOUS')
    ).length;
    return { total: results.length, malicious, normal: results.length - malicious };
  }, [results]);

  // Filtered results
  const filtered = useMemo(() => {
    if (!results) return [];
    return results.filter(u => {
      if (search && !u.user_id.toLowerCase().includes(search.toLowerCase())) return false;
      if (filter === 'malicious') return Object.values(u.predictions || {}).some(p => p.label === 'MALICIOUS');
      if (filter === 'normal')    return Object.values(u.predictions || {}).every(p => p.label === 'NORMAL');
      return true;
    });
  }, [results, search, filter]);

  return (
    <main className="page container" id="dashboard">
      {/* Page header */}
      <header className="page-header">
        <h1 className="page-title">Threat Analysis Dashboard</h1>
        <p className="page-subtitle">
          Upload 5 CERT-schema CSV files and run all 3 Transformer models.
        </p>
      </header>

      {/* Health banner */}
      <HealthBanner />

      <div style={{ height: '1.5rem' }} />

      {/* Upload card */}
      <section className="card card-glow" aria-labelledby="upload-heading">
        <div className="card-header">
          <h2 id="upload-heading" style={{ fontSize: '1rem', margin: 0 }}>
            <span style={{ color: 'var(--cyan-400)' }}>①</span>&nbsp; Select CSV Files
          </h2>
          {results && (
            <button id="reset-btn" className="btn btn-secondary btn-sm" onClick={handleReset}>
              ↺ Reset
            </button>
          )}
        </div>
        <div className="card-body">
          <UploadPanel files={files} onChange={handleFileChange} />

          <div style={{ height: '1.25rem' }} />

          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
            <button
              id="run-detection-btn"
              className="btn btn-primary btn-lg"
              onClick={handleRun}
              disabled={loading || !allSelected}
              aria-busy={loading}
            >
              {loading ? (
                <><div className="spinner" style={{ width: 18, height: 18 }} /> Analyzing…</>
              ) : (
                <>
                  <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z"/>
                  </svg>
                  Run Detection
                </>
              )}
            </button>

            {!allSelected && !loading && (
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                {Object.values(files).filter(Boolean).length} / 5 files selected
              </span>
            )}
          </div>
        </div>
      </section>

      {/* Error */}
      {error && (
        <div className="alert alert-error" role="alert" style={{ marginTop: '1rem' }}>
          <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2" style={{ flexShrink: 0 }}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
          </svg>
          {error}
        </div>
      )}

      {/* Loading state */}
      {loading && (
        <div className="loading-center" style={{ padding: '2.5rem 1rem' }}>
          <div className="spinner spinner-lg" style={{ marginBottom: '1.25rem' }} />
          <p style={{ fontWeight: 600, fontSize: '0.95rem', marginBottom: '0.5rem' }}>
            {currentStep.label}
          </p>
          {/* Progress bar */}
          <div style={{
            width: '100%', maxWidth: 380,
            height: 6, borderRadius: 99,
            background: 'var(--surface-2, #1e2035)',
            overflow: 'hidden', margin: '0 auto',
          }}>
            <div style={{
              height: '100%',
              width: `${currentStep.pct}%`,
              borderRadius: 99,
              background: 'linear-gradient(90deg, var(--cyan-400, #22d3ee), var(--violet-500, #8b5cf6))',
              transition: 'width 0.8s ease',
            }} />
          </div>
          <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.6rem' }}>
            Large datasets can take 1–3 minutes. Do not close this tab.
          </p>
        </div>
      )}

      {/* Results */}
      {results && !loading && (
        <section style={{ marginTop: '2rem' }} aria-label="Detection results">
          {/* Summary bar */}
          <div className="section-header">
            <h2 className="section-title">Results</h2>
            <div className="summary-bar">
              <div className="summary-stat">
                <span className="stat-value" style={{ color: 'var(--cyan-400)' }}>{stats.total}</span>
                <span className="stat-label">Users</span>
              </div>
              <div className="summary-stat">
                <span className="stat-value" style={{ color: 'var(--red-400)' }}>{stats.malicious}</span>
                <span className="stat-label">Flagged</span>
              </div>
              <div className="summary-stat">
                <span className="stat-value" style={{ color: 'var(--green-400)' }}>{stats.normal}</span>
                <span className="stat-label">Normal</span>
              </div>
            </div>
          </div>

          {/* Filters */}
          <div style={{ display: 'flex', gap: '0.6rem', marginBottom: '1.25rem', flexWrap: 'wrap', alignItems: 'center' }}>
            <input
              id="user-search"
              type="search"
              className="form-input"
              placeholder="Search user ID…"
              value={search}
              onChange={e => setSearch(e.target.value)}
              style={{ maxWidth: '220px' }}
              aria-label="Search user IDs"
            />
            {['all', 'malicious', 'normal'].map(f => (
              <button
                key={f}
                id={`filter-${f}`}
                className={`btn btn-sm ${filter === f ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => setFilter(f)}
                aria-pressed={filter === f}
              >
                {f.charAt(0).toUpperCase() + f.slice(1)}
              </button>
            ))}
            <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginLeft: 'auto' }}>
              {filtered.length} / {results.length} shown
            </span>
          </div>

          {/* User cards grid */}
          {filtered.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state-icon">🔍</div>
              <p className="empty-state-text">No users match the current filter.</p>
            </div>
          ) : (
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fill, minmax(340px, 1fr))',
                gap: '1rem',
              }}
            >
              {filtered.map(u => (
                <UserResultCard
                  key={u.user_id}
                  user_id={u.user_id}
                  event_count={u.event_count}
                  predictions={u.predictions}
                />
              ))}
            </div>
          )}
        </section>
      )}
    </main>
  );
}
