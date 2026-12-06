import { useRef } from 'react';

const CSV_SLOTS = [
  { key: 'logon',  label: 'Logon Events',  hint: 'logon_filtered.csv',  icon: '🔐' },
  { key: 'device', label: 'Device Events', hint: 'device_filtered.csv', icon: '💾' },
  { key: 'file',   label: 'File Events',   hint: 'file_filtered.csv',   icon: '📄' },
  { key: 'http',   label: 'HTTP Events',   hint: 'http_filtered.csv',   icon: '🌐' },
  { key: 'email',  label: 'Email Events',  hint: 'email_filtered.csv',  icon: '📧' },
];

/**
 * UploadPanel — 5 CSV file upload slots.
 *
 * Props:
 *   files    { logon, device, file, http, email }  — current File objects (or null)
 *   onChange (key, File) => void
 */
export default function UploadPanel({ files, onChange }) {
  const refs = {
    logon:  useRef(),
    device: useRef(),
    file:   useRef(),
    http:   useRef(),
    email:  useRef(),
  };

  function handleClick(key) {
    refs[key].current?.click();
  }

  function handleChange(key, e) {
    const f = e.target.files?.[0];
    if (f) onChange(key, f);
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(190px, 1fr))', gap: '0.85rem' }}>
      {CSV_SLOTS.map(({ key, label, hint, icon }) => {
        const currentFile = files[key];
        return (
          <div key={key}>
            {/* Hidden input */}
            <input
              id={`file-input-${key}`}
              ref={refs[key]}
              type="file"
              accept=".csv"
              onChange={(e) => handleChange(key, e)}
              style={{ display: 'none' }}
              aria-label={`Upload ${label}`}
            />

            {/* Drop zone trigger */}
            <button
              type="button"
              id={`upload-slot-${key}`}
              className={`file-drop${currentFile ? ' has-file' : ''}`}
              onClick={() => handleClick(key)}
              title={`Click to select ${hint}`}
              style={{ width: '100%', background: 'none', outline: 'none' }}
            >
              <span className="file-icon">{currentFile ? '✅' : icon}</span>
              <span className="file-label">{label}</span>
              {currentFile ? (
                <span className="file-name" title={currentFile.name}>
                  {currentFile.name}
                </span>
              ) : (
                <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>{hint}</span>
              )}
            </button>
          </div>
        );
      })}
    </div>
  );
}
