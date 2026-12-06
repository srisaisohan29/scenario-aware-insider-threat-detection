/**
 * ThreatBadge — MALICIOUS (red pulsing) or NORMAL (green) pill badge.
 * Props: label  'MALICIOUS' | 'NORMAL'
 */
export default function ThreatBadge({ label }) {
  if (!label) return null;
  const isMalicious = label === 'MALICIOUS';
  return (
    <span className={`badge ${isMalicious ? 'badge-malicious' : 'badge-normal'}`}>
      {label}
    </span>
  );
}
