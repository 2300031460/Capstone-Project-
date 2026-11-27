// Pitch drawing. Two coordinate systems appear in this project:
//   StatsBomb  120 x 80, used for shots
//   SPADL      105 x 68, used for possession chains
// Each component below states which one it takes.

/** Attacking half, goal on the right. StatsBomb coordinates. */
export function HalfPitch({ children, onPick, viewBox = '0 0 620 470' }) {
  return (
    <svg className="pitch-svg" viewBox={viewBox} onClick={onPick} role="img" aria-label="Pitch">
      <rect x="40" y="30" width="520" height="410" fill="var(--turf)" />
      <rect x="40" y="30" width="520" height="410" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <rect x="386" y="103" width="174" height="264" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <rect x="502" y="181" width="58" height="108" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <rect x="560" y="204" width="10" height="62" fill="var(--green)" opacity="0.9" />
      <circle cx="502" cy="235" r="3" fill="var(--chalk)" />
      <path d="M386 175 A 62 62 0 0 0 386 295" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      {children}
    </svg>
  );
}

/** Full pitch, attacking right. SPADL coordinates. */
export function FullPitch({ children, viewBox = '0 0 760 500' }) {
  return (
    <svg className="pitch-svg" viewBox={viewBox} style={{ cursor: 'default' }} role="img" aria-label="Pitch">
      <rect x="30" y="40" width="700" height="420" fill="var(--turf)" />
      <rect x="30" y="40" width="700" height="420" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <line x1="380" y1="40" x2="380" y2="460" stroke="var(--chalk)" strokeWidth="1.5" />
      <circle cx="380" cy="250" r="62" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <rect x="620" y="148" width="110" height="204" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <rect x="694" y="200" width="36" height="100" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <rect x="30" y="148" width="110" height="204" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <rect x="30" y="200" width="36" height="100" fill="none" stroke="var(--chalk)" strokeWidth="1.5" />
      <rect x="730" y="207" width="8" height="86" fill="var(--green)" opacity="0.9" />
      {children}
    </svg>
  );
}

/** Attacking half seen from below, goal at the top. Used for shot maps. */
export function ShotMap({ shots, accent = 'var(--green)' }) {
  return (
    <svg className="pitch-svg" viewBox="0 0 420 330" style={{ cursor: 'default' }} role="img" aria-label="Shot map">
      <rect x="10" y="10" width="400" height="310" fill="var(--turf)" stroke="var(--chalk)" strokeWidth="1.4" />
      <rect x="106" y="10" width="208" height="126" fill="none" stroke="var(--chalk)" strokeWidth="1.4" />
      <rect x="164" y="10" width="92" height="48" fill="none" stroke="var(--chalk)" strokeWidth="1.4" />
      <rect x="182" y="6" width="56" height="6" fill="var(--green)" opacity="0.9" />
      <circle cx="210" cy="58" r="2.5" fill="var(--chalk)" />
      {shots.map((s, i) => (
        <circle
          key={i}
          cx={10 + (s.y / 80) * 400}
          cy={320 - ((s.x - 60) / 60) * 310}
          r={4 + Math.sqrt(Math.max(s.xg, 0)) * 17}
          fill={s.is_goal ? accent : 'none'}
          stroke={s.is_goal ? accent : '#6e8279'}
          strokeWidth="1.4"
          opacity={s.is_goal ? 1 : 0.85}
        >
          <title>{`${s.player || ''} — ${s.xg.toFixed(3)} xG${s.is_goal ? ' (goal)' : ''}`}</title>
        </circle>
      ))}
    </svg>
  );
}

/** StatsBomb pitch coordinates to HalfPitch svg units. */
export function toHalfSvg(x, y) {
  return [40 + ((x - 60) / 60) * 520, 30 + (y / 80) * 410];
}

/** HalfPitch svg units back to StatsBomb pitch coordinates. */
export function fromHalfSvg(sx, sy) {
  return [60 + ((sx - 40) / 520) * 60, ((sy - 30) / 410) * 80];
}

/** SPADL coordinates to FullPitch svg units. */
export function toFullSvg(x, y) {
  return [30 + (x / 105) * 700, 40 + (y / 68) * 420];
}
