import { useMemo, useState } from 'react';
import { HalfPitch, toHalfSvg, fromHalfSvg } from '../components/Pitch';
import { scoreShot, shotAngle, distanceToGoal } from '../lib/xg';

const PRESETS = [
  ['Tap-in', { x: 117, y: 40, defenders: 1, nearest: 1.5, keeperOffLine: 1, header: false }],
  ['Penalty spot', { x: 108, y: 40, defenders: 1, nearest: 3, keeperOffLine: 2, header: false }],
  ['Edge of the box', { x: 102, y: 40, defenders: 2, nearest: 2, keeperOffLine: 2, header: false }],
  ['Tight angle', { x: 112, y: 62, defenders: 1, nearest: 2, keeperOffLine: 1.5, header: false }],
  ['30 yards out', { x: 90, y: 40, defenders: 3, nearest: 2.5, keeperOffLine: 2, header: false }],
];

export default function TryAShot({ model }) {
  const [shot, setShot] = useState({
    x: 108, y: 40, defenders: 1, nearest: 2.5, keeperOffLine: 2,
    header: false, firstTime: true, pressure: false,
  });

  const set = (patch) => setShot((s) => ({ ...s, ...patch }));

  const xg = useMemo(() => scoreShot(model, shot), [model, shot]);
  const [bx, by] = toHalfSvg(shot.x, shot.y);
  const [pax, pay] = toHalfSvg(120, 36);
  const [pbx, pby] = toHalfSvg(120, 44);
  const kx = toHalfSvg(120 - shot.keeperOffLine, 40)[0];
  const dist = distanceToGoal(shot.x, shot.y);
  const angle = (shotAngle(shot.x, shot.y) * 180) / Math.PI;
  const oneIn = Math.max(1, Math.round(1 / Math.max(xg, 1e-6)));

  const onPick = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const sx = ((e.clientX - r.left) / r.width) * 620;
    const sy = ((e.clientY - r.top) / r.height) * 470;
    const [px, py] = fromHalfSvg(sx, sy);
    set({ x: Math.max(61, Math.min(119.5, px)), y: Math.max(1, Math.min(79, py)) });
  };

  return (
    <section className="view">
      <h2>Try a shot</h2>
      <p className="sub">
        Click the pitch to move the ball, then set the situation around it. The
        same model that scored all 79,083 shots is doing the arithmetic here,
        in your browser — nothing is sent to a server.
      </p>

      <div className="shot-layout">
        <div>
          <HalfPitch onPick={onPick}>
            <polygon points={`${bx},${by} ${pax},${pay} ${pbx},${pby}`} fill="var(--green)" opacity="0.10" />
            <line x1={bx} y1={by} x2="565" y2="235" stroke="var(--green)" strokeWidth="1" strokeDasharray="4 4" opacity="0.5" />
            <circle cx={kx} cy="235" r="7" fill="none" stroke="var(--amber)" strokeWidth="2" />
            <text x={kx} y="256" fill="var(--amber)" fontSize="10" textAnchor="middle">GK</text>
            <circle cx={bx} cy={by} r="9" fill="var(--ink-bright)" />
            <circle cx={bx} cy={by} r="15" fill="none" stroke="var(--green)" strokeWidth="1.5" opacity="0.55" />
            <text x="52" y="456" fill="var(--faint)" fontSize="11">click anywhere to move the ball</text>
            <text x="536" y="456" fill="var(--faint)" fontSize="11" textAnchor="end">goal</text>
          </HalfPitch>

          <div className="controls" style={{ marginTop: 14, marginBottom: 0 }}>
            {PRESETS.map(([label, p]) => (
              <button key={label} className="btn tiny" onClick={() => set(p)}>{label}</button>
            ))}
          </div>
        </div>

        <div className="card">
          <div className="readout">
            <div className="big">{xg.toFixed(3)}</div>
            <div className="lab">expected goals</div>
            <div className="bar"><span style={{ width: `${Math.min(1, xg) * 100}%` }} /></div>
            <div className="dim" style={{ marginTop: 12 }}>
              roughly 1 goal in every {oneIn} shots like this
            </div>
          </div>

          <div style={{ paddingTop: 22 }}>
            <label className="ctl">
              <div className="row"><span>Defenders in the way</span><b>{shot.defenders}</b></div>
              <input type="range" min="0" max="6" step="1" value={shot.defenders}
                     onChange={(e) => set({ defenders: +e.target.value })} />
            </label>
            <label className="ctl">
              <div className="row"><span>Nearest defender</span><b>{shot.nearest.toFixed(1)} yd</b></div>
              <input type="range" min="0.2" max="12" step="0.1" value={shot.nearest}
                     onChange={(e) => set({ nearest: +e.target.value })} />
            </label>
            <label className="ctl">
              <div className="row"><span>Keeper off his line</span><b>{shot.keeperOffLine.toFixed(1)} yd</b></div>
              <input type="range" min="0" max="12" step="0.1" value={shot.keeperOffLine}
                     onChange={(e) => set({ keeperOffLine: +e.target.value })} />
            </label>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 11, marginTop: 4 }}>
              <label className="check">
                <input type="checkbox" checked={shot.header} onChange={(e) => set({ header: e.target.checked })} /> Header
              </label>
              <label className="check">
                <input type="checkbox" checked={shot.firstTime} onChange={(e) => set({ firstTime: e.target.checked })} /> First time
              </label>
              <label className="check">
                <input type="checkbox" checked={shot.pressure} onChange={(e) => set({ pressure: e.target.checked })} /> Under pressure
              </label>
            </div>

            <div className="dim" style={{ marginTop: 20, paddingTop: 18, borderTop: '1px solid var(--line)' }}>
              {dist.toFixed(1)} yd from goal · shooting angle {angle.toFixed(0)}°
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
