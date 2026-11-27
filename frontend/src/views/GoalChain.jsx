import { useMemo, useState } from 'react';
import { FullPitch, toFullSvg } from '../components/Pitch';

export default function GoalChain({ goals }) {
  const [idx, setIdx] = useState(0);
  const goal = goals[Math.min(idx, goals.length - 1)];

  const { legs, dots, steps, maxDelta, key } = useMemo(() => {
    const acts = goal.actions;
    const maxD = Math.max(...acts.map((a) => a.d), 0.0001);
    const legs = [];
    const dots = [];
    acts.forEach((a) => {
      if (a.x == null || a.ex == null) return;
      const big = a.d > 0.02;
      const shot = a.t === 'shot';
      const [x1, y1] = toFullSvg(a.x, a.y);
      const [x2, y2] = toFullSvg(a.ex, a.ey);
      if (a.x !== a.ex || a.y !== a.ey) {
        legs.push({
          x1, y1, x2, y2,
          color: shot ? 'var(--ink-bright)' : big ? 'var(--green)' : '#4c6259',
          w: shot ? 3 : big ? 2.6 : 1.4,
          op: shot ? 1 : big ? 0.95 : 0.55,
        });
      }
      dots.push({ x: x1, y: y1, r: big ? 5.5 : 3.5, fill: big ? 'var(--green)' : '#3b514a' });
    });
    const steps = acts.map((a, i) => ({ ...a, n: i + 1, big: a.d > 0.02 }));
    const key = acts.reduce((a, b) => (b.d > a.d ? b : a), acts[0]);
    return { legs, dots, steps, maxDelta: maxD, key };
  }, [goal]);

  return (
    <section className="view">
      <h2>Goal reconstruction</h2>
      <p className="sub">
        Every possession moves the ball somewhere more or less dangerous.
        Expected Threat puts a number on that — the probability the possession
        eventually becomes a goal — so a goal can be replayed action by action
        and you can see where the danger actually came from.
      </p>

      <div className="controls">
        <select value={idx} onChange={(e) => setIdx(+e.target.value)} style={{ minWidth: 420 }}>
          {goals.map((g, i) => (
            <option key={g.id} value={i}>
              {g.scorer} — {g.team} ({g.actions.length} actions, {g.total.toFixed(3)} threat)
            </option>
          ))}
        </select>
      </div>

      <div className="shot-layout" style={{ gridTemplateColumns: '1fr 400px' }}>
        <div>
          <div style={{ display: 'flex', gap: 14, alignItems: 'baseline', marginBottom: 12 }}>
            <div style={{ fontSize: 15.5, fontWeight: 700 }}>{goal.team} — {goal.scorer}</div>
            <div className="dim">
              {goal.competition} · {goal.actions.length} actions · {goal.total.toFixed(3)} threat added
            </div>
          </div>
          <FullPitch>
            {legs.map((l, i) => (
              <line key={i} x1={l.x1} y1={l.y1} x2={l.x2} y2={l.y2}
                    stroke={l.color} strokeWidth={l.w} opacity={l.op} strokeLinecap="round" />
            ))}
            {dots.map((d, i) => <circle key={i} cx={d.x} cy={d.y} r={d.r} fill={d.fill} />)}
            <text x="46" y="482" fill="var(--faint)" fontSize="11.5">own half</text>
            <text x="714" y="482" fill="var(--faint)" fontSize="11.5" textAnchor="end">goal</text>
          </FullPitch>
        </div>

        <div className="card">
          <div className="dim" style={{ textTransform: 'uppercase', letterSpacing: '.07em', fontSize: 12.5, marginBottom: 16 }}>
            Danger, action by action
          </div>
          <div className="steps">
            {steps.map((s) => (
              <div key={s.n} className={`step${s.big ? ' big' : ''}`}>
                <div className="n">{s.n}</div>
                <div className="t">{s.t.replace('_', ' ')}</div>
                <div className="track"><span style={{ width: `${(s.d / maxDelta) * 100}%` }} /></div>
                <div className="d">{s.d > 0 ? `+${s.d.toFixed(3)}` : '—'}</div>
              </div>
            ))}
          </div>

          <div style={{ marginTop: 20, paddingTop: 18, borderTop: '1px solid var(--line)' }}>
            <div className="dim" style={{ textTransform: 'uppercase', letterSpacing: '.07em', fontSize: 12.5, marginBottom: 8, color: 'var(--amber)' }}>
              Biggest single jump
            </div>
            <div style={{ fontSize: 15.5, lineHeight: 1.5 }}>
              The <strong>{key.t.replace('_', ' ')}</strong> by {key.full} raised
              the chance of scoring by{' '}
              <strong style={{ color: 'var(--green)' }}>+{key.d.toFixed(3)}</strong>.
            </div>
            <div className="dim" style={{ marginTop: 12, lineHeight: 1.55 }}>
              Reported as the largest measured increase in threat, not as a claim
              about what caused the goal.
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
