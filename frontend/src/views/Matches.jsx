import { useMemo, useState } from 'react';
import { ShotMap } from '../components/Pitch';

export default function Matches({ matches, shots }) {
  const comps = useMemo(
    () => [...new Set(matches.map((m) => m.competition))].sort(),
    [matches],
  );
  const [comp, setComp] = useState(comps[0]);
  const [unfairOnly, setUnfairOnly] = useState(true);
  const [picked, setPicked] = useState(null);

  const list = useMemo(() => {
    const l = matches
      .filter((m) => m.competition === comp)
      .filter((m) => (unfairOnly ? m.result_deserved < 0.15 : true))
      .sort((a, b) => a.result_deserved - b.result_deserved);
    return l;
  }, [matches, comp, unfairOnly]);

  const match = list.find((m) => m.match_id === picked) || list[0];

  if (!shots) {
    return (
      <section className="view">
        <h2>Match explorer</h2>
        <div className="loading">Loading shot data…</div>
      </section>
    );
  }
  if (!match) {
    return (
      <section className="view">
        <h2>Match explorer</h2>
        <p className="sub">No matches meet that filter in this competition.</p>
      </section>
    );
  }

  const ms = shots.filter((s) => s.match_id === match.match_id);
  const home = ms.filter((s) => s.team === match.home_team);
  const away = ms.filter((s) => s.team === match.away_team);
  const pct = (v) => `${(v * 100).toFixed(1)}%`;

  return (
    <section className="view">
      <h2>Match explorer</h2>
      <p className="sub">
        Every shot, sized by how good a chance it was. The default filter shows
        the matches where the result and the chances disagreed most.
      </p>

      <div className="controls">
        <select value={comp} onChange={(e) => { setComp(e.target.value); setPicked(null); }}>
          {comps.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
        <select value={match.match_id} onChange={(e) => setPicked(+e.target.value)}>
          {list.slice(0, 200).map((m) => (
            <option key={m.match_id} value={m.match_id}>
              {m.home_team} {m.home_goals}–{m.away_goals} {m.away_team} ({m.date})
            </option>
          ))}
        </select>
        <label className="check">
          <input type="checkbox" checked={unfairOnly}
                 onChange={(e) => { setUnfairOnly(e.target.checked); setPicked(null); }} />
          Only results the chances did not justify
        </label>
      </div>

      <div className="card" style={{ marginBottom: 22 }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr auto 1fr', gap: 28, alignItems: 'center' }}>
          <div style={{ textAlign: 'right' }}>
            <div style={{ fontSize: 20, fontWeight: 700 }}>{match.home_team}</div>
            <div className="dim" style={{ marginTop: 4 }}>{match.home_xg.toFixed(2)} expected goals</div>
          </div>
          <div style={{ textAlign: 'center' }}>
            <div style={{ fontFamily: 'var(--serif)', fontSize: '3.1rem', lineHeight: 1 }}>
              {match.home_goals} – {match.away_goals}
            </div>
            <div className="dim" style={{ marginTop: 6, textTransform: 'uppercase', letterSpacing: '.06em', fontSize: 12 }}>
              {match.date}
            </div>
          </div>
          <div>
            <div style={{ fontSize: 20, fontWeight: 700 }}>{match.away_team}</div>
            <div className="dim" style={{ marginTop: 4 }}>{match.away_xg.toFixed(2)} expected goals</div>
          </div>
        </div>

        <div style={{ marginTop: 24, paddingTop: 22, borderTop: '1px solid var(--line)' }}>
          <div className="dim" style={{ textTransform: 'uppercase', letterSpacing: '.06em', fontSize: 12.5, marginBottom: 12 }}>
            What the chances said should happen
          </div>
          <div style={{ display: 'flex', height: 30, borderRadius: 5, overflow: 'hidden', fontSize: 12.5, fontWeight: 600 }}>
            <div style={{ width: pct(match.p_home_win), background: '#33473f', display: 'grid', placeItems: 'center', color: '#cfded6' }}>
              {pct(match.p_home_win)}
            </div>
            <div style={{ width: pct(match.p_draw), background: 'var(--amber)', display: 'grid', placeItems: 'center', color: '#1a1206' }}>
              {pct(match.p_draw)}
            </div>
            <div style={{ width: pct(match.p_away_win), background: 'var(--green)', display: 'grid', placeItems: 'center', color: '#06100d' }}>
              {pct(match.p_away_win)}
            </div>
          </div>
          <p className="sub" style={{ marginTop: 14, marginBottom: 0 }}>
            The result that actually happened had a probability of{' '}
            <strong style={{ color: 'var(--amber)' }}>{pct(match.result_deserved)}</strong>.
          </p>
        </div>
      </div>

      <div className="grid-2">
        {[[match.home_team, home, 'var(--amber)'], [match.away_team, away, 'var(--green)']].map(
          ([name, list_, accent]) => {
            const xg = list_.reduce((a, s) => a + s.xg, 0);
            const best = list_.reduce((a, s) => (s.xg > (a?.xg ?? -1) ? s : a), null);
            return (
              <div className="card" key={name}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 14 }}>
                  <div style={{ fontSize: 15.5, fontWeight: 700 }}>{name}</div>
                  <div className="dim">{list_.length} shots · {xg.toFixed(2)} xG</div>
                </div>
                <ShotMap shots={list_} accent={accent} />
                {best && <div className="dim" style={{ marginTop: 10 }}>
                  best chance {best.xg.toFixed(2)} xG — {best.player}
                </div>}
              </div>
            );
          },
        )}
      </div>

      <div className="dim" style={{ display: 'flex', gap: 22, marginTop: 16, alignItems: 'center', flexWrap: 'wrap' }}>
        <span>● filled = goal</span>
        <span>○ outline = no goal</span>
        <span>circle size is the chance quality</span>
      </div>
    </section>
  );
}
