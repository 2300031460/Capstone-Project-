import { useMemo, useState } from 'react';

export default function Tables({ tables }) {
  const comps = useMemo(
    () => [...new Set(tables.map((t) => t.competition))].sort(),
    [tables],
  );
  const [comp, setComp] = useState('Ligue 1 2015/16');
  const active = comps.includes(comp) ? comp : comps[0];

  const rows = useMemo(
    () => tables
      .filter((t) => t.competition === active)
      .sort((a, b) => b.xpts - a.xpts),
    [tables, active],
  );

  const biggest = rows.reduce(
    (a, r) => (Math.abs(r.pts_over_xpts) > Math.abs(a.pts_over_xpts) ? r : a),
    rows[0],
  );

  return (
    <section className="view">
      <h2>The table, and the table they deserved</h2>
      <p className="sub">
        Deserved points come from replaying every match against the chances both
        sides created: each match is worth 3 × P(win) + 1 × P(draw), summed over
        the season. Ordered by what the football was worth, not by what the
        results gave.
      </p>

      <div className="controls">
        <select value={active} onChange={(e) => setComp(e.target.value)}>
          {comps.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
      </div>

      {biggest && (
        <div className="callout small" style={{ marginBottom: 22 }}>
          <strong>{biggest.team}</strong> is the season's biggest gap here:{' '}
          {biggest.pts} points from chances worth {biggest.xpts.toFixed(1)}, which
          is {Math.abs(biggest.pts_over_xpts).toFixed(1)}{' '}
          {biggest.pts_over_xpts < 0 ? 'below' : 'above'} what they deserved —
          finishing {biggest.actual_rank}
          {biggest.actual_rank !== biggest.deserved_rank
            ? ` where the chances say ${biggest.deserved_rank}`
            : ''}.
        </div>
      )}

      <div className="tbl-scroll">
        <table>
          <thead>
            <tr>
              <th className="num">#</th>
              <th>Team</th>
              <th className="num">Played</th>
              <th className="num">Pts</th>
              <th className="num">xPts</th>
              <th className="num">Diff</th>
              <th className="num">GF</th>
              <th className="num">xGF</th>
              <th className="num">GA</th>
              <th className="num">xGA</th>
              <th className="num">Actual</th>
              <th className="num">Deserved</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => {
              const moved = Math.abs(r.actual_rank - r.deserved_rank) >= 5;
              return (
                <tr key={r.team} className={moved ? 'flag' : ''}>
                  <td className="num dim">{i + 1}</td>
                  <td style={{ fontWeight: moved ? 700 : 400 }}>{r.team}</td>
                  <td className="num">{r.played}</td>
                  <td className="num">{r.pts}</td>
                  <td className="num">{r.xpts.toFixed(1)}</td>
                  <td className={`num ${r.pts_over_xpts >= 0 ? 'pos' : 'neg'}`}>
                    {r.pts_over_xpts >= 0 ? '+' : '−'}{Math.abs(r.pts_over_xpts).toFixed(1)}
                  </td>
                  <td className="num">{r.gf}</td>
                  <td className="num dim">{r.xgf.toFixed(1)}</td>
                  <td className="num">{r.ga}</td>
                  <td className="num dim">{r.xga.toFixed(1)}</td>
                  <td className="num">{r.actual_rank}</td>
                  <td className="num">{r.deserved_rank}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <p className="dim" style={{ marginTop: 16, maxWidth: 760 }}>
        Highlighted rows moved five places or more. A positive Diff means a team
        collected more points than the quality of its chances justified — over a
        full season that is mostly finishing variance, not skill.
      </p>
    </section>
  );
}
