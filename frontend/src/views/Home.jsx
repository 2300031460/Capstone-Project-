export default function Home({ summary, go }) {
  const fmt = (n) => n.toLocaleString();

  return (
    <>
      <section className="view hero">
        <div className="eyebrow">StatsBomb open data · 2015/16</div>
        <h1 style={{ marginTop: 24, maxWidth: 900 }}>
          The scoreline is a <em>bad estimate</em> of how a team played.
        </h1>
        <p className="lede" style={{ marginTop: 26 }}>
          Football gives you about 2.7 goals a match. That is a tiny sample, and
          it is why a side can carve out six clear chances, convert none, and
          still lose. This model scores every shot by the probability it becomes
          a goal — then adds those up into the thing the table cannot tell you.
        </p>
        <div style={{ display: 'flex', gap: 12, marginTop: 32, flexWrap: 'wrap' }}>
          <button className="btn primary" onClick={() => go('shot')}>Score a shot yourself</button>
          <button className="btn" onClick={() => go('findings')}>Read the findings</button>
        </div>

        <div className="grid-4" style={{ marginTop: 52 }}>
          <div className="card stat">
            <div className="n">{fmt(summary.n_shots)}</div><div className="l">shots modelled</div>
          </div>
          <div className="card stat">
            <div className="n">{fmt(summary.n_matches)}</div><div className="l">matches</div>
          </div>
          <div className="card stat">
            <div className="n">3.04M</div><div className="l">actions valued</div>
          </div>
          <div className="card stat">
            <div className="n">{summary.n_competitions}</div><div className="l">competitions</div>
          </div>
        </div>
      </section>

      <section className="view" style={{ borderTop: '1px solid #1b2a25' }}>
        <div className="grid-2" style={{ alignItems: 'center', gap: 40 }}>
          <div>
            <h2>A shot is not a shot.</h2>
            <p className="sub" style={{ marginBottom: 0 }}>
              From six yards with the keeper beaten, a shot goes in 44% of the
              time. From the same spot with three defenders in the way, 4%.
              Counting shots treats those as equal. Knowing who stood where
              does not.
            </p>
          </div>
          <div className="grid-2">
            <div className="card">
              <div className="dim" style={{ textTransform: 'uppercase', letterSpacing: '.06em', fontSize: 12.5 }}>
                Nobody in the way
              </div>
              <div className="figure" style={{ marginTop: 12 }}>44.1%</div>
              <div className="bar" style={{ marginTop: 18 }}><span style={{ width: '100%' }} /></div>
              <div className="dim" style={{ marginTop: 10 }}>980 shots</div>
            </div>
            <div className="card">
              <div className="dim" style={{ textTransform: 'uppercase', letterSpacing: '.06em', fontSize: 12.5 }}>
                Three or more defenders
              </div>
              <div className="figure amber" style={{ marginTop: 12 }}>4.3%</div>
              <div className="bar" style={{ marginTop: 18 }}>
                <span style={{ width: '10%', background: 'var(--amber)' }} />
              </div>
              <div className="dim" style={{ marginTop: 10 }}>5,662 shots</div>
            </div>
          </div>
        </div>
      </section>

      <section className="view" style={{ borderTop: '1px solid #1b2a25' }}>
        <h2>Toulouse finished 17th. They played like 3rd.</h2>
        <p className="sub">
          Replay every match against the chances both sides created and you get
          deserved points. Toulouse took 39. Their chances were worth 61.5 — the
          largest gap in the four leagues, and they survived relegation on the
          final day.
        </p>
        <div className="grid-3">
          <div><div className="figure amber">−22.5</div><div className="dim" style={{ marginTop: 8 }}>points below deserved</div></div>
          <div><div className="figure">14</div><div className="dim" style={{ marginTop: 8 }}>places lost to luck</div></div>
          <div><div className="figure">2.2</div><div className="dim" style={{ marginTop: 8 }}>average places the table is wrong by</div></div>
        </div>
        <button className="btn" style={{ marginTop: 28 }} onClick={() => go('tables')}>
          See the deserved tables
        </button>
      </section>

      <section className="view" style={{ borderTop: '1px solid #1b2a25' }}>
        <div className="callout">
          <div className="tag">The finding that surprised us</div>
          <h2 style={{ maxWidth: 900 }}>
            Not one of 426 players is a measurably better finisher than average.
          </h2>
          <div className="grid-3" style={{ marginTop: 34 }}>
            <div>
              <div className="figure">99.6%</div>
              <p className="dim" style={{ marginTop: 10, fontSize: 14.5, lineHeight: 1.6 }}>
                of the spread in goals-minus-xG is what pure chance alone would produce.
              </p>
            </div>
            <div>
              <div className="figure">0 / 426</div>
              <p className="dim" style={{ marginTop: 10, fontSize: 14.5, lineHeight: 1.6 }}>
                players survive a correction for testing hundreds at once. Not
                Suárez, in the season he won the Pichichi.
              </p>
            </div>
            <div>
              <div className="figure">r = 0.08</div>
              <p className="dim" style={{ marginTop: 10, fontSize: 14.5, lineHeight: 1.6 }}>
                correlation between a player's finishing in one half of their
                shots and the other. Essentially none.
              </p>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
