import { useEffect, useState } from 'react';
import { fromColumnar } from './lib/xg';
import Home from './views/Home';
import TryAShot from './views/TryAShot';
import Tables from './views/Tables';
import Matches from './views/Matches';
import GoalChain from './views/GoalChain';
import Findings from './views/Findings';

const VIEWS = [
  ['home', 'Overview'],
  ['shot', 'Try a shot'],
  ['tables', 'Deserved tables'],
  ['match', 'Matches'],
  ['goal', 'Goal reconstruction'],
  ['findings', 'Findings'],
];

// The shot table is 3.5 MB, and only the match explorer needs it. Everything
// else loads in well under a megabyte, so the first paint does not wait on it.
const EAGER = ['summary', 'model', 'tables', 'matches', 'goals'];

export default function App() {
  const [view, setView] = useState('home');
  const [data, setData] = useState(null);
  const [shots, setShots] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all(EAGER.map((n) => fetch(`data/${n}.json`).then((r) => {
      if (!r.ok) throw new Error(`${n}.json: ${r.status}`);
      return r.json();
    })))
      .then(([summary, model, tables, matches, goals]) => {
        setData({
          summary,
          model,
          tables: fromColumnar(tables),
          matches: fromColumnar(matches),
          goals,
        });
      })
      .catch((e) => setError(e.message));
  }, []);

  // Fetched the first time the match explorer is opened, then cached.
  useEffect(() => {
    if (view !== 'match' || shots) return;
    fetch('data/shots.json')
      .then((r) => r.json())
      .then((p) => setShots(fromColumnar(p)))
      .catch((e) => setError(e.message));
  }, [view, shots]);

  if (error) {
    return (
      <div className="loading">
        Could not load the data files ({error}).<br />
        Run <code>python scripts/10_export_web.py</code> to generate them.
      </div>
    );
  }
  if (!data) return <div className="loading">Loading…</div>;

  return (
    <>
      <header className="top">
        <div className="topbar">
          <div className="brand">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="var(--green)" strokeWidth="1.6">
              <circle cx="12" cy="12" r="9" />
              <path d="M12 3l3.2 2.6-1.2 4H10l-1.2-4L12 3z" fill="var(--green)" stroke="none" />
            </svg>
            xg-lab
          </div>
          <nav className="tabs">
            {VIEWS.map(([id, label]) => (
              <button key={id} className={view === id ? 'on' : ''} onClick={() => setView(id)}>
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="wrap">
        {view === 'home' && <Home summary={data.summary} go={setView} />}
        {view === 'shot' && <TryAShot model={data.model} />}
        {view === 'tables' && <Tables tables={data.tables} />}
        {view === 'match' && <Matches matches={data.matches} shots={shots} />}
        {view === 'goal' && <GoalChain goals={data.goals} />}
        {view === 'findings' && <Findings summary={data.summary} />}

        <footer className="foot">
          <p style={{ margin: 0, maxWidth: 720 }}>
            Data © <a href="https://github.com/statsbomb/open-data" target="_blank" rel="noreferrer">StatsBomb</a>,
            used under the StatsBomb Public Data User Agreement. Research and
            non-commercial use only. The model runs in your browser — nothing
            you enter is sent anywhere.
          </p>
          <p style={{ marginBottom: 0 }}>
            {data.summary.n_shots.toLocaleString()} shots ·{' '}
            {data.summary.n_matches.toLocaleString()} matches ·{' '}
            {data.summary.n_competitions} competitions
          </p>
        </footer>
      </main>
    </>
  );
}
