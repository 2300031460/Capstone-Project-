export default function Findings({ summary }) {
  const models = summary.models || [];
  const t = summary.threshold_demo || {};
  const fin = summary.finishing || {};
  const curve = summary.curve || [];

  const named = (n) => models.find((m) => m.model === n);
  const ours = named('xgboost + isotonic');
  const sb = named('StatsBomb xG (reference)');
  const noff = named('xgboost (no freeze frame)');

  return (
    <section className="view">
      <h2>What the data actually says</h2>
      <p className="sub">
        Every comparison below carries a confidence interval from a bootstrap
        that resamples whole matches. Two of these results changed meaning once
        the interval was computed.
      </p>

      <div className="callout" style={{ marginBottom: 26 }}>
        <div className="tag">The central result</div>
        <h2 style={{ maxWidth: 880 }}>
          Richer data beats more data, and it is not close.
        </h2>
        <p className="sub" style={{ marginTop: 18, marginBottom: 26 }}>
          Knowing where the defenders and the goalkeeper stood is worth more
          than a five-fold increase in the number of matches you train on. An
          event-only model given 28,000 shots is beaten by a freeze-frame model
          given 5,000.
        </p>
        {curve.length > 0 && (
          <div className="tbl-scroll" style={{ maxWidth: 620 }}>
            <table>
              <thead>
                <tr>
                  <th className="num">Training shots</th>
                  <th className="num">Event data only</th>
                  <th className="num">With freeze frames</th>
                </tr>
              </thead>
              <tbody>
                {curve.map((r) => (
                  <tr key={r.n_train}>
                    <td className="num">{r.n_train.toLocaleString()}</td>
                    <td className="num">{r['event data only'].toFixed(5)}</td>
                    <td className="num pos">{r['full (with freeze frame)'].toFixed(5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <h3 style={{ marginTop: 34 }}>How the model compares</h3>
      <p className="sub">
        Out-of-fold, grouped by match, on 37,488 non-penalty shots. StatsBomb's
        own production values are the reference.
      </p>
      <div className="tbl-scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Brier</th>
              <th className="num">Calibration error</th>
              <th className="num">Cal. slope</th>
              <th className="num">AUC</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model} className={m.model.includes('StatsBomb') ? 'flag' : ''}>
                <td>{m.model}</td>
                <td className="num">{m.brier.toFixed(5)}</td>
                <td className="num">{m.ece.toFixed(4)}</td>
                <td className="num">{m.cal_slope.toFixed(3)}</td>
                <td className="num">{m.auc.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {ours && sb && (
        <p className="sub" style={{ marginTop: 16 }}>
          StatsBomb keeps a marginal edge on Brier ({sb.brier.toFixed(5)} against{' '}
          {ours.brier.toFixed(5)}, p = 0.046). Our model is substantially better
          calibrated — {ours.ece.toFixed(4)} against {sb.ece.toFixed(4)} — and its
          predictions sum to within five goals of the 3,569 actually scored, where
          StatsBomb's undershoot by 3.8%. For anything that adds xG up, calibration
          is the property that matters.
        </p>
      )}

      <h3 style={{ marginTop: 40 }}>Why precision, recall and F1 are missing</h3>
      <p className="sub">
        xG is a probability, not a class. Only 1.8% of shots score above 0.5, so
        thresholding there labels almost everything "no goal":{' '}
        <strong>{(t.accuracy * 100).toFixed(1)}% accuracy</strong> with an F1 of{' '}
        <strong>{t.f1?.toFixed(3)}</strong> and recall of{' '}
        <strong>{t.recall?.toFixed(3)}</strong>. Those numbers describe the
        threshold, not the model. We compute them once to document the failure.
      </p>

      <h3 style={{ marginTop: 40 }}>Finishing skill is not measurable</h3>
      <div className="grid-3" style={{ marginTop: 18 }}>
        <div className="card">
          <div className="figure">{((fin.variance_ratio ?? 0) * 100).toFixed(1)}%</div>
          <p className="dim" style={{ marginTop: 10 }}>
            of the observed spread in goals-minus-xG is what pure binomial chance
            produces on its own.
          </p>
        </div>
        <div className="card">
          <div className="figure">{fin.n_significant_fdr ?? 0} / {fin.n_players ?? 0}</div>
          <p className="dim" style={{ marginTop: 10 }}>
            players survive correction for testing hundreds at once. The{' '}
            {fin.n_significant ?? 0} that look significant uncorrected is what
            chance alone predicts.
          </p>
        </div>
        <div className="card">
          <div className="figure">r = {(fin.reliability?.correlation ?? 0).toFixed(2)}</div>
          <p className="dim" style={{ marginTop: 10 }}>
            split-half reliability. A player's finishing in one half of their
            shots barely predicts the other half.
          </p>
        </div>
      </div>
      <p className="sub" style={{ marginTop: 18 }}>
        This does not prove finishing ability is a myth. It proves one season of
        data cannot detect it — a different and more useful claim.
      </p>

      <h3 style={{ marginTop: 40 }}>Pressure changes selection, not conversion</h3>
      <p className="sub">
        Shots taken while losing in the 80th minute or later: 201 goals scored
        against 201.5 expected, z = −0.04. Across all thirteen game-state buckets
        nothing is significant. What does change is chance quality — teams that
        are winning take chances worth <strong>50.7% more</strong> than teams
        chasing a game. Teams under pressure shoot from worse places; they do not
        miss more from the same ones.
      </p>

      <h3 style={{ marginTop: 40 }}>Two things that did not work</h3>
      <div className="grid-2" style={{ marginTop: 18 }}>
        <div className="card">
          <h3>Boosting does not beat logistic regression</h3>
          <p style={{ marginTop: 10 }}>
            Paired difference −0.00006 Brier, p = 0.788. With the interaction
            terms engineered in, the problem is close to linear in the log-odds
            and the extra capacity buys nothing.
          </p>
        </div>
        <div className="card">
          <h3>Specialist models are worse</h3>
          <p style={{ marginTop: 10 }}>
            Separate models for headers, free kicks and open-play shots score
            0.07081 against 0.07041 unified (p &lt; 0.001). The 1,749 free kicks
            cannot support their own model.
          </p>
        </div>
      </div>
      {noff && (
        <p className="sub" style={{ marginTop: 26 }}>
          Both are reported because they are informative. A result that comes out
          flat is still a result, and dropping it is how a field convinces itself
          that every new method helps.
        </p>
      )}
    </section>
  );
}
