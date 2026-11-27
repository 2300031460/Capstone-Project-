// The expected goals model, running in the browser.
//
// The model is a gradient-boosted ensemble exported as flat arrays. Walking
// the trees directly is about forty lines; the alternative was onnxruntime-web,
// which costs roughly 10 MB of WebAssembly to do the same job. The export is
// verified against scikit-learn to 1.2e-07 before it ships.
//
// XGBoost compares split thresholds in float32, so Math.fround is load-bearing:
// without it, shots sitting exactly on a boundary take the wrong branch.

export const GOAL_X = 120;
export const GOAL_Y = 40;
const POST_A = 36;
const POST_B = 44;
const GOAL_WIDTH = 8;

/** Angle in radians subtended at (x, y) by the two goalposts. */
export function shotAngle(x, y) {
  const a = Math.hypot(GOAL_X - x, y - POST_A);
  const b = Math.hypot(GOAL_X - x, y - POST_B);
  if (a === 0 || b === 0) return 0;
  const cos = (a * a + b * b - GOAL_WIDTH * GOAL_WIDTH) / (2 * a * b);
  return Math.acos(Math.max(-1, Math.min(1, cos)));
}

export function distanceToGoal(x, y) {
  return Math.hypot(GOAL_X - x, y - GOAL_Y);
}

/** Evaluate the ensemble on one feature vector. */
export function predict(model, features) {
  let margin = model.base_margin;
  for (const tree of model.trees) {
    let i = 0;
    while (tree.f[i] !== -1) {
      const v = features[tree.f[i]];
      if (v === null || v === undefined || Number.isNaN(v)) {
        i = tree.d[i] ? tree.l[i] : tree.r[i];
      } else {
        i = Math.fround(v) < Math.fround(tree.t[i]) ? tree.l[i] : tree.r[i];
      }
    }
    margin += tree.t[i];
  }
  return 1 / (1 + Math.exp(-margin));
}

/**
 * Score a described chance.
 * `shot` uses pitch coordinates: x runs 0-120 towards goal, y runs 0-80.
 */
export function scoreShot(model, shot) {
  const { x, y, defenders, nearest, keeperOffLine, header, firstTime, pressure } = shot;
  const vector = [
    distanceToGoal(x, y),
    shotAngle(x, y),
    Math.abs(y - GOAL_Y),
    defenders,
    nearest,
    keeperOffLine,
    header ? 1 : 0,
    firstTime ? 1 : 0,
    pressure ? 1 : 0,
  ];
  return predict(model, vector);
}

/** Exact Poisson-binomial: P(exactly k goals) from a list of shot xG values. */
export function poissonBinomial(probs) {
  let pmf = [1];
  for (const p of probs) {
    const next = new Array(pmf.length + 1).fill(0);
    for (let k = 0; k < pmf.length; k++) {
      next[k] += pmf[k] * (1 - p);
      next[k + 1] += pmf[k] * p;
    }
    pmf = next;
  }
  return pmf;
}

/** Win / draw / loss probabilities from two teams' shot xG values. */
export function outcomeProbabilities(homeXg, awayXg) {
  const h = poissonBinomial(homeXg);
  const a = poissonBinomial(awayXg);
  let home = 0, draw = 0, away = 0;
  for (let i = 0; i < h.length; i++) {
    for (let j = 0; j < a.length; j++) {
      const p = h[i] * a[j];
      if (i > j) home += p;
      else if (i === j) draw += p;
      else away += p;
    }
  }
  return { home, draw, away };
}

/** Columnar JSON (parallel arrays) back into objects. */
export function fromColumnar(payload) {
  const { columns, rows } = payload;
  return rows.map((row) => {
    const o = {};
    columns.forEach((c, i) => { o[c] = row[i]; });
    return o;
  });
}
