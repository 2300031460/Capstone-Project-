# xg-lab frontend

React + Vite. Static build, no server and no database: every table, match and
shot map is precomputed by the Python pipeline, and the expected goals model
runs in the visitor's browser.

## Running it

The data files are generated, not committed. Produce them first:

```bash
python ../scripts/10_export_web.py
```

Then:

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # -> dist/
```

## How it fits together

`public/data/` holds the pipeline's output:

| File | Size | Loaded |
|---|---|---|
| `model.json` | 120 KB | on first paint |
| `summary.json` | 6 KB | on first paint |
| `tables.json` | 6 KB | on first paint |
| `matches.json` | 158 KB | on first paint |
| `goals.json` | 342 KB | on first paint |
| `shots.json` | 3.5 MB | only when the match explorer is opened |

`src/lib/xg.js` walks the gradient-boosted trees directly. ONNX was the
obvious route and is deliberately not used: onnxruntime-web costs around 10 MB
of WebAssembly to evaluate a few hundred shallow trees. The export is verified
against scikit-learn to 1.2e-07 before it ships, and `scripts/05_export.py`
refuses to write a model that disagrees.

XGBoost compares split thresholds in float32, so `Math.fround` in the tree walk
is load-bearing rather than decorative — without it, shots sitting on a split
boundary take the wrong branch.

## Deploying

Static output, so anything that serves files works. On Vercel, point the
project at this directory; `vercel.json` sets the build and adds immutable
caching for `/data/`.

**Before going public**, read the StatsBomb Public Data User Agreement: it
requires attribution with their logo and restricts commercial use. The footer
carries the attribution; the logo is your responsibility to add.
