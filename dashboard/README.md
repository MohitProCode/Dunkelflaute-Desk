# dunkelflaute-desk dashboard (React + Tailwind)

Static dashboard over pipeline outputs. It serves pre-generated JSON from
`public/data/` (written by `python -m research.export_dashboard`); there is no
backend and no live querying.

```bash
cd dashboard
npm install
npm run dev      # http://localhost:5173
npm run build    # typecheck (tsc) + production build into dist/
```

Regenerate the data bundle after re-running the pipeline:

```bash
python -m research.export_dashboard   # or: make dashboard-data
```

Every number on screen comes from `results/` + gold marts. The header badge
shows the data provenance (`SYNTHETIC DATA` vs `LIVE DATA`) and window.
