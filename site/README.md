# OPTScientist project homepage

Public URL: **https://lzz-z.github.io/Optscientist/**

An English static research page with responsive layouts, a paired-seed BPB/CORE chart, an optimizer DSL browser, and a downloadable experimental snapshot. No frontend build, package installation, external fonts, analytics, or external scripts are needed.

## Preview

From the repository root:

```bash
python -m http.server 8080 --directory site
```

Open `http://localhost:8080`. Use an HTTP server rather than opening the HTML file directly, since interactive components fetch `data/research.json`.

## Update research data

From a checkout with access to the full local research artifacts:

```bash
python tools/export_homepage_data.py --research-root /path/to/research/Optscientist
```

The exporter allowlists result fields, checks completion, and copies three DSL artifacts. It does not export checkpoints, private configuration, raw reviews, or full logs. Edit the dated narrative and the static fallback tables in `index.html` and `PROTOCOL.md` when changing the experiment cohort. Recheck them against `data/research.json`.

Only `site/` is uploaded by `.github/workflows/pages.yml`. GitHub Pages must use **GitHub Actions** as its build source. A push touching `site/` or the workflow on `main` triggers deployment. The workflow can also be run manually. Asset links are relative to support the `/Optscientist/` project path.

## Before publishing changes

- Verify displayed measurements and experimental scope against the JSON and protocol notes.
- Preview at desktop and mobile widths, and check for horizontal page overflow.
- Check both chart metrics, all three DSL choices, copy/download, and internal links.
- Check browser console and network failures; retain static result tables as a no-JavaScript fallback.
- Keep claims tied to the actual optimizer variant and recipe. Do not combine historical and current search cohorts.

The formal paper title, author list, affiliations, and paper links are intentionally absent until supplied by the project owner.
