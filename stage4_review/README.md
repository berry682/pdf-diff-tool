# stage4_review (Stage 4 — review UI)

The human-facing end of the pipeline. Turns a Stage-3 `diff.json`
(`AdjudicationResult`) into a **section-grouped, reading-order HTML view** of the
diff, and serves a small local web app that drives Stages 1–3 end-to-end from two
PDFs you pick in the browser.

**Zero third-party dependencies** — the server is stdlib `http.server`, the report
is a single self-contained HTML document (inline CSS/JS, no CDN). It runs
air-gapped with nothing to install beyond what the earlier stages already need.

## Two front doors

### 1. Live web app (pick two PDFs, run the pipeline)

```sh
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTHONPATH=. \
    .venv/bin/python -m stage4_review.server
# → http://127.0.0.1:8000/
```

Requires the two local model servers up (embedder :8080, adjudicator :8001 — see
the repo handoff). Pick an original and a revised PDF, hit **Compare**; the page
streams progress (ingest → score → adjudicate → render) over Server-Sent Events
and then shows the report. Flags: `--host`, `--port`, `--work-dir`,
`--embed-base-url`, `--llm-base-url`.

### 2. Static report (from an existing diff.json — no server, no models)

```sh
PYTHONPATH=. .venv/bin/python -m stage4_review.report out/orig__rev.diff.json \
    --store out -o report.html
```

`--store` is where the Stage-1 chunk stores live (defaults to the diff.json's
folder); they are needed for the text of hash-`unchanged` pairs and every record's
section path. Output defaults to `{orig}__{rev}.report.html`.

## What the report shows

- Summary chips (changed / added / removed / unchanged counts).
- Diff **grouped by document section, in reading order**; each section is a
  collapsible card with per-type count badges.
- A `changed` pair is shown **side by side** with word-level highlighting
  (deletions struck on the left, insertions on the right).
- Each item is labelled with its type and a provenance badge — `exact` (hash),
  `auto` (scoring floor), or `AI` (the LLM, with its reason shown beneath).
- `unchanged` context is hidden by default behind a **Show unchanged** toggle
  (it's the bulk); Expand/Collapse-all controls the sections.

## Modules

| Module | Role | Server dep? |
|--------|------|-------------|
| `config.py` | `Stage4Config` (bind address, work dir, model endpoints) | no |
| `worddiff.py` | stdlib `difflib` word-level side-by-side segments | no |
| `view.py` | `AdjudicationResult` (+ stores) → `DiffView`: hydrate text/sections, group by section | no |
| `render.py` | `DiffView` → self-contained HTML | no |
| `report.py` | CLI: diff.json → report.html | no |
| `orchestrate.py` | drive Stage 1→2→3 in-process for two PDFs, with a progress callback | no |
| `server.py` | zero-dep `http.server` web app + SSE | — |

Section assignment: a two-sided item (`changed`/`unchanged`) and an `added` are
filed under their **revision** section; a `removed` under its **original**
section. Ordering (of sections and of items within one) follows the revision
index where present, else the original index — placing removed items sensibly
among their neighbours without needing the full pairing.

## Tests

```sh
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTHONPATH=. .venv/bin/pytest stage4_review/tests -q
```

All fast and **offline** — no models. `test_worddiff` / `test_view` /
`test_render` cover the pure rendering half; `test_server` exercises routing,
uploads, the background job, and SSE with the orchestrator patched out by a fake.
