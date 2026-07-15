# pdf-diff-tool

Compare two versions of a technical PDF — an **original** and a **revision** —
and get a structured, human-reviewable diff: every paragraph classified as
`unchanged`, `changed`, `added`, or `removed`, grouped by document section, with
side-by-side word-level highlighting for the changed ones.

Everything runs **locally and offline**. The two AI models involved (a small
embedding model and an adjudicator LLM) are served on your own machine via
[llama.cpp](https://github.com/ggml-org/llama.cpp); no document content ever
leaves the machine.

**How it works, in one paragraph:** each PDF is broken into normalized paragraph
chunks; byte-identical chunks are matched instantly by content hash; the rest are
compared by embedding similarity to find candidate pairs; a local LLM then judges
each candidate pair ("same paragraph? did the meaning change?"); the result is
rendered as a self-contained HTML report you review in a browser. For the full
design, see [ARCHITECTURE.md](ARCHITECTURE.md); known limitations live in
[LIMITATIONS.md](LIMITATIONS.md).

---

## Getting started

### 1. Install the tool

Requires **Python 3.11**.

```sh
python3.11 -m venv .venv
.venv/bin/pip install -e ".[test]"
```

This installs the four pipeline packages and five `pdf-diff-*` commands into the
venv (each is also runnable as `python -m <package>.<module>`).

### 2. Serve the two local models

Both are OpenAI-compatible llama.cpp servers. Install llama.cpp (e.g.
`brew install llama.cpp`), then in two terminals:

```sh
# Embedder — EmbeddingGemma-300M on port 8080
llama-server -hf ggml-org/embeddinggemma-300M-GGUF --embeddings \
    --ctx-size 2048 --ubatch-size 2048 --port 8080

# Adjudicator LLM — Gemma 12B (QAT) on port 8001
llama-server --model <path-to>/gemma-12B-it-qat.gguf \
    --jinja --reasoning off -c 32768 -ngl 99 --port 8001
```

Two flags matter:

- `--ubatch-size 2048` on the embedder — must be at least the longest chunk's
  token count, or long paragraphs fail with HTTP 500.
- `--jinja` on the LLM — enables the JSON-schema-constrained output the
  adjudicator relies on.

### 3. Run a comparison — the easy way (web UI)

```sh
.venv/bin/pdf-diff-server
# → open http://127.0.0.1:8000/
```

Pick the original and revised PDFs in the browser; the app runs the whole
pipeline, streams progress, and shows the report when done. Each run's
intermediate files land in `output/stage4_runs/<run-id>/`.

### 4. Run a comparison — the CLI way (stage by stage)

The same pipeline as four explicit steps, useful for scripting or inspecting the
intermediate artifacts:

```sh
OUT=output

# Stage 1 — ingest both PDFs into chunk stores
.venv/bin/pdf-diff-ingest original.pdf --doc-id orig --out $OUT
.venv/bin/pdf-diff-ingest revision.pdf --doc-id rev  --out $OUT

# Stage 2 — hash-match, embed the rest, pair by similarity
.venv/bin/pdf-diff-score orig rev \
    --backend api --no-api-key --api-base-url http://127.0.0.1:8080/v1 \
    --embedding-model ggml-org/embeddinggemma-300M-GGUF --embeddinggemma \
    --store $OUT --out $OUT

# Stage 3 — LLM adjudication of every uncertain pair
.venv/bin/pdf-diff-adjudicate orig rev \
    --api-base-url http://127.0.0.1:8001/v1 --store $OUT --out $OUT

# Stage 4 — render the reviewable HTML report
.venv/bin/pdf-diff-report $OUT/orig__rev.diff.json --store $OUT -o $OUT/report.html
```

Open `output/report.html` in a browser. Every command accepts `--help`.

Re-runs are cheap: embeddings are cached by content hash
(`output/embeddings_cache/`) and LLM verdicts by package content
(`output/verdict_cache/`), so only genuinely new text costs model time.

### 5. Try it on the bundled sample

`test_samples/` contains two versions of a specification
(`sample-v2.3.pdf` → `sample-v2.4.pdf`) with a documented ground truth
(`test_samples/changes.md`) — substitute those paths in step 3 or 4 to see a
known-answer comparison.

---

## Running the tests

```sh
.venv/bin/pytest -q
```

The suite (~360 tests) includes live tests against both model servers; those
**skip cleanly** (with an actionable message) if a server is down. A full run
with both servers up takes a few minutes; `-m "not slow"` skips the long
stress/performance tests.

## Troubleshooting

- **`pip`/`pytest` crash mentioning `pyexpat` (macOS/Homebrew):** prefix commands
  with `DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib`.
- **HTTP 500 from the embedder on long paragraphs:** raise `--ubatch-size` (see
  step 2).
- **Stage 3 fails with invalid JSON from the model:** make sure the LLM server
  was started with `--jinja`.

## Repository layout

```
stage1_ingestion/     Stage 1 — PDF → normalized, hashed paragraph chunks
stage2_scoring/       Stage 2 — hash match + embedding similarity + pairing
stage3_adjudication/  Stage 3 — LLM verdict per uncertain pair, final diff
stage4_review/        Stage 4 — HTML report + local web app
tests/                Stage-1 unit tests + stress/robustness harness
test_samples/         sample PDF pair + ground-truth change log
```

Each stage package has its own README with per-module detail;
[ARCHITECTURE.md](ARCHITECTURE.md) covers the design end to end.
