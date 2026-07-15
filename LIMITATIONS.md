# Known limitations & failure points

A running trace of the tool's known limitations, edge cases, and latent risks —
kept as a checklist for later hardening. Last reviewed: **2026-07-15**
(pre-ship audit; all four stages built and live-tested).

Severity legend: 🔴 correctness risk · 🟡 robustness / operational · ⚪ by-design
limitation (not a bug, but a consumer must know it).

---

## Stage 1 — ingestion (`stage1_ingestion/`)

### 🔴 Chunk-boundary instability around a specific section
A section (~§4.3 in the sample fixture) chunks unstably across versions, which
can produce spurious add/remove pairs. Documented against the `test_samples/`
fixture (v2.3 → v2.4). Any fix must preserve chunk-hash stability elsewhere —
boundary changes alter content hashes and would require re-checking the Stage-2
floor calibration.

### 🔴 Dehyphenation false-drop
A compound hyphen wrapped at a line end is dropped when neither half is in the
compound prefix/suffix allowlists (`stage1_ingestion/normalization.py`), e.g.
`cost-\neffective` → `costeffective`. Same calibration caveat as above.

### ⚪ Same-size headings cannot nest
Section nesting is inferred from font size (a LIFO stack popped on
`size <= current`). Two heading levels rendered at the *same* font size — e.g.
"1 Introduction" and "1.1 Purpose" both at 11 pt — become siblings, not
parent/child. Affects only `section_path` display/grouping, never matching.

### ⚪ Single-column reading order
`reading_order` sorts by `(page, y, x)`. Multi-column layouts will interleave
columns. Fine for the target corpus (single-column technical specs).

### ⚪ Furniture detection needs ≥ 3 pages
For 1–2-page documents the repetition threshold would classify everything as
furniture, so the stage is skipped and headers/footers leak into the chunk
stream (the far smaller harm).

---

## Stage 2 — scoring (`stage2_scoring/`)

### 🟡 `floor` is embedder-specific
The 0.60 cosine floor was calibrated for EmbeddingGemma-300M with its document
prompt, on a single fixture. Swapping embedding models requires recalibration
(`stage2_scoring/eval/`); a wrong floor silently turns true changes into
add/remove pairs (watch `changes_misbucketed_as_addremove` in the evaluator).

### ⚪ Boundary guard counts but does not act
Suspected chunk-boundary mismatches (length ratio / containment) are counted and
their pair ids recorded (`boundary_suspect_*`), but nothing re-chunks or
merge-splits them yet. The two thresholds are uncalibrated placeholders.

---

## Stage 3 — adjudication (`stage3_adjudication/`)

### 🟡 A truncated verdict aborts the package (single point of failure)
If the model's JSON reply exceeded `max_tokens` it would be cut mid-string and
raise a non-retryable `LLMResponseError`, killing the run.
- **Mitigation in place:** `max_tokens` is 1024, far above the "one short
  sentence" the prompt requests. Low probability.
- **Not yet done:** graceful degradation (retry with a higher cap, or a
  "defer to human" verdict) if it ever does truncate.

### ⚪ LLM verdicts are not bit-deterministic
Temperature 0 + the on-disk verdict cache make re-runs stable, but the model is
not guaranteed identical across cold runs. Bucket splits can shift ±1 on
borderline cases.
- **Consequence:** assert on **completeness** (every chunk in exactly one
  bucket) and clear-cut cases, *not* exact bucket counts. Tests follow this.

### ⚪ Reconciliation resolves two-package conflicts heuristically
When two packages claim the same chunk side, `stage3_adjudication/route.py`
keeps one pair and **demotes the loser's free side to an orphan** (never drops
it — completeness is preserved). Priority: pairs > orphans; among pairs
exact-hash > higher cosine > lower index; among orphans machine-certain
(`scoring`) > LLM.
- **Residual risk:** the kept pair is chosen by cosine confidence, not by the
  LLM's own certainty (the model returns no confidence score). A genuinely
  better but lower-cosine match could lose. Rare; acceptable given the inputs.

### 🟡 Local LLM latency
A few seconds per package on the 12B model; a cold run over all packages is
minutes. The verdict cache makes re-runs on unchanged packages instant.

### 🟡 No partial-result path if the LLM server dies mid-run
The run raises; completed packages survive in the verdict cache, so a re-run
resumes cheaply — but there is no partial diff output.

---

## Stage 4 — review UI (`stage4_review/`)

### ⚪ Hash-`unchanged` records carry no text
Exact-hash pairs store only indices (the two sides are byte-identical; text
lives in the Stage-1 store). Stage 4 hydrates text and `section_path` from the
store — any other consumer of `diff.json` must do the same.

### ⚪ The web app is a single-user, loopback-only tool
No authentication, in-memory job state (oldest finished jobs evicted past a
cap), uploads buffered in RAM (64 MB cap). Binding to a non-loopback host would
expose an unauthenticated pipeline runner — don't.

### ⚪ No PDF page/coordinate overlay
The report shows text chunks, not rendered page regions. Deferred.

---

## Environment / operational

### 🟡 pip/pytest crash on pyexpat (macOS/Homebrew)
On the current dev machine, commands must be prefixed with
`DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib` or pip/pytest crash importing
pyexpat. See README troubleshooting.

### 🟡 Embedder `--ubatch-size` must cover the longest chunk
`llama-server` for EmbeddingGemma needs `--ubatch-size` ≥ the longest chunk's
token count (mean pooling needs the whole sequence in one physical batch) or
long chunks return **HTTP 500**. Current setup uses `--ubatch-size 2048`.

### ⚪ Both models must be served locally for the live path
Ports: embedder `:8080`, LLM `:8001`, both keyless llama.cpp. Live tests **skip
cleanly** if a server is down (reachability-gated), so absence is silent — check
the skip messages if you expected live coverage.
