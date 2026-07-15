# Architecture

This document explains how pdf-diff-tool works internally — the four pipeline
stages, the data contracts between them, and the design decisions a maintainer
needs to know before changing anything. For a user-level quick start, see
[README.md](README.md); for known limitations, [LIMITATIONS.md](LIMITATIONS.md).

## Overview

A four-stage pipeline compares two versions of a technical PDF (an **original**
and a **revision**) and produces a structured, human-reviewable diff. It runs
fully **local / offline**: an embedding model and an LLM are both served on the
same machine via llama.cpp. Each stage is a self-contained package that reads the
previous stage's output file and writes its own — stages can be run, inspected,
and re-run independently.

```
PDFs ──▶ Stage 1: Ingestion ──▶ Stage 2: Scoring ──▶ Stage 3: Adjudication ──▶ Stage 4: Review UI ──▶ human
         (stage1_ingestion/)     (stage2_scoring/)    (stage3_adjudication/)    (stage4_review/)
```

The guiding split: **machines decide only what machines can decide with
certainty** (byte-identical text; text with no plausible counterpart), and every
genuinely ambiguous case is deferred to the LLM, whose call is recorded with its
reasoning for human audit.

### Data artifacts between stages

| Between | Artifact | Contents |
|---------|----------|----------|
| 1 → 2 | `{doc_id}.chunks.jsonl` + `{doc_id}.manifest.json` (one pair per document) | paragraph-level chunks with section path + content hash |
| 2 → 3 | `{orig}__{rev}.scoring.json` | exact-`unchanged` pairs, `added`/`removed` orphans, and `verify`/`select` LLM packages |
| 3 → 4 | `{orig}__{rev}.diff.json` | four final buckets (`unchanged`/`changed`/`added`/`removed`) + verdict audit trail + stats |
| 4 → human | `report.html` (or the live web page) | section-grouped, side-by-side visual diff |

All artifacts are JSON written with `sort_keys=True / ensure_ascii=False /
indent=2`; `created_at` is the only timestamp anywhere and is never folded into
a hash or score, so every stage is **deterministic given its inputs** (the LLM
verdicts being the one caveat — see Stage 3).

### External services (local, via llama.cpp)

- **Embedder** — EmbeddingGemma-300M on `http://127.0.0.1:8080/v1` (Stage 2).
- **Adjudicator LLM** — Gemma 12B QAT on `http://127.0.0.1:8001/v1` (Stage 3).

Both are keyless local OpenAI-compatible servers. The shared endpoint/credential
block (`stage2_scoring.config.ApiClientConfig`) carries the base URL, timeout,
retry count, and the **name** of the env var holding an API key — never the key
itself, which is read from the environment at call time and never serialized.

### On-disk caches

- **Embedding cache** (`output/embeddings_cache/{model+prompt}/{content_hash}.npy`)
  — keyed by chunk content hash, model id, and prompt-template fingerprint, so a
  paragraph is embedded once ever, across runs and document pairs.
- **Verdict cache** (`output/verdict_cache/{model}/{signature}.json`) — keyed by
  the package's *text content*, model, and prompt version, so re-runs re-use LLM
  verdicts and identical cases share one call even across document pairs.

---

## Stage 1 — Ingestion (`stage1_ingestion/`)

**Purpose:** turn a raw PDF into a deterministic list of normalized, hashed,
section-tagged paragraph chunks. Run once per document (twice per comparison).

**Input:** one PDF + a `doc_id`. **Output:** `{doc_id}.chunks.jsonl` +
`{doc_id}.manifest.json`. **Entry points:** `pdf-diff-ingest` /
`python -m stage1_ingestion.pipeline` / `stage1_ingestion.pipeline.ingest()`.

Inner steps, in order (one module each):

1. **Extract** (`extraction`) — pull text blocks (position, font size, bold)
   from every page via PyMuPDF `get_text("dict")`. Coordinates are kept in
   PyMuPDF's screen convention (origin top-left, y downward). The only file IO
   of the stage happens here. Domain errors (`errors.py`) wrap PyMuPDF's:
   empty / corrupt / encrypted documents raise typed exceptions.
2. **Order** (`reading_order`) — stable sort into reading order by
   `(page, round(y0), x0)`; single-column assumption.
3. **Remove furniture** (`furniture`) — drop repeating headers/footers/page
   numbers: a block whose `(digit-masked text, y-band)` key appears on
   ≥ `ceil(0.5 × pages)` distinct pages is furniture. Skipped for documents
   under 3 pages (the threshold would wipe the whole document).
4. **Normalize** (`normalization`) — NFKC fold (ligatures, full-width forms),
   line-break dehyphenation (`inter-\nnational` → `international`, with a
   compound-word allowlist that keeps real hyphens like `well-known`),
   typographic folding (curly quotes → straight, en/em dash → hyphen),
   whitespace collapse. Idempotent by construction.
5. **Tag sections** (`structure`) — classify headings (font-size ratio ≥ 1.15 ×
   median body size, short bold lines, numbered-heading pattern) and maintain a
   font-size-keyed stack to give every block its `section_path` (e.g.
   `Doc › 1 Introduction › 1.1 Purpose`).
6. **Chunk** (`chunking`) — merge consecutive body blocks into paragraph chunks
   using a per-page median-gap heuristic; a paragraph may continue across a page
   turn when both sides share a section. Heading blocks are structural markers
   and are not emitted as chunks.
7. **Hash** (`hashing`) — SHA-256 of exactly `chunk.text` (no metadata), so
   identical paragraphs hash identically across documents — the Stage-2 exact
   match key.
8. **Store** (`store`) — write chunks + manifest; `load_document` round-trips
   them exactly.

**Why chunk-level hashing matters:** every downstream decision keys on the
chunk. Chunk-boundary stability across re-pagination was a design goal (e.g.
page-break merging deliberately ignores sentence punctuation, because most page
breaks land after a sentence and would otherwise split identical text
differently in the two versions).

---

## Stage 2 — Scoring (`stage2_scoring/`)

**Purpose:** decide which chunks are identical, which are candidate matches (to
be judged by the LLM), and which are pure additions/removals — *without* an LLM.

**Input:** the two Stage-1 stores. **Output:** `{orig}__{rev}.scoring.json` (a
serialized `ScoringResult`; load with `stage2_scoring.route.read_result`).
**Entry points:** `pdf-diff-score` / `python -m stage2_scoring.pipeline` /
`stage2_scoring.pipeline.score()`.

Inner steps, in order:

1. **Exact hash match** (`hash_match`) — multiset, instance-aware: a hash
   occurring m× / n× across the sides pairs `min(m, n)` instances (in
   `(section_path, index)` order); surplus copies fall through. Matched pairs
   are final `unchanged`; everything else is a per-side **residual**.
2. **Embed residuals only** (`embed`) — never the whole document. The embedder
   sits behind a small `Embedder` protocol with two backends:
   `ApiEmbedder` (OpenAI-compatible `/embeddings` over stdlib urllib — the
   default, pointed at local llama.cpp) and `SentenceTransformerEmbedder`
   (in-process, optional `local` extra). Batched, retried with exponential
   backoff, L2-normalized, disk-cached by content hash. The embedding
   *dimension* is discovered from the response, never configured. If both
   residual sets are empty, no embedder is even constructed.
3. **Similarity** (`similarity`) — exact brute-force cosine matrix (normalize →
   matmul; no ANN/vector DB at this document scale), plus bidirectional top-k
   neighbour lists with deterministic tie-breaking.
4. **Pairing** (`pairing`) — the core matcher:
   - **Floor = existence** (calibrated `0.60` for EmbeddingGemma; see below). A
     residual whose best cross-side neighbour scores below the floor is an
     orphan: `removed` (original side) / `added` (revision side). `top_k` only
     sizes candidate lists — it never decides existence.
   - **Mutual best** (each is the other's rank-1, at/above floor) → a
     single-candidate **`verify` package** for Stage 3, with a lexical
     (token-level difflib) ratio attached as a cheap hint.
   - At/above floor but not mutual → a **`select` package** carrying the top-k
     at/above-floor candidates.
   - **No cross-package reconciliation here, by design** — a chunk may appear as
     a candidate in several packages; Stage 3 reconciles once, after verdicts.
   - A **boundary guard** (length-ratio + substring containment) counts
     suspected chunk-boundary mismatches; v1 records the count and pair ids
     only.
5. **Assemble** (`route`) — fold everything into one `ScoringResult` with a
   config snapshot and stats, and write it.

**Calibration:** `floor` is embedder-specific (cosine distributions differ per
model). The current 0.60 was calibrated against the `test_samples` fixture with
EmbeddingGemma-300M and its document prompt (`"title: none | text: {text}"` —
the CLI's `--embeddinggemma` flag). Re-check it if you swap embedding models;
`stage2_scoring/eval/` (synthetic ground truth + precision/recall evaluator,
`python -m stage2_scoring.eval.evaluate`) exists for exactly that. The
calibration signal to watch: true changes mis-bucketed as add/remove → the floor
is too high.

**Auto-labeling policy (locked):** the only thing Stage 2 finalizes for *pairs*
is exact-hash `unchanged`. Every non-exact match — however close — is the LLM's
call. (An earlier `changed_minor` cosine/lexical fast-path was removed
2026-07-02.)

---

## Stage 3 — Adjudication (`stage3_adjudication/`)

**Purpose:** resolve every deferred package with the LLM into a final label,
then assemble the complete, non-overlapping diff.

**Input:** the `.scoring.json`. **Output:** `{orig}__{rev}.diff.json` (a
serialized `AdjudicationResult`; load with `stage3_adjudication.route.read_result`).
**Entry points:** `pdf-diff-adjudicate` / `python -m stage3_adjudication.pipeline`
/ `stage3_adjudication.pipeline.adjudicate()`.

Inner steps:

1. **One LLM call per package** (`adjudicate` + `llm` + `prompts`) — no batching
   across packages (avoids cross-contamination between unrelated decisions).
   Calls are cache-first (see verdict cache above) and processed in
   deterministic package-id order. `ChatClient` mirrors `ApiEmbedder`
   (swappable `HttpClient` protocol, stdlib urllib default, exponential-backoff
   retry, keyless-local support) and requests **JSON-schema-constrained output**
   (`response_format: json_schema`, needs llama.cpp `--jinja`), so replies are
   structurally valid by construction. Decoding is temperature 0; the
   per-attempt timeout defaults to 120 s (a local 12B model can take tens of
   seconds per call).
   - **`verify`** prompt: are these two paragraphs the same item across the
     revision (`is_match`), and if so did the meaning change
     (`meaning_changed`)? Plus a one-sentence `reason`.
   - **`select`** prompt: which candidate (1..k) is the counterpart, or 0 for
     none; `meaning_changed` for the chosen one; a `reason`.
   - `PROMPT_VERSION` tags the template set and is part of both the config
     snapshot and the cache key — **bump it whenever prompt wording or schema
     changes**, or stale verdicts will be reused.
2. **Map verdicts → `Change` records** — `verify` match → one pair labeled
   `changed` / `unchanged`; `verify` non-match → source `removed` + candidate
   `added`; `select` choice → one pair; `select` none → source orphan. Every
   `Change` carries `source` (`hash` / `scoring` / `llm`) so downstream can
   gauge certainty, and LLM-sourced ones carry the model's `reason`.
3. **Merge + reconcile** (`route`) — combine adjudicated changes with the
   Stage-2 finals, then a single reconciliation pass dedupes any chunk claimed
   twice. Priority: pairs before orphans; among pairs exact-hash first, then
   descending cosine (a weaker `select` match can never evict a stronger
   `verify` one), then index; among orphans, machine-certain (`scoring`) before
   LLM. A conflicting pair's still-free side is **demoted to an orphan, never
   dropped** — the invariant is *completeness*: **every chunk lands in exactly
   one bucket** (asserted by the live full-chain test).

**Determinism caveat:** LLM verdicts are not bit-deterministic across cold runs
(temperature 0 + the verdict cache mitigate). Bucket counts on borderline cases
can shift ±1; tests therefore assert on completeness and clear-cut cases, never
on exact counts.

---

## Stage 4 — Review UI (`stage4_review/`)

**Purpose:** present the final diff to a human, grouped by document section in
reading order — and optionally drive Stages 1–3 from two PDFs picked in a
browser.

**Input:** the `.diff.json` **plus both Stage-1 stores** — hash-`unchanged`
records carry no text (the sides are byte-identical; text lives in the store)
and no record carries its `section_path`, so both are hydrated by
`(doc_id, index)`.

**Two front doors:**

- **Static report** — `pdf-diff-report` / `python -m stage4_review.report`: an
  existing diff.json → one standalone `report.html`. No server, no models.
- **Live web app** — `pdf-diff-server` / `python -m stage4_review.server`: a
  stdlib `http.server` app (deliberately **zero third-party dependencies** — no
  Flask — so it runs air-gapped) that accepts two uploads, runs Stages 1–3
  in-process per run directory (`orchestrate`), streams progress over
  Server-Sent Events, and serves the rendered report. Bound to loopback by
  default; it is a single-user local tool, not a networked service. Uploads are
  raw-body PUTs (no multipart parsing) with a size cap; jobs are held in memory
  with the oldest finished ones evicted past a cap.

**View building** (`view` + `worddiff` + `render`): hydrate text/sections from
the stores → compute word-level diff segments (difflib over
whitespace-preserving tokens, so segments rejoin losslessly) for each `changed`
pair → group items under their document section (revision side preferred;
`removed` files under its original section) ordered by reading position → render
one self-contained HTML document (inline CSS/JS, all text HTML-escaped):
summary counts, collapsible section cards, side-by-side highlighting, label +
provenance badges (`exact` / `auto` / `AI`), LLM reasons, `unchanged` behind a
toggle.

---

## Cross-cutting design decisions

- **Stages mirror each other.** Thin CLI (`main()` + console script), one
  `*Config` dataclass snapshotted into the output, deterministic given inputs,
  identical JSON conventions, a `version`/`stage` stamp. Learn one stage and you
  know the shape of all four.
- **Referencing by `(doc_id, index)`.** Chunks are identified by their Stage-1
  ordinal everywhere; packages additionally carry full text so Stage 3 never
  needs a store lookup (packages are self-contained).
- **No secrets on disk.** Configs store the *name* of the API-key env var; keys
  are read at call time and never serialized.
- **Caching is content-addressed.** Both caches key on text content (+ model +
  prompt), never on position or ids, so cache hits survive re-ingestion,
  re-ordering, and even different document pairs.
- **Stdlib-first.** Runtime dependencies are PyMuPDF and numpy only; HTTP is
  urllib; the web app is `http.server`. This is a deliberate air-gap/packaging
  constraint, not an accident.

## Testing strategy

- **Unit + integration per stage:** `tests/` (Stage 1), `stage2_scoring/tests`,
  `stage3_adjudication/tests`, `stage4_review/tests` (fully offline — the web
  app's orchestrator is faked).
- **Live tests** talk to the real local servers and **skip cleanly with an
  actionable message** when a server is down (reachability-gated session
  fixtures in `stage2_scoring/tests/conftest.py` and
  `stage3_adjudication/tests/conftest.py`). By project decision the scoring
  tests use the live embedder — there is no hash-based embedding stand-in.
- **Full-chain live test** (`stage3_adjudication/tests/test_pipeline.py::TestLiveFullChain`)
  ingests the sample PDFs and adjudicates against both real servers, asserting
  the completeness invariant.
- **Stress harness** (`tests/stress/`) — robustness, heuristic-bug regression,
  invariant, and performance suites for Stage 1 over a small real-PDF corpus;
  long runs are marked `slow`.
- **Test doubles:** `FakeChatClient` / fake `HttpClient`s for mechanical edges
  (retry, batching, envelope errors); a deterministic synthetic-revision
  generator + precision/recall evaluator in `stage2_scoring/eval/`.

## Extension points a maintainer will likely touch

- **Swap the embedding model:** implement nothing — point `--embedding-model` /
  `--api-base-url` at the new server (or use `--backend local`), then
  **recalibrate `floor`** with `stage2_scoring/eval/` and update the calibration
  note in `stage2_scoring/config.py`. The prompt template (if the model needs a
  task prefix) is part of the cache key, so old vectors are never wrongly
  reused.
- **Swap the adjudicator LLM:** point `--api-base-url` at it; keep
  JSON-schema-constrained output working (llama.cpp needs `--jinja`). The
  verdict cache is namespaced by model id.
- **Change a prompt:** edit `stage3_adjudication/prompts.py` **and bump
  `PROMPT_VERSION`** (the config default must match, or the pipeline refuses to
  run — a deliberate guard).
- **Emit headings as diffable content:** remove the `is_heading` skip in
  `stage1_ingestion/chunking.py` (documented there).
- **Act on boundary suspects:** Stage 2 already counts and ids them
  (`boundary_suspect_*`); v2 could re-chunk or merge-split flagged pairs before
  packaging.

## Appendix — pipeline diagram

```mermaid
flowchart TD
    A[Original PDF] --> S1
    B[Revision PDF] --> S1

    subgraph S1[Stage 1 · Ingestion]
        direction TB
        S1a[Extract blocks] --> S1b[Order + strip furniture]
        S1b --> S1c[Normalize] --> S1d[Tag sections]
        S1d --> S1e[Chunk paragraphs] --> S1f[Hash + store]
    end

    S1 -->|chunks.jsonl ×2| S2

    subgraph S2[Stage 2 · Scoring]
        direction TB
        S2a[Exact hash match] --> S2b[Embed residuals]
        S2b --> S2c[Cosine + top-k] --> S2d[Floor + mutual-best pairing]
        S2d --> S2e[Orphans: added/removed] & S2f[Packages: verify/select]
    end

    EMB[(Embedder :8080)] -. vectors .-> S2b
    S2 -->|scoring.json| S3

    subgraph S3[Stage 3 · Adjudication]
        direction TB
        S3a[LLM call per package] --> S3b[Map verdicts to labels]
        S3b --> S3c[Merge + reconcile]
    end

    LLM[(Adjudicator LLM :8001)] -. verdicts .-> S3a
    S3 -->|diff.json: unchanged/changed/added/removed| S4

    subgraph S4[Stage 4 · Review UI]
        direction TB
        S4a[Hydrate text + sections] --> S4b[Word diff]
        S4b --> S4c[Group by section] --> S4d[Render HTML]
    end

    S4 --> OUT[Section-grouped HTML diff]
```
