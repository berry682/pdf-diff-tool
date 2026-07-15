# stage3_adjudication (Stage 3 — LLM adjudication)

Resolves the uncertain cases Stage 2 deferred. Consumes a Stage-2
`ScoringResult`, asks a local OpenAI-compatible chat model (Gemma) to adjudicate
each `verify` / `select` package, and merges the verdicts with the Stage-2 final
buckets into one final diff. Packages are **self-contained** (they carry the
source and candidate text), so no Stage-1 store lookup is needed.

Final label vocabulary: **`unchanged` / `changed` / `added` / `removed`**. Stage 2
auto-labels nothing but exact-hash `unchanged`; every non-exact match is the LLM's
call here — a textual edit the model judges meaning-preserving lands in
`unchanged`, a substantive one in `changed`.

## Pipeline (in order)

| # | Step | Module |
|---|------|--------|
| 1 | Load the Stage-2 `ScoringResult` | `stage2_scoring.route.read_result` |
| 2 | One LLM call per verify/select package (cache-first), mapped to changes | `stage3_adjudication.adjudicate` |
| 3 | Merge with Stage-2 finals, reconcile, persist | `stage3_adjudication.route` |

Stage 2 → Stage 3 mapping:

- **verify** (1 candidate): not a match → source `removed` + candidate `added`; a
  match → one pair, `changed` if the meaning changed else `unchanged`.
- **select** (top-k): choice 0 → source is an orphan (`removed` if original,
  `added` if revision); a chosen candidate → one pair, `changed` / `unchanged`.

## Structured output

Verdicts use JSON-schema-constrained decoding (`response_format` of type
`json_schema`, `strict`), so the model reply is always valid JSON. Temperature 0
for near-determinism; a disk **verdict cache** (keyed by package content + model +
prompt version) keeps re-runs cheap and stable despite the LLM not being
bit-deterministic.

## Output

One bucketed JSON file `{orig}__{rev}.diff.json` — four arrays (`unchanged`,
`changed`, `added`, `removed`) of `Change` records, plus a per-package `verdicts`
audit trail and `stats`. Every `Change` carries `source`:

- `hash` — a Stage-2 exact content-hash match (machine-certain `unchanged`).
- `scoring` — a Stage-2 floor-based orphan (machine-certain `added`/`removed`).
- `llm` — resolved by the adjudicator (carries the model's `reason`).

Intended for an HTML frontend / Stage-4 human review, which can tell
machine-certain calls from adjudicated ones.

## Run

```sh
# Local llama.cpp serving Gemma (keyless, OpenAI-compatible):
#   llama-server --model gemma-4-12B-it-qat-...gguf --mmproj ...mmproj-BF16.gguf \
#       --jinja --reasoning off -c 32768 -ngl 99 --port 8001
python -m stage3_adjudication.pipeline orig rev \
    --api-base-url http://127.0.0.1:8001/v1 \
    --store output --out output

# Remote keyed API:
export LLM_API_KEY=sk-...
python -m stage3_adjudication.pipeline orig rev --api-key \
    --api-base-url https://api.openai.com/v1 --llm-model gpt-...
```

Key flags: `--scoring PATH` (explicit Stage-2 result), `--llm-model`,
`--temperature`, `--max-tokens`, `--no-cache` / `--cache-dir`, `--api-key`
(require a key; default is keyless local).

## Reuse from Stage 2

- `stage2_scoring.config.ApiClientConfig` — the same endpoint/credential block Stage 2
  uses for embeddings (base URL, key env-var *name*, timeout, retries).
- `stage3_adjudication.llm.ChatClient` mirrors `stage2_scoring.embed.ApiEmbedder`: swappable
  `HttpClient` Protocol, stdlib `urllib` default, exponential-backoff retry,
  keyless-local support — calling `/chat/completions` instead of `/embeddings`.

## Tests

`stage3_adjudication/tests/` — transport-mocked unit tests (`FakeChatClient` / `FakeHttpClient`)
plus **live** tests against the real Gemma server (skip if it is down), including a
full-chain integration (`ingest → score → adjudicate`) on `test_samples/` that
checks Stage 3 consumes exactly what Stage 2 emits. Run with the `DYLD` prefix:

```sh
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTHONPATH=. .venv/bin/pytest stage3_adjudication/tests -q
```
