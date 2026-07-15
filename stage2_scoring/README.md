# stage2_scoring (Stage 2 — scoring)

Compares two ingested documents and confidently classifies chunks as
`unchanged` (exact-hash) / `added` / `removed`, deferring every other case to
Stage 3 as `verify` / `select` packages. Stage 2 auto-labels no non-exact
match — the LLM is the decider. Stage 2 itself calls no LLM.

## Pipeline (in order)

| # | Step | Module |
|---|------|--------|
| 1 | Load both Stage-1 chunk stores | `stage1_ingestion.store.load_document` |
| 2 | Exact, instance-aware hash match → `unchanged` + residuals | `stage2_scoring.hash_match` |
| 3 | Embed **residuals only** (behind the swappable `Embedder`) | `stage2_scoring.embed` |
| 4 | Brute-force cosine + bidirectional top-k | `stage2_scoring.similarity` |
| 5 | Floor gating, mutual-best, orphan classification, packaging | `stage2_scoring.pairing` |
| 6 | Assemble + persist the one `ScoringResult` | `stage2_scoring.route` |

## Embedder backends

Only residual chunks are embedded. The backend is chosen by
`ScoringConfig.embedder_backend` (CLI `--backend`):

| Backend | What it is | When |
|---------|-----------|------|
| `api` (default) | OpenAI-compatible `/embeddings` HTTP endpoint — **remote or local** | OpenAI, or a local server (Ollama / LM Studio / vLLM / text-embeddings-inference) |
| `local` | In-process `sentence-transformers` model, no server | run a model directly in this process |

Embedding dimension is always taken from the model/response, never hardcoded.
Vectors are cached on disk keyed by Stage-1 `content_hash` (`embedding_cache_dir`).

## Run

```sh
# Local OpenAI-compatible server (Ollama):
ollama pull embeddinggemma          # one-time
python -m stage2_scoring.pipeline orig rev \
    --backend api --no-api-key \
    --api-base-url http://localhost:11434/v1 \
    --embedding-model embeddinggemma \
    --store output --out output

# Local llama.cpp serving EmbeddingGemma (note --embeddinggemma + small batch):
#   llama-server -hf ggml-org/embeddinggemma-300M-GGUF --embeddings \
#       --ctx-size 2048 --ubatch-size 2048 --port 8080
# (--ubatch-size must be >= the longest chunk's token count: EmbeddingGemma uses
#  mean pooling, so a whole sequence must fit in one physical batch or the server
#  returns HTTP 500.)
python -m stage2_scoring.pipeline orig rev \
    --backend api --no-api-key \
    --api-base-url http://127.0.0.1:8080/v1 \
    --embedding-model ggml-org/embeddinggemma-300M-GGUF \
    --embeddinggemma --embedding-batch-size 8 \
    --store output --out output

# In-process sentence-transformers (pip install "pdf-diff-tool[local]"):
python -m stage2_scoring.pipeline orig rev \
    --backend local --embedding-model google/embeddinggemma-300m \
    --store output --out output

# Remote OpenAI:
export LLM_API_KEY=sk-...
python -m stage2_scoring.pipeline orig rev --backend api \
    --embedding-model text-embedding-3-small
```

Key flags: `--floor` (match existence), `--top-k`,
`--device` (for `--backend local`),
`--embedding-batch-size` (texts per request — lower it if a local server rejects
large batches), `--embedding-prompt 'TPL with {text}'` / `--embeddinggemma`
(wrap each text in a task prompt; EmbeddingGemma needs its document prompt).

Gating thresholds were calibrated against `test_samples/` (EmbeddingGemma + its
document prompt); see the rationale in `stage2_scoring/config.py`. `--cosine-auto` is
embedder-specific — re-calibrate it if you change embedding models.
