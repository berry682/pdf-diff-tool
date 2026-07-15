# stage1_ingestion (Stage 1 — ingestion)

Converts a PDF into a store of normalized, section-tagged paragraph chunks.

## Pipeline stages (in order)

| # | Stage | Module |
|---|-------|--------|
| 1 | Extract raw text blocks from each page | `extraction.extract_blocks` |
| 2 | Sort blocks into reading order | `reading_order.order_blocks` |
| 3 | Remove running headers / footers | `furniture.remove_furniture` |
| 4 | NFKC, dehyphenation, typographic folding, whitespace collapse | `normalization.normalize_blocks` |
| 5 | Classify headings; assign `section_path` to body blocks | `structure.tag_sections` |
| 6 | Merge consecutive body blocks into paragraph chunks | `chunking.chunk_paragraphs` |
| 7 | Attach SHA-256 content hash to each chunk | `hashing.add_hashes` |
| 8 | Write `{doc_id}.chunks.jsonl` and `{doc_id}.manifest.json` | `store.save_document` |

## Run

```sh
python -m stage1_ingestion.pipeline path/to/doc.pdf \
    --doc-id my-doc \
    --out output/dir
```

Optional flags (all default to values from `PipelineConfig`):

| Flag | Default | Description |
|------|---------|-------------|
| `--min-page-fraction F` | `0.5` | Furniture detection threshold |
| `--heading-size-ratio R` | `1.15` | Heading font-size multiplier |
| `--gap-ratio R` | `1.5` | Paragraph-gap threshold multiplier |
| `--no-merge-across-pages` | off | Disable cross-page paragraph merging |
