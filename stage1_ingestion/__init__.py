"""Stage 1 — ingestion: PDF → normalized, section-tagged, hashed paragraph chunks.

The canonical ``PIPELINE_VERSION`` (stamped into every manifest) lives in
:mod:`stage1_ingestion.pipeline`; this ``__init__`` deliberately stays empty of
re-exports so each module can be imported in isolation.
"""
