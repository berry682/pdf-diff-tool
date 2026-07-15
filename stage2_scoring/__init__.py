"""Stage 2 — scoring.

Consumes two already-ingested documents (Stage-1 chunk stores), finalizes the
*machine-certain* diff cases (exact-hash ``unchanged``; below-floor ``added`` /
``removed`` orphans), and packages every other case for Stage 3 as ``verify`` /
``select`` LLM packages.  Stage 2 itself never calls an LLM.

Public surface is assembled across the modules listed in the package README;
this ``__init__`` deliberately stays empty of re-exports so each module can be
imported in isolation (matches the ``stage1_ingestion`` package style).
"""
