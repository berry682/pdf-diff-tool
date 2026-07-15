"""Stage 3 — LLM adjudication of the uncertain cases Stage 2 deferred.

Consumes a Stage-2 :class:`stage2_scoring.types.ScoringResult` (its ``verify``/``select``
packages are self-contained — they carry the full source and candidate text), asks
a local OpenAI-compatible chat model (Gemma) to resolve each one, and merges the
verdicts with the Stage-2 final buckets into a single :class:`AdjudicationResult`.

Final label vocabulary: ``unchanged`` / ``changed`` / ``added`` / ``removed``.
Stage 2 auto-labels nothing but exact-hash ``unchanged``; every non-exact match is
the LLM's call here (a textual edit the model judges meaning-preserving lands in
``unchanged``).
"""
