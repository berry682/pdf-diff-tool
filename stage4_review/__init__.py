"""Stage 4 — the review UI over the final diff.

Turns a Stage-3 :class:`~stage3_adjudication.types.AdjudicationResult` (plus the Stage-1 chunk
stores it references) into a human-readable, section-ordered HTML view of the
diff, and serves a small local web app that drives the whole pipeline end-to-end
from two uploaded PDFs.

The stage is split so the *rendering* half has no server dependency and works
fully offline:

* :mod:`stage4_review.worddiff` — stdlib word-level diff (side-by-side segments).
* :mod:`stage4_review.view`     — build a display :class:`~stage4_review.view.DiffView`
  (hydrate text + section paths from the Stage-1 store, group by section in
  document order).
* :mod:`stage4_review.render`   — a self-contained HTML document (inline CSS/JS).
* :mod:`stage4_review.report`   — CLI: a diff.json on disk -> a standalone report.html.
* :mod:`stage4_review.orchestrate` — drive Stage 1->2->3 in-process for two PDFs.
* :mod:`stage4_review.server`   — a zero-dependency :mod:`http.server` web app.
"""

from stage4_review.config import STAGE4_VERSION

__all__ = ["STAGE4_VERSION"]
