"""Adjudicate the deferred packages — one LLM call each, mapped to final changes.

For every ``verify`` / ``select`` package Stage 2 emitted, this:

1. looks the verdict up in the on-disk cache (keyed by package content + model +
   prompt version), else calls the LLM once (no batching across packages — that
   risks cross-contamination), and
2. maps the JSON verdict to one or more :class:`~stage3_adjudication.types.Change` records and a
   :class:`~stage3_adjudication.types.PackageVerdict` audit entry.

Mapping (final labels ``unchanged`` / ``changed`` / ``added`` / ``removed``):

* **verify** — not a match → the source is ``removed`` and the candidate ``added``;
  a match → one pair, ``changed`` if the meaning changed else ``unchanged``.
* **select** — choice 0 (or ``allow_none``) → the source is an orphan (``removed``
  if it is an original chunk, ``added`` if a revision chunk); a chosen candidate →
  one pair, ``changed`` / ``unchanged`` as above.

Cross-package reconciliation (a chunk claimed by two packages) is handled once, at
assembly time, in :mod:`stage3_adjudication.route` — not here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from stage2_scoring.types import KIND_SELECT, KIND_VERIFY, Candidate, LLMPackage, ScoringResult
from stage3_adjudication.config import Stage3Config
from stage3_adjudication.llm import ChatClient
from stage3_adjudication.prompts import PROMPT_VERSION, build_messages
from stage3_adjudication.types import (
    LABEL_ADDED,
    LABEL_CHANGED,
    LABEL_REMOVED,
    LABEL_UNCHANGED,
    SOURCE_LLM,
    Change,
    PackageVerdict,
)


# ---------------------------------------------------------------------------
# Verdict cache (keyed by package content + model + prompt version)
# ---------------------------------------------------------------------------

def _sanitize(name: str) -> str:
    """Make a model id safe to use as a directory name (mirrors stage2_scoring.embed)."""
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in name)


def package_signature(pkg: LLMPackage, prompt_version: str) -> str:
    """Stable content signature for a package's cache key.

    Depends only on what actually determines the verdict: the kind, the source and
    candidate *texts*, ``allow_none``, and the prompt version.  Independent of chunk
    indices / ids, so an identical case reuses its verdict across runs and doc pairs.
    """
    payload = {
        "kind": pkg.kind,
        "source_text": pkg.source_text,
        "candidate_texts": [c.text for c in pkg.candidates],
        "allow_none": pkg.allow_none,
        "prompt_version": prompt_version,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class VerdictCache:
    """A tiny on-disk verdict cache, namespaced by model id.

    Verdicts are JSON files under ``{cache_dir}/{model}/{signature}.json``.  Keeps
    re-runs cheap and stable even though the LLM is not bit-deterministic.
    """

    def __init__(self, cache_dir: str | Path, model: str) -> None:
        self._dir = Path(cache_dir) / _sanitize(model)

    def get(self, signature: str) -> dict | None:
        path = self._dir / f"{signature}.json"
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            # A corrupt/partial cache file is a miss, not a failure.
            return None

    def put(self, signature: str, verdict: dict) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"{signature}.json"
        tmp = self._dir / f"{signature}.{id(verdict)}.tmp"
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(verdict, fh, sort_keys=True, ensure_ascii=False)
        tmp.replace(path)


# ---------------------------------------------------------------------------
# One package -> its verdict
# ---------------------------------------------------------------------------

def adjudicate_package(
    pkg: LLMPackage,
    client: ChatClient,
    config: Stage3Config,
    cache: VerdictCache | None,
) -> tuple[dict, bool]:
    """Return ``(verdict, from_cache)`` for one package (cache-first)."""
    signature = package_signature(pkg, config.prompt_version)
    if cache is not None:
        cached = cache.get(signature)
        if cached is not None:
            return cached, True

    messages, schema, schema_name = build_messages(pkg)
    verdict = client.complete_json(messages, schema, schema_name)

    if cache is not None:
        cache.put(signature, verdict)
    return verdict, False


# ---------------------------------------------------------------------------
# Verdict -> Change records
# ---------------------------------------------------------------------------

def _pair(
    pkg: LLMPackage, cand: Candidate, label: str, reason: str | None, original_doc_id: str
) -> Change:
    """Build a matched-pair Change, orienting source/candidate onto orig/rev sides."""
    if pkg.source_doc_id == original_doc_id:
        oi, ot, ri, rt = pkg.source_index, pkg.source_text, cand.index, cand.text
    else:
        oi, ot, ri, rt = cand.index, cand.text, pkg.source_index, pkg.source_text
    return Change(
        label=label,
        source=SOURCE_LLM,
        original_index=oi,
        revision_index=ri,
        original_text=ot,
        revision_text=rt,
        cosine=cand.cosine,
        package_id=pkg.package_id,
        reason=reason,
    )


def _orphan(
    doc_id: str, index: int, text: str, original_doc_id: str,
    package_id: str, reason: str | None,
) -> Change:
    """Build an orphan Change: ``removed`` for an original chunk, ``added`` for revision."""
    if doc_id == original_doc_id:
        return Change(LABEL_REMOVED, SOURCE_LLM, original_index=index,
                      original_text=text, package_id=package_id, reason=reason)
    return Change(LABEL_ADDED, SOURCE_LLM, revision_index=index,
                  revision_text=text, package_id=package_id, reason=reason)


def resolve_package(
    pkg: LLMPackage, verdict: dict, original_doc_id: str
) -> list[Change]:
    """Map one package's JSON verdict to its final :class:`Change` record(s)."""
    reason = verdict.get("reason")

    if pkg.kind == KIND_VERIFY:
        cand = pkg.candidates[0]
        if not bool(verdict.get("is_match")):
            # Not the same item: original removed, revision candidate added.
            return [
                _orphan(pkg.source_doc_id, pkg.source_index, pkg.source_text,
                        original_doc_id, pkg.package_id, reason),
                _orphan(cand.doc_id, cand.index, cand.text,
                        original_doc_id, pkg.package_id, reason),
            ]
        label = LABEL_CHANGED if bool(verdict.get("meaning_changed")) else LABEL_UNCHANGED
        return [_pair(pkg, cand, label, reason, original_doc_id)]

    if pkg.kind == KIND_SELECT:
        choice = int(verdict.get("choice", 0) or 0)
        if choice <= 0 or choice > len(pkg.candidates):
            # None chosen: the source is an orphan.
            return [_orphan(pkg.source_doc_id, pkg.source_index, pkg.source_text,
                            original_doc_id, pkg.package_id, reason)]
        cand = pkg.candidates[choice - 1]
        label = LABEL_CHANGED if bool(verdict.get("meaning_changed")) else LABEL_UNCHANGED
        return [_pair(pkg, cand, label, reason, original_doc_id)]

    raise ValueError(f"unknown package kind {pkg.kind!r}")


# ---------------------------------------------------------------------------
# All packages
# ---------------------------------------------------------------------------

def adjudicate_packages(
    scoring_result: ScoringResult,
    client: ChatClient,
    config: Stage3Config,
) -> tuple[list[Change], list[PackageVerdict]]:
    """Adjudicate every verify/select package in ``scoring_result``.

    Returns ``(changes, verdicts)`` — the flat list of resolved :class:`Change`
    records (before cross-package reconciliation) and the per-package audit trail.
    Packages are processed in a deterministic order (by id) so runs are stable.
    """
    if config.prompt_version != PROMPT_VERSION:
        raise ValueError(
            f"config.prompt_version={config.prompt_version!r} does not match the "
            f"bundled prompt template version {PROMPT_VERSION!r}"
        )

    cache = (
        VerdictCache(config.verdict_cache_dir, config.llm_model)
        if config.verdict_cache_dir
        else None
    )

    packages = sorted(
        [*scoring_result.verify_packages, *scoring_result.select_packages],
        key=lambda p: p.package_id,
    )

    changes: list[Change] = []
    verdicts: list[PackageVerdict] = []
    for pkg in packages:
        verdict, from_cache = adjudicate_package(pkg, client, config, cache)
        pkg_changes = resolve_package(pkg, verdict, scoring_result.original_doc_id)
        verdicts.append(
            PackageVerdict(
                package_id=pkg.package_id,
                kind=pkg.kind,
                verdict=verdict,
                final_labels=[c.label for c in pkg_changes],
                from_cache=from_cache,
            )
        )
        changes.extend(pkg_changes)

    return changes, verdicts
