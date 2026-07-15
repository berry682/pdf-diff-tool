"""Prompt templates and JSON-verdict schemas for the Stage-3 adjudicator.

Two package kinds, two prompts:

* **verify** — one source paragraph and its single mutual-best candidate.  Ask:
  are they the same paragraph across versions (``is_match``), and if so did the
  meaning change (``meaning_changed``)?
* **select** — one source paragraph and up to *k* candidates from the other
  version.  Ask: which candidate is the counterpart (``choice`` 1..k), or none
  (``choice`` 0); and did the meaning change for the chosen one?

The verdict schemas are passed to the model as ``response_format`` json-schema so
replies are always valid JSON.  ``PROMPT_VERSION`` tags this template set; it is
folded into the config snapshot and the verdict-cache key so changing a prompt
never reuses a stale verdict.  Bump it whenever the wording or schema changes.
"""

from __future__ import annotations

from typing import Any

from stage2_scoring.types import KIND_SELECT, KIND_VERIFY, LLMPackage

PROMPT_VERSION = "v1"

_SYSTEM = (
    "You are a meticulous document-diff adjudicator. You compare paragraphs from "
    "an original technical document and its revised version to decide whether they "
    "correspond, and whether their meaning changed.\n\n"
    "Judge MEANING, not surface wording. Treat as meaning-preserving (not a change): "
    "reformatting, whitespace, punctuation, capitalization, spelling fixes, "
    "cross-reference or figure renumbering, and synonym swaps that keep the same "
    "substance. Treat as a real change: any difference in requirements, obligations, "
    "numeric values, scope, conditions, or added/removed substantive content.\n\n"
    "Be conservative about declaring two paragraphs 'the same item': only match them "
    "if they are clearly the same passage carried across the revision. Respond with "
    "ONLY the requested JSON object."
)

# --- verify -----------------------------------------------------------------

VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "is_match": {
            "type": "boolean",
            "description": "True if the two paragraphs are the same item across versions.",
        },
        "meaning_changed": {
            "type": "boolean",
            "description": (
                "True if the meaning differs. Only meaningful when is_match is true; "
                "set false when is_match is false."
            ),
        },
        "reason": {
            "type": "string",
            "description": "One short sentence justifying the decision.",
        },
    },
    "required": ["is_match", "meaning_changed", "reason"],
}


def _verify_user(pkg: LLMPackage) -> str:
    cand = pkg.candidates[0]
    return (
        "Decide whether these two paragraphs are the same item across the revision, "
        "and if so whether the meaning changed.\n\n"
        f"ORIGINAL:\n\"\"\"\n{pkg.source_text}\n\"\"\"\n\n"
        f"REVISION:\n\"\"\"\n{cand.text}\n\"\"\"\n\n"
        "If they are NOT the same item, set is_match=false (the original was removed "
        "and the revision paragraph was added). If they ARE the same item, set "
        "is_match=true and meaning_changed according to whether the substance differs."
    )


# --- select -----------------------------------------------------------------

def select_schema(n_candidates: int) -> dict[str, Any]:
    """The select verdict schema, with ``choice`` bounded to ``0..n_candidates``."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "choice": {
                "type": "integer",
                "minimum": 0,
                "maximum": n_candidates,
                "description": (
                    "The number of the candidate that is the same item as the "
                    "source paragraph, or 0 if none of them is."
                ),
            },
            "meaning_changed": {
                "type": "boolean",
                "description": (
                    "For the chosen candidate: true if the meaning differs from the "
                    "source. Ignored when choice is 0."
                ),
            },
            "reason": {
                "type": "string",
                "description": "One short sentence justifying the decision.",
            },
        },
        "required": ["choice", "meaning_changed", "reason"],
    }


def _select_user(pkg: LLMPackage) -> str:
    lines = [
        "Below is a SOURCE paragraph and several CANDIDATE paragraphs from the other "
        "version of the document. Pick the ONE candidate that is the same item as the "
        "source (its counterpart carried across the revision), or 0 if none of them "
        "is. If you pick one, also say whether its meaning changed.\n",
        f"SOURCE:\n\"\"\"\n{pkg.source_text}\n\"\"\"\n",
        "CANDIDATES:",
    ]
    for i, cand in enumerate(pkg.candidates, start=1):
        lines.append(f"{i}.\n\"\"\"\n{cand.text}\n\"\"\"")
    lines.append(
        "\nSet choice to the candidate number (1.."
        f"{len(pkg.candidates)}) or 0 for none."
    )
    return "\n".join(lines)


# --- dispatch ---------------------------------------------------------------

def build_messages(pkg: LLMPackage) -> tuple[list[dict[str, str]], dict[str, Any], str]:
    """Build ``(messages, schema, schema_name)`` for one package.

    Dispatches on ``pkg.kind``.  Raises ``ValueError`` on an unknown kind or a
    structurally invalid package (e.g. a verify package without exactly one
    candidate).
    """
    if pkg.kind == KIND_VERIFY:
        if len(pkg.candidates) != 1:
            raise ValueError(
                f"verify package {pkg.package_id!r} must have exactly 1 candidate, "
                f"got {len(pkg.candidates)}"
            )
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _verify_user(pkg)},
        ]
        return messages, VERIFY_SCHEMA, "verify_verdict"

    if pkg.kind == KIND_SELECT:
        if not pkg.candidates:
            raise ValueError(f"select package {pkg.package_id!r} has no candidates")
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _select_user(pkg)},
        ]
        return messages, select_schema(len(pkg.candidates)), "select_verdict"

    raise ValueError(f"unknown package kind {pkg.kind!r}")
