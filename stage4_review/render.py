"""Render a :class:`~stage4_review.view.DiffView` to a self-contained HTML document.

Everything (CSS + a little JS) is inlined, no external assets or network fetches,
so a rendered report works fully offline / air-gapped and can be opened straight
from disk.  All document text is HTML-escaped.

The layout follows the agreed design: the diff is grouped **by section, in reading
order**; each section is a collapsible card whose items are labelled with their
change type; a ``changed`` pair is shown **side by side** with word-level
highlighting; ``unchanged`` context is hidden by default behind a toggle.
"""

from __future__ import annotations

import html

from stage4_review.config import STAGE4_VERSION
from stage4_review.view import DiffItem, DiffView, SectionGroup
from stage4_review.worddiff import DELETE, INSERT, Segment

# Human labels for the provenance of a call (how certain it is).
_SOURCE_BADGE = {
    "hash": ("exact", "Byte-identical content — matched by hash"),
    "scoring": ("auto", "No similar counterpart above the similarity floor"),
    "llm": ("AI", "Classified by the language model"),
}

# Human labels + ordering for the summary chips.
_LABEL_ORDER = ("changed", "added", "removed", "unchanged")


def _esc(text: str | None) -> str:
    return html.escape(text or "", quote=True)


def _render_segments(segments: list[Segment] | None, fallback: str | None) -> str:
    """Render word-diff segments to highlighted HTML; fall back to plain text."""
    if not segments:
        return _esc(fallback)
    parts: list[str] = []
    for seg in segments:
        if seg.kind == DELETE:
            parts.append(f'<span class="del">{_esc(seg.text)}</span>')
        elif seg.kind == INSERT:
            parts.append(f'<span class="ins">{_esc(seg.text)}</span>')
        else:
            parts.append(_esc(seg.text))
    return "".join(parts)


def _badges(item: DiffItem) -> str:
    label = item.label
    src_label, src_title = _SOURCE_BADGE.get(item.source, (item.source, item.source))
    chips = [f'<span class="badge badge-{label}">{_esc(label)}</span>']
    chips.append(f'<span class="badge badge-src" title="{_esc(src_title)}">{_esc(src_label)}</span>')
    if item.cosine is not None:
        chips.append(f'<span class="badge badge-cos" title="Embedding similarity">'
                     f'{item.cosine:.2f}</span>')
    return "".join(chips)


def _panel(title: str, body_html: str, css_class: str) -> str:
    return (
        f'<div class="panel {css_class}">'
        f'<div class="panel-label">{_esc(title)}</div>'
        f'<div class="panel-body">{body_html}</div>'
        f'</div>'
    )


def _render_item(item: DiffItem) -> str:
    head = f'<div class="item-head">{_badges(item)}</div>'
    reason = (
        f'<div class="reason">{_esc(item.reason)}</div>' if item.reason else ""
    )

    if item.label == "changed":
        orig = _render_segments(item.original_segments, item.original_text)
        rev = _render_segments(item.revision_segments, item.revision_text)
        body = (
            '<div class="side-by-side">'
            + _panel("Original", orig, "orig")
            + _panel("Revision", rev, "rev")
            + "</div>"
        )
    elif item.label == "added":
        body = _panel("Added in revision", _esc(item.revision_text), "rev")
    elif item.label == "removed":
        body = _panel("Removed from original", _esc(item.original_text), "orig")
    else:  # unchanged
        text = item.revision_text if item.revision_text is not None else item.original_text
        body = _panel("Unchanged", _esc(text), "same")

    return f'<div class="item item-{item.label}">{head}{body}{reason}</div>'


def _section_counts_html(section: SectionGroup) -> str:
    chips = []
    for label in _LABEL_ORDER:
        n = section.counts.get(label, 0)
        if n:
            chips.append(f'<span class="count count-{label}">{n} {label}</span>')
    return "".join(chips)


def _render_section(section: SectionGroup, index: int) -> str:
    has_changes = section.changed_count > 0
    section_class = "section" + ("" if has_changes else " unchanged-only")
    breadcrumb = ""
    if section.breadcrumb:
        breadcrumb = (
            '<span class="crumb">' + _esc(" › ".join(section.breadcrumb)) + " › </span>"
        )
    heading = _esc(section.heading)
    body = "".join(_render_item(it) for it in section.items)
    return (
        f'<section class="{section_class}" id="sec-{index}">'
        f'<header class="section-head" onclick="toggleSection(this)">'
        f'<span class="chevron">▸</span>'
        f'<span class="section-title">{breadcrumb}{heading}</span>'
        f'<span class="section-counts">{_section_counts_html(section)}</span>'
        f'</header>'
        f'<div class="section-body">{body}</div>'
        f'</section>'
    )


def _summary_chips(view: DiffView) -> str:
    totals = view.total_counts
    chips = []
    for label in _LABEL_ORDER:
        n = totals.get(label, 0)
        chips.append(
            f'<span class="chip chip-{label}"><b>{n}</b> {label}</span>'
        )
    return "".join(chips)


def render_html(view: DiffView) -> str:
    """Return a complete standalone HTML document for *view*."""
    sections_html = "".join(
        _render_section(sec, i) for i, sec in enumerate(view.sections)
    )
    title = _esc(view.doc_title or "Document diff")
    return _TEMPLATE.format(
        css=_CSS,
        js=_JS,
        title=title,
        orig=_esc(view.original_doc_id),
        rev=_esc(view.revision_doc_id),
        created=_esc(view.created_at),
        version=_esc(STAGE4_VERSION),
        summary=_summary_chips(view),
        sections=sections_html,
    )


# --- Presentation assets (inlined; no external fetches) ----------------------

_CSS = """
:root {
  --bg: #f6f7f9; --card: #ffffff; --ink: #1f2430; --muted: #6b7280;
  --line: #e5e7eb;
  --changed: #b45309; --changed-bg: #fef3c7;
  --added: #15803d;  --added-bg: #dcfce7;
  --removed: #b91c1c; --removed-bg: #fee2e2;
  --unchanged: #6b7280; --unchanged-bg: #f3f4f6;
  --del-bg: #fecdd3; --ins-bg: #bbf7d0;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.wrap { max-width: 1120px; margin: 0 auto; padding: 24px 20px 64px; }
header.top { margin-bottom: 18px; }
h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: -0.01em; }
.docline { color: var(--muted); font-size: 13px; }
.docline .arrow { margin: 0 8px; color: var(--ink); }
.meta { color: var(--muted); font-size: 12px; margin-top: 2px; }
.summary { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0; }
.chip { background: var(--card); border: 1px solid var(--line); border-radius: 999px;
        padding: 5px 12px; font-size: 13px; color: var(--muted); }
.chip b { color: var(--ink); font-weight: 700; margin-right: 2px; }
.chip-changed b { color: var(--changed); } .chip-added b { color: var(--added); }
.chip-removed b { color: var(--removed); } .chip-unchanged b { color: var(--unchanged); }
.toolbar { display: flex; align-items: center; gap: 16px; margin: 8px 0 18px;
           font-size: 13px; color: var(--muted); }
.toolbar label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
.toolbar button { font: inherit; color: var(--muted); background: var(--card);
  border: 1px solid var(--line); border-radius: 7px; padding: 4px 10px; cursor: pointer; }
.toolbar button:hover { color: var(--ink); border-color: var(--muted); }

.section { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
           margin-bottom: 12px; overflow: hidden; }
.section-head { display: flex; align-items: center; gap: 10px; padding: 12px 16px;
                cursor: pointer; user-select: none; }
.section-head:hover { background: #fafbfc; }
.chevron { color: var(--muted); font-size: 12px; transition: transform .12s ease;
           transform: rotate(90deg); width: 12px; }
.section.collapsed .chevron { transform: rotate(0deg); }
.section.collapsed .section-body { display: none; }
.section-title { font-weight: 600; flex: 1; }
.section-title .crumb { color: var(--muted); font-weight: 400; }
.section-counts { display: flex; gap: 6px; }
.count { font-size: 11px; padding: 2px 8px; border-radius: 999px; white-space: nowrap; }
.count-changed { color: var(--changed); background: var(--changed-bg); }
.count-added { color: var(--added); background: var(--added-bg); }
.count-removed { color: var(--removed); background: var(--removed-bg); }
.count-unchanged { color: var(--unchanged); background: var(--unchanged-bg); }
.section-body { padding: 4px 16px 14px; border-top: 1px solid var(--line); }

.item { padding: 14px 0; border-bottom: 1px dashed var(--line); }
.item:last-child { border-bottom: 0; }
.item-head { display: flex; gap: 6px; margin-bottom: 8px; }
.badge { font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 6px;
         text-transform: uppercase; letter-spacing: .03em; }
.badge-changed { color: var(--changed); background: var(--changed-bg); }
.badge-added { color: var(--added); background: var(--added-bg); }
.badge-removed { color: var(--removed); background: var(--removed-bg); }
.badge-unchanged { color: var(--unchanged); background: var(--unchanged-bg); }
.badge-src { color: var(--muted); background: var(--unchanged-bg); }
.badge-cos { color: var(--muted); background: var(--unchanged-bg); font-weight: 500;
             text-transform: none; }

.side-by-side { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 720px) { .side-by-side { grid-template-columns: 1fr; } }
.panel { border: 1px solid var(--line); border-radius: 9px; overflow: hidden; }
.panel-label { font-size: 11px; text-transform: uppercase; letter-spacing: .04em;
  color: var(--muted); padding: 6px 10px; background: #fafbfc; border-bottom: 1px solid var(--line); }
.panel-body { padding: 10px 12px; white-space: pre-wrap; word-break: break-word; }
.panel.orig { border-left: 3px solid var(--removed); }
.panel.rev  { border-left: 3px solid var(--added); }
.panel.same { border-left: 3px solid var(--line); color: #374151; }
.del { background: var(--del-bg); text-decoration: line-through; border-radius: 3px; }
.ins { background: var(--ins-bg); border-radius: 3px; }
.reason { margin-top: 8px; font-size: 13px; color: var(--muted); font-style: italic;
          padding-left: 10px; border-left: 2px solid var(--line); }

body.hide-unchanged .item-unchanged { display: none; }
body.hide-unchanged .section.unchanged-only { display: none; }
"""

_JS = """
function toggleSection(head){ head.parentElement.classList.toggle('collapsed'); }
function setAll(collapsed){
  document.querySelectorAll('.section').forEach(function(s){
    s.classList.toggle('collapsed', collapsed);
  });
}
document.addEventListener('DOMContentLoaded', function(){
  var cb = document.getElementById('toggle-unchanged');
  function apply(){ document.body.classList.toggle('hide-unchanged', !cb.checked); }
  cb.addEventListener('change', apply); apply();
});
"""

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — diff</title>
<style>{css}</style>
</head>
<body class="hide-unchanged">
<div class="wrap">
  <header class="top">
    <h1>{title}</h1>
    <div class="docline">
      <span>original: <b>{orig}</b></span><span class="arrow">→</span>
      <span>revision: <b>{rev}</b></span>
    </div>
    <div class="meta">generated {created} · stage4 v{version}</div>
    <div class="summary">{summary}</div>
    <div class="toolbar">
      <label><input type="checkbox" id="toggle-unchanged"> Show unchanged</label>
      <button type="button" onclick="setAll(false)">Expand all</button>
      <button type="button" onclick="setAll(true)">Collapse all</button>
    </div>
  </header>
  <main>{sections}</main>
</div>
<script>{js}</script>
</body>
</html>
"""
