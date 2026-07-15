"""A zero-dependency local web app for Stage 4.

Built on the standard library's :mod:`http.server` (no Flask, no third-party
packages) so it installs and runs air-gapped with nothing to fetch.  It lets you
pick two PDFs in the browser, runs the whole pipeline (Stages 1-3) against the
local models, streams progress, and shows the section-grouped diff report.

Flow (all endpoints JSON/raw, so there is no multipart parsing):

    GET  /                          the upload page
    POST /jobs                      create a run -> {"job_id": ...}
    PUT  /jobs/{id}/upload?slot=..  raw PDF bytes (slot = original|revision)
    POST /jobs/{id}/run             start the pipeline in a background thread
    GET  /jobs/{id}/events          Server-Sent-Events progress stream
    GET  /jobs/{id}/result          the rendered diff HTML (once ready)

Run it (note the env prefix the rest of the repo needs):

    DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTHONPATH=. \\
        .venv/bin/python -m stage4_review.server

Then open http://127.0.0.1:8000/.  Bound to loopback by default: it is a
single-user local tool that drives local models, not a networked service.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from stage4_review.config import Stage4Config
from stage4_review.orchestrate import run_pipeline

# Progress phases that end an SSE stream.  ``run_pipeline`` itself emits a
# non-terminal "done"; the worker emits "ready" only after the HTML is stored, so
# a client that navigates to /result on "ready" always finds it there.
_TERMINAL_PHASES = frozenset({"ready", "error"})

_SLOT_FILENAME = {"original": "original.pdf", "revision": "revision.pdf"}

# In-memory jobs kept per process.  Each finished job retains its rendered HTML,
# so a long-lived server would otherwise grow without bound; oldest *finished*
# jobs are evicted past this cap (their run directories stay on disk).
_MAX_JOBS = 32


@dataclass
class Job:
    """In-memory state for one comparison run (single-user, one process)."""

    id: str
    run_dir: Path
    events: list[dict] = field(default_factory=list)
    terminal: bool = False
    result_html: str | None = None
    started: bool = False
    _cond: threading.Condition = field(default_factory=threading.Condition)

    def push(self, phase: str, message: str, detail: dict | None = None) -> None:
        with self._cond:
            self.events.append({"phase": phase, "message": message,
                                "detail": detail or {}})
            if phase in _TERMINAL_PHASES:
                self.terminal = True
            self._cond.notify_all()

    def stream(self):
        """Yield events in order, replaying any already buffered, until terminal."""
        idx = 0
        while True:
            with self._cond:
                while idx >= len(self.events) and not self.terminal:
                    self._cond.wait(1.0)
                pending = self.events[idx:]
                idx += len(pending)
                terminal = self.terminal
            for event in pending:
                yield event
            if terminal:
                return


class JobManager:
    """Creates run directories and owns the live jobs."""

    def __init__(self, config: Stage4Config):
        self.config = config
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self) -> Job:
        job_id = uuid.uuid4().hex
        run_dir = Path(self.config.work_dir) / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(id=job_id, run_dir=run_dir)
        with self._lock:
            self._jobs[job_id] = job
            # Evict the oldest finished jobs beyond the cap (dict preserves
            # insertion order, so iteration is oldest-first).
            if len(self._jobs) > _MAX_JOBS:
                for jid, old in list(self._jobs.items()):
                    if len(self._jobs) <= _MAX_JOBS:
                        break
                    if old.terminal:
                        del self._jobs[jid]
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(self, job: Job) -> None:
        """Launch the pipeline for *job* in a daemon thread (idempotent)."""
        with self._lock:
            if job.started:
                return
            job.started = True
        threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def _run(self, job: Job) -> None:
        orig = job.run_dir / _SLOT_FILENAME["original"]
        rev = job.run_dir / _SLOT_FILENAME["revision"]
        try:
            outcome = run_pipeline(
                orig, rev, job.run_dir,
                config=self.config,
                progress=lambda phase, msg, detail: job.push(phase, msg, detail),
            )
            job.result_html = outcome.html
            job.push("ready", "Report ready.", {"stats": dict(outcome.view.stats)})
        except Exception as exc:  # noqa: BLE001 — surface any failure to the UI
            job.push("error", f"{type(exc).__name__}: {exc}", {})


class _Handler(BaseHTTPRequestHandler):
    # Set on the subclass by serve(); shared across requests.
    manager: JobManager = None  # type: ignore[assignment]
    config: Stage4Config = None  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    # --- Small response helpers -------------------------------------------
    def _send(self, code: int, body: bytes, content_type: str,
              extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

    def _html(self, code: int, markup: str) -> None:
        self._send(code, markup.encode("utf-8"), "text/html; charset=utf-8")

    def log_message(self, *args) -> None:  # keep the console quiet
        pass

    # --- Routing ----------------------------------------------------------
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        if not parts:
            self._html(200, _INDEX_HTML)
            return
        if parts == ["favicon.ico"]:
            self._send(204, b"", "image/x-icon")
            return
        if len(parts) == 3 and parts[0] == "jobs":
            job = self.manager.get(parts[1])
            if job is None:
                self._json(404, {"error": "unknown job"})
                return
            if parts[2] == "events":
                self._stream_events(job)
                return
            if parts[2] == "result":
                if job.result_html is None:
                    self._html(202, "<p>Report not ready yet.</p>")
                else:
                    self._html(200, job.result_html)
                return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        if parts == ["jobs"]:
            job = self.manager.create()
            self._json(201, {"job_id": job.id})
            return
        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "run":
            job = self.manager.get(parts[1])
            if job is None:
                self._json(404, {"error": "unknown job"})
                return
            missing = [s for s, name in _SLOT_FILENAME.items()
                       if not (job.run_dir / name).is_file()]
            if missing:
                self._json(400, {"error": f"missing upload(s): {', '.join(missing)}"})
                return
            self.manager.start(job)
            self._json(202, {"status": "running"})
            return
        self._json(404, {"error": "not found"})

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "upload":
            job = self.manager.get(parts[1])
            if job is None:
                self._json(404, {"error": "unknown job"})
                return
            slot = parse_qs(parsed.query).get("slot", [""])[0]
            if slot not in _SLOT_FILENAME:
                self._json(400, {"error": "slot must be 'original' or 'revision'"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
            except (TypeError, ValueError):
                self._json(400, {"error": "invalid Content-Length header"})
                return
            if length <= 0:
                self._json(400, {"error": "empty upload"})
                return
            if length > self.config.max_upload_bytes:
                self._json(413, {"error": "upload too large"})
                return
            data = self.rfile.read(length)
            (job.run_dir / _SLOT_FILENAME[slot]).write_bytes(data)
            self._json(200, {"status": "stored", "bytes": len(data)})
            return
        self._json(404, {"error": "not found"})

    # --- SSE --------------------------------------------------------------
    def _stream_events(self, job: Job) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for event in job.stream():
                payload = f"data: {json.dumps(event)}\n\n".encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # client navigated away / closed the stream


def serve(config: Stage4Config | None = None) -> None:
    """Start the blocking web server on ``config.host:config.port``."""
    if config is None:
        config = Stage4Config()
    Path(config.work_dir).mkdir(parents=True, exist_ok=True)
    handler = type("_BoundHandler", (_Handler,), {
        "manager": JobManager(config),
        "config": config,
    })
    httpd = ThreadingHTTPServer((config.host, config.port), handler)
    url = f"http://{config.host}:{config.port}/"
    print(f"Stage 4 review UI on {url}  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        httpd.server_close()


# --- The upload page (self-contained; shares the report's visual language) ---

_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PDF diff — compare two documents</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1f2430; --muted:#6b7280; --line:#e5e7eb;
          --accent:#2563eb; --added:#15803d; --removed:#b91c1c; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
    font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
  .wrap { max-width:640px; margin:0 auto; padding:56px 20px; }
  h1 { font-size:24px; margin:0 0 6px; letter-spacing:-.01em; }
  .sub { color:var(--muted); margin:0 0 28px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:22px; }
  .drop { display:block; border:1.5px dashed var(--line); border-radius:11px; padding:18px;
          margin-bottom:14px; cursor:pointer; transition:border-color .12s, background .12s; }
  .drop:hover { border-color:var(--accent); background:#fbfdff; }
  .drop .lbl { font-size:12px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); }
  .drop.orig .lbl { color:var(--removed); } .drop.rev .lbl { color:var(--added); }
  .drop .name { margin-top:5px; color:var(--muted); font-size:14px; }
  .drop.has .name { color:var(--ink); font-weight:600; }
  .drop input { display:none; }
  button.run { width:100%; margin-top:6px; padding:12px; font:inherit; font-weight:600;
    color:#fff; background:var(--accent); border:0; border-radius:10px; cursor:pointer; }
  button.run:disabled { background:#9db4e6; cursor:not-allowed; }
  .progress { margin-top:20px; display:none; }
  .progress.on { display:block; }
  .steps { list-style:none; padding:0; margin:0; }
  .steps li { padding:7px 0 7px 26px; position:relative; color:var(--muted); border-bottom:1px solid var(--line); }
  .steps li:last-child { border-bottom:0; }
  .steps li::before { content:"○"; position:absolute; left:4px; color:var(--line); }
  .steps li.active::before { content:"◐"; color:var(--accent); }
  .steps li.done::before { content:"●"; color:var(--added); }
  .steps li.active, .steps li.done { color:var(--ink); }
  .note { color:var(--muted); font-size:13px; margin-top:12px; }
  .err { color:var(--removed); font-size:14px; margin-top:12px; white-space:pre-wrap; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Compare two PDFs</h1>
  <p class="sub">Pick an original and a revised document. The pipeline ingests, scores,
     and adjudicates the differences, then shows them grouped by section.</p>
  <div class="card">
    <label class="drop orig" id="drop-orig">
      <span class="lbl">Original PDF</span>
      <div class="name">Click to choose a file…</div>
      <input type="file" accept="application/pdf" id="file-orig">
    </label>
    <label class="drop rev" id="drop-rev">
      <span class="lbl">Revised PDF</span>
      <div class="name">Click to choose a file…</div>
      <input type="file" accept="application/pdf" id="file-rev">
    </label>
    <button class="run" id="run" disabled>Compare</button>
    <div class="progress" id="progress">
      <ul class="steps">
        <li data-phase="ingest">Ingest documents</li>
        <li data-phase="score">Score &amp; pair</li>
        <li data-phase="adjudicate">Adjudicate with the model</li>
        <li data-phase="render">Build the report</li>
      </ul>
      <div class="note" id="note"></div>
      <div class="err" id="err"></div>
    </div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
const files = { original:null, revision:null };
function wireDrop(slot){
  const input = $('file-' + (slot==='original'?'orig':'rev'));
  const drop = $('drop-' + (slot==='original'?'orig':'rev'));
  input.addEventListener('change', () => {
    files[slot] = input.files[0] || null;
    drop.classList.toggle('has', !!files[slot]);
    drop.querySelector('.name').textContent = files[slot] ? files[slot].name : 'Click to choose a file…';
    $('run').disabled = !(files.original && files.revision);
  });
}
wireDrop('original'); wireDrop('revision');

const PHASES = ['ingest','score','adjudicate','render'];
function markPhase(phase){
  const li = document.querySelector('.steps li[data-phase="'+phase+'"]');
  if(!li) return;
  const idx = PHASES.indexOf(phase);
  document.querySelectorAll('.steps li').forEach((el,i)=>{
    el.classList.toggle('done', i < idx);
    el.classList.toggle('active', i === idx);
  });
}

async function put(jobId, slot, file){
  const buf = await file.arrayBuffer();
  await fetch(`/jobs/${jobId}/upload?slot=${slot}`, {
    method:'PUT', headers:{'Content-Type':'application/pdf'}, body:buf });
}

$('run').addEventListener('click', async () => {
  $('run').disabled = true;
  $('progress').classList.add('on');
  $('err').textContent = '';
  try {
    const job = await (await fetch('/jobs', {method:'POST'})).json();
    const id = job.job_id;
    await Promise.all([ put(id,'original',files.original), put(id,'revision',files.revision) ]);
    const es = new EventSource(`/jobs/${id}/events`);
    es.onmessage = (e) => {
      const ev = JSON.parse(e.data);
      if(ev.phase === 'ready'){ es.close(); window.location = `/jobs/${id}/result`; return; }
      if(ev.phase === 'error'){ es.close(); $('err').textContent = ev.message; $('run').disabled=false; return; }
      markPhase(ev.phase);
      $('note').textContent = ev.message || '';
    };
    es.onerror = () => { /* stream closed; ready/error already handled */ };
    await fetch(`/jobs/${id}/run`, {method:'POST'});
  } catch(err){
    $('err').textContent = String(err);
    $('run').disabled = false;
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    """CLI entry point (``python -m stage4_review.server`` / ``pdf-diff-server``)."""
    import argparse

    _DEFAULTS = Stage4Config()
    parser = argparse.ArgumentParser(
        prog="python -m stage4_review.server",
        description="Serve the Stage-4 PDF-diff review UI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default=_DEFAULTS.host)
    parser.add_argument("--port", type=int, default=_DEFAULTS.port)
    parser.add_argument("--work-dir", default=_DEFAULTS.work_dir,
                        help="Where per-run stores and diffs are written.")
    parser.add_argument("--embed-base-url", default=_DEFAULTS.embed_base_url,
                        help="Stage-2 embedder (EmbeddingGemma) base URL.")
    parser.add_argument("--llm-base-url", default=_DEFAULTS.llm_base_url,
                        help="Stage-3 adjudicator (Gemma) base URL.")
    args = parser.parse_args()

    serve(Stage4Config(
        host=args.host, port=args.port, work_dir=args.work_dir,
        embed_base_url=args.embed_base_url, llm_base_url=args.llm_base_url,
    ))


if __name__ == "__main__":
    main()
