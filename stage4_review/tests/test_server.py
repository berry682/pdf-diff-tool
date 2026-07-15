"""Server plumbing: the job event stream and the HTTP endpoint lifecycle.

These exercise routing, uploads, the background job, and result delivery **without
any models** by patching the orchestrator with a fake.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import stage4_review.server as srv
from stage4_review.config import Stage4Config


# --- Job / stream unit tests ------------------------------------------------

def test_stream_replays_buffered_events_then_terminates():
    job = srv.Job(id="j", run_dir=Path("."))
    job.push("ingest", "one")
    job.push("score", "two")
    job.push("ready", "done")
    phases = [ev["phase"] for ev in job.stream()]
    assert phases == ["ingest", "score", "ready"]


def test_stream_blocks_until_terminal_event_arrives():
    job = srv.Job(id="j", run_dir=Path("."))
    collected = []

    def consume():
        collected.extend(ev["phase"] for ev in job.stream())

    reader = threading.Thread(target=consume)
    reader.start()
    job.push("ingest", "one")
    job.push("ready", "done")
    reader.join(timeout=5)
    assert collected == ["ingest", "ready"]


def test_job_manager_creates_isolated_run_dir(tmp_path):
    manager = srv.JobManager(Stage4Config(work_dir=str(tmp_path / "runs")))
    job = manager.create()
    assert job.run_dir.is_dir()
    assert manager.get(job.id) is job
    assert manager.get("nope") is None


# --- HTTP integration (fake pipeline) ---------------------------------------

def _fake_run(original_pdf, revision_pdf, run_dir, *, config=None, progress=None):
    progress("ingest", "ingesting", {})
    progress("done", "done", {"stats": {}})
    return SimpleNamespace(
        html="<html>REPORT-OK</html>",
        view=SimpleNamespace(stats={"changed": 1}),
        diff_path=Path(run_dir) / "diff.json",
        run_dir=Path(run_dir),
    )


@pytest.fixture
def live_server(monkeypatch, tmp_path):
    monkeypatch.setattr(srv, "run_pipeline", _fake_run)
    config = Stage4Config(host="127.0.0.1", port=0, work_dir=str(tmp_path / "runs"))
    handler = type("_Bound", (srv._Handler,), {
        "manager": srv.JobManager(config), "config": config,
    })
    httpd = ThreadingHTTPServer((config.host, config.port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    httpd.server_close()


def _req(method, url, data=None, headers=None):
    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(request, timeout=5) as resp:
        return resp.status, resp.read()


def test_full_flow_returns_rendered_report(live_server):
    status, body = _req("POST", f"{live_server}/jobs")
    assert status == 201
    job_id = json.loads(body)["job_id"]

    for slot in ("original", "revision"):
        status, _ = _req(
            "PUT", f"{live_server}/jobs/{job_id}/upload?slot={slot}",
            data=b"%PDF-1.4 fake", headers={"Content-Type": "application/pdf"},
        )
        assert status == 200

    status, _ = _req("POST", f"{live_server}/jobs/{job_id}/run")
    assert status == 202

    for _ in range(50):
        status, body = _req("GET", f"{live_server}/jobs/{job_id}/result")
        if status == 200:
            break
        time.sleep(0.05)
    assert status == 200
    assert b"REPORT-OK" in body


def test_run_without_uploads_is_rejected(live_server):
    job_id = json.loads(_req("POST", f"{live_server}/jobs")[1])["job_id"]
    try:
        _req("POST", f"{live_server}/jobs/{job_id}/run")
        assert False, "expected HTTP 400"
    except urllib.error.HTTPError as exc:
        assert exc.code == 400


def test_unknown_job_is_404(live_server):
    try:
        _req("GET", f"{live_server}/jobs/deadbeef/result")
        assert False, "expected HTTP 404"
    except urllib.error.HTTPError as exc:
        assert exc.code == 404
