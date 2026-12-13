"""FastAPI app: JSON API plus the static dashboard in web/.

Run with ``python app.py`` (or ``uvicorn app:app``). The dashboard is a plain
HTML/CSS/JS page talking to the endpoints below, so the whole product starts
with one process and no build step.
"""

from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from lab_radar.config import Settings
from lab_radar.engine import RadarEngine
from lab_radar.profiles import pack_for

_run_lock = threading.Lock()


class ProfileBody(BaseModel):
    id: str


# Size limits: a researcher's profile is a handful of papers, not a corpus. Anything
# larger is refused with a 422 instead of being written to data/user_*.json.
Short = Field(default="", max_length=200)


class DemoBody(BaseModel):
    profile: str | None = Field(default=None, max_length=80)
    reset: bool = True


class ScanBody(BaseModel):
    profile: str | None = Field(default=None, max_length=80)
    query: str | None = Field(default=None, max_length=500)
    max_results: int | None = Field(default=None, ge=1, le=50)


class DecisionBody(BaseModel):
    reason: str = Field(default="", max_length=500)
    note: str = Field(default="", max_length=500)


class PaperIn(BaseModel):
    title: str = Field(default="", max_length=500)
    abstract: str = Field(default="", max_length=6000)
    authors: list[str] = Field(default_factory=list, max_length=60)
    venue: str = Short
    year: str | int | None = None
    doi: str = Short
    arxiv_id: str = Field(default="", max_length=40)
    url: str = Field(default="", max_length=500)


class NewProfileBody(BaseModel):
    display_name: str = Short
    label: str | None = Field(default=None, max_length=80)
    role: str = Short
    field: str = Short
    query: str = Field(default="", max_length=500)
    keywords: list[str] = Field(default_factory=list, max_length=30)
    papers: list[PaperIn] = Field(default_factory=list, max_length=50)
    bibtex: str = Field(default="", max_length=200_000)
    arxiv_ids: list[str] = Field(default_factory=list, max_length=30)


class ScoreBody(BaseModel):
    profile: str | None = Field(default=None, max_length=80)
    title: str = Field(default="", max_length=500)
    abstract: str = Field(default="", max_length=6000)
    arxiv_id: str = Field(default="", max_length=40)
    authors: list[str] = Field(default_factory=list, max_length=50)


class CfpSource(BaseModel):
    name: str = Field(default="", max_length=120)
    deadline: str = Field(default="", max_length=80)
    url: str = Field(default="", max_length=500)
    pages: str = Field(default="", max_length=120)


class CfpBody(BaseModel):
    profile: str | None = Field(default=None, max_length=80)
    venue: str = Field(default="", max_length=200)
    title: str = Field(default="", max_length=500)
    scope: str = Field(default="", max_length=6000)
    sources: list[CfpSource] = Field(default_factory=list, max_length=8)


class ResolveBody(BaseModel):
    bibtex: str = Field(default="", max_length=200_000)
    arxiv_ids: list[str] = Field(default_factory=list, max_length=30)


def _public_paper(paper: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": paper.get("title", ""),
        "abstract": paper.get("abstract", ""),
        "authors": paper.get("authors", []),
        "venue": paper.get("venue", ""),
        "year": str(paper.get("year", "")),
        "doi": paper.get("doi", ""),
        "arxiv_id": paper.get("arxiv_id", ""),
        "source": paper.get("source", ""),
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.load()
    engine = RadarEngine(settings)

    app = FastAPI(
        title="Lab-Radar",
        version="0.1.0",
        description="Personal research & CFP radar: act only on real collisions.",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    @app.middleware("http")
    async def same_origin_writes(request: Request, call_next):
        """A page on another site cannot drive this radar from a visitor's browser.

        Every request that changes something (run a demo or scan, create or delete a
        profile, approve, reject) must come from this dashboard's own origin when a
        browser sends one. Tools without an Origin header (curl, the CLI, tests) pass.
        """
        # DNS rebinding: a hostile name that resolves to 127.0.0.1 still sends its own
        # Host header. Bound to loopback (the default), only loopback names are served.
        # A hosted demo names its public host(s) in LAB_RADAR_ALLOWED_HOSTS and keeps the check.
        allowed = {h.strip().lower() for h in os.environ.get("LAB_RADAR_ALLOWED_HOSTS", "").split(",") if h.strip()}
        # Always on: binding 0.0.0.0 without naming the public host serves loopback names only.
        raw_host = request.headers.get("host", "").strip().lower()
        if raw_host.startswith("["):  # [::1] or [::1]:8000
            name = raw_host[1 : raw_host.find("]")] if "]" in raw_host else raw_host
        else:
            name = raw_host.rsplit(":", 1)[0]
        # "testserver" is the name the in-process test client uses; it is a single
        # label no public DNS can hand out.
        if name not in {"127.0.0.1", "localhost", "::1", "testserver"} | allowed:
            return JSONResponse({"detail": "unknown host"}, status_code=421)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin == "null":
                # Sandboxed frames and file:// pages send "null": never this dashboard.
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
            if origin:
                parsed = urlparse(origin)
                host = request.headers.get("host", "")
                if parsed.netloc != host or parsed.scheme != request.url.scheme:
                    return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if not request.url.path.startswith(("/api/docs", "/api/redoc")):  # Swagger loads its own assets
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
                "form-action 'self'",
            )
        return response
    app.state.engine = engine

    @app.exception_handler(UnicodeError)
    async def bad_text(request: Request, exc: UnicodeError):
        # A lone surrogate ("\\ud800") in a JSON body: refused, nothing written.
        return JSONResponse({"detail": "the request has text that is not valid Unicode"}, status_code=422)

    @app.exception_handler(OSError)
    async def file_write_failed(request: Request, exc: OSError):
        # A references.bib or deadlines.ics that cannot be written: nothing was
        # changed (the file is written first), so say which file and why.
        where = getattr(exc, "filename", None) or "a file"
        return JSONResponse(
            {"detail": f"could not write {where}: {exc.strerror or exc}. Nothing was changed; fix the path and try again."},
            status_code=503,
        )

    def ensure_seed(profile_id: str | None = None) -> None:
        if not settings.auto_seed:
            return
        pid = profile_id or engine.profile().id
        if not engine.has_pack(pid):
            return  # a profile built from your own papers opens empty; scan when ready
        if engine.store.latest_run(pid) is None:
            with _run_lock:
                if engine.store.latest_run(pid) is None:
                    # Page load must not call a model: seed with the deterministic
                    # judge. "Run demo" in the header runs the configured judge.
                    engine.run_demo(pid, deterministic=True)

    # ------------------------------------------------------------------- meta
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "profile": engine.profile().id, "judge": engine.judges.status()}

    @app.get("/api/bootstrap")
    def bootstrap(profile: str | None = None) -> dict[str, Any]:
        # Reading does not switch the active profile; POST .../select does.
        profile_obj = engine.profile(profile if profile in engine.profiles else None)
        ensure_seed(profile_obj.id)
        feed = engine.feed()
        return {
            "status": engine.status(),
            "profile": profile_obj.public(),
            "profiles": [p.public() for p in engine.profiles.values()],
            "feed": feed,
            "queue": engine.store.queue(profile_obj.id),
            "approvals": engine.store.approvals(status="pending", profile_id=profile_obj.id),
            "holds": engine.store.holds(status="open", profile_id=profile_obj.id),
            "scenarios": [
                {
                    "id": s["id"],
                    "order": s.get("order"),
                    "role": s.get("role"),
                    "expected": s.get("expected"),
                    "scene": s.get("scene"),
                    "note": s.get("note"),
                }
                for s in pack_for(profile_obj.id, engine.scenarios)
            ],
            "preferences": engine.store.preferences(f"demo:{profile_obj.id}"),
            "live_preferences": engine.store.preferences(profile_obj.id),
        }

    @app.post("/api/profile")
    def switch_profile(body: ProfileBody) -> dict[str, Any]:
        if body.id not in engine.profiles:
            raise HTTPException(404, f"unknown profile {body.id}")
        engine.store.set_ui(profile_id=body.id)
        ensure_seed(body.id)
        return {"profile": engine.profile(body.id).public(), "feed": engine.feed()}

    # --------------------------------------------------------------- profiles
    @app.get("/api/profiles")
    def list_profiles() -> dict[str, Any]:
        return {"profiles": [p.public() for p in engine.profiles.values()]}

    @app.post("/api/papers/resolve")
    def resolve_papers(body: ResolveBody) -> dict[str, Any]:
        papers, warning = engine.resolve_papers(body.bibtex, body.arxiv_ids)
        return {
            "count": len(papers),
            "papers": [_public_paper(paper) for paper in papers],
            "warning": warning,
        }

    @app.post("/api/profiles")
    def create_profile(body: NewProfileBody) -> dict[str, Any]:
        papers = [paper.model_dump() for paper in body.papers]
        warning: str | None = None
        if body.bibtex.strip() or body.arxiv_ids:
            resolved, warning = engine.resolve_papers(body.bibtex, body.arxiv_ids)
            papers.extend(resolved)
        try:
            profile = engine.create_profile(
                display_name=body.display_name,
                role=body.role,
                field=body.field,
                label=body.label,
                query=body.query,
                keywords=body.keywords,
                papers=papers,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        engine.store.set_ui(profile_id=profile.id)
        return {
            "profile": profile.public(),
            "profiles": [p.public() for p in engine.profiles.values()],
            "papers": [
                _public_paper(item) for item in engine.library(profile)
            ],
            "warning": warning,
        }

    @app.delete("/api/profiles/{profile_id}")
    def delete_profile(profile_id: str) -> dict[str, Any]:
        try:
            engine.delete_profile(profile_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {
            "ok": True,
            "profile": engine.profile().public(),
            "profiles": [p.public() for p in engine.profiles.values()],
        }

    # ------------------------------------------------------------------- runs
    @app.post("/api/demo")
    def run_demo(body: DemoBody | None = None) -> dict[str, Any]:
        body = body or DemoBody()
        if body.profile and body.profile not in engine.profiles:
            raise HTTPException(404, f"unknown profile {body.profile}")
        if body.profile:
            engine.store.set_ui(profile_id=body.profile)
        try:
            with _run_lock:
                run = engine.run_demo(body.profile, reset=body.reset)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        feed = engine.feed(run["run_id"])
        feed["queue"] = engine.store.queue(run["profile_id"])
        feed["holds"] = engine.store.holds(status="open", profile_id=run["profile_id"])
        feed["preferences"] = engine.store.preferences(f"demo:{run['profile_id']}")
        return feed

    @app.post("/api/scan")
    def run_scan(body: ScanBody | None = None) -> dict[str, Any]:
        body = body or ScanBody()
        if body.profile and body.profile not in engine.profiles:
            raise HTTPException(404, f"unknown profile {body.profile}")
        if body.profile:
            engine.store.set_ui(profile_id=body.profile)
        target = engine.profile(body.profile)
        if not (body.query or target.query).strip():
            raise HTTPException(400, "this profile has no arXiv query; add one to run a live scan")
        try:
            with _run_lock:
                run = engine.run_live(body.profile, body.query, body.max_results)
        except Exception as exc:
            raise HTTPException(502, f"arXiv scan failed: {exc}") from exc
        feed = engine.feed(run["run_id"])
        if run.get("warning"):
            feed["warning"] = run["warning"]
        feed["queue"] = engine.store.queue(run["profile_id"])
        feed["holds"] = engine.store.holds(status="open", profile_id=run["profile_id"])
        return feed

    @app.post("/api/score")
    def score_paper(body: ScoreBody) -> dict[str, Any]:
        """One pasted paper through the full pipeline: works for any profile, offline."""
        if body.profile and body.profile not in engine.profiles:
            raise HTTPException(404, f"unknown profile {body.profile}")
        if body.profile:
            engine.store.set_ui(profile_id=body.profile)
        try:
            with _run_lock:
                run = engine.score_paper(
                    body.profile, body.title, body.abstract, body.arxiv_id,
                    authors=[a.strip()[:120] for a in body.authors if a.strip()],
                )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        feed = engine.feed(run["run_id"])
        feed["queue"] = engine.store.queue(run["profile_id"])
        feed["holds"] = engine.store.holds(status="open", profile_id=run["profile_id"])
        return feed

    @app.post("/api/cfp")
    def check_cfp(body: CfpBody) -> dict[str, Any]:
        """One call for papers: scope against the profile, sources against each other."""
        if body.profile and body.profile not in engine.profiles:
            raise HTTPException(404, f"unknown profile {body.profile}")
        if body.profile:
            engine.store.set_ui(profile_id=body.profile)
        sources = [{k: v for k, v in src.model_dump().items() if v} for src in body.sources]
        try:
            with _run_lock:
                run = engine.score_cfp(body.profile, body.venue, body.title, body.scope, sources)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        feed = engine.feed(run["run_id"])
        feed["queue"] = engine.store.queue(run["profile_id"])
        feed["holds"] = engine.store.holds(status="open", profile_id=run["profile_id"])
        return feed

    @app.post("/api/preferences/{profile_id}/reset")
    def reset_learning(profile_id: str) -> dict[str, Any]:
        if profile_id not in engine.profiles:
            raise HTTPException(404, f"unknown profile {profile_id}")
        result = engine.reset_learning(profile_id)
        return {"ok": True, "before": result["before"], "preferences": engine.store.preferences(profile_id)}

    # ------------------------------------------------------------------ holds
    @app.get("/api/holds")
    def holds(profile: str | None = None, status: str | None = "open") -> dict[str, Any]:
        return {"holds": engine.store.holds(status=status or None, profile_id=profile)}

    @app.post("/api/holds/{hold_id}/{action}")
    def resolve_hold(hold_id: str, action: str, body: DecisionBody | None = None) -> dict[str, Any]:
        body = body or DecisionBody()
        if action not in {"queue", "dismiss"}:
            raise HTTPException(404, "unknown hold action")
        try:
            with _run_lock:
                result = engine.resolve_hold(hold_id, action, body.note or body.reason, actor="user")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        pid = result["hold"]["profile_id"]
        return {
            "hold": result["hold"],
            "trace": result["trace"],
            "holds": engine.store.holds(status="open", profile_id=pid),
            "queue": engine.store.queue(pid),
        }

    @app.get("/api/feed")
    def get_feed(run_id: str | None = None, profile: str | None = None) -> dict[str, Any]:
        # A read never switches the dashboard's profile: that is POST /api/profile.
        wanted = profile if profile and profile in engine.profiles else None
        feed = engine.feed(run_id, profile_id=wanted)
        run_profile = (feed.get("run") or {}).get("profile_id")
        profile_obj = engine.profile(run_profile or wanted)
        feed["queue"] = engine.store.queue(profile_obj.id)
        feed["preferences"] = engine.store.preferences(
            f"demo:{profile_obj.id}" if (feed.get("run") or {}).get("source") == "replay" else profile_obj.id
        )
        return feed

    # ----------------------------------------------------------------- traces
    @app.get("/api/verify")
    def verify_traces() -> dict[str, Any]:
        """The trace log's HMAC chain: ok, or the first line that was edited or removed."""
        return engine.verify_traces()

    @app.get("/api/traces")
    def traces(limit: int = 50, decision: str | None = None, run_id: str | None = None) -> dict[str, Any]:
        limit = max(1, min(int(limit), 1000))
        records = engine.tracer.read(limit=limit, decision=decision, run_id=run_id)
        return {"count": len(records), "traces": records}

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str) -> dict[str, Any]:
        for record in engine.tracer.read():
            if record.get("trace_id") == trace_id:
                return record
        raise HTTPException(404, "trace not found")

    @app.get("/api/traces.jsonl")
    def download_traces() -> FileResponse:
        if not settings.trace_path.exists():
            raise HTTPException(404, "no traces yet")
        return FileResponse(
            settings.trace_path, media_type="application/x-ndjson", filename="lab-radar-traces.jsonl"
        )

    # -------------------------------------------------------------- approvals
    @app.post("/api/approvals/{approval_id}/approve")
    def approve(approval_id: str, body: DecisionBody | None = None) -> dict[str, Any]:
        body = body or DecisionBody()
        try:
            with _run_lock:  # one decision per approval, even on a double click
                result = engine.decide_approval(approval_id, "approve", body.note, actor="user")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {
            "approval": result["approval"],
            "trace": result["trace"],
            "queue": engine.store.queue(result["approval"]["profile_id"]),
        }

    @app.post("/api/approvals/{approval_id}/reject")
    def reject(approval_id: str, body: DecisionBody) -> dict[str, Any]:
        try:
            with _run_lock:
                result = engine.decide_approval(approval_id, "reject", body.reason, actor="user")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {
            "approval": result["approval"],
            "trace": result["trace"],
            "preferences": engine.store.preferences(result["approval"].get("pref_key") or ""),
        }

    @app.get("/api/approvals/{approval_id}/thread")
    def approval_thread(approval_id: str) -> dict[str, Any]:
        """The approval's LangGraph thread: paused at ``human`` (interrupt) or done."""
        if engine.store.get_approval(approval_id) is None:
            raise HTTPException(404, "unknown approval")
        return {"thread": engine.approval_thread(approval_id)}

    @app.post("/api/approvals/{approval_id}/reject/preview")
    def reject_preview(approval_id: str, body: DecisionBody) -> dict[str, Any]:
        """What this rejection would teach, before it is confirmed. Changes nothing."""
        approval = engine.store.get_approval(approval_id)
        if approval is None:
            raise HTTPException(404, "unknown approval")
        if approval.get("status") != "pending":
            raise HTTPException(409, f"approval is {approval.get('status')}")
        return {"plan": engine.plan_rejection(approval, body.reason)}

    @app.post("/api/approvals/{approval_id}/undo-learning")
    def undo_learning(approval_id: str) -> dict[str, Any]:
        try:
            with _run_lock:
                result = engine.undo_learning(approval_id, actor="user")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"approval": result["approval"], "restored": result["restored"], "preferences": result["preferences"]}

    @app.get("/api/approvals")
    def approvals(status: str | None = None, profile: str | None = None) -> dict[str, Any]:
        return {"approvals": engine.store.approvals(status=status, profile_id=profile)}

    # ------------------------------------------------------------------ queue
    @app.get("/api/queue")
    def queue(profile: str | None = None) -> dict[str, Any]:
        return {"queue": engine.store.queue(profile or engine.profile().id)}

    @app.delete("/api/queue/{queue_id}")
    def remove_from_queue(queue_id: str) -> dict[str, Any]:
        with _run_lock:
            removed = engine.remove_from_queue(queue_id)
        if removed is None:
            raise HTTPException(404, "queue item not found")
        return {"ok": True, "queue": engine.store.queue(engine.profile().id)}

    @app.get("/api/bibtex/{approval_id}")
    def bibtex(approval_id: str) -> PlainTextResponse:
        approval = engine.store.get_approval(approval_id)
        if not approval:
            raise HTTPException(404, "approval not found")
        text = (approval.get("artifacts") or {}).get("bibtex", "")
        if not text:
            raise HTTPException(404, "no BibTeX for this item")
        # Only safe characters reach the header: an id cannot add a second filename.
        filename = re.sub(r"[^A-Za-z0-9._-]", "_", str(approval["item_id"]))[:80] + ".bib"
        return PlainTextResponse(
            text,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/references.bib")
    def references() -> PlainTextResponse:
        path = settings.bib_path
        if not path.exists():
            raise HTTPException(404, "nothing approved yet")
        return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8")

    @app.get("/api/scenarios")
    def scenarios(profile: str | None = None) -> dict[str, Any]:
        pid = profile or engine.profile().id
        return {"scenarios": pack_for(pid, engine.scenarios)}

    # --------------------------------------------------------------- static UI
    web_dir = settings.web_dir
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("LAB_RADAR_PORT", "8000"))
    # Local by default: the API has no login, so it only listens on this machine.
    # A hosted demo sets LAB_RADAR_HOST=0.0.0.0 (and should run without an API key).
    host = os.environ.get("LAB_RADAR_HOST", "127.0.0.1")
    uvicorn.run(app, host=host, port=port)
