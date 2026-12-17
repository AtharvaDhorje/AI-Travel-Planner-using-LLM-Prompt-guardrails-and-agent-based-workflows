"""
Vercel-ready FastAPI application entrypoint (`api.index:app`).
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from api.routes.planner import router as planner_router
from api.routes.system import router as system_router
from src.core.config import APP_VERSION

logging.basicConfig(level=logging.INFO)

ROOT_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = ROOT_DIR / "public"


def create_app() -> FastAPI:
    application = FastAPI(
        title="AI Travel Architect API",
        description="Real-time Multi-LLM, Web RAG, Wikivoyage Extraction & Guardrails Travel Planner",
        version=APP_VERSION,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        t0 = time.monotonic()
        response = await call_next(request)
        elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    application.include_router(system_router)
    application.include_router(planner_router)

    # Local dev / Docker static frontend routes (on Vercel, public/* is promoted to CDN).
    @application.get("/", include_in_schema=False)
    def serve_index():
        index_file = PUBLIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file, media_type="text/html")
        return JSONResponse({"message": "AI Travel Architect API is running. See /docs or /api/health."})

    @application.get("/styles.css", include_in_schema=False)
    def serve_css():
        css_file = PUBLIC_DIR / "styles.css"
        if css_file.exists():
            return FileResponse(css_file, media_type="text/css")
        raise HTTPException(status_code=404, detail="styles.css not found")

    @application.get("/app.js", include_in_schema=False)
    def serve_js():
        js_file = PUBLIC_DIR / "app.js"
        if js_file.exists():
            return FileResponse(js_file, media_type="application/javascript")
        raise HTTPException(status_code=404, detail="app.js not found")

    @application.get("/js/{filename}", include_in_schema=False)
    def serve_js_module(filename: str):
        if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".js"):
            raise HTTPException(status_code=404, detail="Not found")
        js_file = (PUBLIC_DIR / "js" / filename).resolve()
        if js_file.parent == (PUBLIC_DIR / "js").resolve() and js_file.exists():
            return FileResponse(js_file, media_type="application/javascript")
        raise HTTPException(status_code=404, detail="JS module not found")

    @application.get("/favicon.svg", include_in_schema=False)
    def serve_favicon_svg():
        icon_file = PUBLIC_DIR / "favicon.svg"
        if icon_file.exists():
            return FileResponse(icon_file, media_type="image/svg+xml")
        raise HTTPException(status_code=404, detail="favicon.svg not found")

    @application.get("/favicon.ico", include_in_schema=False)
    def serve_favicon_ico():
        return RedirectResponse("/favicon.svg", status_code=307)

    return application


app = create_app()
