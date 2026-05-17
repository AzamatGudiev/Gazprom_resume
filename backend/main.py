"""HR Candidate Matcher — FastAPI entry point."""
from __future__ import annotations
import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from routers.candidates import router as candidates_router
from services.opensearch_service import ensure_index, bulk_index_resumes, count_indexed

logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("main")

DATA_DIR = Path(__file__).parent.parent / "data"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ────────────────────────────────────────────────────────────────
    log.info("Starting HR Candidate Matcher …")
    try:
        ensure_index()
        log.info("OpenSearch index ready")
    except Exception as e:
        log.error("OpenSearch not reachable: %s", e)

    # Auto-index resumes if index is empty
    try:
        if count_indexed() == 0:
            resumes_path = DATA_DIR / "resumes.json"
            if resumes_path.exists():
                resumes = json.loads(resumes_path.read_text(encoding="utf-8"))
                n = bulk_index_resumes(resumes)
                log.info("Auto-indexed %d resumes", n)
            else:
                log.warning("data/resumes.json not found — run data/generate_dataset.py")
    except Exception as e:
        log.error("Auto-indexing failed: %s", e)

    yield
    # ── Shutdown ───────────────────────────────────────────────────────────────
    log.info("Shutting down")


app = FastAPI(
    title="HR Candidate Matcher",
    description=(
        "Интеллектуальный подбор кандидатов на основе гибридного поиска "
        "(семантический + BM25) и многофакторного ранжирования."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(candidates_router)


@app.get("/health")
async def health():
    return {"status": "ok", "indexed": count_indexed()}
