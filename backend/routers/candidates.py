from __future__ import annotations
import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from models.schemas import MatchRequest, MatchResponse, Vacancy
from services.matcher import match_candidates
from services.opensearch_service import bulk_index_resumes, count_indexed, get_all_resumes, ensure_index

router = APIRouter(prefix="/api", tags=["candidates"])
_log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"


def _load_vacancies() -> dict[str, dict]:
    path = DATA_DIR / "vacancies.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {v["id"]: v for v in data}


@router.post("/match", response_model=MatchResponse)
async def match(req: MatchRequest):
    if not req.vacancy_id and not req.vacancy_text:
        raise HTTPException(400, "vacancy_id or vacancy_text required")

    if req.vacancy_id:
        vacancies = _load_vacancies()
        if req.vacancy_id not in vacancies:
            raise HTTPException(404, f"Vacancy {req.vacancy_id} not found")
        vac_dict = vacancies[req.vacancy_id]
    else:
        # Free-text vacancy — parse into minimal Vacancy object
        vac_dict = {
            "id": "custom",
            "title": "Вакансия (произвольный текст)",
            "company": "",
            "city": "",
            "description": req.vacancy_text,
            "requirements": {"required_skills": [], "nice_to_have": [], "min_experience_years": 0, "education": ""},
            "responsibilities": [],
            "domain": "",
        }

    vacancy = Vacancy(**vac_dict)
    result  = await match_candidates(vacancy, top_k=req.top_k)
    return result


@router.get("/vacancies")
async def list_vacancies():
    return list(_load_vacancies().values())


@router.get("/vacancies/{vacancy_id}")
async def get_vacancy(vacancy_id: str):
    vacancies = _load_vacancies()
    if vacancy_id not in vacancies:
        raise HTTPException(404, "Not found")
    return vacancies[vacancy_id]


@router.post("/index/reload")
async def reload_index():
    """Re-index all resumes from data/resumes.json."""
    path = DATA_DIR / "resumes.json"
    if not path.exists():
        raise HTTPException(404, "resumes.json not found. Run data/generate_dataset.py first.")
    resumes = json.loads(path.read_text(encoding="utf-8"))
    ensure_index()
    count = bulk_index_resumes(resumes)
    return {"indexed": count}


@router.get("/index/stats")
async def index_stats():
    return {"indexed_resumes": count_indexed()}


@router.get("/resumes")
async def list_resumes():
    """Return all indexed resumes (for admin/debug)."""
    docs = get_all_resumes()
    return [d.get("raw", {}) for d in docs if d.get("raw")]
