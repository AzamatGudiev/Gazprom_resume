"""
Multi-stage hybrid matching & scoring pipeline.

Stage 1 — Retrieval:   Hybrid k-NN + BM25 via OpenSearch (top-K recall)
Stage 2 — Rescoring:   Weighted multi-feature scoring:
                            • Semantic similarity  (40%)
                            • Skill coverage       (35%)
                            • Experience match     (15%)
                            • Education match      (10%)
Stage 3 — Explanation: LLM-generated or rule-based analysis per candidate
"""
from __future__ import annotations
import logging

from config import settings
from models.schemas import (
    CandidateResult, MatchResponse, ScoreBreakdown, SkillMatchDetail, Vacancy
)
from services.embedder import embed_query, cosine_similarity, vacancy_to_text, embed_passage, resume_to_text
from services.opensearch_service import hybrid_search, count_indexed
from services.llm_service import generate_analysis

_log = logging.getLogger(__name__)


# ── Skill matching ─────────────────────────────────────────────────────────────

def _normalise(s: str) -> str:
    return s.strip().lower()


def _skill_overlap(candidate_skills: list[str], required: list[str]) -> tuple[list[str], list[str]]:
    """Returns (matched, missing) lists of required skills."""
    norm_cand = {_normalise(s) for s in candidate_skills}
    matched, missing = [], []
    for skill in required:
        n = _normalise(skill)
        # Partial match: skill word appears anywhere in candidate skills
        if n in norm_cand or any(n in c or c in n for c in norm_cand if len(n) > 2):
            matched.append(skill)
        else:
            missing.append(skill)
    return matched, missing


def _skills_score(candidate_skills: list[str], required: list[str], nice: list[str]) -> tuple[float, list[str], list[str], list[str]]:
    """Compute normalised skill score in [0, 1]."""
    if not required:
        return 1.0, [], [], []

    matched_req, missing_req = _skill_overlap(candidate_skills, required)
    matched_nice, _ = _skill_overlap(candidate_skills, nice)

    req_score = len(matched_req) / len(required)          # 0–1
    nice_bonus = 0.1 * (len(matched_nice) / max(len(nice), 1))
    score = min(req_score + nice_bonus, 1.0)

    return score, matched_req, missing_req, matched_nice


# ── Experience scoring ─────────────────────────────────────────────────────────

def _experience_score(candidate_years: float, required_years: float) -> float:
    if required_years <= 0:
        return 1.0
    if candidate_years >= required_years:
        # Slight bonus for over-qualified but cap it
        return min(1.0 + 0.05 * (candidate_years - required_years) / required_years, 1.0)
    # Linear decay below requirement
    return candidate_years / required_years


# ── Education scoring ─────────────────────────────────────────────────────────

_EDU_ORDER = {"secondary": 0, "bachelor": 1, "specialist": 2, "master": 3}

def _education_score(candidate_level: str, required_text: str) -> float:
    req_lower = required_text.lower()
    req_level = "bachelor"
    if "магистр" in req_lower:
        req_level = "master"
    elif "среднее" in req_lower or "среднеспец" in req_lower:
        req_level = "secondary"

    cand_order = _EDU_ORDER.get(candidate_level, 1)
    req_order  = _EDU_ORDER.get(req_level, 1)

    if cand_order >= req_order:
        return 1.0
    if cand_order == req_order - 1:
        return 0.6
    return 0.2


# ── Main matching pipeline ────────────────────────────────────────────────────

async def match_candidates(vacancy: Vacancy, top_k: int = 10) -> MatchResponse:
    vac_dict = vacancy.model_dump()
    query_text = vacancy_to_text(vac_dict)
    query_vec  = embed_query(query_text)

    # Stage 1 — retrieve candidates via hybrid search (over-fetch for rescoring)
    recall_k = min(settings.top_k_candidates, 50)
    hits = hybrid_search(query_vec, query_text, top_k=recall_k)

    req = vacancy.requirements
    required_skills = req.required_skills
    nice_skills     = req.nice_to_have
    req_exp         = req.min_experience_years
    req_edu         = req.education

    candidates: list[CandidateResult] = []

    for hit in hits:
        raw = hit.get("raw", {})
        if not raw:
            continue

        # ── Stage 2 — multi-feature rescoring ─────────────────────────────
        # Semantic score: cosine of resume embedding vs query embedding
        resume_text = resume_to_text(raw)
        resume_vec  = embed_passage(resume_text)
        sem_score   = cosine_similarity(query_vec, resume_vec)
        # Clamp to [0,1] — cosine can be slightly negative for very unrelated docs
        sem_score   = max(0.0, sem_score)

        # Skill score
        cand_skills = raw.get("skills", {}).get("technical", []) + raw.get("skills", {}).get("soft", [])
        skill_score, matched_req, missing_req, matched_nice = _skills_score(
            cand_skills, required_skills, nice_skills
        )
        cov_pct = 100 * len(matched_req) / max(len(required_skills), 1)

        # Experience score
        exp_score = _experience_score(raw.get("total_experience_years", 0), req_exp)

        # Education score
        edu_score = _education_score(hit.get("education_level", "bachelor"), req_edu)

        # Weighted final score
        total = (
            settings.weight_semantic   * sem_score   +
            settings.weight_skills     * skill_score +
            settings.weight_experience * exp_score   +
            settings.weight_education  * edu_score
        )

        # Skill detail list (for UI breakdown chart)
        skill_details = [
            SkillMatchDetail(skill=s, matched=(s in matched_req), is_required=True)
            for s in required_skills
        ] + [
            SkillMatchDetail(skill=s, matched=(s in matched_nice), is_required=False)
            for s in nice_skills
        ]

        last_job = raw.get("experience", [{}])[0] if raw.get("experience") else {}

        candidates.append(CandidateResult(
            rank=0,  # filled after sort
            resume_id=raw.get("id", ""),
            name=raw.get("name", ""),
            age=raw.get("age", 0),
            city=raw.get("city", ""),
            title=last_job.get("title", ""),
            total_experience_years=raw.get("total_experience_years", 0),
            score_breakdown=ScoreBreakdown(
                semantic=round(sem_score, 3),
                skills=round(skill_score, 3),
                experience=round(exp_score, 3),
                education=round(edu_score, 3),
                total=round(total, 3),
            ),
            skill_details=skill_details,
            matched_required_skills=matched_req,
            missing_required_skills=missing_req,
            matched_nice_to_have=matched_nice,
            skill_coverage_pct=round(cov_pct, 1),
            analysis="",  # filled in stage 3
        ))

    # Sort by total score descending
    candidates.sort(key=lambda c: c.score_breakdown.total, reverse=True)

    # Keep top_k
    candidates = candidates[:top_k]

    # Assign ranks
    for i, c in enumerate(candidates):
        c.rank = i + 1

    # Stage 3 — generate explanations for top candidates
    for candidate in candidates:
        raw_resume = next((h["raw"] for h in hits if h.get("raw", {}).get("id") == candidate.resume_id), {})
        candidate.analysis = await generate_analysis(
            vacancy=vac_dict,
            resume=raw_resume,
            matched_skills=candidate.matched_required_skills,
            missing_skills=candidate.missing_required_skills,
            score=candidate.score_breakdown,
        )

    return MatchResponse(
        vacancy_title=vacancy.title,
        vacancy_id=vacancy.id,
        candidates=candidates,
        total_indexed=count_indexed(),
    )
