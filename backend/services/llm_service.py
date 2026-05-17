"""
LLM-powered candidate analysis via vLLM (OpenAI-compatible API).

When VLLM_ENABLED=false or the service is unavailable, falls back to
a deterministic rule-based generator that still produces structured,
useful output for demo purposes.
"""
from __future__ import annotations
import logging

import httpx

from config import settings
from models.schemas import ScoreBreakdown

_log = logging.getLogger(__name__)

_SYSTEM_PROMPT = """Ты — AI-рекрутер в системе подбора кандидатов.
Твоя задача — кратко проанализировать соответствие кандидата вакансии.
Ответ строго по формату (не более 120 слов):
🟢 Сильные стороны: <2-3 пункта>
🟡 Соответствие ключевым навыкам: <оценка и пояснение>
🔴 Риски/пробелы: <1-2 пункта или "нет существенных рисков">
Отвечай только на русском языке."""


def _build_user_prompt(vacancy: dict, resume: dict, matched: list[str], missing: list[str]) -> str:
    vac_title = vacancy.get("title", "")
    vac_skills = vacancy.get("requirements", {}).get("required_skills", [])
    cand_name  = resume.get("name", "Кандидат")
    cand_skills = resume.get("skills", {}).get("technical", [])
    cand_exp   = resume.get("total_experience_years", 0)
    last_job   = (resume.get("experience") or [{}])[0]
    last_title = last_job.get("title", "")
    last_co    = last_job.get("company", "")
    summary    = resume.get("summary", "")[:300]

    matched_str = ", ".join(matched) if matched else "нет"
    missing_str = ", ".join(missing) if missing else "нет"

    return (
        f"Вакансия: {vac_title}\n"
        f"Требуемые навыки: {', '.join(vac_skills)}\n\n"
        f"Кандидат: {cand_name}\n"
        f"Опыт: {cand_exp} лет. Последняя должность: {last_title} в {last_co}\n"
        f"Навыки: {', '.join(cand_skills[:12])}\n"
        f"О себе: {summary}\n\n"
        f"Совпавшие требования: {matched_str}\n"
        f"Отсутствующие требования: {missing_str}\n\n"
        "Проведи краткий анализ кандидата."
    )


async def _call_vllm(prompt: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{settings.vllm_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.vllm_api_key}"},
                json={
                    "model": "qwen",
                    "messages": [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 250,
                    "temperature": 0.3,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        _log.warning("vLLM call failed (%s), using fallback analysis", e)
        return ""


def _rule_based_analysis(
    vacancy: dict,
    resume: dict,
    matched: list[str],
    missing: list[str],
    score: ScoreBreakdown,
) -> str:
    """Deterministic structured analysis — used when vLLM is unavailable."""
    name = resume.get("name", "Кандидат").split()[0]
    exp  = resume.get("total_experience_years", 0)
    last_job = (resume.get("experience") or [{}])[0]
    last_title = last_job.get("title", "специалиста")

    # Strengths
    strengths = []
    if score.semantic >= 0.75:
        strengths.append(f"профиль {name} хорошо соответствует духу вакансии")
    if matched:
        top_m = matched[:3]
        strengths.append(f"владеет ключевыми технологиями: {', '.join(top_m)}")
    if exp >= vacancy.get("requirements", {}).get("min_experience_years", 0):
        strengths.append(f"{exp} лет опыта — соответствует требованиям")
    if not strengths:
        strengths.append("наличие базового опыта в смежной области")

    # Skill assessment
    if score.skills >= 0.8:
        skill_line = f"покрывает {score.skills*100:.0f}% обязательных требований — сильное совпадение"
    elif score.skills >= 0.5:
        skill_line = f"покрывает {score.skills*100:.0f}% обязательных требований — приемлемо"
    else:
        skill_line = f"покрывает только {score.skills*100:.0f}% обязательных требований — слабое совпадение"

    # Risks
    risks = []
    if missing:
        risks.append(f"отсутствуют навыки: {', '.join(missing[:3])}")
    if score.experience < 0.7:
        risks.append("опыт ниже требуемого — может потребоваться период адаптации")
    if not risks:
        risks.append("нет существенных рисков")

    lines = [
        f"🟢 Сильные стороны: {'; '.join(strengths)}.",
        f"🟡 Соответствие ключевым навыкам: {skill_line}.",
        f"🔴 Риски/пробелы: {'; '.join(risks)}.",
    ]
    return "\n".join(lines)


async def generate_analysis(
    vacancy: dict,
    resume: dict,
    matched_skills: list[str],
    missing_skills: list[str],
    score: ScoreBreakdown,
) -> str:
    if settings.vllm_enabled:
        prompt = _build_user_prompt(vacancy, resume, matched_skills, missing_skills)
        result = await _call_vllm(prompt)
        if result:
            return result

    # Fallback to rule-based
    return _rule_based_analysis(vacancy, resume, matched_skills, missing_skills, score)
