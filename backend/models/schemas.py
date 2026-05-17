from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


class Education(BaseModel):
    university: str = ""
    faculty: str = ""
    degree: str = ""          # Бакалавр / Магистр / Специалист
    graduation_year: int = 0


class WorkExperience(BaseModel):
    company: str
    title: str
    start: str                # "2020-03"
    end: str                  # "2023-06" or "наст. время"
    description: str = ""


class Skills(BaseModel):
    technical: list[str] = Field(default_factory=list)
    soft: list[str] = Field(default_factory=list)


class Resume(BaseModel):
    id: str
    name: str
    age: int
    city: str
    phone: str = ""
    email: str = ""
    summary: str = ""
    education: Education
    experience: list[WorkExperience] = Field(default_factory=list)
    skills: Skills
    languages: list[str] = Field(default_factory=list)
    total_experience_years: float = 0
    domain: str = ""          # it / finance / hr / marketing / oil_gas


class VacancyRequirements(BaseModel):
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    min_experience_years: float = 0
    education: str = ""       # "Высшее техническое" / "Высшее" / "Среднее специальное"


class Vacancy(BaseModel):
    id: str
    title: str
    company: str
    city: str
    salary: str = ""
    format: str = ""          # Офис / Удалённо / Гибридный
    description: str
    requirements: VacancyRequirements
    responsibilities: list[str] = Field(default_factory=list)
    domain: str = ""


# ── API request / response models ────────────────────────────────────────────

class MatchRequest(BaseModel):
    vacancy_id: Optional[str] = None
    vacancy_text: Optional[str] = None  # raw text if not using stored vacancy
    top_k: int = Field(default=10, ge=1, le=50)


class SkillMatchDetail(BaseModel):
    skill: str
    matched: bool
    is_required: bool


class ScoreBreakdown(BaseModel):
    semantic: float
    skills: float
    experience: float
    education: float
    total: float


class CandidateResult(BaseModel):
    rank: int
    resume_id: str
    name: str
    age: int
    city: str
    title: str              # last job title
    total_experience_years: float
    score_breakdown: ScoreBreakdown
    skill_details: list[SkillMatchDetail]
    matched_required_skills: list[str]
    missing_required_skills: list[str]
    matched_nice_to_have: list[str]
    skill_coverage_pct: float   # % of required skills covered
    analysis: str               # LLM or rule-based textual analysis


class MatchResponse(BaseModel):
    vacancy_title: str
    vacancy_id: str
    candidates: list[CandidateResult]
    total_indexed: int
