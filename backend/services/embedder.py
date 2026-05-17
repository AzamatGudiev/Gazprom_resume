"""Singleton embedding service using multilingual-e5-large (MIT license).

The model maps text to 1024-dimensional vectors trained on multilingual data
including Russian, achieving strong cross-lingual semantic similarity.

Usage:  embed("query: Опытный Python разработчик")
        embed_passage("passage: Разработка backend на Python...")
"""
from __future__ import annotations
import os
import logging
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from config import settings

_log = logging.getLogger(__name__)
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        cache = os.environ.get("TRANSFORMERS_CACHE", ".cache")
        _log.info("Loading embedding model %s …", settings.embed_model)
        _model = SentenceTransformer(settings.embed_model, cache_folder=cache)
        _log.info("Embedding model loaded. Dimension: %d", _model.get_sentence_embedding_dimension())
    return _model


def embed_query(text: str) -> list[float]:
    """Embed a search query (vacancy text)."""
    # E5 models expect a prefix: "query: " for queries, "passage: " for docs
    vec = _get_model().encode(f"query: {text}", normalize_embeddings=True)
    return vec.tolist()


def embed_passage(text: str) -> list[float]:
    """Embed a document passage (resume text)."""
    vec = _get_model().encode(f"passage: {text}", normalize_embeddings=True)
    return vec.tolist()


def embed_batch(texts: list[str], as_passages: bool = True) -> list[list[float]]:
    prefix = "passage: " if as_passages else "query: "
    prefixed = [prefix + t for t in texts]
    vecs = _get_model().encode(prefixed, normalize_embeddings=True, batch_size=4, show_progress_bar=False)
    return vecs.tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def resume_to_text(resume: dict) -> str:
    """Convert resume dict to a single dense text for embedding."""
    parts: list[str] = []
    if resume.get("summary"):
        parts.append(resume["summary"])

    skills = resume.get("skills", {})
    tech = skills.get("technical", [])
    soft = skills.get("soft", [])
    if tech:
        parts.append("Технические навыки: " + ", ".join(tech))
    if soft:
        parts.append("Гибкие навыки: " + ", ".join(soft))

    for exp in resume.get("experience", [])[:3]:  # top-3 recent jobs
        parts.append(
            f"{exp.get('title', '')} в {exp.get('company', '')}: {exp.get('description', '')}"
        )

    edu = resume.get("education", {})
    if edu.get("university"):
        parts.append(f"Образование: {edu['university']}, {edu.get('degree', '')}")

    return " | ".join(parts)


def vacancy_to_text(vacancy: dict) -> str:
    """Convert vacancy dict to query text for embedding."""
    parts: list[str] = [vacancy.get("title", ""), vacancy.get("description", "")]

    req = vacancy.get("requirements", {})
    skills = req.get("required_skills", [])
    if skills:
        parts.append("Требуемые навыки: " + ", ".join(skills))
    nice = req.get("nice_to_have", [])
    if nice:
        parts.append("Желательно: " + ", ".join(nice))

    resps = vacancy.get("responsibilities", [])
    if resps:
        parts.append("Обязанности: " + "; ".join(resps[:5]))

    return " | ".join(p for p in parts if p)
