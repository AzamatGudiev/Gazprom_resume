"""OpenSearch integration: index management and hybrid search."""
from __future__ import annotations
import json
import logging

from opensearchpy import OpenSearch, helpers

from config import settings
from services.embedder import embed_passage, resume_to_text

_log = logging.getLogger(__name__)

EMBED_DIM = 1024  # multilingual-e5-large dimension

INDEX_MAPPING = {
    "settings": {
        "index": {
            "knn": True,
            "knn.algo_param.ef_search": 100,
        }
    },
    "mappings": {
        "properties": {
            "resume_id": {"type": "keyword"},
            "name": {"type": "text", "analyzer": "standard"},
            "domain": {"type": "keyword"},
            "city": {"type": "keyword"},
            "total_experience_years": {"type": "float"},
            "education_level": {"type": "keyword"},  # bachelor / master / specialist
            "skills_text": {"type": "text", "analyzer": "standard"},
            "full_text": {"type": "text", "analyzer": "standard"},
            "embedding": {
                "type": "knn_vector",
                "dimension": EMBED_DIM,
                "method": {
                    "name": "hnsw",
                    "space_type": "cosinesimil",
                    "engine": "nmslib",
                    "parameters": {"ef_construction": 128, "m": 24},
                },
            },
            "raw": {"type": "object", "enabled": False},  # original JSON stored as-is
        }
    },
}


def get_client() -> OpenSearch:
    return OpenSearch(
        hosts=[settings.opensearch_url],
        http_compress=True,
        use_ssl=False,
        verify_certs=False,
    )


def ensure_index() -> None:
    client = get_client()
    if not client.indices.exists(settings.index_name):
        client.indices.create(index=settings.index_name, body=INDEX_MAPPING)
        _log.info("Created index %s", settings.index_name)
    else:
        _log.debug("Index %s already exists", settings.index_name)


def _edu_level(degree: str) -> str:
    d = degree.lower()
    if "магистр" in d:
        return "master"
    if "специалист" in d:
        return "specialist"
    if "бакалавр" in d:
        return "bachelor"
    if "среднее" in d:
        return "secondary"
    return "unknown"


def index_resume(resume: dict) -> None:
    """Index a single resume with its embedding."""
    client = get_client()
    text = resume_to_text(resume)
    embedding = embed_passage(text)

    skills = resume.get("skills", {})
    skills_text = " ".join(skills.get("technical", []) + skills.get("soft", []))

    doc = {
        "resume_id": resume["id"],
        "name": resume.get("name", ""),
        "domain": resume.get("domain", ""),
        "city": resume.get("city", ""),
        "total_experience_years": resume.get("total_experience_years", 0),
        "education_level": _edu_level(resume.get("education", {}).get("degree", "")),
        "skills_text": skills_text,
        "full_text": text,
        "embedding": embedding,
        "raw": resume,
    }
    client.index(index=settings.index_name, id=resume["id"], body=doc, refresh=True)


def bulk_index_resumes(resumes: list[dict]) -> int:
    """Bulk-index resumes with embeddings. Returns count indexed."""
    ensure_index()
    client = get_client()

    texts = [resume_to_text(r) for r in resumes]
    # Import here to avoid circular dep at top level
    from services.embedder import embed_batch
    embeddings = embed_batch(texts, as_passages=True)

    actions = []
    for resume, embedding in zip(resumes, embeddings):
        skills = resume.get("skills", {})
        skills_text = " ".join(skills.get("technical", []) + skills.get("soft", []))
        text = resume_to_text(resume)
        actions.append({
            "_index": settings.index_name,
            "_id": resume["id"],
            "_source": {
                "resume_id": resume["id"],
                "name": resume.get("name", ""),
                "domain": resume.get("domain", ""),
                "city": resume.get("city", ""),
                "total_experience_years": resume.get("total_experience_years", 0),
                "education_level": _edu_level(resume.get("education", {}).get("degree", "")),
                "skills_text": skills_text,
                "full_text": text,
                "embedding": embedding,
                "raw": resume,
            },
        })

    success, errors = helpers.bulk(client, actions, refresh=True, raise_on_error=False)
    if errors:
        _log.warning("Bulk index errors: %s", errors[:3])
    _log.info("Indexed %d resumes", success)
    return success


def hybrid_search(query_embedding: list[float], query_text: str, top_k: int = 20) -> list[dict]:
    """
    Hybrid search: k-NN vector search + BM25 text search, scores merged via RRF
    (Reciprocal Rank Fusion).
    """
    client = get_client()

    # ── k-NN vector search ─────────────────────────────────────────────────────
    knn_query = {
        "size": top_k,
        "_source": {"excludes": ["embedding"]},
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_embedding,
                    "k": top_k,
                }
            }
        },
    }
    knn_resp = client.search(index=settings.index_name, body=knn_query)
    knn_hits = knn_resp["hits"]["hits"]

    # ── BM25 text search ───────────────────────────────────────────────────────
    bm25_query = {
        "size": top_k,
        "_source": {"excludes": ["embedding"]},
        "query": {
            "multi_match": {
                "query": query_text,
                "fields": ["skills_text^3", "full_text^1", "name"],
                "type": "best_fields",
                "operator": "or",
            }
        },
    }
    bm25_resp = client.search(index=settings.index_name, body=bm25_query)
    bm25_hits = bm25_resp["hits"]["hits"]

    # ── Reciprocal Rank Fusion ─────────────────────────────────────────────────
    rrf_k = 60  # standard RRF constant
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}

    for rank, hit in enumerate(knn_hits):
        rid = hit["_source"]["resume_id"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank + 1)
        docs[rid] = hit["_source"]

    for rank, hit in enumerate(bm25_hits):
        rid = hit["_source"]["resume_id"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank + 1)
        if rid not in docs:
            docs[rid] = hit["_source"]

    # Return sorted by RRF score descending, attaching raw_rrf_score for later use
    results = []
    for rid, rrf_score in sorted(scores.items(), key=lambda x: -x[1]):
        d = docs[rid].copy()
        d["rrf_score"] = rrf_score
        results.append(d)

    return results[:top_k]


def get_all_resumes() -> list[dict]:
    client = get_client()
    resp = client.search(
        index=settings.index_name,
        body={"size": 1000, "query": {"match_all": {}}, "_source": {"excludes": ["embedding"]}},
    )
    return [h["_source"] for h in resp["hits"]["hits"]]


def count_indexed() -> int:
    client = get_client()
    try:
        return client.count(index=settings.index_name)["count"]
    except Exception:
        return 0
