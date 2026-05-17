"""
Ranking quality metrics for the HR candidate matching system.

Metrics implemented:
    • NDCG@K  — Normalized Discounted Cumulative Gain (primary metric)
    • MRR     — Mean Reciprocal Rank
    • Precision@K
    • Skill Coverage Score (custom metric)
    • Average Rank of Best Match
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field


@dataclass
class MetricsResult:
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    mrr: float = 0.0
    precision_at_5: float = 0.0
    precision_at_10: float = 0.0
    avg_skill_coverage: float = 0.0
    avg_best_match_rank: float = 0.0
    num_queries: int = 0
    details: dict = field(default_factory=dict)


def _dcg(relevances: list[float], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += (2**rel - 1) / math.log2(i + 2)  # log2(rank + 1), rank is 1-indexed
    return dcg


def _idcg(relevances: list[float], k: int) -> float:
    """Ideal DCG@K (sorted relevances descending)."""
    ideal = sorted(relevances, reverse=True)
    return _dcg(ideal, k)


def ndcg_at_k(
    predicted_ids: list[str],
    ground_truth: dict[str, int],
    k: int,
) -> float:
    """
    Args:
        predicted_ids: ordered list of resume IDs returned by the system
        ground_truth:  {resume_id: relevance_score (0-3)}
        k:             cutoff
    """
    relevances = [ground_truth.get(rid, 0) for rid in predicted_ids[:k]]
    # Pad with zeros if fewer results returned
    relevances += [0] * max(0, k - len(relevances))

    all_rel = list(ground_truth.values())
    idcg = _idcg(all_rel, k)
    if idcg == 0:
        return 0.0
    return _dcg(relevances, k) / idcg


def mrr(
    predicted_ids: list[str],
    ground_truth: dict[str, int],
    relevance_threshold: int = 2,
) -> float:
    """Mean Reciprocal Rank — rank of first relevant result."""
    for i, rid in enumerate(predicted_ids):
        if ground_truth.get(rid, 0) >= relevance_threshold:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(
    predicted_ids: list[str],
    ground_truth: dict[str, int],
    k: int,
    relevance_threshold: int = 2,
) -> float:
    top_k = predicted_ids[:k]
    relevant = sum(1 for rid in top_k if ground_truth.get(rid, 0) >= relevance_threshold)
    return relevant / k if k else 0.0


def compute_all(
    queries: list[dict],
    # Each query: {"vacancy_id": str, "predicted_ids": [str], "skill_coverages": [float]}
    ground_truth_all: dict[str, dict[str, int]],
) -> MetricsResult:
    """
    Aggregate metrics over all queries.

    Args:
        queries: list of dicts with vacancy_id, predicted_ids, skill_coverages
        ground_truth_all: {vacancy_id: {resume_id: relevance}}
    """
    n5_list, n10_list, mrr_list, p5_list, p10_list = [], [], [], [], []
    cov_list = []
    rank_list = []
    details = {}

    for q in queries:
        vid  = q["vacancy_id"]
        pids = q["predicted_ids"]
        gt   = ground_truth_all.get(vid, {})
        covs = q.get("skill_coverages", [])

        n5  = ndcg_at_k(pids, gt, 5)
        n10 = ndcg_at_k(pids, gt, 10)
        m   = mrr(pids, gt)
        p5  = precision_at_k(pids, gt, 5)
        p10 = precision_at_k(pids, gt, 10)
        avg_cov = sum(covs[:10]) / len(covs[:10]) if covs else 0.0

        # Best match rank
        best_rel = max(gt.values(), default=0)
        best_rank = 999
        if best_rel > 0:
            for i, rid in enumerate(pids):
                if gt.get(rid, 0) == best_rel:
                    best_rank = i + 1
                    break

        n5_list.append(n5)
        n10_list.append(n10)
        mrr_list.append(m)
        p5_list.append(p5)
        p10_list.append(p10)
        cov_list.append(avg_cov)
        rank_list.append(best_rank)

        details[vid] = {
            "ndcg@5": round(n5, 4),
            "ndcg@10": round(n10, 4),
            "mrr": round(m, 4),
            "precision@5": round(p5, 4),
            "precision@10": round(p10, 4),
            "avg_skill_coverage": round(avg_cov, 1),
            "best_match_rank": best_rank if best_rank < 999 else None,
        }

    def _avg(lst):
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    return MetricsResult(
        ndcg_at_5=_avg(n5_list),
        ndcg_at_10=_avg(n10_list),
        mrr=_avg(mrr_list),
        precision_at_5=_avg(p5_list),
        precision_at_10=_avg(p10_list),
        avg_skill_coverage=_avg(cov_list),
        avg_best_match_rank=_avg([r for r in rank_list if r < 999]),
        num_queries=len(queries),
        details=details,
    )
