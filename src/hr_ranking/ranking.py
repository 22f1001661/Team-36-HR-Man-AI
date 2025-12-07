"""Ranking logic for comparing resumes with a job requirement."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

from .embeddings import EmbeddingCache, cosine_similarity, embed_texts
from .models import (
    JobMatchResult,
    JobRequirement,
    RankingPage,
    RankingResult,
    Resume,
    StrategyWeights,
)


class RankingStrategy:
    """Different views for comparing a resume against a job posting."""

    GENERAL = "general"
    SKILLS = "skills"
    CULTURE = "culture"

    @classmethod
    def all(cls) -> List[str]:
        return [cls.GENERAL, cls.SKILLS, cls.CULTURE]


def _prep_general(job: JobRequirement, resume: Resume) -> tuple[Sequence[str], int]:
    """Return rich job and resume slices plus the split point.

    The first ``job_count`` texts belong to the job; the remainder come from
    the resume so downstream scoring can average both sides instead of
    comparing only the endpoints.
    """

    job_texts = [
        job.title,
        job.description,
        " ".join(job.skills),
        " ".join(job.culture_tags),
    ]
    resume_texts = [
        resume.summary,
        resume.combined_experience(),
        " ".join(resume.skills),
        " ".join(resume.culture_tags),
    ]
    return job_texts + resume_texts, len(job_texts)


def _prep_skills(job: JobRequirement, resume: Resume) -> tuple[Sequence[str], int]:
    return [" ".join(job.skills), " ".join(resume.skills)], 1


def _prep_culture(job: JobRequirement, resume: Resume) -> tuple[Sequence[str], int]:
    return [" ".join(job.culture_tags), " ".join(resume.culture_tags)], 1


PREPARATION_PIPELINE = {
    RankingStrategy.GENERAL: _prep_general,
    RankingStrategy.SKILLS: _prep_skills,
    RankingStrategy.CULTURE: _prep_culture,
}


def _score_pair(job_vectors: np.ndarray, resume_vectors: np.ndarray) -> float:
    """Return a single similarity score given paired vectors."""

    job_vec, resume_vec = job_vectors[0], resume_vectors[-1]
    return cosine_similarity(job_vec, resume_vec)


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Map scores to (0, 1) while keeping meaningful separation.

    Min-max scaling with a small epsilon prevents collapse when a tight
    cluster of scores is produced (common with hashed features) and avoids
    pegging to hard 0/1 so relative ordering remains legible.
    """

    if scores.size == 0:
        return scores

    low, high = scores.min(), scores.max()
    if np.isclose(high, low):
        return np.full_like(scores, 0.5)

    scaled = (scores - low) / (high - low + 1e-6)
    return np.clip(scaled, 0.01, 0.99)


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """Return a simple Jaccard overlap for two sequences."""

    set_a, set_b = set(map(str.lower, a)), set(map(str.lower, b))
    if not set_a:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def _requirements_score(job: JobRequirement, resume: Resume) -> tuple[float, str] | None:
    """Compute a soft score for optional requirement fields.

    The score is averaged across the available requirement constraints so a
    missing field on either side does not zero out the contribution entirely.
    Returns ``None`` when the job does not declare any extra requirements.
    """

    components: list[float] = []
    labels: list[str] = []

    if job.min_years_experience is not None:
        if resume.years_experience is None:
            components.append(0.5)
            labels.append("years_experience=unknown")
        elif job.min_years_experience <= 0:
            components.append(1.0)
            labels.append("years_experience=not_required")
        else:
            ratio = resume.years_experience / job.min_years_experience
            score = max(0.0, min(1.25, ratio))
            components.append(min(score, 1.0))
            labels.append(f"years_experience={resume.years_experience:.1f}")

    if job.max_notice_period_days is not None:
        if resume.notice_period_days is None:
            components.append(0.5)
            labels.append("notice_period=unknown")
        elif job.max_notice_period_days <= 0:
            components.append(1.0)
            labels.append("notice_period=not_required")
        else:
            ratio = job.max_notice_period_days / max(resume.notice_period_days, 1)
            components.append(max(0.0, min(1.0, ratio)))
            labels.append(f"notice_period={resume.notice_period_days}d")

    if not components:
        return None

    return float(sum(components) / len(components)), ", ".join(labels)


def paginate_results(
    results: Sequence[RankingResult], page: int = 1, page_size: int = 10
) -> RankingPage:
    """Return a paginated slice of ranking results.

    Pages are 1-indexed and capped within valid bounds so callers can pass
    user-provided values without having to pre-normalize them.
    """

    total = len(results)
    if page_size < 1:
        raise ValueError("page_size must be >= 1")

    total_pages = max(1, (total + page_size - 1) // page_size)
    page = min(max(1, page), total_pages)

    start = (page - 1) * page_size
    end = start + page_size
    return RankingPage(items=list(results[start:end]), page=page, page_size=page_size, total_items=total)


def rank_resumes(
    job: JobRequirement,
    resumes: Iterable[Resume],
    weights: StrategyWeights | None = None,
    model_name: str = "all-MiniLM-L6-v2",
    backend: str = "auto",
    cache: EmbeddingCache | None = None,
    strategies: Sequence[str] | None = None,
) -> List[RankingResult]:
    """Rank resumes using selected strategies and return combined scores.

    Args:
        job: Job requirement to compare against.
        resumes: Iterable of ``Resume`` instances.
        weights: Optional weighting overrides for strategies and overlaps.
        model_name: Embedding model name when a transformer backend is used.
        backend: Embedding backend selection (``auto`` | ``transformer`` | ``tfidf``).
        cache: Optional embedding cache for reusable vectors.
        strategies: Subset of strategies to evaluate. Defaults to all.
    """

    weights = weights or StrategyWeights()
    resumes_list = list(resumes)
    active_strategies = list(strategies or RankingStrategy.all())
    unknown = set(active_strategies) - set(RankingStrategy.all())
    if unknown:
        raise ValueError(f"Unknown strategies requested: {', '.join(sorted(unknown))}")

    # Corpus-aware weights so rarer skills/culture tags contribute more than
    # ubiquitous ones.
    def _idf_map(extractor: callable) -> dict[str, float]:
        counts: dict[str, int] = {}
        for resume in resumes_list:
            for token in set(map(str.lower, extractor(resume))):
                counts[token] = counts.get(token, 0) + 1
        total = len(resumes_list)
        return {token: 1 + np.log((total + 1) / (freq + 1)) for token, freq in counts.items()}

    skill_idf = _idf_map(lambda r: r.skills)
    culture_idf = _idf_map(lambda r: r.culture_tags)

    strategy_scores = {strategy: [] for strategy in active_strategies}
    skill_overlaps: list[float] = []
    culture_overlaps: list[float] = []
    requirement_scores: list[tuple[float, str] | None] = []
    for strategy in active_strategies:
        preparer = PREPARATION_PIPELINE[strategy]
        for resume in resumes_list:
            texts, job_count = preparer(job, resume)
            embeddings = embed_texts(
                texts, model_name=model_name, backend=backend, cache=cache
            )
            job_vec = embeddings[:job_count].mean(axis=0, keepdims=True)
            resume_vec = embeddings[job_count:].mean(axis=0, keepdims=True)
            strategy_scores[strategy].append(_score_pair(job_vec, resume_vec))

        if strategy == RankingStrategy.SKILLS:
            for resume in resumes_list:
                intersect_skills = set(map(str.lower, job.skills)) & set(
                    map(str.lower, resume.skills)
                )
                if job.skills:
                    numerator = sum(skill_idf.get(skill, 1.0) for skill in intersect_skills)
                    denominator = sum(skill_idf.get(skill.lower(), 1.0) for skill in map(str.lower, job.skills))
                    skill_overlaps.append(numerator / denominator if denominator else 0.0)
                else:
                    skill_overlaps.append(0.0)

                intersect_culture = set(map(str.lower, job.culture_tags)) & set(
                    map(str.lower, resume.culture_tags)
                )
                if job.culture_tags:
                    numerator = sum(culture_idf.get(tag, 1.0) for tag in intersect_culture)
                    denominator = sum(
                        culture_idf.get(tag.lower(), 1.0) for tag in map(str.lower, job.culture_tags)
                    )
                    culture_overlaps.append(numerator / denominator if denominator else 0.0)
                else:
                    culture_overlaps.append(0.0)

    combined_scores = []
    for idx, resume in enumerate(resumes_list):
        parts: list[tuple[float, float, str]] = []

        if RankingStrategy.GENERAL in active_strategies:
            general = strategy_scores[RankingStrategy.GENERAL][idx]
            parts.append((general, weights.general, f"general={general:.3f}"))
        else:
            general = 0.0

        if RankingStrategy.SKILLS in active_strategies:
            skills = strategy_scores[RankingStrategy.SKILLS][idx]
            parts.append((skills, weights.skills, f"skills={skills:.3f}"))
            skill_overlap = skill_overlaps[idx]
            parts.append((skill_overlap, weights.skill_overlap, f"skill_overlap={skill_overlap:.2f}"))
        else:
            skills = 0.0
            skill_overlap = 0.0

        if RankingStrategy.CULTURE in active_strategies:
            culture = strategy_scores[RankingStrategy.CULTURE][idx]
            parts.append((culture, weights.culture, f"culture={culture:.3f}"))
            culture_overlap = culture_overlaps[idx]
            parts.append(
                (culture_overlap, weights.culture_overlap, f"culture_overlap={culture_overlap:.2f}")
            )
        else:
            culture = 0.0
            culture_overlap = 0.0

        if len(requirement_scores) > idx:
            requirement = requirement_scores[idx]
        else:
            requirement = _requirements_score(job, resume)
            requirement_scores.append(requirement)

        if requirement is not None and weights.requirements > 0:
            req_score, label = requirement
            parts.append((req_score, weights.requirements, f"requirements={label}"))

        numerator = sum(score * weight for score, weight, _ in parts)
        denominator = sum(weight for _, weight, _ in parts) or 1.0
        score = numerator / denominator
        detail = ", ".join(label for *_, label in parts) or "no strategies applied"

        combined_scores.append(RankingResult(resume=resume, score=score, detail=detail))

    normalized = _normalize_scores(np.array([result.score for result in combined_scores]))
    for norm_score, result in zip(normalized, combined_scores):
        result.score = float(norm_score)

    return sorted(combined_scores, key=lambda r: r.score, reverse=True)


def rank_jobs_for_resume(
    resume: Resume,
    jobs: Iterable[JobRequirement],
    weights: StrategyWeights | None = None,
    model_name: str = "all-MiniLM-L6-v2",
    backend: str = "auto",
    cache: EmbeddingCache | None = None,
    strategies: Sequence[str] | None = None,
) -> List[JobMatchResult]:
    """Rank jobs for a given resume using the same strategy pipeline."""

    weights = weights or StrategyWeights()
    jobs_list = list(jobs)
    active_strategies = list(strategies or RankingStrategy.all())
    unknown = set(active_strategies) - set(RankingStrategy.all())
    if unknown:
        raise ValueError(f"Unknown strategies requested: {', '.join(sorted(unknown))}")

    def _idf_map(extractor: callable) -> dict[str, float]:
        counts: dict[str, int] = {}
        for job in jobs_list:
            for token in set(map(str.lower, extractor(job))):
                counts[token] = counts.get(token, 0) + 1
        total = len(jobs_list)
        return {token: 1 + np.log((total + 1) / (freq + 1)) for token, freq in counts.items()}

    skill_idf = _idf_map(lambda j: j.skills)
    culture_idf = _idf_map(lambda j: j.culture_tags)

    strategy_scores = {strategy: [] for strategy in active_strategies}
    skill_overlaps: list[float] = []
    culture_overlaps: list[float] = []
    requirement_scores: list[tuple[float, str] | None] = []

    for strategy in active_strategies:
        preparer = PREPARATION_PIPELINE[strategy]
        for job in jobs_list:
            texts, job_count = preparer(job, resume)
            embeddings = embed_texts(
                texts, model_name=model_name, backend=backend, cache=cache
            )
            job_vec = embeddings[:job_count].mean(axis=0, keepdims=True)
            resume_vec = embeddings[job_count:].mean(axis=0, keepdims=True)
            strategy_scores[strategy].append(_score_pair(job_vec, resume_vec))

        if strategy == RankingStrategy.SKILLS:
            for job in jobs_list:
                intersect_skills = set(map(str.lower, job.skills)) & set(
                    map(str.lower, resume.skills)
                )
                if resume.skills:
                    numerator = sum(skill_idf.get(skill, 1.0) for skill in intersect_skills)
                    denominator = sum(
                        skill_idf.get(skill.lower(), 1.0)
                        for skill in map(str.lower, resume.skills)
                    )
                    skill_overlaps.append(numerator / denominator if denominator else 0.0)
                else:
                    skill_overlaps.append(0.0)

                intersect_culture = set(map(str.lower, job.culture_tags)) & set(
                    map(str.lower, resume.culture_tags)
                )
                if resume.culture_tags:
                    numerator = sum(culture_idf.get(tag, 1.0) for tag in intersect_culture)
                    denominator = sum(
                        culture_idf.get(tag.lower(), 1.0)
                        for tag in map(str.lower, resume.culture_tags)
                    )
                    culture_overlaps.append(numerator / denominator if denominator else 0.0)
                else:
                    culture_overlaps.append(0.0)

    combined_scores: list[JobMatchResult] = []
    for idx, job in enumerate(jobs_list):
        parts: list[tuple[float, float, str]] = []

        if RankingStrategy.GENERAL in active_strategies:
            general = strategy_scores[RankingStrategy.GENERAL][idx]
            parts.append((general, weights.general, f"general={general:.3f}"))

        if RankingStrategy.SKILLS in active_strategies:
            skills = strategy_scores[RankingStrategy.SKILLS][idx]
            parts.append((skills, weights.skills, f"skills={skills:.3f}"))
            skill_overlap = skill_overlaps[idx]
            parts.append((skill_overlap, weights.skill_overlap, f"skill_overlap={skill_overlap:.2f}"))

        if RankingStrategy.CULTURE in active_strategies:
            culture = strategy_scores[RankingStrategy.CULTURE][idx]
            parts.append((culture, weights.culture, f"culture={culture:.3f}"))
            culture_overlap = culture_overlaps[idx]
            parts.append(
                (culture_overlap, weights.culture_overlap, f"culture_overlap={culture_overlap:.2f}")
            )

        if len(requirement_scores) > idx:
            requirement = requirement_scores[idx]
        else:
            requirement = _requirements_score(job, resume)
            requirement_scores.append(requirement)

        if requirement is not None and weights.requirements > 0:
            req_score, label = requirement
            parts.append((req_score, weights.requirements, f"requirements={label}"))

        numerator = sum(score * weight for score, weight, _ in parts)
        denominator = sum(weight for _, weight, _ in parts) or 1.0
        score = numerator / denominator
        detail = ", ".join(label for *_, label in parts) or "no strategies applied"

        combined_scores.append(JobMatchResult(job=job, score=score, detail=detail))

    normalized = _normalize_scores(np.array([result.score for result in combined_scores]))
    for norm_score, result in zip(normalized, combined_scores):
        result.score = float(norm_score)

    return sorted(combined_scores, key=lambda r: r.score, reverse=True)
