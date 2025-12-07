"""Example: suggest best-fit jobs for a single resume."""

from pathlib import Path

from hr_ranking import (
    EmbeddingCache,
    RankingStrategy,
    StrategyWeights,
    load_job_requirement,
    load_resumes,
    rank_jobs_for_resume,
)

ROOT = Path(__file__).resolve().parent.parent
resume = load_resumes(ROOT / "data" / "resumes" / "sample_resumes.json", deduplicate=False)[0]
jobs = [
    load_job_requirement(ROOT / "data" / "jobs" / name)
    for name in [
        "sample_job.json",
        "data_engineer_job.json",
        "product_manager_job.json",
    ]
]

weights = StrategyWeights(general=0.4, skills=0.35, culture=0.15, requirements=0.1)
cache = EmbeddingCache()

results = rank_jobs_for_resume(
    resume,
    jobs,
    weights=weights,
    cache=cache,
    strategies=RankingStrategy.all(),
)

for result in results:
    print(f"{result.job.title}: {result.score:.3f} ({result.detail})")
