"""Example: rank resumes from disk and cache embeddings between runs."""

from pathlib import Path

from hr_ranking import (
    EmbeddingCache,
    RankingStrategy,
    StrategyWeights,
    load_job_requirement,
    load_resumes,
    paginate_results,
    rank_resumes,
)


ROOT = Path(__file__).resolve().parent.parent
job = load_job_requirement(ROOT / "data" / "jobs" / "sample_job.json")
candidates = load_resumes(ROOT / "data" / "resumes" / "expanded_resumes.json")

weights = StrategyWeights(general=0.4, skills=0.38, culture=0.12, requirements=0.1)
cache = EmbeddingCache()  # stores vectors in ~/.hr_ranking_cache/embeddings.json

# Example: run with all strategies including requirements for years of
# experience/notice period when present in the data.
strategies = RankingStrategy.all()

results = rank_resumes(
    job,
    candidates,
    weights=weights,
    cache=cache,
    strategies=strategies,
)

page = paginate_results(results, page=1, page_size=5)
tail_page = paginate_results(results, page=page.total_pages, page_size=3)

for result in page.items:
    print(f"{result.resume.name}: {result.score:.3f} ({result.detail})")

if tail_page.items:
    print("--- tail ---")
    for result in tail_page.items:
        print(f"{result.resume.name}: {result.score:.3f} ({result.detail})")

remaining = len(results) - (len(page.items) + len(tail_page.items))
if remaining > 0:
    print(
        f"...and {remaining} more candidates across {page.total_pages} pages "
        f"(viewed page {page.page} with size {page.page_size})"
    )
