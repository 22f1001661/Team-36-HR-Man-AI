# Team-36-HR-Man-AI

Resume ranking utilities for evaluating candidate fit across general alignment, skills, culture, and optional
requirements like years of experience and notice period. The library supports the following scoring strategies:

- **General semantic fit** across the job title, description, and a candidate's summary and experience.
- **Skill alignment** using only extracted skills from both the job and resume.
- **Culture fit** comparing culture tags such as values, team style, or company environment.

SentenceTransformers embeddings are used when available, with a TF-IDF fallback to keep the package portable on
Windows, macOS, and Linux without GPU drivers or heavy installs.

## Quick start

1. Install dependencies **and** the local package:

   ```bash
   pip install -r requirements.txt
   ```

   The requirements file installs dependencies and the local package so that `hr_ranking` can be
   imported when running the example script. By default, a lightweight TF-IDF embedding backend is used for maximum portability.

2. Run the sample scripts to see ranked output and populate the embedding cache:

   ```bash
   python -m examples.rank_resumes
   python -m examples.rank_jobs_for_resume
   ```

3. Integrate into your pipeline:

   ```python
   from hr_ranking import JobRequirement, Resume, StrategyWeights, rank_resumes

   job = JobRequirement(
       title="ML Engineer",
       description="Productionize LLM-powered ranking features for hiring.",
       skills=["python", "transformers", "mlops"],
       culture_tags=["fast-paced", "builder"],
       min_years_experience=4,
       max_notice_period_days=45,
   )

   candidates = [
       Resume(
           name="Kai",
           summary="ML engineer with recommender systems experience",
           skills=["python", "recsys", "pytorch"],
           experience=["Owns ranking stack for consumer marketplace"],
           culture_tags=["fast-paced", "impact-driven"],
           years_experience=5,
           notice_period_days=30,
       ),
   ]

   results = rank_resumes(job, candidates, weights=StrategyWeights())
   for result in results:
       print(result.resume.name, result.score, result.detail)
   ```

### Sample data and caching

- `data/jobs/sample_job.json` provides a job description for testing.
- Additional sample roles (data engineer and product manager) live in `data/jobs` to exercise reverse job matching.
- `data/resumes/expanded_resumes.json` contains 108 varied resumes across ML, product, data, engineering, and people-ops
  roles to help experiment with ranking behavior on a larger set of candidates.
- `data/resumes/sample_resumes.json` offers a smaller sample if you prefer a quicker run.
- Embeddings are cached automatically when you pass an `EmbeddingCache` (used in the example). Cached vectors live at
  `~/.hr_ranking_cache/embeddings.json` by default so repeat runs are faster and avoid re-encoding unchanged text.

### Spin up the realtime ranking microservice

A FastAPI microservice is included for API access. It uses SQLAlchemy with a default SQLite file (`hr_ranking.db`) but
can point to Postgres via `DATABASE_URL`. Job and application CRUD events are persisted so the AI layer stays in sync
with a primary product API.

1. Start the server (hot reload optional). The repo uses a `/src` layout, so the
   helper script injects that path for you:

   ```bash
   # Optionally point to the same DB your Django service uses
   export DATABASE_URL=postgresql+psycopg2://user:password@localhost:5432/hr
   ./scripts/run_api.sh
   ```

2. Mirror job CRUD from the main backend:

   ```bash
   # Upsert a job (you can pass your Django job ID so both services agree)
   curl -X POST http://localhost:8000/jobs \
     -H "Content-Type: application/json" \
     -d '{"job_id":"1234","title":"Data Scientist","description":"Rank resumes with embeddings","skills":["python","ml"],"culture_tags":["collaborative"],"min_years_experience":3,"max_notice_period_days":60}'

   # Update a job in-place when the primary backend changes
   curl -X PUT http://localhost:8000/jobs/1234 \
     -H "Content-Type: application/json" \
     -d '{"title":"Senior Data Scientist","description":"Lead ranking features","skills":["python","mlops"],"culture_tags":["collaborative"]}'
   ```

3. Keep applications in sync (create, update, delete):

   ```bash
   # Create or update an application (application_id is optional if you want the service to generate it)
   curl -X POST http://localhost:8000/jobs/1234/applications \
     -H "Content-Type: application/json" \
     -d '{"application_id":"app-7","name":"Asha","summary":"Analytics lead","skills":["python","sql"],"experience":["Built churn model"],"culture_tags":["collaborative"],"years_experience":6,"notice_period_days":30}'

   # Delete an application and force rankings to refresh
   curl -X DELETE http://localhost:8000/jobs/1234/applications/app-7
   ```

4. Trigger ranking and fetch real-time results:

   ```bash
   # Enqueue ranking work (runs in a background thread and caches embeddings on disk)
   curl -X POST http://localhost:8000/jobs/1234/process \
     -H "Content-Type: application/json" \
     -d '{"backend":"auto","strategies":["general","skills","culture"]}'

   # Poll status (pending -> queued -> processing -> ready or error)
   curl http://localhost:8000/jobs/1234/status

   # Fetch ranked, paginated results including the original application IDs
   curl "http://localhost:8000/jobs/1234/rankings?page=1&page_size=10"
   ```

5. Suggest jobs for a resume using all stored job postings:

   ```bash
   curl -X POST http://localhost:8000/jobs/match \
     -H "Content-Type: application/json" \
     -d '{"resume":{"name":"Asha","summary":"Analytics lead","skills":["python","sql"],"experience":["Built churn model"],"culture_tags":["collaborative"],"years_experience":6,"notice_period_days":30}}'
   ```

Processing happens asynchronously; rankings and statuses are persisted so the frontend can call the AI service directly
without losing state after a restart. CRUD updates from the main site reset the job to `pending` and clear stale
rankings so a fresh process run reflects the latest resumes.

### Optional: higher-quality embeddings

If you want transformer-based embeddings, install the optional dependency and ensure PyTorch has platform-appropriate
prerequisites (on Windows you may need the Visual C++ Redistributable and CPU-only torch wheel):

```bash
pip install ".[transformers]"
```

Then call `rank_resumes(..., model_name="all-MiniLM-L6-v2", backend="sentence-transformer")`. With `backend="auto"`
(the default), the library will try a transformer backend first and fall back to TF-IDF if it is unavailable or fails to load.

## How ranking works

- **Embeddings**: Every strategy builds two texts: one for the job requirement and one for the resume slice being compared. They
  are embedded with either a transformer model (when installed) or a portable character-ngrams TF-IDF hashing backend and
  normalized.
- **Similarity**: Cosine similarity scores each slice (general, skills, culture) independently. The general slice pools the job title, description, skills, and culture tags against the resume summary, experience, skills, and culture tags so the combined score reflects all prepared fields.
- **Overlap boosts**: Skills and culture matches are boosted with Jaccard-style coverage that favors rarer tokens in the current
  pool of resumes.
- **Weighting**: Scores are combined using `StrategyWeights`, then min-max normalized to stay in (0, 1) without collapsing ties to
  hard zeros or ones.
- **Extensibility**: Add new strategies by extending `RankingStrategy` and `PREPARATION_PIPELINE` in `src/hr_ranking/ranking.py`.

### Paging and strategy control

- Use `strategies=[...]` when calling `rank_resumes` to focus on the dimensions that matter for a given view (e.g., only
  `RankingStrategy.SKILLS` and `RankingStrategy.CULTURE` for a fast pre-screen, or `RankingStrategy.GENERAL` for broad fit).
- After sorting, call `paginate_results(results, page=1, page_size=20)` to return a `RankingPage` with navigation helpers
  (`has_next`, `has_prev`, and `total_pages`). Pages are 1-indexed and automatically clamp to valid bounds, making them safe
  to drive directly from user input.

## Project layout

- `src/hr_ranking/models.py` – data structures for jobs, resumes, and scores.
- `src/hr_ranking/embeddings.py` – embedding helpers with transformer and portable hashing backends plus optional caching (cache
  is skipped for the hashing fallback to avoid bloated files).
- `src/hr_ranking/ranking.py` – multi-strategy ranking logic.
- `src/hr_ranking/io.py` – helpers to read job and resume data from JSON files.
- `examples/rank_resumes.py` – runnable example demonstrating outputs against the bundled datasets.

## Notes

- Skills and culture tags should come from your upstream extraction pipeline. The ranking module assumes these lists are available
  and will down-weight very common tokens so rare matches stand out.
- To bias the ranking toward skills or culture, adjust `StrategyWeights` when calling `rank_resumes`.
