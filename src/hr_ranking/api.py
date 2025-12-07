"""FastAPI microservice for real-time resume ranking backed by SQL storage.

This service is intended to sit beside an existing Django-powered product API
while owning the AI/ranking layer. Jobs and applications are kept in a shared
relational database so that:

- The AI service can react to CRUD changes coming from the primary backend.
- Embeddings are computed once and cached on disk while rankings are persisted
  for real-time, paginated fetches.
- The service remains easy to run locally (SQLite by default) but can point to
  the same Postgres instance used by Django via ``DATABASE_URL``.
"""

from __future__ import annotations

import os
import queue
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import List, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import importlib
try:
    # Some environments (numpy >=2.1 or similar) may remove certain symbols that
    # older dependencies expect to import from numpy.core.numeric. Patch the
    # loaded module to provide a sensible fallback so scikit-learn / other libs
    # do not fail during import.
    numeric = importlib.import_module("numpy.core.numeric")
    if not hasattr(numeric, "ComplexWarning"):
        numeric.ComplexWarning = Warning
except Exception:
    # Best-effort fallback — safe to ignore if numpy isn't installed yet.
    pass
from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from .embeddings import EmbeddingCache
from .models import JobRequirement, Resume, StrategyWeights
from .ranking import RankingStrategy, rank_jobs_for_resume, rank_resumes

Base = declarative_base()


class JobRecord(Base):
    __tablename__ = "jobs"

    job_id = Column(String, primary_key=True)
    title = Column(String, nullable=False)
    description = Column(Text, default="")
    skills = Column(JSON, default=list)
    culture_tags = Column(JSON, default=list)
    min_years_experience = Column(Float, nullable=True)
    max_notice_period_days = Column(Integer, nullable=True)
    status = Column(String, default="pending")
    last_error = Column(Text, nullable=True)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ApplicationRecord(Base):
    __tablename__ = "applications"

    application_id = Column(String, primary_key=True)
    candidate_id = Column(String, ForeignKey("candidates.candidate_id", ondelete="SET NULL"), index=True)
    job_id = Column(String, ForeignKey("jobs.job_id", ondelete="CASCADE"), index=True, nullable=False)
    name = Column(String, nullable=False)
    summary = Column(Text, default="")
    skills = Column(JSON, default=list)
    experience = Column(JSON, default=list)
    culture_tags = Column(JSON, default=list)
    years_experience = Column(Float, nullable=True)
    notice_period_days = Column(Integer, nullable=True)
    resume_hash = Column(String, nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class CandidateRecord(Base):
    __tablename__ = "candidates"

    candidate_id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    summary = Column(Text, default="")
    skills = Column(JSON, default=list)
    experience = Column(JSON, default=list)
    culture_tags = Column(JSON, default=list)
    years_experience = Column(Float, nullable=True)
    notice_period_days = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class RankingRecord(Base):
    __tablename__ = "rankings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String, index=True, nullable=False)
    application_id = Column(String, nullable=False)
    name = Column(String, nullable=False)
    score = Column(Float, nullable=False)
    detail = Column(Text, default="")
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class JobPayload(BaseModel):
    job_id: Optional[str] = Field(
        None, description="Optional external job identifier from Django."
    )
    title: str = Field(..., description="Title of the role")
    description: str = Field("", description="Full job description")
    skills: List[str] = Field(default_factory=list, description="Required skills")
    culture_tags: List[str] = Field(default_factory=list, description="Culture tags")
    min_years_experience: Optional[float] = Field(
        None, description="Optional minimum years of experience"
    )
    max_notice_period_days: Optional[int] = Field(
        None, description="Optional maximum notice period in days"
    )


class JobResponse(BaseModel):
    job_id: str
    title: str
    description: str
    skills: List[str]
    culture_tags: List[str]
    min_years_experience: Optional[float]
    max_notice_period_days: Optional[int]
    status: str
    resume_count: int
    last_error: Optional[str]
    updated_at: datetime


class ResumePayload(BaseModel):
    application_id: Optional[str] = Field(
        None, description="Optional external application identifier from Django."
    )
    candidate_id: Optional[str] = Field(
        None, description="Optional candidate profile identifier this application belongs to."
    )
    name: str
    summary: str = ""
    skills: List[str] = Field(default_factory=list)
    experience: List[str] = Field(default_factory=list)
    culture_tags: List[str] = Field(default_factory=list)
    years_experience: Optional[float] = Field(
        None, description="Optional total years of experience"
    )
    notice_period_days: Optional[int] = Field(
        None, description="Optional notice period in days"
    )


class ApplicationResponse(BaseModel):
    application_id: str
    candidate_id: Optional[str]
    job_id: str
    name: str
    summary: str
    skills: List[str]
    experience: List[str]
    culture_tags: List[str]
    years_experience: Optional[float]
    notice_period_days: Optional[int]
    updated_at: datetime


class CandidatePayload(BaseModel):
    candidate_id: Optional[str] = Field(
        None, description="Optional external candidate identifier from Django."
    )
    name: str
    summary: str = ""
    skills: List[str] = Field(default_factory=list)
    experience: List[str] = Field(default_factory=list)
    culture_tags: List[str] = Field(default_factory=list)
    years_experience: Optional[float] = Field(
        None, description="Optional total years of experience"
    )
    notice_period_days: Optional[int] = Field(
        None, description="Optional notice period in days"
    )


class CandidateResponse(BaseModel):
    candidate_id: str
    name: str
    summary: str
    skills: List[str]
    experience: List[str]
    culture_tags: List[str]
    years_experience: Optional[float]
    notice_period_days: Optional[int]
    created_at: datetime
    updated_at: datetime


class WeightPayload(BaseModel):
    general: Optional[float] = None
    skills: Optional[float] = None
    culture: Optional[float] = None
    skill_overlap: Optional[float] = None
    culture_overlap: Optional[float] = None
    requirements: Optional[float] = None

    def to_weights(self, defaults: StrategyWeights | None = None) -> StrategyWeights:
        defaults = defaults or StrategyWeights()
        return StrategyWeights(
            general=self.general if self.general is not None else defaults.general,
            skills=self.skills if self.skills is not None else defaults.skills,
            culture=self.culture if self.culture is not None else defaults.culture,
            skill_overlap=
            self.skill_overlap if self.skill_overlap is not None else defaults.skill_overlap,
            culture_overlap=
            self.culture_overlap if self.culture_overlap is not None else defaults.culture_overlap,
            requirements=
            self.requirements if self.requirements is not None else defaults.requirements,
        )


class ProcessRequest(BaseModel):
    weights: Optional[WeightPayload] = None
    model_name: str = Field(
        "all-MiniLM-L6-v2",
        description="Model name used when the transformer backend is available",
    )
    backend: Literal["auto", "sentence-transformer", "tfidf"] = "auto"
    strategies: Optional[List[str]] = Field(
        None, description="Subset of strategies to apply (default: all)"
    )


class JobMatchRequest(BaseModel):
    resume: ResumePayload
    weights: Optional[WeightPayload] = None
    job_ids: Optional[List[str]] = Field(
        None, description="Optional list of job IDs to restrict the search scope"
    )
    model_name: str = Field(
        "all-MiniLM-L6-v2",
        description="Model name used when the transformer backend is available",
    )
    backend: Literal["auto", "sentence-transformer", "tfidf"] = "auto"
    strategies: Optional[List[str]] = Field(
        None, description="Subset of strategies to apply (default: all)"
    )


class CandidateMatchRequest(BaseModel):
    weights: Optional[WeightPayload] = None
    job_ids: Optional[List[str]] = Field(
        None, description="Optional list of job IDs to restrict the search scope"
    )
    model_name: str = Field(
        "all-MiniLM-L6-v2",
        description="Model name used when the transformer backend is available",
    )
    backend: Literal["auto", "sentence-transformer", "tfidf"] = "auto"
    strategies: Optional[List[str]] = Field(
        None, description="Subset of strategies to apply (default: all)"
    )


class StatusResponse(BaseModel):
    job_id: str
    status: Literal["pending", "queued", "processing", "ready", "error"]
    resume_count: int
    last_error: Optional[str]
    updated_at: datetime


class RankingItem(BaseModel):
    application_id: str
    name: str
    score: float
    detail: str


class RankingResponse(BaseModel):
    job_id: str
    status: str
    page: int
    page_size: int
    total_items: int
    items: List[RankingItem]


class JobMatchItem(BaseModel):
    job_id: str
    title: str
    score: float
    detail: str
    min_years_experience: Optional[float]
    max_notice_period_days: Optional[int]


class JobMatchResponse(BaseModel):
    page: int
    page_size: int
    total_items: int
    items: List[JobMatchItem]


class CandidateDiscoveryItem(BaseModel):
    application_id: str
    name: str
    match_percent: float
    score: float
    detail: str
    created_at: datetime


class CandidateDiscoveryResponse(BaseModel):
    job_id: str
    candidates: List[CandidateDiscoveryItem]
    total: int
    page: int
    page_size: int


class ResumeOverridePayload(BaseModel):
    application_id: Optional[str] = None
    name: Optional[str] = None
    summary: Optional[str] = None
    skills: Optional[List[str]] = None
    experience: Optional[List[str]] = None
    culture_tags: Optional[List[str]] = None
    years_experience: Optional[float] = None
    notice_period_days: Optional[int] = None


class CandidateApplicationRequest(BaseModel):
    overrides: Optional[ResumeOverridePayload] = Field(
        None,
        description="Optional override values applied on top of the stored candidate profile",
    )


@dataclass
class PendingProcess:
    job_id: str
    request: ProcessRequest


def _hash_resume(payload: ResumePayload) -> str:
    digest = sha256()
    digest.update((payload.candidate_id or "").encode("utf-8"))
    digest.update(payload.name.encode("utf-8"))
    digest.update(payload.summary.encode("utf-8"))
    digest.update("::".join(payload.skills).encode("utf-8"))
    digest.update("::".join(payload.experience).encode("utf-8"))
    digest.update("::".join(payload.culture_tags).encode("utf-8"))
    digest.update(str(payload.years_experience or "").encode("utf-8"))
    digest.update(str(payload.notice_period_days or "").encode("utf-8"))
    return digest.hexdigest()


class JobStore:
    """SQL-backed store that coordinates ranking work and state."""

    def __init__(self, cache: EmbeddingCache | None = None) -> None:
        self.cache = cache or EmbeddingCache()
        database_url = os.getenv("DATABASE_URL", "sqlite:///./hr_ranking.db")
        self.engine = create_engine(database_url, future=True)
        Base.metadata.create_all(self.engine)
        self._run_schema_migrations()
        self._Session = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)
        self._queue: queue.Queue[PendingProcess] = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _session(self) -> Session:
        return self._Session()

    def _run_schema_migrations(self) -> None:
        inspector = inspect(self.engine)
        tables = set(inspector.get_table_names())
        if "applications" not in tables:
            return

        columns = {column["name"] for column in inspector.get_columns("applications")}

        if "candidate_id" not in columns:
            with self.engine.begin() as conn:
                conn.execute(text("ALTER TABLE applications ADD COLUMN candidate_id VARCHAR"))
            columns.add("candidate_id")

        indexes = {index["name"] for index in inspector.get_indexes("applications")}
        if "ix_applications_candidate_id" not in indexes and "candidate_id" in columns:
            with self.engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE INDEX ix_applications_candidate_id ON applications(candidate_id)"
                    )
                )

    # ---- Candidate CRUD ----

    def upsert_candidate(self, payload: CandidatePayload, candidate_id: str | None = None) -> str:
        candidate_id = candidate_id or payload.candidate_id or uuid.uuid4().hex
        with self._session() as session:
            record = session.get(CandidateRecord, candidate_id)
            if record is None:
                record = CandidateRecord(candidate_id=candidate_id)
                session.add(record)
            record.name = payload.name
            record.summary = payload.summary
            record.skills = payload.skills
            record.experience = payload.experience
            record.culture_tags = payload.culture_tags
            record.years_experience = payload.years_experience
            record.notice_period_days = payload.notice_period_days
            session.commit()
        return candidate_id

    def get_candidate(self, candidate_id: str) -> CandidateResponse:
        with self._session() as session:
            record = session.get(CandidateRecord, candidate_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Candidate not found")
            return CandidateResponse(
                candidate_id=record.candidate_id,
                name=record.name,
                summary=record.summary,
                skills=record.skills or [],
                experience=record.experience or [],
                culture_tags=record.culture_tags or [],
                years_experience=record.years_experience,
                notice_period_days=record.notice_period_days,
                created_at=record.created_at or datetime.now(timezone.utc),
                updated_at=record.updated_at or datetime.now(timezone.utc),
            )

    def delete_candidate(self, candidate_id: str) -> None:
        with self._session() as session:
            record = session.get(CandidateRecord, candidate_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Candidate not found")
            session.execute(
                delete(ApplicationRecord).where(ApplicationRecord.candidate_id == candidate_id)
            )
            session.delete(record)
            session.commit()

    def list_candidates(self) -> List[CandidateResponse]:
        with self._session() as session:
            records = session.scalars(select(CandidateRecord).order_by(CandidateRecord.created_at)).all()
            return [
                CandidateResponse(
                    candidate_id=rec.candidate_id,
                    name=rec.name,
                    summary=rec.summary,
                    skills=rec.skills or [],
                    experience=rec.experience or [],
                    culture_tags=rec.culture_tags or [],
                    years_experience=rec.years_experience,
                    notice_period_days=rec.notice_period_days,
                    created_at=rec.created_at or datetime.now(timezone.utc),
                    updated_at=rec.updated_at or datetime.now(timezone.utc),
                )
                for rec in records
            ]

    def upsert_job(self, payload: JobPayload, job_id: str | None = None) -> str:
        job_id = job_id or payload.job_id or uuid.uuid4().hex
        with self._session() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                record = JobRecord(job_id=job_id)
                session.add(record)
            record.title = payload.title
            record.description = payload.description
            record.skills = payload.skills
            record.culture_tags = payload.culture_tags
            record.min_years_experience = payload.min_years_experience
            record.max_notice_period_days = payload.max_notice_period_days
            record.status = "pending"
            record.last_error = None
            session.execute(delete(RankingRecord).where(RankingRecord.job_id == job_id))
            session.commit()
        return job_id

    def get_job(self, job_id: str) -> JobResponse:
        with self._session() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            resume_count = session.scalar(
                select(func.count()).select_from(ApplicationRecord).where(ApplicationRecord.job_id == job_id)
            )
            return JobResponse(
                job_id=job_id,
                title=record.title,
                description=record.description,
                skills=record.skills or [],
                culture_tags=record.culture_tags or [],
                min_years_experience=record.min_years_experience,
                max_notice_period_days=record.max_notice_period_days,
                status=record.status,
                resume_count=resume_count or 0,
                last_error=record.last_error,
                updated_at=record.updated_at or datetime.now(timezone.utc),
            )

    def delete_job(self, job_id: str) -> None:
        with self._session() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            session.delete(record)
            session.execute(delete(ApplicationRecord).where(ApplicationRecord.job_id == job_id))
            session.execute(delete(RankingRecord).where(RankingRecord.job_id == job_id))
            session.commit()

    def upsert_application(
        self, job_id: str, payload: ResumePayload, application_id: str | None = None
    ) -> str:
        application_id = application_id or payload.application_id or uuid.uuid4().hex
        resume_hash = _hash_resume(payload)
        with self._session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            if payload.candidate_id:
                candidate = session.get(CandidateRecord, payload.candidate_id)
                if candidate is None:
                    raise HTTPException(status_code=404, detail="Candidate not found")
            record = session.get(ApplicationRecord, application_id)
            if record is None:
                record = ApplicationRecord(job_id=job_id, application_id=application_id)
                session.add(record)
            record.candidate_id = payload.candidate_id
            record.name = payload.name
            record.summary = payload.summary
            record.skills = payload.skills
            record.experience = payload.experience
            record.culture_tags = payload.culture_tags
            record.years_experience = payload.years_experience
            record.notice_period_days = payload.notice_period_days
            record.resume_hash = resume_hash
            job.status = "pending"
            job.last_error = None
            session.execute(delete(RankingRecord).where(RankingRecord.job_id == job_id))
            session.commit()
            return application_id

    def list_applications(self, job_id: str) -> List[ApplicationResponse]:
        with self._session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            records = session.scalars(
                select(ApplicationRecord).where(ApplicationRecord.job_id == job_id).order_by(ApplicationRecord.created_at)
            ).all()
            return [
                ApplicationResponse(
                    application_id=rec.application_id,
                    candidate_id=rec.candidate_id,
                    job_id=rec.job_id,
                    name=rec.name,
                    summary=rec.summary,
                    skills=rec.skills or [],
                    experience=rec.experience or [],
                    culture_tags=rec.culture_tags or [],
                    years_experience=rec.years_experience,
                    notice_period_days=rec.notice_period_days,
                    updated_at=rec.updated_at or datetime.now(timezone.utc),
                )
                for rec in records
            ]

    def delete_application(self, job_id: str, application_id: str) -> None:
        with self._session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            record = session.get(ApplicationRecord, application_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Application not found")
            session.delete(record)
            session.execute(delete(RankingRecord).where(RankingRecord.job_id == job_id))
            job.status = "pending"
            session.commit()

    def _merge_candidate_overrides(
        self, candidate: CandidateResponse, overrides: ResumeOverridePayload | None
    ) -> ResumePayload:
        overrides = overrides or ResumeOverridePayload()
        return ResumePayload(
            application_id=overrides.application_id,
            candidate_id=candidate.candidate_id,
            name=overrides.name or candidate.name,
            summary=overrides.summary or candidate.summary,
            skills=overrides.skills if overrides.skills is not None else candidate.skills,
            experience=
            overrides.experience if overrides.experience is not None else candidate.experience,
            culture_tags=
            overrides.culture_tags if overrides.culture_tags is not None else candidate.culture_tags,
            years_experience=
            overrides.years_experience if overrides.years_experience is not None else candidate.years_experience,
            notice_period_days=
            overrides.notice_period_days if overrides.notice_period_days is not None else candidate.notice_period_days,
        )

    def apply_candidate_to_job(
        self, candidate_id: str, job_id: str, overrides: ResumeOverridePayload | None
    ) -> ApplicationResponse:
        candidate = self.get_candidate(candidate_id)
        payload = self._merge_candidate_overrides(candidate, overrides)
        app_id = self.upsert_application(job_id, payload, application_id=payload.application_id)
        apps = self.list_applications(job_id)
        for app_rec in apps:
            if app_rec.application_id == app_id:
                return app_rec
        raise HTTPException(status_code=500, detail="Application not found after apply")

    def list_candidate_applications(self, candidate_id: str) -> List[ApplicationResponse]:
        with self._session() as session:
            candidate = session.get(CandidateRecord, candidate_id)
            if candidate is None:
                raise HTTPException(status_code=404, detail="Candidate not found")
            records = session.scalars(
                select(ApplicationRecord)
                .where(ApplicationRecord.candidate_id == candidate_id)
                .order_by(ApplicationRecord.created_at)
            ).all()
            return [
                ApplicationResponse(
                    application_id=rec.application_id,
                    candidate_id=rec.candidate_id,
                    job_id=rec.job_id,
                    name=rec.name,
                    summary=rec.summary,
                    skills=rec.skills or [],
                    experience=rec.experience or [],
                    culture_tags=rec.culture_tags or [],
                    years_experience=rec.years_experience,
                    notice_period_days=rec.notice_period_days,
                    updated_at=rec.updated_at or datetime.now(timezone.utc),
                )
                for rec in records
            ]

    def enqueue(self, job_id: str, request: ProcessRequest) -> None:
        with self._session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            job.status = "queued"
            job.last_error = None
            session.commit()
        self._queue.put(PendingProcess(job_id=job_id, request=request))

    def status(self, job_id: str) -> StatusResponse:
        with self._session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            resume_count = session.scalar(
                select(func.count()).select_from(ApplicationRecord).where(ApplicationRecord.job_id == job_id)
            )
            return StatusResponse(
                job_id=job_id,
                status=job.status,
                resume_count=resume_count or 0,
                last_error=job.last_error,
                updated_at=job.updated_at or datetime.now(timezone.utc),
            )

    def rankings(self, job_id: str, page: int, page_size: int) -> RankingResponse:
        with self._session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            total = session.scalar(
                select(func.count()).select_from(RankingRecord).where(RankingRecord.job_id == job_id)
            ) or 0
            page = max(page, 1)
            total_pages = max(1, (total + page_size - 1) // page_size)
            page = min(page, total_pages)
            start = (page - 1) * page_size
            records = session.scalars(
                select(RankingRecord)
                .where(RankingRecord.job_id == job_id)
                .order_by(RankingRecord.score.desc())
                .offset(start)
                .limit(page_size)
            ).all()
            items = [
                RankingItem(
                    application_id=rec.application_id,
                    name=rec.name,
                    score=rec.score,
                    detail=rec.detail,
                )
                for rec in records
            ]
            return RankingResponse(
                job_id=job_id,
                status=job.status,
                page=page,
                page_size=page_size,
                total_items=total,
                items=items,
            )

    def match_jobs(
        self, request: JobMatchRequest, page: int, page_size: int
    ) -> JobMatchResponse:
        if page_size < 1:
            raise HTTPException(status_code=400, detail="page_size must be >= 1")

        resume_payload = request.resume
        resume = Resume(
            name=resume_payload.name,
            summary=resume_payload.summary,
            skills=resume_payload.skills,
            experience=resume_payload.experience,
            culture_tags=resume_payload.culture_tags,
            years_experience=resume_payload.years_experience,
            notice_period_days=resume_payload.notice_period_days,
        )

        with self._session() as session:
            query = select(JobRecord)
            if request.job_ids:
                query = query.where(JobRecord.job_id.in_(request.job_ids))
            records = session.scalars(query).all()

        if not records:
            return JobMatchResponse(page=1, page_size=page_size, total_items=0, items=[])

        jobs = [
            JobRequirement(
                title=rec.title,
                description=rec.description,
                skills=rec.skills or [],
                culture_tags=rec.culture_tags or [],
                min_years_experience=rec.min_years_experience,
                max_notice_period_days=rec.max_notice_period_days,
                job_id=rec.job_id,
            )
            for rec in records
        ]

        weights = request.weights.to_weights() if request.weights else StrategyWeights()
        strategies = request.strategies or RankingStrategy.all()
        results = rank_jobs_for_resume(
            resume,
            jobs,
            weights=weights,
            model_name=request.model_name,
            backend=request.backend,
            cache=self.cache,
            strategies=strategies,
        )

        total = len(results)
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = min(max(1, page), total_pages)
        start = (page - 1) * page_size
        page_items = results[start : start + page_size]

        items = [
            JobMatchItem(
                job_id=result.job.job_id or "",
                title=result.job.title,
                score=result.score,
                detail=result.detail,
                min_years_experience=result.job.min_years_experience,
                max_notice_period_days=result.job.max_notice_period_days,
            )
            for result in page_items
        ]

        return JobMatchResponse(
            page=page,
            page_size=page_size,
            total_items=total,
            items=items,
        )

    def match_jobs_for_candidate(
        self, candidate_id: str, request: CandidateMatchRequest, page: int, page_size: int
    ) -> JobMatchResponse:
        candidate = self.get_candidate(candidate_id)
        resume_request = JobMatchRequest(
            resume=ResumePayload(
                candidate_id=candidate.candidate_id,
                name=candidate.name,
                summary=candidate.summary,
                skills=candidate.skills,
                experience=candidate.experience,
                culture_tags=candidate.culture_tags,
                years_experience=candidate.years_experience,
                notice_period_days=candidate.notice_period_days,
            ),
            weights=request.weights,
            job_ids=request.job_ids,
            model_name=request.model_name,
            backend=request.backend,
            strategies=request.strategies,
        )
        return self.match_jobs(resume_request, page=page, page_size=page_size)

    def get_ai_discovery(
        self, job_id: str, page: int, page_size: int
    ) -> CandidateDiscoveryResponse:
        """Get AI-ranked candidates with Match % for Smart Candidate Discovery."""
        with self._session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")

            total = session.scalar(
                select(func.count()).select_from(RankingRecord).where(RankingRecord.job_id == job_id)
            ) or 0

            page = max(page, 1)
            total_pages = max(1, (total + page_size - 1) // page_size)
            page = min(page, total_pages)
            start = (page - 1) * page_size

            records = session.scalars(
                select(RankingRecord)
                .where(RankingRecord.job_id == job_id)
                .order_by(RankingRecord.score.desc())
                .offset(start)
                .limit(page_size)
            ).all()

            candidates = [
                CandidateDiscoveryItem(
                    application_id=rec.application_id,
                    name=rec.name,
                    match_percent=rec.score * 100,
                    score=rec.score,
                    detail=rec.detail,
                    created_at=rec.created_at or datetime.now(timezone.utc),
                )
                for rec in records
            ]

            return CandidateDiscoveryResponse(
                job_id=job_id,
                candidates=candidates,
                total=total,
                page=page,
                page_size=page_size,
            )

    def _worker_loop(self) -> None:  # pragma: no cover - long-running thread
        while True:
            pending = self._queue.get()
            self._process_job(pending.job_id, pending.request)

    def _process_job(self, job_id: str, request: ProcessRequest) -> None:
        with self._session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                return
            job.status = "processing"
            job.last_error = None
            session.commit()

        try:
            resumes: list[Resume] = []
            with self._session() as session:
                records = session.scalars(
                    select(ApplicationRecord).where(ApplicationRecord.job_id == job_id)
                ).all()
                for rec in records:
                    resumes.append(
                        Resume(
                            name=rec.name,
                            summary=rec.summary,
                            skills=rec.skills or [],
                            experience=rec.experience or [],
                            culture_tags=rec.culture_tags or [],
                            application_id=rec.application_id,
                            years_experience=rec.years_experience,
                            notice_period_days=rec.notice_period_days,
                        )
                    )
                job_record = session.get(JobRecord, job_id)
                if job_record is None:
                    return
                job_requirement = JobRequirement(
                    title=job_record.title,
                    description=job_record.description,
                    skills=job_record.skills or [],
                    culture_tags=job_record.culture_tags or [],
                    min_years_experience=job_record.min_years_experience,
                    max_notice_period_days=job_record.max_notice_period_days,
                    job_id=job_record.job_id,
                )

            weights = request.weights.to_weights() if request.weights else StrategyWeights()
            strategies = request.strategies or RankingStrategy.all()
            results = rank_resumes(
                job_requirement,
                resumes,
                weights=weights,
                model_name=request.model_name,
                backend=request.backend,
                cache=self.cache,
                strategies=strategies,
            )

            with self._session() as session:
                session.execute(delete(RankingRecord).where(RankingRecord.job_id == job_id))
                for result in results:
                    session.add(
                        RankingRecord(
                            job_id=job_id,
                            application_id=result.resume.application_id or uuid.uuid4().hex,
                            name=result.resume.name,
                            score=result.score,
                            detail=result.detail,
                        )
                    )
                job = session.get(JobRecord, job_id)
                if job is None:
                    return
                job.status = "ready"
                job.last_error = None
                session.commit()
        except Exception as exc:  # pragma: no cover - defensive
            with self._session() as session:
                job = session.get(JobRecord, job_id)
                if job is None:
                    return
                job.status = "error"
                job.last_error = str(exc)
                session.commit()


def create_app(store: JobStore | None = None) -> FastAPI:
    """Return a fully configured FastAPI application."""

    store = store or JobStore()
    app = FastAPI(title="HR Ranking Service", version="0.2.0")

    # Enable CORS for browser-based clients (e.g., local frontends) so that
    # preflight ``OPTIONS`` requests succeed instead of returning ``405``.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Candidate profile APIs ---

    @app.get("/candidates", response_model=List[CandidateResponse], summary="List candidates")
    def list_candidates() -> List[CandidateResponse]:
        return store.list_candidates()

    @app.post("/candidates", response_model=CandidateResponse, summary="Create or upsert a candidate")
    def create_candidate(payload: CandidatePayload) -> CandidateResponse:
        candidate_id = store.upsert_candidate(payload)
        return store.get_candidate(candidate_id)

    @app.get("/candidates/{candidate_id}", response_model=CandidateResponse, summary="Fetch candidate")
    def fetch_candidate(candidate_id: str) -> CandidateResponse:
        return store.get_candidate(candidate_id)

    @app.put(
        "/candidates/{candidate_id}", response_model=CandidateResponse, summary="Update a candidate"
    )
    def update_candidate(candidate_id: str, payload: CandidatePayload) -> CandidateResponse:
        store.upsert_candidate(payload, candidate_id=candidate_id)
        return store.get_candidate(candidate_id)

    @app.delete(
        "/candidates/{candidate_id}", status_code=204, response_model=None, summary="Delete a candidate and their applications"
    )
    def delete_candidate(candidate_id: str) -> None:
        store.delete_candidate(candidate_id)

    @app.get(
        "/candidates/{candidate_id}/applications",
        response_model=List[ApplicationResponse],
        summary="List applications for a candidate",
    )
    def candidate_applications(candidate_id: str) -> List[ApplicationResponse]:
        return store.list_candidate_applications(candidate_id)

    @app.post(
        "/candidates/{candidate_id}/apply/{job_id}",
        response_model=ApplicationResponse,
        summary="Apply a stored candidate profile to a job",
    )
    def apply_candidate(
        candidate_id: str, job_id: str, request: CandidateApplicationRequest
    ) -> ApplicationResponse:
        return store.apply_candidate_to_job(candidate_id, job_id, request.overrides)

    @app.post("/jobs", response_model=JobResponse, summary="Create or upsert a job")
    def create_job(payload: JobPayload) -> JobResponse:
        job_id = store.upsert_job(payload)
        return store.get_job(job_id)

    @app.put("/jobs/{job_id}", response_model=JobResponse, summary="Update a job")
    def update_job(job_id: str, payload: JobPayload) -> JobResponse:
        store.upsert_job(payload, job_id=job_id)
        return store.get_job(job_id)

    @app.get("/jobs/{job_id}", response_model=JobResponse, summary="Fetch job state")
    def fetch_job(job_id: str) -> JobResponse:
        return store.get_job(job_id)

    @app.delete("/jobs/{job_id}", status_code=204, response_model=None, summary="Delete a job and its data")
    def remove_job(job_id: str) -> None:
        store.delete_job(job_id)

    @app.get(
        "/jobs/{job_id}/applications",
        response_model=List[ApplicationResponse],
        summary="List applications for a job",
    )
    def fetch_applications(job_id: str) -> List[ApplicationResponse]:
        return store.list_applications(job_id)

    @app.post(
        "/jobs/{job_id}/applications",
        response_model=ApplicationResponse,
        summary="Create or upsert an application",
    )
    def submit_application(job_id: str, payload: ResumePayload) -> ApplicationResponse:
        app_id = store.upsert_application(job_id, payload)
        apps = store.list_applications(job_id)
        for app_rec in apps:
            if app_rec.application_id == app_id:
                return app_rec
        raise HTTPException(status_code=500, detail="Application not found after upsert")

    @app.put(
        "/jobs/{job_id}/applications/{application_id}",
        response_model=ApplicationResponse,
        summary="Update an application",
    )
    def update_application(job_id: str, application_id: str, payload: ResumePayload) -> ApplicationResponse:
        store.upsert_application(job_id, payload, application_id=application_id)
        apps = store.list_applications(job_id)
        for app_rec in apps:
            if app_rec.application_id == application_id:
                return app_rec
        raise HTTPException(status_code=500, detail="Application not found after update")

    @app.delete(
        "/jobs/{job_id}/applications/{application_id}",
        status_code=204,
        response_model=None,
        summary="Delete an application",
    )
    def delete_application(job_id: str, application_id: str) -> None:
        store.delete_application(job_id, application_id)

    @app.post(
        "/jobs/{job_id}/process",
        status_code=202,
        summary="Enqueue ranking work for a job",
    )
    def process_job(job_id: str, request: ProcessRequest, background: BackgroundTasks) -> None:
        store.enqueue(job_id, request)
        background.add_task(lambda: None)

    @app.get(
        "/jobs/{job_id}/status",
        response_model=StatusResponse,
        summary="Check ranking status for a job",
    )
    def job_status(job_id: str) -> StatusResponse:
        return store.status(job_id)

    @app.get(
        "/jobs/{job_id}/rankings",
        response_model=RankingResponse,
        summary="Fetch paginated ranking results",
    )
    def job_rankings(
        job_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(10, ge=1, le=100),
    ) -> RankingResponse:
        return store.rankings(job_id, page=page, page_size=page_size)

    @app.post(
        "/jobs/match",
        response_model=JobMatchResponse,
        summary="Rank stored jobs for a provided resume",
    )
    def match_jobs(
        request: JobMatchRequest,
        page: int = Query(1, ge=1),
        page_size: int = Query(10, ge=1, le=100),
    ) -> JobMatchResponse:
        return store.match_jobs(request, page=page, page_size=page_size)

    @app.post(
        "/candidates/{candidate_id}/match",
        response_model=JobMatchResponse,
        summary="Rank stored jobs for a saved candidate profile",
    )
    def match_jobs_for_candidate(
        candidate_id: str,
        request: CandidateMatchRequest,
        page: int = Query(1, ge=1),
        page_size: int = Query(10, ge=1, le=100),
    ) -> JobMatchResponse:
        return store.match_jobs_for_candidate(candidate_id, request, page=page, page_size=page_size)

    @app.get(
        "/jobs/{job_id}/ai-discover",
        response_model=CandidateDiscoveryResponse,
        summary="Smart Candidate Discovery - AI-ranked candidates with Match %",
    )
    def ai_discover_candidates(
        job_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(10, ge=1, le=100),
    ) -> CandidateDiscoveryResponse:
        return store.get_ai_discovery(job_id, page=page, page_size=page_size)

    return app


# Create a default app for ``uvicorn hr_ranking.api:app`` convenience.
app = create_app()
