"""Data models for the resume ranking pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class JobRequirement:
    """Structured representation of a job posting.

    Attributes:
        title: Title of the role.
        description: Free-text description of responsibilities and qualifications.
        skills: List of required or preferred skills.
        culture_tags: Words or short phrases that describe the company culture.
        min_years_experience: Optional target for minimum years of experience.
        max_notice_period_days: Optional upper bound for acceptable notice period.
    """

    title: str
    description: str
    skills: List[str] = field(default_factory=list)
    culture_tags: List[str] = field(default_factory=list)
    min_years_experience: float | None = None
    max_notice_period_days: int | None = None
    job_id: str | None = None


@dataclass
class Resume:
    """Simplified resume information needed for ranking."""

    name: str
    summary: str
    skills: List[str] = field(default_factory=list)
    experience: List[str] = field(default_factory=list)
    culture_tags: List[str] = field(default_factory=list)
    application_id: str | None = None
    years_experience: float | None = None
    notice_period_days: int | None = None

    def combined_experience(self) -> str:
        """Return the work history as a single string."""

        return "\n".join(self.experience)


@dataclass
class StrategyWeights:
    """Weights that control how much each ranking dimension matters.

    These defaults focus equally on skills and context for the general
    strategy and prioritize skills for the skill-specific strategy.
    """

    general: float = 0.4
    skills: float = 0.3
    culture: float = 0.2
    skill_overlap: float = 0.07
    culture_overlap: float = 0.03
    requirements: float = 0.1


@dataclass
class RankingResult:
    """Score assigned to a resume."""

    resume: Resume
    score: float
    detail: str


@dataclass
class JobMatchResult:
    """Score assigned when matching a resume to a job posting."""

    job: JobRequirement
    score: float
    detail: str


@dataclass
class RankingPage:
    """A slice of ordered ``RankingResult`` instances for pagination."""

    items: List[RankingResult]
    page: int
    page_size: int
    total_items: int

    @property
    def total_pages(self) -> int:
        return max(1, (self.total_items + self.page_size - 1) // self.page_size)

    @property
    def has_next(self) -> bool:
        return self.page < self.total_pages

    @property
    def has_prev(self) -> bool:
        return self.page > 1
