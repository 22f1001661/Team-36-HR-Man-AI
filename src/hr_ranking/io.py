"""Utilities for loading ranking data from disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

from .models import JobRequirement, Resume


def _read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def load_job_requirement(path: str | Path) -> JobRequirement:
    """Load a :class:`JobRequirement` from a JSON file."""

    data = _read_json(path)
    return JobRequirement(
        title=data["title"],
        description=data.get("description", ""),
        skills=data.get("skills", []),
        culture_tags=data.get("culture_tags", []),
        min_years_experience=data.get("min_years_experience"),
        max_notice_period_days=data.get("max_notice_period_days"),
        job_id=data.get("job_id"),
    )


def load_resumes(path: str | Path, deduplicate: bool = True) -> List[Resume]:
    """Load a list of :class:`Resume` objects from a JSON file.

    When ``deduplicate`` is ``True`` (default), resumes with identical content
    are collapsed so the ranking surface does not get dominated by clones that
    would otherwise tie with the same score.
    """

    raw = _read_json(path)
    items: Iterable[dict] = raw["resumes"] if "resumes" in raw else raw
    resumes: List[Resume] = []
    seen_fingerprints: set[str] = set()
    for item in items:
        resume = Resume(
            name=item["name"],
            summary=item.get("summary", ""),
            skills=item.get("skills", []),
            experience=item.get("experience", []),
            culture_tags=item.get("culture_tags", []),
            years_experience=item.get("years_experience"),
            notice_period_days=item.get("notice_period_days"),
        )

        if deduplicate:
            fingerprint = "|".join(
                [
                    resume.summary.strip().lower(),
                    " ".join(sorted(map(str.lower, resume.skills))),
                    " ".join(sorted(map(str.lower, resume.culture_tags))),
                    resume.combined_experience().strip().lower(),
                ]
            )
            if fingerprint in seen_fingerprints:
                continue
            seen_fingerprints.add(fingerprint)

        resumes.append(resume)
    return resumes

