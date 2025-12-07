"""Text-based UI for exercising the HR ranking FastAPI service.

This script creates synthetic HR and candidate personas, walks through the
available APIs using the :mod:`requests` library, and prints the responses so
you can see how the end-to-end experience feels without writing curl commands.

Usage examples::

    python examples/synthetic_persona_cli.py --mode hr
    python examples/synthetic_persona_cli.py --mode hr --hr-applicants 5
    python examples/synthetic_persona_cli.py --mode candidate --match-limit 10
    python examples/synthetic_persona_cli.py --mode candidate --base-url http://localhost:8000

If no ``--mode`` is provided, an interactive prompt will let you choose
whether to act as HR or a candidate.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import textwrap
import time
from typing import Any, Dict, Iterable, List, Sequence

import requests

args: argparse.Namespace | None = None


def _env_default() -> str:
    return os.environ.get("HR_RANKING_API_URL", "http://localhost:8000")


def _prompt_choice(prompt: str, options: Sequence[str]) -> str:
    print(_banner(prompt))
    for idx, option in enumerate(options, start=1):
        print(f"  [{idx}] {option}")
    while True:
        choice = input("Enter a choice: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        print(f"Please enter a number between 1 and {len(options)}.")


def _request_json(method: str, base_url: str, path: str, **kwargs: Any) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    response = requests.request(method, url, timeout=15, **kwargs)
    response.raise_for_status()
    if not response.content:
        return {}
    return response.json()


FIRST_NAMES = [
    "Taylor",
    "Jordan",
    "Morgan",
    "Cameron",
    "Casey",
    "Alex",
    "Quinn",
    "Riley",
]

LAST_NAMES = [
    "Rivera",
    "Patel",
    "Garcia",
    "Kim",
    "Hansen",
    "Abadi",
    "Okafor",
    "Fernandez",
]

SKILLS = [
    "Python",
    "SQL",
    "Docker",
    "Kubernetes",
    "React",
    "TypeScript",
    "Figma",
    "FastAPI",
    "Terraform",
    "Kafka",
    "CI/CD",
    "Pandas",
]

CULTURE_TAGS = [
    "remote-first",
    "collaborative",
    "mentorship",
    "fast-paced",
    "research-driven",
    "customer-obsessed",
]

ROLE_TITLES = [
    "Data Scientist",
    "Platform Engineer",
    "Frontend Developer",
    "Product Designer",
    "Machine Learning Engineer",
    "Site Reliability Engineer",
    "Product Manager",
]

RESPONSIBILITIES = [
    "designed and shipped features to production",
    "collaborated with cross-functional partners on roadmap planning",
    "improved CI/CD pipelines to reduce deployment time",
    "mentored interns and junior teammates",
    "built dashboards to track KPIs",
    "optimized cloud costs by rightsizing infrastructure",
    "led incident response and postmortems",
]


def _random_name() -> str:
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def _random_summary(role: str) -> str:
    focus = random.choice([
        "shipping polished experiences",
        "balancing experimentation with reliability",
        "leading hands-on technical projects",
        "turning ambiguous problems into roadmaps",
    ])
    return f"{role} focused on {focus}."


def _random_experience(role: str) -> List[str]:
    bullets = random.sample(RESPONSIBILITIES, k=3)
    return [f"{role} who {point}." for point in bullets]


def _random_skills(count: int | None = None) -> List[str]:
    count = count or random.randint(3, 6)
    return random.sample(SKILLS, k=min(count, len(SKILLS)))


def _random_culture_tags(count: int | None = None) -> List[str]:
    count = count or random.randint(2, 4)
    return random.sample(CULTURE_TAGS, k=min(count, len(CULTURE_TAGS)))


def _job_payload() -> Dict[str, Any]:
    title = random.choice(ROLE_TITLES)
    description = (
        f"We are looking for a {title} to join a {random.choice(['remote-first', 'hybrid'])} team. "
        f"Ideal candidates enjoy {random.choice(['rapid iteration', 'deep research', 'production ownership'])}."
    )
    return {
        "title": title,
        "description": description,
        "skills": _random_skills(random.randint(3, 5)),
        "culture_tags": _random_culture_tags(),
        "min_years_experience": round(random.uniform(2, 8), 1),
        "max_notice_period_days": random.choice([14, 30, 60]),
    }


def _resume_payload(role: str | None = None, candidate_id: str | None = None) -> Dict[str, Any]:
    role = role or random.choice(ROLE_TITLES)
    return {
        "candidate_id": candidate_id,
        "name": _random_name(),
        "summary": _random_summary(role),
        "skills": _random_skills(),
        "experience": _random_experience(role),
        "culture_tags": _random_culture_tags(),
        "years_experience": round(random.uniform(1, 9), 1),
        "notice_period_days": random.choice([14, 30, 45]),
    }


def _candidate_payload() -> Dict[str, Any]:
    role = random.choice(ROLE_TITLES)
    payload = _resume_payload(role=role)
    payload.pop("candidate_id", None)
    return payload


def _banner(title: str) -> str:
    bar = "=" * len(title)
    return f"{bar}\n{title}\n{bar}"


def _summarize_block(label: str, text: str, indent: int = 4) -> str:
    wrapped = textwrap.fill(text.strip(), width=80 - indent)
    return f"{label}:\n" + textwrap.indent(wrapped, " " * indent)


def _list_bullets(label: str, items: Sequence[str], indent: int = 4) -> str:
    if not items:
        return f"{label}: (none)"
    bullet_lines = "\n".join(f"- {item}" for item in items)
    return f"{label}:\n" + textwrap.indent(bullet_lines, " " * indent)


def create_job(base_url: str) -> Dict[str, Any]:
    payload = _job_payload()
    print(_banner("[HR] Create a job"))
    job = _request_json("post", base_url, "/jobs", json=payload)
    print(f"Created job {job['job_id']} for role: {job['title']}")
    print(
        _summarize_block(
            "Details",
            f"{job['description']}\nSkills: {', '.join(job['skills'])}\n"
            f"Culture: {', '.join(job['culture_tags'])}\n"
            f"Min years exp: {job['min_years_experience']}  Max notice: {job['max_notice_period_days']}d",
        )
    )
    return job


def seed_applications(base_url: str, job_id: str, count: int = 3) -> List[Dict[str, Any]]:
    applications: List[Dict[str, Any]] = []
    for idx in range(1, count + 1):
        payload = _resume_payload()
        print(f"  - Submitting applicant {idx}: {payload['name']}")
        app = _request_json("post", base_url, f"/jobs/{job_id}/applications", json=payload)
        applications.append(app)
    return applications


def process_job(base_url: str, job_id: str) -> None:
    print(_banner("[HR] Process applications"))
    _request_json("post", base_url, f"/jobs/{job_id}/process", json={})
    for _ in range(30):
        status = _request_json("get", base_url, f"/jobs/{job_id}/status")
        if status["status"] in {"ready", "error"}:
            print(f"Status: {status['status']}")
            if status.get("last_error"):
                print(f"Error: {status['last_error']}")
            break
        print(f"Status: {status['status']} — resumes: {status['resume_count']} (refreshing...)")
        time.sleep(1)
    else:
        print("Job did not finish processing within 30 seconds.")


def show_rankings(base_url: str, job_id: str, limit: int = 5) -> None:
    rankings = _request_json(
        "get",
        base_url,
        f"/jobs/{job_id}/rankings",
        params={"page": 1, "page_size": limit},
    )
    print(_banner(f"[HR] Top {len(rankings['items'])} candidates"))
    for idx, item in enumerate(rankings["items"], start=1):
        match_percent = round(item["score"] * 100, 1)
        print(f"  {idx}. {item['name']} — Match {match_percent}%")
        detail = item.get("detail")
        if detail:
            print(_summarize_block("     Breakdown", detail, indent=8))


def show_discovery(base_url: str, job_id: str, limit: int = 5) -> None:
    discovery = _request_json(
        "get",
        base_url,
        f"/jobs/{job_id}/ai-discover",
        params={"page": 1, "page_size": limit},
    )
    print(_banner("[HR] AI discovery"))
    if not discovery.get("candidates"):
        print("  No ranked candidates yet.")
        return
    for idx, item in enumerate(discovery["candidates"], start=1):
        print(f"  {idx}. {item['name']} — Match {round(item['match_percent'], 1)}%")


def hr_flow(base_url: str) -> None:
    assert args is not None
    persona = _random_name()
    print(_banner(f"Acting as HR persona: {persona}"))
    print(f"Base URL: {base_url}\n")
    job = create_job(base_url)
    seed_applications(base_url, job["job_id"], count=args.hr_applicants)
    process_job(base_url, job["job_id"])
    show_rankings(base_url, job["job_id"])
    show_discovery(base_url, job["job_id"])


def create_candidate(base_url: str) -> Dict[str, Any]:
    payload = _candidate_payload()
    print(_banner("[Candidate] Create a profile"))
    candidate = _request_json("post", base_url, "/candidates", json=payload)
    print(f"Created candidate {candidate['candidate_id']} for {candidate['name']}")
    print(
        _summarize_block(
            "Profile",
            f"Summary: {candidate['summary']}\n"
            f"Skills: {', '.join(candidate['skills'])}\n"
            f"Culture: {', '.join(candidate['culture_tags'])}\n"
            f"Experience bullets: {len(candidate['experience'])}",
        )
    )
    return candidate


def match_jobs_for_candidate(base_url: str, candidate_id: str, limit: int = 5) -> List[Dict[str, Any]]:
    response = _request_json(
        "post",
        base_url,
        f"/candidates/{candidate_id}/match",
        params={"page": 1, "page_size": limit},
        json={"weights": None, "job_ids": None},
    )
    print(_banner("[Candidate] Top job matches"))
    items = response.get("items", [])
    if not items:
        print("  No jobs available yet. Ask HR to post something!")
    for idx, item in enumerate(items, start=1):
        print(f"  {idx}. {item['title']} — Match {round(item['score'] * 100, 1)}% (job {item['job_id']})")
    return items


def apply_to_jobs(base_url: str, candidate: Dict[str, Any], jobs: Iterable[Dict[str, Any]], max_apps: int = 2) -> List[Dict[str, Any]]:
    applications: List[Dict[str, Any]] = []
    for job in list(jobs)[:max_apps]:
        print(f"Applying to {job['title']} ({job['job_id']})...")
        overrides = {
            "summary": f"Excited about the {job['title']} role; background aligns with {', '.join(candidate['skills'][:3])}.",
        }
        payload = {"overrides": overrides}
        application = _request_json(
            "post",
            base_url,
            f"/candidates/{candidate['candidate_id']}/apply/{job['job_id']}",
            json=payload,
        )
        applications.append(application)
    if applications:
        print(_banner("[Candidate] Submitted applications"))
        for app in applications:
            print(f"  - {app['job_id']} as {app['name']}")
    return applications


def list_candidate_applications(base_url: str, candidate_id: str) -> None:
    applications = _request_json(
        "get", base_url, f"/candidates/{candidate_id}/applications", params={}
    )
    print(_banner("[Candidate] Current applications"))
    if not applications:
        print("  None yet.")
        return
    for app in applications:
        print(f"  - Job {app['job_id']} — {app['name']} (notice {app.get('notice_period_days', 'n/a')} days)")


def candidate_flow(base_url: str) -> None:
    assert args is not None
    persona = _random_name()
    print(_banner(f"Acting as candidate persona: {persona}"))
    print(f"Base URL: {base_url}\n")
    candidate = create_candidate(base_url)
    matches = match_jobs_for_candidate(
        base_url, candidate["candidate_id"], limit=args.match_limit
    )
    apply_to_jobs(base_url, candidate, matches, max_apps=args.max_applications)
    list_candidate_applications(base_url, candidate["candidate_id"])


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic UI for the HR ranking API")
    parser.add_argument(
        "--base-url",
        default=_env_default(),
        help="FastAPI base URL (default: HR_RANKING_API_URL env or http://localhost:8000)",
    )
    parser.add_argument(
        "--mode",
        choices=["hr", "candidate"],
        help="Run a specific persona flow. If omitted, an interactive prompt is shown.",
    )
    parser.add_argument(
        "--hr-applicants",
        type=int,
        default=3,
        help="Number of synthetic applicants to submit during the HR flow (default: 3)",
    )
    parser.add_argument(
        "--match-limit",
        type=int,
        default=5,
        help="Maximum matched jobs to fetch for candidates (default: 5)",
    )
    parser.add_argument(
        "--max-applications",
        type=int,
        default=2,
        help="How many jobs to apply to from the matched list (default: 2)",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    global args  # expose for flow helpers to read defaults
    args = parse_args(argv or sys.argv[1:])
    base_url = args.base_url

    mode = args.mode
    if mode is None:
        mode = _prompt_choice("Who are you simulating today?", ["hr", "candidate"])

    try:
        if mode == "hr":
            hr_flow(base_url)
        else:
            candidate_flow(base_url)
    except requests.HTTPError as exc:  # pragma: no cover - CLI convenience
        print(f"API request failed: {exc.response.status_code} {exc.response.text}")
    except requests.RequestException as exc:  # pragma: no cover - CLI convenience
        print(f"Network error while contacting {base_url}: {exc}")


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    main()
