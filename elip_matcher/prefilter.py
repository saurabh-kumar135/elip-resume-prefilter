from __future__ import annotations

import json
import math
import sqlite3
from typing import List, Optional
from pydantic import BaseModel


class JobRecord(BaseModel):
    id: str
    company: str
    title: str
    job_type: str  # "internship" | "full-time" | "part-time"
    min_exp_years: float
    max_exp_years: float
    allowed_grad_years: Optional[List[int]] = None
    workplace: str  # "remote" | "hybrid" | "onsite"
    location: str
    status: str = "open"  # "open" | "closed"
    embedding: List[float]


class CandidateProfile(BaseModel):
    exp_years: float = 0.0
    grad_year: Optional[int] = 2027
    job_types: List[str] = ["internship"]
    workplaces: List[str] = ["remote", "hybrid"]
    embedding: List[float]


class RankedJob(BaseModel):
    id: str
    company: str
    title: str
    job_type: str
    min_exp_years: float
    max_exp_years: float
    workplace: str
    location: str
    semantic_score: float


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return round(dot / (na * nb), 4) if na > 0 and nb > 0 else 0.0


class JobStore:
    """SQLite-backed two-stage job store: deterministic pre-filter -> semantic rank."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                title TEXT NOT NULL,
                job_type TEXT NOT NULL,
                min_exp_years REAL NOT NULL,
                max_exp_years REAL NOT NULL,
                allowed_grad_years TEXT,
                workplace TEXT NOT NULL,
                location TEXT NOT NULL,
                status TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def upsert_jobs(self, jobs: List[JobRecord]) -> None:
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO jobs
            (id, company, title, job_type, min_exp_years, max_exp_years,
             allowed_grad_years, workplace, location, status, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    j.id,
                    j.company,
                    j.title,
                    j.job_type.lower(),
                    j.min_exp_years,
                    j.max_exp_years,
                    json.dumps(j.allowed_grad_years) if j.allowed_grad_years is not None else None,
                    j.workplace.lower(),
                    j.location,
                    j.status.lower(),
                    json.dumps(j.embedding),
                )
                for j in jobs
            ],
        )
        self.conn.commit()

    def _run_stage1_and_rank(
        self,
        candidate: CandidateProfile,
        company: Optional[str] = None,
        limit: int = 30,
    ) -> List[RankedJob]:
        # Stage 1: Deterministic SQL metadata gate (shared by Picks & Company drawer)
        job_types = [jt.lower() for jt in candidate.job_types] or ["internship"]
        workplaces = [wp.lower() for wp in candidate.workplaces] or ["remote", "hybrid", "onsite"]
        jt_placeholders = ",".join("?" for _ in job_types)
        wp_placeholders = ",".join("?" for _ in workplaces)

        sql = f"""
            SELECT * FROM jobs
            WHERE status = 'open'
              AND min_exp_years <= ?
              AND job_type IN ({jt_placeholders})
              AND workplace IN ({wp_placeholders})
        """
        params: List[object] = [candidate.exp_years + 0.5, *job_types, *workplaces]
        if company:
            sql += " AND LOWER(company) = LOWER(?)"
            params.append(company)

        rows = self.conn.execute(sql, params).fetchall()

        # Stage 2: Grad-year constraint + vector similarity ranking only on eligible roles
        ranked: List[RankedJob] = []
        for row in rows:
            grad_raw = row["allowed_grad_years"]
            if candidate.grad_year is not None and grad_raw is not None:
                allowed = json.loads(grad_raw)
                if candidate.grad_year not in allowed:
                    continue

            score = _cosine_similarity(candidate.embedding, json.loads(row["embedding"]))
            ranked.append(
                RankedJob(
                    id=row["id"],
                    company=row["company"],
                    title=row["title"],
                    job_type=row["job_type"],
                    min_exp_years=row["min_exp_years"],
                    max_exp_years=row["max_exp_years"],
                    workplace=row["workplace"],
                    location=row["location"],
                    semantic_score=score,
                )
            )

        ranked.sort(key=lambda r: r.semantic_score, reverse=True)
        return ranked[:limit]

    def query_eligible_picks(self, candidate: CandidateProfile, limit: int = 30) -> List[RankedJob]:
        return self._run_stage1_and_rank(candidate=candidate, company=None, limit=limit)

    def query_company_roles(self, company: str, candidate: CandidateProfile, limit: int = 30) -> List[RankedJob]:
        return self._run_stage1_and_rank(candidate=candidate, company=company, limit=limit)
