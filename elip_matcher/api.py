from __future__ import annotations

from typing import List
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

from elip_matcher.parser import FitGapResult, ParsedResume, check_role_gaps, extract_pdf_resume
from elip_matcher.prefilter import CandidateProfile, JobStore, RankedJob

app = FastAPI(title="Elip Two-Stage Matcher & PyMuPDF Parser")
store = JobStore(":memory:")


class FitCheckRequest(BaseModel):
    parsed_resume: ParsedResume
    required_skills: List[str]


@app.post("/parse-resume", response_model=ParsedResume)
async def parse_resume_endpoint(file: UploadFile = File(...)) -> ParsedResume:
    data = await file.read()
    return extract_pdf_resume(data)


@app.post("/fit-check", response_model=FitGapResult)
async def fit_check_endpoint(req: FitCheckRequest) -> FitGapResult:
    return check_role_gaps(req.parsed_resume, req.required_skills)


@app.post("/picks", response_model=List[RankedJob])
async def picks_endpoint(candidate: CandidateProfile, limit: int = 20) -> List[RankedJob]:
    return store.query_eligible_picks(candidate, limit=limit)


@app.post("/companies/{company}/roles", response_model=List[RankedJob])
async def company_roles_endpoint(company: str, candidate: CandidateProfile) -> List[RankedJob]:
    return store.query_company_roles(company, candidate)
