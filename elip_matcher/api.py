from __future__ import annotations

from typing import List
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from elip_matcher.parser import FitGapResult, ParsedResume, check_role_gaps, extract_pdf_resume
from elip_matcher.prefilter import CandidateProfile, JobRecord, JobStore, RankedJob

app = FastAPI(title="Elip Two-Stage Matcher & PyMuPDF Parser")
store = JobStore(":memory:")


class FitCheckRequest(BaseModel):
    parsed_resume: ParsedResume
    required_skills: List[str]


DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Elip Resume Parser & Pre-Filter Demo</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 860px; margin: 36px auto; padding: 0 16px; background: #0f1117; color: #e6edf3; }
    h1 { font-size: 1.4rem; margin-bottom: 6px; }
    .sub { color: #8b949e; margin-bottom: 20px; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    button { background: #238636; color: #fff; border: 0; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
    button.sec { background: #1f6feb; }
    pre { background: #0d1117; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12.5px; border: 1px solid #30363d; }
    a { color: #58a6ff; }
  </style>
</head>
<body>
  <h1>Elip Resume Parser & Two-Stage Eligibility Pre-Filter</h1>
  <div class="sub">Interactive localhost tester · <a href="/docs">Open Swagger UI (/docs)</a></div>

  <div class="card">
    <h3>1. Test PyMuPDF Link & Full-Skill Extraction</h3>
    <input type="file" id="pdf" accept="application/pdf" />
    <button onclick="parsePdf()">Parse Resume PDF</button>
    <pre id="parseOut">Upload a resume PDF (e.g. x-elip-ai.pdf) and click Parse Resume PDF.</pre>
  </div>

  <div class="card">
    <h3>2. Test Stage-1 Eligibility Pre-Filter (0 yr Fresher vs 4-8 yr Senior Roles)</h3>
    <button class="sec" onclick="testPrefilter()">Seed Sample Roles & Query Picks + Alaan Drawer</button>
    <pre id="matchOut">Click the button above to verify 0 senior/closed role leaks.</pre>
  </div>

  <script>
    async function parsePdf() {
      const f = document.getElementById('pdf').files[0];
      if (!f) { alert('Choose a PDF file first'); return; }
      const fd = new FormData(); fd.append('file', f);
      const res = await fetch('/parse-resume', { method: 'POST', body: fd });
      const data = await res.json();
      const gapRes = await fetch('/fit-check', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ parsed_resume: data, required_skills: ['Python', 'SQL', 'Embeddings', 'FastAPI'] })
      });
      const gap = await gapRes.json();
      document.getElementById('parseOut').textContent = JSON.stringify({ parsed: data, fit_check_for_sql_and_embeddings: gap }, null, 2);
    }
    async function testPrefilter() {
      await fetch('/seed-demo', { method: 'POST' });
      const cand = { exp_years: 0, grad_year: 2027, job_types: ['internship'], workplaces: ['remote', 'hybrid'], embedding: [1.0, 0.0] };
      const [picks, drawer] = await Promise.all([
        fetch('/picks', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(cand) }).then(r => r.json()),
        fetch('/companies/Alaan/roles', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(cand) }).then(r => r.json())
      ]);
      document.getElementById('matchOut').textContent = JSON.stringify({
        eligible_picks_for_fresher: picks,
        alaan_company_drawer_for_fresher: drawer,
        blocked_senior_roles: ['Alaan Tech Lead (6-8 yrs)', 'Alaan Senior Backend (4-6 yrs)', 'Closed AI Intern']
      }, null, 2);
    }
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def home_ui() -> HTMLResponse:
    return HTMLResponse(DEMO_HTML)


@app.post("/seed-demo")
async def seed_demo_endpoint() -> dict:
    store.upsert_jobs(
        [
            JobRecord(id="elip-intern", company="Elip", title="Software Engineer Intern", job_type="internship", min_exp_years=0, max_exp_years=1, allowed_grad_years=[2026, 2027], workplace="hybrid", location="Gurugram", status="open", embedding=[0.95, 0.05]),
            JobRecord(id="alaan-sde-intern", company="Alaan", title="SDE Intern", job_type="internship", min_exp_years=0, max_exp_years=1, allowed_grad_years=[2026, 2027], workplace="hybrid", location="Bengaluru", status="open", embedding=[0.85, 0.15]),
            JobRecord(id="alaan-tech-lead", company="Alaan", title="Tech Lead (6-8 yrs)", job_type="full-time", min_exp_years=6, max_exp_years=8, workplace="hybrid", location="Bengaluru", status="open", embedding=[0.99, 0.01]),
            JobRecord(id="alaan-senior-be", company="Alaan", title="Senior Backend Engineer (4-6 yrs)", job_type="full-time", min_exp_years=4, max_exp_years=6, workplace="hybrid", location="Bengaluru", status="open", embedding=[0.96, 0.04]),
            JobRecord(id="closed-intern", company="ClosedCo", title="Closed AI Intern", job_type="internship", min_exp_years=0, max_exp_years=1, workplace="remote", location="India", status="closed", embedding=[1.0, 0.0]),
        ]
    )
    return {"seeded": 5}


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
