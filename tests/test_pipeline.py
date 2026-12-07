from pathlib import Path
import pymupdf
from fastapi.testclient import TestClient

from elip_matcher.api import app, store
from elip_matcher.parser import check_role_gaps, extract_pdf_resume
from elip_matcher.prefilter import CandidateProfile, JobRecord, JobStore


def _make_synthetic_resume_pdf() -> bytes:
    """Create a PDF with icon-style hyperlink annotations + >10 skills."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Saurabh Kumar | GitHub | Portfolio | LinkedIn", fontsize=12)
    # Hyperlink annotations only (no visible https:// URL string in text)
    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(145, 48, 195, 65), "uri": "https://github.com/saurabh-kumar135"})
    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(205, 48, 265, 65), "uri": "https://my-portfolio-delta-two-55.vercel.app"})
    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(275, 48, 335, 65), "uri": "https://linkedin.com/in/saurabhkumarrajput2"})

    skills_lines = [
        "Skills: Python, TypeScript, JavaScript, SQL, MySQL, PyTorch,",
        "FastAPI, Node.js, React, React Native, LangChain, LangGraph,",
        "MCP, RAG, Embeddings, ChromaDB, FAISS, Docker, AWS EC2, Sparse Autoencoders",
    ]
    page.insert_text((50, 110), "\n".join(skills_lines), fontsize=10)
    return doc.tobytes()


def test_pymupdf_recovers_hidden_annotations_and_prevents_false_skill_gaps():
    pdf_bytes = _make_synthetic_resume_pdf()
    parsed = extract_pdf_resume(pdf_bytes, ui_skill_limit=10)

    # 1. Links extracted deterministically even when hidden in PDF link annotations
    assert parsed.links.github == "https://github.com/saurabh-kumar135"
    assert parsed.links.portfolio == "https://my-portfolio-delta-two-55.vercel.app"
    assert parsed.links.linkedin == "https://linkedin.com/in/saurabhkumarrajput2"

    # 2. UI stays capped at 10 chips, while skills_all keeps every skill for /chat
    assert len(parsed.skills_ui) == 10
    assert len(parsed.skills_all) >= 16
    assert "SQL" in parsed.skills_all
    assert "Embeddings & Vector DBs" in parsed.skills_all

    # 3. /chat fit check has ZERO false missing warnings for SQL or embeddings
    gap = check_role_gaps(parsed, ["Python", "SQL", "Embeddings", "FastAPI"])
    assert gap.missing_skills == []
    assert gap.coverage == 1.0


def test_real_resume_pdf_if_present():
    real_pdf = Path("/home/saurabh-kumar123/.gemini/antigravity/scratch/opportunity-dashboard/resumes/x-elip-ai.pdf")
    if not real_pdf.exists():
        return
    parsed = extract_pdf_resume(real_pdf.read_bytes(), ui_skill_limit=10)
    assert parsed.links.github == "https://github.com/saurabh-kumar135"
    assert parsed.links.linkedin == "https://linkedin.com/in/saurabhkumarrajput2"
    assert "portfolio" in (parsed.links.portfolio or "").lower()
    assert "SQL" in parsed.skills_all
    assert "PyTorch" in parsed.skills_all
    assert "FastAPI" in parsed.skills_all


def test_stage1_prefilter_blocks_senior_and_closed_roles_in_picks_and_company_drawer():
    job_store = JobStore(":memory:")
    job_store.upsert_jobs(
        [
            JobRecord(
                id="alaan-sde-intern",
                company="Alaan",
                title="SDE Intern",
                job_type="internship",
                min_exp_years=0,
                max_exp_years=1,
                allowed_grad_years=[2026, 2027],
                workplace="hybrid",
                location="Bengaluru",
                status="open",
                embedding=[0.8, 0.2],
            ),
            # High semantic score (0.99) but 6-8 yrs senior role — must be blocked!
            JobRecord(
                id="alaan-tech-lead",
                company="Alaan",
                title="Tech Lead",
                job_type="full-time",
                min_exp_years=6,
                max_exp_years=8,
                workplace="hybrid",
                location="Bengaluru",
                status="open",
                embedding=[0.99, 0.01],
            ),
            # Same company senior backend (4-6 yrs) — must be blocked in company drawer too!
            JobRecord(
                id="alaan-senior-be",
                company="Alaan",
                title="Senior Backend Engineer",
                job_type="full-time",
                min_exp_years=4,
                max_exp_years=6,
                workplace="hybrid",
                location="Bengaluru",
                status="open",
                embedding=[0.95, 0.05],
            ),
            # Closed intern role — must be blocked by status='open'
            JobRecord(
                id="closed-intern",
                company="ClosedCo",
                title="AI Intern",
                job_type="internship",
                min_exp_years=0,
                max_exp_years=1,
                workplace="remote",
                location="India",
                status="closed",
                embedding=[1.0, 0.0],
            ),
        ]
    )

    fresher = CandidateProfile(
        exp_years=0.0,
        grad_year=2027,
        job_types=["internship"],
        workplaces=["remote", "hybrid"],
        embedding=[1.0, 0.0],
    )

    picks = job_store.query_eligible_picks(fresher)
    assert [p.id for p in picks] == ["alaan-sde-intern"]

    company_drawer = job_store.query_company_roles("Alaan", fresher)
    assert [r.id for r in company_drawer] == ["alaan-sde-intern"]


def test_fastapi_endpoints():
    client = TestClient(app)
    root = client.get("/")
    assert root.status_code == 200
    assert "Elip Resume Parser" in root.text

    pdf_bytes = _make_synthetic_resume_pdf()
    resp = client.post("/parse-resume", files={"file": ("resume.pdf", pdf_bytes, "application/pdf")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["links"]["github"] == "https://github.com/saurabh-kumar135"
    assert len(body["skills_ui"]) == 10
    assert "SQL" in body["skills_all"]

    store.upsert_jobs(
        [
            JobRecord(
                id="elip-intern",
                company="Elip",
                title="Software Engineer Intern",
                job_type="internship",
                min_exp_years=0,
                max_exp_years=1,
                allowed_grad_years=[2026, 2027],
                workplace="hybrid",
                location="Gurugram",
                status="open",
                embedding=[0.9, 0.1],
            )
        ]
    )
    picks_resp = client.post("/picks", json={"exp_years": 0.0, "grad_year": 2027, "job_types": ["internship"], "workplaces": ["hybrid"], "embedding": [1.0, 0.0]})
    assert picks_resp.status_code == 200
    assert len(picks_resp.json()) == 1
