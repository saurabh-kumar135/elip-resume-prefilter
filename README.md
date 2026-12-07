# Elip Resume Parser & Two-Stage Eligibility Pre-Filter

Working prototype implementing the two core fixes from my Elip AI product & engineering teardown:

1. **Full-Coverage PDF Link & Skill Extractor (`elip_matcher/parser.py`, `PyMuPDF`):**
   - Extracts **both** visible text and PDF hyperlink annotations (`page.get_links()`) so GitHub, LinkedIn, and Portfolio URLs are never dropped when embedded as header links.
   - Separates `skills_ui` (clean top-10 chips for onboarding) from `skills_all` (full skill set used by `/chat` fit checks), eliminating false missing-skill warnings (e.g. `SQL`, `Embeddings & Vector DBs`).

2. **Two-Stage Eligibility Pre-Filter (`elip_matcher/prefilter.py`, SQLite + Cosine Rank):**
   - Runs a deterministic Stage-1 SQL metadata gate (`status = 'open'`, `min_exp_years <= candidate_exp + 0.5`, `job_type`, `workplace`, `allowed_grad_years`) **before** Stage-2 vector similarity ranking.
   - Shared across **both** `/picks` and `/companies/{company}/roles`, preventing `4–10+ yr` senior roles from leaking into company drawers for `0 yr · Fresher` candidates.

## Run Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v
```

## Run API

```bash
.venv/bin/uvicorn elip_matcher.api:app --reload --port 8000
```
