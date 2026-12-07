from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple
import pymupdf
from pydantic import BaseModel

SKILL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Python": ("python",),
    "TypeScript": ("typescript",),
    "JavaScript": ("javascript", "es6"),
    "C++": ("c++",),
    "SQL": ("sql", "mysql", "postgresql", "sqlite"),
    "PyTorch": ("pytorch",),
    "TensorFlow": ("tensorflow",),
    "FastAPI": ("fastapi",),
    "Node.js": ("node.js", "nodejs"),
    "Express.js": ("express.js", "expressjs"),
    "React": ("react", "react.js", "reactjs"),
    "React Native": ("react native", "expo"),
    "Next.js": ("next.js", "nextjs"),
    "LangChain": ("langchain",),
    "LangGraph": ("langgraph",),
    "Model Context Protocol (MCP)": ("model context protocol", "mcp", "fastmcp"),
    "RAG Pipelines": ("rag", "retrieval-augmented"),
    "Embeddings & Vector DBs": ("embeddings", "vector db", "vector dbs", "chromadb", "faiss", "pgvector"),
    "LLM Tool-Calling": ("tool-calling", "tool calling", "function calling"),
    "Sparse Autoencoders (SAE)": ("sparse autoencoder", "sparse autoencoders", "sae"),
    "Docker": ("docker",),
    "AWS EC2": ("aws ec2", "aws"),
    "Git": ("git", "github actions"),
}


class ExtractedLinks(BaseModel):
    github: Optional[str] = None
    linkedin: Optional[str] = None
    portfolio: Optional[str] = None
    all_urls: List[str] = []


class ParsedResume(BaseModel):
    links: ExtractedLinks
    skills_all: List[str]
    skills_ui: List[str]
    raw_text_chars: int


class FitGapResult(BaseModel):
    matched_skills: List[str]
    missing_skills: List[str]
    coverage: float


def _normalize_url(raw: str) -> str:
    url = raw.strip().rstrip(".,;)>]")
    if url.startswith("mailto:") or "@" in url.split("/")[0]:
        return ""
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"
    return url


def _classify_links(urls: List[str]) -> ExtractedLinks:
    cleaned = sorted({_normalize_url(u) for u in urls if _normalize_url(u)})
    github = next((u for u in cleaned if "github.com/" in u.lower()), None)
    linkedin = next((u for u in cleaned if "linkedin.com/in/" in u.lower()), None)
    non_social = [u for u in cleaned if u not in (github, linkedin)]
    portfolio = next(
        (u for u in non_social if "portfolio" in u.lower()),
        next(
            (
                u
                for u in non_social
                if any(h in u.lower() for h in ("vercel.app", "netlify.app", "github.io", ".dev", ".me"))
            ),
            None,
        ),
    )
    return ExtractedLinks(github=github, linkedin=linkedin, portfolio=portfolio, all_urls=cleaned)


def _extract_skills(raw_text: str) -> List[str]:
    lower = raw_text.lower()
    found: List[str] = []
    for canonical, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            if re.search(pattern, lower):
                found.append(canonical)
                break
    return found


def extract_pdf_resume(pdf_bytes: bytes, ui_skill_limit: int = 10) -> ParsedResume:
    """Extract text, PDF hyperlink annotations, and full/UI skill lists."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages_text: List[str] = []
    urls: List[str] = []

    for page in doc:
        pages_text.append(page.get_text("text"))
        for link in page.get_links():
            uri = link.get("uri")
            if uri:
                urls.append(uri)

    full_text = "\n".join(pages_text)
    urls.extend(re.findall(r"https?://[^\s)\]>]+", full_text))
    urls.extend(
        re.findall(
            r"\b(?:github\.com/[A-Za-z0-9_.-]+|linkedin\.com/in/[A-Za-z0-9_.-]+|[a-z0-9-]+\.(?:vercel\.app|netlify\.app|github\.io))\b",
            full_text,
            flags=re.IGNORECASE,
        )
    )

    skills_all = _extract_skills(full_text)
    return ParsedResume(
        links=_classify_links(urls),
        skills_all=skills_all,
        skills_ui=skills_all[:ui_skill_limit],
        raw_text_chars=len(full_text),
    )


def check_role_gaps(parsed: ParsedResume, required_skills: List[str]) -> FitGapResult:
    """Evaluate role requirements against skills_all (never truncated skills_ui)."""
    owned_lower = {s.lower() for s in parsed.skills_all}
    matched: List[str] = []
    missing: List[str] = []

    for req in required_skills:
        req_l = req.strip().lower()
        if req_l in owned_lower or any(req_l in s or s in req_l for s in owned_lower):
            matched.append(req)
        else:
            missing.append(req)

    coverage = round(len(matched) / len(required_skills), 3) if required_skills else 1.0
    return FitGapResult(matched_skills=matched, missing_skills=missing, coverage=coverage)
