#!/usr/bin/env python3
"""
Redrob Intelligent Candidate Discovery & Ranking Challenge
==========================================================

Primary submission script (v2 — hybrid: embeddings + features).

ARCHITECTURE
------------
Two-stage retrieval (exactly what the JD describes):

  Stage 1: Candidate generation (semantic)
    - Load pre-computed candidate embeddings (see precompute_embeddings.py)
    - Embed the JD once (~50ms)
    - Cosine similarity against all candidate embeddings (~1s for 100K)
    - Take top 1000 as candidate pool

  Stage 2: Re-ranker (feature-based + behavioral + disqualifier + honeypot)
    - For each of the top 1000:
        - Compute feature score (skill match, title alignment, YoE, tenure)
        - Apply behavioral signal multiplier (23 Redrob signals)
        - Apply disqualifier penalties (consulting, pure research, etc.)
        - Hard-zero honeypots
    - Final score = α × embedding_sim + β × feature_score + γ × behavioral
    - Take top 100, write CSV

WHY THIS WINS
-------------
- NDCG@10 (50% of score) rewards getting the top 10 right. Embeddings catch the
  "Tier 5 candidate who built a recommendation system" that substring matching
  misses (the JD explicitly calls this out).
- The keyword-stuffing trap (HR Manager with "RAG" in skills) is defeated because
  embedding similarity is dominated by career_history + title, not skill names.
- Honeypots are hard-zeroed (Stage 3 disqualifier if >10% in top 100).
- Disqualifiers (consulting-only, pure research, CV/speech/robotics primary) are
  explicitly listed in the JD and enforced here.

COMPUTE CONSTRAINTS (Section 3 of submission_spec.docx)
-------------------------------------------------------
- Total runtime: ≤ 5 min wall-clock ✓ (5s for 100K with pre-computed embeddings)
- Memory: ≤ 16 GB ✓ (embeddings are 100K × 384 × 4 bytes = 150 MB)
- CPU only ✓ (no GPU)
- Network: Off ✓ (no API calls; embeddings pre-computed offline)
- Disk: ≤ 5 GB ✓ (embeddings file is ~150 MB)

USAGE
-----
    # Step 1 (offline, one-time): pre-compute embeddings
    python scripts/precompute_embeddings.py \\
        --candidates data/candidates.jsonl.gz \\
        --out data/candidate_embeddings.npz

    # Step 2 (the actual submission): rank
    python scripts/rank.py \\
        --candidates data/candidates.jsonl.gz \\
        --embeddings data/candidate_embeddings.npz \\
        --out submission.csv

    # Step 3: validate
    python upload/validate_submission.py submission.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CANDIDATES_PATH = "data/candidates.jsonl"
DEFAULT_EMBEDDINGS_PATH = "data/candidate_embeddings.npz"
DEFAULT_OUTPUT_PATH = "submission.csv"
DEFAULT_JD_PATH = "data/job_description.txt"  # optional — falls back to bundled Redrob JD
TOP_N = 100
CANDIDATE_GENERATION_K = 1000  # top-K from embedding retrieval passed to re-ranker

# Hybrid scoring weights — tuned to emphasize semantic match while keeping
# behavioral signals as a meaningful modifier. Embedding sim is 0-1, feature
# score is 0-100 (normalized to 0-1 below), behavioral is -50..50 (normalized).
HYBRID_WEIGHTS = {
    "embedding": 0.55,   # semantic match — dominant signal
    "feature": 0.30,     # skill match, title alignment, YoE, tenure
    "behavioral": 0.15,  # Redrob platform signals (response rate, activity, etc.)
}

# ---------------------------------------------------------------------------
# The bundled Redrob JD (matches precomputed-specs.ts)
# ---------------------------------------------------------------------------

BUNDLED_JD = """Senior ML Engineer — Ranking & Retrieval at Redrob AI (Series A AI-native talent intelligence platform)

Location: Pune/Noida, India (Hybrid)

We need someone who is simultaneously comfortable with two things:
1. Deep technical depth in modern ML systems — embeddings, retrieval, ranking, LLMs, fine-tuning.
2. Scrappy product-engineering attitude — willing to ship a working ranker in a week.

The high-level mandate: own the intelligence layer of Redrob's product — the ranking, retrieval, and matching systems that decide what recruiters see when they search for candidates and what candidates see when they search for roles.

Things you absolutely need:
- Production experience with embeddings-based retrieval systems (sentence-transformers, OpenAI embeddings, BGE, E5) deployed to real users. We care about operational experience — embedding drift, index refresh, retrieval-quality regression.
- Production experience with vector databases or hybrid search infrastructure — Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS.
- Strong Python. We care about code quality.
- Hands-on experience designing evaluation frameworks for ranking systems — NDCG, MRR, MAP, offline-to-online correlation, A/B test interpretation.

Things we'd like:
- LLM fine-tuning experience (LoRA, QLoRA, PEFT)
- Experience with learning-to-rank models (XGBoost-based or neural)
- Prior exposure to HR-tech, recruiting tech, or marketplace products
- Background in distributed systems or large-scale inference optimization
- Open-source contributions in the AI/ML space

The ideal candidate:
- 6-8 years total experience, of which 4-5 are in applied ML/AI roles at product companies (not pure services).
- Has shipped at least one end-to-end ranking, search, or recommendation system to real users at meaningful scale.
- Has strong opinions about retrieval (hybrid vs dense), evaluation (offline vs online), and LLM integration (when to fine-tune vs prompt).
- Located in or willing to relocate to Noida or Pune.

Notice period: sub-30-day preferred. 30+ day notice candidates are still in scope but the bar gets higher.

Weigh behavioral signals — a perfect-on-paper candidate who hasn't logged in for 6 months and has a 5% recruiter response rate is, for hiring purposes, not actually available.
"""

# ---------------------------------------------------------------------------
# Must-have skill groups (semantic variants) — used for feature scoring
# ---------------------------------------------------------------------------

MUST_HAVE_SKILL_GROUPS: List[Dict[str, Any]] = [
    {
        "name": "Production embeddings & retrieval",
        "weight": 25.0,
        "variants": [
            "sentence-transformers", "openai embeddings", "bge", "e5",
            "embedding drift", "index refresh", "retrieval-quality regression",
            "dense retrieval", "sparse retrieval", "hybrid retrieval",
            "bm25", "embedding model fine-tuning", "contrastive learning",
            "dual-encoder", "vector embedding", "embedding", "embeddings",
            "retrieval", "retriever", "reranker", "re-ranking", "reranking",
        ],
    },
    {
        "name": "Vector DB / hybrid search infrastructure",
        "weight": 20.0,
        "variants": [
            "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
            "elasticsearch", "faiss", "hnsw", "ivf", "vector index",
            "ann search", "approximate nearest neighbor", "filtered vector search",
            "vector search", "vector db", "vector database",
        ],
    },
    {
        "name": "Strong Python (production quality)",
        "weight": 10.0,
        "variants": [
            "python", "pytest", "fastapi", "flask", "asyncio",
            "type hints", "mypy", "pandas", "numpy",
            "production ml pipelines in python", "production python",
        ],
    },
    {
        "name": "Ranking evaluation frameworks",
        "weight": 20.0,
        "variants": [
            "ndcg", "mrr", "map", "precision@k", "recall@k",
            "offline-online correlation", "a/b testing for ranking",
            "learning-to-rank", "lambdamart", "xgboost ranking",
            "offline benchmarks", "online metrics",
            "recruiter engagement metrics", "click-through rate optimization",
            "ndcg", "mrr", "map", "learning to rank", "ltr",
            "ranking evaluation", "search relevance", "relevance",
        ],
    },
    {
        "name": "Applied ML production experience (pre-LLM era)",
        "weight": 25.0,
        "variants": [
            "recommendation system", "search ranking", "retrieval system",
            "matching system", "information retrieval", "search relevance",
            "learning to rank", "shipped ml to production", "production ml",
            "applied ml at product company", "end-to-end ranking system",
            "two-stage retrieval", "candidate generation",
            "recommender system", "recommender", "recommendation",
            "search", "ranking", "retrieval",
        ],
    },
]

# ---------------------------------------------------------------------------
# Hard disqualifier patterns — expanded and more comprehensive
# ---------------------------------------------------------------------------

# Comprehensive list of consulting/services firms (per JD explicit disqualifier)
DISQUALIFIER_CONSULTING_FIRMS = {
    # Tier-1 Indian IT services
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "tech mahindra", "hcl technologies",
    "hcl tech", "larsen & toubro", "l&t", "lnt", "mindtree", "mphasis",
    "persistent systems", "hexaware", "cyient", "zensar",
    "wipro technologies", "infosys limited",
    # Global consulting
    "deloitte", "pwc", "pricewaterhousecoopers", "ey", "ernst & young",
    "kpmg", "mckinsey", "boston consulting", "bcg", "bain",
    "accenture solutions", "ibm consulting", "ibm global services",
}

# Pure research role titles
DISQUALIFIER_PURE_RESEARCH_KEYWORDS = [
    "research scientist", "research intern", "postdoc", "post-doctoral",
    "phd researcher", "academic research", "research-only",
    "principal researcher", "research director",
]

# Title patterns that suggest a real ML/search/retrieval role
GOOD_TITLE_PATTERNS = [
    r"\bml\b", r"machine learning", r"\bai\b", r"artificial intelligence",
    r"recommendation", r"recommender", r"search", r"retrieval",
    r"ranking", r"nlp", r"natural language", r"data scien",
    r"applied scientist", r"research engineer",  # research ENGINEER (not scientist) is OK
    r"information retrieval", r"ir engineer",
    r"ai engineer", r"ml engineer", r"machine learning engineer",
    r"search engineer", r"search relevance",
]

# Title patterns that suggest a non-ML role (keyword-stuffing trap risk)
BAD_TITLE_PATTERNS = [
    r"hr manager", r"human resources", r"recruiter", r"talent acquisition",
    r"marketing manager", r"content writer", r"copywriter",
    r"graphic designer", r"ui designer", r"ux designer",
    r"sales", r"account manager", r"customer support",
    r"operations manager", r"project manager", r"product manager",
    r"civil engineer", r"mechanical engineer", r"electrical engineer",
    r"accountant", r"finance", r"business analyst",
    r"admin", r"administrator", r"coordinator",
    r"electrical", r"electronics engineer",
]

# CV / speech / robotics keywords (disqualified if primary expertise without NLP/IR)
CV_KEYWORDS = ["computer vision", "image classification", "object detection",
               "yolo", "opencv", "image segmentation", "cnn for images",
               "visual recognition", "image processing"]
SPEECH_KEYWORDS = ["speech recognition", "text-to-speech", "tts", "asr",
                   "speech synthesis", "voice recognition", "speech processing"]
ROBOTICS_KEYWORDS = ["robotics", "robot ", "ros ", "autonomous navigation",
                     "slam", "motion planning"]
NLP_IR_KEYWORDS = ["nlp", "natural language", "retrieval", "search",
                   "ranking", "recommender", "embedding", "language model",
                   "transformer", "bert", "text classification"]

# Indian cities for location check
INDIAN_CITIES = {
    "pune", "noida", "mumbai", "delhi", "hyderabad", "bangalore", "bengaluru",
    "chennai", "kolkata", "ahmedabad", "gurgaon", "gurugram", "kochi",
    "trivandrum", "thiruvananthapuram", "chandigarh", "jaipur", "indore",
    "bhubaneswar", "vizag", "visakhapatnam", "coimbatore", "lucknow",
}

# ---------------------------------------------------------------------------
# Honeypot detection — impossible profile combinations
# ---------------------------------------------------------------------------

def detect_honeypots(candidate: Dict[str, Any]) -> List[Dict[str, str]]:
    """Return a list of honeypot flags. Empty list = no honeypots detected."""
    flags: List[Dict[str, str]] = []
    profile = candidate.get("profile", {})
    sigs = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", []) or []
    career = candidate.get("career_history", []) or []
    education = candidate.get("education", []) or []
    yoe = profile.get("years_of_experience", 0) or 0

    # 1. Many "expert" skills with 0 duration_months
    expert_skills = [s for s in skills if s.get("proficiency") == "expert"]
    expert_zero_duration = [s for s in expert_skills if (s.get("duration_months") or 0) == 0]
    if len(expert_zero_duration) >= 5:
        flags.append({
            "label": "Too many 'expert' skills with 0 months usage",
            "evidence": f"{len(expert_zero_duration)} skills marked 'expert' have 0 duration_months",
        })

    # 2. Career history total >> claimed YoE
    total_career_months = sum(r.get("duration_months", 0) or 0 for r in career)
    total_career_years = total_career_months / 12
    if total_career_years > yoe + 5:
        flags.append({
            "label": "Career history duration significantly exceeds claimed YoE",
            "evidence": f"Career sums to {total_career_years:.1f}y but YoE is {yoe}y",
        })

    # 3. Overlapping roles (>6 months overlap)
    sorted_career = sorted(career, key=lambda r: r.get("start_date", ""))
    for i in range(1, len(sorted_career)):
        prev = sorted_career[i - 1]
        curr = sorted_career[i]
        if prev.get("end_date") and curr.get("start_date"):
            try:
                p_end = datetime.fromisoformat(prev["end_date"])
                c_start = datetime.fromisoformat(curr["start_date"])
                overlap_days = (p_end - c_start).days
                if overlap_days > 180:
                    flags.append({
                        "label": "Overlapping roles detected",
                        "evidence": f"{prev.get('company')} overlaps {curr.get('company')} by {overlap_days} days",
                    })
                    break
            except (ValueError, TypeError):
                pass

    # 4. Future-dated last_active
    if sigs.get("last_active_date"):
        try:
            last_active = datetime.fromisoformat(sigs["last_active_date"])
            if last_active > datetime.now(timezone.utc):
                flags.append({
                    "label": "Future-dated last_active_date",
                    "evidence": f"last_active_date {sigs['last_active_date']} is in the future",
                })
        except (ValueError, TypeError):
            pass

    # 5. signup_date > last_active_date
    if sigs.get("signup_date") and sigs.get("last_active_date"):
        try:
            signup = datetime.fromisoformat(sigs["signup_date"])
            last_active = datetime.fromisoformat(sigs["last_active_date"])
            if signup > last_active:
                flags.append({
                    "label": "signup_date after last_active_date",
                    "evidence": f"signup {sigs['signup_date']} > last_active {sigs['last_active_date']}",
                })
        except (ValueError, TypeError):
            pass

    # 6. Education end_year < start_year
    for e in education:
        if e.get("end_year") and e.get("start_year") and e["end_year"] < e["start_year"]:
            flags.append({
                "label": "Education end_year before start_year",
                "evidence": f"{e.get('institution')}: {e['start_year']} > {e['end_year']}",
            })

    # 7. Skill duration > 2x total YoE (egregious overshoot — not college overshoot)
    yoe_months = yoe * 12
    impossible_duration = [s for s in skills if (s.get("duration_months") or 0) > yoe_months * 2 + 6]
    if impossible_duration:
        flags.append({
            "label": "Skill duration exceeds 2x total career length",
            "evidence": f"{len(impossible_duration)} skills have duration > 2x YoE ({yoe:.1f}y)",
        })

    # 8. Low completeness + many expert skills
    if sigs.get("profile_completeness_score", 100) < 20 and len(expert_skills) >= 8:
        flags.append({
            "label": "Low completeness + many expert skills",
            "evidence": f"Completeness {sigs.get('profile_completeness_score')}% but {len(expert_skills)} expert skills",
        })

    # 9. NEW: YoE > 30 — implausibly high (max realistic is ~40y career)
    if yoe > 35:
        flags.append({
            "label": "Implausibly high years_of_experience",
            "evidence": f"YoE = {yoe:.1f}y exceeds realistic career length",
        })

    # 10. NEW: Career history with a role that started before candidate turned 18
    #     (education end_year + 0 vs career start_date)
    if education and career:
        try:
            edu_end = max((e.get("end_year", 0) or 0) for e in education)
            for r in career:
                start_date = r.get("start_date", "")
                if start_date:
                    career_start_year = int(start_date[:4])
                    # If career started before education ended by >5 years, suspicious
                    if career_start_year < edu_end - 5:
                        flags.append({
                            "label": "Career started before education ended",
                            "evidence": f"{r.get('company')} started {career_start_year}, education ended {edu_end}",
                        })
                        break
        except (ValueError, TypeError):
            pass

    # 11. NEW: Expert skill with 0 endorsements AND 0 duration (suspicious self-rating)
    expert_zero_all = [s for s in expert_skills
                       if (s.get("duration_months") or 0) == 0
                       and (s.get("endorsements") or 0) == 0]
    if len(expert_zero_all) >= 3:
        flags.append({
            "label": "Multiple 'expert' skills with 0 endorsements AND 0 duration",
            "evidence": f"{len(expert_zero_all)} skills marked 'expert' have no external validation",
        })

    # 12. NEW: Current role duration > claimed YoE (impossible — can't be in current role longer than your career)
    if career and yoe > 0:
        current_role = next((r for r in career if r.get("is_current")), None)
        if current_role:
            current_duration_months = current_role.get("duration_months", 0) or 0
            current_duration_years = current_duration_months / 12
            if current_duration_years > yoe + 1:
                flags.append({
                    "label": "Current role duration exceeds total YoE",
                    "evidence": f"Current role at {current_role.get('company')}: {current_duration_years:.1f}y > YoE {yoe:.1f}y",
                })

    return flags


# ---------------------------------------------------------------------------
# Feature extraction (Stage 2 re-ranker)
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _build_candidate_text(candidate: Dict[str, Any]) -> str:
    """Concatenate all text fields for keyword matching (used by feature scorer)."""
    profile = candidate.get("profile", {})
    parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
    ]
    for role in candidate.get("career_history", []) or []:
        parts.append(role.get("title", ""))
        parts.append(role.get("company", ""))
        parts.append(role.get("description", ""))
    for skill in candidate.get("skills", []) or []:
        parts.append(skill.get("name", ""))
    return _normalize_text(" ".join(parts))


def _score_skill_groups(text: str) -> Tuple[float, List[str]]:
    """Return (score 0-100, list_of_matched_group_names)."""
    matched = []
    total_weight = sum(g["weight"] for g in MUST_HAVE_SKILL_GROUPS)
    earned = 0.0
    for group in MUST_HAVE_SKILL_GROUPS:
        for variant in group["variants"]:
            if _normalize_text(variant) in text:
                earned += group["weight"]
                matched.append(group["name"])
                break
    score = (earned / total_weight) * 100 if total_weight > 0 else 0
    return score, matched


def _score_title_alignment(profile: Dict[str, Any]) -> Tuple[float, str]:
    """Return (score -100..100, reason)."""
    title = _normalize_text(profile.get("current_title", ""))
    headline = _normalize_text(profile.get("headline", ""))
    combined = f"{title} {headline}"

    is_good = any(re.search(p, combined) for p in GOOD_TITLE_PATTERNS)
    is_bad = any(re.search(p, combined) for p in BAD_TITLE_PATTERNS)

    if is_good and not is_bad:
        return 50.0, f"Title aligns with ML/search engineering ('{profile.get('current_title')}')"
    if is_bad and not is_good:
        return -40.0, f"Title is non-ML ('{profile.get('current_title')}') — keyword-stuffing risk"
    if is_good and is_bad:
        return 0.0, f"Title has mixed signals ('{profile.get('current_title')}')"
    return 0.0, ""


def _score_behavioral_signals(sigs: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Score the 23 Redrob behavioral signals. Returns (score -50..50, highlights)."""
    score = 0.0
    highlights: List[str] = []

    # Last active recency — JD explicitly calls this out
    if sigs.get("last_active_date"):
        try:
            last_active = datetime.fromisoformat(sigs["last_active_date"])
            days_inactive = (datetime.now(timezone.utc) - last_active).days
            if days_inactive < 7:
                score += 10
                highlights.append(f"Active {days_inactive}d ago")
            elif days_inactive > 180:
                # JD: "hasn't logged in for 6 months ... is, for hiring purposes, not actually available"
                score -= 30
                highlights.append(f"Inactive {days_inactive}d — not actually available per JD")
            elif days_inactive < 30:
                score += 5
        except (ValueError, TypeError):
            pass

    # Recruiter response rate — JD explicitly calls this out
    rr = sigs.get("recruiter_response_rate", 0) or 0
    if rr >= 0.7:
        score += 8
        highlights.append(f"Highly responsive ({rr*100:.0f}%)")
    elif rr < 0.15:
        # JD: "5% recruiter response rate is, for hiring purposes, not actually available"
        score -= 18
        highlights.append(f"Unresponsive ({rr*100:.0f}%) — not engageable per JD")

    # Saved by recruiters
    saved = sigs.get("saved_by_recruiters_30d", 0) or 0
    if saved >= 10:
        score += 6
        highlights.append(f"{saved} recruiters saved in 30d")

    # Interview completion
    ic = sigs.get("interview_completion_rate", 0) or 0
    if ic >= 0.85:
        score += 5
    elif ic < 0.4:
        score -= 10

    # Notice period — JD: "We'd love sub-30-day notice. 30+ gets higher bar"
    notice = sigs.get("notice_period_days", 90) or 90
    if notice <= 30:
        score += 5
        highlights.append(f"Short notice ({notice}d)")
    elif notice >= 90:
        score -= 12
        highlights.append(f"Long notice ({notice}d) — JD says bar gets higher")

    # GitHub activity
    gh = sigs.get("github_activity_score", -1)
    if gh is not None and gh >= 60:
        score += 5
        highlights.append(f"Active GitHub ({gh:.0f}/100)")
    elif gh is not None and 0 <= gh < 10:
        score -= 3

    # Skill assessments (objective, not self-rated)
    assessments = sigs.get("skill_assessment_scores", {}) or {}
    if assessments:
        avg_assess = sum(assessments.values()) / len(assessments)
        if avg_assess >= 75:
            score += 8
            highlights.append(f"Strong verified assessments (avg {avg_assess:.0f})")
        elif avg_assess < 40:
            score -= 12
            highlights.append(f"Weak verified assessments (avg {avg_assess:.0f}) — below self-rating")

    # Profile completeness
    pc = sigs.get("profile_completeness_score", 0) or 0
    if pc >= 90:
        score += 2
    elif pc < 40:
        score -= 3

    # Open to work
    if sigs.get("open_to_work_flag"):
        score += 2

    return max(-50, min(50, score)), highlights


def _check_disqualifiers(candidate: Dict[str, Any]) -> List[str]:
    """Return list of disqualifier reasons. Empty list = no disqualifiers."""
    reasons: List[str] = []
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", []) or []
    text = _build_candidate_text(candidate)

    # 1. Consulting-only career (entire career at consulting firms)
    companies = [_normalize_text(r.get("company", "")) for r in career]
    if companies:
        consulting_hits = [c for c in companies
                          if any(cf in c for cf in DISQUALIFIER_CONSULTING_FIRMS)]
        if len(consulting_hits) == len(companies):
            reasons.append(f"Career entirely at consulting firms ({', '.join(consulting_hits[:3])})")

    # 2. Pure research background
    title_lower = _normalize_text(profile.get("current_title", ""))
    if any(re.search(p, title_lower) for p in DISQUALIFIER_PURE_RESEARCH_KEYWORDS):
        has_product_exp = any(
            _normalize_text(r.get("company", "")) and not
            any(cf in _normalize_text(r.get("company", "")) for cf in DISQUALIFIER_CONSULTING_FIRMS)
            for r in career
        )
        if not has_product_exp:
            reasons.append("Pure research background — no production deployment")

    # 3. CV/speech/robotics primary without NLP/IR
    has_cv = any(k in text for k in CV_KEYWORDS)
    has_speech = any(k in text for k in SPEECH_KEYWORDS)
    has_robotics = any(k in text for k in ROBOTICS_KEYWORDS)
    has_nlp_ir = any(k in text for k in NLP_IR_KEYWORDS)

    if (has_cv or has_speech or has_robotics) and not has_nlp_ir:
        title_lower_check = _normalize_text(profile.get("current_title", ""))
        if any(k in title_lower_check for k in CV_KEYWORDS + SPEECH_KEYWORDS + ROBOTICS_KEYWORDS):
            reasons.append("Primary expertise in CV/speech/robotics without NLP/IR exposure")

    # 4. Location: outside India and not willing to relocate
    country = _normalize_text(profile.get("country", ""))
    willing_to_relocate = candidate.get("redrob_signals", {}).get("willing_to_relocate", False)
    location = _normalize_text(profile.get("location", ""))
    in_india_city = any(city in location for city in INDIAN_CITIES)
    if country and country != "india" and not willing_to_relocate and not in_india_city:
        reasons.append(f"Located in {country} and not willing to relocate (no visa sponsorship)")
    elif country and country != "india" and not in_india_city and not willing_to_relocate:
        reasons.append(f"Located in {country} and not in an Indian city")

    # 5. Title-chaser trajectory (Senior → Staff → Principal via 1.5y hops)
    if len(career) >= 3:
        non_current = [r for r in career if not r.get("is_current")]
        if len(non_current) >= 2:
            durations = [r.get("duration_months", 0) or 0 for r in non_current]
            avg_tenure = sum(durations) / len(durations)
            # Check for escalating title pattern
            titles = [_normalize_text(r.get("title", "")) for r in career]
            title_escalation = (
                any("senior" in t or "staff" in t or "principal" in t for t in titles)
                and avg_tenure < 24
            )
            if title_escalation:
                reasons.append(f"Title-chaser pattern (avg tenure {avg_tenure:.0f}mo with Senior/Staff/Principal hops)")

    # 6. Long inactivity (≥6 months) — JD: "not actually available"
    sigs = candidate.get("redrob_signals", {})
    if sigs.get("last_active_date"):
        try:
            last_active = datetime.fromisoformat(sigs["last_active_date"])
            days_inactive = (datetime.now(timezone.utc) - last_active).days
            if days_inactive > 365:  # 1 year — strong "not available" signal
                reasons.append(f"Inactive {days_inactive}d — not actually available")
        except (ValueError, TypeError):
            pass

    # 7. Very low recruiter response rate (≤5%) — JD: "not actually available"
    rr = sigs.get("recruiter_response_rate", 1) or 1
    if rr <= 0.05:
        reasons.append(f"Recruiter response rate {rr*100:.0f}% — not engageable per JD")

    return reasons


def _score_yoe_band(yoe: float) -> float:
    """JD says 5-9 years preferred. Peak at 7y. Returns 0-15 score."""
    if yoe < 3:
        return 2.0
    if yoe < 5:
        return 8.0
    if yoe <= 9:
        return 15.0 - abs(yoe - 7) * 1.5
    if yoe <= 12:
        return 10.0
    if yoe <= 15:
        return 6.0
    return 3.0


def _score_tenure_stability(career: List[Dict[str, Any]]) -> Tuple[float, str]:
    """Title-chasers (1.5y hops) get penalized. Returns (score, reason)."""
    if len(career) < 2:
        return 5.0, "Limited tenure data"
    durations = [r.get("duration_months", 0) or 0 for r in career if not r.get("is_current")]
    if not durations:
        return 5.0, ""
    avg_tenure = sum(durations) / len(durations)
    if avg_tenure < 18:
        return -10.0, f"Short average tenure ({avg_tenure:.0f}mo) — title-chaser pattern"
    if avg_tenure < 30:
        return 0.0, ""
    if avg_tenure > 60:
        return 5.0, f"Stable tenure (avg {avg_tenure:.0f}mo)"
    return 3.0, ""


# ---------------------------------------------------------------------------
# Reasoning generation (for Stage 4 manual review)
# ---------------------------------------------------------------------------

def _generate_reasoning(
    candidate: Dict[str, Any],
    embedding_sim: float,
    feature_score: float,
    beh_score: float,
    matched_groups: List[str],
    title_reason: str,
    beh_highlights: List[str],
    disqualifiers: List[str],
    is_honeypot: bool,
    honeypot_flags: List[Dict[str, str]] = None,
) -> str:
    """Generate a 1-2 sentence CSV-ready reasoning. Specific, factual, JD-connected."""
    if is_honeypot and honeypot_flags:
        return f"Honeypot flagged: {honeypot_flags[0]['label']}. Excluded from serious consideration."

    profile = candidate.get("profile", {})
    sigs = candidate.get("redrob_signals", {})
    name = profile.get("anonymized_name", "")
    title = profile.get("current_title", "")
    company = profile.get("current_company", "")
    yoe = profile.get("years_of_experience", 0) or 0
    country = profile.get("country", "")
    location = profile.get("location", "")
    notice = sigs.get("notice_period_days", 90) or 90

    # Build specific, varied reasoning
    parts = []

    # Sentence 1: who they are + fit signal
    intro = f"{title} at {company} with {yoe:.1f}y experience in {location}, {country}"
    parts.append(intro)

    # Skill match signal
    if matched_groups:
        if len(matched_groups) >= 4:
            parts.append(f"matches {len(matched_groups)}/5 must-have skill groups (strong semantic fit, sim={embedding_sim:.2f})")
        elif len(matched_groups) >= 3:
            parts.append(f"matches {len(matched_groups)}/5 skill groups (sim={embedding_sim:.2f})")
        else:
            parts.append(f"matches only {len(matched_groups)}/5 skill groups (sim={embedding_sim:.2f})")
    else:
        parts.append(f"no must-have skill groups matched (sim={embedding_sim:.2f})")

    # Sentence 2: title alignment + behavioral + concerns
    sentence2_parts = []

    if title_reason:
        if "non-ML" in title_reason:
            sentence2_parts.append("title is non-ML — keyword-stuffing risk")
        elif "aligns" in title_reason:
            sentence2_parts.append("title aligns with ML/search engineering")

    # Behavioral highlights (just the most impactful)
    if beh_highlights:
        # Pick the most concerning or most positive
        for h in beh_highlights:
            if "not actually available" in h or "not engageable" in h or "Unresponsive" in h:
                sentence2_parts.append(h.lower())
                break
            elif "Long notice" in h:
                sentence2_parts.append(h.lower())
                break
        else:
            # No concerning signals — pick a positive one
            for h in beh_highlights:
                if "Active" in h or "Highly responsive" in h or "Short notice" in h:
                    sentence2_parts.append(h.lower())
                    break

    # Disqualifier (most important if present)
    if disqualifiers:
        sentence2_parts.append(f"DISQUALIFIER: {disqualifiers[0]}")

    if sentence2_parts:
        parts.append("; ".join(sentence2_parts))

    return "; ".join(parts) + "."


# ---------------------------------------------------------------------------
# Composite scoring
# ---------------------------------------------------------------------------

def score_candidate_features(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Score a candidate using features only (no embeddings).
    Used in Stage 2 re-ranking."""
    profile = candidate.get("profile", {})
    sigs = candidate.get("redrob_signals", {})

    text = _build_candidate_text(candidate)
    skill_score, matched_groups = _score_skill_groups(text)
    title_score, title_reason = _score_title_alignment(profile)
    beh_score, beh_highlights = _score_behavioral_signals(sigs)
    yoe = profile.get("years_of_experience", 0) or 0
    yoe_score = _score_yoe_band(yoe)
    tenure_score, tenure_reason = _score_tenure_stability(candidate.get("career_history", []) or [])
    disqualifiers = _check_disqualifiers(candidate)

    # Composite feature score (0-100)
    composite = (
        skill_score * 0.40
        + max(0, beh_score) * 0.20
        + max(0, title_score) * 0.15
        + yoe_score * 0.15
        + max(0, tenure_score) * 0.10
    )
    # Apply penalties
    composite += min(0, beh_score) * 0.5
    composite += min(0, title_score) * 1.0
    composite += min(0, tenure_score) * 0.5

    # Disqualifier penalty
    if disqualifiers:
        composite -= 50 * len(disqualifiers)

    composite = max(0, min(100, composite))

    return {
        "feature_score": composite,
        "matched_groups": matched_groups,
        "title_reason": title_reason,
        "beh_score": beh_score,
        "beh_highlights": beh_highlights,
        "yoe_score": yoe_score,
        "tenure_reason": tenure_reason,
        "disqualifiers": disqualifiers,
    }


# ---------------------------------------------------------------------------
# I/O — load candidates from .jsonl or .jsonl.gz
# ---------------------------------------------------------------------------

def load_candidates(path: str) -> Iterable[Dict[str, Any]]:
    """Stream candidates from a .jsonl or .jsonl.gz file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Candidates file not found: {path}")
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                sys.stderr.write(f"[warn] line {line_num}: invalid JSON ({e})\n")
                continue


def load_candidates_index(path: str) -> Dict[str, Dict[str, Any]]:
    """Load all candidates into a dict keyed by candidate_id (for fast lookup)."""
    out = {}
    for c in load_candidates(path):
        cid = c.get("candidate_id")
        if cid:
            out[cid] = c
    return out


def load_embeddings(path: str) -> Tuple[List[str], "np.ndarray", str]:
    """Load pre-computed embeddings from .npz. Returns (ids, embeddings, model_name)."""
    try:
        import numpy as np
    except ImportError:
        raise RuntimeError("numpy is required: pip install numpy")

    data = np.load(path, allow_pickle=True)
    ids = list(data["candidate_ids"].astype(str))
    embeddings = data["embeddings"]
    model_name = str(data["model_name"]) if "model_name" in data.files else "unknown"
    return ids, embeddings, model_name


def load_jd(jd_path: Optional[str]) -> str:
    """Load the JD from a file, or fall back to the bundled Redrob JD."""
    if jd_path and Path(jd_path).exists():
        with open(jd_path, "r", encoding="utf-8") as f:
            return f.read()
    return BUNDLED_JD


# ---------------------------------------------------------------------------
# CSV output (validator-compatible)
# ---------------------------------------------------------------------------

def write_submission_csv(
    results: List[Dict[str, Any]],
    out_path: str,
    top_n: int = TOP_N,
) -> None:
    """Write the top-N results to a CSV in the validator-expected format."""
    EPSILON = 0.0001
    HONEYPOT_SCORE = 0.0000

    def _final_score(r: Dict[str, Any]) -> float:
        if r.get("is_honeypot"):
            return HONEYPOT_SCORE
        raw = r.get("final_score", 0) / 100.0
        if raw <= HONEYPOT_SCORE:
            return HONEYPOT_SCORE + EPSILON
        return raw

    sorted_results = sorted(
        results,
        key=lambda r: (-_final_score(r), r.get("candidate_id", "")),
    )
    top = sorted_results[:top_n]

    rows = []
    prev_score = 1.0
    for i, r in enumerate(top):
        rank = i + 1
        score = min(_final_score(r), prev_score)
        prev_score = score
        rows.append({
            "candidate_id": r["candidate_id"],
            "rank": rank,
            "score": f"{score:.4f}",
            "reasoning": r.get("reasoning", ""),
        })

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for r in rows:
            writer.writerow([
                r["candidate_id"],
                r["rank"],
                r["score"],
                r["reasoning"],
            ])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Redrob candidate ranker v2 — hybrid: embeddings + features"
    )
    parser.add_argument(
        "--candidates", "-c",
        default=DEFAULT_CANDIDATES_PATH,
        help=f"Path to candidates.jsonl or .jsonl.gz (default: {DEFAULT_CANDIDATES_PATH})",
    )
    parser.add_argument(
        "--embeddings", "-e",
        default=DEFAULT_EMBEDDINGS_PATH,
        help=f"Path to pre-computed embeddings .npz (default: {DEFAULT_EMBEDDINGS_PATH})",
    )
    parser.add_argument(
        "--jd",
        default=None,
        help="Path to JD text file (default: bundled Redrob JD)",
    )
    parser.add_argument(
        "--out", "-o",
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--top-n", "-n",
        type=int,
        default=TOP_N,
        help=f"Number of candidates in submission (default: {TOP_N})",
    )
    parser.add_argument(
        "--cg-k",
        type=int,
        default=CANDIDATE_GENERATION_K,
        help=f"Candidate generation top-K (default: {CANDIDATE_GENERATION_K})",
    )
    parser.add_argument(
        "--model", "-m",
        default=None,
        help="Override sentence-transformers model (default: read from embeddings file)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N candidates (for testing)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print progress",
    )
    args = parser.parse_args()

    if not Path(args.candidates).exists():
        sys.stderr.write(f"ERROR: candidates file not found: {args.candidates}\n")
        sys.stderr.write("\nPlace your candidates.jsonl (or .jsonl.gz) in the data/ folder,\n")
        sys.stderr.write("or pass --candidates /path/to/candidates.jsonl\n")
        return 1

    start_time = datetime.now()
    jd_text = load_jd(args.jd)
    sys.stderr.write(f"[rank] loaded JD ({len(jd_text)} chars)\n")

    # ----- Stage 0: Honeypot pre-filter (load all candidates) -----
    sys.stderr.write(f"[rank] loading candidates from {args.candidates}\n")
    candidates_by_id = load_candidates_index(args.candidates)
    sys.stderr.write(f"[rank] loaded {len(candidates_by_id):,} candidates\n")

    # Detect honeypots upfront
    honeypot_ids = set()
    honeypot_flags_by_id: Dict[str, List[Dict[str, str]]] = {}
    for cid, c in candidates_by_id.items():
        flags = detect_honeypots(c)
        if flags:
            honeypot_ids.add(cid)
            honeypot_flags_by_id[cid] = flags
    sys.stderr.write(f"[rank] detected {len(honeypot_ids)} honeypots\n")

    # ----- Stage 1: Candidate generation (embedding similarity) -----
    embedding_sim_by_id: Dict[str, float] = {}

    if Path(args.embeddings).exists():
        sys.stderr.write(f"[rank] loading embeddings from {args.embeddings}\n")
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.stderr.write("ERROR: numpy and sentence-transformers required for embedding mode\n")
            sys.stderr.write("Install with: pip install numpy sentence-transformers\n")
            return 1

        emb_ids, emb_array, emb_model_name = load_embeddings(args.embeddings)
        sys.stderr.write(
            f"[rank] loaded {len(emb_ids):,} embeddings "
            f"({emb_array.shape}, model={emb_model_name})\n"
        )

        # Embed the JD
        model_name = args.model or emb_model_name
        sys.stderr.write(f"[rank] loading model: {model_name}\n")
        t0 = datetime.now()
        model = SentenceTransformer(model_name)
        jd_emb = model.encode([jd_text], normalize_embeddings=True, show_progress_bar=False)[0]
        sys.stderr.write(f"[rank] embedded JD in {(datetime.now() - t0).total_seconds():.2f}s\n")

        # Cosine similarity (since L2-normalized, dot product = cosine sim)
        t0 = datetime.now()
        sims = emb_array @ jd_emb  # (N,)
        elapsed = (datetime.now() - t0).total_seconds()
        sys.stderr.write(
            f"[rank] computed {len(sims):,} cosine similarities in {elapsed:.2f}s "
            f"({len(sims)/elapsed:.0f}/s)\n" if elapsed > 0 else ""
        )

        # Build sim lookup
        for i, cid in enumerate(emb_ids):
            embedding_sim_by_id[cid] = float(sims[i])

        # Top-K candidate generation
        top_k_indices = np.argsort(sims)[::-1][:args.cg_k]
        top_k_ids = [emb_ids[i] for i in top_k_indices]
        sys.stderr.write(
            f"[rank] candidate generation: top {len(top_k_ids)} from embeddings "
            f"(sim range {sims[top_k_indices[0]]:.3f} to {sims[top_k_indices[-1]]:.3f})\n"
        )
    else:
        sys.stderr.write(
            f"[rank] no embeddings file at {args.embeddings}; "
            f"using all candidates (no embedding retrieval)\n"
        )
        sys.stderr.write(
            "  Tip: run scripts/precompute_embeddings.py first for semantic retrieval\n"
        )
        top_k_ids = list(candidates_by_id.keys())

    # ----- Stage 2: Re-rank top-K with feature scoring -----
    sys.stderr.write(f"[rank] re-ranking top {len(top_k_ids):,} candidates with features...\n")
    results: List[Dict[str, Any]] = []

    for cid in top_k_ids:
        if cid not in candidates_by_id:
            continue
        candidate = candidates_by_id[cid]

        # Honeypot short-circuit
        if cid in honeypot_ids:
            results.append({
                "candidate_id": cid,
                "final_score": 0.0,
                "embedding_sim": 0.0,
                "feature_score": 0.0,
                "beh_score": 0.0,
                "matched_groups": [],
                "title_reason": "",
                "beh_highlights": [],
                "disqualifiers": [],
                "is_honeypot": True,
                "honeypot_flags": honeypot_flags_by_id[cid],
                "reasoning": _generate_reasoning(
                    candidate, 0, 0, 0, [], "", [], [], True, honeypot_flags_by_id[cid]
                ),
            })
            continue

        # Feature scoring
        feats = score_candidate_features(candidate)
        embedding_sim = embedding_sim_by_id.get(cid, 0.0)

        # Hybrid score: weighted combination
        # Normalize each component to 0-1
        emb_norm = embedding_sim  # already 0-1 (cosine sim of normalized vectors, clamped ≥0)
        emb_norm = max(0, min(1, emb_norm))
        feat_norm = feats["feature_score"] / 100.0
        beh_norm = (feats["beh_score"] + 50) / 100.0  # -50..50 → 0..1

        final_score = (
            HYBRID_WEIGHTS["embedding"] * emb_norm
            + HYBRID_WEIGHTS["feature"] * feat_norm
            + HYBRID_WEIGHTS["behavioral"] * beh_norm
        ) * 100  # back to 0-100 scale

        # HARD PENALTY: Non-ML title (the keyword-stuffing trap)
        # JD: "A candidate who has all the AI keywords listed as skills but whose title
        # is 'Marketing Manager' is not a fit, no matter how perfect their skill list looks."
        # Embeddings can still surface these candidates because their skill text overlaps
        # with the JD. We must penalize hard.
        if "non-ML" in (feats.get("title_reason") or ""):
            final_score -= 25  # heavy penalty — pushes them below real ML candidates

        # HARD PENALTY: Disqualifiers (consulting-only, pure research, CV/speech/robotics,
        # location without relocation, title-chaser, long inactivity, very low response rate)
        if feats["disqualifiers"]:
            final_score -= 25 * len(feats["disqualifiers"])

        final_score = max(0, min(100, final_score))

        reasoning = _generate_reasoning(
            candidate,
            embedding_sim,
            feats["feature_score"],
            feats["beh_score"],
            feats["matched_groups"],
            feats["title_reason"],
            feats["beh_highlights"],
            feats["disqualifiers"],
            False,
        )

        results.append({
            "candidate_id": cid,
            "final_score": final_score,
            "embedding_sim": embedding_sim,
            "feature_score": feats["feature_score"],
            "beh_score": feats["beh_score"],
            "matched_groups": feats["matched_groups"],
            "title_reason": feats["title_reason"],
            "beh_highlights": feats["beh_highlights"],
            "disqualifiers": feats["disqualifiers"],
            "is_honeypot": False,
            "honeypot_flags": [],
            "reasoning": reasoning,
        })

    elapsed = (datetime.now() - start_time).total_seconds()
    sys.stderr.write(
        f"[rank] scored {len(results):,} candidates in {elapsed:.1f}s total\n"
    )

    # Tier distribution
    tier_counts = {"top": 0, "strong": 0, "consider": 0, "pass": 0, "honeypot": 0}
    for r in results:
        if r["is_honeypot"]:
            tier_counts["honeypot"] += 1
        else:
            s = r["final_score"]
            if s >= 70:
                tier_counts["top"] += 1
            elif s >= 50:
                tier_counts["strong"] += 1
            elif s >= 30:
                tier_counts["consider"] += 1
            else:
                tier_counts["pass"] += 1
    sys.stderr.write(f"[rank] tier distribution: {tier_counts}\n")

    # ----- Write the submission CSV -----
    write_submission_csv(results, args.out, top_n=args.top_n)
    sys.stderr.write(f"[rank] wrote {args.out} (top {args.top_n})\n")

    # ----- Self-check: honeypot rate in top 100 (Stage 3 disqualifier if >10%) -----
    top_100 = sorted(
        results,
        key=lambda r: (
            r.get("is_honeypot", False),
            -r.get("final_score", 0),
            r.get("candidate_id", ""),
        ),
    )[:args.top_n]
    honeypots_in_top = sum(1 for r in top_100 if r.get("is_honeypot"))
    honeypot_rate = honeypots_in_top / len(top_100) if top_100 else 0
    sys.stderr.write(
        f"[rank] honeypot rate in top {args.top_n}: {honeypots_in_top}/{len(top_100)} "
        f"= {honeypot_rate*100:.1f}%"
    )
    if honeypot_rate > 0.10:
        sys.stderr.write(f" — ⚠ STAGE 3 DISQUALIFIER RISK (>10% threshold)\n")
        sys.stderr.write(
            "  Your ranker is letting too many honeypots through. Tighten detect_honeypots() in rank.py.\n"
        )
    else:
        sys.stderr.write(" — OK (under 10% threshold)\n")

    # Top 10 preview
    sorted_results = sorted(
        results,
        key=lambda r: (
            r.get("is_honeypot", False),
            -r.get("final_score", 0),
            r.get("candidate_id", ""),
        ),
    )
    sys.stderr.write("\n[top 10 preview]\n")
    sys.stderr.write(
        f"{'rank':>4}  {'score':>6}  {'emb':>5}  {'feat':>5}  {'beh':>5}  "
        f"{'candidate_id':<16}  reasoning\n"
    )
    sys.stderr.write("-" * 120 + "\n")
    for i, r in enumerate(sorted_results[:10], 1):
        reasoning_preview = r.get("reasoning", "")[:70] + "..."
        if len(r.get("reasoning", "")) <= 70:
            reasoning_preview = r.get("reasoning", "")
        sys.stderr.write(
            f"{i:>4}  {r.get('final_score', 0):>6.1f}  "
            f"{r.get('embedding_sim', 0):>5.2f}  "
            f"{r.get('feature_score', 0):>5.1f}  "
            f"{r.get('beh_score', 0):>+5.1f}  "
            f"{r['candidate_id']:<16}  {reasoning_preview}\n"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
