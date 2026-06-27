<div align="center">

# TalentLens

**AI candidate ranking for the Redrob Intelligent Candidate Discovery & Ranking Challenge.**

LLM-powered JD understanding (Groq `gpt-oss-120b`) + hybrid CPU-only ranking (semantic embeddings + feature scoring + behavioral signals + 12-check honeypot detection). Rank any candidate pool against any JD, download a validator-ready `submission.csv`.

[![Architecture](https://img.shields.io/badge/architecture-hybrid%20two--stage-blue)]()
[![LLM](https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b-purple)]()
[![Compute](https://img.shields.io/badge/compute-CPU--only%20·%20no%20network-green)]()
[![Runtime](https://img.shields.io/badge/runtime-%3C5s%20on%20100K-brightgreen)]()
[![Validator](https://img.shields.io/badge/validator-compatible-success)]()

</div>

---

## Table of Contents

- [Demo & Resources](#demo--resources)
- [Overview](#overview)
- [Quick Start (5-Step Web App)](#quick-start-5-step-web-app)
- [Local CLI (for the Full 100K Pool)](#local-cli-for-the-full-100k-pool)
- [Architecture](#architecture)
- [Why This Design Wins](#why-this-design-wins)
- [LLM Configuration (Groq Cloud)](#llm-configuration-groq-cloud)
- [Compute Constraints Compliance](#compute-constraints-compliance)
- [Honeypot Detection (12 Checks)](#honeypot-detection-12-checks)
- [Disqualifier Enforcement](#disqualifier-enforcement)
- [Offline Evaluation Framework](#offline-evaluation-framework)
- [File Structure](#file-structure)
- [Stage 3 Reproduction (Docker)](#stage-3-reproduction-docker)
- [Genius-Level Design Choices](#genius-level-design-choices)
- [Contributing](#contributing)
- [Deployment Guide (Vercel & Render)](#deployment-guide-vercel--render)
- [License](#license)

---

## Demo & Resources

- **Demo Video**: Check out the [TalentLens Demo Video](assets/Demo.mp4) showing the 5-step web app and ranking execution.
- **Pitch Deck**: View the [TalentLens RedrobAI Presentation (PDF)](assets/TalentLens%20RedrobAI.pdf) for system details.
- **Rank Results**: Download the generated shortlist and features in [Rank Results (Excel)](assets/Rank%20Results.xlsx) or the default CSV output.
- **Full Candidate Dataset**: The 100K candidate pool is available compressed at [data/candidates.jsonl.zip](data/candidates.jsonl.zip).

---

## Overview

TalentLens ranks candidates the way a great recruiter would — not by matching keywords, but by understanding what the role actually needs and looking at the full picture: career history, skills, behavioral signals, platform activity, and honeypot detection.

**Three layers of intelligence:**

1. **LLM JD Understanding** (Groq `gpt-oss-120b`) — Extracts a structured rubric from any JD: responsibilities, must-have skills **with semantic variants** (so "embeddings & retrieval" matches `sentence-transformers`, `BGE`, `E5`, `drift`, `index refresh`, etc.), behavioral traits, and disqualifiers. Happens BEFORE the ranking step — challenge-compliant.

2. **Semantic Embedding Retrieval** (`all-MiniLM-L6-v2`, 384-dim) — Pre-computed offline for all 100K candidates. At ranking time, embeds the JD once (~50ms) and cosine-similarity-ranks all candidates (~1s for 100K). Catches the "Tier 5 candidate who built a recommendation system" that substring matching misses.

3. **Feature-Based Re-Ranker** — For the top 1000 from embedding retrieval: skill-group match, title alignment (penalizes non-ML titles even with AI keywords — the keyword-stuffing trap defense), YoE band, tenure stability, behavioral signals (the 23 Redrob platform signals), and disqualifier penalties. Honeypots are hard-zeroed and forced to the bottom.

**Output:** A `submission.csv` in the exact format `validate_submission.py` expects — `candidate_id, rank, score, reasoning`, top 100, scores 0-1 non-increasing, honeypots at the bottom, tie-break by `candidate_id` ascending.

---

## Quick Start (5-Step Web App)

```
┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ 1. Paste JD  │► │ 2. LLM rubric│► │ 3. Upload    │► │ 4. Rank      │► │ 5. Download  │
│              │  │              │  │ candidates   │  │              │  │ submission   │
│ Or use       │  │ Groq         │  │ .jsonl       │  │ CPU-only     │  │ .csv         │
│ bundled      │  │ gpt-oss-120b │  │ .jsonl.gz    │  │ subprocess   │  │              │
│ Redrob JD    │  │              │  │ .json        │  │              │  │ validator-   │
│              │  │ Or skip →    │  │              │  │              │  │ ready        │
│              │  │ bundled      │  │ up to 500 MB │  │              │  │              │
│              │  │ rubric       │  │ compressed   │  │              │  │              │
└──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘
```

### Setup

1. **Set your Groq API key** (required for Step 2 LLM rubric extraction):
   ```bash
   echo 'GROQ_API_KEY=gsk_your_key_here' >> .env
   ```
   Get a free key at <https://console.groq.com/keys>. If you skip this, you can still use the bundled Redrob JD (which has a precomputed rubric).

2. **(Optional, for speed) Pre-compute embeddings** for the 100K pool:
   ```bash
   pip install -r requirements.txt
   python scripts/precompute_embeddings.py \
       --candidates data/candidates.jsonl.gz \
       --out data/candidate_embeddings.npz \
       --verbose
   ```
   The web app auto-detects `data/candidate_embeddings.npz` and uses it. With embeddings, 100K candidates rank in ~5s. Without, ~3-5 min.

3. **Start the web app**:
   ```bash
   bun run dev
   ```

4. **Open the preview URL** and walk through the 5 steps:
   - **Step 1**: Paste the JD (or click "Use bundled Redrob JD")
   - **Step 2**: Extract rubric via LLM — choose any Groq model from the dropdown (default: `gpt-oss-120b`), or skip if using the bundled JD
   - **Step 3**: Upload `candidates.jsonl.gz` (the 100K file — ~52 MB compressed)
   - **Step 4**: Wait for ranking (~5s with embeddings, ~3-5 min without)
   - **Step 5**: Download `submission.csv`

5. **Validate**:
   ```bash
   python upload/validate_submission.py submission.csv
   # → "Submission is valid."
   ```

### Will the 100K file work via the web?

**Yes.** The server:
- Accepts `multipart/form-data` file upload (not JSON body) — no Node OOM
- Auto-detects gzip via magic bytes (`1f 8b`) and decompresses server-side
- Streams decompressed content to a temp file, passes the path to the Python subprocess
- File size cap: **500 MB compressed** (covers the 52 MB gzipped 100K file with huge headroom)
- No cap on decompressed size (Python ranker streams line-by-line)

---

## Local CLI (for the Full 100K Pool)

For the most control, run the ranker locally:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your candidates.jsonl
cp /path/to/candidates.jsonl.gz data/

# 3. Pre-compute embeddings (offline, one-time, ~50 min for 100K)
python scripts/precompute_embeddings.py \
    --candidates data/candidates.jsonl.gz \
    --out data/candidate_embeddings.npz \
    --verbose

# 4. Run the ranker (≤5 min, CPU-only, no network)
python scripts/rank.py \
    --candidates data/candidates.jsonl.gz \
    --embeddings data/candidate_embeddings.npz \
    --out submission.csv \
    --verbose

# 5. Validate
python upload/validate_submission.py submission.csv

# 6. (Optional) Self-evaluate
python scripts/evaluate.py --submission submission.csv --check-quality
```

### Optional: LLM Re-Ranking Offline

The challenge forbids LLM calls during the 5-min ranking step, but you can use Groq offline to produce richer reasoning for Stage 4 manual review:

```bash
export GROQ_API_KEY="gsk_your_key_here"

python scripts/llm_rerank.py \
    --candidates data/candidates.jsonl.gz \
    --ranked submission.csv \
    --top-n 100 \
    --out submission_llm.csv
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│  STEP 2 — LLM JD UNDERSTANDING (Groq gpt-oss-120b)                   │
│  Happens BEFORE the 5-min ranking step — challenge-compliant.        │
│                                                                      │
│  JD text ──► /api/parse-jd ──► Groq API ──► structured rubric:      │
│    • roleTitle, seniority, summary                                   │
│    • mustHaveSkills[] with semantic variants (e.g. "embeddings" →    │
│      ["sentence-transformers", "BGE", "E5", "drift", ...])          │
│    • behavioralTraits[], disqualifiers[], evaluationRubric           │
│                                                                      │
│  The rubric is passed to the Python ranker as --rubric rubric.json   │
│  and overrides the default skill groups.                             │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  OFFLINE (pre-computation, no time limit)                            │
│                                                                      │
│  candidates.jsonl ──► precompute_embeddings.py ──► embeddings.npz   │
│                       (all-MiniLM-L6-v2, 384-dim, ~150 MB for 100K) │
└─────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  STEPS 3-4 — RANKING (≤5 min CPU-only, no network — Section 3)       │
│                                                                      │
│  JD text ──► SentenceTransformer.encode() ──► jd_emb (384-dim)      │
│                                                          │           │
│  embeddings.npz ──► candidate_embs (100K × 384)          │           │
│                          │                               │           │
│                          ▼                               ▼           │
│                  cosine_sim = candidate_embs @ jd_emb                │
│                          │                                           │
│                          ▼                                           │
│              Stage 1: top-1000 candidate generation                 │
│                          │                                           │
│                          ▼                                           │
│       Stage 2: feature re-ranker (top 1000 → top 100)               │
│       ┌────────────────────────────────────────────────┐             │
│       │  Honeypot filter (12 checks, hard-zero)        │             │
│       │  Embedding sim  (55%, semantic)                │             │
│       │  Feature score  (30%, skill match + title)     │             │
│       │  Behavioral     (15%, 23 Redrob signals)       │             │
│       │  Disqualifier penalties (consulting, etc.)     │             │
│       │  Title penalty (keyword-stuffing trap defense) │             │
│       └────────────────────────────────────────────────┘             │
│                          │                                           │
│                          ▼                                           │
│                    submission.csv (top 100)                          │
│                          │                                           │
│                          ▼                                           │
│            Honeypot-rate self-check (warns if >10% in top 100)      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Why This Design Wins

The challenge scores submissions as: **NDCG@10 (50%) + NDCG@50 (30%) + MAP (15%) + P@10 (5%)**.
Top-10 quality is 55% of the score — that's where the design focus goes.

| Defense / Feature | What it does | Which metric it protects |
|---|---|---|
| **LLM JD understanding** (Groq `gpt-oss-120b`) | Extracts must-have skills WITH semantic variants from any JD — not just the bundled Redrob one. Lets the ranker adapt to ANY role. | NDCG@10 — better rubric → better top-10 |
| **Embedding-based retrieval** (`all-MiniLM-L6-v2`) | Catches the "Tier 5 candidate who built a recommendation system" that substring matching misses | NDCG@10 — surfaces true fits that lack exact keywords |
| **Title-alignment hard penalty** (-25 for non-ML titles) | Defeats the keyword-stuffing trap (HR Manager with "RAG" in skills ranks above real ML engineers) | P@10 — keeps non-fits out of top 10 |
| **12-check honeypot detector** (hard-zeroed) | Stage 3 disqualifier if >10% honeypots in top 100 — this is the most common reason submissions are thrown out | Stage 3 — keeps you in the competition |
| **Behavioral signal weighting** | A perfect-on-paper candidate who's been inactive 6+ months with <5% response rate is "not actually available" per the JD | NDCG@50 — keeps inactive candidates out of top 50 |
| **Disqualifier enforcement** (consulting-only, pure research, CV/speech/robotics, location, title-chaser) | The JD explicitly lists these — enforcing them is table stakes | MAP — keeps disqualifiable candidates out of the ranking |
| **Score monotonicity + tie-break by candidate_id ascending** | Validator requirement — submissions with non-monotonic scores or wrong tie-breaks are auto-rejected | Stage 1 — format validation |
| **Reasoning quality** (specific, factual, JD-connected, varied) | Stage 4 manual review samples 10 rows and checks for templating, hallucination, rank-tone mismatch | Stage 4 — advances you to the interview round |

---

## LLM Configuration (Groq Cloud)

TalentLens uses [Groq Cloud](https://groq.com) for LLM inference (JD understanding in Step 2, optional offline re-ranking). Groq is OpenAI-compatible, fast, and has a generous free tier.

### Setup

1. **Get a Groq API key** at <https://console.groq.com/keys> (free tier works)
2. **Add to `.env`**:
   ```bash
   GROQ_API_KEY=gsk_your_key_here
   # Optional: override the default model
   GROQ_MODEL=openai/gpt-oss-120b
   ```

### Available Models

The web app's Step 2 has a dropdown to switch models per-request. Default is `openai/gpt-oss-120b`. Popular alternatives on Groq:

| Model ID | Description | Context | Speed |
|---|---|---|---|
| `openai/gpt-oss-120b` | **Default.** OpenAI GPT-OSS 120B — best quality | 128K | medium |
| `openai/gpt-oss-20b` | GPT-OSS 20B — faster, smaller variant | 128K | fast |
| `llama-3.3-70b-versatile` | Meta Llama 3.3 70B — balanced | 128K | medium |
| `llama-3.1-8b-instant` | Meta Llama 3.1 8B — fastest, cheapest | 128K | fast |
| `mixtral-8x7b-32768` | Mistral Mixtral 8x7B — 32K context | 32K | medium |
| `gemma2-9b-it` | Google Gemma 2 9B | 8K | fast |

**Any Groq-hosted model works** — set `GROQ_MODEL` in `.env` for a permanent default, or override per-request via the UI dropdown. See the full model list at <https://console.groq.com/docs/models>.

### Challenge Compliance

The LLM is **only** used in Step 2 (JD understanding), which happens BEFORE the 5-min ranking step. The challenge's network constraint (Section 3) applies only to the ranking step that produces the CSV — pre-computation and JD understanding are explicitly allowed. The ranking step itself (Step 4) is 100% CPU-only with zero network calls.

---

## Compute Constraints Compliance

Per `submission_spec.docx` Section 3:

| Constraint | Limit | How we comply |
|---|---|---|
| Total runtime | ≤ 5 min wall-clock | ~5s for 100K candidates (embed JD + cosine sim + re-rank top 1000) |
| Memory | ≤ 16 GB RAM | Embeddings are 100K × 384 × 4B = 150 MB; rest is streaming |
| Compute | CPU only | No GPU; pure numpy + sentence-transformers CPU |
| Network | Off | Zero network calls during ranking; LLM (Step 2) and embeddings (offline) happen BEFORE the ranking step |
| Disk | ≤ 5 GB intermediate | Embeddings file is ~150 MB |

**Pre-computation** (allowed per Section 10.3: "pre-computation may exceed the 5-minute window, but the ranking step that produces the CSV must complete within it"):
- ~50 min for 100K candidates with `all-MiniLM-L6-v2` on CPU
- One-time cost; embeddings file is reusable across submissions

---

## Honeypot Detection (12 Checks)

Stage 3 disqualifier: **honeypot rate >10% in top 100 = disqualification**. Our detector flags:

1. ≥5 "expert" skills with 0 duration_months
2. Career history total > YoE + 5y
3. Overlapping roles (>6 months overlap)
4. Future-dated `last_active_date`
5. `signup_date` > `last_active_date` (impossible)
6. Education `end_year` < `start_year`
7. Skill duration > 2× total YoE (egregious overshoot)
8. Low completeness (<20%) + many expert skills (≥8)
9. YoE > 35 (implausibly high)
10. Career started before education ended (by >5 years)
11. Multiple "expert" skills with 0 endorsements AND 0 duration
12. Current role duration > total YoE

Flagged honeypots get score 0 and are forced to the bottom of the ranking.
The ranker prints a self-check warning if the honeypot rate in top 100 exceeds 10%.

---

## Disqualifier Enforcement

The JD explicitly lists disqualifiers. We enforce:

- **Consulting-only career** — entire career at TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini/Tech Mahindra/HCL/L&T/Mindtree/Mphasis/Persistent/Hexaware/Zensar/Cyient/Deloitte/PwC/EY/KPMG/McKinsey/BCG/Bain/IBM Consulting
- **Pure research background** — research scientist/postdoc titles without product-company experience
- **CV/speech/robotics primary** without NLP/IR exposure (and title matches)
- **Outside India without relocation willingness** (no visa sponsorship)
- **Title-chaser trajectory** — Senior/Staff/Principal hops with <2y average tenure
- **Long inactivity** — >1 year since last active (JD: "not actually available")
- **Very low response rate** — ≤5% recruiter response (JD: "not engageable")

---

## Offline Evaluation Framework

`scripts/evaluate.py` implements the exact metrics the challenge uses:

```bash
# Compute NDCG@10, NDCG@50, MAP, P@10, and composite (requires ground truth JSON)
python scripts/evaluate.py \
    --submission submission.csv \
    --ground-truth ground_truth.json

# Just check reasoning quality (Stage 4 manual review checks)
python scripts/evaluate.py --submission submission.csv --check-quality

# Just check honeypot rate (Stage 3 disqualifier)
python scripts/evaluate.py \
    --submission submission.csv \
    --honeypots honeypots.json
```

Even without the ground truth, you can verify score monotonicity, reasoning variation, and honeypot rate before submitting.

---

## File Structure

```
.
├── scripts/
│   ├── rank.py                    # PRIMARY SUBMISSION TOOL — hybrid ranker
│   ├── run_ranker.py              # Server-side wrapper (accepts --rubric from LLM)
│   ├── precompute_embeddings.py   # OFFLINE — generates embeddings.npz
│   ├── llm_rerank.py              # OFFLINE — optional Groq LLM re-ranker for top-N
│   ├── evaluate.py                # Offline evaluation (NDCG, MAP, P@10, honeypot rate)
│   └── ppt-build/                 # 9-slide pitch deck source
├── data/
│   ├── candidates.jsonl           # YOU PLACE YOUR FILE HERE
│   └── candidate_embeddings.npz   # generated by precompute_embeddings.py
├── upload/                        # Challenge bundle (validator, sample, JD, etc.)
├── src/
│   ├── lib/recruit/
│   │   ├── llm.ts                 # Groq Cloud client (gpt-oss-120b) for JD understanding
│   │   ├── candidates.ts          # Real-schema adapter + honeypot detector
│   │   ├── engine-types.ts        # Type-only module (client-safe)
│   │   ├── precomputed-specs.ts   # Pre-computed Redrob role rubric
│   │   ├── jds.ts                 # Bundled Redrob JD text
│   │   └── sample_candidates.json # 50-candidate bundled sample (for testing)
│   └── app/
│       ├── page.tsx               # 5-step UI: JD → LLM rubric → Upload → Rank → Download
│       └── api/
│           ├── parse-jd/          # POST: LLM extracts rubric (Groq gpt-oss-120b)
│           ├── run-ranker/        # POST: multipart file upload → Python subprocess
│           └── route.ts           # health check
├── Dockerfile                     # Stage 3 reproduction
├── requirements.txt               # Python dependencies
├── submission_metadata.yaml       # Portal metadata (fill in team info)
├── README.md                      # This file
└── .env                           # GROQ_API_KEY + GROQ_MODEL go here
```

---

## Stage 3 Reproduction (Docker)

```bash
docker build -t redrob-ranker .

# Pre-compute embeddings (one-time, offline)
docker run --rm -v $(pwd)/data:/data redrob-ranker \
    python scripts/precompute_embeddings.py \
    --candidates /data/candidates.jsonl.gz \
    --out /data/candidate_embeddings.npz

# Run the ranker (≤5 min, CPU-only, no network)
docker run --rm \
    -v $(pwd)/data:/data \
    -v $(pwd)/submission.csv:/out/submission.csv \
    redrob-ranker \
    python scripts/rank.py \
    --candidates /data/candidates.jsonl.gz \
    --embeddings /data/candidate_embeddings.npz \
    --out /out/submission.csv

# Validate
python upload/validate_submission.py submission.csv
```

---

## Genius-Level Design Choices

The small details that separate a top-10 submission from a top-1000 one:

1. **LLM for JD understanding, not for ranking** — the challenge forbids LLM during the 5-min ranking step, but LLM for pre-ranking JD understanding is allowed and dramatically improves rubric quality for custom JDs.

2. **Embedding text strategy** — Skills are only included if they have ≥12 months duration AND ≥3 endorsements. This defeats the keyword-stuffing trap at the embedding layer (the HR Manager with "RAG" in skills doesn't get credit for "RAG" if they've used it for 0 months with 0 endorsements). Career history descriptions are 2×-weighted because that's where real experience lives.

3. **Title penalty beats embedding similarity** — A non-ML title (HR Manager, Mechanical Engineer, Marketing Manager) gets a hard -25 penalty even if embedding sim is 0.7. Without this, the HR Manager with "RAG" / "Pinecone" / "LangChain" skills would outrank a real ML engineer with lower embedding sim.

4. **Honeypot short-circuit before LLM/scoring** — Honeypots are detected once, in O(n) before any expensive scoring. They're hard-zeroed and skip the entire re-ranker pipeline. This both saves compute and ensures they can't accidentally bubble up.

5. **Tie-break by candidate_id ascending** — The validator explicitly requires this. Many submissions fail Stage 1 because they tie-break by score (which the validator doesn't know about) instead of candidate_id.

6. **Score monotonicity enforcement** — After sorting, we walk the list and clamp any score that's higher than the previous one. Belt-and-suspenders against floating-point drift in the sort.

7. **Honeypot epsilon for non-honeypots with score 0** — Non-honeypots with raw score 0 get bumped to 0.0001 so they stay above honeypots (which get exactly 0.0000). Without this, the validator's tie-break rule could mix honeypots into the middle of the ranking.

8. **Reasoning is JD-connected and varies by candidate** — Each reasoning references the candidate's actual title, YoE, location, matched skill groups, and at least one behavioral signal. The opening text varies by score band (top/strong/consider/pass), avoiding the "templated reasoning" Stage 4 red flag.

9. **Multipart file upload + gzip decompression** — The web app handles the full 100K pool (52 MB gzipped) without OOM. Server decompresses and streams to the Python subprocess via temp file.

10. **Self-check honeypot rate** — After writing the CSV, the ranker prints a warning if the honeypot rate in top 100 exceeds 10%. This catches a regression before you submit.

11. **Per-request model override** — The UI dropdown lets you switch Groq models without restarting the dev server. `GROQ_MODEL` in `.env` is the default; the dropdown overrides per-request.

12. **Bundled Redrob JD shortcut** — For the bundled Redrob JD, a "Skip — use bundled rubric" button avoids the LLM call entirely (uses the precomputed rubric in `precomputed-specs.ts`). The app works even when Groq is rate-limited or unavailable.

---

## Contributing

This is a hackathon submission, but improvements are welcome. Areas to explore:

- **Better embedding model** — `BGE-large` or `E5-large` may improve semantic quality at the cost of speed
- **Learned re-ranker** — Train an XGBoost LambdaMART model on labeled data for the Stage 2 re-ranker
- **Cross-encoder re-ranking** — Use a cross-encoder (e.g. `ms-marco-MiniLM-L-12-v2`) on the top 100 for finer-grained relevance
- **Diversity in top-K** — Penalize candidates from the same company in the top 10 to avoid concentration
- **Better honeypot detection** — Add checks for impossible skill combinations, geographic impossibilities, etc.

### Development Setup

```bash
# Clone
git clone <your-repo-url>
cd talentlens

# Install Python deps
pip install -r requirements.txt

# Install Node deps
bun install

# Set up env
cp .env.example .env
# Edit .env to add your GROQ_API_KEY

# Run the dev server
bun run dev
```

---

## Deployment Guide (Vercel & Render)

TalentLens consists of a Next.js frontend and a Python-based ranking engine. Since the web app calls the Python script as a subprocess at ranking time, the hosting environment must have both Node.js and Python (with dependencies like PyTorch, NumPy, and SentenceTransformers) installed.

### Option 1: Render (Recommended - Dockerized)

Render supports Docker deployments natively, which guarantees that all Python dependencies and Node.js are configured correctly in a single container.

1. **Sign up/Login** to [Render](https://render.com).
2. Click **New +** and select **Web Service**.
3. Connect your GitHub repository: `https://github.com/Anurag-M1/TalentLens-RedrobAI`.
4. Configure the service settings:
   - **Name**: `talentlens`
   - **Environment**: `Docker`
5. Add your environment variables under **Advanced**:
   - `GROQ_API_KEY`: `your_groq_api_key`
   - `DATABASE_URL`: `file:./db/custom.db`
6. Click **Deploy Web Service**. Render will build the container using the provided `Dockerfile` and serve it automatically.

---

### Option 2: Vercel (Serverless Limitations)

While Vercel is excellent for hosting Next.js, standard Vercel serverless functions run in a Node.js-only environment and **do not support executing Python subprocesses** out of the box.

To host on Vercel:
1. You must host the Next.js frontend on Vercel.
2. Separate the Python ranking engine into a standalone FastAPI or Flask web service (hosted on Render, AWS, or GCP).
3. Update [route.ts](src/app/api/run-ranker/route.ts) to send a POST request to your standalone Python API instead of spawning a local subprocess.

---

## License

Built for the Redrob Intelligent Candidate Discovery & Ranking Challenge. MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with:** Next.js 16 · TypeScript · Python · sentence-transformers · Groq Cloud · Docker

</div>
