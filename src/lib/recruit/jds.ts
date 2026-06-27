// The actual Redrob challenge job description — used as the default sample JD.
// Also exported: a short "challenge overview" summary for the UI.

export const REDROB_JD = `Company: Redrob AI (Series A AI-native talent intelligence platform)

Location: Pune/Noida, India (Hybrid — flexible cadence) | Open to relocation candidates from Tier-1 Indian cities

Employment Type: Full-time

Experience Required: 5-9 years

Let's be honest about this role

We're going to write this JD differently from most. We're a Series A company that just raised our round and we're building a new AI Engineering org from scratch. This is the kind of role where the JD changes every six months because the company changes every six months. So instead of pretending we have a fixed checklist, we're going to tell you what we actually need and what we've gotten wrong before.

If you've spent your career at Google or Meta and you want a well-scoped role with a defined ladder, this isn't it.

If you've spent your career bouncing between early-stage startups and you want to "just code" without having to think about product or recruiter workflows or eval frameworks, this also isn't it.

We need someone who is simultaneously comfortable with two things that sound contradictory:

1. Deep technical depth in modern ML systems — embeddings, retrieval, ranking, LLMs, fine-tuning.

2. Scrappy product-engineering attitude — willing to ship a working ranker in a week even if the underlying ML is "obviously suboptimal," because we need to learn from real users before we know what to actually optimize for.

What you'd actually be doing

The high-level mandate: own the intelligence layer of Redrob's product. That means the ranking, retrieval, and matching systems that decide what recruiters see when they search for candidates and what candidates see when they search for roles.

In practical terms, your first 90 days will probably look like:

- Weeks 1-3: Audit what we currently have (it's mostly BM25 + rule-based scoring, working but not great). Identify the 3-4 highest-leverage things to fix.

- Weeks 4-8: Ship a v2 ranking system that demonstrably improves recruiter-engagement metrics. This will involve embeddings, hybrid retrieval, and probably some LLM-based re-ranking, but the architecture is your call.

- Weeks 9-12: Set up the evaluation infrastructure — offline benchmarks, online A/B testing, recruiter-feedback loops — so we can keep improving without flying blind.

Beyond that, you'll be driving the long-term architecture of how we do candidate-JD matching at scale, mentoring the next round of hires (we're growing the team from 4 to 12 engineers in the next year), and working closely with our recruiter-experience PM on what to build.

What we mean by "5-9 years"

This is a range, not a requirement. Some people hit "senior engineer" judgment at 4 years; some never hit it after 15. We've used 5-9 because it's roughly where people we've hired into this kind of role have landed, but we'll seriously consider candidates outside the band if other signals are strong.

That said, here are the disqualifiers we actually apply:

- If you've spent your career in pure research environments (academic labs, research-only roles) without any production deployment — we will not move forward. We are explicit about this.

- If your "AI experience" consists primarily of recent (under 12 months) projects using LangChain to call OpenAI — we will probably not move forward, unless you can demonstrate substantial pre-LLM-era ML production experience. We're looking for people who understood retrieval and ranking before it became fashionable.

- If you are a senior engineer who hasn't written production code in the last 18 months because you've moved into "architecture" or "tech lead" roles — we will probably not move forward. This role writes code.

The skills inventory (please read carefully)

Things you absolutely need

- Production experience with embeddings-based retrieval systems (sentence-transformers, OpenAI embeddings, BGE, E5, or similar) deployed to real users. We don't care which model — we care that you've handled embedding drift, index refresh, retrieval-quality regression in production.

- Production experience with vector databases or hybrid search infrastructure — Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS, or something similar.

- Strong Python. Yes really, we care about code quality.

- Hands-on experience designing evaluation frameworks for ranking systems — NDCG, MRR, MAP, offline-to-online correlation, A/B test interpretation.

Things we'd like you to have but won't reject you for

- LLM fine-tuning experience (LoRA, QLoRA, PEFT)
- Experience with learning-to-rank models (XGBoost-based or neural)
- Prior exposure to HR-tech, recruiting tech, or marketplace products
- Background in distributed systems or large-scale inference optimization
- Open-source contributions in the AI/ML space

Things we explicitly do NOT want

- Title-chasers. If your career trajectory shows you optimizing for "Senior" → "Staff" → "Principal" titles by switching companies every 1.5 years, we're not a fit. We need someone who plans to be here for 3+ years.

- Framework enthusiasts. If your GitHub is full of LangChain tutorials and your blog posts are "How I used [framework] to build [demo]" — that's fine but it's not what we need. We need people who think about systems, not frameworks.

- People who have only worked at consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini, etc.) in their entire career. If you're currently at one of these companies but have prior product-company experience, that's fine.

- People whose primary expertise is computer vision, speech, or robotics without significant NLP/IR exposure.

- People whose work has been entirely on closed-source proprietary systems for 5+ years without external validation (papers, talks, open-source).

On location, comp, and logistics

- Location: Pune/Noida-preferred but flexible. Candidates in Hyderabad, Pune, Mumbai, Delhi NCR welcome to apply. Outside India: case-by-case, but we don't sponsor work visas.

- Notice period: We'd love sub-30-day notice. We can buy out up to 30 days. 30+ day notice candidates are still in scope but the bar gets higher.

The vibe check

We work async-first and write a lot. If you find writing painful, you'll find this role painful.

We disagree openly and decide quickly. If you find that style abrasive, you'll find this role abrasive.

We move fast and break things, with the caveat that "things" are usually our internal assumptions, not user-facing systems.

How to read between the lines

The "ideal candidate" we're imagining is roughly:

- 6-8 years total experience, of which 4-5 are in applied ML/AI roles at product companies (not pure services).

- Has shipped at least one end-to-end ranking, search, or recommendation system to real users at meaningful scale.

- Has strong opinions about retrieval (hybrid vs dense), evaluation (offline vs online), and LLM integration (when to fine-tune vs prompt) — and can defend them with reference to systems they actually built.

- Located in or willing to relocate to Noida or Pune.

- Active on Redrob platform (or has clear signal of being in the job market) so we can actually talk to them.

Final note for the participants of the Redrob hackathon

The "right answer" to this JD is not "find candidates whose skills section contains the most AI keywords." That's a trap we've explicitly built into the dataset.

The right answer involves reasoning about the gap between what the JD says and what the JD means. A Tier 5 candidate may not use the words "RAG" or "Pinecone" in their profile, but if their career history shows they built a recommendation system at a product company, they're a fit. A candidate who has all the AI keywords listed as skills but whose title is "Marketing Manager" is not a fit, no matter how perfect their skill list looks.

Your ranking system should also weigh behavioral signals — a perfect-on-paper candidate who hasn't logged in for 6 months and has a 5% recruiter response rate is, for hiring purposes, not actually available. Down-weight them appropriately.`;

export const REDROB_JD_SHORT_SUMMARY = `Senior ML Engineer at Redrob AI (Pune/Noida). Own the ranking, retrieval, and matching systems. Must have PRODUCTION embeddings/retrieval/ranking experience (not pure research, not recent LangChain-only). The dataset contains keyword-stuffers (HR managers with "RAG" in skills) and honeypots — your ranker must read past keywords.`;

// Alternative test JDs (smaller, for quick semantic-understanding demos)
export const ALT_JDS: { label: string; jd: string }[] = [
  {
    label: 'Senior Frontend Engineer (React/TypeScript)',
    jd: `Senior Frontend Engineer

We're building a real-time collaborative product and need a senior frontend engineer to own the React/TypeScript codebase.

What you'll do:
- Own the React + TypeScript frontend end-to-end
- Build real-time collaborative features (WebSockets, CRDTs)
- Drive performance budgets — every interaction targets 16ms
- Partner with design on a design system

What we're looking for:
- 5+ years building production React apps
- Deep TypeScript fluency
- Performance engineering (you've shipped to real users with strict perf budgets)
- Experience with realtime/WebSocket sync is a strong plus

NOT looking for: people whose entire frontend experience is WordPress or jQuery.`,
  },
  {
    label: 'Site Reliability Engineer (Kubernetes)',
    jd: `Site Reliability Engineer

Own the reliability of our global Kubernetes platform. You'll design multi-region failover, autoscaling, and on-call processes.

What you'll do:
- Own multi-region failover automation (target <90s RTO)
- Build the admission webhook / cost-quota system
- Drive postmortems and chaos engineering practice

What we're looking for:
- 5+ years in SRE or platform engineering
- Deep Kubernetes (operators, admission webhooks, CRDs)
- Strong Go programming
- Track record of reducing toil via automation

NOT looking for: people who have only run k8s via managed control planes without touching the API server.`,
  },
];
