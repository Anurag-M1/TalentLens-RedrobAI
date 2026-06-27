// LLM-powered ranking engine — uses the real Redrob candidate schema.
//
// Strategy:
//   1) JD Understanding — LLM extracts a structured "RoleSpec" from the job description.
//      A pre-computed spec for the bundled Redrob JD is included as a fallback so the
//      app works even when the LLM is rate-limited.
//   2) Candidate Screening — for each candidate, LLM produces a structured assessment:
//      fit score 0-100, evidence-backed reasoning, signal highlights, gaps, honeypot flag.
//      We pass the recruiter-friendly candidate summary (career + skills + behavioral
//      signals + honeypot flags) — NOT raw keywords.
//   3) Final ranking — sort by fit score; surface hidden gems and honeypot warnings.
//
// LLM PROVIDER
// ------------
// Uses Groq Cloud (https://api.groq.com/openai/v1) with model `gpt-oss-120b`
// (OpenAI's GPT-OSS 120B hosted on Groq). Configure via env:
//   GROQ_API_KEY  — required, your Groq API key (https://console.groq.com/keys)
//   GROQ_MODEL    — optional, defaults to "openai/gpt-oss-120b"

import type { Candidate } from './candidates';
import type { RoleSpec, CandidateAssessment, RankingResult } from './engine-types';

// Re-export types so existing imports from '@/lib/recruit/engine' keep working
export type { RoleSpec, CandidateAssessment, RankingResult } from './engine-types';
// Re-export the pre-computed Redrob role spec for the API route
export { REDROB_ROLE_SPEC } from './precomputed-specs';

// Pre-computed Redrob role spec is now in ./precomputed-specs.ts (no SDK import — safe for client components)

// ---------- Groq Cloud client ----------

const GROQ_API_URL = 'https://api.groq.com/openai/v1/chat/completions';
const GROQ_MODEL = process.env.GROQ_MODEL || 'openai/gpt-oss-120b';
const GROQ_API_KEY = process.env.GROQ_API_KEY || '';
const GROQ_MAX_TOKENS = 1200;
const GROQ_TEMPERATURE = 0.3;

interface GroqMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

interface GroqCompletion {
  choices: Array<{ message: { content: string }; finish_reason: string }>;
  usage?: { total_tokens: number };
}

async function callGroq(
  messages: GroqMessage[],
  opts: { temperature?: number; maxTokens?: number } = {}
): Promise<GroqCompletion> {
  if (!GROQ_API_KEY) {
    throw new Error(
      'GROQ_API_KEY environment variable is not set. Get one at https://console.groq.com/keys'
    );
  }

  const payload = {
    model: GROQ_MODEL,
    messages,
    temperature: opts.temperature ?? GROQ_TEMPERATURE,
    max_tokens: opts.maxTokens ?? GROQ_MAX_TOKENS,
    response_format: { type: 'json_object' },
  };

  const res = await fetch(GROQ_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${GROQ_API_KEY}`,
    },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Groq API ${res.status}: ${text.slice(0, 300)}`);
  }

  return (await res.json()) as GroqCompletion;
}

// ---------- JD Understanding ----------

const JD_SYSTEM_PROMPT = `You are a senior technical recruiter turned role-spec author.
Given a job description, you produce a precise, structured rubric that a downstream
ranking system can use. You do NOT just extract keywords — you identify:
  - the actual responsibilities (what the person will do day to day)
  - must-have skills, each with acceptable VARIANT forms (e.g. "distributed systems"
    variants: ["event-driven architecture", "Kafka", "multi-region replication",
    "consensus protocols", "sharding", "CAP tradeoffs"]) — these capture people who
    have the underlying skill without the exact label
  - behavioral traits the role rewards
  - disqualifiers
  - an evaluation rubric in plain English

You think like a recruiter who has been burned by keyword filters — you write variants
that include adjacent technologies, equivalent experience, and rewordings a thoughtful
engineer would use.

Respond with valid JSON only, no prose, no markdown fences.`;

const JD_USER_TEMPLATE = (jd: string) => `Job Description:
"""
${jd}
"""

Produce the RoleSpec JSON with this exact schema:
{
  "roleTitle": string,
  "seniority": "junior" | "mid" | "senior" | "staff" | "principal",
  "summary": string (1-2 sentences capturing the essence of the role),
  "responsibilities": string[] (3-6 concrete day-to-day responsibilities),
  "mustHaveSkills": [{ "name": string, "variants": string[], "why": string }][] (3-5 skills),
  "niceToHaveSkills": string[] (3-8),
  "behavioralTraits": [{ "trait": string, "why": string }][] (3-5),
  "disqualifiers": string[] (1-4),
  "evaluationRubric": string (1 paragraph: how to weigh the above when ranking)
}

Return ONLY the JSON object.`;

export async function parseJobDescription(jd: string): Promise<RoleSpec> {
  const completion = await callWithRetry(() =>
    callGroq(
      [
        { role: 'system', content: JD_SYSTEM_PROMPT },
        { role: 'user', content: JD_USER_TEMPLATE(jd) },
      ],
      { temperature: 0.2 }
    )
  );
  return parseJsonLoose<RoleSpec>(completion);
}

// ---------- Candidate Assessment ----------

const ASSESS_SYSTEM_PROMPT = `You are a meticulous senior recruiter assessing a candidate against a role rubric.

Your job: produce an honest, evidence-backed assessment. You do NOT match keywords — you
match underlying capability. If a candidate has "RAG" / "Pinecone" / "LangChain" in their
skills section but their title is "HR Manager" or "Mechanical Engineer", that is a keyword-
stuffing trap and you MUST call it out. If a candidate's title doesn't match the role but
their career history shows real shipped systems, recognize that.

You think in terms of:
  - FIT (0-100): how well the candidate meets the actual responsibilities, not just labels
  - TIER: "top" (85+), "strong" (70-84), "consider" (55-69), "pass" (<55)
  - HIDDEN GEM: true if the candidate has strong signals but is likely overlooked
    (e.g. non-FAANG pedigree, niche title, geographic bias, sparse keyword profile)
  - HONEYPOT FLAG: true if any honeypot_flags are present — these candidates must be
    ranked at the bottom regardless of any other positive signals
  - STRENGTHS: concrete evidence with specifics from the candidate's actual profile
  - GAPS: what's missing vs the rubric
  - SIGNAL HIGHLIGHTS: behavioral / Redrob platform signals (response rate, inactivity,
    notice period, etc.) that suggest above-resume quality
  - SEMANTIC MATCHES: cases where the candidate has equivalent-but-different experience

Be specific. Cite actual achievements, employers, or signal values from the candidate's
profile. AVOID generic praise. NEVER invent skills, employers, or experiences not in the
candidate's profile — that is hallucination and a Stage-4 review red flag.

The recommendation field MUST be 1-2 sentences suitable for a CSV submission's reasoning
column: it must reference specific facts from the profile (years, current title, named
skills, signal values) and connect them to specific JD requirements, and acknowledge
honest concerns where they exist.

Respond with valid JSON only, no prose, no markdown fences.`;

const ASSESS_USER_TEMPLATE = (roleSpec: RoleSpec, candidate: Candidate) => `ROLE RUBRIC:
${JSON.stringify(roleSpec, null, 2)}

CANDIDATE:
ID: ${candidate.id}
Name: ${candidate.name}
Headline: ${candidate.headline}
Location: ${candidate.location}, ${candidate.country}
Years of Experience: ${candidate.yearsOfExperience.toFixed(1)}
Current Title: ${candidate.currentTitle}
Current Company: ${candidate.currentCompany} (${candidate.currentCompanySize}, ${candidate.currentIndustry})

PROFESSIONAL SUMMARY:
${candidate.summary}

CAREER HISTORY:
${candidate.roles
  .map(
    (r) =>
      `- ${r.title} @ ${r.company} (${r.startYear}-${r.endYear ?? 'present'}, ${r.durationYears}y, ${r.industry}, ${r.companySize})${r.isCurrent ? ' [CURRENT]' : ''}\n  ${r.summary}`
  )
  .join('\n')}

SKILLS (with self-rated proficiency L1-L5, endorsements, duration months):
${candidate.skills.map((s) => `- ${s.name} (L${s.level}, ${s.endorsements} endorsements, ${s.durationMonths ?? 0}m used)`).join('\n')}

EDUCATION:
${candidate.education.map((e) => `- ${e.degree} in ${e.field}, ${e.institution} (${e.startYear}-${e.endYear})${e.tier ? ` [${e.tier}]` : ''}${e.grade ? ` grade: ${e.grade}` : ''}`).join('\n')}

CERTIFICATIONS:
${candidate.certifications.length > 0 ? candidate.certifications.map((c) => `- ${c.name} (${c.issuer}, ${c.year})`).join('\n') : '- (none)'}

LANGUAGES:
${candidate.languages.map((l) => `- ${l.language} (${l.proficiency})`).join('\n')}

REDBROB BEHAVIORAL SIGNALS (key ones; full set available):
- Profile completeness: ${candidate.signals.profile_completeness_score.toFixed(0)}%
- Last active: ${candidate.signals.last_active_date} (${Math.round((Date.now() - new Date(candidate.signals.last_active_date).getTime()) / 86400000)} days ago)
- Open to work: ${candidate.signals.open_to_work_flag}
- Recruiter response rate: ${(candidate.signals.recruiter_response_rate * 100).toFixed(0)}%
- Avg response time: ${candidate.signals.avg_response_time_hours.toFixed(1)}h
- Profile views (30d): ${candidate.signals.profile_views_received_30d}
- Saved by recruiters (30d): ${candidate.signals.saved_by_recruiters_30d}
- Notice period: ${candidate.signals.notice_period_days}d
- Expected salary: ${candidate.signals.expected_salary_range_inr_lpa.min}-${candidate.signals.expected_salary_range_inr_lpa.max} LPA
- Work mode: ${candidate.signals.preferred_work_mode}
- Willing to relocate: ${candidate.signals.willing_to_relocate}
- GitHub activity: ${candidate.signals.github_activity_score === -1 ? 'no GitHub linked' : candidate.signals.github_activity_score.toFixed(1) + '/100'}
- Interview completion rate: ${(candidate.signals.interview_completion_rate * 100).toFixed(0)}%
- Offer acceptance rate: ${candidate.signals.offer_acceptance_rate === -1 ? 'no offer history' : (candidate.signals.offer_acceptance_rate * 100).toFixed(0) + '%'}
- Skill assessments: ${Object.keys(candidate.signals.skill_assessment_scores).length > 0 ? Object.entries(candidate.signals.skill_assessment_scores).map(([k, v]) => `${k}=${v.toFixed(0)}`).join(', ') : '(none)'}
- Verified: email=${candidate.signals.verified_email}, phone=${candidate.signals.verified_phone}, linkedin=${candidate.signals.linkedin_connected}

DERIVED BEHAVIORAL SIGNALS (already computed for you):
${candidate.behavioralSignals.length > 0 ? candidate.behavioralSignals.map((s) => `- [${s.weight.toFixed(1)}] ${s.label}: ${s.evidence}`).join('\n') : '- (none derived)'}

HONEYPOT FLAGS (impossible profile combinations detected — if present, candidate MUST be ranked at the bottom):
${candidate.honeypotFlags.length > 0 ? candidate.honeypotFlags.map((f) => `- ⚠ ${f.label}: ${f.evidence}`).join('\n') : '- (none detected)'}

RECRUITER NOTE (summary of what an attentive recruiter would notice):
${candidate.recruiterNote}

Produce the assessment JSON with this exact schema:
{
  "fitScore": number (0-100),
  "tier": "top" | "strong" | "consider" | "pass",
  "hiddenGem": boolean,
  "honeypotFlag": boolean (true if any honeypot flags were detected above),
  "recommendation": string (1-2 sentences for the CSV reasoning column — specific, factual, JD-connected),
  "strengths": string[] (3-5 specific, evidence-cited),
  "gaps": string[] (1-4 specific),
  "signalHighlights": string[] (1-4 specific behavioral/platform signals),
  "semanticMatches": string[] (1-3 cases of equivalent-but-different experience; empty array if none)
}

Return ONLY the JSON object.`;

export async function assessCandidate(
  roleSpec: RoleSpec,
  candidate: Candidate
): Promise<CandidateAssessment> {
  // If honeypot flags exist, short-circuit — no need for an LLM call.
  // We rank these at the very bottom with a score of 0.
  if (candidate.honeypotFlags.length > 0) {
    return {
      candidateId: candidate.id,
      fitScore: 0,
      tier: 'pass',
      hiddenGem: false,
      honeypotFlag: true,
      recommendation: `Honeypot flagged: ${candidate.honeypotFlags[0].label}. Excluded from serious consideration.`,
      strengths: [],
      gaps: candidate.honeypotFlags.map((f) => f.label),
      signalHighlights: [],
      semanticMatches: [],
    };
  }

  const completion = await callWithRetry(() =>
    callGroq(
      [
        { role: 'system', content: ASSESS_SYSTEM_PROMPT },
        { role: 'user', content: ASSESS_USER_TEMPLATE(roleSpec, candidate) },
      ],
      { temperature: 0.3 }
    )
  );
  const parsed = parseJsonLoose<Omit<CandidateAssessment, 'candidateId'>>(completion);
  // Force honeypot flag to false (we already short-circuited if there were flags)
  return {
    candidateId: candidate.id,
    ...parsed,
    honeypotFlag: false,
  } as CandidateAssessment;
}

// ---------- Reasoning Summary ----------

export async function summarizeRanking(
  roleSpec: RoleSpec,
  ranked: CandidateAssessment[]
): Promise<string> {
  const top5 = ranked.slice(0, 5);
  const completion = await callWithRetry(() =>
    callGroq(
      [
        {
          role: 'system',
          content:
            'You are a senior recruiter summarizing a shortlist for a hiring manager. Be specific and honest. 1 paragraph, ~120 words.',
        },
        {
          role: 'user',
          content: `Role: ${roleSpec.roleTitle} (${roleSpec.seniority})
Top 5 candidates with their fit scores and key strengths:
${top5
  .map(
    (a, i) =>
      `${i + 1}. [score ${a.fitScore}, tier ${a.tier}${a.hiddenGem ? ', hidden gem' : ''}${a.honeypotFlag ? ', honeypot' : ''}] — ${a.recommendation}`
  )
  .join('\n')}

Write a single paragraph summarizing this shortlist for the hiring manager. Highlight what
makes the top candidates strong, what the trade-offs are, and which hidden gems deserve
a second look. Do NOT use bullet points.`,
        },
      ],
      { temperature: 0.4, maxTokens: 800 }
    )
  );
  const msg = completion?.choices?.[0]?.message;
  return msg?.content?.trim() ?? '';
}

// ---------- Helpers ----------

function parseJsonLoose<T>(raw: unknown): T {
  // Coerce to string — the SDK may return an object with content nested in different ways.
  let s: string;
  if (typeof raw === 'string') {
    s = raw;
  } else if (raw && typeof raw === 'object') {
    const obj = raw as Record<string, unknown>;
    if (typeof obj.content === 'string') {
      s = obj.content;
    } else if (Array.isArray(obj.content)) {
      s = obj.content
        .map((p: unknown) => (typeof p === 'string' ? p : (p as { text?: string })?.text ?? ''))
        .join('');
    } else if (obj.choices && Array.isArray(obj.choices)) {
      const msg = (obj.choices[0] as { message?: { content?: unknown } })?.message;
      return parseJsonLoose<T>(msg ?? '');
    } else if (typeof obj.response === 'string') {
      s = obj.response;
    } else {
      s = JSON.stringify(raw);
    }
  } else {
    s = String(raw ?? '');
  }

  s = s.trim();
  if (!s) {
    throw new Error('Empty response from LLM');
  }
  // Strip markdown fences if present
  if (s.startsWith('```')) {
    s = s.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  }
  // Find the first { and last }
  const start = s.indexOf('{');
  const end = s.lastIndexOf('}');
  if (start === -1 || end === -1) {
    throw new Error('No JSON object found in LLM response');
  }
  const jsonStr = s.slice(start, end + 1);
  return JSON.parse(jsonStr) as T;
}

// Retry with exponential backoff — handles 429 (rate limit) and transient 5xx.
async function callWithRetry<T>(
  fn: () => Promise<T>,
  opts: { maxAttempts?: number; baseDelayMs?: number } = {}
): Promise<T> {
  const maxAttempts = opts.maxAttempts ?? 5;
  const baseDelayMs = opts.baseDelayMs ?? 2000;
  let lastErr: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isRateLimit = msg.includes('429') || msg.toLowerCase().includes('rate limit');
      const isTransient = msg.includes('5') && /\b5\d\d\b/.test(msg);
      const retryable = isRateLimit || isTransient;
      if (!retryable || attempt === maxAttempts) {
        throw err;
      }
      const delay = baseDelayMs * Math.pow(2, attempt - 1) + Math.random() * 600;
      console.warn(`[engine] call failed (attempt ${attempt}/${maxAttempts}), retrying in ${Math.round(delay)}ms: ${msg}`);
      await new Promise((r) => setTimeout(r, delay));
    }
  }
  throw lastErr;
}
