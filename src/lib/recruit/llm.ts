// Groq Cloud LLM client — used for JD understanding (Step 2) and optional offline re-ranking.
// The ranking step itself (Step 4) stays CPU-only — challenge Section 3 compliant.
//
// CONFIGURATION
// -------------
// Required:
//   GROQ_API_KEY   — your Groq API key (get one at https://console.groq.com/keys)
//
// Optional:
//   GROQ_MODEL     — model name (defaults to "openai/gpt-oss-120b")
//                    Can be overridden per-request via the /api/parse-jd ?model= query param
//                    or the model field in the POST body.
//
// POPULAR GROQ MODELS (as of 2026)
// --------------------------------
//   openai/gpt-oss-120b       — default, OpenAI GPT-OSS 120B (best quality)
//   openai/gpt-oss-20b        — faster, smaller variant
//   llama-3.3-70b-versatile   — Meta Llama 3.3 70B (balanced)
//   llama-3.1-8b-instant      — Meta Llama 3.1 8B (fastest, cheapest)
//   mixtral-8x7b-32768        — Mistral Mixtral 8x7B (32K context)
//   gemma2-9b-it              — Google Gemma 2 9B
//
// All models are accessed via the same Groq OpenAI-compatible API.

const GROQ_API_URL = 'https://api.groq.com/openai/v1/chat/completions';
const DEFAULT_GROQ_MODEL = 'openai/gpt-oss-120b';

// Models are read per-request (not cached at module load) so the UI dropdown
// can switch models without restarting the dev server.
function getGroqApiKey(): string {
  return process.env.GROQ_API_KEY || '';
}

function getGroqModel(requestedModel?: string): string {
  // Priority: per-request override > env var > default
  return requestedModel || process.env.GROQ_MODEL || DEFAULT_GROQ_MODEL;
}

export const RECOMMENDED_GROQ_MODELS = [
  { id: 'openai/gpt-oss-120b', label: 'GPT-OSS 120B (default, best quality)', context: '128K', speed: 'medium' },
  { id: 'openai/gpt-oss-20b', label: 'GPT-OSS 20B (faster, smaller)', context: '128K', speed: 'fast' },
  { id: 'llama-3.3-70b-versatile', label: 'Llama 3.3 70B (balanced)', context: '128K', speed: 'medium' },
  { id: 'llama-3.1-8b-instant', label: 'Llama 3.1 8B (fastest, cheapest)', context: '128K', speed: 'fast' },
  { id: 'mixtral-8x7b-32768', label: 'Mixtral 8x7B (32K context)', context: '32K', speed: 'medium' },
  { id: 'gemma2-9b-it', label: 'Gemma 2 9B (Google)', context: '8K', speed: 'fast' },
] as const;

export interface LlmRoleSpec {
  roleTitle: string;
  seniority: 'junior' | 'mid' | 'senior' | 'staff' | 'principal';
  summary: string;
  responsibilities: string[];
  mustHaveSkills: { name: string; variants: string[]; why: string }[];
  niceToHaveSkills: string[];
  behavioralTraits: { trait: string; why: string }[];
  disqualifiers: string[];
  evaluationRubric: string;
}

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
  opts: { temperature?: number; maxTokens?: number; model?: string } = {}
): Promise<{ completion: GroqCompletion; model: string }> {
  const apiKey = getGroqApiKey();
  if (!apiKey) {
    throw new Error(
      'GROQ_API_KEY environment variable is not set. Get one at https://console.groq.com/keys'
    );
  }
  const model = getGroqModel(opts.model);

  const payload = {
    model,
    messages,
    temperature: opts.temperature ?? 0.2,
    max_tokens: opts.maxTokens ?? 2500,
    response_format: { type: 'json_object' },
  };

  const res = await fetch(GROQ_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Groq API ${res.status} (model: ${model}): ${text.slice(0, 400)}`);
  }

  const completion = (await res.json()) as GroqCompletion;
  return { completion, model };
}

function parseJsonLoose<T>(raw: unknown): T {
  let s: string;
  if (typeof raw === 'string') {
    s = raw;
  } else if (raw && typeof raw === 'object') {
    const obj = raw as Record<string, unknown>;
    if (typeof obj.content === 'string') {
      s = obj.content;
    } else if (obj.choices && Array.isArray(obj.choices)) {
      const msg = (obj.choices[0] as { message?: { content?: unknown } })?.message;
      return parseJsonLoose<T>(msg ?? '');
    } else {
      s = JSON.stringify(raw);
    }
  } else {
    s = String(raw ?? '');
  }

  s = s.trim();
  if (!s) throw new Error('Empty response from LLM');
  if (s.startsWith('```')) {
    s = s.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  }
  const start = s.indexOf('{');
  const end = s.lastIndexOf('}');
  if (start === -1 || end === -1) {
    throw new Error('No JSON object found in LLM response');
  }
  return JSON.parse(s.slice(start, end + 1)) as T;
}

const JD_SYSTEM_PROMPT = `You are a senior technical recruiter turned role-spec author.
Given a job description, you produce a precise, structured rubric that a downstream
ranking system can use. You do NOT just extract keywords — you identify:
  - the actual responsibilities (what the person will do day to day)
  - must-have skills, each with acceptable VARIANT forms (e.g. "embeddings & retrieval"
    variants: ["sentence-transformers", "BGE", "E5", "drift", "index refresh",
    "contrastive learning", "dual-encoder"]) — these capture people who
    have the underlying skill without the exact label
  - behavioral traits the role rewards
  - disqualifiers (explicit deal-breakers from the JD)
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
  "disqualifiers": string[] (1-6),
  "evaluationRubric": string (1 paragraph: how to weigh the above when ranking)
}

Return ONLY the JSON object.`;

export async function parseJobDescription(
  jd: string,
  opts: { model?: string } = {}
): Promise<{ rubric: LlmRoleSpec; model: string }> {
  const { completion, model } = await callGroq(
    [
      { role: 'system', content: JD_SYSTEM_PROMPT },
      { role: 'user', content: JD_USER_TEMPLATE(jd) },
    ],
    { temperature: 0.2, maxTokens: 2500, model: opts.model }
  );
  const rubric = parseJsonLoose<LlmRoleSpec>(completion);
  return { rubric, model };
}

export function isLlmConfigured(): boolean {
  return !!getGroqApiKey();
}

export function getConfiguredModel(): string {
  return getGroqModel();
}
