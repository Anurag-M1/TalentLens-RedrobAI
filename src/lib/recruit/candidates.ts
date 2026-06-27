// Real candidate data — loaded from sample_candidates.json (the actual Redrob challenge data).
// Adapter converts the JSONL candidate schema to the internal Candidate type used by the engine.

import sampleData from './sample_candidates.json';

// ---------- Source types (from candidate_schema.json) ----------

export interface RawSkill {
  name: string;
  proficiency: 'beginner' | 'intermediate' | 'advanced' | 'expert';
  endorsements: number;
  duration_months?: number;
}

export interface RawCareerEntry {
  company: string;
  title: string;
  start_date: string;
  end_date: string | null;
  duration_months: number;
  is_current: boolean;
  industry: string;
  company_size: string;
  description: string;
}

export interface RawEducationEntry {
  institution: string;
  degree: string;
  field_of_study: string;
  start_year: number;
  end_year: number;
  grade?: string | null;
  tier?: 'tier_1' | 'tier_2' | 'tier_3' | 'tier_4' | 'unknown';
}

export interface RawRedrobSignals {
  profile_completeness_score: number;
  signup_date: string;
  last_active_date: string;
  open_to_work_flag: boolean;
  profile_views_received_30d: number;
  applications_submitted_30d: number;
  recruiter_response_rate: number;
  avg_response_time_hours: number;
  skill_assessment_scores: Record<string, number>;
  connection_count: number;
  endorsements_received: number;
  notice_period_days: number;
  expected_salary_range_inr_lpa: { min: number; max: number };
  preferred_work_mode: 'remote' | 'hybrid' | 'onsite' | 'flexible';
  willing_to_relocate: boolean;
  github_activity_score: number;
  search_appearance_30d: number;
  saved_by_recruiters_30d: number;
  interview_completion_rate: number;
  offer_acceptance_rate: number;
  verified_email: boolean;
  verified_phone: boolean;
  linkedin_connected: boolean;
}

export interface RawCandidate {
  candidate_id: string;
  profile: {
    anonymized_name: string;
    headline: string;
    summary: string;
    location: string;
    country: string;
    years_of_experience: number;
    current_title: string;
    current_company: string;
    current_company_size: string;
    current_industry: string;
  };
  career_history: RawCareerEntry[];
  education: RawEducationEntry[];
  skills: RawSkill[];
  certifications?: { name: string; issuer: string; year: number }[];
  languages?: { language: string; proficiency: string }[];
  redrob_signals: RawRedrobSignals;
}

// ---------- Internal types (what the engine consumes) ----------

export interface Role {
  title: string;
  company: string;
  startYear: number;
  endYear: number | null;
  durationYears: number;
  isCurrent: boolean;
  industry: string;
  companySize: string;
  summary: string;
  achievements: string[];
}

export interface Candidate {
  id: string; // CAND_XXXXXXX
  name: string;
  headline: string;
  summary: string;
  location: string;
  country: string;
  yearsOfExperience: number;
  currentTitle: string;
  currentCompany: string;
  currentCompanySize: string;
  currentIndustry: string;
  roles: Role[];
  skills: { name: string; level: 1 | 2 | 3 | 4 | 5; endorsements: number; durationMonths?: number }[];
  education: {
    institution: string;
    degree: string;
    field: string;
    startYear: number;
    endYear: number;
    grade?: string | null;
    tier?: string;
  }[];
  certifications: { name: string; issuer: string; year: number }[];
  languages: { language: string; proficiency: string }[];
  signals: RawRedrobSignals; // raw 23 signals, kept intact for the detail view
  behavioralSignals: { label: string; evidence: string; weight: number }[];
  honeypotFlags: { label: string; evidence: string }[]; // detected anomalies
  rawText: string; // for fallback keyword search
  recruiterNote: string; // engine-readable hint to the LLM about notable signals
}

const PROFICIENCY_TO_LEVEL: Record<RawSkill['proficiency'], 1 | 2 | 3 | 4 | 5> = {
  beginner: 1,
  intermediate: 2,
  advanced: 4,
  expert: 5,
};

// Convert ISO date "2024-03-08" to year number
function yearOf(dateStr: string): number {
  return parseInt(dateStr.slice(0, 4), 10) || 0;
}

// Compute months between two dates
function monthsBetween(start: string, end: string | null): number {
  const s = new Date(start);
  const e = end ? new Date(end) : new Date();
  return (e.getFullYear() - s.getFullYear()) * 12 + (e.getMonth() - s.getMonth());
}

// Detect honeypots — impossible profile combinations
function detectHoneypots(raw: RawCandidate): { label: string; evidence: string }[] {
  const flags: { label: string; evidence: string }[] = [];
  const now = new Date();

  // 1. Tenure > company age? We don't know company ages, but we can check for absurd tenure (>15y at one company that is described as a "startup" or in a "new" industry like AI)
  //    Hard to detect without external data — skip this one.

  // 2. "Expert" proficiency in many skills with 0 duration_months
  const expertSkills = raw.skills.filter((s) => s.proficiency === 'expert');
  const expertWithZeroDuration = expertSkills.filter((s) => (s.duration_months ?? 0) === 0);
  if (expertWithZeroDuration.length >= 5) {
    flags.push({
      label: 'Too many "expert" skills with 0 months usage',
      evidence: `${expertWithZeroDuration.length} skills marked "expert" have 0 duration_months — suspicious self-rating inflation.`,
    });
  }

  // 3. Total career history duration > years_of_experience + 3 (significant mismatch)
  const totalCareerMonths = raw.career_history.reduce((sum, r) => sum + r.duration_months, 0);
  const totalCareerYears = totalCareerMonths / 12;
  const yoe = raw.profile.years_of_experience;
  if (totalCareerYears > yoe + 5) {
    flags.push({
      label: 'Career history duration significantly exceeds claimed YoE',
      evidence: `Career history sums to ${totalCareerYears.toFixed(1)}y but profile claims ${yoe}y YoE — ${(totalCareerYears - yoe).toFixed(1)}y discrepancy.`,
    });
  }

  // 4. Overlapping roles (current role overlaps a previous role by >6 months)
  const sorted = [...raw.career_history].sort((a, b) => a.start_date.localeCompare(b.start_date));
  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1];
    const curr = sorted[i];
    if (prev.end_date && curr.start_date) {
      const overlapMonths = monthsBetween(curr.start_date, prev.end_date);
      if (overlapMonths > 6) {
        flags.push({
          label: 'Overlapping roles detected',
          evidence: `${prev.company} (${prev.start_date} → ${prev.end_date}) overlaps ${curr.company} (${curr.start_date} → ${curr.end_date ?? 'present'}) by ${overlapMonths} months.`,
        });
        break;
      }
    }
  }

  // 5. Future-dated last_active or signup — impossible
  if (raw.redrob_signals.last_active_date) {
    const lastActive = new Date(raw.redrob_signals.last_active_date);
    if (lastActive > now) {
      flags.push({
        label: 'Future-dated last_active_date',
        evidence: `last_active_date ${raw.redrob_signals.last_active_date} is in the future.`,
      });
    }
  }

  // 6. signup_date > last_active_date (impossible)
  const signup = new Date(raw.redrob_signals.signup_date);
  const lastActive = new Date(raw.redrob_signals.last_active_date);
  if (signup > lastActive) {
    flags.push({
      label: 'signup_date after last_active_date',
      evidence: `signup_date ${raw.redrob_signals.signup_date} is after last_active_date ${raw.redrob_signals.last_active_date}.`,
    });
  }

  // 7. Education end_year before start_year (impossible)
  for (const e of raw.education) {
    if (e.end_year < e.start_year) {
      flags.push({
        label: 'Education end_year before start_year',
        evidence: `${e.institution}: start_year ${e.start_year} > end_year ${e.end_year}.`,
      });
    }
  }

  // 8. Skill duration_months > total YoE months (impossible — can't have used a skill longer than your career)
  const yoeMonths = yoe * 12;
  const impossibleSkillDuration = raw.skills.filter((s) => (s.duration_months ?? 0) > yoeMonths + 6);
  if (impossibleSkillDuration.length > 0) {
    flags.push({
      label: 'Skill duration exceeds total career length',
      evidence: `${impossibleSkillDuration.length} skills have duration_months > total YoE (${yoe.toFixed(1)}y): ${impossibleSkillDuration.slice(0, 3).map((s) => `${s.name} (${s.duration_months}m)`).join(', ')}${impossibleSkillDuration.length > 3 ? '...' : ''}`,
    });
  }

  // 9. Profile completeness < 20% but lots of "expert" skills — suspicious
  if (raw.redrob_signals.profile_completeness_score < 20 && expertSkills.length >= 8) {
    flags.push({
      label: 'Low completeness + many expert skills',
      evidence: `Profile completeness ${raw.redrob_signals.profile_completeness_score}% but ${expertSkills.length} "expert" skills — improbable combination.`,
    });
  }

  return flags;
}

// Build behavioral signals from redrob_signals + profile
function buildBehavioralSignals(raw: RawCandidate): { label: string; evidence: string; weight: number }[] {
  const sigs = raw.redrob_signals;
  const out: { label: string; evidence: string; weight: number }[] = [];

  // Engagement signal: last_active recency
  const daysSinceActive = (Date.now() - new Date(sigs.last_active_date).getTime()) / (1000 * 60 * 60 * 24);
  if (daysSinceActive < 7) {
    out.push({
      label: 'Actively looking',
      evidence: `Last active ${daysSinceActive.toFixed(0)} days ago; ${sigs.applications_submitted_30d} applications in 30d.`,
      weight: 0.7,
    });
  } else if (daysSinceActive > 180) {
    out.push({
      label: 'Inactive — likely not actually looking',
      evidence: `Last active ${Math.round(daysSinceActive)} days ago (>6 months) — for hiring purposes, not available.`,
      weight: -0.5,
    });
  }

  // Recruiter responsiveness
  if (sigs.recruiter_response_rate >= 0.7) {
    out.push({
      label: 'Highly responsive to recruiters',
      evidence: `Recruiter response rate ${(sigs.recruiter_response_rate * 100).toFixed(0)}%; avg response ${sigs.avg_response_time_hours.toFixed(1)}h.`,
      weight: 0.5,
    });
  } else if (sigs.recruiter_response_rate < 0.15) {
    out.push({
      label: 'Unresponsive to recruiters',
      evidence: `Recruiter response rate ${(sigs.recruiter_response_rate * 100).toFixed(0)}% — even if interested, hard to engage.`,
      weight: -0.4,
    });
  }

  // Recruiter interest (saved_by_recruiters_30d)
  if (sigs.saved_by_recruiters_30d >= 10) {
    out.push({
      label: 'High recruiter interest',
      evidence: `${sigs.saved_by_recruiters_30d} recruiters saved profile in 30d; ${sigs.profile_views_received_30d} views.`,
      weight: 0.5,
    });
  }

  // Interview follow-through
  if (sigs.interview_completion_rate >= 0.85 && sigs.offer_acceptance_rate !== -1 && sigs.offer_acceptance_rate >= 0.7) {
    out.push({
      label: 'Strong interview + offer track record',
      evidence: `Interview completion ${(sigs.interview_completion_rate * 100).toFixed(0)}%; offer acceptance ${(sigs.offer_acceptance_rate * 100).toFixed(0)}%.`,
      weight: 0.5,
    });
  } else if (sigs.interview_completion_rate < 0.4) {
    out.push({
      label: 'Poor interview follow-through',
      evidence: `Interview completion rate only ${(sigs.interview_completion_rate * 100).toFixed(0)}% — flaky.`,
      weight: -0.3,
    });
  }

  // Open to work
  if (sigs.open_to_work_flag) {
    out.push({
      label: 'Marked open to work',
      evidence: `Explicit open_to_work flag set; notice period ${sigs.notice_period_days}d.`,
      weight: 0.3,
    });
  }

  // Notice period
  if (sigs.notice_period_days <= 30) {
    out.push({
      label: 'Short notice period',
      evidence: `${sigs.notice_period_days}-day notice — can start quickly.`,
      weight: 0.3,
    });
  } else if (sigs.notice_period_days >= 90) {
    out.push({
      label: 'Long notice period',
      evidence: `${sigs.notice_period_days}-day notice — JD mentions sub-30-day preferred; this is a friction point.`,
      weight: -0.2,
    });
  }

  // GitHub activity
  if (sigs.github_activity_score >= 60) {
    out.push({
      label: 'Active GitHub contributor',
      evidence: `GitHub activity score ${sigs.github_activity_score.toFixed(1)}/100.`,
      weight: 0.4,
    });
  } else if (sigs.github_activity_score === -1) {
    // No GitHub linked — neutral
  } else if (sigs.github_activity_score < 10) {
    out.push({
      label: 'Low GitHub activity',
      evidence: `GitHub activity score ${sigs.github_activity_score.toFixed(1)}/100 — minimal open-source footprint.`,
      weight: -0.1,
    });
  }

  // Profile completeness
  if (sigs.profile_completeness_score >= 90) {
    out.push({
      label: 'Detailed profile',
      evidence: `Profile completeness ${sigs.profile_completeness_score.toFixed(0)}%.`,
      weight: 0.2,
    });
  } else if (sigs.profile_completeness_score < 40) {
    out.push({
      label: 'Sparse profile',
      evidence: `Profile completeness only ${sigs.profile_completeness_score.toFixed(0)}% — limited signal to evaluate.`,
      weight: -0.15,
    });
  }

  // Skill assessment scores (objective, not self-rated)
  const assessmentValues = Object.values(sigs.skill_assessment_scores);
  if (assessmentValues.length > 0) {
    const avgAssessment = assessmentValues.reduce((a, b) => a + b, 0) / assessmentValues.length;
    if (avgAssessment >= 75) {
      out.push({
        label: 'Strong verified skill assessments',
        evidence: `Avg Redrob skill assessment ${avgAssessment.toFixed(1)}/100 across ${assessmentValues.length} skills.`,
        weight: 0.5,
      });
    } else if (avgAssessment < 40) {
      out.push({
        label: 'Weak verified skill assessments',
        evidence: `Avg Redrob skill assessment only ${avgAssessment.toFixed(1)}/100 — well below self-rated proficiency.`,
        weight: -0.4,
      });
    }
  }

  // Verification signals
  const verifications = [sigs.verified_email, sigs.verified_phone, sigs.linkedin_connected].filter(Boolean).length;
  if (verifications === 3) {
    out.push({
      label: 'Fully verified profile',
      evidence: 'Email, phone, and LinkedIn all verified.',
      weight: 0.2,
    });
  } else if (verifications === 0) {
    out.push({
      label: 'Unverified profile',
      evidence: 'No email, phone, or LinkedIn verification — provenance is unclear.',
      weight: -0.15,
    });
  }

  return out;
}

// Build a one-paragraph recruiter note highlighting what an attentive recruiter would notice
function buildRecruiterNote(raw: RawCandidate): string {
  const p = raw.profile;
  const sigs = raw.redrob_signals;
  const parts: string[] = [];

  parts.push(`${p.current_title} at ${p.current_company} (${p.current_industry}, ${p.current_company_size}) with ${p.years_of_experience.toFixed(1)}y experience in ${p.location}, ${p.country}.`);

  // Headline signal — is the title aligned with an ML/search/retrieval role?
  const titleLower = p.current_title.toLowerCase();
  const isMLEngineer = /ml|machine learning|ai|recommendation|search|retrieval|nlp|data scien/i.test(titleLower);
  if (isMLEngineer) {
    parts.push(`Title is directly aligned with ML/search engineering work.`);
  } else {
    parts.push(`Title ("${p.current_title}") is NOT a typical ML/search engineering role — career history and skills must justify the pivot.`);
  }

  // Behavioral summary
  const daysSinceActive = (Date.now() - new Date(sigs.last_active_date).getTime()) / (1000 * 60 * 60 * 24);
  if (daysSinceActive > 180) {
    parts.push(`Has been inactive for ${Math.round(daysSinceActive)} days — not actively looking.`);
  } else if (daysSinceActive < 14) {
    parts.push(`Active on platform ${daysSinceActive.toFixed(0)}d ago; response rate ${(sigs.recruiter_response_rate * 100).toFixed(0)}%.`);
  }

  // Notice period
  if (sigs.notice_period_days >= 90) {
    parts.push(`${sigs.notice_period_days}d notice is a friction point (JD prefers sub-30d).`);
  }

  return parts.join(' ');
}

// ---------- Adapter ----------

export function adaptCandidate(raw: RawCandidate): Candidate {
  const roles: Role[] = raw.career_history.map((r) => ({
    title: r.title,
    company: r.company,
    startYear: yearOf(r.start_date),
    endYear: r.end_date ? yearOf(r.end_date) : null,
    durationYears: Math.round((r.duration_months / 12) * 10) / 10,
    isCurrent: r.is_current,
    industry: r.industry,
    companySize: r.company_size,
    summary: r.description,
    achievements: [], // description holds them inline
  }));

  const skills = raw.skills.map((s) => ({
    name: s.name,
    level: PROFICIENCY_TO_LEVEL[s.proficiency],
    endorsements: s.endorsements,
    durationMonths: s.duration_months,
  }));

  const education = raw.education.map((e) => ({
    institution: e.institution,
    degree: e.degree,
    field: e.field_of_study,
    startYear: e.start_year,
    endYear: e.end_year,
    grade: e.grade,
    tier: e.tier,
  }));

  // Concatenate all text for fallback keyword matching
  const rawText = [
    raw.profile.headline,
    raw.profile.summary,
    raw.profile.current_title,
    ...raw.career_history.map((r) => `${r.title} ${r.company} ${r.description}`),
    ...raw.skills.map((s) => s.name),
  ].join(' ');

  return {
    id: raw.candidate_id,
    name: raw.profile.anonymized_name,
    headline: raw.profile.headline,
    summary: raw.profile.summary,
    location: raw.profile.location,
    country: raw.profile.country,
    yearsOfExperience: raw.profile.years_of_experience,
    currentTitle: raw.profile.current_title,
    currentCompany: raw.profile.current_company,
    currentCompanySize: raw.profile.current_company_size,
    currentIndustry: raw.profile.current_industry,
    roles,
    skills,
    education,
    certifications: raw.certifications ?? [],
    languages: raw.languages ?? [],
    signals: raw.redrob_signals,
    behavioralSignals: buildBehavioralSignals(raw),
    honeypotFlags: detectHoneypots(raw),
    rawText,
    recruiterNote: buildRecruiterNote(raw),
  };
}

// Load and adapt all sample candidates
export const CANDIDATES: Candidate[] = (sampleData as RawCandidate[]).map(adaptCandidate);

// Curated subset — first 24 candidates (the sample only has 50, and rate limits are tight)
// We use this for the default "quick run" mode.
export const CURATED_CANDIDATES: Candidate[] = CANDIDATES.slice(0, 24);

// Utility: get candidate by ID
export function getCandidateById(id: string): Candidate | undefined {
  return CANDIDATES.find((c) => c.id === id);
}
