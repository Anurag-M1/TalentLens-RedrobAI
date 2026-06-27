// Type definitions for the recruit engine — no SDK imports.
// Safe to import from client components.

export interface RoleSpec {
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

export interface CandidateAssessment {
  candidateId: string;
  fitScore: number;
  tier: 'top' | 'strong' | 'consider' | 'pass';
  hiddenGem: boolean;
  honeypotFlag: boolean;
  recommendation: string;
  strengths: string[];
  gaps: string[];
  signalHighlights: string[];
  semanticMatches: string[];
}

export interface RankingResult {
  roleSpec: RoleSpec;
  assessments: CandidateAssessment[];
  topMatches: CandidateAssessment[];
  hiddenGems: CandidateAssessment[];
  honeypotFlags: CandidateAssessment[];
  candidatesConsidered: number;
  reasoningSummary: string;
}
