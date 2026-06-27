'use client';

import { useState, useCallback, useRef } from 'react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import {
  FileText,
  Upload,
  Download,
  ArrowRight,
  ArrowLeft,
  Loader2,
  CheckCircle2,
  AlertCircle,
  Brain,
  Sparkles,
  AlertTriangle,
  Clock,
  Users,
  Zap,
  SkipForward,
} from 'lucide-react';
import { toast } from 'sonner';
import { REDROB_JD } from '@/lib/recruit/jds';
import * as XLSX from 'xlsx';

type Stage = 1 | 1.5 | 2 | 3 | 4;

interface Top5Item {
  rank: number;
  candidate_id: string;
  score: number;
  embedding_sim: number;
  reasoning: string;
}

interface RankResult {
  ok: boolean;
  jobId: string;
  candidatesProcessed: number;
  elapsedSeconds: number;
  csvSize: number;
  csv: string;
  progressLogs: string[];
  top5: Top5Item[] | null;
  rubricUsed: 'bundled-redrob' | 'llm-custom' | 'none';
}

interface LlmRubric {
  roleTitle: string;
  seniority: string;
  summary: string;
  responsibilities: string[];
  mustHaveSkills: { name: string; variants: string[]; why: string }[];
  niceToHaveSkills: string[];
  behavioralTraits: { trait: string; why: string }[];
  disqualifiers: string[];
  evaluationRubric: string;
}

export default function Home() {
  const [stage, setStage] = useState<Stage>(1);
  const [jd, setJd] = useState('');
  const [jdIsBundled, setJdIsBundled] = useState(false);
  const [llmEnabled, setLlmEnabled] = useState(false);
  const [llmChecking, setLlmChecking] = useState(false);
  const [rubric, setRubric] = useState<LlmRubric | null>(null);
  const [candidateFile, setCandidateFile] = useState<File | null>(null);
  const [candidateCount, setCandidateCount] = useState<number>(0);
  const [topN, setTopN] = useState<number>(100);
  const [ranking, setRanking] = useState(false);
  const [progressLogs, setProgressLogs] = useState<string[]>([]);
  const [result, setResult] = useState<RankResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>('openai/gpt-oss-120b');
  const [availableModels, setAvailableModels] = useState<Array<{ id: string; label: string; context: string; speed: string }>>([]);
  const [configuredModel, setConfiguredModel] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  // ---- Check if LLM is configured (on mount, when stage hits 1.5) ----
  const checkLlm = useCallback(async () => {
    try {
      const res = await fetch('/api/parse-jd');
      const data = await res.json();
      setLlmEnabled(data.configured === true);
      if (data.availableModels) {
        setAvailableModels(data.availableModels);
      }
      if (data.model) {
        setConfiguredModel(data.model);
        setSelectedModel(data.model);
      }
      return data.configured === true;
    } catch {
      setLlmEnabled(false);
      return false;
    }
  }, []);

  // ---- Step 1 → 1.5: proceed to rubric step ----
  const handleProceedToRubric = useCallback(async () => {
    if (jd.trim().length < 30) {
      toast.error('Job description must be at least 30 characters.');
      return;
    }
    setStage(1.5);
    await checkLlm();
  }, [jd, checkLlm]);

  // ---- Use bundled Redrob JD ----
  const handleUseRedrobJD = useCallback(() => {
    setJd(REDROB_JD);
    setJdIsBundled(true);
    toast.success('Loaded the bundled Redrob JD (precomputed rubric available)');
  }, []);

  // ---- Step 1.5: extract rubric via LLM ----
  const handleExtractRubric = useCallback(async () => {
    setLlmChecking(true);
    setError(null);
    try {
      const res = await fetch('/api/parse-jd', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jd, model: selectedModel }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `LLM call failed (HTTP ${res.status})`);
      }
      const data = await res.json();
      setRubric(data.roleSpec);
      toast.success(`Rubric extracted via ${data.model || selectedModel}`);
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Unknown error';
      setError(msg);
      toast.error(msg);
    } finally {
      setLlmChecking(false);
    }
  }, [jd, selectedModel]);

  // ---- Step 1.5 → 2: proceed to upload ----
  const handleProceedToUpload = useCallback(() => {
    setStage(2);
  }, []);

  // ---- Step 2: handle file upload ----
  const handleFileSelect = useCallback(async (file: File) => {
    setError(null);
    const name = file.name.toLowerCase();
    if (!name.endsWith('.jsonl') && !name.endsWith('.jsonl.gz') && !name.endsWith('.json') && !name.endsWith('.gz')) {
      toast.error('File must be .jsonl, .jsonl.gz, or .json');
      return;
    }
    if (file.size > 500 * 1024 * 1024) {
      toast.error('File too large (max 500 MB compressed). For larger pools, run scripts/rank.py locally.');
      return;
    }

    setCandidateFile(file);

    // Count candidates without loading the whole file into memory (for small files only)
    try {
      if (file.size < 50 * 1024 * 1024) {
        // For small files, count lines
        const text = await file.text();
        let count = 0;
        if (name.endsWith('.json')) {
          try {
            const parsed = JSON.parse(text);
            count = Array.isArray(parsed) ? parsed.length : 0;
          } catch {
            count = 0;
          }
        } else {
          count = text.split('\n').filter((l) => l.trim()).length;
        }
        setCandidateCount(count);
        toast.success(`Loaded ${count.toLocaleString()} candidates from ${file.name}`);
      } else {
        // For large files, just show the file size — count will come from the ranker
        setCandidateCount(0);
        toast.success(`Loaded ${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB) — count will be reported by the ranker`);
      }
    } catch (e) {
      toast.error('Failed to read file metadata');
      setCandidateFile(null);
      setCandidateCount(0);
    }
  }, []);

  // ---- Step 2 → 3: start ranking (multipart upload) ----
  const handleStartRanking = useCallback(async () => {
    if (!candidateFile) {
      toast.error('Please upload a candidates file first.');
      return;
    }
    if (jd.trim().length < 30) {
      toast.error('Job description is too short.');
      return;
    }

    setStage(3);
    setRanking(true);
    setError(null);
    setProgressLogs([]);
    setResult(null);

    try {
      // Build multipart form data — stream the file, no JSON body
      const formData = new FormData();
      const jdBlob = new Blob([jd], { type: 'text/plain' });
      formData.append('jd', jdBlob, 'jd.txt');
      formData.append('candidates', candidateFile);
      if (rubric) {
        const rubricBlob = new Blob([JSON.stringify(rubric)], { type: 'application/json' });
        formData.append('rubric', rubricBlob, 'rubric.json');
      }
      formData.append('topN', String(topN));

      const res = await fetch('/api/run-ranker', {
        method: 'POST',
        body: formData, // don't set Content-Type — browser sets it with boundary
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `Ranking failed (HTTP ${res.status})`);
      }

      const data: RankResult = await res.json();
      setResult(data);
      setProgressLogs(data.progressLogs || []);
      setStage(4);
      toast.success(
        `Ranked ${data.candidatesProcessed.toLocaleString()} candidates in ${data.elapsedSeconds}s` +
          (data.rubricUsed === 'llm-custom' ? ' (LLM rubric)' : '')
      );
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Unknown error';
      setError(msg);
      setStage(2);
      toast.error(msg);
    } finally {
      setRanking(false);
    }
  }, [candidateFile, jd, rubric, topN]);

  // ---- Step 4: download CSV ----
  const handleDownloadCsv = useCallback(() => {
    if (!result?.csv) return;
    const blob = new Blob([result.csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = window.document.createElement('a');
    a.href = url;
    a.download = 'submission.csv';
    window.document.body.appendChild(a);
    a.click();
    window.document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success('Downloaded submission.csv');
  }, [result]);

  const handleDownloadXlsx = useCallback(() => {
    if (!result?.csv) return;
    try {
      const rows = result.csv.split('\n').map(line => {
        const row: string[] = [];
        let inQuotes = false;
        let currentValue = '';
        for (let i = 0; i < line.length; i++) {
          const char = line[i];
          if (char === '"') {
            inQuotes = !inQuotes;
          } else if (char === ',' && !inQuotes) {
            row.push(currentValue.trim());
            currentValue = '';
          } else {
            currentValue += char;
          }
        }
        row.push(currentValue.trim());
        return row;
      }).filter(row => row.length > 0 && row.some(cell => cell !== ''));

      const worksheet = XLSX.utils.aoa_to_sheet(rows);
      const workbook = XLSX.utils.book_new();
      XLSX.utils.book_append_sheet(workbook, worksheet, 'Shortlist');
      XLSX.writeFile(workbook, 'submission.xlsx');
      toast.success('Downloaded submission.xlsx');
    } catch (err) {
      console.error(err);
      toast.error('Failed to generate XLSX file');
    }
  }, [result]);

  // ---- Reset ----
  const handleReset = useCallback(() => {
    setStage(1);
    setJd('');
    setJdIsBundled(false);
    setRubric(null);
    setCandidateFile(null);
    setCandidateCount(0);
    setRanking(false);
    setProgressLogs([]);
    setResult(null);
    setError(null);
  }, []);

  // Render
  const steps = [
    { n: 1 as Stage, label: 'Job Description', icon: FileText },
    { n: 1.5 as Stage, label: 'Rubric', icon: Brain },
    { n: 2 as Stage, label: 'Upload', icon: Upload },
    { n: 3 as Stage, label: 'Rank', icon: Zap },
    { n: 4 as Stage, label: 'Download', icon: Download },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-gradient-to-b from-background to-foreground/[0.02]">
      {/* Header */}
      <header className="border-b border-border/60 bg-background/95 backdrop-blur-sm sticky top-0 z-40">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-3 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-600 to-violet-700 flex items-center justify-center text-white">
              <Brain className="w-4.5 h-4.5" />
            </div>
            <div>
              <h1 className="font-semibold text-base leading-none">TalentLens</h1>
              <p className="text-[10px] text-muted-foreground leading-none mt-0.5">
                Redrob Challenge · LLM + Hybrid Ranking
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Badge variant="outline" className="hidden sm:inline-flex text-xs">
              <Sparkles className="w-3 h-3 mr-1" />
              Groq gpt-oss-120b
            </Badge>
            {stage !== 1 && (
              <Button size="sm" variant="ghost" onClick={handleReset} className="h-8">
                Reset
              </Button>
            )}
          </div>
        </div>
      </header>

      {/* Stepper */}
      <div className="border-b border-border/40 bg-background/50">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-3">
          <div className="flex items-center justify-between gap-2">
            {steps.map((step, i, arr) => {
              const Icon = step.icon;
              const isActive = stage === step.n;
              const isDone = stage > step.n;
              return (
                <div key={step.n} className="flex items-center flex-1">
                  <div
                    className={`flex items-center gap-2 ${isActive ? 'text-foreground' : isDone ? 'text-emerald-600' : 'text-muted-foreground'}`}
                  >
                    <div
                      className={`w-7 h-7 rounded-full flex items-center justify-center text-xs font-semibold border-2 ${
                        isActive
                          ? 'border-indigo-600 bg-indigo-600 text-white'
                          : isDone
                            ? 'border-emerald-600 bg-emerald-600 text-white'
                            : 'border-muted-foreground/30 text-muted-foreground'
                      }`}
                    >
                      {isDone ? <CheckCircle2 className="w-4 h-4" /> : i + 1}
                    </div>
                    <span className="text-sm font-medium hidden sm:inline">{step.label}</span>
                    <Icon className="w-4 h-4 sm:hidden" />
                  </div>
                  {i < arr.length - 1 && (
                    <div
                      className={`flex-1 h-px mx-2 ${stage > step.n ? 'bg-emerald-600' : 'bg-muted-foreground/20'}`}
                    />
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Main */}
      <main className="flex-1 max-w-4xl w-full mx-auto px-4 sm:px-6 py-8">
        {error && (
          <Card className="border-rose-300 bg-rose-50 dark:bg-rose-950/20 mb-6">
            <CardContent className="p-4 flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-rose-600 flex-shrink-0 mt-0.5" />
              <div>
                <div className="font-semibold text-sm text-rose-700">Error</div>
                <div className="text-sm text-rose-700/80 mt-1">{error}</div>
              </div>
            </CardContent>
          </Card>
        )}

        {/* STEP 1: JD INPUT */}
        {stage === 1 && (
          <div className="space-y-6">
            <div className="text-center">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">
                Step 1 — Paste the Job Description
              </h2>
              <p className="text-sm text-muted-foreground mt-2 max-w-xl mx-auto">
                The LLM reads the JD semantically — not just keywords — and extracts responsibilities,
                must-have skills with semantic variants, behavioral traits, and disqualifiers.
              </p>
            </div>

            <Card>
              <CardHeader className="pb-3">
                <div className="flex items-center justify-between gap-3">
                  <CardTitle className="text-base flex items-center gap-2">
                    <FileText className="w-4 h-4" /> Job Description
                  </CardTitle>
                  <Button size="sm" variant="outline" onClick={handleUseRedrobJD} className="h-7 text-xs">
                    <Sparkles className="w-3 h-3 mr-1" />
                    Use bundled Redrob JD
                  </Button>
                </div>
              </CardHeader>
              <CardContent className="space-y-3">
                <Textarea
                  value={jd}
                  onChange={(e) => {
                    setJd(e.target.value);
                    if (jdIsBundled && e.target.value !== REDROB_JD) setJdIsBundled(false);
                  }}
                  placeholder="Paste the full job description here. Include responsibilities, required skills, behavioral expectations, and disqualifiers. The richer the JD, the better the ranking."
                  className="min-h-[260px] resize-y text-sm"
                />
                <div className="flex items-center justify-between gap-3">
                  <span className="text-xs text-muted-foreground">{jd.length.toLocaleString()} chars</span>
                  <Button onClick={handleProceedToRubric} disabled={jd.trim().length < 30}>
                    Next: Extract rubric
                    <ArrowRight className="w-4 h-4 ml-2" />
                  </Button>
                </div>
              </CardContent>
            </Card>

            <div className="grid sm:grid-cols-3 gap-3">
              {[
                {
                  icon: Brain,
                  title: 'LLM JD understanding',
                  desc: 'Groq gpt-oss-120b extracts a structured rubric: must-have skills with semantic variants, behavioral traits, disqualifiers. Adapts to ANY JD, not just Redrob.',
                },
                {
                  icon: AlertTriangle,
                  title: 'Honeypot detection',
                  desc: '12 checks for impossible profiles (0-duration expert skills, overlapping roles, future-dated activity, etc.). Hard-zeroed. Stage 3 disqualifier defense.',
                },
                {
                  icon: CheckCircle2,
                  title: 'Validator-compatible',
                  desc: 'Output CSV is in the exact format validate_submission.py expects: candidate_id, rank, score, reasoning. Top 100, scores non-increasing.',
                },
              ].map((f) => (
                <Card key={f.title} className="border-border/60">
                  <CardContent className="p-4">
                    <f.icon className="w-5 h-5 text-indigo-600 mb-2" />
                    <div className="font-medium text-sm mb-1">{f.title}</div>
                    <div className="text-xs text-muted-foreground leading-relaxed">{f.desc}</div>
                  </CardContent>
                </Card>
              ))}
            </div>
          </div>
        )}

        {/* STEP 1.5: RUBRIC EXTRACTION (LLM) */}
        {stage === 1.5 && (
          <div className="space-y-6">
            <div className="text-center">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">
                Step 2 — Extract the Role Rubric
              </h2>
              <p className="text-sm text-muted-foreground mt-2 max-w-xl mx-auto">
                The LLM converts the JD into a structured rubric. For the bundled Redrob JD, you can
                skip this and use the precomputed rubric.
              </p>
            </div>

            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-base flex items-center gap-2">
                  <Brain className="w-4 h-4" /> LLM Rubric Extraction
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                {/* LLM status */}
                {!llmChecking && !rubric && (
                  <div className="space-y-3">
                    <div className={`text-xs p-3 rounded-md ${llmEnabled ? 'bg-emerald-50 border border-emerald-200 text-emerald-700' : 'bg-amber-50 border border-amber-200 text-amber-700'}`}>
                      {llmEnabled ? (
                        <span className="flex items-center gap-1.5">
                          <CheckCircle2 className="w-3.5 h-3.5" /> Groq Cloud is configured (default model: <code className="text-[10px] bg-emerald-100 px-1">{configuredModel || 'openai/gpt-oss-120b'}</code>).
                        </span>
                      ) : (
                        <span className="flex items-start gap-1.5">
                          <AlertCircle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" />
                          <span>
                            <strong>GROQ_API_KEY is not set.</strong> Add it to <code className="text-[10px] bg-amber-100 px-1">.env</code> to enable LLM extraction
                            (get one at <a href="https://console.groq.com/keys" className="underline" target="_blank" rel="noopener">console.groq.com/keys</a>).
                            You can still proceed with the bundled Redrob rubric.
                          </span>
                        </span>
                      )}
                    </div>

                    {/* Model selector — only shown when LLM is configured */}
                    {llmEnabled && availableModels.length > 0 && (
                      <div className="space-y-1.5">
                        <label className="text-xs font-medium text-foreground/80">LLM model</label>
                        <select
                          value={selectedModel}
                          onChange={(e) => setSelectedModel(e.target.value)}
                          className="w-full text-sm border border-border/60 rounded-md px-3 py-2 bg-background focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        >
                          {availableModels.map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.label} · {m.context} context · {m.speed}
                            </option>
                          ))}
                          {/* Allow custom model entry */}
                          {!availableModels.find((m) => m.id === selectedModel) && (
                            <option value={selectedModel}>{selectedModel} (custom)</option>
                          )}
                        </select>
                        <div className="text-[11px] text-muted-foreground">
                          Set <code className="text-[10px] bg-foreground/5 px-1">GROQ_MODEL</code> in <code className="text-[10px] bg-foreground/5 px-1">.env</code> for a permanent default.
                          Override per-request here for any Groq-hosted model.
                        </div>
                      </div>
                    )}

                    <div className="flex flex-col sm:flex-row gap-3">
                      <Button
                        onClick={handleExtractRubric}
                        disabled={!llmEnabled}
                        className="flex-1"
                      >
                        <Brain className="w-4 h-4 mr-2" />
                        Extract rubric with LLM
                      </Button>
                      {jdIsBundled && (
                        <Button onClick={handleProceedToUpload} variant="outline" className="flex-1">
                          <SkipForward className="w-4 h-4 mr-2" />
                          Skip — use bundled Redrob rubric
                        </Button>
                      )}
                    </div>

                    {!jdIsBundled && (
                      <div className="text-xs text-muted-foreground italic">
                        Skipping is only available for the bundled Redrob JD. For a custom JD, you need
                        the LLM (or run <code>scripts/rank.py</code> locally with <code>--rubric</code>).
                      </div>
                    )}
                  </div>
                )}

                {/* Loading state */}
                {llmChecking && (
                  <div className="flex items-center gap-3 p-4 bg-indigo-50 dark:bg-indigo-950/20 rounded-md">
                    <Loader2 className="w-5 h-5 text-indigo-600 animate-spin" />
                    <div className="text-sm">
                      <div className="font-medium text-indigo-700">Extracting rubric via Groq gpt-oss-120b…</div>
                      <div className="text-xs text-muted-foreground">This usually takes 5-15 seconds.</div>
                    </div>
                  </div>
                )}

                {/* Rubric preview */}
                {rubric && (
                  <div className="space-y-3">
                    <div className="flex items-center gap-2 text-emerald-700 font-medium text-sm">
                      <CheckCircle2 className="w-4 h-4" />
                      Rubric extracted
                    </div>
                    <div className="border border-border/60 rounded-md p-4 bg-foreground/[0.02] space-y-3 max-h-80 overflow-y-auto">
                      <div>
                        <div className="text-xs font-semibold uppercase tracking-wide text-muted-foreground mb-1">Role</div>
                        <div className="text-sm font-medium">{rubric.roleTitle} · {rubric.seniority}</div>
                        <div className="text-xs text-muted-foreground mt-0.5">{rubric.summary}</div>
                      </div>
                      <div>
                        <div className="text-xs font-semibold uppercase tracking-wide text-muted-foreground mb-1">
                          Must-have skill groups ({rubric.mustHaveSkills.length})
                        </div>
                        <div className="space-y-1.5">
                          {rubric.mustHaveSkills.map((s, i) => (
                            <div key={i} className="text-xs">
                              <div className="font-medium">{s.name}</div>
                              <div className="flex flex-wrap gap-1 mt-0.5">
                                {s.variants.slice(0, 6).map((v, j) => (
                                  <span key={j} className="px-1.5 py-0.5 rounded bg-indigo-50 text-indigo-700 border border-indigo-200 text-[10px]">
                                    {v}
                                  </span>
                                ))}
                                {s.variants.length > 6 && (
                                  <span className="text-[10px] text-muted-foreground">+{s.variants.length - 6} more</span>
                                )}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                      {rubric.disqualifiers.length > 0 && (
                        <div>
                          <div className="text-xs font-semibold uppercase tracking-wide text-muted-foreground mb-1">
                            Disqualifiers ({rubric.disqualifiers.length})
                          </div>
                          <ul className="text-xs space-y-0.5">
                            {rubric.disqualifiers.slice(0, 4).map((d, i) => (
                              <li key={i} className="text-rose-700">• {d}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                    <Button onClick={handleProceedToUpload} className="w-full">
                      Next: Upload candidates
                      <ArrowRight className="w-4 h-4 ml-2" />
                    </Button>
                  </div>
                )}

                <div className="flex items-center justify-between gap-3 pt-2 border-t">
                  <Button variant="ghost" onClick={() => setStage(1)}>
                    <ArrowLeft className="w-4 h-4 mr-2" />
                    Back to JD
                  </Button>
                </div>
              </CardContent>
            </Card>
          </div>
        )}

        {/* STEP 2: UPLOAD CANDIDATES */}
        {stage === 2 && (
          <div className="space-y-6">
            <div className="text-center">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">
                Step 3 — Upload candidates.jsonl
              </h2>
              <p className="text-sm text-muted-foreground mt-2 max-w-xl mx-auto">
                Upload your candidate pool. Supports <strong>.jsonl</strong>, <strong>.jsonl.gz</strong> (recommended for 100K),
                and <strong>.json</strong>. Max 500 MB compressed. Streamed to the ranker — no Node OOM.
              </p>
            </div>

            {/* JD + rubric summary */}
            <Card className="border-border/60 bg-foreground/[0.02]">
              <CardContent className="p-3 space-y-2">
                <div className="flex items-start gap-2">
                  <FileText className="w-4 h-4 text-muted-foreground flex-shrink-0 mt-0.5" />
                  <div className="flex-1 min-w-0">
                    <div className="text-xs font-medium text-muted-foreground mb-0.5">JD (truncated):</div>
                    <div className="text-xs text-foreground/80 line-clamp-2">{jd.slice(0, 280)}...</div>
                  </div>
                  <Button size="sm" variant="ghost" className="h-7 text-xs flex-shrink-0" onClick={() => setStage(1.5)}>
                    <ArrowLeft className="w-3 h-3 mr-1" />
                    Edit
                  </Button>
                </div>
                <div className="flex items-center gap-2 text-xs">
                  <Badge variant="outline" className={rubric ? 'bg-indigo-50 text-indigo-700 border-indigo-200' : 'bg-amber-50 text-amber-700 border-amber-200'}>
                    {rubric ? <><Sparkles className="w-3 h-3 mr-1" /> LLM rubric</> : jdIsBundled ? <><Sparkles className="w-3 h-3 mr-1" /> Bundled Redrob rubric</> : 'No rubric'}
                  </Badge>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-base flex items-center gap-2">
                  <Upload className="w-4 h-4" /> Candidate Pool
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".jsonl,.jsonl.gz,.json,.gz"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFileSelect(f);
                    e.target.value = '';
                  }}
                />
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="w-full border-2 border-dashed border-border/60 hover:border-indigo-500 hover:bg-indigo-50/30 dark:hover:bg-indigo-950/10 rounded-lg p-8 text-center transition-colors"
                >
                  <Upload className="w-10 h-10 mx-auto text-muted-foreground/60 mb-3" />
                  <div className="text-sm font-medium">
                    {candidateFile ? candidateFile.name : 'Click to upload candidates.jsonl'}
                  </div>
                  <div className="text-xs text-muted-foreground mt-1">
                    Supports .jsonl, .jsonl.gz (recommended for 100K), .json · max 500 MB compressed
                  </div>
                </button>

                {candidateFile && (
                  <div className="flex items-center gap-3 p-3 rounded-lg border border-emerald-200 bg-emerald-50/50 dark:bg-emerald-950/10">
                    <CheckCircle2 className="w-5 h-5 text-emerald-600 flex-shrink-0" />
                    <div className="flex-1">
                      <div className="text-sm font-medium">
                        {candidateCount > 0
                          ? `${candidateCount.toLocaleString()} candidates loaded`
                          : `${candidateFile.name} (${(candidateFile.size / 1024 / 1024).toFixed(1)} MB)`}
                      </div>
                      <div className="text-xs text-muted-foreground">
                        {candidateFile.name} · {(candidateFile.size / 1024 / 1024).toFixed(2)} MB
                        {candidateFile.name.endsWith('.gz') && ' · gzipped (will be decompressed server-side)'}
                      </div>
                    </div>
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-7 text-xs"
                      onClick={() => {
                        setCandidateFile(null);
                        setCandidateCount(0);
                      }}
                    >
                      Remove
                    </Button>
                  </div>
                )}

                {/* Top-N selector */}
                <div className="flex items-center justify-between gap-3 p-3 rounded-lg border border-border/60">
                  <div>
                    <div className="text-sm font-medium">Top-N in submission</div>
                    <div className="text-xs text-muted-foreground">
                      Challenge requires exactly 100. Adjust if testing on a smaller pool.
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    {[20, 50, 100].map((n) => (
                      <button
                        key={n}
                        onClick={() => setTopN(n)}
                        className={`px-3 py-1 rounded-md text-xs font-medium ${
                          topN === n ? 'bg-indigo-600 text-white' : 'bg-foreground/5 hover:bg-foreground/10'
                        }`}
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex items-center justify-between gap-3">
                  <Button variant="ghost" onClick={() => setStage(1.5)}>
                    <ArrowLeft className="w-4 h-4 mr-2" />
                    Back
                  </Button>
                  <Button
                    onClick={handleStartRanking}
                    disabled={!candidateFile}
                    size="lg"
                  >
                    <Brain className="w-4 h-4 mr-2" />
                    {candidateCount > 0 ? `Rank ${candidateCount.toLocaleString()} candidates` : 'Rank candidates'}
                    <ArrowRight className="w-4 h-4 ml-2" />
                  </Button>
                </div>
              </CardContent>
            </Card>

            {/* 100K note */}
            <Card className="border-indigo-200 bg-indigo-50/30 dark:bg-indigo-950/10">
              <CardContent className="p-3 flex items-start gap-2">
                <Zap className="w-4 h-4 text-indigo-600 flex-shrink-0 mt-0.5" />
                <div className="text-xs">
                  <div className="font-medium text-indigo-700 mb-0.5">Will the 100K file work?</div>
                  <div className="text-foreground/70 leading-relaxed">
                    <strong>Yes.</strong> Upload <code className="text-[10px] bg-indigo-100 px-1">candidates.jsonl.gz</code> (~52 MB compressed).
                    The server decompresses it, streams it to the Python ranker as a temp file, and ranks in ~5s
                    (with pre-computed embeddings) or ~3-5 min (without). Pre-compute embeddings first with:
                    <code className="text-[10px] bg-indigo-100 px-1 mx-1">python scripts/precompute_embeddings.py --candidates data/candidates.jsonl.gz --out data/candidate_embeddings.npz</code>
                    — then the ranker auto-detects and uses them.
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        )}

        {/* STEP 3: RANKING IN PROGRESS */}
        {stage === 3 && (
          <div className="max-w-2xl mx-auto py-8">
            <div className="text-center mb-8">
              <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-indigo-50 dark:bg-indigo-950/30 mb-4">
                <Loader2 className="w-8 h-8 text-indigo-600 animate-spin" />
              </div>
              <h2 className="text-2xl font-bold tracking-tight">Ranking candidates…</h2>
              <p className="text-sm text-muted-foreground mt-2 max-w-md mx-auto">
                Running the hybrid ranker: honeypot detection → embedding similarity → feature
                re-ranking → CSV output. CPU-only, no network during ranking.
              </p>
            </div>

            <Card>
              <CardContent className="p-4 space-y-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-muted-foreground">Progress</span>
                  <span className="font-mono">
                    {candidateCount > 0 ? `${candidateCount.toLocaleString()} candidates` : candidateFile?.name}
                  </span>
                </div>
                <Progress value={70} className="h-1.5" />
                <div className="text-xs text-muted-foreground italic">
                  The Python ranker is running in a subprocess. This page will advance automatically
                  when it completes.
                </div>
              </CardContent>
            </Card>

            <div className="mt-6 text-center text-xs text-muted-foreground">
              <Clock className="w-3 h-3 inline mr-1" />
              Typically ~5s for 100 candidates (with embeddings), ~3-5 min for 100K (CPU-only).
            </div>
          </div>
        )}

        {/* STEP 4: DOWNLOAD CSV */}
        {stage === 4 && result && (
          <div className="space-y-6">
            <div className="text-center">
              <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-emerald-50 dark:bg-emerald-950/30 mb-4">
                <CheckCircle2 className="w-8 h-8 text-emerald-600" />
              </div>
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">
                Step 5 — Download submission.csv
              </h2>
              <p className="text-sm text-muted-foreground mt-2 max-w-xl mx-auto">
                Ranked {result.candidatesProcessed.toLocaleString()} candidates in{' '}
                {result.elapsedSeconds}s
                {result.rubricUsed === 'llm-custom' && ' (with LLM-extracted rubric)'}.
                CSV is in validator format.
              </p>
            </div>

            {/* Stats */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {[
                { label: 'Candidates', value: result.candidatesProcessed.toLocaleString(), icon: Users },
                { label: 'Elapsed', value: `${result.elapsedSeconds}s`, icon: Clock },
                { label: 'CSV size', value: `${(result.csvSize / 1024).toFixed(1)} KB`, icon: FileText },
                { label: 'Rubric', value: result.rubricUsed === 'llm-custom' ? 'LLM' : result.rubricUsed === 'bundled-redrob' ? 'Bundled' : 'None', icon: Brain },
              ].map((s) => (
                <Card key={s.label}>
                  <CardContent className="p-3 text-center">
                    <s.icon className="w-4 h-4 text-indigo-600 mx-auto mb-1" />
                    <div className="text-lg font-bold tabular-nums">{s.value}</div>
                    <div className="text-[10px] uppercase tracking-wide text-muted-foreground">{s.label}</div>
                  </CardContent>
                </Card>
              ))}
            </div>

            {/* Top 5 preview */}
            {result.top5 && result.top5.length > 0 && (
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-indigo-600" />
                    Top 5 preview
                  </CardTitle>
                </CardHeader>
                <CardContent className="pt-0">
                  <div className="space-y-2">
                    {result.top5.map((item) => (
                      <div
                        key={item.candidate_id}
                        className="flex items-start gap-3 p-2.5 rounded-md border border-border/60 bg-foreground/[0.02]"
                      >
                        <div className="flex-shrink-0 w-7 h-7 rounded-full bg-indigo-600 text-white flex items-center justify-center text-xs font-bold">
                          {item.rank}
                        </div>
                        <div className="flex-1 min-w-0">
                          <div className="flex items-baseline gap-2">
                            <span className="font-mono text-xs">{item.candidate_id}</span>
                            <span className="text-xs text-muted-foreground">
                              score {item.score.toFixed(1)} · sim {item.embedding_sim.toFixed(2)}
                            </span>
                          </div>
                          <div className="text-xs text-foreground/80 mt-0.5 line-clamp-2">{item.reasoning}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            )}

            {/* Progress logs */}
            {progressLogs.length > 0 && (
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm flex items-center gap-2">
                    <Brain className="w-4 h-4 text-indigo-600" />
                    Ranker logs ({progressLogs.length})
                  </CardTitle>
                </CardHeader>
                <CardContent className="pt-0">
                  <div className="max-h-32 overflow-y-auto text-xs font-mono space-y-0.5 bg-foreground/[0.02] p-2 rounded">
                    {progressLogs.map((log, i) => (
                      <div key={i} className="text-foreground/70">
                        <span className="text-muted-foreground">[{i + 1}]</span> {log}
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            )}

            {/* Actions */}
            <div className="flex flex-col sm:flex-row gap-3 justify-center">
              <Button onClick={handleDownloadCsv} size="lg" className="h-12">
                <Download className="w-4 h-4 mr-2" />
                Download submission.csv
              </Button>
              <Button onClick={handleDownloadXlsx} size="lg" variant="secondary" className="h-12">
                <Download className="w-4 h-4 mr-2" />
                Download submission.xlsx
              </Button>
              <Button onClick={handleReset} size="lg" variant="outline" className="h-12">
                <ArrowLeft className="w-4 h-4 mr-2" />
                Rank another pool
              </Button>
            </div>

            <div className="text-center text-xs text-muted-foreground">
              Validate locally with: <code className="text-xs">python upload/validate_submission.py submission.csv</code>
            </div>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-border/60 bg-background/80 mt-auto">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-3 text-xs text-muted-foreground flex items-center justify-between flex-wrap gap-2">
          <span>
            TalentLens · Redrob Intelligent Candidate Discovery & Ranking Challenge
          </span>
          <span className="hidden sm:inline">
            LLM JD understanding + CPU-only ranking · Groq gpt-oss-120b
          </span>
        </div>
      </footer>
    </div>
  );
}
