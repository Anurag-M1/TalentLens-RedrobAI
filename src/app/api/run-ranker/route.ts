import { NextRequest, NextResponse } from 'next/server';
import { spawn } from 'child_process';
import { writeFile, mkdir, readFile, stat, rm } from 'fs/promises';
import { existsSync } from 'fs';
import { join } from 'path';
import { tmpdir } from 'os';
import { randomUUID } from 'crypto';
import { gzip as gzipCb, gunzip as gunzipCb } from 'zlib';
import { promisify } from 'util';

const gzip = promisify(gzipCb);
const gunzip = promisify(gunzipCb);

export const runtime = 'nodejs';
export const maxDuration = 600; // 10 min — allows ranking 100K candidates

// 500 MB compressed cap — covers the 52 MB gzipped 100K file with huge headroom
const MAX_UPLOAD_BYTES = 500 * 1024 * 1024;

interface RankerResult {
  ok: boolean;
  jobId: string;
  candidatesProcessed: number;
  elapsedSeconds: number;
  csvSize: number;
  csv: string;
  progressLogs: string[];
  top5: unknown;
  rubricUsed: 'bundled-redrob' | 'llm-custom' | 'none';
}

export async function POST(req: NextRequest) {
  let workDir: string | null = null;

  try {
    // Parse multipart form data
    const formData = await req.formData();

    const jdFile = formData.get('jd');
    const candidatesFile = formData.get('candidates');
    const rubricFile = formData.get('rubric'); // optional LLM-extracted rubric JSON
    const topNStr = formData.get('topN');

    if (!jdFile || !(jdFile instanceof File)) {
      return NextResponse.json({ error: 'Missing "jd" field (text file with the job description).' }, { status: 400 });
    }
    if (!candidatesFile || !(candidatesFile instanceof File)) {
      return NextResponse.json({ error: 'Missing "candidates" field (the candidates.jsonl or .jsonl.gz file).' }, { status: 400 });
    }

    // Size check
    if (candidatesFile.size > MAX_UPLOAD_BYTES) {
      return NextResponse.json(
        {
          error: `Candidates file too large: ${(candidatesFile.size / 1024 / 1024).toFixed(1)} MB. Max ${MAX_UPLOAD_BYTES / 1024 / 1024} MB compressed. For larger pools, run scripts/rank.py locally.`,
        },
        { status: 413 }
      );
    }

    const topN = topNStr ? Math.min(1000, Math.max(1, parseInt(String(topNStr), 10) || 100)) : 100;

    // Create working directory
    const jobId = randomUUID();
    workDir = join(tmpdir(), `redrob-job-${jobId}`);
    await mkdir(workDir, { recursive: true });

    const jdPath = join(workDir, 'jd.txt');
    const candidatesPath = join(workDir, 'candidates.jsonl');
    const rubricPath = join(workDir, 'rubric.json');
    const outPath = join(workDir, 'submission.csv');

    // Write JD
    const jdText = (await jdFile.text()).trim();
    if (jdText.length < 30) {
      return NextResponse.json({ error: 'Job description too short (min 30 chars).' }, { status: 400 });
    }
    await writeFile(jdPath, jdText, 'utf-8');

    // Write candidates — decompress if .gz
    const candName = candidatesFile.name.toLowerCase();
    let candidatesBuffer = Buffer.from(await candidatesFile.arrayBuffer());

    let isGzipped = candName.endsWith('.gz') || candName.endsWith('.jsonl.gz');
    // Auto-detect gzip magic bytes (1f 8b)
    if (candidatesBuffer.length >= 2 && candidatesBuffer[0] === 0x1f && candidatesBuffer[1] === 0x8b) {
      isGzipped = true;
    }

    if (isGzipped) {
      try {
        candidatesBuffer = await gunzip(candidatesBuffer);
      } catch (e) {
        return NextResponse.json(
          { error: `Failed to decompress .gz file: ${e instanceof Error ? e.message : String(e)}` },
          { status: 400 }
        );
      }
    }
    await writeFile(candidatesPath, candidatesBuffer, 'utf-8');

    // Count candidates (lines for JSONL)
    const candidatesProcessed = candidatesBuffer
      .toString('utf-8')
      .split('\n')
      .filter((l) => l.trim()).length;

    // Write rubric if provided
    let rubricUsed: 'bundled-redrob' | 'llm-custom' | 'none' = 'none';
    if (rubricFile && rubricFile instanceof File) {
      const rubricText = await rubricFile.text();
      if (rubricText.trim()) {
        await writeFile(rubricPath, rubricText, 'utf-8');
        rubricUsed = 'llm-custom';
      }
    }
    // If no LLM rubric was provided, the Python ranker falls back to the
    // hardcoded Redrob rubric inside rank.py. Detect that case for reporting.
    if (rubricUsed === 'none') {
      // Heuristic: if the JD contains "Redrob" it's the bundled Redrob JD
      // and the hardcoded rubric in rank.py applies.
      if (jdText.includes('Redrob') || jdText.includes('redrob')) {
        rubricUsed = 'bundled-redrob';
      }
    }

    // Build Python command
    const scriptPath = join(process.cwd(), 'scripts', 'run_ranker.py');
    const pythonBin = process.env.PYTHON_BIN || 'python3';

    const args = [
      scriptPath,
      '--candidates', candidatesPath,
      '--jd', jdPath,
      '--out', outPath,
      '--top-n', String(topN),
    ];
    if (rubricUsed === 'llm-custom') {
      args.push('--rubric', rubricPath);
    }
    // Auto-detect embeddings file
    const embeddingsPath = join(process.cwd(), 'data', 'candidate_embeddings.npz');
    if (existsSync(embeddingsPath)) {
      args.push('--embeddings', embeddingsPath);
    }

    const progressLogs: string[] = [];
    const t0 = Date.now();

    const exitCode = await new Promise<number>((resolve, reject) => {
      const proc = spawn(pythonBin, args, {
        cwd: process.cwd(),
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
      });

      let stderrBuffer = '';

      proc.stdout.on('data', (data: Buffer) => {
        const text = data.toString('utf-8');
        for (const line of text.split('\n')) {
          if (!line.trim()) continue;
          try {
            const parsed = JSON.parse(line);
            if (parsed.msg) {
              progressLogs.push(parsed.msg);
            }
          } catch {
            // Not JSON — ignore
          }
        }
      });

      proc.stderr.on('data', (data: Buffer) => {
        stderrBuffer += data.toString('utf-8');
      });

      proc.on('error', (err) => {
        reject(new Error(`Failed to spawn python: ${err.message}`));
      });

      proc.on('close', (code) => {
        if (code !== 0) {
          reject(
            new Error(
              `Python ranker exited with code ${code}. stderr (last 1000 chars): ${stderrBuffer.slice(-1000)}`
            )
          );
        } else {
          resolve(code);
        }
      });
    });

    const elapsedSec = ((Date.now() - t0) / 1000).toFixed(1);

    // Read output CSV
    if (!existsSync(outPath)) {
      return NextResponse.json(
        { error: 'Ranker completed but no CSV was produced. Check server logs.' },
        { status: 500 }
      );
    }

    const csvContent = await readFile(outPath, 'utf-8');
    const csvSize = (await stat(outPath)).size;

    // Extract TOP5 preview
    let top5: unknown = null;
    for (const log of [...progressLogs].reverse()) {
      if (log.startsWith('TOP5: ')) {
        try {
          top5 = JSON.parse(log.slice(6));
        } catch {}
        break;
      }
    }

    const result: RankerResult = {
      ok: true,
      jobId,
      candidatesProcessed,
      elapsedSeconds: parseFloat(elapsedSec),
      csvSize,
      csv: csvContent,
      progressLogs,
      top5,
      rubricUsed,
    };

    return NextResponse.json(result);
  } catch (err: unknown) {
    console.error('[run-ranker] error:', err);
    const msg = err instanceof Error ? err.message : 'Unknown error';
    return NextResponse.json({ error: msg }, { status: 500 });
  } finally {
    // Cleanup working directory in the background
    if (workDir) {
      setTimeout(async () => {
        try {
          await rm(workDir!, { recursive: true, force: true });
        } catch {}
      }, 10000);
    }
  }
}
