import { NextRequest, NextResponse } from 'next/server';
import {
  parseJobDescription,
  isLlmConfigured,
  getConfiguredModel,
  RECOMMENDED_GROQ_MODELS,
} from '@/lib/recruit/llm';

export const runtime = 'nodejs';
export const maxDuration = 60;

export async function POST(req: NextRequest) {
  try {
    if (!isLlmConfigured()) {
      return NextResponse.json(
        {
          error:
            'GROQ_API_KEY is not set. Add it to .env (get one at https://console.groq.com/keys). The bundled Redrob JD works without an LLM — click "Skip LLM, use bundled rubric" instead.',
        },
        { status: 503 }
      );
    }

    const body = await req.json();
    const jd: string = body?.jd?.toString().trim() ?? '';
    const model: string | undefined = body?.model?.toString().trim() || undefined;

    if (jd.length < 30) {
      return NextResponse.json(
        { error: 'Job description too short. Please provide at least 30 characters.' },
        { status: 400 }
      );
    }
    if (jd.length > 12000) {
      return NextResponse.json(
        { error: 'Job description too long (max 12000 characters).' },
        { status: 400 }
      );
    }

    const { rubric, model: usedModel } = await parseJobDescription(jd, { model });
    return NextResponse.json({
      roleSpec: rubric,
      model: usedModel,
    });
  } catch (err: unknown) {
    console.error('[parse-jd] error:', err);
    const msg = err instanceof Error ? err.message : 'Unknown error';
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}

export async function GET() {
  return NextResponse.json({
    configured: isLlmConfigured(),
    model: getConfiguredModel(),
    defaultModel: 'openai/gpt-oss-120b',
    availableModels: RECOMMENDED_GROQ_MODELS,
  });
}
