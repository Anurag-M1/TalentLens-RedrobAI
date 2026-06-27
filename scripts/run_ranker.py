#!/usr/bin/env python3
"""
Server-side ranker script invoked by the Next.js /api/run-ranker endpoint.

Reads a candidates.jsonl file (any size) and a JD text, runs the hybrid ranker
(embedding-free fallback if embeddings file isn't provided), and writes the
submission CSV to the specified output path.

This is invoked as a subprocess by the Next.js API route so that:
  - The ranking happens in a separate process (no memory leak in the Node process)
  - It can stream-process arbitrarily large files
  - The 5-min CPU constraint is enforced naturally
  - The Node server stays responsive during long rankings

Usage (invoked by /api/run-ranker):
    python3 scripts/run_ranker.py \
        --candidates /tmp/upload_xxx/candidates.jsonl \
        --jd /tmp/upload_xxx/jd.txt \
        --out /tmp/upload_xxx/submission.csv \
        [--embeddings /path/to/embeddings.npz] \
        [--top-n 100]

Output: writes submission.csv to --out path, prints progress JSON to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Add this script's dir to path so we can import rank module
sys.path.insert(0, str(Path(__file__).parent))
from rank import (
    BUNDLED_JD,
    detect_honeypots,
    score_candidate_features,
    _generate_reasoning,
    write_submission_csv,
    load_candidates_index,
    HYBRID_WEIGHTS,
    MUST_HAVE_SKILL_GROUPS,
)


def load_custom_rubric(rubric_path: str) -> dict | None:
    """Load a custom rubric JSON produced by the LLM (parse-jd endpoint).

    Returns None if the file doesn't exist or is invalid.
    """
    p = Path(rubric_path)
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        progress(f"WARN: failed to load rubric from {rubric_path}: {e}")
        return None


def apply_custom_rubric(rubric: dict) -> None:
    """Override MUST_HAVE_SKILL_GROUPS in the rank module with LLM-extracted groups.

    This lets the ranker adapt to ANY JD — not just the bundled Redrob one.
    """
    global MUST_HAVE_SKILL_GROUPS
    import rank as rank_module

    custom_skills = rubric.get("mustHaveSkills", [])
    if not custom_skills:
        return

    # Convert LLM format to rank.py format (with weights)
    new_groups = []
    default_weights = [25.0, 20.0, 20.0, 20.0, 15.0]  # falls back to equal if >5 groups
    total_weight = 100.0
    n = len(custom_skills)
    for i, skill in enumerate(custom_skills):
        weight = default_weights[i] if i < len(default_weights) else (total_weight / n)
        new_groups.append({
            "name": skill.get("name", f"Skill Group {i+1}"),
            "weight": weight,
            "variants": [v.lower() for v in skill.get("variants", []) if v],
        })

    # Mutate the rank module's global
    rank_module.MUST_HAVE_SKILL_GROUPS = new_groups
    progress(f"Loaded custom rubric: {len(new_groups)} skill groups from LLM")
    for g in new_groups:
        progress(f"  - {g['name']} ({len(g['variants'])} variants)")


def progress(msg: str) -> None:
    """Print a progress message as JSON to stdout (parsed by the Next.js API route)."""
    print(json.dumps({"ts": time.time(), "msg": msg}), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Server-side ranker invoked by Next.js API")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--jd", required=True, help="Path to JD text file")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--embeddings", default=None, help="Optional pre-computed embeddings .npz")
    parser.add_argument("--rubric", default=None, help="Optional LLM-extracted rubric JSON")
    parser.add_argument("--top-n", type=int, default=100, help="Number of candidates in submission")
    parser.add_argument("--cg-k", type=int, default=1000, help="Candidate generation top-K")
    args = parser.parse_args()

    t_start = time.time()

    # Load custom rubric if provided (LLM-extracted)
    if args.rubric:
        rubric = load_custom_rubric(args.rubric)
        if rubric:
            apply_custom_rubric(rubric)
            # Re-import the updated groups for use below
            import rank as rank_module
            MUST_HAVE_SKILL_GROUPS[:] = rank_module.MUST_HAVE_SKILL_GROUPS

    # Load JD
    with open(args.jd, "r", encoding="utf-8") as f:
        jd_text = f.read().strip()
    if not jd_text:
        jd_text = BUNDLED_JD
    progress(f"Loaded JD ({len(jd_text)} chars)")

    # Load candidates
    progress(f"Loading candidates from {args.candidates}")
    candidates_by_id = load_candidates_index(args.candidates)
    n_candidates = len(candidates_by_id)
    progress(f"Loaded {n_candidates:,} candidates")

    # Honeypot detection
    progress("Detecting honeypots...")
    honeypot_ids = set()
    honeypot_flags_by_id = {}
    for cid, c in candidates_by_id.items():
        flags = detect_honeypots(c)
        if flags:
            honeypot_ids.add(cid)
            honeypot_flags_by_id[cid] = flags
    progress(f"Detected {len(honeypot_ids)} honeypots")

    # Embedding similarity (if embeddings available)
    embedding_sim_by_id = {}
    if args.embeddings and Path(args.embeddings).exists():
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError:
            progress("WARN: numpy/sentence-transformers not available, skipping embeddings")
            args.embeddings = None

    if args.embeddings and Path(args.embeddings).exists():
        progress(f"Loading embeddings from {args.embeddings}")
        data = np.load(args.embeddings, allow_pickle=True)
        emb_ids = list(data["candidate_ids"].astype(str))
        emb_array = data["embeddings"]
        emb_model_name = str(data["model_name"]) if "model_name" in data.files else "all-MiniLM-L6-v2"
        progress(f"Loaded {len(emb_ids):,} embeddings ({emb_array.shape}, model={emb_model_name})")

        progress(f"Loading model: {emb_model_name}")
        model = SentenceTransformer(emb_model_name)
        progress("Embedding JD...")
        jd_emb = model.encode([jd_text], normalize_embeddings=True, show_progress_bar=False)[0]

        progress("Computing cosine similarities...")
        sims = emb_array @ jd_emb
        for i, cid in enumerate(emb_ids):
            embedding_sim_by_id[cid] = float(sims[i])
        progress(f"Computed {len(sims):,} similarities (range {sims.min():.3f} to {sims.max():.3f})")

        # Top-K candidate generation
        top_k_indices = np.argsort(sims)[::-1][:args.cg_k]
        top_k_ids = [emb_ids[i] for i in top_k_indices]
        progress(f"Candidate generation: top {len(top_k_ids)} from embeddings")
    else:
        progress("No embeddings file — using all candidates (feature-only scoring)")
        top_k_ids = list(candidates_by_id.keys())

    # Stage 2: feature re-ranking
    progress(f"Re-ranking {len(top_k_ids):,} candidates with features...")
    results = []
    for i, cid in enumerate(top_k_ids):
        if cid not in candidates_by_id:
            continue
        candidate = candidates_by_id[cid]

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
        else:
            feats = score_candidate_features(candidate)
            embedding_sim = embedding_sim_by_id.get(cid, 0.0)

            emb_norm = max(0, min(1, embedding_sim))
            feat_norm = feats["feature_score"] / 100.0
            beh_norm = (feats["beh_score"] + 50) / 100.0

            final_score = (
                HYBRID_WEIGHTS["embedding"] * emb_norm
                + HYBRID_WEIGHTS["feature"] * feat_norm
                + HYBRID_WEIGHTS["behavioral"] * beh_norm
            ) * 100

            if "non-ML" in (feats.get("title_reason") or ""):
                final_score -= 25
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

        # Progress update every 5%
        if (i + 1) % max(1, len(top_k_ids) // 20) == 0:
            pct = (i + 1) * 100 // len(top_k_ids)
            progress(f"Re-ranking: {pct}% ({i+1:,}/{len(top_k_ids):,})")

    progress(f"Scored {len(results):,} candidates in {time.time()-t_start:.1f}s total")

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
    progress(f"Tier distribution: {tier_counts}")

    # Write CSV
    progress(f"Writing submission CSV to {args.out}")
    write_submission_csv(results, args.out, top_n=args.top_n)
    progress(f"Wrote {args.out} (top {args.top_n})")

    # Honeypot rate self-check
    top_100 = sorted(
        results,
        key=lambda r: (r.get("is_honeypot", False), -r.get("final_score", 0), r.get("candidate_id", "")),
    )[:args.top_n]
    honeypots_in_top = sum(1 for r in top_100 if r.get("is_honeypot"))
    honeypot_rate = honeypots_in_top / len(top_100) if top_100 else 0
    if honeypot_rate > 0.10:
        progress(f"WARN: honeypot rate in top {args.top_n} = {honeypot_rate*100:.1f}% — STAGE 3 DISQUALIFIER RISK (>10%)")
    else:
        progress(f"Honeypot rate in top {args.top_n}: {honeypots_in_top}/{len(top_100)} = {honeypot_rate*100:.1f}% (OK)")

    # Top 5 preview
    sorted_results = sorted(
        results,
        key=lambda r: (r.get("is_honeypot", False), -r.get("final_score", 0), r.get("candidate_id", "")),
    )
    top5 = []
    for i, r in enumerate(sorted_results[:5], 1):
        top5.append({
            "rank": i,
            "candidate_id": r["candidate_id"],
            "score": round(r["final_score"], 2),
            "embedding_sim": round(r.get("embedding_sim", 0), 3),
            "reasoning": r["reasoning"][:120] + "..." if len(r["reasoning"]) > 120 else r["reasoning"],
        })
    progress(f"TOP5: {json.dumps(top5)}")

    elapsed = time.time() - t_start
    progress(f"DONE in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
