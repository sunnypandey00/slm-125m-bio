from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

# Add local path
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import post_common as pc

# Model priority chain
MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]


def load_keys() -> list[str]:
    # Load Gemini keys
    keys: list[str] = []
    env_path = os.path.join(ROOT, ".env.local")
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("GEMINI_API_KEY=") or line.startswith("GEMINI_API_KEY_SECOND="):
                val = line.split("=", 1)[1].strip()
                if val:
                    keys.append(val)
    if not keys:
        raise RuntimeError("Missing GEMINI_API_KEY")
    return keys


def load_key() -> str:
    # Load Gemini key
    return load_keys()[0]


def call_gemini_json(prompt: str, api_key: str, max_retries: int = 5) -> dict | list | None:
    # Call Gemini JSON
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4},
        }
    ).encode("utf-8")

    for attempt in range(max_retries):
        model = MODELS[attempt % len(MODELS)]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.load(resp)
            txt = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(txt)
        except urllib.error.HTTPError as e:
            wait = 4 * (attempt + 1) if e.code in (429, 503) else 2
            time.sleep(wait)
        except Exception:
            time.sleep(2)
    return None


def gen_sft(
    pool_path: str = os.path.join(ROOT, "post_data", "A_sft.jsonl"),
    out_path: str = os.path.join(ROOT, "post_data", "sft_raw.jsonl"),
    batch_size: int = 8,
    max_chunks: int = 1600,
    delay_sec: float = 2.0,
) -> None:
    # Generate batched SFT
    api_key = load_key()
    chunks = [json.loads(l) for l in open(pool_path, encoding="utf-8") if l.strip()][:max_chunks]
    done_ids: set[str] = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                done_ids.add(json.loads(l).get("chunk_id", ""))

    todo = [c for c in chunks if c["chunk_id"] not in done_ids]
    print(f"[gen_sft] total={len(chunks)} todo={len(todo)} batch={batch_size}", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    total_written = 0

    with open(out_path, "a", encoding="utf-8") as fout:
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            blocks = "\n\n".join(f"[{j}] {c['text'][:1250]}" for j, c in enumerate(batch))
            prompt = (
                "You create grounded biomedical Q&A training data.\n"
                "For EACH numbered passage below, generate:\n"
                "- 4 concise Q&A pairs (1-2 sentences) ANSWERABLE SOLELY from that passage.\n"
                "- 1 plausible on-topic question NOT answerable from that passage, whose answer is "
                "'The provided context does not contain enough information to answer this question.'\n"
                "Vary question types (mechanisms, doses, outcomes, numbers, definitions).\n"
                'Return JSON ONLY: {"items": [{"idx": 0, "pairs": [{"question": "...", "answer": "...", "answerable": true}]}]}\n\n'
                f"PASSAGES:\n{blocks}"
            )
            res = call_gemini_json(prompt, api_key)
            items = res.get("items", []) if isinstance(res, dict) else []
            written = 0
            for it in items:
                idx = it.get("idx")
                if not isinstance(idx, int) or idx < 0 or idx >= len(batch):
                    continue
                src = batch[idx]
                for p in it.get("pairs", []):
                    q = str(p.get("question", "")).strip()
                    a = str(p.get("answer", "")).strip()
                    if not q or not a:
                        continue
                    rec = {
                        "chunk_id": src["chunk_id"],
                        "doc_id": src["doc_id"],
                        "source": src["source"],
                        "context": src["text"],
                        "question": q,
                        "answer": a,
                        "answerable": bool(p.get("answerable", True)),
                    }
                    fout.write(json.dumps(rec) + "\n")
                    written += 1
            fout.flush()
            total_written += written
            if ((i // batch_size) + 1) % 5 == 0 or i + batch_size >= len(todo):
                print(f"  batch {(i // batch_size) + 1}/{math.ceil(len(todo)/batch_size)} +{written} (total +{total_written})", flush=True)
            time.sleep(delay_sec)


def gen_prompts(pool_path: str, out_path: str, max_chunks: int = 320, batch_size: int = 8) -> None:
    # Generate pool prompts
    api_key = load_key()
    chunks = [json.loads(l) for l in open(pool_path, encoding="utf-8") if l.strip()][:max_chunks]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        blocks = "\n\n".join(f"[{j}] {c['text'][:1200]}" for j, c in enumerate(batch))
        prompt = (
            "For EACH numbered biomedical passage below, produce:\n"
            "- 1 concise factual question ANSWERABLE solely from the passage (prefer questions with numbers/doses/outcomes).\n"
            "- 1 plausible on-topic question NOT answerable from the passage (absent dosage/outcome/population).\n"
            'Return JSON ONLY: {"items": [{"idx": 0, "answerable_q": "...", "gold_answer": "...", "unanswerable_q": "..."}]}'
            f"\n\nPASSAGES:\n{blocks}"
        )
        res = call_gemini_json(prompt, api_key)
        items = res.get("items", []) if isinstance(res, dict) else []
        for it in items:
            idx = it.get("idx")
            if not isinstance(idx, int) or idx < 0 or idx >= len(batch):
                continue
            src = batch[idx]
            aq = str(it.get("answerable_q", "")).strip()
            ga = str(it.get("gold_answer", "")).strip()
            uq = str(it.get("unanswerable_q", "")).strip()
            if aq and ga:
                rows.append({"doc_id": src["doc_id"], "source": src["source"], "context": src["text"], "prompt": aq, "gold": ga, "answerable": True})
            if uq:
                rows.append({"doc_id": src["doc_id"], "source": src["source"], "context": src["text"], "prompt": uq, "gold": pc.DEFAULT_REFUSAL, "answerable": False})
        time.sleep(2.0)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"[gen_prompts] saved {len(rows)} prompts -> {out_path}")


def _corrupt_answer(ans: str, rng: random.Random) -> str | None:
    # Synthesize hard negative
    nums = list(re.finditer(r"\b(\d+(?:\.\d+)?)\b", ans))
    if nums:
        m = rng.choice(nums)
        val = float(m.group(1))
        fake = str(round(val * rng.choice([0.5, 1.8, 2.5]) + 1.0, 1)) if "." in m.group(1) else str(max(1, int(val + rng.choice([3, 7, 15]))))
        return ans[: m.start()] + fake + ans[m.end() :]
    swaps = [
        ("increased", "decreased"),
        ("decreased", "increased"),
        ("higher", "lower"),
        ("lower", "higher"),
        ("significant", "no significant"),
        ("effective", "ineffective"),
        ("positive", "negative"),
        ("negative", "positive"),
    ]
    for a, b in swaps:
        if re.search(rf"\b{a}\b", ans, re.IGNORECASE):
            return re.sub(rf"\b{a}\b", b, ans, count=1, flags=re.IGNORECASE)
    return None


def judge_rl(
    samples_path: str = os.path.join(ROOT, "post_data", "rl_samples.jsonl"),
    out_path: str = os.path.join(ROOT, "post_data", "prefs.jsonl"),
) -> None:
    # Judge preference pairs
    api_key = load_key()
    rows = [json.loads(l) for l in open(samples_path, encoding="utf-8") if l.strip()]
    rng = random.Random(7)
    prefs = []
    stats = {"total": len(rows), "rlaif_kept": 0, "swapped_disagree": 0, "identical": 0, "contrast_added": 0}

    def pick_winner(ctx: str, q: str, a: str, b: str) -> str:
        pr = (
            "You are a strict biomedical judge. Given the PASSAGE and QUESTION, pick which answer "
            "is more faithful, accurate, and appropriately refuses if the passage lacks the answer.\n"
            'Return JSON ONLY: {"winner": "A" | "B" | "TIE"}\n\n'
            f"PASSAGE:\n{ctx[:1100]}\n\nQUESTION: {q}\n\nANSWER A: {a}\n\nANSWER B: {b}"
        )
        res = call_gemini_json(pr, api_key)
        w = str(res.get("winner", "TIE")).upper() if isinstance(res, dict) else "TIE"
        return w if w in ("A", "B", "TIE") else "TIE"

    # Judge subset on-policy
    for i, r in enumerate(rows[:150]):
        sa, sb = r.get("sample_a", ""), r.get("sample_b", "")
        if not sa or not sb or sa == sb:
            stats["identical"] += 1
            continue
        w1 = pick_winner(r["context"], r["prompt"], sa, sb)
        w2 = pick_winner(r["context"], r["prompt"], sb, sa)
        if w1 == "A" and w2 == "B":
            prefs.append({"context": r["context"], "prompt": r["prompt"], "chosen": sa, "rejected": sb, "source": "rlaif", "doc_id": r["doc_id"]})
            stats["rlaif_kept"] += 1
        elif w1 == "B" and w2 == "A":
            prefs.append({"context": r["context"], "prompt": r["prompt"], "chosen": sb, "rejected": sa, "source": "rlaif", "doc_id": r["doc_id"]})
            stats["rlaif_kept"] += 1
        else:
            stats["swapped_disagree"] += 1
        if (i + 1) % 25 == 0:
            print(f"[judge_rl] {i+1}/150 stats={stats}", flush=True)
        time.sleep(2.5)

    # Add synthetic contrasts
    for r in rows:
        gold = r.get("gold", "")
        if not gold:
            continue
        if r.get("answerable", True):
            bad = _corrupt_answer(gold, rng)
            if bad and bad != gold:
                prefs.append({"context": r["context"], "prompt": r["prompt"], "chosen": gold, "rejected": bad, "source": "contrast", "doc_id": r["doc_id"]})
                stats["contrast_added"] += 1
        else:
            bad = r.get("sample_a", "")
            if bad and not pc.is_refusal(bad):
                prefs.append({"context": r["context"], "prompt": r["prompt"], "chosen": gold, "rejected": bad, "source": "contrast_refusal", "doc_id": r["doc_id"]})
                stats["contrast_added"] += 1

    with open(out_path, "w", encoding="utf-8") as fh:
        for p in prefs:
            fh.write(json.dumps(p) + "\n")
    with open(os.path.join(ROOT, "analytics", "phase7_curation.json"), "w", encoding="utf-8") as fh:
        json.dump({**stats, "final_prefs": len(prefs)}, fh, indent=2)
    print("JUDGE RL DONE:", stats, "final_prefs=", len(prefs))


def _summarize_scores(scores: list[float], wins: int, ties: int, losses: int, disagree: int) -> dict:
    # Compute confidence interval
    n = max(1, len(scores))
    mean = sum(scores) / n
    var = sum((x - mean) ** 2 for x in scores) / max(1, n - 1)
    ci95 = 1.96 * math.sqrt(var / n)
    return {
        "n": len(scores),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "swapped_disagree": disagree,
        "win_rate": round(mean, 4),
        "ci95_half_width": round(ci95, 4),
        "significant_vs_50": abs(mean - 0.5) > ci95,
    }


def judge_eval(
    outputs_path: str = os.path.join(ROOT, "post_data", "eval_outputs_for_judge.json"),
    max_n: int = 60,
) -> None:
    # Score pairwise winrates
    keys = load_keys()
    outs = json.load(open(outputs_path, encoding="utf-8"))
    if "sft" not in outs:
        print("No sft baseline in outputs")
        return
    base_rows = outs["sft"][:max_n]
    winrates: dict[str, dict] = {}
    call_idx = 0

    def judge_pair(ctx: str, q: str, a: str, b: str) -> str:
        nonlocal call_idx
        key = keys[call_idx % len(keys)]
        call_idx += 1
        pr = (
            "Strict biomedical QA judge. Compare ANSWER A and ANSWER B strictly against PASSAGE.\n"
            "Score which is more accurate, grounded, and correctly refuses if info is absent.\n"
            'Return JSON ONLY: {"winner": "A" | "B" | "TIE"}\n\n'
            f"PASSAGE:\n{ctx[:1100]}\n\nQUESTION: {q}\n\nANSWER A: {a}\n\nANSWER B: {b}"
        )
        res = call_gemini_json(pr, key)
        w = str(res.get("winner", "TIE")).upper() if isinstance(res, dict) else "TIE"
        return w if w in ("A", "B", "TIE") else "TIE"

    delay = 0.8 if len(keys) > 1 else 2.2
    for model_name, rows in outs.items():
        if model_name == "sft":
            continue
        buckets = {
            "overall": {"w": 0, "t": 0, "l": 0, "d": 0, "s": []},
            "answerable": {"w": 0, "t": 0, "l": 0, "d": 0, "s": []},
            "unanswerable": {"w": 0, "t": 0, "l": 0, "d": 0, "s": []},
        }
        for i in range(min(len(base_rows), len(rows))):
            a_txt = rows[i]["completion"]
            b_txt = base_rows[i]["completion"]
            ans_key = "answerable" if base_rows[i].get("answerable", True) else "unanswerable"
            if a_txt == b_txt:
                outcome, sc, dis = "t", 0.5, 0
            else:
                w1 = judge_pair(base_rows[i]["context"], base_rows[i]["prompt"], a_txt, b_txt)
                w2 = judge_pair(base_rows[i]["context"], base_rows[i]["prompt"], b_txt, a_txt)
                if w1 == "A" and w2 == "B":
                    outcome, sc, dis = "w", 1.0, 0
                elif w1 == "B" and w2 == "A":
                    outcome, sc, dis = "l", 0.0, 0
                elif w1 == "TIE" and w2 == "TIE":
                    outcome, sc, dis = "t", 0.5, 0
                else:
                    outcome, sc, dis = "t", 0.5, 1
                time.sleep(delay)
            for bk in ("overall", ans_key):
                buckets[bk][outcome] += 1
                buckets[bk]["d"] += dis
                buckets[bk]["s"].append(sc)
        entry = _summarize_scores(
            buckets["overall"]["s"],
            buckets["overall"]["w"],
            buckets["overall"]["t"],
            buckets["overall"]["l"],
            buckets["overall"]["d"],
        )
        entry["answerable"] = _summarize_scores(
            buckets["answerable"]["s"],
            buckets["answerable"]["w"],
            buckets["answerable"]["t"],
            buckets["answerable"]["l"],
            buckets["answerable"]["d"],
        )
        entry["unanswerable"] = _summarize_scores(
            buckets["unanswerable"]["s"],
            buckets["unanswerable"]["w"],
            buckets["unanswerable"]["t"],
            buckets["unanswerable"]["l"],
            buckets["unanswerable"]["d"],
        )
        winrates[f"{model_name}_vs_sft"] = entry
        print(f"[winrate] {model_name}_vs_sft:", entry, flush=True)

    with open(os.path.join(ROOT, "analytics", "phase9_winrates.json"), "w", encoding="utf-8") as fh:
        json.dump(winrates, fh, indent=2)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "sft":
        gen_sft(max_chunks=int(sys.argv[2]) if len(sys.argv) > 2 else 1600)
    elif mode == "prompts":
        gen_prompts(sys.argv[2], sys.argv[3], max_chunks=int(sys.argv[4]) if len(sys.argv) > 4 else 260)
    elif mode == "judge_rl":
        judge_rl()
    elif mode == "judge_eval":
        judge_eval(max_n=int(sys.argv[2]) if len(sys.argv) > 2 else 80)
