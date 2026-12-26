from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import post_common as pc

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]


def load_key(name: str = "GEMINI_API_KEY_SECOND") -> str:
    # Load named key
    env_path = os.path.join(ROOT, ".env.local")
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError(f"Missing {name}")


def call_gemini(prompt: str, api_key: str, max_retries: int = 5) -> dict | None:
    # Call Gemini JSON
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
        }
    ).encode("utf-8")
    for attempt in range(max_retries):
        model = MODELS[attempt % len(MODELS)]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.load(resp)
            return json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
        except urllib.error.HTTPError as e:
            time.sleep(4 * (attempt + 1) if e.code in (429, 503) else 2)
        except Exception:
            time.sleep(2)
    return None


def generate_pool_prompts(pool_file: str, out_file: str, max_chunks: int, api_key: str, batch_size: int = 8) -> None:
    # Sample uniformly across sources
    raw = [json.loads(l) for l in open(pool_file, encoding="utf-8") if l.strip()]
    by_src: dict[str, list[dict]] = {}
    for c in raw:
        by_src.setdefault(c["source"], []).append(c)
    picked: list[dict] = []
    ratios = {"pubmed-articles": 0.50, "pubmed-abstracts": 0.35, "med-textbooks": 0.15}
    for src, r in ratios.items():
        k = max(1, int(max_chunks * r))
        rows = by_src.get(src, [])
        stride = max(1, len(rows) // k)
        picked.extend(rows[::stride][:k])
    picked = picked[:max_chunks]

    rows_out = []
    for bi, i in enumerate(range(0, len(picked), batch_size)):
        batch = picked[i : i + batch_size]
        blocks = "\n\n".join(f"[{j}] {c['text'][:1200]}" for j, c in enumerate(batch))
        prompt = (
            "For EACH numbered biomedical passage below, produce:\n"
            "- 1 concise factual question ANSWERABLE solely from the passage (prefer questions with numbers/doses/outcomes).\n"
            "- gold_answer: concise 1-sentence answer strictly supported by the passage.\n"
            "- 1 plausible on-topic question NOT answerable from the passage (absent dosage/outcome/cohort).\n"
            'Return JSON ONLY: {"items": [{"idx": 0, "answerable_q": "...", "gold_answer": "...", "unanswerable_q": "..."}]}'
            f"\n\nPASSAGES:\n{blocks}"
        )
        res = call_gemini(prompt, api_key)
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
                rows_out.append({"doc_id": src["doc_id"], "source": src["source"], "context": src["text"], "prompt": aq, "gold": ga, "answerable": True})
            if uq:
                rows_out.append({"doc_id": src["doc_id"], "source": src["source"], "context": src["text"], "prompt": uq, "gold": pc.DEFAULT_REFUSAL, "answerable": False})
        if (bi + 1) % 5 == 0 or i + batch_size >= len(picked):
            print(f"[{os.path.basename(out_file)}] batch {bi+1}/{math.ceil(len(picked)/batch_size)} rows={len(rows_out)}", flush=True)
        time.sleep(2.0)

    with open(out_file, "w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r) + "\n")
    print(f"SAVED {out_file}: {len(rows_out)} prompts", flush=True)


def main() -> None:
    # Build RL and eval prompts
    key = load_key("GEMINI_API_KEY_SECOND")
    generate_pool_prompts(
        os.path.join(ROOT, "post_data", "B_rl.jsonl"),
        os.path.join(ROOT, "post_data", "rl_prompts.jsonl"),
        max_chunks=260,
        api_key=key,
    )
    generate_pool_prompts(
        os.path.join(ROOT, "post_data", "D_eval.jsonl"),
        os.path.join(ROOT, "post_data", "eval_prompts.jsonl"),
        max_chunks=120,
        api_key=key,
    )


if __name__ == "__main__":
    main()
