from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]


def load_second_key() -> str:
    # Load second key
    env_path = os.path.join(ROOT, ".env.local")
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("GEMINI_API_KEY_SECOND="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("Missing GEMINI_API_KEY_SECOND")


def call_gemini(prompt: str, api_key: str, max_retries: int = 5) -> dict | None:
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
            return json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
        except urllib.error.HTTPError as e:
            time.sleep(4 * (attempt + 1) if e.code in (429, 503) else 2)
        except Exception:
            time.sleep(2)
    return None


def main() -> None:
    # Generate Pool A part 2
    api_key = load_second_key()
    pool_path = os.path.join(ROOT, "post_data", "A_sft.jsonl")
    out_path = os.path.join(ROOT, "post_data", "sft_raw_part2.jsonl")
    chunks = [json.loads(l) for l in open(pool_path, encoding="utf-8") if l.strip()][1600:2400]
    done: set[str] = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                done.add(json.loads(l).get("chunk_id", ""))
    todo = [c for c in chunks if c["chunk_id"] not in done]
    print(f"[part2] total={len(chunks)} todo={len(todo)} (abstracts+textbooks)", flush=True)
    batch_size = 8
    written_total = 0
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
            res = call_gemini(prompt, api_key)
            items = res.get("items", []) if isinstance(res, dict) else []
            w = 0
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
                    fout.write(
                        json.dumps(
                            {
                                "chunk_id": src["chunk_id"],
                                "doc_id": src["doc_id"],
                                "source": src["source"],
                                "context": src["text"],
                                "question": q,
                                "answer": a,
                                "answerable": bool(p.get("answerable", True)),
                            }
                        )
                        + "\n"
                    )
                    w += 1
            fout.flush()
            written_total += w
            if ((i // batch_size) + 1) % 5 == 0 or i + batch_size >= len(todo):
                print(f"  [part2] batch {(i//batch_size)+1}/{math.ceil(len(todo)/batch_size)} +{w} (total +{written_total})", flush=True)
            time.sleep(2.0)


if __name__ == "__main__":
    main()
