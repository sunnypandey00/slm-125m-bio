from __future__ import annotations

import json
import math
import os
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


def load_keys() -> list[str]:
    # Load second key
    env_path = os.path.join(ROOT, ".env.local")
    keys: list[str] = []
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("GEMINI_API_KEY_SECOND="):
                v = line.split("=", 1)[1].strip()
                if v:
                    keys.append(v)
    if not keys:
        raise RuntimeError("Missing GEMINI_API_KEY_SECOND")
    return keys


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


def main(max_chunks: int = 300, batch_size: int = 6) -> None:
    # Generate multitask instructions
    keys = load_keys()
    pool_path = os.path.join(ROOT, "post_data", "A_sft.jsonl")
    out_path = os.path.join(ROOT, "post_data", "sft_instruct.jsonl")
    all_chunks = [json.loads(l) for l in open(pool_path, encoding="utf-8") if l.strip()]

    # Sample uniformly across sources
    by_src: dict[str, list[dict]] = {}
    for c in all_chunks:
        by_src.setdefault(c["source"], []).append(c)
    picked: list[dict] = []
    targets = {"pubmed-articles": 150, "pubmed-abstracts": 105, "med-textbooks": 45}
    for src, k in targets.items():
        rows = by_src.get(src, [])
        stride = max(1, len(rows) // max(1, k))
        picked.extend(rows[::stride][:k])
    picked = picked[:max_chunks]

    done: set[str] = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                done.add(json.loads(l).get("chunk_id", ""))
    todo = [c for c in picked if c["chunk_id"] not in done]
    print(f"[instruct] total={len(picked)} todo={len(todo)} (4 tasks/chunk -> ~{len(picked)*4} rows)", flush=True)

    written_total = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for bi, i in enumerate(range(0, len(todo), batch_size)):
            batch = todo[i : i + batch_size]
            api_key = keys[bi % len(keys)]
            blocks = "\n\n".join(f"[{j}] {c['text'][:1200]}" for j, c in enumerate(batch))
            prompt = (
                "You create grounded multi-task biomedical instruction-tuning data.\n"
                "For EACH numbered passage below, write 4 DIVERSE instruction-response pairs strictly grounded in that passage:\n"
                "1. task='summarize': Ask for a concise 2-sentence summary of the passage.\n"
                "2. task='bullets': Ask for 3 concise bullet points of the key findings/facts.\n"
                "3. task='json': Ask to extract key structured fields (e.g. topic, entities, numbers_or_findings) as valid compact JSON string.\n"
                "4. task='explain': Ask to explain the main concept/finding in clear plain English for a student (2 sentences).\n"
                "Return JSON ONLY: "
                '{"items": [{"idx": 0, "pairs": [{"task": "summarize", "question": "...", "answer": "..."}]}]}\n\n'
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
                    a = p.get("answer", "")
                    if isinstance(a, (dict, list)):
                        a = json.dumps(a)
                    a = str(a).strip()
                    if not q or not a:
                        continue
                    fout.write(
                        json.dumps(
                            {
                                "chunk_id": src["chunk_id"],
                                "doc_id": src["doc_id"],
                                "source": src["source"],
                                "task": str(p.get("task", "instruct")),
                                "context": src["text"],
                                "question": q,
                                "answer": a,
                                "answerable": True,
                            }
                        )
                        + "\n"
                    )
                    w += 1
            fout.flush()
            written_total += w
            if (bi + 1) % 5 == 0 or i + batch_size >= len(todo):
                print(f"  [instruct] batch {bi+1}/{math.ceil(len(todo)/batch_size)} +{w} (total +{written_total})", flush=True)
            time.sleep(2.0)


if __name__ == "__main__":
    main()
