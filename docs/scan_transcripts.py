from __future__ import annotations

import os
import re

import fitz

PDF_PATH = r"C:\Users\mesun\Desktop\slm_assets\Vizuara-SLM-Bootcamp-Book.pdf"
OUT_PATH = r"C:\Users\mesun\.gemini\antigravity-cli\brain\ffa12466-12ee-46b3-9d16-60822819a85c\scratch\transcript_hits.txt"

# Transcript page ranges
SESSIONS = [
    ("S1_Transformers", 845, 877),
    ("S2_Data_Tokenizer", 878, 908),
    ("S3_Pretraining", 909, 940),
    ("S4_Finetuning", 941, 972),
    ("S5_RLHF_DPO", 973, 996),
    ("S6_RAG_RAFT_Evals", 997, 1024),
    ("S8_Deploy", 1025, 1048),
]

# Gotcha trigger patterns
PAT = re.compile(
    r"\b("
    r"mistake|accidentally|inadvertent|wrong|didn't work|did not work|"
    r"failed|failure|bug|issue which i|problem i faced|biggest problem|"
    r"gotcha|watch out|be careful|i forgot|overfit|hallucinat|leak|"
    r"no difference|did nothing|marginal improvement|not trust|"
    r"do not trust|don't trust|wasted|blew up|crash|oom|out of memory|"
    r"expensive|charged|should have|next time|lesson"
    r")\b",
    re.IGNORECASE,
)


def main() -> None:
    # Scan all transcripts
    doc = fitz.open(PDF_PATH)
    lines: list[str] = []
    for name, p_start, p_end in SESSIONS:
        text = "\n".join(doc[p].get_text() for p in range(p_start - 1, min(p_end, len(doc))))
        text = re.sub(r"\s+", " ", text)
        hits = []
        last_end = -1
        for m in PAT.finditer(text):
            if m.start() < last_end + 350:
                continue
            lo = max(0, m.start() - 180)
            hi = min(len(text), m.end() + 260)
            snippet = text[lo:hi].strip()
            ts_m = re.findall(r"\[\d+:\d{2}:\d{2}\]", text[max(0, m.start() - 1500) : m.start()])
            ts = ts_m[-1] if ts_m else "?"
            hits.append((ts, m.group(0), snippet))
            last_end = m.end()
        lines.append(f"\n==================== {name} ({len(hits)} hits) ====================\n")
        for ts, kw, snip in hits:
            lines.append(f"[{ts} | kw={kw}] {snip}\n")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"Wrote {OUT_PATH} ({len(lines)} lines)")
    for name, p_start, p_end in SESSIONS:
        print(f"  {name}: p.{p_start}-{p_end}")


if __name__ == "__main__":
    main()
