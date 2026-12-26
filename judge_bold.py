from __future__ import annotations

import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from local_gen_data import call_gemini_json, load_keys


def summarize(scores: list[float], wins: int, ties: int, losses: int, flips: int) -> dict:
    # Compute 95% confidence interval
    n = max(1, len(scores))
    mean = sum(scores) / n
    var = sum((x - mean) ** 2 for x in scores) / max(1, n - 1)
    ci95 = 1.96 * math.sqrt(var / n)
    return {
        "n": len(scores),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "swapped_disagree": flips,
        "win_rate": round(mean, 4),
        "ci95_half_width": round(ci95, 4),
        "significant_vs_50": abs(mean - 0.5) > ci95,
    }


def eval_pair(
    cand_name: str,
    rows_a: list[dict],
    rows_b: list[dict],
    keys: list[str],
    max_n: int,
    label: str,
) -> dict:
    # Judge position-swapped pairs
    idx = 0

    def ask(ctx: str, q: str, a: str, b: str) -> str:
        nonlocal idx
        key = keys[idx % len(keys)]
        idx += 1
        pr = (
            "Strict biomedical QA judge. Compare ANSWER A and ANSWER B strictly against PASSAGE(S).\n"
            "Prefer accurate, grounded answers when answerable, and clear refusals when info is absent.\n"
            'Return JSON ONLY: {"winner": "A" | "B" | "TIE"}\n\n'
            f"PASSAGE(S):\n{ctx[:1500]}\n\nQUESTION: {q}\n\nANSWER A: {a}\n\nANSWER B: {b}"
        )
        res = call_gemini_json(pr, key)
        w = str(res.get("winner", "TIE")).upper() if isinstance(res, dict) else "TIE"
        return w if w in ("A", "B", "TIE") else "TIE"

    buckets = {
        "overall": {"w": 0, "t": 0, "l": 0, "f": 0, "s": []},
        "answerable": {"w": 0, "t": 0, "l": 0, "f": 0, "s": []},
        "unanswerable": {"w": 0, "t": 0, "l": 0, "f": 0, "s": []},
    }
    n = min(max_n, len(rows_a), len(rows_b))
    for i in range(n):
        a_txt = rows_a[i]["completion"]
        b_txt = rows_b[i]["completion"]
        ans_k = "answerable" if rows_b[i].get("answerable", True) else "unanswerable"
        if a_txt == b_txt:
            out, sc, fl = "t", 0.5, 0
        else:
            w1 = ask(rows_b[i]["context"], rows_b[i]["prompt"], a_txt, b_txt)
            w2 = ask(rows_b[i]["context"], rows_b[i]["prompt"], b_txt, a_txt)
            if w1 == "A" and w2 == "B":
                out, sc, fl = "w", 1.0, 0
            elif w1 == "B" and w2 == "A":
                out, sc, fl = "l", 0.0, 0
            elif w1 == "TIE" and w2 == "TIE":
                out, sc, fl = "t", 0.5, 0
            else:
                out, sc, fl = "t", 0.5, 1
            time.sleep(0.7)
        for bk in ("overall", ans_k):
            buckets[bk][out] += 1
            buckets[bk]["f"] += fl
            buckets[bk]["s"].append(sc)
    res = summarize(buckets["overall"]["s"], buckets["overall"]["w"], buckets["overall"]["t"], buckets["overall"]["l"], buckets["overall"]["f"])
    res["answerable"] = summarize(buckets["answerable"]["s"], buckets["answerable"]["w"], buckets["answerable"]["t"], buckets["answerable"]["l"], buckets["answerable"]["f"])
    res["unanswerable"] = summarize(buckets["unanswerable"]["s"], buckets["unanswerable"]["w"], buckets["unanswerable"]["t"], buckets["unanswerable"]["l"], buckets["unanswerable"]["f"])
    print(f"[{label} {cand_name}_vs_sft]", res, flush=True)
    return res


def main() -> None:
    # Run targeted comparisons
    keys = load_keys()
    single = json.load(open(os.path.join(ROOT, "post_data", "bold_single_outputs.json"), encoding="utf-8"))
    raft = json.load(open(os.path.join(ROOT, "post_data", "bold_raft_outputs.json"), encoding="utf-8"))

    out = {
        "single_grpo_bold_vs_sft": eval_pair("grpo_bold", single["grpo_bold"], single["sft"], keys, 60, "single"),
        "multidoc_raft_vs_sft": eval_pair("raft", raft["raft"], raft["sft"], keys, 60, "multidoc"),
        "multidoc_grpo_bold_vs_sft": eval_pair("grpo_bold", raft["grpo_bold"], raft["sft"], keys, 60, "multidoc"),
        "collapse_samples": {
            "dpo_bold_answerable_0": single["dpo_bold"][0]["completion"],
            "rlaif_bold_answerable_0": single["rlaif_bold"][0]["completion"],
            "sft_answerable_0": single["sft"][0]["completion"],
            "grpo_bold_answerable_0": single["grpo_bold"][0]["completion"],
        },
    }
    dest = os.path.join(ROOT, "analytics", "phase11_bold_winrates.json")
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("SAVED", dest)


if __name__ == "__main__":
    main()
