from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYTICS = os.path.join(ROOT, "analytics")
POST_DATA = os.path.join(ROOT, "post_data")
OUT_PATH = os.path.join(ROOT, "web", "public", "data", "slm_data.json")


def read_json(name: str) -> dict:
    # Read JSON file
    with open(os.path.join(ANALYTICS, name), encoding="utf-8") as fh:
        return json.load(fh)


def read_jsonl(name: str) -> list[dict]:
    # Read JSONL file
    with open(os.path.join(ANALYTICS, name), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_bundle() -> dict:
    # Load analytics files
    phase1 = read_json("phase1_clean.json")
    phase2 = read_json("phase2_dedup.json")
    phase3 = read_json("phase3_tokenizer.json")
    phase4 = read_json("phase4_tokenize.json")
    p5_raw = read_jsonl("phase5_metrics.jsonl")
    p5_samples = read_jsonl("phase5_samples.jsonl")
    p6_data = read_json("phase6_sft_data.json")
    p6_train = read_json("phase6_sft_train.json")
    p7_cur = read_json("phase7_curation.json")
    p7_dpo = read_json("phase7a_dpo.json")
    p7_grpo = read_json("phase7b_grpo.json")
    p7_rlaif = read_json("phase7c_rlaif.json")
    p8_data = read_json("phase8_raft_data.json")
    p8_train = read_json("phase8_raft_train.json")
    p9_evals = read_json("phase9_evals.json")
    p9_win = read_json("phase9_winrates.json")
    p11_evals = read_json("phase11_bold_evals.json")
    p11_win = read_json("phase11_bold_winrates.json")
    p11_dpo = read_json("phase11_dpo_bold.json")
    p11_grpo = read_json("phase11_grpo_bold.json")
    p11_rlaif = read_json("phase11_rlaif_bold.json")
    pools = read_json("post_pools_audit.json")

    train_pts = [r for r in p5_raw if r.get("event") == "train"]
    train_curve = [
        {
            "step": r["step"],
            "epoch": r["epoch"],
            "tokens_m": round(r["tokens"] / 1e6, 1),
            "loss": round(r["train_loss"], 4),
            "lr": r["lr"],
            "grad_norm": round(r.get("grad_norm", 0.0), 4),
            "tps": round(r.get("tokens_per_sec", 0.0) / 1e6, 3),
        }
        for i, r in enumerate(train_pts)
        if i % 4 == 0 or i == len(train_pts) - 1
    ]
    eval_curve = [
        {
            "step": r["step"],
            "epoch": r["epoch"],
            "tokens_m": round(r["tokens"] / 1e6, 1),
            "val_loss": round(r["val_loss"], 4),
            "val_ppl": round(r["val_ppl"], 3),
        }
        for r in p5_raw
        if r.get("event") == "eval"
    ]

    # Sample nine-model completions
    bold_single_path = os.path.join(POST_DATA, "bold_single_outputs.json")
    bold_raft_path = os.path.join(POST_DATA, "bold_raft_outputs.json")
    recorded_examples: list[dict] = []
    if os.path.exists(bold_single_path):
        outs = json.load(open(bold_single_path, encoding="utf-8"))
        ref = outs.get("sft", [])
        for idx in [0, 1, 2, 4]:
            if idx >= len(ref):
                continue
            item = {
                "id": f"single-{idx}",
                "mode": "Single passage",
                "prompt": ref[idx]["prompt"],
                "context": ref[idx]["context"],
                "answerable": bool(ref[idx]["answerable"]),
                "outputs": {k: rows[idx]["completion"] for k, rows in outs.items() if idx < len(rows)},
            }
            recorded_examples.append(item)
    if os.path.exists(bold_raft_path):
        routs = json.load(open(bold_raft_path, encoding="utf-8"))
        rref = routs.get("raft", [])
        for idx in [0, 1]:
            if idx >= len(rref):
                continue
            recorded_examples.append(
                {
                    "id": f"multidoc-{idx}",
                    "mode": "4-passage RAFT",
                    "prompt": rref[idx]["prompt"],
                    "context": rref[idx]["context"],
                    "answerable": bool(rref[idx]["answerable"]),
                    "outputs": {k: rows[idx]["completion"] for k, rows in routs.items() if idx < len(rows)},
                }
            )

    cost_ledger = [
        {"stage": "Phases 0–4 data prep", "day": "Dec 25", "hw": "CPU shards", "usd": 1.05, "kind": "pretrain"},
        {"stage": "Tokenize finish & audit", "day": "Dec 26", "hw": "CPU + smoke", "usd": 0.22, "kind": "pretrain"},
        {"stage": "Pretrain epoch 1", "day": "Dec 26", "hw": "8×H100 (17m48s)", "usd": 10.09, "kind": "pretrain"},
        {"stage": "Pretrain epoch 2", "day": "Dec 26", "hw": "8×H100 (17m42s)", "usd": 10.02, "kind": "pretrain"},
        {"stage": "Grounded SFT", "day": "Dec 26", "hw": "4×H100 (2m24s)", "usd": 0.62, "kind": "post"},
        {"stage": "True RAFT", "day": "Dec 26", "hw": "4×H100 (2m01s)", "usd": 0.51, "kind": "post"},
        {"stage": "Bold RL + multi-doc eval", "day": "Dec 26", "hw": "1×H100 (8m14s)", "usd": 0.70, "kind": "eval"},
        {"stage": "Six-model eval suite", "day": "Dec 26", "hw": "1×H100 (4m24s)", "usd": 0.30, "kind": "eval"},
        {"stage": "Pool B rollouts", "day": "Dec 26", "hw": "1×H100 (2m30s)", "usd": 0.16, "kind": "post"},
        {"stage": "GRPO alignment", "day": "Dec 26", "hw": "1×H100 (2m17s)", "usd": 0.15, "kind": "post"},
        {"stage": "RLAIF + PPO", "day": "Dec 26", "hw": "1×H100 (1m38s)", "usd": 0.10, "kind": "post"},
        {"stage": "DPO alignment", "day": "Dec 26", "hw": "1×H100 (37s)", "usd": 0.01, "kind": "post"},
        {"stage": "HF push & sync", "day": "Dec 26", "hw": "CPU", "usd": 0.10, "kind": "ops"},
    ]

    return {
        "summary": {
            "params": 125848320,
            "train_tokens": phase4["train_tokens"],
            "val_tokens": phase4["val_tokens"],
            "tokens_seen": phase4["train_tokens"] * 2,
            "bio_cpt": phase3["avg_bio_cpt"],
            "gpt2_cpt": phase3["avg_gpt2_cpt"],
            "tokenizer_gain_pct": round((phase3["avg_bio_cpt"] / phase3["avg_gpt2_cpt"] - 1.0) * 100.0, 1),
            "best_val_ppl": 14.48,
            "total_usd": 24.03,
        },
        "data": {
            "phase1": phase1,
            "phase2": phase2,
            "phase3": phase3,
            "phase4_by_source": phase4["by_source"],
            "pools": pools,
        },
        "pretrain": {
            "train_curve": train_curve,
            "eval_curve": eval_curve,
            "samples": p5_samples,
        },
        "post": {
            "sft_data": p6_data,
            "sft_train": p6_train,
            "curation": p7_cur,
            "dpo": p7_dpo,
            "grpo": p7_grpo,
            "rlaif": p7_rlaif,
            "raft_data": p8_data,
            "raft_train": p8_train,
            "dpo_bold": p11_dpo,
            "grpo_bold": p11_grpo,
            "rlaif_bold": p11_rlaif,
        },
        "evals": {
            "metrics": p9_evals["metrics"],
            "eval_n": p9_evals.get("eval_n", 240),
            "winrates": p9_win,
            "ablation": p11_evals,
            "ablation_winrates": p11_win,
        },
        "cost_ledger": cost_ledger,
        "recorded_examples": recorded_examples,
    }


def main() -> None:
    # Write static bundle
    bundle = build_bundle()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, indent=2)
    print(f"Wrote {OUT_PATH} ({os.path.getsize(OUT_PATH):,} bytes)")


if __name__ == "__main__":
    main()
