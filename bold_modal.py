from __future__ import annotations

import json
import math
import os
import random

import modal

import config
import post_common as pc

APP_NAME = "slm-125m-bio-bold"
app = modal.App(APP_NAME)

# Reuse post-training image
bold_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "safetensors==0.4.5",
        "huggingface_hub==0.34.4",
        "numpy==2.1.3",
    )
    .add_local_python_source("config", "post_common", "post_train_workers", "dedup")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume}

POST_DIR = f"{config.DATA_ROOT}/post"
POOLS_DIR = f"{POST_DIR}/pools"
RL_DIR = f"{POST_DIR}/rl"
SFT_DIR = f"{config.CKPT_DIR}/sft"
DPO_BOLD_DIR = f"{config.CKPT_DIR}/dpo_bold"
GRPO_BOLD_DIR = f"{config.CKPT_DIR}/grpo_bold"
RLAIF_BOLD_DIR = f"{config.CKPT_DIR}/rlaif_bold"


def _write_json(path: str, payload: dict) -> None:
    # Write analytics JSON
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


@app.function(image=bold_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 35)
def run_bold_rl_remote(prefs_jsonl: str, prompts_jsonl: str) -> dict:
    # Run bold variants
    import post_train_workers as ptw

    os.makedirs(RL_DIR, exist_ok=True)
    prefs_path = f"{RL_DIR}/prefs_bold.jsonl"
    pr_path = f"{RL_DIR}/prompts_bold.jsonl"
    with open(prefs_path, "w", encoding="utf-8") as fh:
        fh.write(prefs_jsonl)
    with open(pr_path, "w", encoding="utf-8") as fh:
        fh.write(prompts_jsonl)

    print("=== DPO BOLD ===", flush=True)
    dpo_res = ptw.dpo_worker(
        {
            "sft_dir": SFT_DIR,
            "prefs_path": prefs_path,
            "out_dir": DPO_BOLD_DIR,
            "metrics_path": f"{config.ANALYTICS_DIR}/phase11_dpo_bold.json",
            "beta": 0.05,
            "lr": 2e-5,
            "epochs": 3,
            "batch_size": 8,
        }
    )

    print("=== GRPO BOLD ===", flush=True)
    grpo_res = ptw.grpo_worker(
        {
            "sft_dir": SFT_DIR,
            "prompts_path": pr_path,
            "out_dir": GRPO_BOLD_DIR,
            "metrics_path": f"{config.ANALYTICS_DIR}/phase11_grpo_bold.json",
            "group_size": 4,
            "kl_coef": 0.01,
            "max_new_tokens": 96,
            "lr": 1e-5,
            "max_steps": 516,
            "max_usd": 0.65,
        }
    )

    print("=== RLAIF BOLD ===", flush=True)
    rlaif_res = ptw.rlaif_ppo_worker(
        {
            "sft_dir": SFT_DIR,
            "prefs_path": prefs_path,
            "prompts_path": pr_path,
            "out_dir": RLAIF_BOLD_DIR,
            "metrics_path": f"{config.ANALYTICS_DIR}/phase11_rlaif_bold.json",
            "rm_epochs": 2,
            "rm_lr": 2e-5,
            "ppo_lr": 8e-6,
            "kl_coef": 0.02,
            "max_steps": 320,
            "max_usd": 0.50,
        }
    )

    volume.commit()
    return {"dpo_bold": dpo_res, "grpo_bold": grpo_res, "rlaif_bold": rlaif_res}


@app.function(image=bold_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 30)
def eval_bold_and_raft_remote(eval_prompts_jsonl: str) -> dict:
    # Eval single and multi-doc
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    single_rows = [json.loads(l) for l in eval_prompts_jsonl.splitlines() if l.strip()]

    # Build multi-doc eval
    pool_d = [json.loads(l) for l in open(f"{POOLS_DIR}/D_eval.jsonl", encoding="utf-8") if l.strip()]
    distractor_pool = [r["text"] for r in pool_d]
    rng = random.Random(2027)
    ans_rows = [r for r in single_rows if r.get("answerable", True)][:60]
    raft_eval_rows: list[dict] = []

    for idx, r in enumerate(ans_rows):
        gold = r["context"]
        distractors: list[str] = []
        tries = 0
        while len(distractors) < 3 and tries < 30:
            tries += 1
            cand = rng.choice(distractor_pool)
            if cand == gold or pc.jaccard_words(cand, gold) >= 0.75:
                continue
            distractors.append(cand[:600])
        while len(distractors) < 3:
            distractors.append(rng.choice(distractor_pool)[:600])
        slot = rng.randint(0, 3)
        ctx_list = distractors[:]
        ctx_list.insert(slot, gold[:700])
        raft_eval_rows.append(
            {
                "prompt": r["prompt"],
                "context": pc.format_raft_context(ctx_list),
                "gold_context": gold,
                "answerable": True,
                "gold_slot": slot + 1,
            }
        )
        # No-golden distractor case
        extra = rng.choice(distractor_pool)[:600]
        raft_eval_rows.append(
            {
                "prompt": r["prompt"],
                "context": pc.format_raft_context((distractors + [extra])[:4]),
                "gold_context": gold,
                "answerable": False,
                "gold_slot": 0,
            }
        )

    candidates = [
        ("base", config.BASE_CKPT_DIR, False),
        ("sft", SFT_DIR, True),
        ("dpo", f"{config.CKPT_DIR}/dpo", True),
        ("dpo_bold", DPO_BOLD_DIR, True),
        ("grpo", f"{config.CKPT_DIR}/grpo", True),
        ("grpo_bold", GRPO_BOLD_DIR, True),
        ("rlaif", f"{config.CKPT_DIR}/rlaif", True),
        ("rlaif_bold", RLAIF_BOLD_DIR, True),
        ("raft", f"{config.CKPT_DIR}/raft", True),
    ]

    val_bin = sorted(f"{config.VAL_TOKENS_DIR}/{f}" for f in os.listdir(config.VAL_TOKENS_DIR) if f.endswith(".bin"))
    val_arr = np.concatenate([np.memmap(p, dtype=np.uint16, mode="r") for p in val_bin[:4]])
    val_wins = min(len(val_arr) // config.SEQ_LEN, 256)

    single_metrics: dict[str, dict] = {}
    raft_metrics: dict[str, dict] = {}
    single_outs: dict[str, list[dict]] = {}
    raft_outs: dict[str, list[dict]] = {}

    def score_split(model, rows: list[dict], is_chat: bool, ctx_key: str):
        ng_scores: list[float] = []
        tp = fp = fn = tn = 0
        lens: list[int] = []
        outs: list[dict] = []
        with torch.no_grad():
            for r in rows:
                ctx_txt = r["context"]
                pr = pc.render_prompt(pc.build_user(ctx_txt, r["prompt"])) if is_chat else f"{ctx_txt}\n\nQuestion: {r['prompt']}\nAnswer:"
                ids = tok.encode(pr, return_tensors="pt", add_special_tokens=False).to(device)
                if ids.shape[1] > config.SEQ_LEN - 136:
                    ids = ids[:, -(config.SEQ_LEN - 136) :]
                attn = torch.ones_like(ids)
                gen = model.generate(
                    ids,
                    attention_mask=attn,
                    max_new_tokens=96,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                comp_ids = gen[0][ids.shape[1] :]
                txt = tok.decode(comp_ids, skip_special_tokens=True).strip()
                lens.append(int(comp_ids.shape[0]))
                refused = pc.is_refusal(txt)
                ans_flag = bool(r.get("answerable", True))
                if not ans_flag and refused:
                    tp += 1
                elif ans_flag and refused:
                    fp += 1
                elif not ans_flag and not refused:
                    fn += 1
                else:
                    tn += 1
                if ans_flag and not refused:
                    sc = pc.numeric_grounding_score(txt, r[ctx_key])
                    if sc is not None:
                        ng_scores.append(sc)
                outs.append({"prompt": r["prompt"], "context": ctx_txt[:1800], "answerable": ans_flag, "completion": txt})
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        summary = {
            "numeric_grounding_pct": round(100.0 * float(np.mean(ng_scores)), 2) if ng_scores else None,
            "numeric_n": len(ng_scores),
            "refusal_precision": round(prec, 3),
            "refusal_recall": round(rec, 3),
            "refusal_f1": round(f1, 3),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "avg_output_tokens": round(float(np.mean(lens)), 1),
        }
        return summary, outs

    for name, path, is_chat in candidates:
        if not os.path.exists(f"{path}/config.json"):
            continue
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device)
        model.eval()
        loss_sum = 0.0
        cnt = 0
        with torch.no_grad():
            for i in range(0, val_wins, 16):
                batch = np.stack([val_arr[j * config.SEQ_LEN : (j + 1) * config.SEQ_LEN] for j in range(i, min(i + 16, val_wins))])
                x = torch.from_numpy(batch.astype(np.int64)).to(device)
                loss_sum += float(model(input_ids=x, labels=x).loss.item())
                cnt += 1
        vppl = round(math.exp(min(20.0, loss_sum / max(1, cnt))), 3)

        sm, so = score_split(model, single_rows[:160], is_chat, "context")
        sm["val_ppl"] = vppl
        rm, ro = score_split(model, raft_eval_rows, is_chat, "gold_context")
        rm["val_ppl"] = vppl
        single_metrics[name] = sm
        raft_metrics[name] = rm
        single_outs[name] = so
        raft_outs[name] = ro
        print(f"[single {name}]", sm, flush=True)
        print(f"[multidoc {name}]", rm, flush=True)
        del model
        torch.cuda.empty_cache()

    payload = {"single_n": 160, "multidoc_n": len(raft_eval_rows), "single": single_metrics, "multidoc": raft_metrics}
    _write_json(f"{config.ANALYTICS_DIR}/phase11_bold_evals.json", payload)
    volume.commit()
    return {"metrics": payload, "single_outs": single_outs, "raft_outs": raft_outs}


@app.local_entrypoint()
def run_all(
    prefs_path: str = "post_data/prefs.jsonl",
    prompts_path: str = "post_data/rl_prompts.jsonl",
    eval_path: str = "post_data/eval_prompts.jsonl",
):
    with open(prefs_path, encoding="utf-8") as fh:
        prefs_txt = fh.read()
    with open(prompts_path, encoding="utf-8") as fh:
        pr_txt = fh.read()
    with open(eval_path, encoding="utf-8") as fh:
        ev_txt = fh.read()

    bold_res = run_bold_rl_remote.remote(prefs_txt, pr_txt)
    os.makedirs("analytics", exist_ok=True)
    for k, v in bold_res.items():
        with open(f"analytics/phase11_{k}.json", "w", encoding="utf-8") as fh:
            json.dump(v, fh, indent=2)
        print(f"SAVED analytics/phase11_{k}.json")

    ev_res = eval_bold_and_raft_remote.remote(ev_txt)
    with open("analytics/phase11_bold_evals.json", "w", encoding="utf-8") as fh:
        json.dump(ev_res["metrics"], fh, indent=2)
    with open("post_data/bold_single_outputs.json", "w", encoding="utf-8") as fh:
        json.dump(ev_res["single_outs"], fh, indent=2)
    with open("post_data/bold_raft_outputs.json", "w", encoding="utf-8") as fh:
        json.dump(ev_res["raft_outs"], fh, indent=2)
    print("ALL BOLD EVALS SAVED LOCALLY")
