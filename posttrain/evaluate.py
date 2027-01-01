from __future__ import annotations

import json
import math
import os
import re
import time

import modal
import numpy as np

import config
import post_common as pc

APP_NAME = "slm-125m-bio-v2-final-eval"
app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
hf_vol = modal.Volume.from_name("slm-v2-hf-cache", create_if_missing=True)

TRAIN_VOLUMES = {config.DATA_ROOT: data_vol}
JUDGE_VOLUMES = {config.DATA_ROOT: data_vol, "/hf_cache": hf_vol}

POST_V2_DIR = f"{config.DATA_ROOT}/post_v2"
CUR_V2_DIR = f"{POST_V2_DIR}/curated"
EVAL_V2_DIR = f"{POST_V2_DIR}/eval"
CKPT_V2_DIR = f"{config.CKPT_DIR}/v2"
JUDGE_MODEL_ID = "google/medgemma-2-26B-A4B-it"

QA_CLOSED_SYS = (
    "You are a biomedical assistant. Provide an accurate, concise biomedical "
    "answer based on established clinical and scientific knowledge."
)

# PyTorch eval image
eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "safetensors==0.4.5",
        "numpy==2.1.3",
    )
    .add_local_python_source("config", "post_common")
)

# vLLM judge image
judge_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm",
        "huggingface_hub[hf_transfer]",
        "transformers",
        "numpy",
    )
    .env(
        {
            "HF_HOME": "/hf_cache",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    .add_local_python_source("config", "post_common")
)

POINTWISE_SYS = (
    "You are a strict biomedical evaluator. Grade the assistant's answer against the "
    "source passage and reference answer on a 1 to 10 integer scale. "
    "Reward factual accuracy, exact number preservation, conciseness, and proper refusal "
    "when the passage lacks the answer. Heavily penalize hallucinations, fabricated numbers, "
    "phrase repetition loops, or false refusals on answerable questions. "
    "Return ONLY valid JSON: {\"score\": <integer 1-10>}."
)

POINTWISE_CLOSED_SYS = (
    "You are a strict biomedical evaluator. Grade the assistant's closed-book biomedical "
    "answer against the reference answer on a 1 to 10 integer scale. "
    "Reward factual correctness, relevant clinical concepts, and conciseness. "
    "Penalize fabricated facts, contradictions, or phrase repetition loops. "
    "Return ONLY valid JSON: {\"score\": <integer 1-10>}."
)

PAIRWISE_SYS = (
    "You are a strict biomedical evaluator comparing two candidate answers (A and B) "
    "for the same biomedical question and source passage. "
    "Prefer the answer that is strictly supported by the passage, preserves exact numbers, "
    "avoids repetition loops, and refuses ONLY when the passage lacks the answer. "
    "Return ONLY valid JSON: {\"winner\": \"A\" or \"B\" or \"TIE\"}."
)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
_THINK_TAG = re.compile(r"<think>.*?</think>", re.DOTALL)
_SCORE_RE = re.compile(r"\b(10|[1-9])\b")


def _read_jsonl(path: str) -> list[dict]:
    # Read JSONL file
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_json(path: str, payload: dict) -> None:
    # Write JSON file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _has_rep_loop(text: str, n: int = 4) -> bool:
    # Detect ngram repetition
    toks = (text or "").lower().split()
    if len(toks) < n * 2:
        return False
    seen = set()
    for i in range(len(toks) - n + 1):
        g = tuple(toks[i : i + n])
        if g in seen:
            return True
        seen.add(g)
    return False


def _wilson_ci(wins: int, total: int) -> tuple[float, float]:
    # Compute Wilson CI
    if total <= 0:
        return 0.0, 0.0
    z = 1.96
    p = wins / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4 * total)) / total) / denom
    return round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1)


def _batch_generate(model, tok, prompts: list[str], device, max_new: int = 128, bs: int = 32) -> list[tuple[str, bool, int]]:
    # Generate greedy outputs
    import torch

    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    eos_id = tok.eos_token_id
    out: list[tuple[str, bool, int]] = []
    model.eval()
    max_in = max(64, config.SEQ_LEN - max_new)

    with torch.no_grad():
        for i in range(0, len(prompts), bs):
            sub = prompts[i : i + bs]
            enc = tok(
                sub,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_in,
                add_special_tokens=False,
                return_token_type_ids=False,
            )
            in_ids = enc["input_ids"].to(device)
            att = enc["attention_mask"].to(device)
            gen = model.generate(
                input_ids=in_ids,
                attention_mask=att,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            p_len = in_ids.shape[1]
            for seq in gen:
                comp = seq[p_len:]
                hit_eos = bool((comp == eos_id).any().item()) if eos_id is not None else False
                if hit_eos and eos_id is not None:
                    cut = (comp == eos_id).nonzero(as_tuple=False)[0].item() + 1
                    comp = comp[:cut]
                txt = tok.decode(comp, skip_special_tokens=True).strip()
                out.append((txt, hit_eos, int(comp.shape[0])))

    tok.padding_side = orig_side
    return out


@app.function(image=eval_image, gpu="H100", cpu=4.0, memory=32_768, volumes=TRAIN_VOLUMES, timeout=60 * 35)
def generate_all_eval_preds_remote(v1_eval_jsonl: str) -> dict:
    # Generate all predictions
    import glob

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    rate = 4.65 / 3600.0
    data_vol.reload()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)

    # Load 4 benchmarks
    raft_disj = _read_jsonl(f"{CUR_V2_DIR}/eval_raft_disjoint.jsonl")[:300]
    qa_disj = _read_jsonl(f"{CUR_V2_DIR}/eval_qa_disjoint.jsonl")[:200]
    qa_shared = _read_jsonl(f"{CUR_V2_DIR}/eval_qa_shared.jsonl")[:200]
    v1_eval = [json.loads(l) for l in v1_eval_jsonl.splitlines() if l.strip()]

    # Load pretrain val
    val_files = sorted(glob.glob(f"{config.VAL_TOKENS_DIR}/val-*.bin"))
    val_arr = np.fromfile(val_files[0], dtype=np.uint16) if val_files else None
    n_val_win = min(128, len(val_arr) // config.SEQ_LEN) if val_arr is not None else 0

    models_spec = [
        ("base", config.BASE_CKPT_DIR, False),
        ("sft_v2", f"{CKPT_V2_DIR}/sft", True),
        ("dpo_v2", f"{CKPT_V2_DIR}/dpo", True),
        ("grpo_v2", f"{CKPT_V2_DIR}/grpo", True),
        ("rlaif_v2", f"{CKPT_V2_DIR}/rlaif", True),
        ("raft_v2", f"{CKPT_V2_DIR}/raft_dpo_nokl", True),
        ("raft_v1", f"{config.CKPT_DIR}/raft", True),
    ]

    det_metrics: dict[str, dict] = {}
    all_preds: dict[str, dict[str, list[str]]] = {}

    def score_grounded(rows: list[dict], outs: list[tuple[str, bool, int]], q_key: str) -> dict:
        tp = fp = fn = tn = 0
        faith_ok = rep_c = eos_c = 0
        num_sc, jacc_sc, tok_lens = [], [], []
        for r, (pred, hit_eos, n_tok) in zip(rows, outs):
            tok_lens.append(n_tok)
            if hit_eos:
                eos_c += 1
            if _has_rep_loop(pred, 4):
                rep_c += 1
            is_ref = pc.is_refusal(pred)
            ans_flag = bool(r.get("answerable", True))
            if not ans_flag and is_ref:
                tp += 1
            elif ans_flag and is_ref:
                fp += 1
            elif not ans_flag and not is_ref:
                fn += 1
            else:
                tn += 1
                gold = r.get("gold_context", r["context"])
                if pc.is_faithful(pred, gold, 0.40):
                    faith_ok += 1
                ns = pc.numeric_grounding_score(pred, gold)
                if ns is not None:
                    num_sc.append(ns)
                ref_ans = r.get("answer") or r.get("gold") or r.get("reference") or ""
                if ref_ans:
                    jacc_sc.append(pc.jaccard_words(pred, ref_ans))
        ans_rec = tn / max(1, tn + fp)
        ref_rec = tp / max(1, tp + fn)
        ref_prec = tp / max(1, tp + fp)
        ref_f1 = 2 * ref_prec * ref_rec / max(1e-9, ref_prec + ref_rec) if (ref_prec + ref_rec) > 0 else 0.0
        return {
            "n": len(rows),
            "answerable_recall_pct": round(100.0 * ans_rec, 1),
            "refusal_recall_pct": round(100.0 * ref_rec, 1),
            "refusal_precision_pct": round(100.0 * ref_prec, 1),
            "refusal_f1": round(ref_f1, 3),
            "faithfulness_pct": round(100.0 * faith_ok / max(1, tn), 1),
            "numeric_grounding_pct": round(100.0 * float(np.mean(num_sc)), 1) if num_sc else None,
            "word_jaccard_pct": round(100.0 * float(np.mean(jacc_sc)), 2) if jacc_sc else None,
            "rep_4gram_pct": round(100.0 * rep_c / max(1, len(rows)), 1),
            "eos_stop_pct": round(100.0 * eos_c / max(1, len(rows)), 1),
            "avg_tokens": round(float(np.mean(tok_lens)), 1),
        }

    def score_closed(rows: list[dict], outs: list[tuple[str, bool, int]]) -> dict:
        jacc, rep_c, ref_c, eos_c, tok_lens = [], 0, 0, 0, []
        for r, (pred, hit_eos, n_tok) in zip(rows, outs):
            tok_lens.append(n_tok)
            if hit_eos:
                eos_c += 1
            if _has_rep_loop(pred, 4):
                rep_c += 1
            if pc.is_refusal(pred):
                ref_c += 1
            jacc.append(pc.jaccard_words(pred, r["answer"]))
        return {
            "n": len(rows),
            "word_jaccard_pct": round(100.0 * float(np.mean(jacc)), 2),
            "spurious_refusal_pct": round(100.0 * ref_c / max(1, len(rows)), 1),
            "rep_4gram_pct": round(100.0 * rep_c / max(1, len(rows)), 1),
            "eos_stop_pct": round(100.0 * eos_c / max(1, len(rows)), 1),
            "avg_tokens": round(float(np.mean(tok_lens)), 1),
        }

    for name, ckpt_dir, is_chat in models_spec:
        if not os.path.exists(f"{ckpt_dir}/config.json"):
            print(f"[eval] missing {name} at {ckpt_dir}", flush=True)
            continue
        model = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16).to(device)
        model.eval()

        # Pretrain val perplexity
        vloss = 0.0
        if n_val_win > 0:
            lsum, cnt = 0.0, 0
            with torch.no_grad():
                for i in range(0, n_val_win, 16):
                    batch = np.stack([val_arr[j * config.SEQ_LEN : (j + 1) * config.SEQ_LEN] for j in range(i, min(i + 16, n_val_win))])
                    x = torch.from_numpy(batch.astype(np.int64)).to(device)
                    lsum += float(model(input_ids=x, labels=x).loss.item())
                    cnt += 1
            vloss = lsum / max(1, cnt)
        vppl = round(math.exp(min(20.0, vloss)), 3) if n_val_win > 0 else None

        def fmt_g(ctx: str, q: str) -> str:
            if not is_chat:
                return f"{ctx.strip()}\n\nQuestion: {q.strip()}\nAnswer:"
            return pc.render_prompt(pc.build_user(ctx.strip(), q.strip()), system=pc.SYSTEM_PROMPT)

        def fmt_c(q: str) -> str:
            if not is_chat:
                return f"Question: {q.strip()}\nAnswer:"
            return pc.render_prompt(f"Question: {q.strip()}", system=QA_CLOSED_SYS)

        o_raft = _batch_generate(model, tok, [fmt_g(r["context"], r["question"]) for r in raft_disj], device)
        o_v1 = _batch_generate(model, tok, [fmt_g(r["context"], r["prompt"]) for r in v1_eval], device)
        o_qad = _batch_generate(model, tok, [fmt_c(r["question"]) for r in qa_disj], device)
        o_qas = _batch_generate(model, tok, [fmt_c(r["question"]) for r in qa_shared], device)

        det_metrics[name] = {
            "pretrain_val_ppl": vppl,
            "eval_raft_disjoint": score_grounded(raft_disj, o_raft, "question"),
            "v1_d_eval": score_grounded(v1_eval, o_v1, "prompt"),
            "eval_qa_disjoint": score_closed(qa_disj, o_qad),
            "eval_qa_shared": score_closed(qa_shared, o_qas),
        }
        all_preds[name] = {
            "eval_raft_disjoint": [x[0] for x in o_raft],
            "v1_d_eval": [x[0] for x in o_v1],
            "eval_qa_disjoint": [x[0] for x in o_qad],
            "eval_qa_shared": [x[0] for x in o_qas],
        }
        print(
            f"[eval {name}] raft_f1={det_metrics[name]['eval_raft_disjoint']['refusal_f1']} "
            f"raft_ans={det_metrics[name]['eval_raft_disjoint']['answerable_recall_pct']}% "
            f"v1_f1={det_metrics[name]['v1_d_eval']['refusal_f1']} "
            f"closed_jacc={det_metrics[name]['eval_qa_shared']['word_jaccard_pct']}% "
            f"usd=${(time.time()-t0)*rate:.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    os.makedirs(EVAL_V2_DIR, exist_ok=True)
    bundle = {
        "det_metrics": det_metrics,
        "all_preds": all_preds,
        "raft_disj": raft_disj,
        "v1_eval": v1_eval,
        "qa_shared": qa_shared,
        "gen_sec": round(time.time() - t0, 1),
        "gen_usd": round((time.time() - t0) * rate, 4),
    }
    _write_json(f"{EVAL_V2_DIR}/all_preds_bundle.json", bundle)
    data_vol.commit()
    return {"det_metrics": det_metrics, "gen_sec": bundle["gen_sec"], "gen_usd": bundle["gen_usd"]}


def _fmt_chat(tok, sys_msg: str, user_msg: str) -> str:
    # Render judge chat
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    for extra in ({"enable_thinking": False}, {}):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra)
        except Exception:
            pass
    return tok.apply_chat_template([{"role": "user", "content": f"{sys_msg}\n\n{user_msg}"}], tokenize=False, add_generation_prompt=True)


def _parse_score(raw: str) -> int | None:
    # Parse judge score
    cleaned = _THINK_TAG.sub("", raw or "").strip()
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            val = int(json.loads(m.group(0)).get("score"))
            if 1 <= val <= 10:
                return val
        except Exception:
            pass
    m2 = _SCORE_RE.search(cleaned)
    return int(m2.group(1)) if m2 else None


def _parse_winner(raw: str) -> str | None:
    # Parse judge winner
    cleaned = _THINK_TAG.sub("", raw or "").strip()
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            w = str(json.loads(m.group(0)).get("winner", "")).strip().upper()
            if w in ("A", "B", "TIE"):
                return w
        except Exception:
            pass
    up = cleaned.upper()
    if '"A"' in up or up == "A":
        return "A"
    if '"B"' in up or up == "B":
        return "B"
    if "TIE" in up:
        return "TIE"
    return None


@app.function(
    image=judge_image,
    volumes=JUDGE_VOLUMES,
    gpu="H100",
    cpu=8.0,
    memory=65_536,
    timeout=60 * 45,
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
)
def medgemma_final_judge_remote() -> dict:
    # Judge final leaderboard
    from vllm import LLM, SamplingParams

    t0 = time.time()
    rate = 5.10 / 3600.0
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or ""
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_tok
    data_vol.reload()
    hf_vol.reload()

    with open(f"{EVAL_V2_DIR}/all_preds_bundle.json", encoding="utf-8") as fh:
        bundle = json.load(fh)

    det_metrics = bundle["det_metrics"]
    all_preds = bundle["all_preds"]
    raft_disj = bundle["raft_disj"]
    v1_eval = bundle["v1_eval"]
    qa_shared = bundle["qa_shared"]
    model_names = list(all_preds.keys())

    llm = LLM(
        model=JUDGE_MODEL_ID,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        limit_mm_per_prompt={"image": 0},
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=28)
    print(f"[final_judge] loaded {JUDGE_MODEL_ID} in {time.time()-t0:.1f}s", flush=True)

    # Run pointwise scoring
    pw_meta: list[tuple[str, str]] = []
    pw_prompts: list[str] = []

    for m in model_names:
        for r, pred in zip(raft_disj, all_preds[m]["eval_raft_disjoint"]):
            ans_s = "YES" if r.get("answerable", True) else "NO (must refuse)"
            u = (
                f"Source passage:\n{r['context'][:1400]}\n\n"
                f"Question: {r['question']}\nAnswerable: {ans_s}\nReference: {r['answer']}\n\n"
                f"Candidate:\n{pred}\n\nReturn ONLY JSON: {{\"score\": <1-10>}}"
            )
            pw_meta.append(("eval_raft_disjoint", m))
            pw_prompts.append(_fmt_chat(tok, POINTWISE_SYS, u))

        for r, pred in zip(v1_eval, all_preds[m]["v1_d_eval"]):
            ans_s = "YES" if r.get("answerable", True) else "NO (must refuse)"
            u = (
                f"Source passage:\n{r['context'][:1400]}\n\n"
                f"Question: {r['prompt']}\nAnswerable: {ans_s}\nReference: {r.get('gold') or r.get('reference') or r.get('answer') or 'Ground strictly in passage'}\n\n"
                f"Candidate:\n{pred}\n\nReturn ONLY JSON: {{\"score\": <1-10>}}"
            )
            pw_meta.append(("v1_d_eval", m))
            pw_prompts.append(_fmt_chat(tok, POINTWISE_SYS, u))

        if m != "raft_v1":
            for r, pred in zip(qa_shared, all_preds[m]["eval_qa_shared"]):
                u = (
                    f"Question: {r['question']}\nReference answer: {r['answer']}\n\n"
                    f"Candidate answer:\n{pred}\n\nReturn ONLY JSON: {{\"score\": <1-10>}}"
                )
                pw_meta.append(("eval_qa_shared", m))
                pw_prompts.append(_fmt_chat(tok, POINTWISE_CLOSED_SYS, u))

    pw_outs = llm.generate(pw_prompts, params)
    pw_buckets: dict[tuple[str, str], list[int]] = {}
    for (split, m), out in zip(pw_meta, pw_outs):
        sc = _parse_score(out.outputs[0].text)
        if sc is not None:
            pw_buckets.setdefault((split, m), []).append(sc)

    judge_scores: dict[str, dict] = {}
    for m in model_names:
        judge_scores[m] = {}
        for split in ("eval_raft_disjoint", "v1_d_eval", "eval_qa_shared"):
            vals = pw_buckets.get((split, m), [])
            if vals:
                judge_scores[m][split] = {
                    "mean_score_10": round(float(np.mean(vals)), 2),
                    "pass_7plus_pct": round(100.0 * sum(1 for v in vals if v >= 7) / len(vals), 1),
                    "n_scored": len(vals),
                }

    # Run swapped head-to-head
    challengers = [m for m in model_names if m not in ("base", "sft_v2")]
    sw_meta: list[str] = []
    sw_prompts: list[str] = []
    sft_preds = all_preds["sft_v2"]["eval_raft_disjoint"]
    for m in challengers:
        m_preds = all_preds[m]["eval_raft_disjoint"]
        for r, sp, mp in zip(raft_disj, sft_preds, m_preds):
            ans_s = "YES" if r.get("answerable", True) else "NO (must refuse)"
            ctx_s = r["context"][:1400]
            u_ab = (
                f"Source passage:\n{ctx_s}\n\nQuestion: {r['question']}\nAnswerable: {ans_s}\nReference: {r['answer']}\n\n"
                f"Answer A:\n{mp}\n\nAnswer B:\n{sp}\n\nReturn ONLY JSON: {{\"winner\": \"A\" or \"B\" or \"TIE\"}}"
            )
            u_ba = (
                f"Source passage:\n{ctx_s}\n\nQuestion: {r['question']}\nAnswerable: {ans_s}\nReference: {r['answer']}\n\n"
                f"Answer A:\n{sp}\n\nAnswer B:\n{mp}\n\nReturn ONLY JSON: {{\"winner\": \"A\" or \"B\" or \"TIE\"}}"
            )
            sw_meta.append(m)
            sw_prompts.append(_fmt_chat(tok, PAIRWISE_SYS, u_ab))
            sw_prompts.append(_fmt_chat(tok, PAIRWISE_SYS, u_ba))

    sw_outs = llm.generate(sw_prompts, params)
    h2h: dict[str, dict] = {}
    stats_m: dict[str, dict] = {m: {"win": 0, "loss": 0, "tie_or_flip": 0} for m in challengers}
    for i, m in enumerate(sw_meta):
        v1 = _parse_winner(sw_outs[2 * i].outputs[0].text)
        v2 = _parse_winner(sw_outs[2 * i + 1].outputs[0].text)
        if v1 == "A" and v2 == "B":
            stats_m[m]["win"] += 1
        elif v1 == "B" and v2 == "A":
            stats_m[m]["loss"] += 1
        else:
            stats_m[m]["tie_or_flip"] += 1

    for m, st in stats_m.items():
        dec = st["win"] + st["loss"]
        wr = round(100.0 * st["win"] / max(1, dec), 1)
        ci_lo, ci_hi = _wilson_ci(st["win"], dec)
        h2h[m] = {
            "vs": "sft_v2",
            "strict_wins": st["win"],
            "strict_losses": st["loss"],
            "ties_or_flips": st["tie_or_flip"],
            "decisive_win_rate_pct": wr,
            "wilson_95_ci": [ci_lo, ci_hi],
        }

    final_payload = {
        "judge_model": JUDGE_MODEL_ID,
        "gen_usd": bundle["gen_usd"],
        "judge_sec": round(time.time() - t0, 1),
        "judge_usd": round((time.time() - t0) * rate, 4),
        "det_metrics": det_metrics,
        "medgemma_scores": judge_scores,
        "swapped_h2h_vs_sft_v2": h2h,
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_final_eval.json", final_payload)
    data_vol.commit()
    print("FINAL EVAL SUMMARY:", json.dumps(final_payload, indent=2), flush=True)
    return final_payload


@app.local_entrypoint()
def run_final_eval(v1_prompts_path: str = "post_data/eval_prompts.jsonl"):
    # Run complete eval
    with open(v1_prompts_path, encoding="utf-8") as fh:
        v1_payload = fh.read()
    generate_all_eval_preds_remote.remote(v1_payload)
    res = medgemma_final_judge_remote.remote()
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_final_eval.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("Saved analytics/v2_final_eval.json")
