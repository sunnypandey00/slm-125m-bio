from __future__ import annotations

import json
import os
import random
import re
import time

import modal

import config
import post_common as pc

APP_NAME = "slm-125m-bio-v2-rl-data"
app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
hf_vol = modal.Volume.from_name("slm-v2-hf-cache", create_if_missing=True)

TRAIN_VOLUMES = {config.DATA_ROOT: data_vol}
JUDGE_VOLUMES = {config.DATA_ROOT: data_vol, "/hf_cache": hf_vol}

POST_V2_DIR = f"{config.DATA_ROOT}/post_v2"
CUR_V2_DIR = f"{POST_V2_DIR}/curated"
RL_V2_DIR = f"{POST_V2_DIR}/rl"
SFT_V2_DIR = f"{config.CKPT_DIR}/v2/sft"

PRIMARY_JUDGE_ID = "google/medgemma-2-26B-A4B-it"
FALLBACK_JUDGE_ID = "google/medgemma-27b-text-it"

# Rollout PyTorch image
rollout_image = (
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

# Judge vLLM image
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

POINTWISE_USER = (
    "Source passage:\n{context}\n\n"
    "Question: {question}\n"
    "Answerable from passage: {ans_str}\n"
    "Reference answer: {reference}\n\n"
    "Candidate answer:\n{candidate}\n\n"
    "Return ONLY JSON: {{\"score\": <1-10>}}"
)

PAIRWISE_SYS = (
    "You are a strict biomedical evaluator comparing two candidate answers (A and B) "
    "for the same biomedical question and source passage. "
    "Prefer the answer that is strictly supported by the passage, preserves exact numbers, "
    "avoids phrase repetition loops, and refuses ONLY when the passage lacks the answer. "
    "Return ONLY valid JSON: {\"winner\": \"A\" or \"B\" or \"TIE\"}."
)

PAIRWISE_USER = (
    "Source passage:\n{context}\n\n"
    "Question: {question}\n"
    "Answerable from passage: {ans_str}\n"
    "Reference answer: {reference}\n\n"
    "Answer A:\n{ans_a}\n\n"
    "Answer B:\n{ans_b}\n\n"
    "Return ONLY JSON: {{\"winner\": \"A\" or \"B\" or \"TIE\"}}"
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


def _write_jsonl(path: str, rows: list[dict]) -> None:
    # Write JSONL file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_json(path: str, payload: dict) -> None:
    # Write JSON file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _format_judge_chat(tok, sys_msg: str, user_msg: str) -> str:
    # Render judge prompt
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    for extra in ({"enable_thinking": False}, {}):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra)
        except Exception:
            pass
    merged = [{"role": "user", "content": f"{sys_msg}\n\n{user_msg}"}]
    return tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)


def _parse_score(raw: str) -> int | None:
    # Parse integer score
    cleaned = _THINK_TAG.sub("", raw or "").strip()
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            val = int(obj.get("score"))
            if 1 <= val <= 10:
                return val
        except Exception:
            pass
    m2 = _SCORE_RE.search(cleaned)
    return int(m2.group(1)) if m2 else None


def _parse_winner(raw: str) -> str | None:
    # Parse pairwise verdict
    cleaned = _THINK_TAG.sub("", raw or "").strip()
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            w = str(obj.get("winner", "")).strip().upper()
            if w in ("A", "B", "TIE"):
                return w
        except Exception:
            pass
    up = cleaned.upper()
    if '"A"' in up or "WINNER: A" in up or up == "A":
        return "A"
    if '"B"' in up or "WINNER: B" in up or up == "B":
        return "B"
    if "TIE" in up:
        return "TIE"
    return None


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


@app.function(image=rollout_image, gpu="H100", cpu=4.0, memory=32_768, volumes=TRAIN_VOLUMES, timeout=60 * 30)
def gen_rollouts_remote(n_samples: int = 6, batch_size: int = 64) -> dict:
    # Generate SFT rollouts
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    rate_per_sec = 4.65 / 3600.0
    data_vol.reload()

    device = torch.device("cuda:0")
    torch.manual_seed(2027)
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    model = AutoModelForCausalLM.from_pretrained(SFT_V2_DIR, torch_dtype=torch.bfloat16).to(device)
    model.eval()

    prompts_data = _read_jsonl(f"{CUR_V2_DIR}/rl_prompts.jsonl")
    rendered = [
        pc.render_prompt(pc.build_user(r["context"].strip(), r["question"].strip()), system=pc.SYSTEM_PROMPT)
        for r in prompts_data
    ]

    max_new = 128
    max_in = config.SEQ_LEN - max_new
    eos_id = tok.eos_token_id
    out_rows: list[dict] = []
    tot_unique = 0
    multi_cand_prompts = 0

    with torch.no_grad():
        for start in range(0, len(prompts_data), batch_size):
            sub_data = prompts_data[start : start + batch_size]
            sub_pr = rendered[start : start + batch_size]
            enc = tok(
                sub_pr,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_in,
                add_special_tokens=False,
                return_token_type_ids=False,
            )
            in_ids = enc["input_ids"].to(device)
            att = enc["attention_mask"].to(device)
            p_len = in_ids.shape[1]

            # 1 greedy rollout
            g0 = model.generate(
                input_ids=in_ids,
                attention_mask=att,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            greedy_txts = [tok.decode(seq[p_len:], skip_special_tokens=True).strip() for seq in g0]

            # 5 sampled rollouts
            n_samp = max(1, n_samples - 1)
            gs = model.generate(
                input_ids=in_ids,
                attention_mask=att,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                num_return_sequences=n_samp,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            samp_txts = [tok.decode(seq[p_len:], skip_special_tokens=True).strip() for seq in gs]

            for idx, r in enumerate(sub_data):
                cands = [greedy_txts[idx]] + samp_txts[idx * n_samp : (idx + 1) * n_samp]
                uniq: list[str] = []
                seen_norm: set[str] = set()
                for c in cands:
                    norm = " ".join(c.lower().split())
                    if len(c) >= 3 and norm not in seen_norm:
                        seen_norm.add(norm)
                        uniq.append(c)
                tot_unique += len(uniq)
                if len(uniq) >= 2:
                    multi_cand_prompts += 1
                out_rows.append(
                    {
                        "doc_id": r["doc_id"],
                        "source": r["source"],
                        "context": r["context"],
                        "question": r["question"],
                        "reference": r["answer"],
                        "answerable": bool(r.get("answerable", True)),
                        "candidates": uniq,
                    }
                )

            if (start // batch_size) % 10 == 0 or start + batch_size >= len(prompts_data):
                done = min(start + batch_size, len(prompts_data))
                print(
                    f"[rollouts] {done}/{len(prompts_data)} uniq={tot_unique} "
                    f"multi={multi_cand_prompts} usd=${(time.time()-t0)*rate_per_sec:.3f}",
                    flush=True,
                )

    os.makedirs(RL_V2_DIR, exist_ok=True)
    _write_jsonl(f"{RL_V2_DIR}/rollouts_raw.jsonl", out_rows)
    summary = {
        "n_prompts": len(out_rows),
        "n_samples_per_prompt": n_samples,
        "total_unique_candidates": tot_unique,
        "avg_unique_per_prompt": round(tot_unique / max(1, len(out_rows)), 2),
        "prompts_with_2plus_cands": multi_cand_prompts,
        "elapsed_sec": round(time.time() - t0, 1),
        "est_usd": round((time.time() - t0) * rate_per_sec, 4),
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_rollouts_summary.json", summary)
    data_vol.commit()
    print("ROLLOUTS SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=judge_image,
    volumes=JUDGE_VOLUMES,
    gpu="H100",
    cpu=8.0,
    memory=65_536,
    timeout=60 * 75,
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
)
def judge_prefs_medgemma_remote(
    model_id: str = PRIMARY_JUDGE_ID,
    batch_size: int = 1024,
    max_usd: float = 2.50,
    min_score_gap: int = 2,
    min_chosen_score: int = 6,
    max_prompts: int = 0,
    is_smoke: bool = False,
) -> dict:
    # Judge RL preferences
    from vllm import LLM, SamplingParams

    t0 = time.time()
    rate_per_sec = 5.10 / 3600.0
    # Bridge HF token
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or ""
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_tok
    data_vol.reload()
    hf_vol.reload()

    rollouts = _read_jsonl(f"{RL_V2_DIR}/rollouts_raw.jsonl")
    if max_prompts > 0:
        ans_r = [r for r in rollouts if r["answerable"]][: max(1, max_prompts - 4)]
        ref_r = [r for r in rollouts if not r["answerable"]][:4]
        rollouts = ans_r + ref_r

    # Load MedGemma judge
    t_load = time.time()
    used_model = model_id
    try:
        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            max_model_len=2048,
            gpu_memory_utilization=0.90,
            limit_mm_per_prompt={"image": 0},
            trust_remote_code=True,
        )
    except Exception as exc:
        print(f"[judge] primary load failed ({exc}), trying fallback {FALLBACK_JUDGE_ID}", flush=True)
        used_model = FALLBACK_JUDGE_ID
        llm = LLM(
            model=FALLBACK_JUDGE_ID,
            dtype="bfloat16",
            max_model_len=2048,
            gpu_memory_utilization=0.90,
            trust_remote_code=True,
        )
    tok = llm.get_tokenizer()
    load_sec = time.time() - t_load
    print(f"[judge] loaded {used_model} in {load_sec:.1f}s (usd=${(time.time()-t0)*rate_per_sec:.3f})", flush=True)
    hf_vol.commit()

    def elapsed_usd() -> float:
        return (time.time() - t0) * rate_per_sec

    params_pw = SamplingParams(temperature=0.0, max_tokens=28)

    # Run pointwise scoring
    pw_jobs: list[tuple[int, int, str]] = []
    injected_refusal_prompts = 0
    for p_idx, row in enumerate(rollouts):
        cands = list(row["candidates"])
        if not row["answerable"] and not any(pc.is_refusal(c) for c in cands):
            cands.append(pc.DEFAULT_REFUSAL)
            row["candidates"] = cands
            row["refusal_injected"] = True
            injected_refusal_prompts += 1
        if len(cands) < 2:
            continue
        ans_str = "YES" if row["answerable"] else "NO (must refuse)"
        ctx_short = row["context"][:1400]
        for c_idx, cand in enumerate(cands):
            user_msg = POINTWISE_USER.format(
                context=ctx_short,
                question=row["question"],
                ans_str=ans_str,
                reference=row["reference"],
                candidate=cand,
            )
            pw_jobs.append((p_idx, c_idx, _format_judge_chat(tok, POINTWISE_SYS, user_msg)))

    pw_scores: dict[tuple[int, int], int] = {}
    pw_raw_samples: list[str] = []
    pw_parsed = 0
    t_pw = time.time()
    for start in range(0, len(pw_jobs), batch_size):
        if elapsed_usd() >= max_usd * 0.65:
            print(f"[judge] pointwise budget pause at {start}/{len(pw_jobs)}", flush=True)
            break
        chunk = pw_jobs[start : start + batch_size]
        outs = llm.generate([j[2] for j in chunk], params_pw)
        for (p_idx, c_idx, _), out in zip(chunk, outs):
            raw_t = out.outputs[0].text
            if len(pw_raw_samples) < 8:
                pw_raw_samples.append(raw_t.strip())
            sc = _parse_score(raw_t)
            if sc is not None:
                pw_scores[(p_idx, c_idx)] = sc
                pw_parsed += 1
        done = min(start + batch_size, len(pw_jobs))
        print(
            f"[pointwise] {done}/{len(pw_jobs)} parsed={pw_parsed} "
            f"rate={done/max(1.0, time.time()-t_pw):.0f}/s usd=${elapsed_usd():.2f}",
            flush=True,
        )

    # Pick candidate pairs
    cand_pairs: list[dict] = []
    low_chosen_dropped = 0
    for p_idx, row in enumerate(rollouts):
        scored = []
        for c_idx, cand in enumerate(row["candidates"]):
            if (p_idx, c_idx) in pw_scores:
                sc = pw_scores[(p_idx, c_idx)]
                rep_pen = -1 if _has_rep_loop(cand, 4) else 0
                scored.append((sc + rep_pen, sc, c_idx, cand))
        if len(scored) < 2:
            continue
        scored.sort(key=lambda x: (x[0], x[1]))
        low = scored[0]
        high = scored[-1]
        if high[1] - low[1] >= min_score_gap and high[3] != low[3]:
            if high[1] < min_chosen_score:
                low_chosen_dropped += 1
                continue
            cand_pairs.append(
                {
                    "p_idx": p_idx,
                    "doc_id": row["doc_id"],
                    "source": row["source"],
                    "context": row["context"],
                    "question": row["question"],
                    "reference": row["reference"],
                    "answerable": row["answerable"],
                    "refusal_injected": bool(row.get("refusal_injected", False)),
                    "cand_high": high[3],
                    "cand_low": low[3],
                    "score_high": high[1],
                    "score_low": low[1],
                }
            )

    print(
        f"[judge] candidate pairs (chosen>={min_chosen_score}, gap>={min_score_gap}): "
        f"{len(cand_pairs)} (dropped_low_chosen={low_chosen_dropped}, inj_ref={injected_refusal_prompts}) "
        f"usd=${elapsed_usd():.2f}",
        flush=True,
    )

    # Run swapped pairwise
    pair_prompts: list[str] = []
    for cp in cand_pairs:
        ans_str = "YES" if cp["answerable"] else "NO (must refuse)"
        ctx_short = cp["context"][:1400]
        u_ab = PAIRWISE_USER.format(
            context=ctx_short,
            question=cp["question"],
            ans_str=ans_str,
            reference=cp["reference"],
            ans_a=cp["cand_high"],
            ans_b=cp["cand_low"],
        )
        u_ba = PAIRWISE_USER.format(
            context=ctx_short,
            question=cp["question"],
            ans_str=ans_str,
            reference=cp["reference"],
            ans_a=cp["cand_low"],
            ans_b=cp["cand_high"],
        )
        pair_prompts.append(_format_judge_chat(tok, PAIRWISE_SYS, u_ab))
        pair_prompts.append(_format_judge_chat(tok, PAIRWISE_SYS, u_ba))

    verdicts: list[str | None] = []
    t_sw = time.time()
    for start in range(0, len(pair_prompts), batch_size):
        if elapsed_usd() >= max_usd:
            print(f"[judge] swap budget pause at {start}/{len(pair_prompts)}", flush=True)
            break
        chunk = pair_prompts[start : start + batch_size]
        outs = llm.generate(chunk, params_pw)
        for out in outs:
            verdicts.append(_parse_winner(out.outputs[0].text))
        done = min(start + batch_size, len(pair_prompts))
        print(
            f"[swap_verify] {done}/{len(pair_prompts)} rate={done/max(1.0, time.time()-t_sw):.0f}/s "
            f"usd=${elapsed_usd():.2f}",
            flush=True,
        )

    # Filter consistent pairs
    verified: list[dict] = []
    agreed_ab = agreed_ba = flipped = ties = unparsed = 0
    n_checked = len(verdicts) // 2
    for i in range(n_checked):
        v1 = verdicts[2 * i]
        v2 = verdicts[2 * i + 1]
        cp = cand_pairs[i]
        if v1 is None or v2 is None:
            unparsed += 1
            continue
        if v1 == "TIE" or v2 == "TIE":
            ties += 1
            continue
        if v1 == "A" and v2 == "B":
            agreed_ab += 1
            verified.append(
                {
                    "doc_id": cp["doc_id"],
                    "source": cp["source"],
                    "context": cp["context"],
                    "prompt": cp["question"],
                    "reference": cp["reference"],
                    "answerable": cp["answerable"],
                    "chosen": cp["cand_high"],
                    "rejected": cp["cand_low"],
                    "score_chosen": cp["score_high"],
                    "score_rejected": cp["score_low"],
                    "on_policy": not cp["refusal_injected"],
                }
            )
        elif v1 == "B" and v2 == "A" and cp["score_low"] >= min_chosen_score:
            agreed_ba += 1
            verified.append(
                {
                    "doc_id": cp["doc_id"],
                    "source": cp["source"],
                    "context": cp["context"],
                    "prompt": cp["question"],
                    "reference": cp["reference"],
                    "answerable": cp["answerable"],
                    "chosen": cp["cand_low"],
                    "rejected": cp["cand_high"],
                    "score_chosen": cp["score_low"],
                    "score_rejected": cp["score_high"],
                    "on_policy": True,
                }
            )
        else:
            flipped += 1

    rng = random.Random(2027)
    rng.shuffle(verified)
    if not is_smoke:
        val_n = max(100, int(0.05 * len(verified)))
        prefs_val = verified[:val_n]
        prefs_train = verified[val_n:]
        _write_jsonl(f"{RL_V2_DIR}/prefs_train.jsonl", prefs_train)
        _write_jsonl(f"{RL_V2_DIR}/prefs_val.jsonl", prefs_val)
    else:
        prefs_train = verified
        prefs_val = []

    sample_n = min(20 if is_smoke else 10, len(verified))
    sample_out = rng.sample(verified, sample_n) if sample_n > 0 else []
    if not is_smoke:
        _write_jsonl(f"{RL_V2_DIR}/sample_10_prefs.jsonl", sample_out)

    ans_cnt = sum(1 for r in verified if r["answerable"])
    ref_cnt = len(verified) - ans_cnt
    chosen_rep = sum(1 for r in verified if _has_rep_loop(r["chosen"], 4))
    rej_rep = sum(1 for r in verified if _has_rep_loop(r["rejected"], 4))

    audit = {
        "is_smoke": is_smoke,
        "judge_model": used_model,
        "load_sec": round(load_sec, 1),
        "total_sec": round(time.time() - t0, 1),
        "est_usd": round(elapsed_usd(), 3),
        "pointwise_jobs": len(pw_jobs),
        "pointwise_parsed": pw_parsed,
        "pw_raw_samples": pw_raw_samples,
        "injected_refusal_prompts": injected_refusal_prompts,
        "low_chosen_dropped": low_chosen_dropped,
        "candidate_pairs": len(cand_pairs),
        "swap_checked": n_checked,
        "swap_consistent": len(verified),
        "swap_agreement_pct": round(100.0 * len(verified) / max(1, n_checked), 1),
        "agreed_high_wins": agreed_ab,
        "agreed_low_wins": agreed_ba,
        "position_flips_dropped": flipped,
        "ties_dropped": ties,
        "unparsed_dropped": unparsed,
        "prefs_train": len(prefs_train),
        "prefs_val": len(prefs_val),
        "answerable_pairs": ans_cnt,
        "unanswerable_pairs": ref_cnt,
        "chosen_rep_pct": round(100.0 * chosen_rep / max(1, len(verified)), 1),
        "rejected_rep_pct": round(100.0 * rej_rep / max(1, len(verified)), 1),
        "samples": sample_out,
    }
    audit_path = f"{config.ANALYTICS_DIR}/{'v2_judge_smoke_20.json' if is_smoke else 'v2_rl_prefs_audit.json'}"
    _write_json(audit_path, audit)
    data_vol.commit()
    print("JUDGE AUDIT:", json.dumps({k: v for k, v in audit.items() if k != "samples"}, indent=2), flush=True)
    return audit


@app.local_entrypoint()
def rollouts_and_smoke(n_smoke: int = 20):
    # Generate candidate rollouts
    r_sum = gen_rollouts_remote.remote()
    s_sum = judge_prefs_medgemma_remote.remote(max_prompts=n_smoke, is_smoke=True, max_usd=0.90)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_rollouts_summary.json", "w", encoding="utf-8") as fh:
        json.dump(r_sum, fh, indent=2)
    with open("analytics/v2_judge_smoke_20.json", "w", encoding="utf-8") as fh:
        json.dump(s_sum, fh, indent=2)
    print("Saved analytics/v2_rollouts_summary.json and analytics/v2_judge_smoke_20.json")


@app.local_entrypoint()
def smoke_judge(n_smoke: int = 20):
    # Run sample judge
    s_sum = judge_prefs_medgemma_remote.remote(max_prompts=n_smoke, is_smoke=True, max_usd=0.90)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_judge_smoke_20.json", "w", encoding="utf-8") as fh:
        json.dump(s_sum, fh, indent=2)
    print("Saved analytics/v2_judge_smoke_20.json")


@app.local_entrypoint()
def full_judge(max_usd: float = 3.60):
    # Run full judge
    j_sum = judge_prefs_medgemma_remote.remote(max_prompts=0, is_smoke=False, max_usd=max_usd)
    samples = j_sum.pop("samples", [])
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_rl_prefs_audit.json", "w", encoding="utf-8") as fh:
        json.dump(j_sum, fh, indent=2)
    os.makedirs("post_data_v2/rl", exist_ok=True)
    with open("post_data_v2/rl/sample_10_prefs.jsonl", "w", encoding="utf-8") as fh:
        for r in samples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Saved analytics/v2_rl_prefs_audit.json and post_data_v2/rl/sample_10_prefs.jsonl")
