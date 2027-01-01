from __future__ import annotations

import json
import math
import os
import shutil
import time

import modal
import numpy as np

import config
import post_common as pc

APP_NAME = "slm-125m-bio-v2-rl-train"
app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: data_vol}

POST_V2_DIR = f"{config.DATA_ROOT}/post_v2"
CUR_V2_DIR = f"{POST_V2_DIR}/curated"
RL_V2_DIR = f"{POST_V2_DIR}/rl"
CKPT_V2_DIR = f"{config.CKPT_DIR}/v2"
SFT_V2_DIR = f"{CKPT_V2_DIR}/sft"

QA_CLOSED_SYS = (
    "You are a biomedical assistant. Provide an accurate, concise biomedical "
    "answer based on established clinical and scientific knowledge."
)

# PyTorch RL image
rl_image = (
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


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int, min_lr: float) -> float:
    # Compute cosine LR
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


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


def _save_hf_ckpt(model, out_dir: str) -> None:
    # Save HF checkpoint
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for fname in os.listdir(config.TOKENIZER_DIR):
        shutil.copy(os.path.join(config.TOKENIZER_DIR, fname), out_dir)
    data_vol.commit()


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


def _seq_logprob(model, input_ids, attention_mask, labels):
    # Sum response logprobs
    import torch.nn.functional as F

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    logp = F.log_softmax(shift_logits, dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    sum_lp = (logp * valid).sum(dim=-1)
    tok_cnt = valid.sum(dim=-1).clamp(min=1)
    return sum_lp, tok_cnt


def _batch_generate(
    model,
    tok,
    prompts: list[str],
    device,
    max_new_tokens: int = 128,
    batch_size: int = 32,
) -> list[tuple[str, bool]]:
    # Generate greedy completions
    import torch

    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    eos_id = tok.eos_token_id
    out_pairs: list[tuple[str, bool]] = []
    model.eval()
    max_in = max(64, config.SEQ_LEN - max_new_tokens)

    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i : i + batch_size]
            enc = tok(
                batch_p,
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
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            p_len = in_ids.shape[1]
            for seq in gen:
                comp = seq[p_len:]
                hit_eos = bool((comp == eos_id).any().item()) if eos_id is not None else False
                txt = tok.decode(comp, skip_special_tokens=True).strip()
                out_pairs.append((txt, hit_eos))

    tok.padding_side = orig_side
    return out_pairs


def _eval_rl_gate(rl_model, sft_model, tok, device, tag: str) -> dict:
    # Evaluate RL gate
    prefs_val = _read_jsonl(f"{RL_V2_DIR}/prefs_val.jsonl")
    raft_val = _read_jsonl(f"{CUR_V2_DIR}/val_raft.jsonl")[:120]
    shared_val = _read_jsonl(f"{CUR_V2_DIR}/eval_qa_shared.jsonl")[:120]

    def score_grounded(model, rows: list[dict], q_key: str) -> tuple[dict, list[tuple[str, bool]]]:
        prompts = [pc.render_prompt(pc.build_user(r["context"], r[q_key]), system=pc.SYSTEM_PROMPT) for r in rows]
        outs = _batch_generate(model, tok, prompts, device, max_new_tokens=128, batch_size=32)
        ans_ok = ans_tot = ref_ok = ref_tot = 0
        faith_ok = rep_c = eos_c = 0
        num_sc, jacc_sc = [], []
        for r, (pred, hit_eos) in zip(rows, outs):
            if hit_eos:
                eos_c += 1
            if _has_rep_loop(pred, 4):
                rep_c += 1
            is_ref = pc.is_refusal(pred)
            if r.get("answerable", True):
                ans_tot += 1
                if not is_ref:
                    ans_ok += 1
                    gold = r.get("gold_context", r["context"])
                    if pc.is_faithful(pred, gold, 0.40):
                        faith_ok += 1
                    ns = pc.numeric_grounding_score(pred, gold)
                    if ns is not None:
                        num_sc.append(ns)
                    ref_ans = r.get("reference") or r.get("answer", "")
                    if ref_ans:
                        jacc_sc.append(pc.jaccard_words(pred, ref_ans))
            else:
                ref_tot += 1
                if is_ref:
                    ref_ok += 1
        rec_ref = ref_ok / max(1, ref_tot)
        prec_ref = ref_ok / max(1, ref_ok + (ans_tot - ans_ok))
        f1_ref = 2 * prec_ref * rec_ref / max(1e-9, prec_ref + rec_ref) if (prec_ref + rec_ref) > 0 else 0.0
        return {
            "n": len(rows),
            "answerable_recall_pct": round(100.0 * ans_ok / max(1, ans_tot), 1),
            "unanswerable_refusal_pct": round(100.0 * rec_ref, 1),
            "refusal_f1": round(f1_ref, 3),
            "faithfulness_pct": round(100.0 * faith_ok / max(1, ans_ok), 1),
            "numeric_grounding_pct": round(100.0 * sum(num_sc) / max(1, len(num_sc)), 1),
            "word_jaccard_pct": round(100.0 * sum(jacc_sc) / max(1, len(jacc_sc)), 2),
            "rep_4gram_pct": round(100.0 * rep_c / max(1, len(rows)), 1),
            "eos_stop_pct": round(100.0 * eos_c / max(1, len(rows)), 1),
        }, outs

    def score_closed(model, rows: list[dict]) -> tuple[dict, list[tuple[str, bool]]]:
        prompts = [pc.render_prompt(f"Question: {r['question'].strip()}", system=QA_CLOSED_SYS) for r in rows]
        outs = _batch_generate(model, tok, prompts, device, max_new_tokens=128, batch_size=32)
        jacc, rep_c, ref_c, eos_c = [], 0, 0, 0
        for r, (pred, hit_eos) in zip(rows, outs):
            if hit_eos:
                eos_c += 1
            if _has_rep_loop(pred, 4):
                rep_c += 1
            if pc.is_refusal(pred):
                ref_c += 1
            jacc.append(pc.jaccard_words(pred, r["answer"]))
        return {
            "n": len(rows),
            "word_jaccard_pct": round(100.0 * sum(jacc) / max(1, len(jacc)), 2),
            "spurious_refusal_pct": round(100.0 * ref_c / max(1, len(rows)), 1),
            "rep_4gram_pct": round(100.0 * rep_c / max(1, len(rows)), 1),
            "eos_stop_pct": round(100.0 * eos_c / max(1, len(rows)), 1),
        }, outs

    rl_g, rl_g_outs = score_grounded(rl_model, prefs_val, "prompt")
    sft_g, sft_g_outs = score_grounded(sft_model, prefs_val, "prompt")
    rl_r, _ = score_grounded(rl_model, raft_val, "question")
    sft_r, _ = score_grounded(sft_model, raft_val, "question")
    rl_c, rl_c_outs = score_closed(rl_model, shared_val)
    sft_c, sft_c_outs = score_closed(sft_model, shared_val)

    # Sample eval outputs
    samples = []
    ans_idx = [i for i, r in enumerate(prefs_val) if r.get("answerable", True)][:5]
    ref_idx = [i for i, r in enumerate(prefs_val) if not r.get("answerable", True)][:3]
    for idx in ans_idx + ref_idx:
        r = prefs_val[idx]
        samples.append(
            {
                "split": "grounded_ans" if r["answerable"] else "grounded_unans",
                "question": r["prompt"],
                "reference": r["reference"],
                "sft_v2_output": sft_g_outs[idx][0],
                f"{tag}_output": rl_g_outs[idx][0],
            }
        )
    for idx in range(min(2, len(shared_val))):
        r = shared_val[idx]
        samples.append(
            {
                "split": "closed_shared",
                "question": r["question"],
                "reference": r["answer"],
                "sft_v2_output": sft_c_outs[idx][0],
                f"{tag}_output": rl_c_outs[idx][0],
            }
        )

    return {
        f"{tag}_grounded_val": rl_g,
        "sft_v2_grounded_val": sft_g,
        f"{tag}_raft_val": rl_r,
        "sft_v2_raft_val": sft_r,
        f"{tag}_closed_shared": rl_c,
        "sft_v2_closed_shared": sft_c,
        "samples": samples,
    }


def _cap_refusal_pairs(rows: list[dict], refusal_cap: float = 0.08, seed: int = 2027) -> list[dict]:
    # Cap refusal ratio
    ans = [r for r in rows if r.get("answerable", True)]
    ref = [r for r in rows if not r.get("answerable", True)]
    max_ref = int(len(ans) * refusal_cap / max(0.01, 1.0 - refusal_cap))
    rng = np.random.default_rng(seed)
    if len(ref) > max_ref:
        idx = rng.permutation(len(ref))[:max_ref]
        ref = [ref[int(i)] for i in idx]
    out = ans + ref
    rng.shuffle(out)
    return out


@app.function(image=rl_image, gpu="H100", cpu=4.0, memory=32_768, volumes=VOLUMES, timeout=60 * 30)
def run_dpo_v2_remote(
    beta: float = 2.0,
    nll_alpha: float = 0.25,
    lr: float = 1.2e-5,
    epochs: int = 2,
    refusal_cap: float = 0.08,
    batch_size: int = 16,
    grad_accum: int = 2,
) -> dict:
    # Train DPO policy
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    rate = 4.65 / 3600.0
    data_vol.reload()
    device = torch.device("cuda:0")
    torch.manual_seed(1337)

    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    policy = AutoModelForCausalLM.from_pretrained(SFT_V2_DIR, torch_dtype=torch.bfloat16).to(device)
    ref = AutoModelForCausalLM.from_pretrained(SFT_V2_DIR, torch_dtype=torch.bfloat16).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    tr_raw = _cap_refusal_pairs(_read_jsonl(f"{RL_V2_DIR}/prefs_train.jsonl"), refusal_cap=refusal_cap)
    va_raw = _read_jsonl(f"{RL_V2_DIR}/prefs_val.jsonl")
    print(f"[dpo_v2] train_pairs={len(tr_raw)} (refusal_cap={refusal_cap:.0%}) val_pairs={len(va_raw)}", flush=True)
    max_len = config.SEQ_LEN

    def encode_split(rows: list[dict]):
        out = []
        for r in rows:
            pr = pc.render_prompt(pc.build_user(r["context"], r["prompt"]), system=pc.SYSTEM_PROMPT)
            p_ids = tok.encode(pr, add_special_tokens=False)
            c_ids = tok.encode(pc.render_completion(r["chosen"]), add_special_tokens=False)
            r_ids = tok.encode(pc.render_completion(r["rejected"]), add_special_tokens=False)
            fc = (p_ids + c_ids)[:max_len]
            fr = (p_ids + r_ids)[:max_len]
            mc = min(len(p_ids), len(fc))
            mr = min(len(p_ids), len(fr))
            lc = [-100] * mc + fc[mc:]
            lr_l = [-100] * mr + fr[mr:]
            if sum(1 for x in lc if x != -100) >= 2 and sum(1 for x in lr_l if x != -100) >= 2:
                out.append((fc, lc, fr, lr_l))
        return out

    tr_data = encode_split(tr_raw)
    va_data = encode_split(va_raw)

    def pad_items(items):
        ml = max(len(x[0]) for x in items)
        pad_id = tok.pad_token_id or 0
        ids = torch.full((len(items), ml), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((len(items), ml), dtype=torch.long, device=device)
        lab = torch.full((len(items), ml), -100, dtype=torch.long, device=device)
        for i, (ix, lx) in enumerate(items):
            ids[i, : len(ix)] = torch.tensor(ix, dtype=torch.long)
            att[i, : len(ix)] = 1
            lab[i, : len(lx)] = torch.tensor(lx, dtype=torch.long)
        return ids, att, lab

    def eval_dpo() -> tuple[float, float, float]:
        policy.eval()
        wins = 0
        margins, losses = [], []
        with torch.no_grad():
            for i in range(0, len(va_data), batch_size):
                sel = va_data[i : i + batch_size]
                cx, ca, cy = pad_items([(s[0], s[1]) for s in sel])
                rx, ra, ry = pad_items([(s[2], s[3]) for s in sel])
                pi_c, cnt_c = _seq_logprob(policy, cx, ca, cy)
                pi_r, cnt_r = _seq_logprob(policy, rx, ra, ry)
                ref_c, _ = _seq_logprob(ref, cx, ca, cy)
                ref_r, _ = _seq_logprob(ref, rx, ra, ry)
                mg = beta * (((pi_c - ref_c) / cnt_c) - ((pi_r - ref_r) / cnt_r))
                wins += int((mg > 0).sum().item())
                margins.extend(mg.cpu().tolist())
                losses.append(float(-F.logsigmoid(mg).mean().item()))
        policy.train()
        return wins / max(1, len(va_data)), float(np.mean(margins)), float(np.mean(losses))

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    eff_bs = batch_size * grad_accum
    total_steps = math.ceil(len(tr_data) / eff_bs) * epochs
    warmup = max(5, int(0.06 * total_steps))
    out_dir = f"{CKPT_V2_DIR}/dpo"

    best_val_loss = float("inf")
    best_ep = 0
    curve: list[dict] = []
    opt_step = 0

    for ep in range(epochs):
        perm = np.random.default_rng(77 + ep).permutation(len(tr_data))
        policy.train()
        for start in range(0, len(perm), eff_bs):
            chunk = [tr_data[j] for j in perm[start : start + eff_bs]]
            cur_lr = _cosine_lr(opt_step, total_steps, lr, warmup, lr * 0.1)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            n_micro = math.ceil(len(chunk) / batch_size)
            loss_acc = mg_acc = acc_acc = 0.0
            for m_i in range(0, len(chunk), batch_size):
                sel = chunk[m_i : m_i + batch_size]
                cx, ca, cy = pad_items([(s[0], s[1]) for s in sel])
                rx, ra, ry = pad_items([(s[2], s[3]) for s in sel])
                pi_c, cnt_c = _seq_logprob(policy, cx, ca, cy)
                pi_r, cnt_r = _seq_logprob(policy, rx, ra, ry)
                with torch.no_grad():
                    ref_c, _ = _seq_logprob(ref, cx, ca, cy)
                    ref_r, _ = _seq_logprob(ref, rx, ra, ry)
                margin = beta * (((pi_c - ref_c) / cnt_c) - ((pi_r - ref_r) / cnt_r))
                dpo_loss = -F.logsigmoid(margin).mean()
                nll_loss = -(pi_c / cnt_c).mean()
                loss = dpo_loss + nll_alpha * nll_loss
                (loss / n_micro).backward()
                loss_acc += float(dpo_loss.item()) / n_micro
                mg_acc += float(margin.mean().item()) / n_micro
                acc_acc += float((margin > 0).float().mean().item()) / n_micro

            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            opt_step += 1

            if opt_step % 15 == 0 or opt_step == total_steps:
                row = {
                    "step": opt_step,
                    "epoch": ep + 1,
                    "dpo_loss": round(loss_acc, 4),
                    "margin": round(mg_acc, 4),
                    "reward_acc": round(acc_acc, 4),
                    "lr": round(cur_lr, 8),
                    "usd": round((time.time() - t0) * rate, 4),
                }
                curve.append(row)
                print(
                    f"[dpo_v2 {opt_step}/{total_steps}] ep={ep+1} loss={loss_acc:.3f} "
                    f"margin={mg_acc:.3f} acc={acc_acc:.1%} usd=${row['usd']:.3f}",
                    flush=True,
                )

        v_acc, v_mg, v_loss = eval_dpo()
        print(f"[dpo_v2 ep {ep+1}] val_acc={v_acc:.2%} val_margin={v_mg:.3f} val_loss={v_loss:.4f}", flush=True)
        curve.append(
            {
                "step": opt_step,
                "epoch": ep + 1,
                "val_reward_acc": round(v_acc, 4),
                "val_margin": round(v_mg, 4),
                "val_loss": round(v_loss, 4),
            }
        )
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_ep = ep + 1
            _save_hf_ckpt(policy, out_dir)

    best_dpo = AutoModelForCausalLM.from_pretrained(out_dir, torch_dtype=torch.bfloat16).to(device)
    gate = _eval_rl_gate(best_dpo, ref, tok, device, "dpo_v2")
    final_acc, final_mg, final_loss = eval_dpo()

    summary = {
        "tag": "dpo_v2",
        "init_dir": SFT_V2_DIR,
        "out_dir": out_dir,
        "train_pairs": len(tr_data),
        "val_pairs": len(va_data),
        "beta": beta,
        "nll_alpha": nll_alpha,
        "lr": lr,
        "epochs": epochs,
        "best_epoch": best_ep,
        "steps": opt_step,
        "best_val_loss": round(best_val_loss, 4),
        "final_val_reward_acc": round(final_acc, 4),
        "final_val_margin": round(final_mg, 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "est_usd": round((time.time() - t0) * rate, 4),
        "curve": curve,
        "gate": gate,
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_dpo.json", summary)
    data_vol.commit()
    print("DPO V2 GATE:", json.dumps({k: v for k, v in gate.items() if k != "samples"}, indent=2), flush=True)
    return summary


def _grpo_verifiable_reward(comp: str, ctx: str, ref_ans: str, answerable: bool) -> float:
    # Score verifiable reward
    refused = pc.is_refusal(comp)
    rep = _has_rep_loop(comp, 4)
    if not answerable:
        if refused and not rep and len(comp) <= 220:
            return 1.0
        if refused:
            return 0.70
        return 0.0
    if refused:
        return 0.0
    ng = pc.numeric_grounding_score(comp, ctx)
    num_r = 0.35 * (ng if ng is not None else 0.75)
    faith_r = 0.25 if pc.is_faithful(comp, ctx, 0.42) else 0.05
    jacc_r = 0.20 * min(1.0, pc.jaccard_words(comp, ref_ans) * 2.5)
    clean_r = 0.20 if (not rep and 12 <= len(comp) <= 500) else 0.0
    return min(1.0, num_r + faith_r + jacc_r + clean_r)


@app.function(image=rl_image, gpu="H100", cpu=4.0, memory=32_768, volumes=VOLUMES, timeout=60 * 35)
def run_grpo_v2_remote(
    n_prompts: int = 1200,
    prompts_per_step: int = 4,
    group_size: int = 6,
    kl_coef: float = 0.04,
    lr: float = 1.2e-5,
    max_usd: float = 1.50,
) -> dict:
    # Train GRPO policy
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    rate = 4.65 / 3600.0
    data_vol.reload()
    device = torch.device("cuda:0")
    torch.manual_seed(1337)

    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    policy = AutoModelForCausalLM.from_pretrained(SFT_V2_DIR, torch_dtype=torch.bfloat16).to(device)
    ref = AutoModelForCausalLM.from_pretrained(SFT_V2_DIR, torch_dtype=torch.bfloat16).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    all_prompts = _read_jsonl(f"{CUR_V2_DIR}/rl_prompts.jsonl")
    rng = np.random.default_rng(2027)
    order = rng.permutation(len(all_prompts))[: min(n_prompts, len(all_prompts))]
    selected = [all_prompts[int(i)] for i in order]

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    total_steps = math.ceil(len(selected) / prompts_per_step)
    warmup = max(8, int(0.05 * total_steps))
    max_new = 128
    max_in = config.SEQ_LEN - max_new
    eos_id = tok.eos_token_id

    curve: list[dict] = []
    step_num = 0
    used_groups = 0
    rew_hist: list[float] = []

    for start in range(0, len(selected), prompts_per_step):
        if (time.time() - t0) * rate >= max_usd * 0.90:
            break
        batch_rows = selected[start : start + prompts_per_step]
        pr_strs = [
            pc.render_prompt(pc.build_user(r["context"].strip(), r["question"].strip()), system=pc.SYSTEM_PROMPT)
            for r in batch_rows
        ]
        enc = tok(
            pr_strs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_in,
            add_special_tokens=False,
            return_token_type_ids=False,
        )
        in_ids = enc["input_ids"].to(device)
        in_att = enc["attention_mask"].to(device)
        p_len = in_ids.shape[1]

        policy.eval()
        with torch.no_grad():
            gen = policy.generate(
                input_ids=in_ids,
                attention_mask=in_att,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                num_return_sequences=group_size,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

        comp_ids = gen[:, p_len:]
        texts = [tok.decode(seq, skip_special_tokens=True).strip() for seq in comp_ids]
        adv_list = []
        valid_mask = []
        batch_rews = []
        for bi, r in enumerate(batch_rows):
            sub_txts = texts[bi * group_size : (bi + 1) * group_size]
            rews = np.array(
                [_grpo_verifiable_reward(t, r["context"], r["answer"], bool(r.get("answerable", True))) for t in sub_txts],
                dtype=np.float32,
            )
            batch_rews.extend(rews.tolist())
            std = float(rews.std())
            if std < 1e-4:
                adv_list.extend([0.0] * group_size)
                valid_mask.extend([0.0] * group_size)
            else:
                used_groups += 1
                adv_list.extend(((rews - rews.mean()) / (std + 1e-6)).tolist())
                valid_mask.extend([1.0] * group_size)

        rew_hist.extend(batch_rews)
        step_num += 1
        if sum(valid_mask) < 1.0:
            continue

        # Build response mask
        att = torch.ones_like(gen)
        att[:, :p_len] = in_att.repeat_interleave(group_size, dim=0)
        lab = gen.clone()
        lab[:, :p_len] = -100
        for row_i in range(gen.shape[0]):
            after = comp_ids[row_i].tolist()
            if eos_id in after:
                cut = after.index(eos_id) + 1
                lab[row_i, p_len + cut :] = -100
                att[row_i, p_len + cut :] = 0

        adv_t = torch.tensor(adv_list, dtype=torch.float32, device=device)
        vmask_t = torch.tensor(valid_mask, dtype=torch.float32, device=device)

        cur_lr = _cosine_lr(step_num - 1, total_steps, lr, warmup, lr * 0.1)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        policy.train()
        pi_lp, tok_cnt = _seq_logprob(policy, gen, att, lab)
        with torch.no_grad():
            ref_lp, _ = _seq_logprob(ref, gen, att, lab)
        log_ratio = (ref_lp - pi_lp) / tok_cnt
        k3_kl = (torch.exp(log_ratio.clamp(-10.0, 10.0)) - 1.0 - log_ratio).clamp(min=0.0)
        pg_loss = -((pi_lp / tok_cnt) * adv_t * vmask_t).sum() / vmask_t.sum().clamp(min=1.0)
        kl_loss = (k3_kl * vmask_t).sum() / vmask_t.sum().clamp(min=1.0)
        loss = pg_loss + kl_coef * kl_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        if step_num % 20 == 0 or step_num == total_steps:
            usd = (time.time() - t0) * rate
            rec = {
                "step": step_num,
                "mean_reward": round(float(np.mean(batch_rews)), 4),
                "pg_loss": round(float(pg_loss.item()), 4),
                "kl": round(float(kl_loss.item()), 4),
                "usd": round(usd, 4),
            }
            curve.append(rec)
            print(
                f"[grpo_v2 {step_num}/{total_steps}] r={rec['mean_reward']:.3f} "
                f"kl={rec['kl']:.4f} usd=${usd:.3f}",
                flush=True,
            )

    out_dir = f"{CKPT_V2_DIR}/grpo"
    _save_hf_ckpt(policy, out_dir)
    gate = _eval_rl_gate(policy, ref, tok, device, "grpo_v2")

    summary = {
        "tag": "grpo_v2",
        "init_dir": SFT_V2_DIR,
        "out_dir": out_dir,
        "n_prompts": len(selected),
        "group_size": group_size,
        "kl_coef": kl_coef,
        "lr": lr,
        "steps": step_num,
        "active_groups": used_groups,
        "early_mean_reward": round(float(np.mean(rew_hist[:200])) if rew_hist else 0.0, 4),
        "late_mean_reward": round(float(np.mean(rew_hist[-200:])) if rew_hist else 0.0, 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "est_usd": round((time.time() - t0) * rate, 4),
        "curve": curve,
        "gate": gate,
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_grpo.json", summary)
    data_vol.commit()
    print("GRPO V2 GATE:", json.dumps({k: v for k, v in gate.items() if k != "samples"}, indent=2), flush=True)
    return summary


@app.function(image=rl_image, gpu="H100", cpu=4.0, memory=32_768, volumes=VOLUMES, timeout=60 * 35)
def run_rlaif_ppo_v2_remote(
    rm_epochs: int = 3,
    rm_lr: float = 3e-5,
    ppo_steps: int = 180,
    prompts_per_step: int = 8,
    kl_coef: float = 0.05,
    ppo_lr: float = 1e-5,
    max_usd: float = 1.60,
) -> dict:
    # Train PPO policy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    rate = 4.65 / 3600.0
    data_vol.reload()
    device = torch.device("cuda:0")
    torch.manual_seed(1337)

    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    pad_id = tok.pad_token_id or 0

    class RewardModel(nn.Module):
        def __init__(self, base_dir: str):
            super().__init__()
            self.backbone = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16).model
            self.head = nn.Linear(config.MODEL.hidden_size, 1, dtype=torch.bfloat16)

        def forward(self, input_ids, attention_mask):
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            last_idx = attention_mask.sum(dim=1).clamp(min=1) - 1
            pooled = h[torch.arange(h.size(0), device=h.device), last_idx]
            return self.head(pooled).squeeze(-1).float()

    rm = RewardModel(SFT_V2_DIR).to(device)
    tr_raw = _cap_refusal_pairs(_read_jsonl(f"{RL_V2_DIR}/prefs_train.jsonl"), refusal_cap=0.10)
    va_raw = _read_jsonl(f"{RL_V2_DIR}/prefs_val.jsonl")
    max_len = config.SEQ_LEN

    def enc_rm(rows: list[dict]):
        out = []
        for r in rows:
            pr = pc.render_prompt(pc.build_user(r["context"], r["prompt"]), system=pc.SYSTEM_PROMPT)
            p_ids = tok.encode(pr, add_special_tokens=False)
            c_ids = (p_ids + tok.encode(pc.render_completion(r["chosen"]), add_special_tokens=False))[:max_len]
            r_ids = (p_ids + tok.encode(pc.render_completion(r["rejected"]), add_special_tokens=False))[:max_len]
            out.append((c_ids, r_ids))
        return out

    rm_tr = enc_rm(tr_raw)
    rm_va = enc_rm(va_raw)

    def pad_rm(seqs):
        ml = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            att[i, : len(s)] = 1
        return ids, att

    rm_opt = torch.optim.AdamW(rm.parameters(), lr=rm_lr, betas=(0.9, 0.95), weight_decay=0.01)
    rm_bs = 16
    best_rm_acc = -1.0
    best_rm_state = None
    rm_curve: list[dict] = []

    for ep in range(rm_epochs):
        perm = np.random.default_rng(90 + ep).permutation(len(rm_tr))
        rm.train()
        for i in range(0, len(perm), rm_bs):
            sel = [rm_tr[j] for j in perm[i : i + rm_bs]]
            cx, ca = pad_rm([s[0] for s in sel])
            rx, ra = pad_rm([s[1] for s in sel])
            rw = rm(cx, ca)
            rl = rm(rx, ra)
            loss = -F.logsigmoid(rw - rl).mean()
            rm_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            rm_opt.step()

        rm.eval()
        wins = 0
        gaps = []
        with torch.no_grad():
            for i in range(0, len(rm_va), rm_bs):
                sel = rm_va[i : i + rm_bs]
                cx, ca = pad_rm([s[0] for s in sel])
                rx, ra = pad_rm([s[1] for s in sel])
                diff = rm(cx, ca) - rm(rx, ra)
                wins += int((diff > 0).sum().item())
                gaps.extend(diff.cpu().tolist())
        v_acc = wins / max(1, len(rm_va))
        rm_curve.append({"epoch": ep + 1, "val_acc": round(v_acc, 4), "val_gap": round(float(np.mean(gaps)), 4)})
        print(f"[rm_v2 ep {ep+1}] val_acc={v_acc:.2%} val_gap={np.mean(gaps):.3f}", flush=True)
        if v_acc >= best_rm_acc:
            best_rm_acc = v_acc
            best_rm_state = {k: v.detach().cpu().clone() for k, v in rm.state_dict().items()}

    if best_rm_state is not None:
        rm.load_state_dict({k: v.to(device) for k, v in best_rm_state.items()})
    rm.eval()
    for p in rm.parameters():
        p.requires_grad_(False)

    # Run clipped PPO
    policy = AutoModelForCausalLM.from_pretrained(SFT_V2_DIR, torch_dtype=torch.bfloat16).to(device)
    ref = AutoModelForCausalLM.from_pretrained(SFT_V2_DIR, torch_dtype=torch.bfloat16).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    tok.padding_side = "left"
    eos_id = tok.eos_token_id
    all_prompts = _read_jsonl(f"{CUR_V2_DIR}/rl_prompts.jsonl")
    rng = np.random.default_rng(2028)
    order = rng.permutation(len(all_prompts))
    opt = torch.optim.AdamW(policy.parameters(), lr=ppo_lr, betas=(0.9, 0.95), weight_decay=0.01)
    max_new = 128
    max_in = config.SEQ_LEN - max_new
    ppo_curve: list[dict] = []
    rew_hist: list[float] = []
    clip_eps = 0.2

    for step in range(1, ppo_steps + 1):
        if (time.time() - t0) * rate >= max_usd * 0.90:
            break
        idxs = [int(order[((step - 1) * prompts_per_step + k) % len(order)]) for k in range(prompts_per_step)]
        batch_rows = [all_prompts[i] for i in idxs]
        pr_strs = [
            pc.render_prompt(pc.build_user(r["context"].strip(), r["question"].strip()), system=pc.SYSTEM_PROMPT)
            for r in batch_rows
        ]
        enc = tok(
            pr_strs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_in,
            add_special_tokens=False,
            return_token_type_ids=False,
        )
        in_ids = enc["input_ids"].to(device)
        in_att = enc["attention_mask"].to(device)
        p_len = in_ids.shape[1]

        policy.eval()
        with torch.no_grad():
            gen = policy.generate(
                input_ids=in_ids,
                attention_mask=in_att,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.80,
                top_p=0.92,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

            comp_ids = gen[:, p_len:]
            att = torch.ones_like(gen)
            att[:, :p_len] = in_att
            lab = gen.clone()
            lab[:, :p_len] = -100
            texts = []
            for bi in range(gen.shape[0]):
                after = comp_ids[bi].tolist()
                if eos_id in after:
                    cut = after.index(eos_id) + 1
                    lab[bi, p_len + cut :] = -100
                    att[bi, p_len + cut :] = 0
                texts.append(tok.decode(comp_ids[bi], skip_special_tokens=True).strip())

            rm_scores = rm(gen, att)
            rep_pen = torch.tensor(
                [-0.75 if _has_rep_loop(t, 4) else 0.0 for t in texts],
                dtype=torch.float32,
                device=device,
            )
            old_lp, tok_cnt = _seq_logprob(policy, gen, att, lab)
            ref_lp, _ = _seq_logprob(ref, gen, att, lab)
            kl_seq = ((old_lp - ref_lp) / tok_cnt).clamp(-5.0, 5.0)
            total_r = rm_scores + rep_pen - kl_coef * kl_seq
            adv = (total_r - total_r.mean()) / (total_r.std() + 1e-6)
            rew_hist.extend(rm_scores.cpu().tolist())

        policy.train()
        for _ in range(2):
            new_lp, _ = _seq_logprob(policy, gen, att, lab)
            ratio = torch.exp(((new_lp - old_lp) / tok_cnt).clamp(-4.0, 4.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            log_r = (ref_lp - new_lp) / tok_cnt
            k3_kl = (torch.exp(log_r.clamp(-10.0, 10.0)) - 1.0 - log_r).clamp(min=0.0).mean()
            loss = -torch.min(surr1, surr2).mean() + kl_coef * k3_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        if step % 20 == 0 or step == ppo_steps:
            usd = (time.time() - t0) * rate
            rec = {
                "step": step,
                "rm_score": round(float(rm_scores.mean().item()), 4),
                "kl": round(float(k3_kl.item()), 4),
                "usd": round(usd, 4),
            }
            ppo_curve.append(rec)
            print(f"[rlaif_ppo_v2 {step}/{ppo_steps}] rm={rec['rm_score']:.3f} kl={rec['kl']:.4f} usd=${usd:.3f}", flush=True)

    out_dir = f"{CKPT_V2_DIR}/rlaif"
    _save_hf_ckpt(policy, out_dir)
    gate = _eval_rl_gate(policy, ref, tok, device, "rlaif_v2")

    summary = {
        "tag": "rlaif_v2",
        "init_dir": SFT_V2_DIR,
        "out_dir": out_dir,
        "rm_best_val_acc": round(best_rm_acc, 4),
        "rm_curve": rm_curve,
        "ppo_steps": len(ppo_curve) * 20,
        "kl_coef": kl_coef,
        "early_rm_score": round(float(np.mean(rew_hist[:80])) if rew_hist else 0.0, 4),
        "late_rm_score": round(float(np.mean(rew_hist[-80:])) if rew_hist else 0.0, 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "est_usd": round((time.time() - t0) * rate, 4),
        "ppo_curve": ppo_curve,
        "gate": gate,
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_rlaif.json", summary)
    data_vol.commit()
    print("RLAIF V2 GATE:", json.dumps({k: v for k, v in gate.items() if k != "samples"}, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def dpo_v2(beta: float = 2.0, nll_alpha: float = 0.25, lr: float = 1.2e-5, epochs: int = 2, refusal_cap: float = 0.08):
    # Launch DPO training
    res = run_dpo_v2_remote.remote(beta=beta, nll_alpha=nll_alpha, lr=lr, epochs=epochs, refusal_cap=refusal_cap)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_dpo.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("Saved analytics/v2_dpo.json")


@app.local_entrypoint()
def grpo_v2(n_prompts: int = 1200, kl_coef: float = 0.04, lr: float = 1.2e-5):
    # Launch GRPO training
    res = run_grpo_v2_remote.remote(n_prompts=n_prompts, kl_coef=kl_coef, lr=lr)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_grpo.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("Saved analytics/v2_grpo.json")


@app.local_entrypoint()
def rlaif_v2(ppo_steps: int = 180, kl_coef: float = 0.05, ppo_lr: float = 1e-5):
    # Launch PPO training
    res = run_rlaif_ppo_v2_remote.remote(ppo_steps=ppo_steps, kl_coef=kl_coef, ppo_lr=ppo_lr)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_rlaif.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("Saved analytics/v2_rlaif.json")
