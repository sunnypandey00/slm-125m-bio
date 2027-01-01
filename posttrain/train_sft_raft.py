from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections import defaultdict

import modal

import config
import post_common as pc

APP_NAME = "slm-125m-bio-v2-train"
app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: data_vol}

POST_V2_DIR = f"{config.DATA_ROOT}/post_v2"
CUR_V2_DIR = f"{POST_V2_DIR}/curated"
TOK_V2_DIR = f"{POST_V2_DIR}/tokens"
CKPT_V2_DIR = f"{config.CKPT_DIR}/v2"

QA_CLOSED_SYS = (
    "You are a biomedical assistant. Provide an accurate, concise biomedical "
    "answer based on established clinical and scientific knowledge."
)
INSTRUCT_GROUNDED_SYS = (
    "You are a biomedical assistant. Follow the user's instruction strictly "
    "using ONLY the provided context."
)

# PyTorch training image
train_image = (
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


def _write_json(path: str, payload: dict) -> None:
    # Write JSON file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _read_jsonl(path: str) -> list[dict]:
    # Read JSONL file
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _save_hf_ckpt(model, out_dir: str) -> None:
    # Save HF checkpoint
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for fname in os.listdir(config.TOKENIZER_DIR):
        shutil.copy(os.path.join(config.TOKENIZER_DIR, fname), out_dir)
    data_vol.commit()


def _batch_generate(
    model,
    tok,
    prompts: list[str],
    device,
    max_new_tokens: int = 160,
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


def _run_sft_core(
    tag: str,
    init_dir: str,
    tokens_dir: str,
    out_dir: str,
    epochs: int,
    lr: float,
    micro_bs: int = 32,
    grad_accum: int = 2,
    kl_beta: float = 0.0,
) -> tuple[dict, object]:
    # Train masked SFT
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    device = torch.device("cuda:0")
    torch.manual_seed(1337)
    t0 = time.time()
    rate_per_sec = 4.65 / 3600.0

    model = AutoModelForCausalLM.from_pretrained(init_dir, torch_dtype=torch.bfloat16).to(device)
    ref_model = None
    if kl_beta > 0.0:
        ref_model = AutoModelForCausalLM.from_pretrained(init_dir, torch_dtype=torch.bfloat16).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    tr = np.load(f"{tokens_dir}/train.npz")
    va = np.load(f"{tokens_dir}/val.npz")
    tr_ids, tr_lab, tr_mask = tr["input_ids"], tr["labels"], tr["attention_mask"]
    va_ids, va_lab, va_mask = va["input_ids"], va["labels"], va["attention_mask"]

    def eval_val() -> tuple[float, float]:
        model.eval()
        ce_sum = 0.0
        kl_sum = 0.0
        n_batches = 0
        with torch.no_grad():
            for i in range(0, len(va_ids), micro_bs):
                x = torch.from_numpy(va_ids[i : i + micro_bs]).long().to(device)
                m = torch.from_numpy(va_mask[i : i + micro_bs]).long().to(device)
                y = torch.from_numpy(va_lab[i : i + micro_bs].astype(np.int64)).to(device)
                out = model(input_ids=x, attention_mask=m, labels=y)
                ce_sum += float(out.loss.float().item())
                if ref_model is not None:
                    r_logits = ref_model(input_ids=x, attention_mask=m).logits[:, :-1, :].float()
                    p_logits = out.logits[:, :-1, :].float()
                    valid = (y[:, 1:] != -100).float()
                    log_p = F.log_softmax(p_logits, dim=-1)
                    log_r = F.log_softmax(r_logits, dim=-1)
                    tok_kl = (log_p.exp() * (log_p - log_r)).sum(dim=-1)
                    kl_val = (tok_kl * valid).sum() / valid.sum().clamp(min=1.0)
                    kl_sum += float(kl_val.item())
                n_batches += 1
        model.train()
        return ce_sum / max(1, n_batches), kl_sum / max(1, n_batches)

    init_val_loss, init_val_kl = eval_val()
    init_val_ppl = math.exp(min(20.0, init_val_loss))
    print(f"[{tag} ep 0] init_val_loss={init_val_loss:.4f} init_val_ppl={init_val_ppl:.2f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    eff_bs = micro_bs * grad_accum
    steps_per_ep = math.ceil(len(tr_ids) / eff_bs)
    total_steps = steps_per_ep * epochs
    warmup = max(8, int(0.05 * total_steps))

    best_val = float("inf")
    best_ep = 0
    curve: list[dict] = [
        {
            "step": 0,
            "epoch": 0,
            "val_loss": round(init_val_loss, 4),
            "val_ppl": round(init_val_ppl, 3),
        }
    ]
    opt_step = 0
    model.train()

    for ep in range(epochs):
        perm = np.random.default_rng(42 + ep).permutation(len(tr_ids))
        for start in range(0, len(perm), eff_bs):
            batch_sel = perm[start : start + eff_bs]
            cur_lr = _cosine_lr(opt_step, total_steps, lr, warmup, lr * 0.1)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            ce_acc = 0.0
            kl_acc = 0.0
            n_micro = math.ceil(len(batch_sel) / micro_bs)
            for j in range(0, len(batch_sel), micro_bs):
                sub = batch_sel[j : j + micro_bs]
                x = torch.from_numpy(tr_ids[sub]).long().to(device)
                m = torch.from_numpy(tr_mask[sub]).long().to(device)
                y = torch.from_numpy(tr_lab[sub].astype(np.int64)).to(device)
                out = model(input_ids=x, attention_mask=m, labels=y)
                ce_loss = out.loss
                loss = ce_loss
                kl_item = 0.0
                if ref_model is not None:
                    with torch.no_grad():
                        r_logits = ref_model(input_ids=x, attention_mask=m).logits[:, :-1, :].float()
                        log_r = F.log_softmax(r_logits, dim=-1)
                    p_logits = out.logits[:, :-1, :].float()
                    valid = (y[:, 1:] != -100).float()
                    log_p = F.log_softmax(p_logits, dim=-1)
                    tok_kl = (log_p.exp() * (log_p - log_r)).sum(dim=-1)
                    kl_loss = (tok_kl * valid).sum() / valid.sum().clamp(min=1.0)
                    loss = ce_loss + kl_beta * kl_loss
                    kl_item = float(kl_loss.item())
                (loss / n_micro).backward()
                ce_acc += float(ce_loss.item()) / n_micro
                kl_acc += kl_item / n_micro

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt_step += 1

            if opt_step % 25 == 0 or opt_step == total_steps:
                row = {
                    "step": opt_step,
                    "epoch": ep + 1,
                    "ce_loss": round(ce_acc, 4),
                    "kl_loss": round(kl_acc, 4),
                    "lr": round(cur_lr, 8),
                    "usd": round((time.time() - t0) * rate_per_sec, 4),
                }
                curve.append(row)
                print(
                    f"[{tag} {opt_step}/{total_steps}] ep={ep+1} ce={ce_acc:.3f} kl={kl_acc:.4f} "
                    f"lr={cur_lr:.2e} usd=${row['usd']:.3f}",
                    flush=True,
                )

        vloss, vkl = eval_val()
        vppl = math.exp(min(20.0, vloss))
        print(f"[{tag} ep {ep+1}] val_loss={vloss:.4f} val_ppl={vppl:.2f} val_kl={vkl:.4f}", flush=True)
        curve.append(
            {
                "step": opt_step,
                "epoch": ep + 1,
                "val_loss": round(vloss, 4),
                "val_ppl": round(vppl, 3),
                "val_kl": round(vkl, 4),
            }
        )
        if vloss < best_val:
            best_val = vloss
            best_ep = ep + 1
            _save_hf_ckpt(model, out_dir)

    if ref_model is not None:
        del ref_model
        torch.cuda.empty_cache()

    best_model = AutoModelForCausalLM.from_pretrained(out_dir, torch_dtype=torch.bfloat16).to(device)
    summary = {
        "tag": tag,
        "init_dir": init_dir,
        "out_dir": out_dir,
        "train_count": int(len(tr_ids)),
        "val_count": int(len(va_ids)),
        "epochs": epochs,
        "best_epoch": best_ep,
        "steps": opt_step,
        "lr": lr,
        "kl_beta": kl_beta,
        "init_val_loss": round(init_val_loss, 4),
        "init_val_ppl": round(init_val_ppl, 3),
        "best_val_loss": round(best_val, 4),
        "best_val_ppl": round(math.exp(min(20.0, best_val)), 3),
        "train_sec": round(time.time() - t0, 1),
        "est_usd_train": round((time.time() - t0) * rate_per_sec, 4),
        "curve": curve,
    }
    return summary, best_model


@app.function(image=train_image, gpu="H100", cpu=4.0, memory=32_768, volumes=VOLUMES, timeout=60 * 30)
def run_stage1_instruct_remote(epochs: int = 3, lr: float = 5e-5) -> dict:
    # Train Stage1 Instruct
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data_vol.reload()
    out_dir = f"{CKPT_V2_DIR}/instruct"
    summary, inst_model = _run_sft_core(
        tag="v2_instruct",
        init_dir=config.BASE_CKPT_DIR,
        tokens_dir=f"{TOK_V2_DIR}/instruct",
        out_dir=out_dir,
        epochs=epochs,
        lr=lr,
        micro_bs=32,
        grad_accum=2,
        kl_beta=0.0,
    )

    # Evaluate Instruct gate
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    val_rows = _read_jsonl(f"{CUR_V2_DIR}/instruct_val.jsonl")
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in val_rows:
        by_task[r["task"]].append(r)

    eval_rows: list[dict] = []
    for t in sorted(by_task):
        eval_rows.extend(by_task[t][:20])

    prompts = [
        pc.render_prompt(
            f"<context>\n{r['context'].strip()}\n</context>\n\nInstruction: {r['instruction'].strip()}",
            system=INSTRUCT_GROUNDED_SYS,
        )
        for r in eval_rows
    ]

    inst_outs = _batch_generate(inst_model, tok, prompts, device, max_new_tokens=160, batch_size=32)

    # Sample eval outputs
    showcase_idx = []
    seen_t = set()
    for idx, r in enumerate(eval_rows):
        if r["task"] not in seen_t:
            seen_t.add(r["task"])
            showcase_idx.append(idx)

    base_model = AutoModelForCausalLM.from_pretrained(config.BASE_CKPT_DIR, torch_dtype=torch.bfloat16).to(device)
    base_show_outs = _batch_generate(
        base_model, tok, [prompts[i] for i in showcase_idx], device, max_new_tokens=160, batch_size=8
    )

    json_ok = json_tot = 0
    faith_hits = 0
    num_scores: list[float] = []
    eos_hits = 0
    word_lens: list[int] = []
    per_task = defaultdict(lambda: {"n": 0, "faith": 0, "eos": 0})

    for r, (pred, hit_eos) in zip(eval_rows, inst_outs):
        t = r["task"]
        per_task[t]["n"] += 1
        if hit_eos:
            eos_hits += 1
            per_task[t]["eos"] += 1
        word_lens.append(len(pred.split()))
        min_ov = 0.30 if t in ("paraphrase", "summarize", "extract_json") else 0.40
        if pc.is_faithful(pred, r["context"], min_ov):
            faith_hits += 1
            per_task[t]["faith"] += 1
        ns = pc.numeric_grounding_score(pred, r["context"])
        if ns is not None:
            num_scores.append(ns)
        if t == "extract_json":
            json_tot += 1
            try:
                obj = json.loads(pred)
                if isinstance(obj, dict) and len(obj) >= 2:
                    json_ok += 1
            except Exception:
                pass

    samples = []
    for k, idx in enumerate(showcase_idx):
        r = eval_rows[idx]
        samples.append(
            {
                "task": r["task"],
                "doc_id": r["doc_id"],
                "context": r["context"][:500],
                "instruction": r["instruction"],
                "reference": r["response"],
                "base_output": base_show_outs[k][0][:350],
                "instruct_output": inst_outs[idx][0],
                "instruct_hit_eos": inst_outs[idx][1],
            }
        )

    gate = {
        "n_eval": len(eval_rows),
        "eos_stop_pct": round(100.0 * eos_hits / max(1, len(eval_rows)), 1),
        "faithfulness_pct": round(100.0 * faith_hits / max(1, len(eval_rows)), 1),
        "numeric_grounding_pct": round(100.0 * sum(num_scores) / max(1, len(num_scores)), 1),
        "extract_json_valid_pct": round(100.0 * json_ok / max(1, json_tot), 1),
        "extract_json_valid_count": f"{json_ok}/{json_tot}",
        "avg_words": round(sum(word_lens) / max(1, len(word_lens)), 1),
        "per_task": {
            t: {
                "n": v["n"],
                "faith_pct": round(100.0 * v["faith"] / max(1, v["n"]), 1),
                "eos_pct": round(100.0 * v["eos"] / max(1, v["n"]), 1),
            }
            for t, v in per_task.items()
        },
        "samples": samples,
    }
    summary["gate"] = gate
    _write_json(f"{config.ANALYTICS_DIR}/v2_stage1_instruct.json", summary)
    data_vol.commit()
    print("STAGE1 GATE:", json.dumps({k: v for k, v in gate.items() if k != "samples"}, indent=2), flush=True)
    return summary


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


@app.function(image=train_image, gpu="H100", cpu=4.0, memory=32_768, volumes=VOLUMES, timeout=60 * 35)
def run_stage2_sft_remote(epochs: int = 3, lr: float = 4e-5) -> dict:
    # Train Stage2 QA-SFT
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data_vol.reload()
    init_dir = f"{CKPT_V2_DIR}/instruct"
    out_dir = f"{CKPT_V2_DIR}/sft"
    summary, sft_model = _run_sft_core(
        tag="v2_sft",
        init_dir=init_dir,
        tokens_dir=f"{TOK_V2_DIR}/sft",
        out_dir=out_dir,
        epochs=epochs,
        lr=lr,
        micro_bs=32,
        grad_accum=2,
        kl_beta=0.0,
    )

    # Evaluate dual splits
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)

    disjoint_rows = _read_jsonl(f"{CUR_V2_DIR}/eval_qa_disjoint.jsonl")[:200]
    shared_rows = _read_jsonl(f"{CUR_V2_DIR}/eval_qa_shared.jsonl")[:200]
    raft_val_rows = _read_jsonl(f"{CUR_V2_DIR}/val_raft.jsonl")[:120]

    def eval_closed(model, rows: list[dict]) -> tuple[dict, list[tuple[str, bool]]]:
        prompts = [pc.render_prompt(f"Question: {r['question'].strip()}", system=QA_CLOSED_SYS) for r in rows]
        outs = _batch_generate(model, tok, prompts, device, max_new_tokens=128, batch_size=32)
        f1s, eos_c, ref_c, rep_c, wlens = [], 0, 0, 0, []
        for r, (pred, hit_eos) in zip(rows, outs):
            if hit_eos:
                eos_c += 1
            if pc.is_refusal(pred):
                ref_c += 1
            if _has_rep_loop(pred, 4):
                rep_c += 1
            wlens.append(len(pred.split()))
            f1s.append(pc.jaccard_words(pred, r["answer"]))
        return {
            "n": len(rows),
            "avg_word_jaccard": round(100.0 * sum(f1s) / max(1, len(f1s)), 2),
            "eos_stop_pct": round(100.0 * eos_c / max(1, len(rows)), 1),
            "rep_4gram_pct": round(100.0 * rep_c / max(1, len(rows)), 1),
            "spurious_refusal_pct": round(100.0 * ref_c / max(1, len(rows)), 1),
            "avg_words": round(sum(wlens) / max(1, len(wlens)), 1),
        }, outs

    def eval_grounded(model, rows: list[dict]) -> tuple[dict, list[tuple[str, bool]]]:
        prompts = [pc.render_prompt(pc.build_user(r["context"], r["question"]), system=pc.SYSTEM_PROMPT) for r in rows]
        outs = _batch_generate(model, tok, prompts, device, max_new_tokens=128, batch_size=32)
        ans_ok = ans_tot = ref_ok = ref_tot = 0
        faith_ok = rep_c = 0
        num_sc = []
        for r, (pred, _) in zip(rows, outs):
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
            else:
                ref_tot += 1
                if is_ref:
                    ref_ok += 1
        return {
            "n": len(rows),
            "answerable_recall_pct": round(100.0 * ans_ok / max(1, ans_tot), 1),
            "unanswerable_refusal_pct": round(100.0 * ref_ok / max(1, ref_tot), 1),
            "faithfulness_on_answered_pct": round(100.0 * faith_ok / max(1, ans_ok), 1),
            "numeric_grounding_pct": round(100.0 * sum(num_sc) / max(1, len(num_sc)), 1),
            "rep_4gram_pct": round(100.0 * rep_c / max(1, len(rows)), 1),
        }, outs

    sft_disj, sft_disj_outs = eval_closed(sft_model, disjoint_rows)
    sft_shared, sft_shared_outs = eval_closed(sft_model, shared_rows)
    sft_grounded, sft_raft_outs = eval_grounded(sft_model, raft_val_rows)

    # Compare Stage1 baseline
    inst_model = AutoModelForCausalLM.from_pretrained(init_dir, torch_dtype=torch.bfloat16).to(device)
    inst_disj, inst_disj_outs = eval_closed(inst_model, disjoint_rows)
    inst_shared, inst_shared_outs = eval_closed(inst_model, shared_rows)
    inst_grounded, inst_raft_outs = eval_grounded(inst_model, raft_val_rows)

    # Collect eval samples
    samples = []
    for k in range(min(4, len(shared_rows))):
        samples.append(
            {
                "split": "closed_shared",
                "question": shared_rows[k]["question"],
                "reference": shared_rows[k]["answer"],
                "stage1_output": inst_shared_outs[k][0],
                "sft_v2_output": sft_shared_outs[k][0],
            }
        )
    for k in range(min(3, len(disjoint_rows))):
        samples.append(
            {
                "split": "closed_disjoint",
                "question": disjoint_rows[k]["question"],
                "reference": disjoint_rows[k]["answer"],
                "stage1_output": inst_disj_outs[k][0],
                "sft_v2_output": sft_disj_outs[k][0],
            }
        )
    for k in range(min(3, len(raft_val_rows))):
        samples.append(
            {
                "split": "raft_val",
                "answerable": raft_val_rows[k].get("answerable", True),
                "question": raft_val_rows[k]["question"],
                "reference": raft_val_rows[k]["answer"],
                "stage1_output": inst_raft_outs[k][0],
                "sft_v2_output": sft_raft_outs[k][0],
            }
        )

    gate = {
        "sft_v2_closed_disjoint": sft_disj,
        "stage1_closed_disjoint": inst_disj,
        "sft_v2_closed_shared": sft_shared,
        "stage1_closed_shared": inst_shared,
        "sft_v2_raft_val": sft_grounded,
        "stage1_raft_val": inst_grounded,
        "samples": samples,
    }
    summary["gate"] = gate
    _write_json(f"{config.ANALYTICS_DIR}/v2_stage2_sft.json", summary)
    data_vol.commit()
    print("STAGE2 GATE:", json.dumps({k: v for k, v in gate.items() if k != "samples"}, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def stage1_instruct(epochs: int = 3, lr: float = 5e-5):
    # Launch Stage1 job
    res = run_stage1_instruct_remote.remote(epochs=epochs, lr=lr)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_stage1_instruct.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("Saved analytics/v2_stage1_instruct.json")


@app.local_entrypoint()
def stage2_sft(epochs: int = 3, lr: float = 4e-5):
    # Launch Stage2 job
    res = run_stage2_sft_remote.remote(epochs=epochs, lr=lr)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_stage2_sft.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("Saved analytics/v2_stage2_sft.json")


@app.function(image=train_image, gpu="H100", cpu=4.0, memory=32_768, volumes=VOLUMES, timeout=60 * 40)
def run_stage3_raft_remote(
    variant: str = "dpo_kl",
    parent: str = "dpo",
    kl_beta: float = 0.05,
    epochs: int = 3,
    lr: float = 3e-5,
) -> dict:
    # Train Stage3 RAFT
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data_vol.reload()
    init_dir = f"{CKPT_V2_DIR}/{parent}"
    out_dir = f"{CKPT_V2_DIR}/raft_{variant}"
    tag = f"v2_raft_{variant}"

    summary, raft_model = _run_sft_core(
        tag=tag,
        init_dir=init_dir,
        tokens_dir=f"{TOK_V2_DIR}/raft",
        out_dir=out_dir,
        epochs=epochs,
        lr=lr,
        micro_bs=16,
        grad_accum=4,
        kl_beta=kl_beta,
    )

    # Evaluate RAFT gate
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    parent_model = AutoModelForCausalLM.from_pretrained(init_dir, torch_dtype=torch.bfloat16).to(device)

    raft_eval = _read_jsonl(f"{CUR_V2_DIR}/eval_raft_disjoint.jsonl")[:200]
    shared_eval = _read_jsonl(f"{CUR_V2_DIR}/eval_qa_shared.jsonl")[:120]
    prefs_val = _read_jsonl(f"{POST_V2_DIR}/rl/prefs_val.jsonl")

    def eval_multi(model, rows: list[dict], q_key: str) -> tuple[dict, list[tuple[str, bool]]]:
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

    def eval_closed(model, rows: list[dict]) -> tuple[dict, list[tuple[str, bool]]]:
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

    raft_m, raft_m_outs = eval_multi(raft_model, raft_eval, "question")
    par_m, par_m_outs = eval_multi(parent_model, raft_eval, "question")
    raft_g, _ = eval_multi(raft_model, prefs_val, "prompt")
    par_g, _ = eval_multi(parent_model, prefs_val, "prompt")
    raft_c, raft_c_outs = eval_closed(raft_model, shared_eval)
    par_c, par_c_outs = eval_closed(parent_model, shared_eval)

    # Sample eval outputs
    samples = []
    ans_idx = [i for i, r in enumerate(raft_eval) if r.get("answerable", True)][:5]
    ref_idx = [i for i, r in enumerate(raft_eval) if not r.get("answerable", True)][:3]
    for idx in ans_idx + ref_idx:
        r = raft_eval[idx]
        samples.append(
            {
                "split": "raft_disjoint_ans" if r["answerable"] else "raft_disjoint_unans",
                "question": r["question"],
                "reference": r["answer"],
                f"parent_{parent}_output": par_m_outs[idx][0],
                f"{tag}_output": raft_m_outs[idx][0],
            }
        )
    for idx in range(min(2, len(shared_eval))):
        r = shared_eval[idx]
        samples.append(
            {
                "split": "closed_shared",
                "question": r["question"],
                "reference": r["answer"],
                f"parent_{parent}_output": par_c_outs[idx][0],
                f"{tag}_output": raft_c_outs[idx][0],
            }
        )

    gate = {
        f"{tag}_raft_disjoint": raft_m,
        f"parent_{parent}_raft_disjoint": par_m,
        f"{tag}_grounded_val": raft_g,
        f"parent_{parent}_grounded_val": par_g,
        f"{tag}_closed_shared": raft_c,
        f"parent_{parent}_closed_shared": par_c,
        "samples": samples,
    }
    summary["variant"] = variant
    summary["parent"] = parent
    summary["gate"] = gate
    _write_json(f"{config.ANALYTICS_DIR}/v2_raft_{variant}.json", summary)
    data_vol.commit()
    print(f"RAFT {variant.upper()} GATE:", json.dumps({k: v for k, v in gate.items() if k != "samples"}, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def stage3_raft(variant: str = "dpo_kl", parent: str = "dpo", kl_beta: float = 0.05, epochs: int = 3, lr: float = 3e-5):
    # Launch Stage3 RAFT
    res = run_stage3_raft_remote.remote(variant=variant, parent=parent, kl_beta=kl_beta, epochs=epochs, lr=lr)
    os.makedirs("analytics", exist_ok=True)
    path = f"analytics/v2_raft_{variant}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"Saved {path}")
