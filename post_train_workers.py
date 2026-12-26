from __future__ import annotations

import json
import math
import os
import shutil
import time

import numpy as np

import config
import post_common as pc


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int, min_lr: float) -> float:
    # Compute cosine schedule
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _commit_volume() -> None:
    # Commit Modal volume
    try:
        import modal

        modal.Volume.from_name(config.VOLUME_NAME).commit()
    except Exception:
        pass


def _save_hf_model(model, out_dir: str) -> None:
    # Persist HF checkpoint
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for fname in os.listdir(config.TOKENIZER_DIR):
        shutil.copy(os.path.join(config.TOKENIZER_DIR, fname), out_dir)
    _commit_volume()


def _write_json(path: str, payload: dict) -> None:
    # Write analytics JSON
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _seq_logprob(model, input_ids, attention_mask, labels):
    # Sum token logprobs
    import torch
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


def sft_ddp_worker(rank: int, world_size: int, args: dict) -> None:
    # Run masked SFT
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForCausalLM

    is_master = rank == 0
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", args.get("port", "29501"))
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(1337 + rank)

    model = AutoModelForCausalLM.from_pretrained(args["init_dir"], torch_dtype=torch.bfloat16).to(device)
    ddp = DDP(model, device_ids=[rank])
    lr = args["lr"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    tr = np.load(f"{args['tokens_dir']}/train.npz")
    va = np.load(f"{args['tokens_dir']}/val.npz")
    tr_ids, tr_lab, tr_mask = tr["input_ids"], tr["labels"], tr["attention_mask"]
    va_ids, va_lab, va_mask = va["input_ids"], va["labels"], va["attention_mask"]

    micro = args["micro_batch_size"]
    epochs = args["epochs"]
    steps_per_ep = math.ceil(len(tr_ids) / (micro * world_size))
    total_steps = steps_per_ep * epochs
    warmup = max(10, int(0.04 * total_steps))
    rate = config.GPU_RATE_PER_SEC[config.PRETRAIN_GPU] * world_size
    t0 = time.time()

    def make_batch(ids, lab, mask, sel):
        return (
            torch.from_numpy(ids[sel]).long().to(device),
            torch.from_numpy(mask[sel]).long().to(device),
            torch.from_numpy(lab[sel].astype(np.int64)).to(device),
        )

    def evaluate() -> float:
        ddp.eval()
        idxs = np.arange(len(va_ids))[rank::world_size]
        loss_sum = torch.zeros(1, device=device)
        cnt = 0
        with torch.no_grad():
            for i in range(0, len(idxs), micro):
                x, m, y = make_batch(va_ids, va_lab, va_mask, idxs[i : i + micro])
                loss_sum += ddp(input_ids=x, attention_mask=m, labels=y).loss.float()
                cnt += 1
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        cnt_t = torch.tensor([cnt], device=device)
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        ddp.train()
        return float((loss_sum / cnt_t.clamp(min=1)).item())

    step = 0
    best_val = float("inf")
    curve: list[dict] = []
    ddp.train()

    for ep in range(epochs):
        perm = np.random.default_rng(42 + ep).permutation(len(tr_ids))
        rank_idx = perm[rank::world_size]
        for i in range(0, len(rank_idx), micro):
            sel = rank_idx[i : i + micro]
            if len(sel) == 0:
                continue
            cur_lr = _cosine_lr(step, total_steps, lr, warmup, lr * 0.1)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            x, m, y = make_batch(tr_ids, tr_lab, tr_mask, sel)
            opt.zero_grad(set_to_none=True)
            out = ddp(input_ids=x, attention_mask=m, labels=y)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if is_master and step % 20 == 0:
                row = {
                    "step": step,
                    "epoch": ep + 1,
                    "loss": round(float(out.loss.item()), 4),
                    "lr": cur_lr,
                    "usd": round((time.time() - t0) * rate, 3),
                }
                curve.append(row)
                print(f"[{args['tag']} {step}/{total_steps}] ep={ep+1} loss={row['loss']:.3f} lr={cur_lr:.2e} usd=${row['usd']:.2f}", flush=True)

        vloss = evaluate()
        vppl = math.exp(min(20.0, vloss))
        if is_master:
            print(f"[{args['tag']} ep {ep+1}] val_loss={vloss:.4f} val_ppl={vppl:.2f}", flush=True)
            curve.append({"step": step, "epoch": ep + 1, "val_loss": round(vloss, 4), "val_ppl": round(vppl, 3)})
            if vloss < best_val:
                best_val = vloss
                _save_hf_model(model, args["out_dir"])
        dist.barrier()

    if is_master:
        usd = round((time.time() - t0) * rate, 3)
        summary = {
            "tag": args["tag"],
            "init_dir": args["init_dir"],
            "out_dir": args["out_dir"],
            "train_count": int(len(tr_ids)),
            "val_count": int(len(va_ids)),
            "epochs": epochs,
            "steps": step,
            "lr": lr,
            "best_val_loss": round(best_val, 4),
            "best_val_ppl": round(math.exp(min(20.0, best_val)), 3),
            "curve": curve,
            "usd_train": usd,
        }
        _write_json(args["metrics_path"], summary)
        _commit_volume()
        print(f"[{args['tag']} done] best_val_loss={best_val:.4f} usd=${usd:.2f}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


def dpo_worker(args: dict) -> dict:
    # Run DPO training
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    torch.manual_seed(1337)
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    policy = AutoModelForCausalLM.from_pretrained(args["sft_dir"], torch_dtype=torch.bfloat16).to(device)
    ref = AutoModelForCausalLM.from_pretrained(args["sft_dir"], torch_dtype=torch.bfloat16).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    pairs = [json.loads(l) for l in open(args["prefs_path"], encoding="utf-8") if l.strip()]
    max_len = config.SEQ_LEN

    def encode_pair(prompt_str: str, resp_str: str):
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        r_ids = tok.encode(pc.render_completion(resp_str), add_special_tokens=False)
        full = (p_ids + r_ids)[:max_len]
        mask_len = min(len(p_ids), len(full))
        labels = [-100] * mask_len + full[mask_len:]
        return full, labels

    encoded = []
    for row in pairs:
        pr = pc.render_prompt(pc.build_user(row["context"], row["prompt"]))
        c_ids, c_lab = encode_pair(pr, row["chosen"])
        r_ids, r_lab = encode_pair(pr, row["rejected"])
        if sum(1 for x in c_lab if x != -100) >= 1 and sum(1 for x in r_lab if x != -100) >= 1:
            encoded.append((c_ids, c_lab, r_ids, r_lab))

    split = max(1, int(0.9 * len(encoded)))
    tr_data, va_data = encoded[:split], encoded[split:]

    def pad_tensor(items):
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

    beta = args["beta"]
    lr = args["lr"]
    epochs = args["epochs"]
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    bs = args["batch_size"]
    total_steps = math.ceil(len(tr_data) / bs) * epochs
    warmup = max(5, int(0.05 * total_steps))
    rate = config.GPU_RATE_PER_SEC[config.PRETRAIN_GPU]
    t0 = time.time()
    curve: list[dict] = []
    step = 0

    for ep in range(epochs):
        perm = np.random.default_rng(77 + ep).permutation(len(tr_data))
        policy.train()
        for i in range(0, len(perm), bs):
            sel = [tr_data[j] for j in perm[i : i + bs]]
            cx, ca, cy = pad_tensor([(s[0], s[1]) for s in sel])
            rx, ra, ry = pad_tensor([(s[2], s[3]) for s in sel])
            cur_lr = _cosine_lr(step, total_steps, lr, warmup, lr * 0.1)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            pi_c, _ = _seq_logprob(policy, cx, ca, cy)
            pi_r, _ = _seq_logprob(policy, rx, ra, ry)
            with torch.no_grad():
                ref_c, _ = _seq_logprob(ref, cx, ca, cy)
                ref_r, _ = _seq_logprob(ref, rx, ra, ry)
            margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
            loss = -F.logsigmoid(margin).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 10 == 0 or step == total_steps:
                acc = float((margin > 0).float().mean().item())
                row = {
                    "step": step,
                    "loss": round(float(loss.item()), 4),
                    "margin": round(float(margin.mean().item()), 4),
                    "reward_acc": round(acc, 4),
                    "lr": cur_lr,
                    "usd": round((time.time() - t0) * rate, 3),
                }
                curve.append(row)
                print(f"[dpo {step}/{total_steps}] loss={row['loss']:.3f} margin={row['margin']:.3f} acc={acc:.2%}", flush=True)

    # Evaluate DPO margin
    policy.eval()
    val_wins = 0
    val_margins = []
    with torch.no_grad():
        for i in range(0, len(va_data), bs):
            sel = va_data[i : i + bs]
            cx, ca, cy = pad_tensor([(s[0], s[1]) for s in sel])
            rx, ra, ry = pad_tensor([(s[2], s[3]) for s in sel])
            pi_c, _ = _seq_logprob(policy, cx, ca, cy)
            pi_r, _ = _seq_logprob(policy, rx, ra, ry)
            ref_c, _ = _seq_logprob(ref, cx, ca, cy)
            ref_r, _ = _seq_logprob(ref, rx, ra, ry)
            mg = beta * ((pi_c - ref_c) - (pi_r - ref_r))
            val_wins += int((mg > 0).sum().item())
            val_margins.extend(mg.cpu().tolist())

    _save_hf_model(policy, args["out_dir"])
    usd = round((time.time() - t0) * rate, 3)
    res = {
        "train_pairs": len(tr_data),
        "val_pairs": len(va_data),
        "beta": beta,
        "lr": lr,
        "epochs": epochs,
        "steps": step,
        "val_reward_acc": round(val_wins / max(1, len(va_data)), 4),
        "val_mean_margin": round(float(np.mean(val_margins)) if val_margins else 0.0, 4),
        "curve": curve,
        "usd_train": usd,
    }
    _write_json(args["metrics_path"], res)
    _commit_volume()
    return res


def grpo_reward(completion: str, context: str, answerable: bool) -> float:
    # Score verifiable reward
    score = 0.0
    refused = pc.is_refusal(completion)
    if not answerable:
        score += 0.65 if refused else 0.0
    else:
        if refused:
            score += 0.05
        else:
            ng = pc.numeric_grounding_score(completion, context)
            score += 0.45 * (ng if ng is not None else 0.7)
            score += 0.20 * (1.0 if pc.is_faithful(completion, context, 0.35) else 0.2)
    text_len = len(completion.strip())
    if 15 <= text_len <= 450:
        score += 0.15
    elif text_len >= 5:
        score += 0.05
    words = completion.lower().split()
    if len(words) >= 8:
        uniq = len(set(words)) / len(words)
        if uniq >= 0.45:
            score += 0.20
    elif words:
        score += 0.10
    return min(1.0, score)


def grpo_worker(args: dict) -> dict:
    # Run GRPO training
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    torch.manual_seed(1337)
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    policy = AutoModelForCausalLM.from_pretrained(args["sft_dir"], torch_dtype=torch.bfloat16).to(device)
    ref = AutoModelForCausalLM.from_pretrained(args["sft_dir"], torch_dtype=torch.bfloat16).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    prompts = [json.loads(l) for l in open(args["prompts_path"], encoding="utf-8") if l.strip()]
    g_size = args["group_size"]
    kl_coef = args["kl_coef"]
    max_new = args["max_new_tokens"]
    lr = args["lr"]
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    max_steps = min(args["max_steps"], len(prompts))
    rate = config.GPU_RATE_PER_SEC[config.PRETRAIN_GPU]
    t0 = time.time()
    max_usd = args["max_usd"]
    curve: list[dict] = []
    rng = np.random.default_rng(101)
    order = rng.permutation(len(prompts))[:max_steps]

    for step_idx, pi in enumerate(order, start=1):
        row = prompts[int(pi)]
        ctx = row["context"]
        q = row["prompt"]
        ans_flag = bool(row.get("answerable", True))
        pr_str = pc.render_prompt(pc.build_user(ctx, q))
        p_ids = tok.encode(pr_str, add_special_tokens=False)
        if len(p_ids) > config.SEQ_LEN - max_new - 8:
            p_ids = p_ids[-(config.SEQ_LEN - max_new - 8) :]
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device).repeat(g_size, 1)

        policy.eval()
        with torch.no_grad():
            gen = policy.generate(
                p_tensor,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

        comp_ids = gen[:, p_tensor.shape[1] :]
        texts = [tok.decode(c, skip_special_tokens=True).strip() for c in comp_ids]
        rewards = np.array([grpo_reward(t, ctx, ans_flag) for t in texts], dtype=np.float32)
        std = float(rewards.std())
        if std < 1e-4:
            if step_idx % 20 == 0:
                curve.append({"step": step_idx, "reward": round(float(rewards.mean()), 4), "loss": 0.0, "kl": 0.0, "usd": round((time.time() - t0) * rate, 3)})
            continue
        adv = torch.tensor((rewards - rewards.mean()) / (std + 1e-6), dtype=torch.float32, device=device)

        att = torch.ones_like(gen)
        lab = gen.clone()
        lab[:, : p_tensor.shape[1]] = -100
        eos_id = tok.eos_token_id
        for bi in range(g_size):
            after = comp_ids[bi].tolist()
            if eos_id in after:
                cut = after.index(eos_id) + 1
                lab[bi, p_tensor.shape[1] + cut :] = -100
                att[bi, p_tensor.shape[1] + cut :] = 0

        policy.train()
        pi_lp, tok_cnt = _seq_logprob(policy, gen, att, lab)
        with torch.no_grad():
            ref_lp, _ = _seq_logprob(ref, gen, att, lab)
        mean_kl = ((pi_lp - ref_lp) / tok_cnt).mean()
        pg_loss = -((pi_lp / tok_cnt) * adv).mean()
        loss = pg_loss + kl_coef * mean_kl.pow(2)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        usd = (time.time() - t0) * rate
        if step_idx % 10 == 0 or step_idx == max_steps:
            rec = {
                "step": step_idx,
                "reward": round(float(rewards.mean()), 4),
                "loss": round(float(loss.item()), 4),
                "kl": round(float(mean_kl.item()), 4),
                "usd": round(usd, 3),
            }
            curve.append(rec)
            print(f"[grpo {step_idx}/{max_steps}] r={rec['reward']:.3f} loss={rec['loss']:.3f} kl={rec['kl']:.3f} usd=${usd:.2f}", flush=True)
        if usd >= max_usd * 0.95:
            break

    _save_hf_model(policy, args["out_dir"])
    usd = round((time.time() - t0) * rate, 3)
    res = {
        "steps": len(curve),
        "group_size": g_size,
        "kl_coef": kl_coef,
        "lr": lr,
        "mean_reward_first5": round(float(np.mean([r["reward"] for r in curve[:5]])) if curve else 0.0, 4),
        "mean_reward_last5": round(float(np.mean([r["reward"] for r in curve[-5:]])) if curve else 0.0, 4),
        "curve": curve,
        "usd_train": usd,
    }
    _write_json(args["metrics_path"], res)
    _commit_volume()
    return res


def rlaif_ppo_worker(args: dict) -> dict:
    # Train reward model
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    torch.manual_seed(2026)
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    pad_id = tok.pad_token_id or 0
    max_len = config.SEQ_LEN
    rate = config.GPU_RATE_PER_SEC[config.PRETRAIN_GPU]
    t0 = time.time()

    class RewardModel(nn.Module):
        def __init__(self, init_dir: str):
            super().__init__()
            self.backbone = AutoModel.from_pretrained(init_dir, torch_dtype=torch.bfloat16)
            self.head = nn.Linear(self.backbone.config.hidden_size, 1, bias=False)

        def forward(self, input_ids, attention_mask):
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            last_idx = (attention_mask.sum(dim=-1) - 1).clamp(min=0)
            pooled = h[torch.arange(h.size(0), device=h.device), last_idx].float()
            return self.head(pooled).squeeze(-1)

    pairs = [json.loads(l) for l in open(args["prefs_path"], encoding="utf-8") if l.strip()]

    def encode_full(ctx: str, q: str, ans: str) -> list[int]:
        txt = pc.render_prompt(pc.build_user(ctx, q)) + pc.render_completion(ans)
        return tok.encode(txt, add_special_tokens=False)[:max_len]

    encoded = [(encode_full(r["context"], r["prompt"], r["chosen"]), encode_full(r["context"], r["prompt"], r["rejected"])) for r in pairs]
    split = max(1, int(0.85 * len(encoded)))
    tr_rm, va_rm = encoded[:split], encoded[split:]

    def pad_seqs(seqs: list[list[int]]):
        ml = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            att[i, : len(s)] = 1
        return ids, att

    rm = RewardModel(args["sft_dir"]).to(device)
    rm_opt = torch.optim.AdamW(rm.parameters(), lr=args["rm_lr"], weight_decay=0.01)
    rm_bs = 8
    rm_curve: list[dict] = []
    rm_step = 0
    for ep in range(args["rm_epochs"]):
        rm.train()
        perm = np.random.default_rng(11 + ep).permutation(len(tr_rm))
        for i in range(0, len(perm), rm_bs):
            sel = [tr_rm[j] for j in perm[i : i + rm_bs]]
            cx, ca = pad_seqs([s[0] for s in sel])
            rx, ra = pad_seqs([s[1] for s in sel])
            rc = rm(cx, ca)
            rr = rm(rx, ra)
            # Bradley-Terry preference loss
            loss = -F.logsigmoid(rc - rr).mean()
            rm_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            rm_opt.step()
            rm_step += 1
            if rm_step % 10 == 0:
                rm_curve.append({"step": rm_step, "loss": round(float(loss.item()), 4), "acc": round(float((rc > rr).float().mean().item()), 4)})

    rm.eval()
    va_ok = 0
    with torch.no_grad():
        for i in range(0, len(va_rm), rm_bs):
            sel = va_rm[i : i + rm_bs]
            cx, ca = pad_seqs([s[0] for s in sel])
            rx, ra = pad_seqs([s[1] for s in sel])
            va_ok += int((rm(cx, ca) > rm(rx, ra)).sum().item())
    rm_val_acc = round(va_ok / max(1, len(va_rm)), 4)
    print(f"[rlaif rm] val_pairwise_acc={rm_val_acc:.2%} val_n={len(va_rm)}", flush=True)

    # Run PPO policy loop
    policy = AutoModelForCausalLM.from_pretrained(args["sft_dir"], torch_dtype=torch.bfloat16).to(device)
    ref = AutoModelForCausalLM.from_pretrained(args["sft_dir"], torch_dtype=torch.bfloat16).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    for p in rm.parameters():
        p.requires_grad_(False)

    prompts = [json.loads(l) for l in open(args["prompts_path"], encoding="utf-8") if l.strip()]
    ppo_opt = torch.optim.AdamW(policy.parameters(), lr=args["ppo_lr"], betas=(0.9, 0.95), weight_decay=0.01)
    kl_coef = args["kl_coef"]
    max_new = 96
    max_steps = min(args["max_steps"], len(prompts))
    ppo_curve: list[dict] = []
    running_r = 0.0
    order = np.random.default_rng(33).permutation(len(prompts))[:max_steps]

    for step_idx, pi in enumerate(order, start=1):
        row = prompts[int(pi)]
        pr = pc.render_prompt(pc.build_user(row["context"], row["prompt"]))
        p_ids = tok.encode(pr, add_special_tokens=False)
        if len(p_ids) > max_len - max_new - 8:
            p_ids = p_ids[-(max_len - max_new - 8) :]
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)

        policy.eval()
        with torch.no_grad():
            gen = policy.generate(
                p_t,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
            )
            att = torch.ones_like(gen)
            r_score = float(rm(gen, att).item())
        running_r = 0.9 * running_r + 0.1 * r_score if step_idx > 1 else r_score
        adv = max(-3.0, min(3.0, r_score - running_r))

        lab = gen.clone()
        lab[:, : p_t.shape[1]] = -100
        policy.train()
        pi_lp, tok_cnt = _seq_logprob(policy, gen, att, lab)
        with torch.no_grad():
            ref_lp, _ = _seq_logprob(ref, gen, att, lab)
        kl = ((pi_lp - ref_lp) / tok_cnt).mean()
        # KL-regularized policy gradient
        loss = -(pi_lp / tok_cnt).mean() * adv + kl_coef * kl.pow(2)
        ppo_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        ppo_opt.step()

        usd = (time.time() - t0) * rate
        if step_idx % 20 == 0 or step_idx == max_steps:
            rec = {"step": step_idx, "rm_score": round(r_score, 4), "kl": round(float(kl.item()), 4), "usd": round(usd, 3)}
            ppo_curve.append(rec)
            print(f"[rlaif ppo {step_idx}/{max_steps}] r={r_score:.3f} kl={rec['kl']:.3f} usd=${usd:.2f}", flush=True)
        if usd >= args["max_usd"] * 0.95:
            break

    _save_hf_model(policy, args["out_dir"])
    usd = round((time.time() - t0) * rate, 3)
    res = {
        "rm_train_pairs": len(tr_rm),
        "rm_val_pairs": len(va_rm),
        "rm_val_pairwise_acc": rm_val_acc,
        "rm_curve": rm_curve,
        "ppo_steps": len(ppo_curve) * 20,
        "kl_coef": kl_coef,
        "ppo_curve": ppo_curve,
        "usd_train": usd,
    }
    _write_json(args["metrics_path"], res)
    _commit_volume()
    return res
