from __future__ import annotations

import glob
import json
import math
import os
import shutil
import time

import numpy as np

import config


class WindowSet:
    def __init__(self, directory: str, seq_len: int):
        # Load shard memmaps
        self.seq_len = seq_len
        self.files = sorted(glob.glob(f"{directory}/*.bin"))
        if not self.files:
            raise FileNotFoundError(f"no .bin shards in {directory}")
        self.arrays = [np.memmap(f, dtype=np.uint16, mode="r") for f in self.files]
        self.counts = [len(a) // seq_len for a in self.arrays]
        self.cum = np.cumsum([0] + self.counts)
        self.n = int(self.cum[-1])

    def __len__(self) -> int:
        return self.n

    def gather(self, idxs: np.ndarray) -> np.ndarray:
        # Gather token windows
        out = np.empty((len(idxs), self.seq_len), dtype=np.int64)
        file_of = np.searchsorted(self.cum, idxs, side="right") - 1
        for row, (gi, fi) in enumerate(zip(idxs, file_of)):
            off = (gi - self.cum[fi]) * self.seq_len
            out[row] = self.arrays[fi][off : off + self.seq_len]
        return out


def lr_at(tokens: int, total_tokens: int, tc: config.TrainConfig) -> float:
    # Compute cosine lr
    if tokens < tc.warmup_tokens:
        return tc.lr * tokens / max(1, tc.warmup_tokens)
    if tokens >= total_tokens:
        return tc.min_lr
    prog = (tokens - tc.warmup_tokens) / max(1, total_tokens - tc.warmup_tokens)
    return tc.min_lr + 0.5 * (tc.lr - tc.min_lr) * (1.0 + math.cos(math.pi * prog))


def _append_jsonl(path: str, row: dict) -> None:
    # Append telemetry record
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _generate_probes(model, tokenizer, device, max_new: int = 80) -> list[dict]:
    # Generate probe completions
    import torch

    was_training = model.training
    model.eval()
    results = []
    with torch.no_grad():
        for prompt in config.PROBE_PROMPTS:
            ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            out = model.generate(
                ids,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            completion = tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True)
            results.append({"prompt": prompt, "completion": completion.strip()})
    if was_training:
        model.train()
    return results


def worker(rank: int, world_size: int, args: dict) -> None:
    # Launch DDP worker
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    is_master = rank == 0
    smoke = args["smoke"]
    tc = config.TRAIN

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(tc.seed + rank)

    # Build fresh model
    model = LlamaForCausalLM(LlamaConfig(**config.MODEL.to_llama_kwargs())).to(device)
    model = model.to(torch.bfloat16)
    ddp = DDP(model, device_ids=[rank])
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=tc.lr,
        betas=(tc.beta1, tc.beta2),
        weight_decay=tc.weight_decay,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR) if is_master else None
    train = WindowSet(config.TRAIN_TOKENS_DIR, tc.seq_len)
    val = WindowSet(config.VAL_TOKENS_DIR, tc.seq_len)

    micro = tc.micro_batch_size
    tokens_per_micro = micro * tc.seq_len * world_size
    accum = max(1, tc.global_batch_tokens // tokens_per_micro)
    tokens_per_step = tokens_per_micro * accum
    corpus_tokens = len(train) * tc.seq_len
    total_epochs = args.get("total_epochs") or args["epochs"]
    total_tokens = total_epochs * corpus_tokens

    # Resume saved checkpoint
    step, tokens_seen, best_ppl = 0, 0, float("inf")
    if is_master and not args["resume"] and not smoke:
        for p in (config.METRICS_PATH, config.SAMPLES_PATH):
            if os.path.exists(p):
                os.remove(p)
    if args["resume"] and os.path.exists(config.RESUME_CKPT_PATH):
        ck = torch.load(config.RESUME_CKPT_PATH, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        tokens_seen = ck["tokens"]
        best_ppl = ck.get("best_ppl", float("inf"))
        if is_master:
            print(f"[resume] step={step} tokens={tokens_seen/1e9:.2f}B best_ppl={best_ppl:.2f}", flush=True)

    start_epoch = args.get("start_epoch")
    if start_epoch is None:
        start_epoch = round(tokens_seen / corpus_tokens) if tokens_seen else 0

    if is_master:
        print(
            f"[setup] train_win={len(train):,} val_win={len(val):,} "
            f"micro={micro} accum={accum} world={world_size} tok/step={tokens_per_step:,} "
            f"run_ep={args['epochs']} start_ep={start_epoch} total_ep={total_epochs} "
            f"total_tok={total_tokens/1e9:.2f}B lr_now={lr_at(tokens_seen, total_tokens, tc):.2e}",
            flush=True,
        )

    gpu_name = args.get("gpu_name", config.PRETRAIN_GPU)
    rate = config.GPU_RATE_PER_SEC[gpu_name] * world_size
    max_usd = args["max_usd"]
    t0 = time.time()
    t_log = t0
    tokens_at_log = tokens_seen

    def spent() -> float:
        # Estimate cumulative spend
        return (time.time() - t0) * rate

    def evaluate() -> float:
        # Evaluate validation loss
        ddp.eval()
        n_eval = min(len(val), 512 if smoke else len(val))
        idxs = np.arange(n_eval)[rank::world_size]
        loss_sum = torch.zeros(1, device=device)
        count = 0
        with torch.no_grad():
            for i in range(0, len(idxs), micro):
                batch = torch.from_numpy(val.gather(idxs[i : i + micro])).to(device)
                out = ddp(input_ids=batch, labels=batch)
                loss_sum += out.loss.float()
                count += 1
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        cnt = torch.tensor([count], device=device)
        dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
        ddp.train()
        return float((loss_sum / cnt).item())

    def commit_volume() -> None:
        # Persist Modal volume
        try:
            import modal

            modal.Volume.from_name(config.VOLUME_NAME).commit()
        except Exception:
            pass

    def save_ckpt() -> None:
        # Save resumable checkpoint
        if not is_master:
            return
        os.makedirs(config.CKPT_DIR, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "step": step,
                "tokens": tokens_seen,
                "best_ppl": best_ppl,
            },
            config.RESUME_CKPT_PATH,
        )
        commit_volume()

    def save_hf() -> None:
        # Save HF safetensors
        if not is_master:
            return
        os.makedirs(config.BASE_CKPT_DIR, exist_ok=True)
        model.save_pretrained(config.BASE_CKPT_DIR, safe_serialization=True)
        for f in glob.glob(f"{config.TOKENIZER_DIR}/*"):
            shutil.copy(f, config.BASE_CKPT_DIR)

    ddp.train()
    max_steps = args.get("max_steps") or 10**9
    stop = False
    eval_every = 5 if smoke else tc.eval_every_steps
    last_loss = 0.0

    for epoch in range(start_epoch, start_epoch + args["epochs"]):
        perm = np.random.default_rng(tc.seed + epoch).permutation(len(train))
        rank_idxs = perm[rank::world_size]
        pos = 0
        while pos + micro * accum <= len(rank_idxs):
            lr = lr_at(tokens_seen, total_tokens, tc)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(accum):
                batch = torch.from_numpy(train.gather(rank_idxs[pos : pos + micro])).to(device)
                pos += micro
                out = ddp(input_ids=batch, labels=batch)
                (out.loss / accum).backward()
                accum_loss += float(out.loss.item()) / accum
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip).item())
            opt.step()
            step += 1
            tokens_seen += tokens_per_step
            last_loss = accum_loss

            if is_master and step % tc.log_every_steps == 0:
                now = time.time()
                dt = max(1e-6, now - t_log)
                tps = (tokens_seen - tokens_at_log) / dt
                t_log = now
                tokens_at_log = tokens_seen
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                usd = spent()
                print(
                    f"[step {step}] ep={epoch+1} loss={last_loss:.3f} lr={lr:.2e} "
                    f"gnorm={grad_norm:.2f} tps={tps:,.0f} tok={tokens_seen/1e9:.2f}B "
                    f"mem={mem_gb:.1f}GB spent=${usd:.2f}",
                    flush=True,
                )
                _append_jsonl(
                    config.METRICS_PATH,
                    {
                        "event": "train",
                        "step": step,
                        "epoch": epoch + 1,
                        "tokens": tokens_seen,
                        "train_loss": round(last_loss, 5),
                        "lr": lr,
                        "grad_norm": round(grad_norm, 4),
                        "tokens_per_sec": round(tps, 1),
                        "gpu_mem_gb": round(mem_gb, 2),
                        "usd": round(usd, 4),
                        "elapsed_sec": round(now - t0, 1),
                    },
                )

            if step % eval_every == 0:
                vloss = evaluate()
                ppl = math.exp(min(20.0, vloss))
                if is_master:
                    usd = spent()
                    is_best = ppl < best_ppl
                    print(
                        f"[eval step {step}] val_loss={vloss:.4f} val_ppl={ppl:.2f} "
                        f"best={is_best} spent=${usd:.2f}",
                        flush=True,
                    )
                    _append_jsonl(
                        config.METRICS_PATH,
                        {
                            "event": "eval",
                            "step": step,
                            "epoch": epoch + 1,
                            "tokens": tokens_seen,
                            "val_loss": round(vloss, 5),
                            "val_ppl": round(ppl, 4),
                            "is_best": is_best,
                            "usd": round(usd, 4),
                            "elapsed_sec": round(time.time() - t0, 1),
                        },
                    )
                    probes = _generate_probes(model, tokenizer, device)
                    _append_jsonl(
                        config.SAMPLES_PATH,
                        {"step": step, "val_ppl": round(ppl, 2), "samples": probes},
                    )
                    if is_best:
                        best_ppl = ppl
                        save_hf()
                dist.barrier()

            if step % tc.ckpt_every_steps == 0:
                save_ckpt()

            if spent() >= max_usd * 0.96 or step >= max_steps:
                if is_master:
                    print(f"[stop] step={step} spent=${spent():.2f} cap=${max_usd}", flush=True)
                stop = True
                break
        if stop:
            break

    # Final eval check
    vloss = evaluate()
    ppl = math.exp(min(20.0, vloss))
    if is_master:
        is_best = ppl < best_ppl or not os.path.exists(f"{config.BASE_CKPT_DIR}/config.json")
        if is_best:
            best_ppl = min(best_ppl, ppl)
            save_hf()
        save_ckpt()
        probes = _generate_probes(model, tokenizer, device)
        _append_jsonl(
            config.SAMPLES_PATH,
            {"step": step, "final": True, "val_ppl": round(ppl, 2), "samples": probes},
        )
        usd = spent()
        _append_jsonl(
            config.METRICS_PATH,
            {
                "event": "final",
                "step": step,
                "tokens": tokens_seen,
                "final_val_loss": round(vloss, 5),
                "final_val_ppl": round(ppl, 4),
                "best_ppl": round(best_ppl, 4),
                "usd": round(usd, 4),
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        print(
            f"[done] step={step} tokens={tokens_seen/1e9:.2f}B "
            f"final_ppl={ppl:.2f} best_ppl={best_ppl:.2f} spent=${usd:.2f}",
            flush=True,
        )
    else:
        save_ckpt()

    dist.barrier()
    dist.destroy_process_group()
