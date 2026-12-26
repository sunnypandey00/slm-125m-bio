from __future__ import annotations

import json
import os

import modal

import config
import post_common as pc

APP_NAME = "slm-125m-bio-post"
app = modal.App(APP_NAME)

# Post-training GPU image
post_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "safetensors==0.4.5",
        "huggingface_hub==0.34.4",
        "datasets==3.6.0",
        "pyarrow==17.0.0",
        "numpy==2.1.3",
    )
    .add_local_python_source("config", "post_common", "post_train_workers", "dedup")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume}

POST_DIR = f"{config.DATA_ROOT}/post"
POOLS_DIR = f"{POST_DIR}/pools"
SFT_TOKENS_DIR = f"{POST_DIR}/sft_tokens"
RAFT_TOKENS_DIR = f"{POST_DIR}/raft_tokens"
RL_DIR = f"{POST_DIR}/rl"
SFT_DIR = f"{config.CKPT_DIR}/sft"
DPO_DIR = f"{config.CKPT_DIR}/dpo"
GRPO_DIR = f"{config.CKPT_DIR}/grpo"
RLAIF_DIR = f"{config.CKPT_DIR}/rlaif"
RAFT_DIR = f"{config.CKPT_DIR}/raft"

HF_USER = "Sunny8804"


def _write_json(path: str, payload: dict) -> None:
    # Write JSON artifact
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _write_jsonl(path: str, rows: list[dict]) -> None:
    # Write JSONL records
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _load_eval_ngrams(n: int = 13) -> set[int]:
    # Load benchmark ngrams
    import urllib.request

    from datasets import load_dataset

    from dedup import word_ngrams, words

    grams: set[int] = set()
    for hf_id, cfg_name, split in config.EVAL_HOLDOUT:
        try:
            api = f"https://datasets-server.huggingface.co/parquet?dataset={hf_id}"
            req = urllib.request.Request(api, headers={"User-Agent": config.PROJECT})
            with urllib.request.urlopen(req, timeout=40) as resp:
                data = json.load(resp)
            urls = [
                f["url"]
                for f in data.get("parquet_files", [])
                if f.get("config") == cfg_name and f.get("split") == split
            ]
            ds = load_dataset("parquet", data_files=urls, split="train", streaming=True)
            for rec in ds:
                parts = []
                for v in rec.values():
                    if isinstance(v, str):
                        parts.append(v)
                    elif isinstance(v, dict):
                        parts.extend(str(x) for x in v.values() if isinstance(x, (str, list)))
                grams |= word_ngrams(words(" ".join(parts)), n)
        except Exception as exc:
            print(f"[decontam] skip {hf_id}: {exc}")
    return grams


@app.function(image=post_image, volumes=VOLUMES, timeout=60 * 20, cpu=4.0, memory=8_192)
def build_pools_remote(
    n_a: int = 2400,
    n_b: int = 800,
    n_c: int = 300,
    n_d: int = 300,
) -> dict:
    # Build disjoint pools
    import glob
    import random

    rng = random.Random(2026)
    targets = {"A_sft": n_a, "B_rl": n_b, "C_val": n_c, "D_eval": n_d}
    pools: dict[str, list[dict]] = {k: [] for k in targets}
    per_src_cap = {
        "pubmed-articles": 0.50,
        "pubmed-abstracts": 0.35,
        "med-textbooks": 0.15,
    }
    src_counts = {p: {s: 0 for s in pc.ALLOWED_BIO_SOURCES} for p in targets}
    eval_ngrams = _load_eval_ngrams(13)
    contam_drops = 0

    for src in pc.ALLOWED_BIO_SOURCES:
        assert src != "fineweb-edu", "fineweb-edu forbidden"
        shard_files = sorted(glob.glob(f"{config.CORPUS_DIR}/{src}/shard-*.txt"))
        stride = 17 if src == "pubmed-abstracts" else (3 if src == "med-textbooks" else 2)
        for sf in shard_files:
            base = os.path.basename(sf)
            with open(sf, encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if idx % stride != 0:
                        continue
                    text = line.rstrip("\n")
                    if len(text) < 500:
                        continue
                    doc_id = f"{src}/{base}:{idx}"
                    pool_name = pc.pool_of_doc(doc_id)
                    cap = int(targets[pool_name] * per_src_cap[src]) + 1
                    if len(pools[pool_name]) >= targets[pool_name]:
                        continue
                    if src_counts[pool_name][src] >= cap:
                        continue
                    chunks = pc.chunk_text(text, size=1400, min_size=450)
                    if not chunks:
                        continue
                    chunk = rng.choice(chunks[:4])
                    if pc.word_ngrams(chunk, 13) & eval_ngrams:
                        contam_drops += 1
                        continue
                    pools[pool_name].append(
                        {
                            "doc_id": doc_id,
                            "chunk_id": f"{doc_id}#c",
                            "source": src,
                            "pool": pool_name,
                            "text": chunk,
                        }
                    )
                    src_counts[pool_name][src] += 1
            if all(len(pools[k]) >= targets[k] for k in targets):
                break

    # Verify zero leakage
    id_sets = {k: {r["doc_id"] for r in v} for k, v in pools.items()}
    names = list(targets.keys())
    pair_doc_overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = len(id_sets[a] & id_sets[b])
            pair_doc_overlaps[f"{a}_vs_{b}"] = ov
            assert ov == 0, f"Leakage {a}/{b}: {ov}"

    # Verify zero ngrams
    pool_ngrams = {
        k: set().union(*(pc.word_ngrams(r["text"], 13) for r in v)) if v else set()
        for k, v in pools.items()
    }
    pair_ng_overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = len(pool_ngrams[a] & pool_ngrams[b])
            pair_ng_overlaps[f"{a}_vs_{b}"] = ov
            if ov > 0:
                pools[b] = [r for r in pools[b] if not (pc.word_ngrams(r["text"], 13) & pool_ngrams[a])]
                pair_ng_overlaps[f"{a}_vs_{b}_after_strip"] = 0

    for k, rows in pools.items():
        _write_jsonl(f"{POOLS_DIR}/{k}.jsonl", rows)

    audit = {
        "allowed_sources": list(pc.ALLOWED_BIO_SOURCES),
        "fineweb_excluded": True,
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "source_breakdown": src_counts,
        "eval_ngrams_loaded": len(eval_ngrams),
        "eval_contam_drops": contam_drops,
        "doc_id_overlaps": pair_doc_overlaps,
        "ngram13_overlaps": pair_ng_overlaps,
    }
    _write_json(f"{config.ANALYTICS_DIR}/post_pools_audit.json", audit)
    volume.commit()
    print("POOLS AUDIT:", json.dumps(audit, indent=2))
    return audit


@app.function(image=post_image, volumes=VOLUMES)
def read_pools_bundle() -> dict[str, str]:
    # Read pool JSONLs
    out = {}
    for k in ("A_sft", "B_rl", "C_val", "D_eval"):
        p = f"{POOLS_DIR}/{k}.jsonl"
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                out[f"{k}.jsonl"] = fh.read()
    ap = f"{config.ANALYTICS_DIR}/post_pools_audit.json"
    if os.path.exists(ap):
        with open(ap, encoding="utf-8") as fh:
            out["post_pools_audit.json"] = fh.read()
    return out


@app.local_entrypoint()
def build_pools(local_dir: str = "post_data"):
    # Build and download
    build_pools_remote.remote()
    bundle = read_pools_bundle.remote()
    os.makedirs(local_dir, exist_ok=True)
    for name, content in bundle.items():
        target = os.path.join("analytics", name) if name.endswith(".json") else os.path.join(local_dir, name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"saved {target} ({len(content):,} bytes)")


@app.function(image=post_image, volumes=VOLUMES, timeout=60 * 15, cpu=4.0, memory=8_192)
def prepare_sft_tokens(records_jsonl: str, refusal_cap: float = 0.10) -> dict:
    # Filter and tokenize
    import numpy as np
    from transformers import AutoTokenizer

    raw = [json.loads(l) for l in records_jsonl.splitlines() if l.strip()]
    eval_ngrams = _load_eval_ngrams(13)
    seen: set[str] = set()
    drops = {"format": 0, "faithfulness": 0, "exact_dup": 0, "contaminated": 0, "refusal_cap": 0}
    answerable: list[dict] = []
    refusals: list[dict] = []

    for r in raw:
        assert r.get("source") in pc.ALLOWED_BIO_SOURCES, f"Bad source: {r.get('source')}"
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        ctx = str(r.get("context", "")).strip()
        is_ans = bool(r.get("answerable", True))
        if not pc.format_ok(q, a):
            drops["format"] += 1
            continue
        if is_ans:
            min_ov = 0.30 if r.get("task") in ("json", "explain", "summarize", "bullets") else 0.50
            if not pc.is_faithful(a, ctx, min_ov):
                drops["faithfulness"] += 1
                continue
        k = pc.exact_qa_key(q, a)
        if k in seen:
            drops["exact_dup"] += 1
            continue
        if pc.word_ngrams(f"{q} {a}", 13) & eval_ngrams:
            drops["contaminated"] += 1
            continue
        seen.add(k)
        if is_ans and not pc.is_refusal(a):
            answerable.append(r)
        else:
            refusals.append(r)

    max_ref = int(len(answerable) * refusal_cap / (1.0 - refusal_cap))
    if len(refusals) > max_ref:
        drops["refusal_cap"] = len(refusals) - max_ref
        refusals = refusals[:max_ref]

    clean = answerable + refusals
    rng = np.random.default_rng(42)
    rng.shuffle(clean)
    ref_pct = round(100.0 * len(refusals) / max(1, len(clean)), 2)
    assert ref_pct <= 10.5, f"Refusal share too high: {ref_pct}%"

    # Save clean SFT
    _write_jsonl(f"{POST_DIR}/sft_clean.jsonl", clean)

    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    pad_id = tok.pad_token_id or 0
    max_len = config.SEQ_LEN
    all_ids, all_lab, all_att = [], [], []
    learned_tot = total_tok = 0

    for r in clean:
        pr = pc.render_prompt(pc.build_user(r["context"], r["question"]))
        co = pc.render_completion(r["answer"])
        p_ids = tok.encode(pr, add_special_tokens=False)
        c_ids = tok.encode(co, add_special_tokens=False)
        full = (p_ids + c_ids)[:max_len]
        mask_len = min(len(p_ids), len(full))
        labels = [-100] * mask_len + full[mask_len:]
        n_learn = sum(1 for x in labels if x != -100)
        if n_learn < 1:
            continue
        att = [1] * len(full)
        pad_n = max_len - len(full)
        if pad_n > 0:
            full += [pad_id] * pad_n
            labels += [-100] * pad_n
            att += [0] * pad_n
        all_ids.append(full)
        all_lab.append(labels)
        all_att.append(att)
        learned_tot += n_learn
        total_tok += len(p_ids) + len(c_ids)

    n = len(all_ids)
    split = int(0.95 * n)
    os.makedirs(SFT_TOKENS_DIR, exist_ok=True)
    arr_i = np.asarray(all_ids, dtype=np.int32)
    arr_l = np.asarray(all_lab, dtype=np.int32)
    arr_a = np.asarray(all_att, dtype=np.uint8)
    np.savez(f"{SFT_TOKENS_DIR}/train.npz", input_ids=arr_i[:split], labels=arr_l[:split], attention_mask=arr_a[:split])
    np.savez(f"{SFT_TOKENS_DIR}/val.npz", input_ids=arr_i[split:], labels=arr_l[split:], attention_mask=arr_a[split:])

    report = {
        "raw_pairs": len(raw),
        "drops": drops,
        "clean_records": n,
        "answerable": len(answerable),
        "refusals": len(refusals),
        "refusal_share_pct": ref_pct,
        "train_count": split,
        "val_count": n - split,
        "avg_tokens_per_record": round(total_tok / max(1, n), 1),
        "learned_token_pct": round(100.0 * learned_tot / max(1, total_tok), 2),
    }
    _write_json(f"{config.ANALYTICS_DIR}/phase6_sft_data.json", report)
    volume.commit()
    print("SFT DATA:", json.dumps(report, indent=2))
    return report


@app.local_entrypoint()
def upload_sft(path: str = "post_data/sft_raw.jsonl"):
    with open(path, encoding="utf-8") as fh:
        payload = fh.read()
    prepare_sft_tokens.remote(payload)


@app.function(image=post_image, gpu="H100:4", volumes=VOLUMES, timeout=60 * 30)
def run_sft_remote(epochs: int = 4, lr: float = 5e-5, micro_batch_size: int = 16) -> None:
    # Train grounded SFT
    import torch.multiprocessing as mp

    import post_train_workers as ptw

    args = {
        "tag": "sft",
        "init_dir": config.BASE_CKPT_DIR,
        "tokens_dir": SFT_TOKENS_DIR,
        "out_dir": SFT_DIR,
        "metrics_path": f"{config.ANALYTICS_DIR}/phase6_sft_train.json",
        "epochs": epochs,
        "lr": lr,
        "micro_batch_size": micro_batch_size,
        "port": "29501",
    }
    mp.spawn(ptw.sft_ddp_worker, args=(4, args), nprocs=4, join=True)
    volume.commit()


@app.local_entrypoint()
def sft_train(epochs: int = 4, lr: float = 5e-5):
    run_sft_remote.remote(epochs=epochs, lr=lr)


@app.function(image=post_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 20)
def sample_rl_remote(prompts_jsonl: str, temperature: float = 0.8) -> str:
    # Sample SFT rollouts
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    model = AutoModelForCausalLM.from_pretrained(SFT_DIR, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    rows = [json.loads(l) for l in prompts_jsonl.splitlines() if l.strip()]
    out_rows = []
    with torch.no_grad():
        for i, r in enumerate(rows):
            pr = pc.render_prompt(pc.build_user(r["context"], r["prompt"]))
            ids = tok.encode(pr, return_tensors="pt", add_special_tokens=False).to(device)
            if ids.shape[1] > config.SEQ_LEN - 136:
                ids = ids[:, -(config.SEQ_LEN - 136) :]
            pair = []
            for _ in range(2):
                gen = model.generate(
                    ids,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                txt = tok.decode(gen[0][ids.shape[1] :], skip_special_tokens=True).strip()
                pair.append(txt)
            r["sample_a"] = pair[0]
            r["sample_b"] = pair[1]
            out_rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"[sample_rl] {i+1}/{len(rows)}", flush=True)
    _write_jsonl(f"{RL_DIR}/prompts_and_samples.jsonl", out_rows)
    volume.commit()
    return "\n".join(json.dumps(x) for x in out_rows)


@app.local_entrypoint()
def sample_rl(in_path: str = "post_data/rl_prompts.jsonl", out_path: str = "post_data/rl_samples.jsonl"):
    with open(in_path, encoding="utf-8") as fh:
        payload = fh.read()
    res = sample_rl_remote.remote(payload)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(res)
    print(f"saved {out_path}")


@app.function(image=post_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 30)
def run_dpo_remote(prefs_jsonl: str, beta: float = 0.1, lr: float = 5e-6, epochs: int = 1) -> dict:
    # Train DPO checkpoint
    import post_train_workers as ptw

    os.makedirs(RL_DIR, exist_ok=True)
    prefs_path = f"{RL_DIR}/prefs.jsonl"
    with open(prefs_path, "w", encoding="utf-8") as fh:
        fh.write(prefs_jsonl)
    res = ptw.dpo_worker(
        {
            "sft_dir": SFT_DIR,
            "prefs_path": prefs_path,
            "out_dir": DPO_DIR,
            "metrics_path": f"{config.ANALYTICS_DIR}/phase7a_dpo.json",
            "beta": beta,
            "lr": lr,
            "epochs": epochs,
            "batch_size": 8,
        }
    )
    print("DPO DONE:", res)
    return res


@app.local_entrypoint()
def dpo_train(prefs_path: str = "post_data/prefs.jsonl", beta: float = 0.1, lr: float = 5e-6):
    with open(prefs_path, encoding="utf-8") as fh:
        payload = fh.read()
    run_dpo_remote.remote(payload, beta=beta, lr=lr)


@app.function(image=post_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 40)
def run_grpo_remote(prompts_jsonl: str, max_steps: int = 240, max_usd: float = 1.6) -> dict:
    # Train GRPO checkpoint
    import post_train_workers as ptw

    os.makedirs(RL_DIR, exist_ok=True)
    pr_path = f"{RL_DIR}/grpo_prompts.jsonl"
    with open(pr_path, "w", encoding="utf-8") as fh:
        fh.write(prompts_jsonl)
    res = ptw.grpo_worker(
        {
            "sft_dir": SFT_DIR,
            "prompts_path": pr_path,
            "out_dir": GRPO_DIR,
            "metrics_path": f"{config.ANALYTICS_DIR}/phase7b_grpo.json",
            "group_size": 4,
            "kl_coef": 0.04,
            "max_new_tokens": 96,
            "lr": 3e-6,
            "max_steps": max_steps,
            "max_usd": max_usd,
        }
    )
    print("GRPO DONE:", res)
    return res


@app.local_entrypoint()
def grpo_train(prompts_path: str = "post_data/rl_prompts.jsonl", max_steps: int = 240, max_usd: float = 1.6):
    with open(prompts_path, encoding="utf-8") as fh:
        payload = fh.read()
    run_grpo_remote.remote(payload, max_steps=max_steps, max_usd=max_usd)


@app.function(image=post_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 30)
def run_rlaif_remote(prefs_jsonl: str, prompts_jsonl: str, max_steps: int = 240, max_usd: float = 1.2) -> dict:
    # Train RLAIF PPO
    import post_train_workers as ptw

    os.makedirs(RL_DIR, exist_ok=True)
    prefs_path = f"{RL_DIR}/prefs.jsonl"
    pr_path = f"{RL_DIR}/rlaif_prompts.jsonl"
    with open(prefs_path, "w", encoding="utf-8") as fh:
        fh.write(prefs_jsonl)
    with open(pr_path, "w", encoding="utf-8") as fh:
        fh.write(prompts_jsonl)
    res = ptw.rlaif_ppo_worker(
        {
            "sft_dir": SFT_DIR,
            "prefs_path": prefs_path,
            "prompts_path": pr_path,
            "out_dir": RLAIF_DIR,
            "metrics_path": f"{config.ANALYTICS_DIR}/phase7c_rlaif.json",
            "rm_epochs": 2,
            "rm_lr": 2e-5,
            "ppo_lr": 2e-6,
            "kl_coef": 0.08,
            "max_steps": max_steps,
            "max_usd": max_usd,
        }
    )
    print("RLAIF DONE:", res["rm_val_pairwise_acc"], "usd=", res["usd_train"])
    return res


@app.local_entrypoint()
def rlaif_train(
    prefs_path: str = "post_data/prefs.jsonl",
    prompts_path: str = "post_data/rl_prompts.jsonl",
    max_steps: int = 240,
    max_usd: float = 1.2,
):
    with open(prefs_path, encoding="utf-8") as fh:
        p_txt = fh.read()
    with open(prompts_path, encoding="utf-8") as fh:
        q_txt = fh.read()
    run_rlaif_remote.remote(p_txt, q_txt, max_steps=max_steps, max_usd=max_usd)


@app.function(image=post_image, gpu="H100:4", volumes=VOLUMES, timeout=60 * 30)
def build_and_train_raft_remote(epochs: int = 2, lr: float = 2e-5) -> dict:
    # Build RAFT dataset
    import random

    import numpy as np
    import torch.multiprocessing as mp
    from transformers import AutoTokenizer

    import post_train_workers as ptw

    rng = random.Random(99)
    sft_rows = [json.loads(l) for l in open(f"{POST_DIR}/sft_clean.jsonl", encoding="utf-8") if l.strip()]
    pool_a = [json.loads(l) for l in open(f"{POOLS_DIR}/A_sft.jsonl", encoding="utf-8") if l.strip()]
    passages = [r["text"] for r in pool_a]

    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    pad_id = tok.pad_token_id or 0
    max_len = config.SEQ_LEN
    all_ids, all_lab, all_att = [], [], []
    no_golden = 0

    for i, r in enumerate(sft_rows):
        gold = r["context"]
        q = r["question"]
        ans = r["answer"]
        is_no_gold = rng.random() < 0.10 or not r.get("answerable", True)

        # Pick three distractors
        distractors = []
        tries = 0
        while len(distractors) < 3 and tries < 25:
            tries += 1
            cand = rng.choice(passages)
            if cand == gold:
                continue
            if pc.jaccard_words(cand, gold) >= 0.75:
                continue
            distractors.append(cand[:650])
        while len(distractors) < 3:
            distractors.append(rng.choice(passages)[:650])

        if is_no_gold:
            no_golden += 1
            cand_extra = rng.choice(passages)[:650]
            ctx_list = (distractors + [cand_extra])[:4]
            target_ans = pc.DEFAULT_REFUSAL
        else:
            slot = rng.randint(0, 3)
            ctx_list = distractors[:]
            ctx_list.insert(slot, gold[:750])
            target_ans = ans

        raft_ctx = pc.format_raft_context(ctx_list)
        pr = pc.render_prompt(pc.build_user(raft_ctx, q))
        co = pc.render_completion(target_ans)
        p_ids = tok.encode(pr, add_special_tokens=False)
        c_ids = tok.encode(co, add_special_tokens=False)
        if len(p_ids) + len(c_ids) > max_len:
            keep = max_len - len(c_ids) - 4
            if keep < 64:
                continue
            p_ids = p_ids[-keep:]
        full = p_ids + c_ids
        labels = [-100] * len(p_ids) + c_ids
        att = [1] * len(full)
        pad_n = max_len - len(full)
        if pad_n > 0:
            full += [pad_id] * pad_n
            labels += [-100] * pad_n
            att += [0] * pad_n
        all_ids.append(full)
        all_lab.append(labels)
        all_att.append(att)

    n = len(all_ids)
    split = int(0.95 * n)
    os.makedirs(RAFT_TOKENS_DIR, exist_ok=True)
    arr_i = np.asarray(all_ids, dtype=np.int32)
    arr_l = np.asarray(all_lab, dtype=np.int32)
    arr_a = np.asarray(all_att, dtype=np.uint8)
    np.savez(f"{RAFT_TOKENS_DIR}/train.npz", input_ids=arr_i[:split], labels=arr_l[:split], attention_mask=arr_a[:split])
    np.savez(f"{RAFT_TOKENS_DIR}/val.npz", input_ids=arr_i[split:], labels=arr_l[split:], attention_mask=arr_a[split:])
    _write_json(
        f"{config.ANALYTICS_DIR}/phase8_raft_data.json",
        {"records": n, "train_count": split, "val_count": n - split, "no_golden_pct": round(100.0 * no_golden / max(1, n), 2)},
    )
    volume.commit()

    args = {
        "tag": "raft",
        "init_dir": SFT_DIR,
        "tokens_dir": RAFT_TOKENS_DIR,
        "out_dir": RAFT_DIR,
        "metrics_path": f"{config.ANALYTICS_DIR}/phase8_raft_train.json",
        "epochs": epochs,
        "lr": lr,
        "micro_batch_size": 16,
        "port": "29502",
    }
    mp.spawn(ptw.sft_ddp_worker, args=(4, args), nprocs=4, join=True)
    volume.commit()
    return {"raft_records": n}


@app.local_entrypoint()
def raft_train(epochs: int = 2, lr: float = 2e-5):
    build_and_train_raft_remote.remote(epochs=epochs, lr=lr)


@app.function(image=post_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 30)
def eval_models_remote(eval_prompts_jsonl: str) -> dict:
    # Evaluate all checkpoints
    import math
    import time

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    eval_rows = [json.loads(l) for l in eval_prompts_jsonl.splitlines() if l.strip()]

    candidates = [
        ("base", config.BASE_CKPT_DIR, False),
        ("sft", SFT_DIR, True),
        ("dpo", DPO_DIR, True),
        ("grpo", GRPO_DIR, True),
        ("rlaif", RLAIF_DIR, True),
        ("raft", RAFT_DIR, True),
    ]
    results: dict[str, dict] = {}
    outputs_for_judge: dict[str, list[dict]] = {}

    # Shared val shard
    val_bin = sorted(f"{config.VAL_TOKENS_DIR}/{f}" for f in os.listdir(config.VAL_TOKENS_DIR) if f.endswith(".bin"))
    val_arr = np.concatenate([np.memmap(p, dtype=np.uint16, mode="r") for p in val_bin[:4]])
    val_wins = len(val_arr) // config.SEQ_LEN
    n_eval_win = min(val_wins, 512)

    for name, path, is_chat in candidates:
        if not os.path.exists(f"{path}/config.json"):
            continue
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device)
        model.eval()

        # Compute val perplexity
        loss_sum = 0.0
        cnt = 0
        with torch.no_grad():
            for i in range(0, n_eval_win, 16):
                batch = np.stack([val_arr[j * config.SEQ_LEN : (j + 1) * config.SEQ_LEN] for j in range(i, min(i + 16, n_eval_win))])
                x = torch.from_numpy(batch.astype(np.int64)).to(device)
                loss_sum += float(model(input_ids=x, labels=x).loss.item())
                cnt += 1
        vloss = loss_sum / max(1, cnt)
        vppl = math.exp(min(20.0, vloss))

        # Score held-out prompts
        ng_scores = []
        tp = fp = fn = tn = 0
        lens = []
        model_outs = []
        with torch.no_grad():
            for r in eval_rows:
                if is_chat:
                    pr = pc.render_prompt(pc.build_user(r["context"], r["prompt"]))
                else:
                    pr = f"{r['context']}\n\nQuestion: {r['prompt']}\nAnswer:"
                ids = tok.encode(pr, return_tensors="pt", add_special_tokens=False).to(device)
                if ids.shape[1] > config.SEQ_LEN - 136:
                    ids = ids[:, -(config.SEQ_LEN - 136) :]
                gen = model.generate(
                    ids,
                    max_new_tokens=128,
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
                    sc = pc.numeric_grounding_score(txt, r["context"])
                    if sc is not None:
                        ng_scores.append(sc)
                model_outs.append({"prompt": r["prompt"], "context": r["context"], "answerable": ans_flag, "completion": txt})

        # Benchmark KV cache
        probe_x = torch.randint(10, 500, (1, 128), device=device)
        torch.cuda.synchronize()
        t_kv = time.time()
        with torch.no_grad():
            model.generate(probe_x, max_new_tokens=64, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        kv_tps = round(64.0 / max(1e-6, time.time() - t_kv), 1)

        t_noc = time.time()
        with torch.no_grad():
            model.generate(probe_x, max_new_tokens=64, do_sample=False, use_cache=False)
        torch.cuda.synchronize()
        noc_tps = round(64.0 / max(1e-6, time.time() - t_noc), 1)

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        results[name] = {
            "val_loss": round(vloss, 4),
            "val_ppl": round(vppl, 3),
            "numeric_grounding_pct": round(100.0 * float(np.mean(ng_scores)), 2) if ng_scores else None,
            "numeric_n": len(ng_scores),
            "refusal_precision": round(prec, 3),
            "refusal_recall": round(rec, 3),
            "refusal_f1": round(f1, 3),
            "avg_output_tokens": round(float(np.mean(lens)), 1),
            "kv_cache_tok_s": kv_tps,
            "no_cache_tok_s": noc_tps,
            "kv_speedup_x": round(kv_tps / max(1e-6, noc_tps), 2),
        }
        outputs_for_judge[name] = model_outs
        print(f"[eval {name}]", results[name], flush=True)
        del model
        torch.cuda.empty_cache()

    payload = {"metrics": results, "eval_n": len(eval_rows)}
    _write_json(f"{config.ANALYTICS_DIR}/phase9_evals.json", payload)
    _write_json(f"{POST_DIR}/eval_outputs_for_judge.json", outputs_for_judge)
    volume.commit()
    return {"metrics": results, "outputs": outputs_for_judge}


@app.local_entrypoint()
def eval_all(prompts_path: str = "post_data/eval_prompts.jsonl"):
    with open(prompts_path, encoding="utf-8") as fh:
        payload = fh.read()
    res = eval_models_remote.remote(payload)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/phase9_evals.json", "w", encoding="utf-8") as fh:
        json.dump({"metrics": res["metrics"]}, fh, indent=2)
    with open("post_data/eval_outputs_for_judge.json", "w", encoding="utf-8") as fh:
        json.dump(res["outputs"], fh, indent=2)
    print("EVALS SAVED LOCALLY")


@app.function(
    image=post_image,
    volumes=VOLUMES,
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
    timeout=60 * 20,
)
def push_variant_remote(stage: str) -> str:
    # Push stage checkpoint
    from huggingface_hub import HfApi

    mapping = {
        "sft": (SFT_DIR, f"{HF_USER}/slm-125m-bio-sft"),
        "dpo": (DPO_DIR, f"{HF_USER}/slm-125m-bio-dpo"),
        "grpo": (GRPO_DIR, f"{HF_USER}/slm-125m-bio-grpo"),
        "rlaif": (RLAIF_DIR, f"{HF_USER}/slm-125m-bio-rlaif"),
        "raft": (RAFT_DIR, f"{HF_USER}/slm-125m-bio-raft"),
    }
    local_dir, repo_id = mapping[stage]
    token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=local_dir, repo_id=repo_id, repo_type="model", commit_message=f"Upload {stage} checkpoint")
    print(f"PUSHED https://huggingface.co/{repo_id}")
    return repo_id


@app.local_entrypoint()
def push_stage(stage: str):
    push_variant_remote.remote(stage)


@app.function(image=post_image, volumes=VOLUMES)
def read_post_analytics() -> dict[str, str]:
    # Collect post analytics
    import glob

    out = {}
    for p in sorted(glob.glob(f"{config.ANALYTICS_DIR}/*")):
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                out[os.path.basename(p)] = fh.read()
    return out


@app.local_entrypoint()
def sync_all_analytics():
    bundle = read_post_analytics.remote()
    os.makedirs("analytics", exist_ok=True)
    for k, v in bundle.items():
        with open(os.path.join("analytics", k), "w", encoding="utf-8") as fh:
            fh.write(v)
        print(f"synced analytics/{k}")
