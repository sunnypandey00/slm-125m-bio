from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict

import modal

import config
import post_common as pc

APP_NAME = "slm-125m-bio-v2-curate"
app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: data_vol}

POST_V2_DIR = f"{config.DATA_ROOT}/post_v2"
POOLS_V2_DIR = f"{POST_V2_DIR}/pools"
RAW_V2_DIR = f"{POST_V2_DIR}/raw"
CUR_V2_DIR = f"{POST_V2_DIR}/curated"
TOK_V2_DIR = f"{POST_V2_DIR}/tokens"

# Closed-book system prompt
QA_CLOSED_SYS = (
    "You are a biomedical assistant. Provide an accurate, concise biomedical "
    "answer based on established clinical and scientific knowledge."
)

# Grounded instruct prompt
INSTRUCT_GROUNDED_SYS = (
    "You are a biomedical assistant. Follow the user's instruction strictly "
    "using ONLY the provided context."
)

_CTX_REF_PAT = re.compile(
    r"\b(the\s+passage|this\s+passage|the\s+study|this\s+study|the\s+authors|"
    r"these\s+patients|this\s+cohort|the\s+article|this\s+article|the\s+text|"
    r"provided\s+context|above\s+passage|this\s+report|this\s+trial)\b",
    re.IGNORECASE,
)

# CPU curation image
curate_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "datasets==3.6.0",
        "pyarrow==17.0.0",
        "numpy==2.1.3",
    )
    .add_local_python_source("config", "post_common", "dedup")
)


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


def _norm_key(text: str) -> str:
    # Normalize question key
    norm = re.sub(r"\s+", " ", (text or "").lower()).strip()
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).hexdigest()


def _shingles(text: str, k: int = 4) -> set[int]:
    # Build word shingles
    toks = [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2]
    if len(toks) < k:
        return {hash(tuple(toks))} if toks else set()
    return {hash(tuple(toks[i : i + k])) for i in range(len(toks) - k + 1)}


def _dedup_near(rows: list[dict], text_key: str, jaccard_thr: float = 0.72) -> tuple[list[dict], int, int]:
    # Exact near dedup
    seen_exact: set[str] = set()
    buckets: dict[int, list[int]] = defaultdict(list)
    kept: list[dict] = []
    kept_words: list[set[str]] = []
    exact_drops = 0
    near_drops = 0

    for r in rows:
        txt = str(r.get(text_key, "")).strip()
        ek = _norm_key(txt)
        if ek in seen_exact:
            exact_drops += 1
            continue
        sh = _shingles(txt, 4)
        cands: set[int] = set()
        for h in sh:
            for idx in buckets.get(h, ()):
                cands.add(idx)
        wset = pc.content_words(txt)
        is_dup = False
        for idx in cands:
            other = kept_words[idx]
            if wset and other:
                jac = len(wset & other) / len(wset | other)
                if jac >= jaccard_thr:
                    is_dup = True
                    break
        if is_dup:
            near_drops += 1
            continue
        seen_exact.add(ek)
        new_idx = len(kept)
        kept.append(r)
        kept_words.append(wset)
        for h in sh:
            if len(buckets[h]) < 64:
                buckets[h].append(new_idx)

    return kept, exact_drops, near_drops


def _nums_grounded(answer: str, context: str, strip_list_nums: bool = False) -> bool:
    # Verify exact numbers
    txt = re.sub(r"(?m)^\s*\d+[\.\)]\s+", "", answer) if strip_list_nums else answer
    score = pc.numeric_grounding_score(txt, context)
    return True if score is None else score >= 0.999


def _format_record(rec: dict, mode: str) -> tuple[str, str]:
    # Render training pair
    if mode == "instruct":
        user = f"<context>\n{rec['context'].strip()}\n</context>\n\nInstruction: {rec['instruction'].strip()}"
        return pc.render_prompt(user, system=INSTRUCT_GROUNDED_SYS), pc.render_completion(rec["response"].strip())
    if mode == "qa_closed":
        user = f"Question: {rec['question'].strip()}"
        return pc.render_prompt(user, system=QA_CLOSED_SYS), pc.render_completion(rec["answer"].strip())
    user = pc.build_user(rec["context"].strip(), rec["question"].strip())
    return pc.render_prompt(user, system=pc.SYSTEM_PROMPT), pc.render_completion(rec["answer"].strip())


def _tokenize_split(
    tok,
    train_rows: list[dict],
    val_rows: list[dict],
    mode_fn,
    out_dir: str,
    max_len: int = 1024,
) -> dict:
    # Tokenize masked arrays
    import numpy as np

    pad_id = tok.pad_token_id or 0

    def pack(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        ids_l, lab_l, att_l = [], [], []
        dropped_len = 0
        learned_tot = total_tok = 0
        prompts = []
        comps = []
        for r in rows:
            pr, co = _format_record(r, mode_fn(r))
            prompts.append(pr)
            comps.append(co)
        p_batch = tok(prompts, add_special_tokens=False)["input_ids"] if prompts else []
        c_batch = tok(comps, add_special_tokens=False)["input_ids"] if comps else []
        for p_ids, c_ids in zip(p_batch, c_batch):
            if len(p_ids) + len(c_ids) > max_len or len(c_ids) < 2:
                dropped_len += 1
                continue
            full = p_ids + c_ids
            labels = [-100] * len(p_ids) + c_ids
            att = [1] * len(full)
            pad_n = max_len - len(full)
            if pad_n > 0:
                full += [pad_id] * pad_n
                labels += [-100] * pad_n
                att += [0] * pad_n
            ids_l.append(full)
            lab_l.append(labels)
            att_l.append(att)
            learned_tot += len(c_ids)
            total_tok += len(p_ids) + len(c_ids)
        return (
            np.asarray(ids_l, dtype=np.int32),
            np.asarray(lab_l, dtype=np.int32),
            np.asarray(att_l, dtype=np.uint8),
            {
                "packed": len(ids_l),
                "dropped_over_1024": dropped_len,
                "avg_tokens": round(total_tok / max(1, len(ids_l)), 1),
                "learned_pct": round(100.0 * learned_tot / max(1, total_tok), 2),
            },
        )

    tr_i, tr_l, tr_a, tr_s = pack(train_rows)
    va_i, va_l, va_a, va_s = pack(val_rows)
    os.makedirs(out_dir, exist_ok=True)
    np.savez(f"{out_dir}/train.npz", input_ids=tr_i, labels=tr_l, attention_mask=tr_a)
    np.savez(f"{out_dir}/val.npz", input_ids=va_i, labels=va_l, attention_mask=va_a)
    return {"train": tr_s, "val": va_s}


def _balance_per_doc(
    rows: list[dict],
    target_n: int,
    max_per_doc: int = 2,
    seed: int = 2027,
) -> list[dict]:
    # Balance docs sources
    rng = random.Random(seed)
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    for lst in by_src.values():
        rng.shuffle(lst)

    ratios = {"pubmed-articles": 0.50, "pubmed-abstracts": 0.35, "med-textbooks": 0.15}
    selected: list[dict] = []
    doc_cnt: dict[str, int] = defaultdict(int)
    leftovers: list[dict] = []

    for src, ratio in ratios.items():
        cap = int(target_n * ratio)
        taken = 0
        for r in by_src.get(src, []):
            if doc_cnt[r["doc_id"]] >= max_per_doc:
                continue
            if taken < cap:
                selected.append(r)
                doc_cnt[r["doc_id"]] += 1
                taken += 1
            else:
                leftovers.append(r)

    rng.shuffle(leftovers)
    for r in leftovers:
        if len(selected) >= target_n:
            break
        if doc_cnt[r["doc_id"]] >= max_per_doc:
            continue
        selected.append(r)
        doc_cnt[r["doc_id"]] += 1

    rng.shuffle(selected)
    return selected


def _load_eval_ngrams(n: int = 13) -> set[int]:
    # Load holdout ngrams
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


@app.function(image=curate_image, volumes=VOLUMES, timeout=60 * 25, cpu=4.0, memory=12_288)
def curate_v2_remote(
    target_qa_closed: int = 18_000,
    target_qa_grounded: int = 2_000,
    n_shared_eval: int = 500,
) -> dict:
    # Curate posttrain datasets
    from transformers import AutoTokenizer

    t0 = time.time()
    data_vol.reload()
    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    rng = random.Random(2027)

    # Build holdout ngrams
    holdout_ngrams: set[int] = set()
    v1_d_eval = _read_jsonl(f"{config.DATA_ROOT}/post/pools/D_eval.jsonl")
    v2_c_pool = _read_jsonl(f"{POOLS_V2_DIR}/C_val.jsonl")
    v2_d_pool = _read_jsonl(f"{POOLS_V2_DIR}/D_eval.jsonl")
    v2_b_pool = _read_jsonl(f"{POOLS_V2_DIR}/B_rl.jsonl")

    forbidden_eval_docs = {r["doc_id"] for r in v1_d_eval + v2_c_pool + v2_d_pool + v2_b_pool}
    for r in v1_d_eval + v2_c_pool + v2_d_pool:
        holdout_ngrams |= pc.word_ngrams(r.get("text", ""), 13)
    print(f"[curate] loaded pools + {len(holdout_ngrams):,} holdout ngrams in {time.time()-t0:.1f}s", flush=True)

    # Curate QA split
    qa_raw_all = _read_jsonl(f"{RAW_V2_DIR}/qa_topup_raw.jsonl") + _read_jsonl(f"{RAW_V2_DIR}/qa_raw.jsonl")
    qa_drops = defaultdict(int)
    qa_closed_cand: list[dict] = []
    qa_grounded_ref: list[dict] = []

    for r in qa_raw_all:
        if r.get("source") not in pc.ALLOWED_BIO_SOURCES:
            qa_drops["bad_source"] += 1
            continue
        if r.get("doc_id") in forbidden_eval_docs:
            qa_drops["doc_leak"] += 1
            continue
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        ctx = str(r.get("context", "")).strip()
        if not pc.format_ok(q, a):
            qa_drops["format"] += 1
            continue
        if pc.word_ngrams(f"{q} {a}", 13) & holdout_ngrams:
            qa_drops["eval_ngram"] += 1
            continue
        is_ans = bool(r.get("answerable", True))
        if not is_ans or pc.is_refusal(a):
            qa_grounded_ref.append(
                {
                    "doc_id": r["doc_id"],
                    "source": r["source"],
                    "context": ctx,
                    "question": q,
                    "answer": pc.DEFAULT_REFUSAL,
                    "answerable": False,
                    "mode": "qa_grounded",
                }
            )
            continue
        if not pc.is_faithful(a, ctx, 0.45):
            qa_drops["faithfulness"] += 1
            continue
        if not _nums_grounded(a, ctx):
            qa_drops["num_hallucination"] += 1
            continue
        if _CTX_REF_PAT.search(q):
            qa_drops["ctx_ref_question"] += 1
            continue
        qa_closed_cand.append(
            {
                "doc_id": r["doc_id"],
                "source": r["source"],
                "context": ctx,
                "question": q,
                "answer": a,
                "answerable": True,
                "mode": "qa_closed",
            }
        )

    qa_dedup, ex_d, nr_d = _dedup_near(qa_closed_cand, "question", 0.72)
    qa_drops["exact_dup"] = ex_d
    qa_drops["near_dup"] = nr_d

    # Hold out QA-disjoint
    rng.shuffle(qa_dedup)
    eval_qa_shared = qa_dedup[:n_shared_eval]
    qa_train_pool = qa_dedup[n_shared_eval:]

    # Strip shared ngrams
    shared_ng = set().union(*(pc.word_ngrams(f"{r['question']} {r['answer']}", 13) for r in eval_qa_shared))
    qa_train_pool = [r for r in qa_train_pool if not (pc.word_ngrams(f"{r['question']} {r['answer']}", 13) & shared_ng)]

    qa_closed_sel = _balance_per_doc(qa_train_pool, target_qa_closed, max_per_doc=2, seed=2027)
    used_q_keys = {_norm_key(r["question"]) for r in qa_closed_sel + eval_qa_shared}
    grounded_ans_pool = [dict(r, mode="qa_grounded") for r in qa_train_pool if _norm_key(r["question"]) not in used_q_keys]
    qa_ref_dedup, _, _ = _dedup_near(qa_grounded_ref, "question", 0.72)
    n_g_ref = int(target_qa_grounded * 0.10)
    n_g_ans = target_qa_grounded - n_g_ref
    qa_grounded_sel = _balance_per_doc(grounded_ans_pool, n_g_ans, max_per_doc=1, seed=2028) + qa_ref_dedup[:n_g_ref]

    sft_train_all = qa_closed_sel + qa_grounded_sel
    rng.shuffle(sft_train_all)
    print(f"[curate] QA done: closed={len(qa_closed_sel)} grounded={len(qa_grounded_sel)} shared_eval={len(eval_qa_shared)} ({time.time()-t0:.1f}s)", flush=True)

    # Curate instruct split
    inst_raw = _read_jsonl(f"{RAW_V2_DIR}/instruct_raw.jsonl")
    inst_drops = defaultdict(int)
    inst_clean: list[dict] = []
    for r in inst_raw:
        if r.get("source") not in pc.ALLOWED_BIO_SOURCES or r.get("doc_id") in forbidden_eval_docs:
            inst_drops["source_or_leak"] += 1
            continue
        instr = str(r.get("instruction", "")).strip()
        resp = str(r.get("response", "")).strip()
        ctx = str(r.get("context", "")).strip()
        task = str(r.get("task", "")).strip()
        if not (10 <= len(instr) <= 420 and 12 <= len(resp) <= 1000):
            inst_drops["format"] += 1
            continue
        if task == "extract_json":
            try:
                parsed = json.loads(resp)
                if not isinstance(parsed, dict) or len(parsed) < 2:
                    inst_drops["bad_json"] += 1
                    continue
            except Exception:
                inst_drops["bad_json"] += 1
                continue
        min_ov = 0.30 if task in ("paraphrase", "summarize", "extract_json") else 0.42
        if not pc.is_faithful(resp, ctx, min_ov):
            inst_drops["faithfulness"] += 1
            continue
        if not _nums_grounded(resp, ctx, strip_list_nums=(task == "order_steps")):
            inst_drops["num_hallucination"] += 1
            continue
        if pc.word_ngrams(f"{instr} {resp}", 13) & (holdout_ngrams | shared_ng):
            inst_drops["eval_ngram"] += 1
            continue
        inst_clean.append(r)

    inst_clean, i_ex, i_nr = _dedup_near(inst_clean, "response", 0.78)
    inst_drops["exact_dup"] = i_ex
    inst_drops["near_dup"] = i_nr
    rng.shuffle(inst_clean)
    inst_val_n = min(400, max(100, len(inst_clean) // 25))
    inst_val = inst_clean[:inst_val_n]
    inst_train = inst_clean[inst_val_n:]
    print(f"[curate] Instruct done: train={len(inst_train)} val={len(inst_val)} ({time.time()-t0:.1f}s)", flush=True)

    # Curate RAFT split
    raft_raw = _read_jsonl(f"{RAW_V2_DIR}/raft_raw.jsonl")
    raft_drops = defaultdict(int)
    raft_ans: list[dict] = []
    raft_ref: list[dict] = []
    raft_ctxs = [str(r.get("context", "")).strip() for r in raft_raw]
    raft_ctx_lens = [len(x) for x in tok(raft_ctxs, add_special_tokens=False)["input_ids"]] if raft_ctxs else []
    for r, ctx_tok_len in zip(raft_raw, raft_ctx_lens):
        if r.get("source") not in pc.ALLOWED_BIO_SOURCES or r.get("doc_id") in forbidden_eval_docs:
            raft_drops["source_or_leak"] += 1
            continue
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        ctx = str(r.get("context", "")).strip()
        gold = str(r.get("gold_context", ctx)).strip()
        is_ans = bool(r.get("answerable", True))
        if not pc.format_ok(q, a):
            raft_drops["format"] += 1
            continue
        if ctx_tok_len > 580:
            raft_drops["ctx_too_long"] += 1
            continue
        if pc.word_ngrams(f"{q} {a}", 13) & (holdout_ngrams | shared_ng):
            raft_drops["eval_ngram"] += 1
            continue
        if is_ans:
            if pc.is_refusal(a):
                raft_drops["spurious_refusal"] += 1
                continue
            if not pc.is_faithful(a, gold, 0.45):
                raft_drops["faithfulness"] += 1
                continue
            if not _nums_grounded(a, gold):
                raft_drops["num_hallucination"] += 1
                continue
            raft_ans.append(r)
        else:
            r_copy = dict(r)
            r_copy["answer"] = pc.DEFAULT_REFUSAL
            raft_ref.append(r_copy)

    raft_ans, r_ex, r_nr = _dedup_near(raft_ans, "question", 0.72)
    raft_ref, _, _ = _dedup_near(raft_ref, "question", 0.72)
    raft_drops["exact_dup"] = r_ex
    raft_drops["near_dup"] = r_nr
    max_raft_ref = int(len(raft_ans) * 0.10 / 0.90)
    raft_ref = raft_ref[:max_raft_ref]
    raft_clean = raft_ans + raft_ref
    rng.shuffle(raft_clean)
    print(f"[curate] RAFT done: train={len(raft_clean)} ref={len(raft_ref)} ({time.time()-t0:.1f}s)", flush=True)

    # Curate eval splits
    def clean_eval_qa(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            q, a, ctx = str(r.get("question", "")).strip(), str(r.get("answer", "")).strip(), str(r.get("context", "")).strip()
            if pc.format_ok(q, a) and not pc.is_refusal(a) and not _CTX_REF_PAT.search(q) and pc.is_faithful(a, ctx, 0.42) and _nums_grounded(a, ctx):
                out.append(dict(r, mode="qa_closed"))
        out, _, _ = _dedup_near(out, "question", 0.75)
        return out

    def clean_eval_raft(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            q, a, ctx = str(r.get("question", "")).strip(), str(r.get("answer", "")).strip(), str(r.get("context", "")).strip()
            gold = str(r.get("gold_context", ctx)).strip()
            if not pc.format_ok(q, a):
                continue
            if r.get("answerable", True):
                if not pc.is_refusal(a) and pc.is_faithful(a, gold, 0.42) and _nums_grounded(a, gold):
                    out.append(dict(r, mode="raft"))
            else:
                out.append(dict(r, answer=pc.DEFAULT_REFUSAL, mode="raft"))
        out, _, _ = _dedup_near(out, "question", 0.75)
        return out

    val_qa_clean = clean_eval_qa(_read_jsonl(f"{RAW_V2_DIR}/val_qa_raw.jsonl"))
    val_raft_clean = clean_eval_raft(_read_jsonl(f"{RAW_V2_DIR}/val_raft_raw.jsonl"))
    eval_qa_clean = clean_eval_qa(_read_jsonl(f"{RAW_V2_DIR}/eval_qa_raw.jsonl"))
    eval_raft_clean = clean_eval_raft(_read_jsonl(f"{RAW_V2_DIR}/eval_raft_raw.jsonl"))

    rl_raw = _read_jsonl(f"{RAW_V2_DIR}/rl_prompts_raw.jsonl")
    rl_clean = []
    for r in rl_raw:
        q, a, ctx = str(r.get("question", "")).strip(), str(r.get("answer", "")).strip(), str(r.get("context", "")).strip()
        if not pc.format_ok(q, a):
            continue
        if r.get("answerable", True):
            if pc.is_refusal(a) or not pc.is_faithful(a, ctx, 0.42) or not _nums_grounded(a, ctx):
                continue
            rl_clean.append(r)
        else:
            rl_clean.append(dict(r, answer=pc.DEFAULT_REFUSAL))
    rl_clean, _, _ = _dedup_near(rl_clean, "question", 0.75)

    # Assert zero leakage
    train_doc_ids = {r["doc_id"] for r in sft_train_all + inst_train + raft_clean}
    eval_doc_ids = {r["doc_id"] for r in val_qa_clean + eval_qa_clean + val_raft_clean + eval_raft_clean + rl_clean}
    assert len(train_doc_ids & eval_doc_ids) == 0, "Doc leakage detected"

    # Persist curated JSONLs
    _write_jsonl(f"{CUR_V2_DIR}/instruct_train.jsonl", inst_train)
    _write_jsonl(f"{CUR_V2_DIR}/instruct_val.jsonl", inst_val)
    _write_jsonl(f"{CUR_V2_DIR}/sft_train.jsonl", sft_train_all)
    _write_jsonl(f"{CUR_V2_DIR}/raft_train.jsonl", raft_clean)
    _write_jsonl(f"{CUR_V2_DIR}/rl_prompts.jsonl", rl_clean)
    _write_jsonl(f"{CUR_V2_DIR}/val_qa.jsonl", val_qa_clean)
    _write_jsonl(f"{CUR_V2_DIR}/val_raft.jsonl", val_raft_clean)
    _write_jsonl(f"{CUR_V2_DIR}/eval_qa_disjoint.jsonl", eval_qa_clean)
    _write_jsonl(f"{CUR_V2_DIR}/eval_raft_disjoint.jsonl", eval_raft_clean)
    _write_jsonl(f"{CUR_V2_DIR}/eval_qa_shared.jsonl", eval_qa_shared)

    # Tokenize training stages
    print(f"[curate] tokenizing splits ({time.time()-t0:.1f}s)...", flush=True)
    tok_stats = {
        "instruct": _tokenize_split(tok, inst_train, inst_val, lambda r: "instruct", f"{TOK_V2_DIR}/instruct"),
        "sft": _tokenize_split(tok, sft_train_all, val_qa_clean, lambda r: r.get("mode", "qa_closed"), f"{TOK_V2_DIR}/sft"),
        "raft": _tokenize_split(tok, raft_clean, val_raft_clean, lambda r: "raft", f"{TOK_V2_DIR}/raft"),
    }
    print(f"[curate] tokenization done ({time.time()-t0:.1f}s)", flush=True)

    # Build human audit
    sample_20 = (
        [dict(r, sample_group="instruct") for r in rng.sample(inst_train, min(6, len(inst_train)))]
        + [dict(r, sample_group="sft_closed") for r in rng.sample(qa_closed_sel, min(6, len(qa_closed_sel)))]
        + [dict(r, sample_group="sft_grounded") for r in rng.sample(qa_grounded_sel, min(2, len(qa_grounded_sel)))]
        + [dict(r, sample_group="raft") for r in rng.sample(raft_clean, min(6, len(raft_clean)))]
    )
    _write_jsonl(f"{CUR_V2_DIR}/sample_20_curated.jsonl", sample_20)

    sft_src_dist = defaultdict(int)
    for r in qa_closed_sel:
        sft_src_dist[r["source"]] += 1
    inst_task_dist = defaultdict(int)
    for r in inst_train:
        inst_task_dist[r["task"]] += 1

    audit = {
        "elapsed_sec": round(time.time() - t0, 1),
        "raw_counts": {
            "qa_all": len(qa_raw_all),
            "instruct": len(inst_raw),
            "raft": len(raft_raw),
            "rl": len(rl_raw),
        },
        "drops": {
            "qa": dict(qa_drops),
            "instruct": dict(inst_drops),
            "raft": dict(raft_drops),
        },
        "curated_counts": {
            "instruct_train": len(inst_train),
            "instruct_val": len(inst_val),
            "sft_closed": len(qa_closed_sel),
            "sft_grounded": len(qa_grounded_sel),
            "sft_total": len(sft_train_all),
            "raft_train": len(raft_clean),
            "raft_no_gold_pct": round(100.0 * len(raft_ref) / max(1, len(raft_clean)), 2),
            "rl_prompts": len(rl_clean),
            "val_qa": len(val_qa_clean),
            "val_raft": len(val_raft_clean),
            "eval_qa_disjoint": len(eval_qa_clean),
            "eval_raft_disjoint": len(eval_raft_clean),
            "eval_qa_shared": len(eval_qa_shared),
        },
        "instruct_task_dist": dict(inst_task_dist),
        "sft_closed_source_dist": dict(sft_src_dist),
        "sft_closed_unique_docs": len({r["doc_id"] for r in qa_closed_sel}),
        "doc_overlap_train_vs_eval_rl": 0,
        "token_stats": tok_stats,
        "sample_20": sample_20,
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_curation_audit.json", audit)
    data_vol.commit()
    print("V2 CURATION AUDIT:", json.dumps({k: v for k, v in audit.items() if k != "sample_20"}, indent=2))
    return audit


@app.local_entrypoint()
def curate():
    # Run curation pipeline
    res = curate_v2_remote.remote()
    sample_20 = res.pop("sample_20", [])
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_curation_audit.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    os.makedirs("post_data_v2/curated", exist_ok=True)
    with open("post_data_v2/curated/sample_20_curated.jsonl", "w", encoding="utf-8") as fh:
        for r in sample_20:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Saved analytics/v2_curation_audit.json and post_data_v2/curated/sample_20_curated.jsonl")
