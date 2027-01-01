from __future__ import annotations

import json
import os
import random
import re
import time

import modal

import config
import post_common as pc

APP_NAME = "slm-125m-bio-v2-gen"
app = modal.App(APP_NAME)

# Modal volumes
data_vol = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
hf_vol = modal.Volume.from_name("slm-v2-hf-cache", create_if_missing=True)

CPU_VOLUMES = {config.DATA_ROOT: data_vol}
GPU_VOLUMES = {config.DATA_ROOT: data_vol, "/hf_cache": hf_vol}

# Output directory paths
POST_V2_DIR = f"{config.DATA_ROOT}/post_v2"
POOLS_V2_DIR = f"{POST_V2_DIR}/pools"
RAW_V2_DIR = f"{POST_V2_DIR}/raw"
SMOKE_PATH = f"{POST_V2_DIR}/smoke_20.jsonl"
GEN_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"

# CPU pool image
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets==3.6.0", "pyarrow==17.0.0", "numpy==2.1.3")
    .add_local_python_source("config", "post_common", "dedup")
)

# vLLM GPU image
vllm_image = (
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
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    .add_local_python_source("config", "post_common")
)

# QA system prompt
QA_SYS = (
    "You create high-quality biomedical QA training pairs from a source passage. "
    "Return ONLY valid JSON with keys: question, answer, answerable (boolean). "
    "No markdown fences, no commentary."
)

# Instruct system prompt
INSTRUCT_SYS = (
    "You create high-quality biomedical instruction-following pairs from a source passage. "
    "Return ONLY valid JSON with keys: task, instruction, response. "
    "No markdown fences, no commentary."
)

QA_CONCISE_PROMPT = (
    "Read the biomedical passage below and write ONE focused, direct biomedical question "
    "(8 to 16 words, single clear focus) that can be answered strictly from the passage, "
    "along with a concise, accurate answer (1 to 2 sentences) preserving exact numbers and clinical terms.\n\n"
    "Passage:\n{passage}\n\n"
    "Return JSON: {{\"question\": \"...\", \"answer\": \"...\", \"answerable\": true}}"
)

QA_DETAILED_PROMPT = (
    "Read the biomedical passage below and write ONE realistic, detailed biomedical question "
    "(16 to 30 words, phrased like a clinician or researcher) that can be answered strictly from "
    "the passage, along with a faithful answer (2 to 3 sentences) preserving exact numbers, drug names, and caveats.\n\n"
    "Passage:\n{passage}\n\n"
    "Return JSON: {{\"question\": \"...\", \"answer\": \"...\", \"answerable\": true}}"
)

QA_REF_PROMPT = (
    "Read the biomedical passage below and write ONE realistic, plausible biomedical question "
    "(10 to 26 words) about a closely related clinical detail (dosage, side effect, "
    "follow-up duration, biomarker, or subgroup) that is NOT answered anywhere in the passage.\n\n"
    "Passage:\n{passage}\n\n"
    "Set answer to exactly: \"The provided context does not contain enough information to answer this question.\"\n"
    "Return JSON: {{\"question\": \"...\", \"answer\": \"The provided context does not contain enough information to answer this question.\", \"answerable\": false}}"
)

INSTRUCT_TASKS: tuple[tuple[str, str], ...] = (
    (
        "summarize",
        "Write an instruction asking to summarize the passage in 2 to 3 concise clinical sentences, and put the faithful summary in response.",
    ),
    (
        "extract_bullets",
        "Write an instruction asking to extract key quantitative findings, drugs, or clinical parameters as 3 to 4 short bullet points, and put the faithful bullet list in response.",
    ),
    (
        "compare",
        "Write an instruction asking to compare or contrast two groups, mechanisms, treatments, or outcomes from the passage, and put the faithful comparison in response.",
    ),
    (
        "order_steps",
        "Write an instruction asking to outline the sequence, mechanism, or clinical progression in numbered steps, and put the faithful numbered steps in response.",
    ),
    (
        "paraphrase",
        "Write an instruction asking to explain the core clinical finding in clear language for a medical student without losing accuracy, and put the explanation in response.",
    ),
    (
        "extract_json",
        "Write an instruction asking to extract key clinical entities (condition, intervention_or_mechanism, main_outcome) as a compact JSON object. Set response to a JSON object with those exact 3 string keys (NOT prose).",
    ),
)

INSTRUCT_PROMPT = (
    "Task type: {task_name}.\n"
    "Goal: {task_desc}\n"
    "Use ONLY facts present in the passage. Keep instruction natural (10 to 28 words) "
    "and response concise (under 90 words).\n\n"
    "Passage:\n{passage}\n\n"
    "Return JSON: {{\"task\": \"{task_name}\", \"instruction\": \"...\", \"response\": ...}}"
)

# Self-contained QA angles
QA_SELF_ANGLES: tuple[tuple[str, str], ...] = (
    (
        "mechanism",
        "Focus on the biological mechanism, pathophysiology, molecular pathway, or etiology.",
    ),
    (
        "clinical",
        "Focus on diagnosis, clinical presentation, biomarkers, imaging, or risk factors.",
    ),
    (
        "treatment",
        "Focus on pharmacology, therapy, surgical/clinical management, dosing, or adverse effects.",
    ),
    (
        "quantitative",
        "Focus on a concrete quantitative finding, clinical threshold, trial outcome, or clinical caveat.",
    ),
)

QA_SELF_CONCISE_PROMPT = (
    "Read the biomedical passage below and write ONE 100% self-contained, direct biomedical question "
    "(8 to 16 words) that explicitly names the exact disease, drug, gene, organism, or procedure. "
    "NEVER refer to 'the passage', 'this study', 'the authors', 'these patients', or 'the article'. "
    "{angle_desc} Write a concise, accurate answer (1 to 2 sentences) grounded strictly in the passage, "
    "preserving exact clinical terms and numbers.\n\n"
    "Passage:\n{passage}\n\n"
    "Return JSON: {{\"question\": \"...\", \"answer\": \"...\", \"answerable\": true}}"
)

QA_SELF_DETAILED_PROMPT = (
    "Read the biomedical passage below and write ONE 100% self-contained, clinician-level biomedical question "
    "(16 to 28 words) that explicitly names the exact disease, drug, gene, organism, or procedure. "
    "NEVER refer to 'the passage', 'this study', 'the authors', 'these patients', or 'the article'. "
    "{angle_desc} Write a faithful answer (2 to 3 sentences) grounded strictly in the passage, "
    "preserving exact numbers, drug names, and caveats.\n\n"
    "Passage:\n{passage}\n\n"
    "Return JSON: {{\"question\": \"...\", \"answer\": \"...\", \"answerable\": true}}"
)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
_THINK_TAG = re.compile(r"<think>.*?</think>", re.DOTALL)


def _write_json(path: str, payload: dict) -> None:
    # Write JSON file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _write_jsonl(path: str, rows: list[dict], append: bool = False) -> None:
    # Write JSONL file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _parse_json_obj(raw: str) -> dict | None:
    # Parse model JSON
    cleaned = _THINK_TAG.sub("", raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = _JSON_BLOCK.search(cleaned)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _trim_for_raft(text: str, max_chars: int = 480) -> str:
    # Keep RAFT compact
    t = " ".join(text.split())
    if len(t) <= max_chars:
        return t
    cut = t.rfind(" ", 0, max_chars)
    return (t[:cut] if cut > 200 else t[:max_chars]).strip()


def _format_chat(tok, sys_msg: str, user_msg: str) -> str:
    # Render chat template
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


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


@app.function(image=cpu_image, volumes=CPU_VOLUMES, timeout=60 * 25, cpu=4.0, memory=12_288)
def build_pools_v2_remote(
    n_a: int = 18_000,
    n_b: int = 5_500,
    n_c: int = 600,
    n_d: int = 600,
) -> dict:
    # Build disjoint pools
    import glob

    t0 = time.time()
    rng = random.Random(2027)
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
        stride = 5 if src == "pubmed-abstracts" else (1 if src == "med-textbooks" else 2)
        for sf in shard_files:
            base = os.path.basename(sf)
            with open(sf, encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if idx % stride != 0:
                        continue
                    text = line.rstrip("\n")
                    if len(text) < 480:
                        continue
                    doc_id = f"{src}/{base}:{idx}"
                    pool_name = pc.pool_of_doc(doc_id)
                    cap = int(targets[pool_name] * per_src_cap[src]) + 1
                    if len(pools[pool_name]) >= targets[pool_name]:
                        continue
                    if src_counts[pool_name][src] >= cap:
                        continue
                    chunks = pc.chunk_text(text, size=1200, min_size=420)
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

    # Verify doc overlap
    id_sets = {k: {r["doc_id"] for r in v} for k, v in pools.items()}
    names = list(targets.keys())
    pair_doc_overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = len(id_sets[a] & id_sets[b])
            pair_doc_overlaps[f"{a}_vs_{b}"] = ov
            assert ov == 0, f"Leakage {a}/{b}: {ov}"

    # Strip ngram overlaps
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
        _write_jsonl(f"{POOLS_V2_DIR}/{k}.jsonl", rows)

    audit = {
        "allowed_sources": list(pc.ALLOWED_BIO_SOURCES),
        "fineweb_excluded": True,
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "source_breakdown": src_counts,
        "eval_ngrams_loaded": len(eval_ngrams),
        "eval_contam_drops": contam_drops,
        "doc_id_overlaps": pair_doc_overlaps,
        "ngram13_overlaps": pair_ng_overlaps,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_pools_audit.json", audit)
    data_vol.commit()
    print("V2 POOLS AUDIT:", json.dumps(audit, indent=2))
    return audit


@app.function(
    image=vllm_image,
    volumes=GPU_VOLUMES,
    gpu="H100",
    cpu=8.0,
    memory=98_304,
    timeout=60 * 75,
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
)
def bulk_gen_v2_remote(
    n_rl: int = 5_000,
    n_instruct: int = 14_000,
    n_raft: int = 22_000,
    n_qa: int = 50_000,
    batch_size: int = 2_000,
    max_usd: float = 4.00,
    model_id: str = GEN_MODEL_ID,
) -> dict:
    # Run bulk generation
    from vllm import LLM, SamplingParams

    t0 = time.time()
    rate_per_sec = 4.29 / 3600.0
    data_vol.reload()
    hf_vol.reload()

    with open(f"{POOLS_V2_DIR}/A_sft.jsonl", encoding="utf-8") as fh:
        a_docs = [json.loads(line) for line in fh]
    with open(f"{POOLS_V2_DIR}/B_rl.jsonl", encoding="utf-8") as fh:
        b_docs = [json.loads(line) for line in fh]

    rng = random.Random(2027)
    rng.shuffle(a_docs)
    rng.shuffle(b_docs)

    t_load = time.time()
    llm = LLM(
        model=model_id,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    tok = llm.get_tokenizer()
    load_sec = time.time() - t_load
    print(f"[bulk] model loaded in {load_sec:.1f}s (est ${(time.time()-t0)*rate_per_sec:.3f})", flush=True)

    params = SamplingParams(temperature=0.55, top_p=0.92, max_tokens=240)
    os.makedirs(RAW_V2_DIR, exist_ok=True)
    stats: dict[str, dict] = {}
    stopped_budget = False

    def elapsed_usd() -> float:
        return (time.time() - t0) * rate_per_sec

    def run_split(name: str, items: list[dict], out_path: str, is_instruct: bool = False) -> None:
        nonlocal stopped_budget
        if os.path.exists(out_path):
            os.remove(out_path)
        kept = 0
        dropped = 0
        out_toks = 0
        t_split = time.time()

        for start in range(0, len(items), batch_size):
            if elapsed_usd() >= max_usd:
                stopped_budget = True
                print(f"[bulk] budget cap ${max_usd:.2f} reached during {name} at {start}", flush=True)
                break
            chunk = items[start : start + batch_size]
            prompts = [it["rendered"] for it in chunk]
            outs = llm.generate(prompts, params)
            valid_rows: list[dict] = []
            for it, out in zip(chunk, outs):
                raw_txt = out.outputs[0].text
                out_toks += len(out.outputs[0].token_ids)
                obj = _parse_json_obj(raw_txt)
                if not obj:
                    dropped += 1
                    continue

                if is_instruct:
                    instr = str(obj.get("instruction") or "").strip()
                    resp_val = obj.get("response")
                    task_name = it["task"]
                    if task_name == "extract_json":
                        if isinstance(resp_val, dict):
                            resp = json.dumps(resp_val, ensure_ascii=False)
                        elif isinstance(resp_val, str):
                            try:
                                parsed_r = json.loads(resp_val)
                                if not isinstance(parsed_r, dict):
                                    dropped += 1
                                    continue
                                resp = json.dumps(parsed_r, ensure_ascii=False)
                            except Exception:
                                dropped += 1
                                continue
                        else:
                            dropped += 1
                            continue
                    else:
                        if not isinstance(resp_val, str):
                            dropped += 1
                            continue
                        resp = resp_val.strip()
                    if not (10 <= len(instr) <= 420 and 12 <= len(resp) <= 1000):
                        dropped += 1
                        continue
                    valid_rows.append(
                        {
                            "split": name,
                            "task": task_name,
                            "doc_id": it["doc_id"],
                            "source": it["source"],
                            "context": it["context"],
                            "instruction": instr,
                            "response": resp,
                        }
                    )
                else:
                    q = str(obj.get("question") or "").strip()
                    a = str(obj.get("answer") or "").strip()
                    ans_flag = bool(it["answerable"])
                    if not ans_flag:
                        a = pc.DEFAULT_REFUSAL
                    if not pc.format_ok(q, a):
                        dropped += 1
                        continue
                    rec = {
                        "split": name,
                        "doc_id": it["doc_id"],
                        "source": it["source"],
                        "context": it["context"],
                        "question": q,
                        "answer": a,
                        "answerable": ans_flag,
                    }
                    if "gold_context" in it:
                        rec["gold_context"] = it["gold_context"]
                    valid_rows.append(rec)

            _write_jsonl(out_path, valid_rows, append=True)
            kept += len(valid_rows)
            data_vol.commit()
            print(
                f"[{name}] {min(start + batch_size, len(items))}/{len(items)} "
                f"kept={kept} drop={dropped} tok/s={out_toks/max(1.0, time.time()-t_split):.0f} "
                f"usd=${elapsed_usd():.2f}",
                flush=True,
            )

        stats[name] = {
            "requested": len(items),
            "kept": kept,
            "dropped": dropped,
            "out_tokens": out_toks,
            "sec": round(time.time() - t_split, 1),
            "tok_per_sec": round(out_toks / max(1.0, time.time() - t_split), 1),
        }

    # Generate RL prompts
    rl_items: list[dict] = []
    for i in range(min(n_rl, len(b_docs))):
        d = b_docs[i]
        is_ref = (i % 10) == 9
        tmpl = QA_REF_PROMPT if is_ref else (QA_CONCISE_PROMPT if i % 2 == 0 else QA_DETAILED_PROMPT)
        rl_items.append(
            {
                "doc_id": d["doc_id"],
                "source": d["source"],
                "context": d["text"],
                "answerable": not is_ref,
                "rendered": _format_chat(tok, QA_SYS, tmpl.format(passage=d["text"])),
            }
        )
    run_split("rl_prompts", rl_items, f"{RAW_V2_DIR}/rl_prompts_raw.jsonl", is_instruct=False)

    # Generate instruct rows
    if not stopped_budget:
        inst_items: list[dict] = []
        for i in range(n_instruct):
            d = a_docs[i % len(a_docs)]
            t_name, t_desc = INSTRUCT_TASKS[i % len(INSTRUCT_TASKS)]
            inst_items.append(
                {
                    "task": t_name,
                    "doc_id": d["doc_id"],
                    "source": d["source"],
                    "context": d["text"],
                    "rendered": _format_chat(
                        tok,
                        INSTRUCT_SYS,
                        INSTRUCT_PROMPT.format(task_name=t_name, task_desc=t_desc, passage=d["text"]),
                    ),
                }
            )
        run_split("instruct", inst_items, f"{RAW_V2_DIR}/instruct_raw.jsonl", is_instruct=True)

    # Generate RAFT rows
    if not stopped_budget:
        raft_items: list[dict] = []
        n_a = len(a_docs)
        for i in range(n_raft):
            gold = a_docs[(i * 7) % n_a]
            is_no_gold = (i % 10) == 9
            short_gold = _trim_for_raft(gold["text"], 480)
            dists = [_trim_for_raft(a_docs[(i * 7 + 101 + j * 31) % n_a]["text"], 420) for j in range(3)]
            if is_no_gold:
                extra = _trim_for_raft(a_docs[(i * 7 + 211) % n_a]["text"], 420)
                passages = dists + [extra]
                tmpl = QA_REF_PROMPT
            else:
                passages = [short_gold] + dists
                rng.shuffle(passages)
                tmpl = QA_CONCISE_PROMPT if i % 2 == 0 else QA_DETAILED_PROMPT
            raft_items.append(
                {
                    "doc_id": gold["doc_id"],
                    "source": gold["source"],
                    "context": pc.format_raft_context(passages),
                    "gold_context": short_gold,
                    "answerable": not is_no_gold,
                    "rendered": _format_chat(tok, QA_SYS, tmpl.format(passage=short_gold)),
                }
            )
        run_split("raft", raft_items, f"{RAW_V2_DIR}/raft_raw.jsonl", is_instruct=False)

    # Generate QA rows
    if not stopped_budget:
        qa_items: list[dict] = []
        n_a = len(a_docs)
        for i in range(n_qa):
            d = a_docs[i % n_a]
            is_ref = (i % 10) == 9
            tmpl = QA_REF_PROMPT if is_ref else (QA_CONCISE_PROMPT if i % 2 == 0 else QA_DETAILED_PROMPT)
            qa_items.append(
                {
                    "doc_id": d["doc_id"],
                    "source": d["source"],
                    "context": d["text"],
                    "answerable": not is_ref,
                    "rendered": _format_chat(tok, QA_SYS, tmpl.format(passage=d["text"])),
                }
            )
        run_split("qa", qa_items, f"{RAW_V2_DIR}/qa_raw.jsonl", is_instruct=False)

    summary = {
        "model_id": model_id,
        "load_sec": round(load_sec, 1),
        "total_sec": round(time.time() - t0, 1),
        "est_usd": round(elapsed_usd(), 3),
        "max_usd": max_usd,
        "stopped_budget": stopped_budget,
        "splits": stats,
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_bulk_gen_summary.json", summary)
    data_vol.commit()
    print("BULK GEN SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def build_pools():
    # Build disjoint pools
    res = build_pools_v2_remote.remote()
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_pools_audit.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)


@app.local_entrypoint()
def bulk_gen(max_usd: float = 4.00):
    # Run bulk generation
    res = bulk_gen_v2_remote.remote(max_usd=max_usd)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_bulk_gen_summary.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("Saved analytics/v2_bulk_gen_summary.json")


_CTX_REF_PAT = re.compile(
    r"\b(the\s+passage|this\s+passage|the\s+study|this\s+study|the\s+authors|"
    r"these\s+patients|this\s+cohort|the\s+article|this\s+article|the\s+text|"
    r"provided\s+context|above\s+passage|this\s+report|this\s+trial)\b",
    re.IGNORECASE,
)


@app.function(
    image=vllm_image,
    volumes=GPU_VOLUMES,
    gpu="H100",
    cpu=8.0,
    memory=98_304,
    timeout=60 * 75,
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
)
def topup_qa_and_eval_remote(
    n_qa_topup: int = 36_000,
    batch_size: int = 2_000,
    max_usd: float = 3.20,
    model_id: str = GEN_MODEL_ID,
) -> dict:
    # Generate QA splits
    from vllm import LLM, SamplingParams

    t0 = time.time()
    rate_per_sec = 5.44 / 3600.0
    data_vol.reload()
    hf_vol.reload()

    with open(f"{POOLS_V2_DIR}/A_sft.jsonl", encoding="utf-8") as fh:
        a_docs = [json.loads(line) for line in fh]
    with open(f"{POOLS_V2_DIR}/C_val.jsonl", encoding="utf-8") as fh:
        c_docs = [json.loads(line) for line in fh]
    with open(f"{POOLS_V2_DIR}/D_eval.jsonl", encoding="utf-8") as fh:
        d_docs = [json.loads(line) for line in fh]

    rng = random.Random(2027)
    rng.shuffle(a_docs)

    t_load = time.time()
    llm = LLM(
        model=model_id,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    tok = llm.get_tokenizer()
    load_sec = time.time() - t_load
    print(f"[topup] loaded in {load_sec:.1f}s (est ${(time.time()-t0)*rate_per_sec:.3f})", flush=True)

    params = SamplingParams(temperature=0.55, top_p=0.92, max_tokens=240)
    os.makedirs(RAW_V2_DIR, exist_ok=True)
    stats: dict[str, dict] = {}
    stopped_budget = False

    def elapsed_usd() -> float:
        return (time.time() - t0) * rate_per_sec

    def build_self_qa(docs: list[dict], count: int, start_idx: int, split_name: str) -> list[dict]:
        items: list[dict] = []
        n_docs = len(docs)
        for k in range(count):
            pos = start_idx + k
            d = docs[pos % n_docs]
            pass_num = pos // n_docs
            angle_name, angle_desc = QA_SELF_ANGLES[(k + pass_num) % len(QA_SELF_ANGLES)]
            tmpl = QA_SELF_CONCISE_PROMPT if k % 2 == 0 else QA_SELF_DETAILED_PROMPT
            items.append(
                {
                    "split": split_name,
                    "angle": angle_name,
                    "doc_id": d["doc_id"],
                    "source": d["source"],
                    "context": d["text"],
                    "answerable": True,
                    "require_self_contained": True,
                    "rendered": _format_chat(
                        tok,
                        QA_SYS,
                        tmpl.format(angle_desc=angle_desc, passage=d["text"]),
                    ),
                }
            )
        return items

    def build_raft_split(docs: list[dict], split_name: str, seed: int) -> list[dict]:
        r_local = random.Random(seed)
        items: list[dict] = []
        n_docs = len(docs)
        for i, gold in enumerate(docs):
            is_no_gold = (i % 10) == 9
            short_gold = _trim_for_raft(gold["text"], 480)
            dists = [_trim_for_raft(docs[(i + 17 + j * 29) % n_docs]["text"], 420) for j in range(3)]
            if is_no_gold:
                extra = _trim_for_raft(docs[(i + 113) % n_docs]["text"], 420)
                passages = dists + [extra]
                tmpl = QA_REF_PROMPT
            else:
                passages = [short_gold] + dists
                r_local.shuffle(passages)
                tmpl = QA_CONCISE_PROMPT if i % 2 == 0 else QA_DETAILED_PROMPT
            items.append(
                {
                    "split": split_name,
                    "doc_id": gold["doc_id"],
                    "source": gold["source"],
                    "context": pc.format_raft_context(passages),
                    "gold_context": short_gold,
                    "answerable": not is_no_gold,
                    "require_self_contained": False,
                    "rendered": _format_chat(tok, QA_SYS, tmpl.format(passage=short_gold)),
                }
            )
        return items

    def run_items(name: str, items: list[dict], out_path: str) -> None:
        nonlocal stopped_budget
        if os.path.exists(out_path):
            os.remove(out_path)
        kept = 0
        dropped = 0
        ctx_ref_drops = 0
        out_toks = 0
        t_split = time.time()

        for start in range(0, len(items), batch_size):
            if elapsed_usd() >= max_usd:
                stopped_budget = True
                print(f"[topup] budget cap ${max_usd:.2f} reached in {name} at {start}", flush=True)
                break
            chunk = items[start : start + batch_size]
            outs = llm.generate([it["rendered"] for it in chunk], params)
            valid_rows: list[dict] = []
            for it, out in zip(chunk, outs):
                out_toks += len(out.outputs[0].token_ids)
                obj = _parse_json_obj(out.outputs[0].text)
                if not obj:
                    dropped += 1
                    continue
                q = str(obj.get("question") or "").strip()
                a = str(obj.get("answer") or "").strip()
                ans_flag = bool(it["answerable"])
                if not ans_flag:
                    a = pc.DEFAULT_REFUSAL
                elif pc.is_refusal(a):
                    dropped += 1
                    continue
                if it["require_self_contained"] and _CTX_REF_PAT.search(q):
                    ctx_ref_drops += 1
                    dropped += 1
                    continue
                if not pc.format_ok(q, a):
                    dropped += 1
                    continue
                rec = {
                    "split": name,
                    "doc_id": it["doc_id"],
                    "source": it["source"],
                    "context": it["context"],
                    "question": q,
                    "answer": a,
                    "answerable": ans_flag,
                }
                if "angle" in it:
                    rec["angle"] = it["angle"]
                if "gold_context" in it:
                    rec["gold_context"] = it["gold_context"]
                valid_rows.append(rec)

            _write_jsonl(out_path, valid_rows, append=True)
            kept += len(valid_rows)
            data_vol.commit()
            print(
                f"[{name}] {min(start + batch_size, len(items))}/{len(items)} "
                f"kept={kept} drop={dropped} ctx_drop={ctx_ref_drops} "
                f"tok/s={out_toks/max(1.0, time.time()-t_split):.0f} usd=${elapsed_usd():.2f}",
                flush=True,
            )

        stats[name] = {
            "requested": len(items),
            "kept": kept,
            "dropped": dropped,
            "ctx_ref_drops": ctx_ref_drops,
            "out_tokens": out_toks,
            "sec": round(time.time() - t_split, 1),
            "tok_per_sec": round(out_toks / max(1.0, time.time() - t_split), 1),
        }

    # Build eval splits
    run_items("val_qa", build_self_qa(c_docs, len(c_docs), 0, "val_qa"), f"{RAW_V2_DIR}/val_qa_raw.jsonl")
    if not stopped_budget:
        run_items("val_raft", build_raft_split(c_docs, "val_raft", 2028), f"{RAW_V2_DIR}/val_raft_raw.jsonl")
    if not stopped_budget:
        run_items("eval_qa", build_self_qa(d_docs, len(d_docs), 0, "eval_qa"), f"{RAW_V2_DIR}/eval_qa_raw.jsonl")
    if not stopped_budget:
        run_items("eval_raft", build_raft_split(d_docs, "eval_raft", 2029), f"{RAW_V2_DIR}/eval_raft_raw.jsonl")

    # Generate QA pairs
    if not stopped_budget:
        run_items(
            "qa_topup",
            build_self_qa(a_docs, n_qa_topup, 10_000, "qa_topup"),
            f"{RAW_V2_DIR}/qa_topup_raw.jsonl",
        )

    summary = {
        "model_id": model_id,
        "load_sec": round(load_sec, 1),
        "total_sec": round(time.time() - t0, 1),
        "est_usd_all_in": round(elapsed_usd(), 3),
        "max_usd": max_usd,
        "stopped_budget": stopped_budget,
        "splits": stats,
    }
    _write_json(f"{config.ANALYTICS_DIR}/v2_topup_summary.json", summary)
    data_vol.commit()
    print("TOPUP SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def topup_qa(n_qa_topup: int = 36_000, max_usd: float = 3.20):
    # Launch QA generation
    res = topup_qa_and_eval_remote.remote(n_qa_topup=n_qa_topup, max_usd=max_usd)
    os.makedirs("analytics", exist_ok=True)
    with open("analytics/v2_topup_summary.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("Saved analytics/v2_topup_summary.json")
