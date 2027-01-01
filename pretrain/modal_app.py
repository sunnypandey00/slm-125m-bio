from __future__ import annotations

import os

import modal

import config

app = modal.App(config.PROJECT)

# Base CPU image
_cpu_base = modal.Image.debian_slim(python_version="3.12").pip_install(
    "datasets==3.6.0",
    "huggingface_hub==0.34.4",
    "langdetect==1.0.9",
    "pyarrow==17.0.0",
    "datasketch==1.6.5",
    "numpy==2.1.3",
)
cpu_image = _cpu_base.add_local_python_source("config", "cleaning", "dedup", "train")

# Tokenizer ML image
ml_image = _cpu_base.pip_install(
    "transformers==4.46.3",
    "tokenizers==0.20.3",
).add_local_python_source("config", "cleaning", "dedup", "train")

# GPU training image
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "safetensors==0.4.5",
        "huggingface_hub==0.34.4",
        "numpy==2.1.3",
    )
    .add_local_python_source("config", "cleaning", "dedup", "train")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume}
_SOURCE_BY_NAME = {s.name: s for s in config.DATA_MIX}

# Dedup constants
SHINGLE_K = 5
MINHASH_PERM = 32
MINHASH_THRESHOLD = 0.8
DECONTAM_NGRAM = 13
SIG_DIR = f"{config.DATA_ROOT}/tmp/minhash_sigs"
NEAR_DUPS_PATH = f"{config.DATA_ROOT}/tmp/near_dups.json"
ENCODE_BATCH = 1_000


def _write_json(path: str, payload: dict) -> None:
    # Persist analytics JSON
    import json

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _parquet_urls(hf_id: str, config_name: str, split: str) -> list[str]:
    # Fetch parquet URLs
    import json
    import urllib.request

    api = f"https://datasets-server.huggingface.co/parquet?dataset={hf_id}"
    req = urllib.request.Request(api, headers={"User-Agent": config.PROJECT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    return [
        f["url"]
        for f in data.get("parquet_files", [])
        if f.get("config") == config_name and f.get("split") == split
    ]


def _stream_source(source: config.Source, n: int):
    # Stream sample records
    from datasets import load_dataset

    ds = load_dataset(source.hf_id, source.config_name, split=source.split, streaming=True)
    for i, record in enumerate(ds):
        if i >= n:
            break
        yield record


@app.function(image=cpu_image, volumes=VOLUMES, timeout=60 * 15)
def smoke_test(n_per_source: int = 10) -> dict:
    # Run cleaning smoke
    from cleaning import clean_document

    summary: dict[str, dict] = {}
    for source in config.DATA_MIX:
        kept = 0
        reasons: dict[str, int] = {}
        print(f"\n=== {source.name} ({source.hf_id} / {source.config_name} / {source.split}) ===")
        for i, record in enumerate(_stream_source(source, n_per_source)):
            text = record.get(source.text_field) or ""
            if not isinstance(text, str):
                text = str(text)
            r = clean_document(text)
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
            kept += int(r.kept)
            excerpt = (r.text[:180] if r.kept else text[:120]).replace("\n", " / ")
            print(f"  [{i}] raw={r.raw_chars:>6} clean={r.clean_chars:>6} bp={r.boilerplate_lines} -> {r.reason}: {excerpt}")
        summary[source.name] = {"streamed": n_per_source, "kept": kept, "reasons": reasons}
    _write_json(f"{config.ANALYTICS_DIR}/phase0_smoke.json", summary)
    volume.commit()
    return summary


@app.function(image=cpu_image, volumes=VOLUMES, timeout=60 * 20)
def measure_sources(n_per_source: int = 1000) -> dict:
    # Measure dataset yields
    import json
    import urllib.request

    from cleaning import clean_document

    out: dict[str, dict] = {}
    for source in config.DATA_MIX:
        total_rows = 0
        try:
            info_url = f"https://datasets-server.huggingface.co/info?dataset={source.hf_id}"
            req = urllib.request.Request(info_url, headers={"User-Agent": config.PROJECT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                info = json.load(resp).get("dataset_info", {})
            cfg_key = source.config_name or "default"
            total_rows = info.get(cfg_key, {}).get("splits", {}).get(source.split, {}).get("num_examples", 0)
        except Exception:
            total_rows = 0

        clean_chars = raw_chars = kept = 0
        reasons: dict[str, int] = {}
        for record in _stream_source(source, n_per_source):
            text = record.get(source.text_field) or ""
            if not isinstance(text, str):
                text = str(text)
            r = clean_document(text)
            raw_chars += r.raw_chars
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
            if r.kept:
                kept += 1
                clean_chars += r.clean_chars

        avg_clean = clean_chars / n_per_source if n_per_source else 0
        est_tokens = int(total_rows * avg_clean / config.CHARS_PER_TOKEN) if total_rows else 0
        out[source.name] = {
            "hf_id": source.hf_id,
            "config": source.config_name,
            "split": source.split,
            "total_rows": total_rows,
            "sampled": n_per_source,
            "kept": kept,
            "keep_rate": round(kept / max(1, n_per_source), 4),
            "avg_raw_chars": round(raw_chars / max(1, n_per_source), 1),
            "avg_clean_chars": round(avg_clean, 1),
            "est_clean_tokens": est_tokens,
            "target_budget": source.token_budget,
            "reasons": reasons,
        }
        print(
            f"{source.name:<18} rows={total_rows:>10,} keep={kept/n_per_source:.1%} "
            f"avg_clean={avg_clean:>7.0f} ch est={est_tokens/1e9:.2f}B budget={source.token_budget/1e6:.0f}M"
        )

    _write_json(f"{config.ANALYTICS_DIR}/phase0_measure.json", out)
    volume.commit()
    return out


@app.function(image=cpu_image, volumes=VOLUMES, timeout=60 * 60)
def clean_shard(source_name: str, url: str, shard_index: int, token_cap: int) -> dict:
    # Clean single shard
    import time

    from datasets import load_dataset

    from cleaning import clean_document

    t0 = time.time()
    source = _SOURCE_BY_NAME[source_name]
    out_dir = f"{config.CLEAN_DIR}/{source_name}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/shard-{shard_index:03d}.txt"
    ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
    streamed = kept = clean_chars = raw_chars = bp_total = 0
    reasons: dict[str, int] = {}

    with open(out_path, "w", encoding="utf-8") as fh:
        for record in ds:
            streamed += 1
            text = record.get(source.text_field) or ""
            if not isinstance(text, str):
                text = str(text)
            r = clean_document(text)
            raw_chars += r.raw_chars
            bp_total += r.boilerplate_lines
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
            if r.kept:
                fh.write(r.text.replace("\n", " ").strip() + "\n")
                kept += 1
                clean_chars += r.clean_chars
                if clean_chars / config.CHARS_PER_TOKEN >= token_cap:
                    break

    volume.commit()
    est_tokens = int(clean_chars / config.CHARS_PER_TOKEN)
    elapsed = round(time.time() - t0, 1)
    print(f"[{source_name} shard {shard_index:03d}] streamed={streamed} kept={kept} est={est_tokens/1e6:.1f}M bp={bp_total} t={elapsed}s")
    return {
        "source": source_name,
        "shard": shard_index,
        "streamed": streamed,
        "kept": kept,
        "raw_chars": raw_chars,
        "clean_chars": clean_chars,
        "boilerplate_lines": bp_total,
        "est_tokens": est_tokens,
        "reasons": reasons,
        "elapsed_sec": elapsed,
    }


@app.function(image=cpu_image, volumes=VOLUMES)
def save_phase1_report(results: list[dict]) -> dict:
    # Aggregate cleaning metrics
    report: dict[str, dict] = {}
    for r in results:
        agg = report.setdefault(
            r["source"],
            {
                "shards": 0,
                "streamed": 0,
                "kept": 0,
                "raw_chars": 0,
                "clean_chars": 0,
                "boilerplate_lines": 0,
                "est_tokens": 0,
                "reasons": {},
                "elapsed_sec": 0.0,
            },
        )
        agg["shards"] += 1
        for k in ("streamed", "kept", "raw_chars", "clean_chars", "boilerplate_lines", "est_tokens"):
            agg[k] += r[k]
        agg["elapsed_sec"] = round(agg["elapsed_sec"] + r["elapsed_sec"], 1)
        for rk, rv in r["reasons"].items():
            agg["reasons"][rk] = agg["reasons"].get(rk, 0) + rv

    total_tokens = sum(v["est_tokens"] for v in report.values())
    payload = {"sources": report, "total_est_tokens": total_tokens}
    _write_json(f"{config.ANALYTICS_DIR}/phase1_clean.json", payload)
    volume.commit()
    print(f"PHASE 1 TOTAL est_clean_tokens={total_tokens/1e9:.2f}B")
    return payload


@app.local_entrypoint()
def clean(only: str = ""):
    # Dispatch parallel cleaners
    sources = [s for s in config.DATA_MIX if not only or s.name == only]
    work = []
    for s in sources:
        urls = _parquet_urls(s.hf_id, s.config_name or "default", s.split)
        if s.fineweb_shards is not None:
            urls = urls[: s.fineweb_shards]
        per_shard_cap = s.token_budget // max(1, len(urls))
        for i, url in enumerate(urls):
            work.append((s.name, url, i, per_shard_cap))
        print(f"{s.name:<18} {len(urls)} shard(s), cap ~{per_shard_cap/1e6:.0f}M/shard")
    print(f"Launching {len(work)} clean workers...")
    results = list(clean_shard.starmap(work))
    save_phase1_report.remote(results)


def _build_contamination_ngrams() -> set[int]:
    # Build eval ngrams
    from datasets import load_dataset

    from dedup import word_ngrams, words

    grams: set[int] = set()
    for hf_id, cfg_name, split in config.EVAL_HOLDOUT:
        try:
            urls = _parquet_urls(hf_id, cfg_name, split)
            ds = load_dataset("parquet", data_files=urls, split="train", streaming=True)
            for rec in ds:
                parts = []
                for v in rec.values():
                    if isinstance(v, str):
                        parts.append(v)
                    elif isinstance(v, dict):
                        parts.extend(str(x) for x in v.values() if isinstance(x, (str, list)))
                grams |= word_ngrams(words(" ".join(parts)), DECONTAM_NGRAM)
        except Exception as exc:
            print(f"[decontam] skip {hf_id}/{cfg_name}/{split}: {exc}")
    print(f"[decontam] loaded {len(grams):,} eval {DECONTAM_NGRAM}-grams")
    return grams


@app.function(image=cpu_image, volumes=VOLUMES, timeout=60 * 30, cpu=4.0, memory=4_096)
def minhash_shard(source_name: str, shard_basename: str) -> dict:
    # Compute MinHash signatures
    import numpy as np
    from datasketch import MinHash

    from dedup import shingles, words

    path = f"{config.CLEAN_DIR}/{source_name}/{shard_basename}"
    if not os.path.exists(path):
        return {"source": source_name, "shard": shard_basename, "n": 0}
    sigs, idxs = [], []
    with open(path, encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.rstrip("\n")
            if not line:
                continue
            m = MinHash(num_perm=MINHASH_PERM)
            sh = list(shingles(words(line), SHINGLE_K))
            if sh:
                m.update_batch(sh)
            sigs.append(m.hashvalues.astype(np.uint64))
            idxs.append(idx)
    if not sigs:
        return {"source": source_name, "shard": shard_basename, "n": 0}
    os.makedirs(SIG_DIR, exist_ok=True)
    save_name = f"{source_name}__{shard_basename}.npz"
    np.savez(f"{SIG_DIR}/{save_name}", sigs=np.vstack(sigs), idxs=np.asarray(idxs, dtype=np.int64))
    volume.commit()
    print(f"[minhash {source_name}/{shard_basename}] {len(idxs):,} docs")
    return {"source": source_name, "shard": shard_basename, "n": len(idxs)}


@app.function(image=cpu_image, volumes=VOLUMES, timeout=60 * 15, cpu=4.0, memory=8_192)
def build_near_dups() -> dict:
    # Run banded LSH
    import glob
    import json
    import time

    import numpy as np

    t0 = time.time()
    keys: list[str] = []
    doc_idxs: list[np.ndarray] = []
    sig_blocks: list[np.ndarray] = []
    offsets: list[tuple[str, int, int]] = []
    cursor = 0

    for npz_path in sorted(glob.glob(f"{SIG_DIR}/*.npz")):
        key = os.path.basename(npz_path)[: -len(".npz")]
        data = np.load(npz_path)
        s = data["sigs"]
        ix = data["idxs"]
        n = len(ix)
        keys.append(key)
        sig_blocks.append(s)
        doc_idxs.append(ix)
        offsets.append((key, cursor, cursor + n))
        cursor += n

    all_sigs = np.vstack(sig_blocks)
    all_idxs = np.concatenate(doc_idxs)
    total_n = len(all_idxs)
    is_dup = np.zeros(total_n, dtype=bool)
    min_matches = int(np.ceil(MINHASH_THRESHOLD * MINHASH_PERM))

    # Four eight-row bands
    num_bands = 4
    rows_per_band = MINHASH_PERM // num_bands
    for b in range(num_bands):
        start_col = b * rows_per_band
        end_col = start_col + rows_per_band
        band = np.ascontiguousarray(all_sigs[:, start_col:end_col])
        buckets: dict[bytes, int] = {}
        for i in range(total_n):
            if is_dup[i]:
                continue
            digest = band[i].tobytes()
            rep = buckets.get(digest)
            if rep is None:
                buckets[digest] = i
            elif int(np.count_nonzero(all_sigs[i] == all_sigs[rep])) >= min_matches:
                is_dup[i] = True
        buckets.clear()

    near: dict[str, list[int]] = {}
    for key, lo, hi in offsets:
        dups = all_idxs[lo:hi][is_dup[lo:hi]]
        if len(dups) > 0:
            near[key] = [int(x) for x in dups]

    os.makedirs(os.path.dirname(NEAR_DUPS_PATH), exist_ok=True)
    with open(NEAR_DUPS_PATH, "w", encoding="utf-8") as fh:
        json.dump(near, fh)
    volume.commit()
    total_dups = int(np.count_nonzero(is_dup))
    print(
        f"[lsh] indexed={total_n:,} near_dups={total_dups:,} "
        f"kept={total_n - total_dups:,} t={time.time()-t0:.1f}s"
    )
    return {"indexed": total_n, "near_dups": total_dups}


@app.function(image=cpu_image, volumes=VOLUMES, timeout=60 * 40, cpu=4.0, memory=8_192)
def write_corpus_shard(source_name: str, shard_basename: str) -> dict:
    # Deduplicate and decontaminate
    import json

    from dedup import exact_hash, word_ngrams, words

    source = _SOURCE_BY_NAME[source_name]
    in_path = f"{config.CLEAN_DIR}/{source_name}/{shard_basename}"
    if not os.path.exists(in_path):
        return {"source": source_name, "shard": shard_basename, "kept": 0, "est_tokens": 0, "reasons": {}, "eval_ngrams": 0}

    near: set[int] = set()
    if source.near_dedup and os.path.exists(NEAR_DUPS_PATH):
        with open(NEAR_DUPS_PATH, encoding="utf-8") as fh:
            near = set(json.load(fh).get(f"{source_name}__{shard_basename}", []))

    contam = _build_contamination_ngrams() if source.decontam else None
    out_dir = f"{config.CORPUS_DIR}/{source_name}"
    os.makedirs(out_dir, exist_ok=True)
    seen: set[str] = set()
    kept = clean_chars = 0
    reasons = {"near_dup": 0, "exact_dup": 0, "contaminated": 0, "kept": 0}

    with open(in_path, encoding="utf-8") as fin, open(f"{out_dir}/{shard_basename}", "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            text = line.rstrip("\n")
            if not text:
                continue
            if idx in near:
                reasons["near_dup"] += 1
                continue
            h = exact_hash(text)
            if h in seen:
                reasons["exact_dup"] += 1
                continue
            if contam and (word_ngrams(words(text), DECONTAM_NGRAM) & contam):
                reasons["contaminated"] += 1
                continue
            seen.add(h)
            fout.write(text + "\n")
            kept += 1
            clean_chars += len(text)
            reasons["kept"] += 1

    volume.commit()
    print(f"[corpus {source_name}/{shard_basename}] kept={kept} drops={reasons}")
    return {
        "source": source_name,
        "shard": shard_basename,
        "kept": kept,
        "clean_chars": clean_chars,
        "est_tokens": int(clean_chars / config.CHARS_PER_TOKEN),
        "reasons": reasons,
        "eval_ngrams": len(contam) if contam else 0,
    }


@app.function(image=cpu_image, volumes=VOLUMES)
def list_clean_shards() -> list[tuple[str, str]]:
    # List cleaned shards
    import glob

    pairs: list[tuple[str, str]] = []
    for s in config.DATA_MIX:
        for p in sorted(glob.glob(f"{config.CLEAN_DIR}/{s.name}/shard-*.txt")):
            pairs.append((s.name, os.path.basename(p)))
    return pairs


@app.function(image=cpu_image, volumes=VOLUMES)
def save_phase2_report(results: list[dict], lsh_stats: dict) -> dict:
    # Aggregate dedup metrics
    report: dict[str, dict] = {}
    eval_ngrams = 0
    for r in results:
        eval_ngrams = max(eval_ngrams, r.get("eval_ngrams", 0))
        agg = report.setdefault(
            r["source"],
            {
                "kept": 0,
                "clean_chars": 0,
                "est_tokens": 0,
                "reasons": {"near_dup": 0, "exact_dup": 0, "contaminated": 0, "kept": 0},
            },
        )
        agg["kept"] += r["kept"]
        agg["clean_chars"] += r.get("clean_chars", 0)
        agg["est_tokens"] += r["est_tokens"]
        for k, v in r["reasons"].items():
            agg["reasons"][k] = agg["reasons"].get(k, 0) + v

    payload = {
        "sources": report,
        "total_est_tokens": sum(v["est_tokens"] for v in report.values()),
        "lsh": lsh_stats,
        "eval_holdout": [list(x) for x in config.EVAL_HOLDOUT],
        "decontam_ngram": DECONTAM_NGRAM,
        "eval_ngrams_loaded": eval_ngrams,
    }
    _write_json(f"{config.ANALYTICS_DIR}/phase2_dedup.json", payload)
    volume.commit()
    print(f"PHASE 2 TOTAL est_tokens={payload['total_est_tokens']/1e9:.2f}B eval_ngrams={eval_ngrams:,}")
    return payload


@app.local_entrypoint()
def dedup(compute_sigs: bool = True):
    # Run dedup pipeline
    all_shards = list_clean_shards.remote()
    if compute_sigs:
        near_work = [(s, b) for s, b in all_shards if _SOURCE_BY_NAME[s].near_dedup]
        print(f"1/3 MinHash signatures for {len(near_work)} shard(s)...")
        list(minhash_shard.starmap(near_work))
    print("2/3 building cross-source MinHash-LSH index...")
    lsh_stats = build_near_dups.remote()
    print(f"3/3 writing decontaminated corpus ({len(all_shards)} shards)...")
    results = list(write_corpus_shard.starmap(all_shards))
    save_phase2_report.remote(results, lsh_stats)


def _corpus_line_iter():
    # Iterate corpus lines
    import glob

    for path in sorted(glob.glob(f"{config.CORPUS_DIR}/*/*.txt")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line:
                    yield line


@app.function(image=ml_image, volumes=VOLUMES, timeout=60 * 45, cpu=8.0, memory=16_384)
def train_tokenizer() -> dict:
    # Train byte-level BPE
    import time

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    t0 = time.time()
    specials = list(config.SPECIAL_TOKENS.values()) + list(config.EXTRA_CHAT_TOKENS)
    tok = Tokenizer(models.BPE(unk_token=config.SPECIAL_TOKENS["unk_token"]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=config.MODEL.vocab_size,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(_corpus_line_iter(), trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=config.SPECIAL_TOKENS["bos_token"],
        eos_token=config.SPECIAL_TOKENS["eos_token"],
        pad_token=config.SPECIAL_TOKENS["pad_token"],
        unk_token=config.SPECIAL_TOKENS["unk_token"],
        additional_special_tokens=list(config.EXTRA_CHAT_TOKENS),
    )
    os.makedirs(config.TOKENIZER_DIR, exist_ok=True)
    fast.save_pretrained(config.TOKENIZER_DIR)

    # Benchmark compression efficiency
    probes = [
        "Intravenous ceftriaxone 2 g once daily is recommended for bacterial meningitis.",
        "Randomized double-blind placebo-controlled trial showed HbA1c reduction of 1.4% (p < 0.001).",
        "Histopathology demonstrated adenocarcinoma with lymphovascular invasion and positive margins.",
        "The patient presented with acute dyspnea, elevated troponin I, and bilateral pleural effusions.",
    ]
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    bench = []
    for s in probes:
        my_ids = fast.encode(s, add_special_tokens=False)
        g2_ids = gpt2_tok.encode(s, add_special_tokens=False)
        roundtrip = fast.decode(my_ids).strip() == s
        bench.append(
            {
                "text": s,
                "chars": len(s),
                "bio_tokens": len(my_ids),
                "bio_chars_per_tok": round(len(s) / len(my_ids), 2),
                "gpt2_tokens": len(g2_ids),
                "gpt2_chars_per_tok": round(len(s) / len(g2_ids), 2),
                "roundtrip_exact": roundtrip,
            }
        )

    payload = {
        "vocab_size": fast.vocab_size,
        "special_tokens": specials,
        "elapsed_sec": round(time.time() - t0, 1),
        "benchmarks": bench,
        "avg_bio_cpt": round(sum(b["bio_chars_per_tok"] for b in bench) / len(bench), 2),
        "avg_gpt2_cpt": round(sum(b["gpt2_chars_per_tok"] for b in bench) / len(bench), 2),
    }
    _write_json(f"{config.ANALYTICS_DIR}/phase3_tokenizer.json", payload)
    volume.commit()
    print(f"[tokenizer] vocab={fast.vocab_size} bio_cpt={payload['avg_bio_cpt']} gpt2_cpt={payload['avg_gpt2_cpt']}")
    return payload


@app.local_entrypoint()
def tokenizer():
    train_tokenizer.remote()


@app.function(image=ml_image, volumes=VOLUMES, timeout=60 * 45, cpu=8.0, memory=16_384)
def tokenize_shard(source_name: str, shard_index: int, num_shards: int) -> dict:
    # Tokenize and pack
    import glob

    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    eos_id = tok.convert_tokens_to_ids(config.SPECIAL_TOKENS["eos_token"])
    seq_len = config.SEQ_LEN
    os.makedirs(config.TRAIN_TOKENS_DIR, exist_ok=True)
    os.makedirs(config.VAL_TOKENS_DIR, exist_ok=True)
    train_path = f"{config.TRAIN_TOKENS_DIR}/{source_name}-{shard_index:03d}.bin"
    val_path = f"{config.VAL_TOKENS_DIR}/{source_name}-{shard_index:03d}.bin"
    buf: list[int] = []
    win_count = n_train = n_val = docs = 0
    corpus_files = sorted(glob.glob(f"{config.CORPUS_DIR}/{source_name}/*.txt"))

    def _doc_iter():
        for path in corpus_files:
            with open(path, encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if idx % num_shards == shard_index:
                        line = line.rstrip("\n")
                        if line:
                            yield line

    with open(train_path, "wb") as ftr, open(val_path, "wb") as fva:
        batch: list[str] = []

        def _flush():
            nonlocal win_count, n_train, n_val
            if not batch:
                return
            for ids in tok(batch, add_special_tokens=False)["input_ids"]:
                buf.extend(ids)
                buf.append(eos_id)
            while len(buf) >= seq_len:
                window = np.asarray(buf[:seq_len], dtype=np.uint16)
                del buf[:seq_len]
                if win_count % config.VAL_EVERY_N_WINDOWS == 0:
                    window.tofile(fva)
                    n_val += 1
                else:
                    window.tofile(ftr)
                    n_train += 1
                win_count += 1

        for doc in _doc_iter():
            docs += 1
            batch.append(doc)
            if len(batch) >= ENCODE_BATCH:
                _flush()
                batch = []
        _flush()

    volume.commit()
    print(f"[{source_name} {shard_index:03d}] docs={docs} train_win={n_train} val_win={n_val}")
    return {
        "source": source_name,
        "shard": shard_index,
        "docs": docs,
        "train_windows": n_train,
        "val_windows": n_val,
        "train_tokens": n_train * seq_len,
        "val_tokens": n_val * seq_len,
    }


@app.function(image=ml_image, volumes=VOLUMES)
def write_token_index(results: list[dict]) -> dict:
    # Write token index
    shards = [r for r in results if r]
    by_source: dict[str, dict] = {}
    for r in shards:
        agg = by_source.setdefault(r["source"], {"docs": 0, "train_tokens": 0, "val_tokens": 0})
        agg["docs"] += r.get("docs", 0)
        agg["train_tokens"] += r["train_tokens"]
        agg["val_tokens"] += r["val_tokens"]

    total_train = sum(r["train_tokens"] for r in shards)
    total_val = sum(r["val_tokens"] for r in shards)
    for src, agg in by_source.items():
        agg["share_pct"] = round(100.0 * agg["train_tokens"] / max(1, total_train), 2)

    total = {
        "seq_len": config.SEQ_LEN,
        "dtype": config.TOKENS_DTYPE,
        "train_windows": sum(r["train_windows"] for r in shards),
        "val_windows": sum(r["val_windows"] for r in shards),
        "train_tokens": total_train,
        "val_tokens": total_val,
        "by_source": by_source,
        "shards": shards,
    }
    _write_json(f"{config.TOKENS_DIR}/index.json", total)
    _write_json(f"{config.ANALYTICS_DIR}/phase4_tokenize.json", total)
    volume.commit()
    print(f"index: train={total_train/1e9:.2f}B val={total_val/1e6:.1f}M mix={by_source}")
    return total


@app.function(image=ml_image, volumes=VOLUMES, timeout=60 * 10)
def audit_tokens() -> dict:
    # Audit token shards
    import glob

    seq_len = config.SEQ_LEN
    bytes_per_win = seq_len * 2
    by_source: dict[str, dict] = {}
    shards: list[dict] = []
    for p in sorted(glob.glob(f"{config.TRAIN_TOKENS_DIR}/*.bin")):
        base = os.path.basename(p)
        stem = base[: -len(".bin")]
        src, idx_s = stem.rsplit("-", 1)
        val_p = f"{config.VAL_TOKENS_DIR}/{base}"
        tr_bytes = os.path.getsize(p)
        va_bytes = os.path.getsize(val_p) if os.path.exists(val_p) else 0
        tr_win = tr_bytes // bytes_per_win
        va_win = va_bytes // bytes_per_win
        shards.append(
            {
                "source": src,
                "shard": int(idx_s),
                "train_windows": tr_win,
                "val_windows": va_win,
                "train_tokens": tr_win * seq_len,
                "val_tokens": va_win * seq_len,
                "tr_bytes_rem": tr_bytes % bytes_per_win,
                "va_bytes_rem": va_bytes % bytes_per_win,
            }
        )
        agg = by_source.setdefault(src, {"train_tokens": 0, "val_tokens": 0, "shards": 0})
        agg["train_tokens"] += tr_win * seq_len
        agg["val_tokens"] += va_win * seq_len
        agg["shards"] += 1

    total_train = sum(s["train_tokens"] for s in shards)
    total_val = sum(s["val_tokens"] for s in shards)
    for src, agg in by_source.items():
        agg["share_pct"] = round(100.0 * agg["train_tokens"] / max(1, total_train), 2)

    out = {
        "seq_len": seq_len,
        "dtype": config.TOKENS_DTYPE,
        "train_windows": sum(s["train_windows"] for s in shards),
        "val_windows": sum(s["val_windows"] for s in shards),
        "train_tokens": total_train,
        "val_tokens": total_val,
        "by_source": by_source,
        "shards": shards,
    }
    for s in shards:
        print(
            f"  {s['source']:<18} #{s['shard']:03d} "
            f"tr_win={s['train_windows']:>7,} va_win={s['val_windows']:>5,} "
            f"rem=({s['tr_bytes_rem']},{s['va_bytes_rem']})"
        )
    print(f"TOTAL train={total_train/1e9:.3f}B val={total_val/1e6:.2f}M")
    return out


@app.local_entrypoint()
def audit():
    # Run shard audit
    audit_tokens.remote()


@app.local_entrypoint()
def retok_shard(source_name: str, shard_index: int, num_shards: int):
    # Retokenize single shard
    r = tokenize_shard.remote(source_name, shard_index, num_shards)
    print("DONE:", r)


@app.local_entrypoint()
def finalize_tokens():
    # Save token index
    data = audit_tokens.remote()
    write_token_index.remote(data["shards"])


@app.local_entrypoint()
def tokenize():
    # Dispatch parallel tokenizers
    shard_plan = {
        "pubmed-articles": 4,
        "pubmed-abstracts": 6,
        "med-textbooks": 2,
        "fineweb-edu": 4,
    }
    work = [(name, i, n) for name, n in shard_plan.items() for i in range(n)]
    print(f"Launching {len(work)} tokenize workers...")
    results = list(tokenize_shard.starmap(work))
    write_token_index.remote(results)


def _run_pretrain(
    world_size: int,
    epochs: int,
    resume: bool,
    smoke: bool,
    max_usd: float,
    total_epochs: int | None,
    max_steps: int | None,
) -> None:
    # Spawn DDP workers
    import torch.multiprocessing as mp

    import train

    args = {
        "epochs": epochs,
        "resume": resume,
        "smoke": smoke,
        "max_usd": max_usd,
        "total_epochs": total_epochs,
        "max_steps": max_steps,
        "gpu_name": config.PRETRAIN_GPU,
    }
    if world_size == 1:
        train.worker(0, 1, args)
    else:
        mp.spawn(train.worker, args=(world_size, args), nprocs=world_size, join=True)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu=f"{config.PRETRAIN_GPU}:1",
    volumes=VOLUMES,
    timeout=60 * 30,
)
def pretrain_smoke(max_steps: int = 20, max_usd: float = 2.0) -> None:
    # Run smoke pretrain
    _run_pretrain(1, 1, False, True, max_usd, 1, max_steps)


@app.function(
    image=gpu_image,
    gpu=f"{config.PRETRAIN_GPU}:{config.PRETRAIN_GPU_COUNT}",
    volumes=VOLUMES,
    timeout=60 * 60 * 4,
)
def pretrain_full(
    epochs: int = config.PRETRAIN_EPOCHS,
    resume: bool = False,
    max_usd: float = config.BUDGET_CAP_USD,
    total_epochs: int | None = None,
) -> None:
    # Run full pretrain
    _run_pretrain(config.PRETRAIN_GPU_COUNT, epochs, resume, False, max_usd, total_epochs, None)


@app.local_entrypoint()
def smoke_pretrain(max_steps: int = 20, max_usd: float = 2.0):
    pretrain_smoke.remote(max_steps=max_steps, max_usd=max_usd)


@app.local_entrypoint()
def pretrain(
    epochs: int = config.PRETRAIN_EPOCHS,
    resume: bool = False,
    max_usd: float = config.BUDGET_CAP_USD,
    total_epochs: int = 0,
):
    te = total_epochs if total_epochs > 0 else None
    pretrain_full.remote(epochs=epochs, resume=resume, max_usd=max_usd, total_epochs=te)


@app.function(
    image=cpu_image,
    volumes=VOLUMES,
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
    timeout=60 * 20,
)
def push_to_hf(repo_id: str = config.HF_REPO) -> str:
    # Upload model weights
    from huggingface_hub import HfApi

    token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Missing HUGGINGFACE_TOKEN secret")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=config.BASE_CKPT_DIR,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload slm-125m-bio-base pretrained checkpoint",
    )
    print(f"Uploaded {config.BASE_CKPT_DIR} -> https://huggingface.co/{repo_id}")
    return f"https://huggingface.co/{repo_id}"


@app.local_entrypoint()
def hf_push(repo_id: str = config.HF_REPO):
    push_to_hf.remote(repo_id=repo_id)


@app.function(image=cpu_image, volumes=VOLUMES)
def read_analytics_bundle() -> dict[str, str]:
    # Collect analytics files
    import glob

    bundle: dict[str, str] = {}
    for p in sorted(glob.glob(f"{config.ANALYTICS_DIR}/*")):
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                bundle[os.path.basename(p)] = fh.read()
    return bundle


@app.local_entrypoint()
def sync_analytics(out_dir: str = "analytics"):
    # Sync telemetry locally
    os.makedirs(out_dir, exist_ok=True)
    bundle = read_analytics_bundle.remote()
    for name, content in bundle.items():
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"synced {out_dir}/{name} ({len(content)} bytes)")


@app.local_entrypoint()
def main(n_per_source: int = 10):
    smoke_test.remote(n_per_source)


@app.local_entrypoint()
def measure(n_per_source: int = 1000):
    measure_sources.remote(n_per_source)
