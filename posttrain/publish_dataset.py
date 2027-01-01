from __future__ import annotations

import json
import os
import tempfile

import modal

import config

APP_NAME = "slm-125m-bio-publish-dataset"
app = modal.App(APP_NAME)

ds_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==0.34.4", "pyarrow==19.0.0")
    .add_local_python_source("config")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=False)
REPO_ID = "Sunny8804/slm-125m-bio-posttrain"
CUR_DIR = f"{config.DATA_ROOT}/post_v2/curated"
RL_DIR = f"{config.DATA_ROOT}/post_v2/rl"

DATASET_CARD = """---
language:
- en
license: apache-2.0
task_categories:
- question-answering
- text-generation
tags:
- biomedical
- medical
- instruction-tuning
- sft
- dpo
- rlhf
- raft
- rag
configs:
- config_name: instruct
  default: true
  data_files:
  - split: train
    path: data/instruct/train.parquet
  - split: validation
    path: data/instruct/validation.parquet
- config_name: sft
  data_files:
  - split: train
    path: data/sft/train.parquet
  - split: validation
    path: data/sft/validation.parquet
- config_name: raft
  data_files:
  - split: train
    path: data/raft/train.parquet
  - split: validation
    path: data/raft/validation.parquet
- config_name: rl_preferences
  data_files:
  - split: train
    path: data/rl_preferences/train.parquet
  - split: validation
    path: data/rl_preferences/validation.parquet
- config_name: eval_raft
  data_files:
  - split: test
    path: data/eval_raft/test.parquet
- config_name: eval_qa
  data_files:
  - split: disjoint
    path: data/eval_qa/disjoint.parquet
  - split: shared
    path: data/eval_qa/shared.parquet
---

# slm-125m-bio-posttrain

Curated, zero-leakage biomedical post-training and evaluation dataset (**54,229 rows**) used to train and evaluate the [`SLM-125M-Bio`](https://huggingface.co/Sunny8804) model family (`Base`, `SFT`, `DPO`, `GRPO`, `RLAIF + PPO`, `RAFT`).

> **Research & Engineering Showcase — Not Medical Advice.**

## Subsets & Counts

| Subset | Splits | Rows | Description |
|---|---|---:|---|
| `instruct` | `train` / `validation` | `9,432` / `392` | 6 balanced format tasks (`summarize`, `paraphrase`, `compare`, `extract_json`, `extract_bullets`, `order_steps`) |
| `sft` | `train` / `validation` | `20,000` / `514` | Dual-mode biomedical QA (`18,000` closed-book + `2,000` grounded across `13,048` unique docs) |
| `raft` | `train` / `validation` | `19,442` / `535` | Multi-document RAG (`1` golden + `3` hard distractors, exact `10.0%` no-golden abstention) |
| `rl_preferences` | `train` / `validation` | `2,220` / `116` | On-policy SFT rollouts ranked by `google/medgemma-2-26B-A4B-it` with `(A,B)/(B,A)` swap verification (`94.5%` agreement) |
| `eval_raft` | `test` | `547` | Strictly disjoint 4-passage distractor retrieval benchmark (`0` doc overlap) |
| `eval_qa` | `disjoint` / `shared` | `531` / `500` | Closed-book biomedical QA benchmarks (doc-disjoint and QA-pair-disjoint) |

## Hygiene Guarantees
- **Zero train/eval/RL document overlap** (`doc_overlap = 0`).
- **13-gram benchmark decontamination** against `637,381` `PubMedQA` and `MedMCQA` n-grams.
- **Zero sequence truncation** over the `1,024`-token context window.
- **Source corpora:** `common-pile/pubmed_filtered` (50%), `MedRAG/pubmed` (35%), `MedRAG/textbooks` (15%); `fineweb-edu` excluded from all post-training splits.

## Usage

```python
from datasets import load_dataset

ds_raft = load_dataset("Sunny8804/slm-125m-bio-posttrain", "raft")
ds_prefs = load_dataset("Sunny8804/slm-125m-bio-posttrain", "rl_preferences")
```

## License & Attribution
Copyright 2027 Sunny Pandey. Released under the Apache 2.0 License.
Synthetic QA/instruction/RAFT pairs generated with Apache 2.0 `Qwen3-30B-A3B`; on-policy preference rankings verified with `google/medgemma-2-26B-A4B-it`.
"""


def _load_jsonl(path: str) -> list[dict]:
    # Read JSONL rows
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _normalize_rows(rows: list[dict], cols: list[str]) -> dict[str, list]:
    # Align uniform schema
    out: dict[str, list] = {c: [] for c in cols}
    for r in rows:
        for c in cols:
            v = r.get(c)
            if isinstance(v, (dict, list)):
                v = json.dumps(v, ensure_ascii=False)
            out[c].append(v)
    return out


@app.function(
    image=ds_image,
    volumes={config.DATA_ROOT: volume},
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
    timeout=60 * 10,
)
def publish_dataset_remote() -> dict:
    # Build and upload
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    volume.reload()
    token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", exist_ok=True)

    subsets = [
        ("instruct", "train", f"{CUR_DIR}/instruct_train.jsonl"),
        ("instruct", "validation", f"{CUR_DIR}/instruct_val.jsonl"),
        ("sft", "train", f"{CUR_DIR}/sft_train.jsonl"),
        ("sft", "validation", f"{CUR_DIR}/val_qa.jsonl"),
        ("raft", "train", f"{CUR_DIR}/raft_train.jsonl"),
        ("raft", "validation", f"{CUR_DIR}/val_raft.jsonl"),
        ("rl_preferences", "train", f"{RL_DIR}/prefs_train.jsonl"),
        ("rl_preferences", "validation", f"{RL_DIR}/prefs_val.jsonl"),
        ("eval_raft", "test", f"{CUR_DIR}/eval_raft_disjoint.jsonl"),
        ("eval_qa", "disjoint", f"{CUR_DIR}/eval_qa_disjoint.jsonl"),
        ("eval_qa", "shared", f"{CUR_DIR}/eval_qa_shared.jsonl"),
    ]

    # Collect per-subset union
    loaded: dict[tuple[str, str], list[dict]] = {}
    subset_cols: dict[str, set[str]] = {}
    for sub, split, path in subsets:
        rows = _load_jsonl(path)
        loaded[(sub, split)] = rows
        cols = subset_cols.setdefault(sub, set())
        for r in rows:
            cols.update(r.keys())

    counts: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as stage_dir:
        for (sub, split), rows in loaded.items():
            cols = sorted(subset_cols[sub])
            norm = _normalize_rows(rows, cols)
            tbl = pa.table(norm)
            out_dir = os.path.join(stage_dir, "data", sub)
            os.makedirs(out_dir, exist_ok=True)
            pq.write_table(tbl, os.path.join(out_dir, f"{split}.parquet"), compression="snappy")
            counts[f"{sub}/{split}"] = len(rows)
            print(f"[dataset] {sub}/{split}: {len(rows):,} rows ({len(cols)} cols)", flush=True)

        with open(os.path.join(stage_dir, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(DATASET_CARD)

        api.upload_folder(
            folder_path=stage_dir,
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message="Publish curated 54.2K biomedical post-training and eval dataset",
        )

    print(f"PUBLISHED https://huggingface.co/datasets/{REPO_ID}", flush=True)
    return {"repo": REPO_ID, "counts": counts, "total_rows": sum(counts.values())}


@app.local_entrypoint()
def main():
    # Trigger remote publish
    res = publish_dataset_remote.remote()
    print("DONE:", json.dumps(res, indent=2))
