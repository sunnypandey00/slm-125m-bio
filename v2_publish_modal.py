from __future__ import annotations

import os
import shutil
import tempfile

import modal

import config

APP_NAME = "slm-125m-bio-publish"
app = modal.App(APP_NAME)

push_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==0.34.4")
    .add_local_python_source("config")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=False)
HF_USER = "Sunny8804"

LEADERBOARD = """| Model | Multi-Doc RAFT F1 | Multi-Doc MedGemma (/10) | Single-Doc F1 | Single-Doc MedGemma (/10) | Single-Doc Faith | Closed-Book Spurious Refusal | Swapped Win vs SFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm-125m-bio-base` | `0.000` | `1.13` | `0.000` | `1.31` | `84.2%` | `0.0%` | — |
| `slm-125m-bio-sft` | `0.167` | `3.42` | `0.340` | `4.60` | `98.8%` | `0.0%` | Baseline |
| `slm-125m-bio-dpo` | `0.370` | `4.78` | `0.693` | `6.14` | `65.7%` | `0.0%` | **`80.8%`** `[74.4–85.8]` |
| `slm-125m-bio-grpo` | `0.000` | `3.91` | `0.000` | `4.67` | **`100.0%`** | `0.0%` | `55.8%` `[46.6–64.6]` |
| `slm-125m-bio-rlaif` | `0.000` | `3.80` | `0.000` | `4.13` | **`100.0%`** | `0.0%` | `48.1%` `[39.8–56.5]` |
| `slm-125m-bio-raft` | **`0.795`** | **`5.27`** | **`0.841`** | **`7.30`** | **`100.0%`** | **`0.0%`** | `69.6%` `[62.6–75.8]` |"""

SPECS = [
    {
        "folder": "v2/sft",
        "repo": "slm-125m-bio-sft",
        "label": "SFT — Instruction & QA Fine-Tuned",
        "tags": ["sft", "instruction-tuning", "biomedical-qa"],
        "summary": (
            "Two-stage **Instruction + Biomedical QA SFT** checkpoint trained from "
            "[`Sunny8804/slm-125m-bio-base`](https://huggingface.co/Sunny8804/slm-125m-bio-base) "
            "(125.8M from-scratch Llama-style SLM, 16K byte-level BPE tokenizer)."
        ),
        "recipe": """- **Stage 1 (Instruction Foundation):** `9,432` train / `392` val across 6 balanced tasks (`summarize`, `paraphrase`, `compare`, `extract_json`, `extract_bullets`, `order_steps`); `val_ppl` `21.23 → 4.62`, `95.0%` valid JSON.
- **Stage 2 (Biomedical QA SFT):** `20,000` train (`18,000` closed-book QA across `13,048` unique docs + `2,000` grounded QA) / `514` val; assistant-only `-100` masking; `1×H100`, `bf16`.
- **Dual-Mode Prompt Contract:** Empty context uses closed-book system prompt (`0.0%` spurious refusals); provided context uses strict grounded prompt.""",
    },
    {
        "folder": "v2/dpo",
        "repo": "slm-125m-bio-dpo",
        "label": "DPO — Preference-Aligned",
        "tags": ["dpo", "preference-optimization", "rlhf"],
        "summary": (
            "**Direct Preference Optimization (DPO)** checkpoint initialized from "
            "[`Sunny8804/slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) "
            "using length-normalized per-token DPO + NLL anchor on position-swapped `MedGemma-2-26B` preferences."
        ),
        "recipe": """- **On-Policy Preferences:** `4,858` disjoint prompts × `6` SFT rollouts (`27,895` unique candidates) scored by `google/medgemma-2-26B-A4B-it` with `(A,B)` / `(B,A)` swap verification (`94.5%` swap agreement) → `2,336` verified pairs (`2,220` train / `116` val).
- **Hyperparameters:** Length-normalized per-token DPO, `beta=4.5`, `nll_alpha=0.20`, `refusal_cap=14%`, `lr=2e-5`, `3` epochs (`1×H100`).
- **Results:** `80.8%` position-swapped win rate vs SFT (`[74.4–85.8%]`), `100.0%` numeric grounding, and lowest 4-gram repetition across all models (`2.9%` single-doc, `6.7%` multi-doc).""",
    },
    {
        "folder": "v2/grpo",
        "repo": "slm-125m-bio-grpo",
        "label": "GRPO — Group-Relative RL",
        "tags": ["grpo", "verifiable-rewards", "reinforcement-learning"],
        "summary": (
            "**Group Relative Policy Optimization (GRPO)** checkpoint initialized from "
            "[`Sunny8804/slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) "
            "using deterministic, verifiable biomedical rewards and Schulman `k3` KL regularization."
        ),
        "recipe": """- **Training:** `1,200` disjoint prompts × `G=6` online rollouts (`1×H100`), Schulman `k3` KL `beta=0.04`, final `kl=0.0027`.
- **Verifiable Rewards:** Exact numeric grounding, lexical faithfulness, refusal accuracy, and repetition penalty.
- **Results:** `100.0%` single-doc faithfulness, `98.6%` numeric grounding, `55.8%` swapped win rate vs SFT, and `2×` lower repetition without reward collapse.""",
    },
    {
        "folder": "v2/rlaif",
        "repo": "slm-125m-bio-rlaif",
        "label": "RLAIF + PPO — Reward-Model PPO",
        "tags": ["rlaif", "ppo", "reward-model", "rlhf"],
        "summary": (
            "**RLAIF + PPO** checkpoint initialized from "
            "[`Sunny8804/slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) "
            "with a Bradley-Terry Reward Model trained on `MedGemma-2-26B` preference pairs."
        ),
        "recipe": """- **Reward Model:** Bradley-Terry head trained on `2,220` train / `116` val `MedGemma-2-26B` preference pairs (`84.48%` held-out pairwise accuracy).
- **PPO Loop:** `180` clipped PPO updates (`1×H100`), KL-regularized (`final kl=0.0097`).
- **Results:** `100.0%` single-doc faithfulness, `99.5%` numeric grounding, and sharp repetition reduction (`25.0% → 14.7%` multi-doc).""",
    },
    {
        "folder": "v2/raft_dpo_nokl",
        "repo": "slm-125m-bio-raft",
        "label": "RAFT — Multi-Document Distractor Reader",
        "tags": ["raft", "rag", "distractor-robustness"],
        "summary": (
            "**Retrieval-Augmented Fine-Tuning (RAFT)** flagship checkpoint trained on top of "
            "[`Sunny8804/slm-125m-bio-dpo`](https://huggingface.co/Sunny8804/slm-125m-bio-dpo) "
            "to locate `1` golden passage among `3` hard biomedical distractors and abstain when unsupported."
        ),
        "recipe": """- **Ordering Ablation Winner:** `DPO → RAFT` outperformed `SFT → RAFT` by `+14.2 pts` on single-doc refusal recall (`0.952` vs `0.872` val Refusal F1).
- **Dataset:** `19,442` multi-document train rows (`1` golden + `3` hard distractors, exact `10.0%` no-golden abstention share) / `535` val; `1×H100`, `bf16`.
- **Results:** `#1` overall — **`5.27/10`** MedGemma-2 score (`0.795` Refusal F1, `94.8%` answerable recall, `96.7%` refusal recall) on 4-passage distractor retrieval and **`7.30/10`** (`100.0%` faithfulness, `96.7%` answerable recall) on single-doc grounded QA.""",
    },
]


def build_card(spec: dict) -> str:
    # Render model card
    tags_yaml = "\n".join(f"- {t}" for t in ["biomedical", "medical", "llama", "from-scratch", "slm", *spec["tags"]])
    return f"""---
language:
- en
license: apache-2.0
library_name: transformers
tags:
{tags_yaml}
pipeline_tag: text-generation
base_model: Sunny8804/slm-125m-bio-base
---

# {spec["repo"]}

**{spec["label"]}**

{spec["summary"]}

> **Research & Engineering Showcase — Not Medical Advice.**
> At **125.8M parameters**, this model is designed for **grounded biomedical reading** and alignment research, not clinical decisions.

## Training Recipe

{spec["recipe"]}

## 6-Model Evaluation Leaderboard

Evaluated across `eval_raft_disjoint` (`n=300`, 4 passages, 10% unanswerable), single-doc grounded eval (`n=240`, 50/50), and closed-book QA (`n=200`), judged by `google/medgemma-2-26B-A4B-it` with position-swapped head-to-head vs SFT:

{LEADERBOARD}

## Quick Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{HF_USER}/{spec["repo"]}"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

context = "Fifty fibroblast cultures derived from ten anatomic sites were cultured in 10% FBS or 0.1% FBS."
question = "How many fibroblast cultures were cultured?"

prompt = (
    "<|bos|><|system|>\\n"
    "You are a biomedical assistant. Answer the question using ONLY the "
    "provided context. If the answer is not contained in the context, say you do "
    "not have enough information to answer.<|eos|>\\n"
    f"<|user|>\\n<context>\\n{{context}}\\n</context>\\n\\nQuestion: {{question}}<|eos|>\\n<|assistant|>\\n"
)

inputs = tok(prompt, return_tensors="pt", return_token_type_ids=False, add_special_tokens=False).to(model.device)
out = model.generate(
    **inputs,
    max_new_tokens=96,
    do_sample=False,
    pad_token_id=tok.pad_token_id,
    eos_token_id=tok.eos_token_id,
)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

## Published Model Family (`Sunny8804`)
- [`slm-125m-bio-base`](https://huggingface.co/Sunny8804/slm-125m-bio-base) — Pretrained biomedical foundation (`125.8M`, `3.26B` tokens seen)
- [`slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) — Instruction & QA fine-tuned
- [`slm-125m-bio-dpo`](https://huggingface.co/Sunny8804/slm-125m-bio-dpo) — Preference-aligned (`80.8%` win rate vs SFT)
- [`slm-125m-bio-grpo`](https://huggingface.co/Sunny8804/slm-125m-bio-grpo) — Group-relative RL (`100%` single-doc faithfulness)
- [`slm-125m-bio-rlaif`](https://huggingface.co/Sunny8804/slm-125m-bio-rlaif) — Reward-model PPO (`84.5%` RM accuracy)
- [`slm-125m-bio-raft`](https://huggingface.co/Sunny8804/slm-125m-bio-raft) — Multi-document distractor reader (`0.795` multi-doc F1, `7.30/10` single-doc)
"""


@app.function(
    image=push_image,
    volumes={config.DATA_ROOT: volume},
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
    timeout=60 * 15,
)
def push_checkpoint(spec: dict) -> str:
    # Stage and upload
    from huggingface_hub import HfApi

    volume.reload()
    src_ckpt = f"{config.CKPT_DIR}/{spec['folder']}"
    if not os.path.exists(f"{src_ckpt}/config.json"):
        raise FileNotFoundError(f"Missing checkpoint: {src_ckpt}")

    token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    repo_id = f"{HF_USER}/{spec['repo']}"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    with tempfile.TemporaryDirectory() as stage_dir:
        for fn in os.listdir(src_ckpt):
            src = os.path.join(src_ckpt, fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(stage_dir, fn))
        for fn in os.listdir(config.TOKENIZER_DIR):
            src = os.path.join(config.TOKENIZER_DIR, fn)
            dst = os.path.join(stage_dir, fn)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
        with open(os.path.join(stage_dir, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(build_card(spec))

        api.upload_folder(
            folder_path=stage_dir,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Publish {spec['label']} checkpoint and model card",
        )
    print(f"PUBLISHED https://huggingface.co/{repo_id}", flush=True)
    return repo_id


@app.local_entrypoint()
def main():
    # Push all five
    handles = [push_checkpoint.spawn(s) for s in SPECS]
    urls = [h.get() for h in handles]
    print("ALL PUBLISHED:", urls)
