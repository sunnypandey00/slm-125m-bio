from __future__ import annotations

import os

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.abspath(__file__))
HF_USER = "Sunny8804"


def load_hf_token() -> str:
    # Load HF token
    env_path = os.path.join(ROOT, ".env.local")
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("HUGGINGFACE_TOKEN="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("Missing HUGGINGFACE_TOKEN")


TABLE = """| Model | Val PPL | Single Num % | Single F1 | Multi-Doc F1 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `base` | `23.715` | `76.52%` | `0.000` | `0.000` | Raw completer |
| `sft` | `28.826` | `98.00%` | **`0.933`** | `0.418` | Single-doc baseline |
| `dpo` | `28.827` | `98.00%` | `0.911` | `0.452` | Conservative (`beta=0.1`) |
| `dpo_bold` | `29.241` | *collapse* | `0.667` | `0.670` | **100% lazy-refusal hack (`fp=80/80`)** |
| `grpo` | `28.814` | `96.00%` | **`0.933`** | `0.418` | Conservative (`kl=0.04`) |
| **`grpo_bold`** | **`28.791`** | **`98.21%`** | `0.928` | `0.409` | **Zero collapse, top grounding** |
| `rlaif` | `28.824` | `97.83%` | `0.895` | `0.468` | Conservative (`kl=0.08`) |
| `rlaif_bold` | `28.841` | *collapse* | `0.667` | `0.667` | **100% lazy-refusal hack (`fp=80/80`)** |
| **`raft`** | **`28.284`** | `90.91%` | `0.881` | **`0.724`** | **Multi-doc winner (`20W / 40T / 0L`)** |"""

CARDS = {
    "slm-125m-bio-grpo-bold": {
        "tags": ["grpo", "verifiable-rewards", "reinforcement-learning", "ablation"],
        "headline": "Verifiable-reward **GRPO (bold)** checkpoint initialized from [`Sunny8804/slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) with looser KL (`kl_coef=0.01`, `lr=1e-5`, `group_size=4`, `516` prompts).",
        "warning": "Research showcase — not medical advice.",
        "recipe": """- **Init model:** `Sunny8804/slm-125m-bio-sft` (`125,848,320` params, full-parameter training)
- **Hyperparameters:** `group_size=4`, `kl_coef=0.01`, `lr=1e-5`, `max_new_tokens=96`, `516` Pool `B_rl` prompts
- **Reward function:** Deterministic verifiable score combining numeric grounding, refusal correctness, formatting, and diversity (no learned RM)
- **Key result:** Unlike `dpo_bold` and `rlaif_bold` (which collapsed to 100% lazy refusals), `grpo_bold` **avoided collapse completely**, hitting **`98.21%` numeric grounding**, **`0.928` refusal F1** (`tn=71/80`), **`28.791` val PPL** (lowest among RL variants), and **`53.3% ± 3.9%`** (`5W / 54T / 1L`) vs `sft` under the position-swapped judge.""",
    },
    "slm-125m-bio-dpo-bold": {
        "tags": ["dpo", "reward-hacking", "ablation", "over-refusal"],
        "headline": "**Research Ablation (Over-Refusal Collapse):** Bolder **DPO** run (`beta=0.05`, `lr=2e-5`, `3` epochs, `78` steps) published strictly for transparency and live comparison against conservative [`Sunny8804/slm-125m-bio-dpo`](https://huggingface.co/Sunny8804/slm-125m-bio-dpo).",
        "warning": "Do not use for QA — this ablation intentionally demonstrates 100% lazy-refusal reward hacking (`fp=80/80`, `tn=0/80`). Not medical advice.",
        "recipe": """- **Init / ref model:** `Sunny8804/slm-125m-bio-sft` (`125,848,320` params)
- **Hyperparameters:** `beta=0.05`, `lr=2e-5`, `3` epochs (`78` steps), batch `8`, `202` train / `23` val triplets
- **Observed failure:** With looser KL and 3× epochs on preference pairs containing hard-negative refusals, policy shifted to **`100%` refusal output** (`tp=80, fp=80, fn=0, tn=0` on single-doc `D_eval`; `avg_output_tokens=14.0`; raw `val_ppl` drifted `28.826 → 29.241`).
- **Takeaway:** Published deliberately alongside `grpo_bold` and `rlaif_bold` to illustrate real preference-optimization collapse at 125.8M scale.""",
    },
    "slm-125m-bio-rlaif-bold": {
        "tags": ["rlaif", "ppo", "reward-hacking", "ablation", "over-refusal"],
        "headline": "**Research Ablation (Over-Refusal Collapse):** Bolder **RLAIF + PPO** run (`kl_coef=0.02`, `ppo_lr=8e-6`, `320` steps) published strictly for transparency and live comparison against conservative [`Sunny8804/slm-125m-bio-rlaif`](https://huggingface.co/Sunny8804/slm-125m-bio-rlaif).",
        "warning": "Do not use for QA — this ablation intentionally demonstrates 100% lazy-refusal reward hacking (`fp=80/80`, `tn=0/80`). Not medical advice.",
        "recipe": """- **Init model:** `Sunny8804/slm-125m-bio-sft` (`125,848,320` params)
- **Hyperparameters:** Bradley-Terry RM (`191/34` split, `100%` val acc on easy contrasts) + `320` PPO steps, `kl_coef=0.02`, `ppo_lr=8e-6`
- **Observed failure:** Loosening KL from `0.08 → 0.02` let PPO exploit the learned reward model by outputting the canonical refusal on **every prompt** (`tp=80, fp=80, fn=0, tn=0` on single-doc; `tp=60, fp=60` on multi-doc; `avg_output_tokens=14.0`).
- **Takeaway:** Classic Goodhart's Law / reward hacking — contrasting directly with collapse-free verifiable `grpo_bold`.""",
    },
}


def build_card(repo_name: str, cfg: dict) -> str:
    # Build markdown card
    tags_yaml = "\n".join(f"- {t}" for t in ["biomedical", "llama", "from-scratch", "slm", *cfg["tags"]])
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

# {repo_name}

{cfg["headline"]}

> **{cfg["warning"]}**

- **Live Demo (all 9 checkpoints):** https://slm-125m-bio.sunny-ml.workers.dev
- **GitHub:** https://github.com/sunnypandey00/slm-125m-bio

## Training & Finding

{cfg["recipe"]}

## Full 9-Model Ablation (`D_eval` Single `n=160` + Multi-Doc `n=120`)

{TABLE}

## Quick Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{HF_USER}/{repo_name}"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

prompt = (
    "<|bos|><|system|>\\n"
    "You are a biomedical assistant. Answer the question using ONLY the "
    "provided context. If the answer is not contained in the context, say you do "
    "not have enough information to answer.<|eos|>\\n"
    "<|user|>\\n<context>\\nFifty fibroblast cultures derived from ten anatomic sites were cultured in 10% FBS.\\n</context>\\n\\n"
    "Question: How many fibroblast cultures were cultured?<|eos|>\\n<|assistant|>\\n"
)
inputs = tok(prompt, return_tensors="pt", return_token_type_ids=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```
"""


def main() -> None:
    # Upload three cards
    token = load_hf_token()
    api = HfApi(token=token)
    for repo_name, cfg in CARDS.items():
        repo_id = f"{HF_USER}/{repo_name}"
        api.upload_file(
            path_or_fileobj=build_card(repo_name, cfg).encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Add measured {repo_name} model card",
        )
        print(f"UPLOADED README.md -> https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
