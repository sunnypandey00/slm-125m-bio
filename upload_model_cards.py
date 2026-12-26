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


LEADERBOARD = """| Model | Shared Val PPL | Numeric Grounding % (n) | Refusal P / R / **F1** | Avg Out Tok | Win Rate vs SFT (`n=60`, ±95% CI) | Answerable (`n=30`) | Unanswerable (`n=30`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm-125m-bio-base` | `23.813` | `72.29%` (16) | `0.000 / 0.000 / 0.000` | `107.8` | `10.0% ± 5.1%` *(sig. worse)* | `20.0% ± 8.9%` | `0.0% ± 0.0%` |
| `slm-125m-bio-sft` | `28.929` | **`97.69%`** (36) | **`0.931 / 0.900 / 0.915`** | **`15.0`** | Baseline | Baseline | Baseline |
| `slm-125m-bio-dpo` | `28.930` | **`97.69%`** (36) | `0.900 / 0.900 / 0.900` | `15.0` | `50.0% ± 2.3%` *(n.s.)* | `50.0% ± 4.7%` | `50.0% ± 0.0%` |
| `slm-125m-bio-grpo` | `28.915` | `96.08%` (34) | `0.923 / 0.900 / 0.911` | `15.4` | `50.8% ± 1.6%` *(n.s.)* | `51.7% ± 3.3%` | `50.0% ± 0.0%` |
| `slm-125m-bio-rlaif` | `28.925` | `97.47%` (33) | `0.878 / 0.900 / 0.889` | `15.2` | **`52.5% ± 3.6%`** *(n.s.)* | **`55.0% ± 7.2%`** | `50.0% ± 0.0%` |
| `slm-125m-bio-raft` | **`28.379`** | `93.14%` (34) | `0.841 / 0.925 / 0.881` | `15.1` | `51.7% ± 4.0%` *(n.s.)* | `53.3% ± 8.1%` | `50.0% ± 0.0%` |"""

CARDS = {
    "sft": {
        "title": "slm-125m-bio-sft",
        "tag": "sft",
        "pipeline_tags": ["sft", "instruction-tuning", "grounded-qa"],
        "summary": (
            "Grounded biomedical **Supervised Fine-Tuning (SFT)** + multi-task instruction checkpoint "
            "trained from [`Sunny8804/slm-125m-bio-base`](https://huggingface.co/Sunny8804/slm-125m-bio-base) "
            "(100% from-scratch **125.8M** Llama-style SLM, custom 16K byte-level BPE tokenizer)."
        ),
        "recipe": """- **Base checkpoint:** `Sunny8804/slm-125m-bio-base` (`125,848,320` params, tied embeddings, `1,024` ctx, `16,384` vocab)
- **Data pool:** Strictly disjoint Pool `A_sft` (`2,400` biomedical chunks; `fineweb-edu` excluded, `0` 13-gram overlap with RL/val/eval pools or `PubMedQA`/`MedMCQA`)
- **Dataset:** `13,198` raw pairs (`11,998` grounded QA + `1,200` multi-task `summarize`/`bullets`/`json`/`explain`) → **`11,627` clean records** (`10,465` answerable + `1,162` refusals = **`9.99%`** refusal share; dropped `337` faithfulness, `1,224` refusal cap, `5` format, `5` exact dupes, `0` contaminated)
- **Split & loss masking:** `11,045` train / `582` val, assistant-only `-100` loss masking (`avg 360.9 tok/record`, `6.01%` learned tokens)
- **Hardware & training:** `4×H100` DDP, `4` epochs (`692` steps), `lr=5e-5`, best **`val_loss=0.9302` (`val_ppl=2.535`)**, GPU train spend `$0.453` (`$0.62` billed)""",
        "notes": "SFT drove the main leap over the base model: numeric grounding jumped **`72.29% → 97.69%` (+25.4 pp)**, refusal F1 jumped **`0.000 → 0.915`**, and average output length tightened **`107.8 → 15.0` tokens**. It beats `base` decisively under the position-swapped judge (`base` win rate `10.0% ± 5.1%`, `0/30` on unanswerable prompts).",
    },
    "dpo": {
        "title": "slm-125m-bio-dpo",
        "tag": "dpo",
        "pipeline_tags": ["dpo", "preference-optimization", "rlhf"],
        "summary": (
            "**Direct Preference Optimization (DPO)** checkpoint initialized from "
            "[`Sunny8804/slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) "
            "on position-bias-filtered biomedical preference triplets from strictly disjoint Pool `B_rl`."
        ),
        "recipe": """- **Init / reference model:** `Sunny8804/slm-125m-bio-sft` (`125,848,320` params)
- **Preference curation (`Pool B_rl`, `516` prompts):** Position-swapped `(A,B)` / `(B,A)` Gemini judge kept `37` consistent on-policy preferences and **dropped `34` position-bias flips (`47.9%` of non-tied pairs)**, plus `188` synthetic numeric/polarity/refusal hard negatives → **`225` clean triplets** (`202` train / `23` val)
- **Hyperparameters:** `beta=0.1`, `lr=5e-6`, `1` epoch (`26` steps), batch `8`, `1×H100`
- **Training metrics:** **`val_reward_acc=82.61%`**, `val_mean_margin=+0.0411`, GPU train spend `$0.008` (`$0.008` billed)""",
        "notes": "Because `26` conservative steps with `beta=0.1` kept weights very close to `sft` (`val_ppl 28.930` vs `28.929`), greedy eval outputs tied `sft` on `58/60` prompts (`50.0% ± 2.3%`, not significant). Demonstrates clean preference-pipeline hygiene (especially catching `47.9%` judge position flips) without degrading refusal safety (`30/30` unanswerable ties).",
    },
    "grpo": {
        "title": "slm-125m-bio-grpo",
        "tag": "grpo",
        "pipeline_tags": ["grpo", "verifiable-rewards", "reinforcement-learning"],
        "summary": (
            "**Group Relative Policy Optimization (GRPO)** checkpoint initialized from "
            "[`Sunny8804/slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) "
            "using deterministic, verifiable biomedical rewards (no critic network, no LLM judge in the loop)."
        ),
        "recipe": """- **Init / reference model:** `Sunny8804/slm-125m-bio-sft` (`125,848,320` params)
- **Pool & rewards:** Disjoint Pool `B_rl` (`516` prompts); verifiable reward combining numeric grounding, refusal correctness, formatting, and diversity
- **Hyperparameters:** `group_size=4`, `kl_coef=0.04`, `lr=3e-6`, `max_new_tokens=96`, `516` prompts (`1×H100`)
- **Training metrics:** Mean reward improved **`0.7348 → 0.8738` (+18.9%, first-5 vs last-5 steps)**, GPU train spend `$0.126` (`$0.15` billed)""",
        "notes": "GRPO improved its verifiable reward objective by `+18.9%` while keeping KL drift tightly bounded (`val_ppl 28.915` vs `28.929`). On the held-out `n=60` position-swapped judge, it achieved `50.8% ± 1.6%` vs `sft` (`1W / 59T / 0L`, `0` flips; directional only, not statistically significant).",
    },
    "rlaif": {
        "title": "slm-125m-bio-rlaif",
        "tag": "rlaif",
        "pipeline_tags": ["rlaif", "ppo", "reward-model", "rlhf"],
        "summary": (
            "**RLAIF + PPO** checkpoint initialized from "
            "[`Sunny8804/slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft), "
            "using a Bradley-Terry Reward Model trained on position-bias-filtered Pool `B_rl` preferences "
            "and a KL-regularized PPO policy loop."
        ),
        "recipe": """- **Init / reference model:** `Sunny8804/slm-125m-bio-sft` (`125,848,320` params)
- **Reward Model:** Bradley-Terry head trained for `2` epochs (`lr=2e-5`) on `191` train / `34` val pairs → **`val_pairwise_acc=100.0%`** *(caveat: small `n=34` val split includes synthetic contrast negatives that are easier to separate than subtle on-policy pairs)*
- **PPO loop:** `240` steps, `ppo_lr=2e-6`, `kl_coef=0.08`, `1×H100`, final batch RM score `4.536` (`kl=-0.002`), GPU train spend `$0.080` (`$0.10` billed)""",
        "notes": "Achieved the highest directional judge win rate vs `sft` (**`52.5% ± 3.6%`** overall; **`55.0% ± 7.2%`** on answerable prompts, `4W / 25T / 1L`, `0` flips), while tying `30/30` on unanswerable prompts. CIs overlap `50%`, so treat this as directional rather than statistically significant at `n=60`.",
    },
    "raft": {
        "title": "slm-125m-bio-raft",
        "tag": "raft",
        "pipeline_tags": ["raft", "rag", "distractor-robustness"],
        "summary": (
            "**True RAFT (Retrieval-Augmented Fine-Tuning)** checkpoint initialized from "
            "[`Sunny8804/slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft), "
            "trained to locate `1` golden passage among `3` hard biomedical distractors and abstain when no golden passage exists."
        ),
        "recipe": """- **Init checkpoint:** `Sunny8804/slm-125m-bio-sft` (`125,848,320` params)
- **RAFT mix:** `11,627` records (`11,045` train / `582` val); `1` golden + `3` distractors (word Jaccard `< 0.75`, uniform slot placement) and **`18.94%` no-golden refusal examples** (`10%` random drop + `~9.99%` inherited unanswerable rows)
- **Hardware & training:** `4×H100` DDP, `2` epochs (`346` steps), `lr=2e-5`, best **`val_loss=1.2303` (`val_ppl=3.422`)**, GPU train spend `$0.266` (`$0.51` billed)""",
        "notes": "Because of its `18.94%` no-golden training share, RAFT achieved the **highest refusal recall (`0.925`)** and **lowest post-training shared pretraining PPL (`28.379`)** among aligned variants, trading off slightly lower refusal precision (`0.841`) and numeric grounding (`93.14%`) on single-passage evals. Multi-document distractor evals remain future work.",
    },
}


def build_readme(cfg: dict) -> str:
    # Build markdown card
    tags_yaml = "\n".join(f"- {t}" for t in ["biomedical", "medical", "llama", "from-scratch", "slm", *cfg["pipeline_tags"]])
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

# {cfg["title"]}

{cfg["summary"]}

> **Research & Engineering Showcase — Not Medical Advice.**
> At **125.8M parameters**, this SLM is built strictly for **grounded context QA** and pipeline research. It can still hallucinate facts, doses, or mechanisms—never use it for clinical or medical decisions.

---

## Training Recipe

{cfg["recipe"]}

### Key Takeaway
{cfg["notes"]}

---

## Full 6-Model Evaluation Leaderboard (`n=240` Held-Out Pool `D_eval`)

All models evaluated identically on strictly disjoint Pool `D_eval` (`0` 13-gram overlap with training pools or `PubMedQA`/`MedMCQA`) plus a shared raw pretraining val slice (`val_bin[:4]`). Judge win rates use a **position-swapped `(A,B)` / `(B,A)` Gemini judge** with 95% confidence intervals split by answerable vs unanswerable prompts:

{LEADERBOARD}

> **Honest Limitations:**
> - **Alignment tax:** Pretraining raw val PPL drifts from `23.813` (`base`) to `28.379–28.930` after adapting to short chat responses.
> - **Small-delta RL:** Conservative KL-regularized RL runs (`dpo`, `grpo`, `rlaif`) produced `54–59` ties out of `60` greedy pairs vs `sft`; none cross statistical significance vs `50%` at `n=60` (unlike `base` vs `sft`, which is strongly significant).
> - **KV-cache benchmark:** On `1×H100` at `batch=1, seq=128, gen=64`, all 6 checkpoints are Python/kernel-launch bound (`~190–209 tok/s`, `kv_speedup_x ≈ 0.98–1.00×`).
> - **Exact total project Modal spend:** **`$23.33`** billed across the entire end-to-end pipeline (data prep → tokenizer → 2-epoch `8×H100` pretrain → SFT → DPO → GRPO → RLAIF/PPO → RAFT → evals).

---

## Quick Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{HF_USER}/{cfg["title"]}"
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

inputs = tok(prompt, return_tensors="pt", return_token_type_ids=False).to(model.device)
out = model.generate(
    **inputs,
    max_new_tokens=96,
    do_sample=False,
    pad_token_id=tok.pad_token_id,
    eos_token_id=tok.eos_token_id,
)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

---

## Model Family (`Sunny8804`)
- [`slm-125m-bio-base`](https://huggingface.co/Sunny8804/slm-125m-bio-base) — 2-epoch pretrained base (`1.63B` tokens, `3.26B` seen, `val_ppl=14.48`)
- [`slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) — grounded QA + multi-task SFT (`9.99%` refusal cap)
- [`slm-125m-bio-dpo`](https://huggingface.co/Sunny8804/slm-125m-bio-dpo) — DPO (`beta=0.1`, `val_reward_acc=82.61%`)
- [`slm-125m-bio-grpo`](https://huggingface.co/Sunny8804/slm-125m-bio-grpo) — GRPO (`G=4`, verifiable reward `+18.9%`)
- [`slm-125m-bio-rlaif`](https://huggingface.co/Sunny8804/slm-125m-bio-rlaif) — RLAIF/PPO (`kl_coef=0.08`, `52.5%` directional win rate)
- [`slm-125m-bio-raft`](https://huggingface.co/Sunny8804/slm-125m-bio-raft) — True RAFT (`1 golden + 3 distractors`, `0.925` refusal recall)
"""


def main() -> None:
    # Upload all cards
    token = load_hf_token()
    api = HfApi(token=token)
    for stage, cfg in CARDS.items():
        repo_id = f"{HF_USER}/{cfg['title']}"
        content = build_readme(cfg).encode("utf-8")
        api.upload_file(
            path_or_fileobj=content,
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Add measured {stage} model card",
        )
        print(f"UPLOADED README.md -> https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
