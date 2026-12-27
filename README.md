# SLM-125M-Bio

A **125.8M-parameter biomedical Llama-style Small Language Model** trained **100% from scratch** — custom 16K byte-level BPE tokenizer, 2-epoch `8×H100` pretraining, five post-training stages, and a live 9-checkpoint evaluation lab.

> **Research showcase only — not medical advice.**

**[Live Demo](https://slm-125m-bio.sunny-ml.workers.dev)** · **[Hugging Face Models](https://huggingface.co/Sunny8804)** · **[Live API](https://mesunnypandey2016--slm-125m-bio-api-web-app.us-east.modal.run/models)**

---

## Highlights

| Metric | Measured Result |
| --- | --- |
| Architecture | `125,848,320` params · `12L / 768d / 12h` · SwiGLU · RMSNorm · RoPE · tied embeddings |
| Custom 16K Tokenizer | **`4.89`** vs GPT-2 `4.06 chars/tok` (**`+20.4%`** compression) |
| Corpus & Hygiene | **`1.63B`** train tokens · `2.30M` docs deduped in `12.2s` · `173` contaminated docs removed |
| Pretraining (`8×H100`) | `3.26B` tokens seen → **`14.48`** val PPL |
| Single-Doc `base → sft` | Numeric grounding **`72.3% → 97.7%`** · Refusal F1 **`0.000 → 0.915`** |
| Multi-Doc **RAFT vs SFT** | Refusal F1 **`0.418 → 0.724` (`+30.6 pp`)** · Judge **`20W / 40T / 0L` (`66.7% ± 6.0%`)** |
| Total Training Compute | **`$23.93`** (pretrain, alignment, evals) |

---

## Key Findings

1. **Evaluation task matters.** On clean single-passage QA, RAFT trailed SFT (`0.881` vs `0.933` F1). On **4-passage distractor RAG**, RAFT beat SFT significantly with **20 wins and 0 losses** (`+30.6 pp` F1).
2. **Reward hacking shows up fast at 125.8M.** Loosening KL on learned-preference RL (`dpo_bold`, `rlaif_bold`) collapsed both models to **100% lazy refusals** (`80/80` false positives). Verifiable-reward **`grpo_bold`** resisted collapse completely and reached **`98.21%`** numeric grounding.
3. **LLM judges flip positions.** Swapping `(A, B)` / `(B, A)` caught and dropped **`47.9%` order-inconsistent pairs** during preference curation.

---

## Live Models (`Sunny8804`)

| Checkpoint | Stage | Key Result |
| --- | --- | --- |
| [`slm-125m-bio-base`](https://huggingface.co/Sunny8804/slm-125m-bio-base) | 2-epoch pretrain | `14.48` val PPL |
| [`slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) | Grounded QA + multi-task SFT | `97.69%` numeric grounding, `0.915` F1 |
| [`slm-125m-bio-dpo`](https://huggingface.co/Sunny8804/slm-125m-bio-dpo) | DPO (`beta=0.1`) | `82.6%` val reward acc |
| [`slm-125m-bio-grpo`](https://huggingface.co/Sunny8804/slm-125m-bio-grpo) | GRPO (`G=4`, verifiable) | Reward `0.735 → 0.874` (`+18.9%`) |
| [`slm-125m-bio-rlaif`](https://huggingface.co/Sunny8804/slm-125m-bio-rlaif) | RLAIF + PPO (`kl=0.08`) | `52.5%` directional win rate vs SFT |
| [`slm-125m-bio-dpo-bold`](https://huggingface.co/Sunny8804/slm-125m-bio-dpo-bold) | DPO bold (ablation) | 100% refusal collapse (`fp=80/80`) |
| [`slm-125m-bio-grpo-bold`](https://huggingface.co/Sunny8804/slm-125m-bio-grpo-bold) | GRPO bold (verifiable) | **`98.21%`** num grounding, `28.791` PPL |
| [`slm-125m-bio-rlaif-bold`](https://huggingface.co/Sunny8804/slm-125m-bio-rlaif-bold) | RLAIF bold (ablation) | 100% refusal collapse (`fp=80/80`) |
| [`slm-125m-bio-raft`](https://huggingface.co/Sunny8804/slm-125m-bio-raft) | True RAFT (`1 golden + 3 distractors`) | **`20W / 0L`** vs SFT on multi-doc RAG |

---

<details>
<summary><strong>Full 9-Model Ablation Table (Conservative vs Bold RL)</strong></summary>

| Model | Val PPL | Single Num % | Single F1 | Multi-Doc F1 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `base` | `23.715` | `76.52%` | `0.000` | `0.000` | Raw completer |
| `sft` | `28.826` | `98.00%` | `0.933` | `0.418` | Single-doc baseline |
| `dpo` | `28.827` | `98.00%` | `0.911` | `0.452` | Conservative |
| `dpo_bold` | `29.241` | collapse | `0.667` | `0.670` | 100% refusal hack (`fp=80/80`) |
| `grpo` | `28.814` | `96.00%` | `0.933` | `0.418` | Conservative |
| `grpo_bold` | **`28.791`** | **`98.21%`** | `0.928` | `0.409` | Zero collapse, top grounding |
| `rlaif` | `28.824` | `97.83%` | `0.895` | `0.468` | Conservative |
| `rlaif_bold` | `28.841` | collapse | `0.667` | `0.667` | 100% refusal hack (`fp=80/80`) |
| **`raft`** | **`28.284`** | `90.91%` | `0.881` | **`0.724`** | Multi-doc winner (`20W / 0L`) |

</details>

<details>
<summary><strong>Repository Layout</strong></summary>

```text
config.py · cleaning.py · dedup.py · train.py   # Data hygiene & 8×H100 pretraining
modal_app.py                                    # Phases 0–5 pipeline orchestration
post_common.py · post_train_workers.py          # Chat template, pool splits, SFT/DPO/GRPO/PPO
post_modal.py · bold_modal.py                   # Post-training, bold ablation & multi-doc eval
local_gen_data.py · judge_bold.py               # Gemini data generation & position-swapped judges
inference_modal.py                              # Scale-to-zero FastAPI API (all 9 checkpoints)
analytics/                                      # Exact measured JSON / JSONL artifacts
web/                                            # React + Vite + SVG showcase (Cloudflare Pages)
```

</details>

---

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Sunny8804/slm-125m-bio-raft"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

prompt = (
    "<|bos|><|system|>\n"
    "You are a biomedical assistant. Answer the question using ONLY the provided context. "
    "If the answer is not contained in the context, say you do not have enough information to answer.<|eos|>\n"
    "<|user|>\n<context>\nFifty fibroblast cultures derived from ten anatomic sites were cultured in 10% FBS.\n</context>\n\n"
    "Question: How many fibroblast cultures were cultured?<|eos|>\n<|assistant|>\n"
)
inputs = tok(prompt, return_tensors="pt", return_token_type_ids=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

### Run Dashboard Locally

```bash
cd web && npm install && npm run build && npm run preview
```

## License
Apache 2.0
