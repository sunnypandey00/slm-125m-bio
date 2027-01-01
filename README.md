# SLM-125M-Bio

A **125.8M-parameter biomedical Llama-style Small Language Model** trained **100% from scratch** — custom 16K byte-level BPE tokenizer, 2-epoch `8xH100` pretraining, instruction + QA SFT, parallel RL alignment (`DPO`, `GRPO`, `RLAIF + PPO`), and multi-document `RAFT`.

> **Research showcase only — not medical advice.**

**[Live Demo](https://slm-125m-bio.sunny-ml.workers.dev)** | **[Hugging Face Models](https://huggingface.co/Sunny8804)** | **[Post-Training Dataset](https://huggingface.co/datasets/Sunny8804/slm-125m-bio-posttrain)** | **[Live API](https://mesunnypandey2016--slm-125m-bio-api-web-app.us-east.modal.run/models)**

---

## Highlights

| Metric | Measured Result |
| --- | --- |
| Architecture | `125,848,320` params, `12L / 768d / 12h`, SwiGLU, RMSNorm, RoPE, tied embeddings |
| Custom 16K Tokenizer | **`4.89`** vs GPT-2 `4.06 chars/tok` (**`+20.4%`** compression) |
| Corpus & Hygiene | **`1.63B`** train tokens, `2.30M` docs LSH-deduped (`12.2s`), `173` benchmark overlaps stripped |
| Pretraining (`8xH100`) | `3.26B` tokens seen -> **`14.48`** val PPL |
| Post-Training Curation | `85,468` raw rows -> `9,432` instruct + `20,000` QA-SFT + `19,442` RAFT + `2,336` `MedGemma-2` pairs (`0` doc overlap) |
| Multi-Doc **RAFT** (`n=300`) | Refusal F1 **`0.795`**, Answerable recall **`94.8%`**, `MedGemma-2` **`5.27/10`** |
| Single-Doc **RAFT** (`n=240`) | Refusal F1 **`0.841`**, Faithfulness **`100.0%`**, `MedGemma-2` **`7.30/10`** (`68.3% >= 7`) |
| Best RL Branch (**DPO**) | **`80.8%`** swapped win rate vs SFT (`[74.4–85.8%]`), **`2.9%`** 4-gram repetition, `100%` numeric |
| Total Compute (Phase 1 + 2 + Retries) | **`$39.14`** (`$21.38` pretrain + `$12.31` post-train/eval + `$5.45` retries/ablations) |

---

## Published Models (`Sunny8804`)

| Checkpoint | Role | Multi-Doc F1 | Multi-Doc `/10` | Single-Doc F1 | Single-Doc `/10` | Swapped Win vs SFT |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [`slm-125m-bio-base`](https://huggingface.co/Sunny8804/slm-125m-bio-base) | Pretrained biomedical foundation | `0.000` | `1.13` | `0.000` | `1.31` | — |
| [`slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) | Instruction & QA fine-tuned | `0.167` | `3.42` | `0.340` | `4.60` | Baseline |
| [`slm-125m-bio-dpo`](https://huggingface.co/Sunny8804/slm-125m-bio-dpo) | Preference-aligned | `0.370` | `4.78` | `0.693` | `6.14` | **`80.8%`** |
| [`slm-125m-bio-grpo`](https://huggingface.co/Sunny8804/slm-125m-bio-grpo) | Group-relative RL | `0.000` | `3.91` | `0.000` | `4.67` | `55.8%` |
| [`slm-125m-bio-rlaif`](https://huggingface.co/Sunny8804/slm-125m-bio-rlaif) | Reward-model PPO | `0.000` | `3.80` | `0.000` | `4.13` | `48.1%` |
| [`slm-125m-bio-raft`](https://huggingface.co/Sunny8804/slm-125m-bio-raft) | Multi-document distractor reader | **`0.795`** | **`5.27`** | **`0.841`** | **`7.30`** | `69.6%` |

---

## Core Findings

1. **RL before RAFT matters:** `DPO -> RAFT` beat direct `SFT -> RAFT` by **`+14.2 pts`** on single-doc refusal recall (`0.952` vs `0.872` val F1) and reached **`0.795`** multi-doc F1 (`94.8%` answerable recall).
2. **Length-normalized DPO prevents truncation:** Per-token length normalization + `0.20` NLL anchor eliminated short-string collapse (`77.9% -> 97.9%` val recall) and achieved **`80.8%`** position-swapped win rate vs SFT with **`2.9%`** repetition.
3. **125M SLMs excel as grounded readers:** Grounded reading (`7.30/10`) beats closed-book factual recall (`1.54/10`, `0%` spurious refusal) by `+5.8` points.

---

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Sunny8804/slm-125m-bio-raft"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

context = (
    "<passage id=1>\nAlpha-1 blockers lower vascular resistance.\n</passage>\n"
    "<passage id=2>\nIn 420 adults with T2D, 500 mg daily metformin reduced HbA1c by 1.2% over 24 weeks.\n</passage>"
)
question = "By how much did metformin reduce HbA1c?"

prompt = (
    "<|bos|><|system|>\n"
    "You are a biomedical assistant. Answer the question using ONLY the provided context. "
    "If the answer is not contained in the context, say you do not have enough information to answer.<|eos|>\n"
    f"<|user|>\n<context>\n{context}\n</context>\n\nQuestion: {question}<|eos|>\n<|assistant|>\n"
)
inputs = tok(prompt, return_tensors="pt", return_token_type_ids=False, add_special_tokens=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

### Repository Structure

```text
pretrain/   # Corpus cleaning, 4x8 LSH dedup, 16K BPE tokenizer, 8xH100 DDP pretraining
posttrain/  # Synthetic data gen, curation, Instruct/QA-SFT, DPO/GRPO/RLAIF+PPO, RAFT, eval, HF publish
serving/    # Scale-to-zero 6-model FastAPI inference service (dual-mode prompt templates)
analytics/  # Measured Phase 1 and Phase 2 training, curation, and benchmark JSON artifacts
web/        # Interactive React + Vite portfolio dashboard (Cloudflare Workers)
```

### Run Dashboard Locally

```bash
cd web && npm install && npm run build && npm run preview
```

## License
Apache 2.0
