# SLM-125M-Bio

A **125.8M-parameter Llama-style biomedical Small Language Model (SLM)** built **100% from scratch** — custom 16K byte-level BPE tokenizer, vectorized LSH deduplication, benchmark decontamination, 2-epoch `8×H100` pretraining, grounded SFT + multi-task instruction tuning, DPO, GRPO, RLAIF/PPO, True RAFT, a conservative-vs-bold RL reward-hacking ablation, and a live interactive showcase.

> **Research & Engineering Showcase — Not Medical Advice.**
> At 125.8M parameters, this model is designed for grounded context QA research and alignment experimentation. Do not use it for clinical or medical decisions.

---

## Live Links
- **Model Family on Hugging Face (`Sunny8804`):**
  - [`slm-125m-bio-base`](https://huggingface.co/Sunny8804/slm-125m-bio-base) — 2-epoch pretrained base (`val_ppl = 14.48`)
  - [`slm-125m-bio-sft`](https://huggingface.co/Sunny8804/slm-125m-bio-sft) — grounded QA + multi-task SFT (`9.99%` refusal cap)
  - [`slm-125m-bio-dpo`](https://huggingface.co/Sunny8804/slm-125m-bio-dpo) — DPO (`beta=0.1`, `val_reward_acc = 82.6%`)
  - [`slm-125m-bio-grpo`](https://huggingface.co/Sunny8804/slm-125m-bio-grpo) — GRPO (`G=4`, verifiable reward `+18.9%`)
  - [`slm-125m-bio-rlaif`](https://huggingface.co/Sunny8804/slm-125m-bio-rlaif) — RLAIF + PPO (`kl_coef=0.08`)
  - [`slm-125m-bio-raft`](https://huggingface.co/Sunny8804/slm-125m-bio-raft) — True RAFT (`1 golden + 3 distractors`, **multi-doc winner**)
- **Live Serverless Inference API (Modal, scale-to-zero, all 9 checkpoints):**
  `https://mesunnypandey2016--slm-125m-bio-api-web-app.us-east.modal.run`
- **Web Dashboard (`web/`):** Built with React + Vite + Hallmark Garden CSS, ready for Cloudflare Pages (`Root: web`, `Build: npm run build`, `Output: dist`).

---

## Key Headline Results (`$24.03` Total Cloud Compute)

| Metric | Result |
|---|---|
| Verified Parameters | **`125,848,320`** (`12L / 768d / 12h`, SwiGLU `3,072`, RMSNorm `1e-5`, RoPE `10,000`, tied embeddings, `1,024` ctx) |
| Custom `16K` Byte-Level BPE | **`4.89`** vs GPT-2 `50K` **`4.06 chars/tok`** (**`+20.4%`** compression gain; `7.15 vs 4.89` on histopathology) |
| Packed Pretraining Corpus | **`1,630,032,896` train + `16,474,112` val tokens** (`0%` padding waste; `2,298,005` docs LSH-indexed in **`12.2s`**, **`173` eval-contaminated docs removed**) |
| Pretraining Curve (`8×H100`, 2 ep) | `3.26B` tokens seen (`~1.80M tok/s`) → **`14.48` val PPL** |
| **Single-Doc `base → sft` Leap** | Numeric grounding **`72.29% → 97.69%`** (`+25.4 pp`); Refusal F1 **`0.000 → 0.915`**; `base` lost `0W / 48L / 12T` (`10.0% ± 5.1%`, sig.) |
| **Multi-Doc RAFT vs SFT (`1+3` distractors)** | Refusal F1 **`0.418 → 0.724`** (**`+30.6 pp`**); position-swapped judge **`20W / 40T / 0L` = `66.7% ± 6.0%`** (sig. on both answerable & unanswerable!) |
| **Judge Position-Bias Catch** | Swapping `(A,B)/(B,A)` dropped **`34` flipped pairs (`47.9%`)** during RL preference curation |

---

## 9-Model Ablation: Single-Doc vs Multi-Doc Distractor RAG

| Model | Val PPL | Single Num % | Single Refusal F1 | Multi-Doc Refusal F1 | Key Finding |
|---|---:|---:|---:|---:|---|
| `base` | **`23.715`** | `76.52%` | `0.000` | `0.000` | Raw completer, never refuses |
| `sft` | `28.826` | `98.00%` | **`0.933`** | `0.418` | Strong single-doc, misses `41/60` multi-doc refusals |
| `dpo` (conservative) | `28.827` | `98.00%` | `0.911` | `0.452` | Safe (`beta=0.1, 26 steps`), minimal drift |
| `dpo_bold` (ablation) | `29.241` | *collapse* | `0.667` | `0.670` | **100% lazy refusal reward hack** (`fp=80/80`) |
| `grpo` (conservative) | `28.814` | `96.00%` | **`0.933`** | `0.418` | Safe (`kl_coef=0.04`), reward `+18.9%` |
| `grpo_bold` (ablation) | **`28.791`** | **`98.21%`** | `0.928` | `0.409` | **Zero collapse; top grounding & lowest RL PPL** |
| `rlaif` (conservative) | `28.824` | `97.83%` | `0.895` | `0.468` | Safe (`kl_coef=0.08`), `52.5%` directional win rate |
| `rlaif_bold` (ablation) | `28.841` | *collapse* | `0.667` | `0.667` | **100% lazy refusal reward hack** (`fp=80/80`) |
| **`raft`** | **`28.284`** | `90.91%` | `0.881` | **`0.724`** | **Multi-doc winner: `20W / 40T / 0L` vs SFT** |

### Why This Ablation Matters
1. **Fair task evaluation matters:** On clean 1-passage QA, RAFT looked slightly worse than SFT (`0.881` vs `0.933`). Tested on **4-passage distractor RAG**, RAFT jumped **`+30.6 pp`** in F1 (`0.418 → 0.724`) and beat SFT **`20–0`** under a position-swapped judge.
2. **Reward hacking is real at 125.8M:** Loosening KL on learned-preference RL (`dpo_bold`, `rlaif_bold`) caused immediate collapse to 100% lazy refusals (`fp=80/80`). Deterministic verifiable rewards (`grpo_bold`) resisted collapse completely and reached **`98.21%` numeric grounding**.

---

## Repository Structure

```text
├── config.py              # Single source of truth (Llama 125.8M, data mix, holdouts)
├── cleaning.py            # Biomedical text & PMC XML markup cleaner
├── dedup.py               # MinHash, exact hash, and 13-gram helpers
├── train.py               # 8×H100 DDP pretraining loop (bf16, cosine LR)
├── modal_app.py           # Phases 0–5 pipeline (clean, LSH dedup, BPE, pack, pretrain)
├── post_common.py         # Canonical chat template, disjoint pool hashing, grounding
├── post_train_workers.py  # SFT DDP, DPO, GRPO, and Bradley-Terry RLAIF/PPO workers
├── post_modal.py          # Phases 6–9 orchestration & HF publishing
├── bold_modal.py          # Bold RL reward-hacking ablation + multi-doc RAFT eval
├── inference_modal.py     # Scale-to-zero FastAPI endpoint (all 9 checkpoints)
├── local_gen_data.py      # Batched free-tier Gemini SFT generator & swapped judge
├── judge_bold.py          # Position-swapped judge for multi-doc RAFT & GRPO bold
├── analytics/             # All exact measured JSON / JSONL artifacts
├── docs/                  # Master plan, gotchas audit, learning roadmap
└── web/                   # Static Hallmark Garden React + Vite + SVG showcase
```

## Quick Start (Inference)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Sunny8804/slm-125m-bio-raft"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

prompt = (
    "<|bos|><|system|>\n"
    "You are a biomedical assistant. Answer the question using ONLY the "
    "provided context. If the answer is not contained in the context, say you do "
    "not have enough information to answer.<|eos|>\n"
    "<|user|>\n<context>\nFifty fibroblast cultures derived from ten anatomic sites were cultured in 10% FBS.\n</context>\n\n"
    "Question: How many fibroblast cultures were cultured?<|eos|>\n<|assistant|>\n"
)
inputs = tok(prompt, return_tensors="pt", return_token_type_ids=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

## Local Dashboard

```bash
cd web
npm install
npm run build
npm run preview
```

## License
Apache 2.0
