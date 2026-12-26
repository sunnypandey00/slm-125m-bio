---
language:
- en
license: apache-2.0
library_name: transformers
tags:
- biomedical
- medical
- llama
- from-scratch
- slm
- pretraining
- bpe
pipeline_tag: text-generation
---

# slm-125m-bio-base

A **125.8M-parameter Llama-style biomedical small language model (SLM)** pretrained **from scratch** (fresh random weights + fresh 16K byte-level BPE tokenizer) on a deduplicated, decontaminated **1.630B-token** biomedical & educational corpus (`3.26B` tokens seen across 2 epochs on `8×H100` DDP, **`$19.05` total compute**).

> **Research & Engineering Showcase — Not Medical Advice.**
> This is a compact **base sentence completer**, not a chat assistant or clinical tool. At 125.8M parameters it speaks the biomedical register fluently, but it **can hallucinate facts, dosages, and mechanisms**. Do not use for medical decisions.

---

## Architecture

| Parameter | Value |
|---|---|
| Base geometry | `transformers.LlamaForCausalLM` (1:1 HF-compatible) |
| Total parameters | **125,848,320** (~125.8M, tied input/output embeddings) |
| Layers / Hidden / Heads | `12` / `768` / `12` (MHA, head dim `64`) |
| MLP | SwiGLU (`intermediate_size = 3,072`, `silu`) |
| Norm / Positional | Pre-RMSNorm (`1e-5`) / RoPE (`theta = 10,000`) |
| Context length | `1,024` tokens |
| Vocabulary | Custom **`16,384` byte-level BPE** (`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|unk|>`, `<|user|>`, `<|assistant|>`, `<|system|>`) |
| Precision | `bfloat16` |

## Training Corpus (`1,630,032,896` Train + `16,474,112` Val Tokens)

Streamed directly from public, ungated Hugging Face parquet shards (`76.9%` Biomedical / `23.1%` General Educational Fluency):

| Source | Dataset | Clean Docs | Train Tokens | Share |
|---|---|---:|---:|---:|
| Full PubMed Central Papers | `common-pile/pubmed_filtered` | `116,268` | `723.1M` | `44.36%` |
| PubMed Titles & Abstracts | `MedRAG/pubmed` | `2,180,567` | `508.7M` | `31.21%` |
| Core Medical Textbooks | `MedRAG/textbooks` | `119,184` | `22.4M` | `1.37%` |
| General Educational Web | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | `340,942` | `376.0M` | `23.07%` |

### Data Hygiene & Tokenizer
- **Deterministic cleaning:** PMC XML citation/anchor markup stripping, biomedical boilerplate removal (`2,034` lines), repetition filter (top-10 4-grams `> 50%`), ASCII-first English detection (`langdetect` fallback).
- **Near-deduplication:** Vectorized 4×8 banded NumPy LSH across both PubMed sources (`2,298,005` docs indexed in `12.2s`, `1,100` near-dups removed) + `blake2b` exact dedup (`80` removed).
- **Benchmark decontamination:** Loaded `637,381` 13-grams from `qiaojin/PubMedQA` (`pqa_labeled`) and `openlifescienceai/medmcqa` (`validation` + `test`) and stripped **`173` contaminated documents** (`103` textbooks, `63` articles, `7` abstracts).
- **Custom 16K Byte-Level BPE:** Achieves **`4.89 chars/token`** across clinical benchmarks vs. GPT-2's `50,257`-token tokenizer at **`4.06 chars/token`** (**`+20.4%` better compression** with a 3× smaller vocabulary; **`7.15 vs 4.89`** on histopathology prose). Exact round-trip verified.

## Pretraining Recipe & Results

- **Hardware:** `8×H100` single-node DDP on Modal (`~1.80M` tokens/sec, `26.6 GB` peak VRAM/GPU)
- **Optimizer:** AdamW `(0.9, 0.95)`, weight decay `0.1`, grad clip `1.0`
- **Schedule:** Cosine LR `6e-4 → 6e-5`, `100M`-token warmup, global batch `524,288` tokens
- **Duration:** `2` epochs, `6,218` steps, `3.26B` tokens seen (`~26 tok/param`), `~35.5` min GPU compute
- **Total Spend:** **`~$19.05`** (data pipeline `$1.18` + smoke `$0.08` + Ep 1 `$8.85` + Ep 2 `$8.94`)

| Step | Tokens Seen | Val Loss | Val Perplexity |
|---:|---:|---:|---:|
| 500 | 0.26B | 3.5783 | `35.81` |
| 1,000 | 0.52B | 3.1376 | `23.05` |
| 2,000 | 1.05B | 2.8876 | `17.95` |
| 3,109 (Epoch 1) | 1.63B | 2.7705 | `15.97` |
| 4,500 | 2.36B | 2.6978 | `14.85` |
| 5,500 | 2.88B | 2.6772 | `14.54` |
| **6,218 (Epoch 2)** | **3.26B** | **2.6727** | **`14.48`** |

## Quick Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Sunny8804/slm-125m-bio-base"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

prompt = "In a randomized controlled trial evaluating metformin versus placebo in patients with type 2 diabetes,"
inputs = tok(prompt, return_tensors="pt", return_token_type_ids=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=100, temperature=0.8, top_p=0.9, repetition_penalty=1.15, do_sample=True)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Roadmap
- Grounded Biomedical SFT (`slm-125m-bio-sft`) — loss-masked QA + 10% refusals
- Preference & Verifiable Alignment (`dpo`, `grpo`, `rlaif`) on strictly disjoint pools
- True RAFT (`1 golden + 3 hard distractors + 20% no-golden`)
- Automated eval suite (`PubMedQA`, `MedMCQA`, numeric grounding %, refusal F1, position-swapped win rate with 95% CIs)
- Unified live playground & analytics dashboard on Cloudflare Pages + HF Space
