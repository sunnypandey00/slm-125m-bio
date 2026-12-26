# SLM-125M-Bio — Master Plan (Remaining Pretraining + Full Post-Training)

**Model:** `Sunny8804/slm-125m-bio-*` — 125.8M Llama-style decoder (`12L / 768d / 12h`, SwiGLU `3072`, pre-RMSNorm, RoPE `θ=10000`, tied embeddings, `1024` ctx, custom `16,384` byte-level BPE).
**Corpus:** ~77% Biomedical (`common-pile/pubmed_filtered`, `MedRAG/pubmed`, `MedRAG/textbooks`) / ~23% Fluency (`HuggingFaceFW/fineweb-edu`), **13-gram decontaminated** against `qiaojin/PubMedQA` (`pqa_labeled`) and `openlifescienceai/medmcqa` (`validation` + `test`).

---

## Completed Inside $1.00 Free Credit (No Card)

| Phase | Result | Saved On |
|---|---|---|
| **0. Probe & Smoke** | Verified HF write auth (`Sunny8804`), swapped lowercased `ccdv/pubmed-summarization` for `common-pile/pubmed_filtered`, added PMC XML citation stripping | `analytics/phase0_local_probe.json`, Modal Volume |
| **1. Clean (25 shards)** | `1.84B` proxy clean tokens in `5m 01s` (`pubmed-articles` 800M, `pubmed-abstracts` 612.6M, `med-textbooks` 24.6M, `fineweb-edu` 400M; 2,034 boilerplate lines stripped) | `/data/clean/`, `analytics/phase1_clean.json` |
| **2. Dedup & Decontam** | Fast 4×8 banded NumPy LSH indexed **`2,298,005` docs in `12.2s`** (`1,100` near-dups, `80` exact-dups, `637,381` eval 13-grams loaded, **`172` contaminated docs stripped**) | `/data/corpus/`, `analytics/phase2_dedup.json` |
| **3. 16K BPE Tokenizer** | Trained in `3m 47s`: **`4.89 chars/token`** vs GPT-2's **`4.06`** (**`+20.4%` better compression**, 3× smaller vocab) | `/data/tokenizer/`, `analytics/phase3_tokenizer.json` |
| **4. Tokenize (14/16)** | Done: `med-textbooks` 2/2 (`22.4M`), `pubmed-abstracts` 6/6 (`508.6M`), `fineweb-edu` 4/4 (`376.0M`), `pubmed-articles` 001 & 003 (`360.5M`). **Only `000` & `002` left.** | `/data/tokens/` |

---

## Part A — Finish Pretraining (Upon Card Clear or Jan 1 Fresh $30 Credit)

> **First Action:** Set Modal **Usage limit = `$28`** in **Settings → Usage & billing → Usage limit**.

| Step | Command | Time | Est. Cost | Output |
|---|---|---|---|---|
| **A1. Finish 2 shards + index** | `tokenize` (skipping existing 14 `.bin` files) | ~2 min | `~$0.02` | `~1.63B` train + `~16.5M` val tokens, `index.json` |
| **A2. Sync CPU analytics** | `sync_analytics` | ~10 sec | `~$0.00` | `my-slm/analytics/phase0..4*.json` |
| **A3. GPU Smoke Test** | `ENABLE_GPU=1` `smoke_pretrain` (1×H100, 20 steps) | ~2 min | `~$0.15` | Verifies `bf16`, loss drop, eval, probes, `ckpt.pt` |
| **A4. Pretrain Epoch 1** | `ENABLE_GPU=1` `pretrain --epochs 1 --max-usd 13` (8×H100) | ~18 min | `~$8.5–$10` | `ckpt.pt`, best `base/`, `phase5_metrics.jsonl` |
| **A5. Check Modal Bill** | Verify real credits used & `$0.00` card charge | — | — | Confirm headroom |
| **A6. Pretrain Epoch 2** | `ENABLE_GPU=1` `pretrain --epochs 1 --resume --total-epochs 2 --max-usd 12` | ~18 min | `~$8.5–$10` | `~3.26B` tokens seen (`~26 tok/param`) |
| **A7. Push Base to HF** | `hf_push` + generated model card | ~2 min | `~$0.01` | `Sunny8804/slm-125m-bio-base` |

---

## Part B — Full Post-Training Pipeline (Fresh $30 Credit Cycle)

Based directly on `slm-125m-from-scratch` (`sft_data.py`, `sft_train.py`), `Vizuara-SLM-Bootcamp-Book.pdf` (Parts VI–IX), and `Teaching-Small-Models-to-Prefer.pdf`.

### Phase 6 — Grounded SFT (`Sunny8804/slm-125m-bio-sft`) — `~$1.50`
* **6a. Data Synthesis (`sft_data.py`):** Pull ~3,500 clean biomedical excerpts (`pubmed-articles`, `pubmed-abstracts`, `med-textbooks`) → parallel teacher LLM (**TBD, decide with cost preview first**) generates **4 answerable + 1 unanswerable refusal** per excerpt (~15K–17K raw pairs).
* **6b. Filtering:** Content-word faithfulness gate (`≥ 0.50` overlap), format check, exact dedup, **13-gram decontamination** vs `PubMedQA` / `MedMCQA`, cap refusals at **10%** (lesson from course: 18% caused over-refusal!).
* **6c. Tokenize:** Chat template `<|bos|><|system|>...<|eos|><|user|><context>...</context>\n\nQuestion: ...<|eos|><|assistant|>{answer}<|eos|>`. **Loss masked (`-100`) to answer tokens only.** Split 95/5.
* **6d. Train:** Load `base/` READ-ONLY, 4 epochs, AdamW, cosine LR (`5e-5`→`5e-6`), 4×H100 DDP (~5 min, `~$0.45`).

### Phase 7 — Alignment & Preference Tuning (3 Branches!) — `~$4–$6`
Curate **~1,000 preference triplets** (`prompts.jsonl` → `samples.jsonl` → `judged.jsonl` → `prefs.jsonl`):
* **Prompts:** 70% biomedical passage Q&A + 30% adversarial (absent figures, wrong drug dosages, unmentioned outcomes).
* **On-policy sampling:** 2 answers per prompt from `slm-125m-bio-sft` (`temp=0.8`).
* **Position-swapped AI judge:** Strong LLM sees passage + both answers in **both orders `(A,B)` and `(B,A)`**; drop disagreements to kill position bias.
* **Synthetic contrast pairs:** Corrupt good answers (wrong dosage/percentage, invented gene/drug name, missing refusal) to give crisp signal.
* **Filters:** Length balance (avoid verbosity bias), exact dedup, decontam vs eval sets.

| Branch | Repo | Method & Key Hyperparams | Est. Cost |
|---|---|---|---|
| **7A. DPO** | `slm-125m-bio-dpo` | Direct Preference Optimization (`β=0.1`, `lr=5e-6`, 1 epoch, frozen SFT ref) | `~$0.80` |
| **7B. GRPO** | `slm-125m-bio-grpo` | Group Relative Policy Optimization (`G=4–8` rollouts, **no value net**), **deterministic verifiable reward**: numeric grounding + yes/no/maybe exact match + refusal accuracy + format | `~$1.50–$2.50` |
| **7C. RLAIF / PPO** | `slm-125m-bio-rlaif` | Swap final head → Bradley-Terry **Reward Model** (report pairwise val accuracy), then PPO with **KL leash** to frozen SFT ref | `~$1.50–$2.50` |

### Phase 8 — True RAFT Upgrade *(High Resume Signal!)* — `~$1.00`
From Book Ch. 63 (`p.725–738`) — **zero extra teacher API calls!**
* Reshape existing ~15K SFT pairs into **`1 golden passage + 3 hard distractor passages`** (uniformly shuffled slot!) + **`20% no-golden refusal examples`**, packed inside `1,024` tokens.
* Trains the model for real RAG retrieval noise instead of learning *"context always has the answer"*.
* Repo: `Sunny8804/slm-125m-bio-raft` (stackable on SFT or DPO).

### Phase 9 — Automated Evaluation Suite (With Error Bars!) — `~$0.50`
From Book Ch. 61 (`p.682–704`) — **never trust training loss or single-judge vibes:**
1. **Held-out validation perplexity** (`val` split, `16.5M` tokens)
2. **PubMedQA (`pqa_labeled`, 1,000)** yes/no/maybe accuracy
3. **MedMCQA (`validation`, 4,183)** 4-way accuracy (honest baseline noting 125M capacity ceiling)
4. **Numeric grounding %** — every number/dosage/percentage in answer appears in provided context
5. **Refusal precision / recall / F1** on unanswerable prompts
6. **Position-swapped pairwise win rate** (vs SFT) with **95% confidence interval (`1.96 × sd × √(2/n)`)** + average output length (check verbosity bias!)
7. **Inference benchmark** — prefill TTFT, decode tok/s, peak RAM/VRAM (eager vs KV-cache vs quantized)

### Phase 10 — Single Unified Portfolio App + HF Space (After All Runs Complete)
* **HF Space (free CPU):** FastAPI/Gradio serving all `Sunny8804/slm-125m-bio-*` checkpoints via dropdown.
* **Single Cloudflare Pages Web App (`$0`, unlimited bandwidth, Hallmark UI):** 5 pages — **Overview**, **Playground (dropdown + side-by-side compare)**, **Data & Tokenizer Analytics**, **Training & Alignment Leaderboard**, **Architecture & Cost Breakdown** — reading directly from `analytics/*.json`.

---

## Part C — Interview Teaching Plan (After Pipeline Finishes)
7 focused interactive sessions combining [Vizuara-SLM-Bootcamp-Book.pdf](file:///C:/Users/mesun/Desktop/slm_assets/Vizuara-SLM-Bootcamp-Book.pdf) + [Teaching-Small-Models-to-Prefer.pdf](file:///C:/Users/mesun/Desktop/slm_assets/rl_book/Teaching-Small-Models-to-Prefer.pdf) + our actual code & logged numbers, followed by `INTERVIEW_PLAYBOOK.md` and live mock Q&A:
1. Architecture & Hand-Calculated `125.8M` Params (Part III)
2. Data Curation, MinHash-LSH, Decontam & 16K Byte-Level BPE (Part IV)
3. Pretraining Loop, `uint16` Packing, Cosine LR, DDP & Perplexity (Part V)
4. Grounded SFT, `-100` Loss Masking, LoRA/QLoRA Math (Part VI)
5. Reward Models, PPO + KL Leash, DPO, GRPO & Judge Bias (Part VII + RL Book)
6. True RAFT, RAG Retrieval & Statistical Evals with Error Bars (Part VIII)
7. Prefill/Decode, KV Cache, Speculative Decoding & PagedAttention (Part IX–X)
