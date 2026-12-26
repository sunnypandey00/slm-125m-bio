# SLM-125M-Bio Learning & Interview Roadmap

A living study guide pairing your **Vizuara SLM Bootcamp** (`G:\My Drive\slm from scratch`), **RL Research Bootcamp**, and **your own working codebase** ([my-slm](file:///C:/Users/mesun/Desktop/slm_assets/my-slm)).

> **Time-Saver Rule:** Skip RL Bootcamp **Weeks 1–3** and **Weeks 8–18** for SLM interviews. Focus on **SLM videos `01–36`** + **RL Bootcamp Weeks 4–7** + **the 4 gap modules below**.

---

## Track 1: Watch Order (Theory Sources)

### Phase A — Transformer & Architecture (`slm from scratch`)
- [ ] `01–03` (S0): Bootcamp intro, workflow, 100M capacity intuition
- [ ] `04–11` (S1): Tokens, RNN → Transformer, Self-Attention, Q/K/V, Causal Masking, Multi-Head Attention
- [ ] `12` (S1): Hand-calculate model parameters *(compare to our `125,848,320`)*
- [ ] `13` (S1): Rotary Position Embedding (RoPE)
- [ ] `35` (Bonus): Live coding a 12.3M SLM from scratch
- **Code pairing:** [config.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/config.py) (`12L / 768d / 12h`, SwiGLU `3072`, RMSNorm `1e-5`, RoPE `10000`, tied embeddings, `1024` ctx, `16,384` vocab)

### Phase B — Data Curation & Tokenizer (`slm from scratch`)
- [ ] `14–16` (S2): Data curation, raw data inspection, cleaning before training
- [ ] `17–19` (S2): Byte-Level BPE theory, tokenizer training, token IDs → embeddings
- **Local reference:** [Byte_Level_BPE_Slides.pdf](file:///C:/Users/mesun/.gemini/antigravity-cli/brain/ffa12466-12ee-46b3-9d16-60822819a85c/Byte_Level_BPE_Slides.pdf)
- **Code pairing:** [cleaning.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/cleaning.py), [dedup.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/dedup.py), [modal_app.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/modal_app.py)
- **Metrics:** [phase1_clean.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase1_clean.json), [phase2_dedup.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase2_dedup.json), [phase3_tokenizer.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase3_tokenizer.json) (`4.89` vs GPT-2 `4.06 chars/tok`, `+20.4%`)

### Phase C — Pretraining, Perplexity & Decoding (`slm from scratch`)
- [ ] `20` (S3): Pretraining 125M SLM
- [ ] `21` (S3): Perplexity score intuition
- [ ] `22` (S3): Sampling techniques (greedy, temperature, top-p, repetition penalty)
- **Code pairing:** [train.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/train.py)
- **Metrics:** [phase5_metrics.jsonl](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase5_metrics.jsonl) (Ep 1 `15.97` → Ep 2 `14.48` val PPL across `3.26B` tokens seen)

### Phase D — SFT & Instruction Tuning (`slm from scratch`)
- [ ] `23` (S4): Fine-tuning the SLM (`-100` loss masking, chat templates, packing vs padding)
- [ ] `24` (S4): LoRA *(contrast with our full-parameter SFT on a 125.8M model)*
- **Code pairing:** [post_common.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/post_common.py), [local_gen_data.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/local_gen_data.py), [post_train_workers.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/post_train_workers.py) (`sft_ddp_worker`)
- **Metrics:** [phase6_sft_data.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase6_sft_data.json), [phase6_sft_train.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase6_sft_train.json) (`val_loss 0.9302`, `val_ppl 2.535`, `9.99%` refusal cap)

### Phase E — RL, Alignment & Preference Optimization (`slm from scratch` + `RL Bootcamp`)
- [ ] SLM `25–27` (S5): RLHF, RLAIF, DPO & preference data prep
- [ ] RL Bootcamp **Week 4**: Policy Gradient Methods (REINFORCE, baseline, actor-critic)
- [ ] RL Bootcamp **Weeks 5–6**: RLHF From Scratch (Bradley-Terry RM, KL penalty, PPO clipping)
- [ ] RL Bootcamp **Week 7**: Build a Reasoning Model *(verify if DeepSeek-style group-normalized GRPO is covered; we'll fill any gap in Track 2)*
- **PDF reference:** `Teaching-Small-Models-to-Prefer.pdf` (in [slm_assets](file:///C:/Users/mesun/Desktop/slm_assets))
- **Code pairing:** [post_train_workers.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/post_train_workers.py) (`dpo_worker`, `grpo_worker`, `rlaif_ppo_worker`), [local_gen_data.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/local_gen_data.py) (`judge_rl`)
- **Metrics:** [phase7_curation.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase7_curation.json), [phase7a_dpo.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase7a_dpo.json), [phase7b_grpo.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase7b_grpo.json), [phase7c_rlaif.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase7c_rlaif.json)

### Phase F — RAG, RAFT, Evals & Inference (`slm from scratch`)
- [ ] `28` (S6): RAG, RAFT, and evaluation hygiene
- [ ] `30–33` (S7) + `inference`: Prompt prefill, KV cache, GQA, speculative decoding, continuous batching, PagedAttention *(note: `#29` is skipped in your folder)*
- [ ] `34, 36` (S8): Cloud/edge deployment & capstone
- **Code pairing:** [post_modal.py](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/post_modal.py) (`build_and_train_raft_remote`, `eval_models_remote`), [COURSE_GOTCHAS.md](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/docs/COURSE_GOTCHAS.md)
- **Metrics:** [phase8_raft_data.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase8_raft_data.json) (`18.94%` no-golden), [phase8_raft_train.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase8_raft_train.json), [phase9_evals.json](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/analytics/phase9_evals.json)

---

## Track 2: Gaps We Will Teach Together (Not Fully in Videos)

- [ ] **Gap 1 — MinHash + Banded LSH & Decontamination Math**
  - Jaccard similarity → MinHash permutations → banding S-curve `1 - (1 - s^r)^b`
  - Why our vectorized `4×8` NumPy LSH indexed `2,298,005` docs in `12.2s` (after `datasketch` stalled `>15 min`)
  - 13-gram benchmark decontamination (`637,381` eval 13-grams → `173` docs stripped) & strict `blake2b(doc_id)` 4-pool isolation (`A_sft`, `B_rl`, `C_val`, `D_eval` + `112` cross-pool overlaps caught & stripped)
- [ ] **Gap 2 — Llama Architecture Blocks & Exact Parameter Count**
  - Why `RMSNorm` replaced `LayerNorm` (no mean-centering / bias)
  - Why `SwiGLU` replaced `GELU` (`gate * silu(up) -> down`, parameter parity vs `4d` MLP)
  - Tied input/output embeddings (`16,384 × 768` saved = `~12.6M` params)
  - Exact hand-count check → **`125,848,320` params**
- [ ] **Gap 3 — Distributed Pretraining Systems & Cloud Economics**
  - `8×H100` DDP gradient all-reduce, `dist.barrier()` after eval, `bfloat16` vs `fp16` (no GradScaler needed), grad accumulation, AdamW `(0.9, 0.95)`, cosine LR `6e-4 → 6e-5`, Chinchilla ratio (`~26 tok/param`)
  - Why inner-loop GPU timing (`$8.85` / `$8.94`) differs from Modal's billed ledger (`$10.09` / `$10.02` per epoch, **`$23.33` total**): container startup/CPU/teardown overhead
- [ ] **Gap 4 — Alignment Derivations & Real Evaluation Gotchas**
  - Closed-form DPO loss, implicit reward `β log(π / π_ref)`, why `DPO` needs no RM or rollouts
  - `GRPO` vs `PPO`: group-normalized advantage `(r - mean) / std` eliminates the critic network
  - Bradley-Terry RM loss & why our RM hit `100%` val pairwise acc (`n=34`, easy synthetic contrast negatives!)
  - Position-bias flips in LLM-as-a-judge (`47.9%` flips dropped in `judge_rl`!)
  - Over-refusal trap (`9.99%` SFT cap vs `18.94%` RAFT no-golden → `0.925` recall / `0.841` precision)
  - Alignment tax (`base` raw val PPL `23.81` → `sft` `28.93`, `raft` `28.38`)
  - Why `kv_speedup_x ≈ 1.0×` on `H100` at `batch=1, seq=128, gen=64` (kernel-launch bound, not compute bound!)

---

## Track 3: Real Numbers Anchor Sheet (For Interviews)

| Fact / Metric | Measured Value |
|---|---|
| Model parameters | **`125,848,320`** (tied embeddings, `12L/768d/12h`, `16,384` vocab, `1,024` ctx) |
| Corpus packed tokens | **`1,630,032,896` train** + **`16,474,112` val** (`0%` padding waste) |
| Custom tokenizer gain | **`4.89 chars/tok`** vs GPT-2 `4.06` (**`+20.4%`**) |
| Dedup & decontam | `2,298,005` docs in `12.2s`; `1,100` near-dups, `80` exact, `173` eval-contam removed |
| Pretrain curve | Ep 1 `15.97` → Ep 2 **`14.48`** val PPL (`3.26B` tok seen, `~1.80M tok/s` on `8×H100`) |
| Exact Modal spend | **`$23.33`** (`$1.05` Dec 25 + `$22.28` Dec 26; `$0.00` card charge, `$4.67` under `$28` cap) |
| `base → sft` grounding | **`72.29% → 97.69%`** numeric grounding (`+25.4 pp`), avg tokens `107.8 → 15.0` |
| `base → sft` refusal F1 | **`0.000 → 0.915`** (`raft` highest recall **`0.925`**) |
| RL judge position bias | **`47.9%`** swapped-order flips dropped in `judge_rl` (`34` disagreed / `71` non-tied) |
| `grpo` reward gain | **`0.7348 → 0.8738`** (`+18.9%` first-5 → last-5 steps) |
| `dpo` val reward acc | **`82.61%`** (`n=23`, margin `+0.0411`) |
| `rlaif` RM / PPO | RM `100.0%` (`n=34`, easy contrasts); PPO `240/240` steps (`$0.08`) |
| `judge_eval` win rates | `sft` beats `base` (**`10.0% ± 5.1%`**, sig.); vs `sft` (`n=60`): `rlaif 52.5% ± 3.6%`, `raft 51.7% ± 4.0%`, `grpo 50.8% ± 1.6%`, `dpo 50.0% ± 2.3%` *(all non-sig.; 54–59 ties/60, 30/30 unanswerable ties)* |

---

## Track 4: Interview Mock Drills (After Walkthrough)
- [ ] **Drill 1:** Walk me through your architecture from raw text bytes to next-token probabilities.
- [ ] **Drill 2:** How did you guarantee zero train/test contamination and zero SFT↔RL leakage?
- [ ] **Drill 3:** Why did your custom 16K tokenizer beat GPT-2's 50K tokenizer on medical text?
- [ ] **Drill 4:** Compare SFT, DPO, GRPO, and RLAIF/PPO — when did each help or stay flat on a 125.8M model?
- [ ] **Drill 5:** What failed or surprised you? *(Use real bugs/findings: lowercased PubMed swap, `datasketch` stall, `133,851` truncated shard, `47.9%` judge flips, `kv_speedup_x ≈ 1.0×` on H100, alignment tax, closed-book fact limits.)*
- [ ] **Drill 6:** How would you scale this to `1B` params or deploy it in production safely?

---

## Live HF Models (6/6)
- `Sunny8804/slm-125m-bio-base`
- `Sunny8804/slm-125m-bio-sft`
- `Sunny8804/slm-125m-bio-dpo`
- `Sunny8804/slm-125m-bio-grpo`
- `Sunny8804/slm-125m-bio-rlaif`
- `Sunny8804/slm-125m-bio-raft`
