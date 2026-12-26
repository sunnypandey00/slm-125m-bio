# Remaining Pipeline Specification (Phases 4b → 10)

Companion to [MASTER_PLAN.md](file:///C:/Users/mesun/Desktop/slm_assets/my-slm/docs/MASTER_PLAN.md). Exact module interfaces, hyperparameters, data schemas, cost caps, and telemetry outputs for every remaining phase.

---

## Step A1 — Finish Last 2 Tokenize Shards (`modal_app.py`)

Before running `tokenize`, add a skip guard inside `tokenize_shard` so the 14 completed `.bin` files on `/data/tokens/{train,val}/` are never recomputed:

- Target remaining shards: `pubmed-articles-000.bin`, `pubmed-articles-002.bin`
- Existing completed shards: `med-textbooks` (2/2), `pubmed-abstracts` (6/6), `fineweb-edu` (4/4), `pubmed-articles` (001, 003)
- Safe approach: read existing shard stats from file byte sizes (`bytes // 2 // 1024` windows) when both `train` and `val` files exist and are non-empty, and pass the full 16 shard dicts into `write_token_index`.
- Expected output:
  - `/data/tokens/index.json`
  - `/data/analytics/phase4_tokenize.json`
  - Projected: `~1.63B` train tokens, `~16.5M` val tokens (`~77%` Bio / `~23%` Edu, `0%` padding waste)

---

## Phase 6 — Grounded Biomedical SFT (`Sunny8804/slm-125m-bio-sft`)

### Strict 4-Pool Disjoint Data Partition (Prevents Course Mistake #1!)
> **Lesson from Session 6 transcript (`p.1007`, `0:50:03`):** The lecturer's DPO/PPO showed near-zero gain over SFT because his agent accidentally generated SFT and DPO data in parallel and leaked the DPO prompts into SFT!

Before generating **any** post-training data, partition all sampled corpus chunks deterministically by `blake2b(doc_id)` hash into **4 strictly disjoint pools** (verified by an automated `assert` checking zero `doc_id` and zero 13-gram overlap across pools):
- **Pool A (`SFT / RAFT` — 65%):** Grounded Q&A + True RAFT training only
- **Pool B (`RL / DPO / GRPO / RLAIF` — 20%):** Preference triplets & GRPO rollouts (**NEVER** seen in SFT!)
- **Pool C (`Val` — 7.5%):** Checkpoint selection & Reward Model validation
- **Pool D (`Final Eval` — 7.5%):** Strictly frozen test set (plus `PubMedQA` / `MedMCQA`)

### Modules to Create
- `sft_data.py` — deterministic chunking, biomedical prompt/JSON schema, parsing, faithfulness filter, chat renderer
- `sft_train.py` — DDP full fine-tune worker (loads `base/` **read-only**, saves only to `/data/checkpoints/sft/`)

### Exact Chat Template (Single Source of Truth — Identical for Train & Inference)
```text
<|bos|><|system|>
You are a biomedical assistant. Answer the question using ONLY the provided context. If the answer is not contained in the context, say you do not have enough information to answer.<|eos|>
<|user|>
<context>
{context}
</context>

Question: {question}<|eos|>
<|assistant|>
{answer}<|eos|>
```
- **Loss masking:** every token up to and including `<|assistant|>\n` receives label `-100`. Cross-entropy is computed **only** on `{answer}<|eos|>` (`~7–10%` of tokens).

### Data Recipe & Filtering
- Sample `3,500` clean chunks (`1,500` chars each, `500` min) stratified across:
  - `pubmed-articles`: 50% (`1,750` chunks)
  - `pubmed-abstracts`: 35% (`1,225` chunks)
  - `med-textbooks`: 15% (`525` chunks)
- Teacher LLM: **TBD** (decide before running Phase 6, with exact cost preview first; structured JSON output, parallel batches).
  - Per chunk: **4 answerable** (dosage, mechanism, study outcome, definition, numerical stats) + **1 unanswerable refusal**.
- Quality gates:
  1. Format gate (`8 <= len(q) <= 400`, `3 <= len(a) <= 800`)
  2. Faithfulness gate (content-word overlap `>= 0.50` with context for answerable items)
  3. Exact dedup (`blake2b` on normalized question + answer)
  4. **13-gram decontamination** against `qiaojin/PubMedQA` (`pqa_labeled`) & `openlifescienceai/medmcqa` (`validation` + `test`)
  5. **Cap refusals at `10%`** (prevents over-refusal; course measured `18%` → over-refusal, `10%` → balanced)
- Split: deterministic **95% train / 5% val** (`~14K` train / `~750` val).

### Training Hyperparameters
| Knob | Value |
|---|---|
| Base | `/data/checkpoints/base/` (read-only) |
| Hardware | `4×H100` DDP (`bf16`) |
| Epochs | `4` |
| LR schedule | `5e-5 → 5e-6`, cosine + 3% warmup |
| Optimizer | AdamW `(0.9, 0.95)`, `wd=0.01`, grad clip `1.0` |
| Est. Cost | Data `~$0.80–$1.20` (Gemini API) + Train `~$0.45` (GPU) |

### Telemetry Output: `analytics/phase6_sft.json`
```json
{
  "chunks_sampled": 3500,
  "raw_pairs": 0,
  "drops": {"format": 0, "faithfulness": 0, "exact_dup": 0, "contaminated": 0, "refusal_cap": 0},
  "clean_records": 0,
  "train_count": 0,
  "val_count": 0,
  "refusal_share_pct": 10.0,
  "avg_tokens_per_record": 0,
  "learned_token_pct": 0.0,
  "epochs": 4,
  "steps": 0,
  "loss_curve": [],
  "val_loss": 0.0,
  "val_ppl": 0.0,
  "usd_data": 0.0,
  "usd_train": 0.0
}
```

---

## Phase 7 — Preference Post-Training (`rl_data.py` + 3 Branches)

Based directly on `Teaching-Small-Models-to-Prefer.pdf` (`Ch. 4–11`) and `Links_28.txt`.

### Shared Dataset: `/data/rl/prefs.jsonl` (`~1,000` triplets)
Row format:
```json
{"prompt": "...", "context": "...", "chosen": "...", "rejected": "...", "source": "rlaif|contrast", "passage_id": "..."}
```
1. **Prompts (`1,000`):** 70% biomedical passage Q&A (held out from SFT train chunks!) + 30% adversarial (absent dosage/outcome/p-value).
2. **On-policy sampling:** 2 completions per prompt from `slm-125m-bio-sft` at `temperature=0.8`.
3. **Position-swapped AI judge (model TBD):** sees passage + both responses in **both `(A,B)` and `(B,A)` orders**. Keep only unambiguous agreements; drop ties/flips to eliminate position bias.
4. **Synthetic contrast pairs (~25–30%):** corrupt verified good answers with:
   - wrong number / dosage / percentage (e.g., `12%` → `21%`, `mg` → `g`)
   - inverted finding (`increased` → `decreased`, `significant` → `not significant`)
   - missed refusal on unanswerable question
5. **Filters:** length balance (`|len(chosen)-len(rejected)| / max_len <= 0.4` where applicable), exact dedup, 13-gram decontam vs eval sets.

### Branch 7A — DPO (`dpo_train.py` → `Sunny8804/slm-125m-bio-dpo`)
- Networks: policy (trainable from SFT) + reference (frozen SFT)
- Loss: `-log σ( β * [ (log π(y+|x) - log π_ref(y+|x)) - (log π(y-|x) - log π_ref(y-|x)) ] )`
- Hyperparams: `β=0.1`, `lr=5e-6`, `1 epoch`, cosine + 5% warmup, grad clip `1.0`
- Hardware / Cost: `1×H100` (or `1×A100`), ~5–10 min, **`~$0.50–$0.80`**
- Metrics: `dpo_loss`, `chosen_reward`, `rejected_reward`, `reward_margin`, `reward_acc`

### Branch 7B — GRPO (`grpo_train.py` → `Sunny8804/slm-125m-bio-grpo`)
- Networks: policy + frozen SFT ref (**no value network!**)
- Group size: `G=4` (or `8`) completions per prompt, relative advantage `(r_i - mean(r)) / (std(r) + 1e-6)`
- **Deterministic Verifiable Reward Function (`0.0 → 1.0`):**
  1. **Numeric grounding (`0.4`):** fraction of numbers/percentages/dosages in response that appear verbatim in context
  2. **Refusal accuracy (`0.3`):** full credit for refusing when `answerable=false`, penalty for refusing when `answerable=true`
  3. **Exact/label match (`0.2`):** on yes/no/maybe prompts (like PubMedQA-style synthetic items)
  4. **Conciseness & format (`0.1`):** valid stop before `max_new_tokens`, no repetition loops
- KL penalty coefficient: `0.04`, `lr=3e-6`, **`~$1.50–$2.50`**

### Branch 7C — RLAIF / PPO (`rlaif_train.py` → `Sunny8804/slm-125m-bio-rlaif`)
- Step 1: Clone SFT backbone, swap LM head for scalar **Reward Head**, train with **Bradley-Terry loss** `-log σ(r(x, y+) - r(x, y-))` on `prefs.jsonl`. Log held-out **pairwise accuracy**.
- Step 2: PPO loop (policy + frozen ref + reward model + value head) with **KL leash** (`kl_coef=0.05–0.10`), clipped surrogate objective, max `200–400` steps.
- Est. Cost: **`~$1.50–$2.50`**

### Telemetry Output: `analytics/phase7_alignment.json`
- Stores curation funnel (`prompts`, `swapped_agreements`, `swapped_drops`, `contrast_added`, `final_triplets`, length stats) + per-branch training curves, reward margins, RM pairwise accuracy, KL divergence, and USD spend.

---

## Phase 8 — True RAFT (`raft_data.py` → `Sunny8804/slm-125m-bio-raft`)

Zero extra teacher API calls — reshapes the ~15K Phase 6 SFT pairs:
- Context format:
  - `80%` records: **1 golden passage + 3 hard distractor passages** (same source/domain, lexical similarity `0.15–0.70`, overlap gate `< 0.75` to prevent accidental second golden), golden slot **uniformly randomized** across `[0, 1, 2, 3]`
  - `20%` records: **4 distractors, no golden** → target answer is a refusal
- Context budget: hard-truncated to fit total prompt + answer inside **`1,024` tokens**
- Train starting from `slm-125m-bio-sft` (or `dpo`), 2 epochs, `lr=2e-5`, **`~$0.80–$1.20`**
- Telemetry: `analytics/phase8_raft.json`

---

## Phase 9 — Automated Evaluation Suite (`eval_suite.py`)

Evaluates **all checkpoints** (`base`, `sft`, `dpo`, `grpo`, `rlaif`, `raft`) on strictly held-out data never seen during training:

| Metric | Dataset | Statistical Rigor |
|---|---|---|
| **Val Perplexity** | Packed `val` split (`~16.5M` tok) | Exact mean cross-entropy |
| **PubMedQA Accuracy** | `qiaojin/PubMedQA` `pqa_labeled` (`n=1,000`) | Accuracy + 95% CI |
| **MedMCQA Accuracy** | `openlifescienceai/medmcqa` `validation` (`n=4,183`) | 4-way accuracy (random = 25%) |
| **Numeric Grounding %** | `n=200` number-heavy held-out passages | Exact regex extraction vs context |
| **Refusal P / R / F1** | `n=100` answerable + `n=100` unanswerable | Precision, recall, F1 |
| **Pairwise Win Rate** | `n=150` prompts vs SFT (position-swapped judge!) | Win / tie / loss + **95% CI (`1.96 × sd × √(2/n)`)** + p-value |
| **Length Bias Check** | All eval completions | Mean tokens per model vs SFT |
| **Inference Benchmark** | Fixed 256-tok prompt, 128 new tokens | Prefill TTFT (ms), decode tok/s, peak RAM/VRAM (KV cache on vs off) |

### Telemetry Output: `analytics/phase9_evals.json`
Single master leaderboard consumed directly by the Cloudflare Pages dashboard.

---

## Phase 10 — Release & Model Cards (`hf_push.py`)

Repositories under `Sunny8804`:
- `Sunny8804/slm-125m-bio-base`
- `Sunny8804/slm-125m-bio-sft`
- `Sunny8804/slm-125m-bio-dpo`
- `Sunny8804/slm-125m-bio-grpo`
- `Sunny8804/slm-125m-bio-rlaif`
- `Sunny8804/slm-125m-bio-raft`
- `Sunny8804/slm-125m-bio-space` (free CPU FastAPI/Gradio inference backend)

Every repo receives an auto-generated `README.md` model card containing: architecture table, corpus mix & decontamination audit, training recipe & cost, eval table with 95% CIs, honest `125M` limitations + **"not medical advice"** disclaimer, and copy-paste `transformers` inference snippet.
