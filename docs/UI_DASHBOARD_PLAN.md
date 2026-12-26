# Unified Portfolio Web App & Inference Space Plan

Build **once** after all training + eval runs finish, so every number, chart, completion, and checkpoint dropdown option is **100% live and real**.

---

## Architecture (`$0` Monthly Forever)

```text
Recruiter Browser
   │
   ▼
[Single Cloudflare Pages App — Next.js Static + Tailwind + Recharts] ($0, unlimited bandwidth)
   ├── Static/build-time data from analytics/*.json (instant load, zero cold start)
   └── Live Playground POST /generate ──────────────────┐
                                                        ▼
                                  [Hugging Face Space — Free CPU Tier]  ($0)
                                    FastAPI server loading checkpoints
                                    on-demand from Sunny8804/slm-125m-bio-*
                                    (~250 MB fp16 / ~500 MB fp32 in RAM)
```

### Why This Beats Multi-Site Layouts
- **One link** on your resume, LinkedIn, and GitHub.
- Instant load for charts/architecture/costs even if the HF Space is waking up.
- Live inference with **real checkpoint switching** across every stage you built.

---

## Directory Layout (Created Later After Training)

```text
my-slm/
├── web/                        # Next.js static export (Cloudflare Pages)
│   ├── public/data/            # Copied analytics/*.json from training runs
│   ├── src/app/
│   │   ├── page.tsx            # Overview / Executive Summary
│   │   ├── playground/page.tsx # Chat UI + checkpoint dropdown + compare mode
│   │   ├── data/page.tsx       # Cleaning funnel, dedup, decontam, tokenizer
│   │   ├── training/page.tsx   # Loss/PPL curves, RL rewards, eval leaderboard
│   │   └── architecture/page.tsx # 125.8M param explorer + cost ledger
│   └── src/components/         # Reusable charts, stat cards, nav, badge chips
└── hf-space/                   # FastAPI inference Space (deployed to HF)
    ├── app.py                  # LRU-cached model loader + /generate + /health
    ├── requirements.txt        # torch, transformers, fastapi, uvicorn
    └── README.md               # HF Space metadata (sdk: docker)
```

---

## Visual Design Direction

- **Design Skill:** Load and follow the installed **Hallmark** skill (`C:\Users\mesun\.agents\skills\hallmark\SKILL.md`) before building `web/` so every page looks intentionally designed, not templated.
- **Aesthetic:** Crisp scientific research-lab interface (clean off-white or refined charcoal dark mode toggle, generous whitespace, high-contrast typography, subtle borders — zero neon-slop or clutter).
- **Typography:** Clean sans UI (`Inter` or `Geist`) + monospace (`JetBrains Mono`) for metrics, formulas, token counts, and model completions.
- **Persistent Top Bar:** Project mark (`SLM-125M-Bio`) · 5 clean nav links (`Overview`, `Playground`, `Data`, `Training`, `Architecture`) · compact icons linking to **GitHub** & **Hugging Face**.
- **Honesty Banner (subtle):** *"Research & engineering showcase — 125M model trained from scratch. Not medical advice."*

---

## Page-by-Page Specification

### 1. Overview (`/`)
- **Hero KPI Strip (6 cards):** `125.8M` params · `~1.63B` train tokens · `+20.4%` tokenizer gain · Best Val PPL · Best Win Rate vs SFT · Total `$` Spend
- **Interactive Pipeline Strip:** `Data → Clean → Dedup → Tokenizer → Pretrain → SFT → DPO / GRPO / RLAIF → RAFT → Eval` (clickable pills highlighting what each stage did + cost + time)
- **Quick Showcase:** Side-by-side preview card comparing one real biomedical prompt across `Base` vs `SFT` vs `DPO/GRPO`, plus CTA buttons (`Try Live Playground`, `View Analytics`).

### 2. Live Playground (`/playground`)
- **Single-Model Mode + Side-by-Side Compare Toggle**
- **Checkpoint Dropdown:**
  - `slm-125m-bio-base` *(raw completer — hides `<context>` wrapper, clearly labeled!)*
  - `slm-125m-bio-sft` *(grounded Q&A)*
  - `slm-125m-bio-dpo` *(preference-aligned)*
  - `slm-125m-bio-grpo` *(verifiable-reward aligned)*
  - `slm-125m-bio-rlaif` *(PPO + reward model)*
  - `slm-125m-bio-raft` *(distractor-robust RAG reader)*
- **Controls Drawer:**
  - Optional `<context>` passage input (with 4 one-click curated biomedical test presets: *drug mechanism*, *trial statistics*, *pathology*, *unanswerable refusal test!*)
  - `temperature` (`0.0–1.2`), `top_p` (`0.1–1.0`), `max_new_tokens` (`32–256`)
- **Telemetry Strip per Generation:** `TTFT (ms)` · `decode tok/s` · `output tokens` · `numeric grounding check badge` (live client-side regex verifying numbers appear in context!)
- **Graceful Cold-Start UX:** health ping + friendly "Waking CPU Space (~15–30s)…" indicator.

### 3. Data & Tokenizer Analytics (`/data`)
Data bindings: `phase0_local_probe.json`, `phase1_clean.json`, `phase2_dedup.json`, `phase3_tokenizer.json`, `phase4_tokenize.json`
- **Source Mix Chart:** target vs realized `%` tokens (stacked bar / donut)
- **Cleaning Funnel:** streamed → kept → deduped → decontaminated → final packed tokens, with **drop-reason breakdown table** (`too_short`, `repetitive`, `non_english`, `boilerplate_lines`, `PMC markup stripped`)
- **Decontamination Audit Card:** `637,381` eval 13-grams (`PubMedQA` + `MedMCQA`), `172` stripped docs by source, **`2.30M` docs LSH-indexed in `12.2s`**
- **Tokenizer Compression Chart:** grouped bar chart comparing **Our 16K BPE (`4.89 cpt`)** vs **GPT-2 50K (`4.06 cpt`)** across real clinical sentences + exact round-trip check badges

### 4. Training & Alignment Analytics (`/training`)
Data bindings: `phase5_metrics.jsonl`, `phase5_samples.jsonl`, `phase6_sft.json`, `phase7_alignment.json`, `phase8_raft.json`, `phase9_evals.json`
- **Pretraining Curves (interactive zoom/hover):** `train_loss` & `val_ppl` vs `tokens_seen` (with Epoch 1 / 2 markers), cosine `lr` schedule, `grad_norm`, `tokens_per_sec`
- **Qualitative Evolution Slider:** drag step slider (`500 → final`) to watch the exact same 3 biomedical prompts evolve from gibberish to fluent clinical prose
- **Post-Training Section:** SFT loss-masking breakdown (`~7–10%` learned tokens), DPO reward margin curve, GRPO verifiable reward curve, Reward Model pairwise accuracy
- **Evaluation Leaderboard (with 95% Error Bars!):** sortable table + horizontal bar chart comparing all checkpoints on: `Val PPL`, `PubMedQA`, `MedMCQA`, `Numeric Grounding %`, `Refusal F1`, `Win Rate vs SFT (±95% CI)`, `Avg Output Length`, `Decode tok/s`

### 5. Architecture & Cost Breakdown (`/architecture`)
- **Interactive 125.8M Parameter Breakdown:** visual bar/stacked breakdown (`12.58M` tied embeddings vs `12 × 9.44M` transformer blocks → `Q/K/V/O` attention vs `gate/up/down` SwiGLU vs `RMSNorm`), showing exact hand-calculated equations (`16,384 × 768 = 12,582,912`, etc.)
- **Config Spec Card:** `LlamaConfig` JSON + reproducibility notes (random seed, `uint16` packing, `bf16` DDP, `1024` ctx)
- **Phase-by-Phase Cost Ledger:** exact Modal CPU + GPU seconds, GPU type, USD spend per phase vs budget cap (`$28` Month 1 + `$30` Month 2)
- **Inference Optimization Chart:** eager vs KV-cache TTFT & decode tok/s

---

## HF Space Backend Spec (`hf-space/app.py`)

- Endpoints:
  - `GET /health` → `{"status": "ok", "loaded_models": [...]}`
  - `GET /models` → list of available checkpoints + metadata (chat vs completion format, availability flag)
  - `POST /generate` → `{model_id, prompt, context, temperature, top_p, max_new_tokens}` → `{text, prompt_tokens, completion_tokens, ttft_ms, total_ms, tok_per_sec}`
- **LRU Cache (`max=2` models in RAM)** so free 16GB CPU Space never OOMs while keeping frequent comparisons fast.
- **Safety / Guardrails:** input length cap (`1,024` tokens), `max_new_tokens` cap (`256`), CORS enabled strictly for the Cloudflare Pages (`*.pages.dev` / custom) domain + `localhost:3000`, request timeout protection.
- **Exact prompt parity:** uses the exact same `render_prompt()` format as `sft_data.py` so train/inference templates never drift.

---

## Deployment Checklist (When Ready)
1. Copy final `my-slm/analytics/*` → `my-slm/web/public/data/`.
2. Configure `next.config.mjs` with `output: "export"` and `images: { unoptimized: true }` for clean Cloudflare Pages static builds.
3. Push `hf-space/` to `Sunny8804/slm-125m-bio-space` and verify `/health` + `/generate`.
4. Set `NEXT_PUBLIC_API_URL` in Cloudflare Pages build env → deploy `my-slm/web/` (`out/` directory, `$0`, unlimited bandwidth).
5. Smoke-test all 5 pages + dropdown switching + Compare mode on desktop and mobile.
6. Add the live Cloudflare Pages URL to your GitHub README, every Hugging Face model card, and your resume!
