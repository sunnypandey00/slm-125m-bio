# Course Transcript Audit — Real Gotchas & Safeguards

Extracted by scanning **all 7 live session transcripts** (`p.845–1048`, ~203 pages) in [Vizuara-SLM-Bootcamp-Book.pdf](file:///C:/Users/mesun/Desktop/slm_assets/Vizuara-SLM-Bootcamp-Book.pdf).

| # | Session & Timestamp | Mistake / Lesson From the Course | How Our Pipeline Prevents It |
|---|---|---|---|
| **1** | **S6 `0:50:03–0:52:32`** | **DPO/PPO leakage into SFT:** Parallel agent generation leaked DPO data into SFT → near-zero gain on both `125M` and `500M`. | Strict **4-pool `blake2b(doc_id)` disjoint split** (SFT / RL / Val / Eval) + automated zero-overlap `assert` (doc ID + 13-gram). |
| **2** | **S6 `0:47:53`, `0:52:32`** | **Skipping RAFT before RAG:** Plain SFT + RAG only nudged LLM-judge score `4.87 → 5.13`. | Phase 8 **True RAFT** (`1 golden + 3 distractors + 20% no-golden`, shuffled slot) before hooking up RAG. |
| **3** | **S6 (Refusal notes)** | **Over-refusal trap:** Too many refusal examples caused the model to emit the same canned refusal on answerable queries. | Cap SFT refusals at **`10%`** (course found `18%` over-refused, `10%` balanced). |
| **4** | **S5 `1:59:58`** | **Blind single LLM-as-judge:** Judge gave `0/10` to a valid answer when it lacked full ground-truth evidence. | Pass exact source passage to judge, run **position-swapped `(A,B)` & `(B,A)`** (drop flips), AND pair with deterministic metrics (numeric grounding %, refusal F1, `PubMedQA`, `MedMCQA`, **95% CIs**). |
| **5** | **S6 `1:07:56`** | **Paying for a diverging pretrain:** ~95% of spend is pretraining; abort early if `val_loss` climbs. | `train.py` evals every `500` steps + `best_ppl` overwrite guard + hard `--max-usd` cap. |
| **6** | **S6 `2:16:19`, S8 `1:46:02`** | **Keep `fineweb-edu` out of domain SFT/evals:** Only sample domain corpora for QA synthesis and scoring so domain gains aren't diluted/misattributed. | Phase 6–9 sample strictly from `pubmed-articles`, `pubmed-abstracts`, `med-textbooks` (plus `PubMedQA` & `MedMCQA`). |
| **7** | **S4 `1:18:30`, S6 `2:16:19`** | **Never use frontier Pro/Opus APIs for bulk QA generation:** One live workshop blew `$6,000` in 1 hour on API tokens. | Teacher/judge model **TBD** (decide before Phase 6/7 with exact cost preview first). |
| **8** | **S4 `0:30:06`** | **`125M` factual slips:** Small models nail register & format but misquote numbers (`11%` vs `12%`). | Track **exact numeric grounding %** in Phase 9 + display honest disclaimer on HF cards & UI. |
| **9** | **S3 `0:36:54`** | **Don't download raw corpora:** Multi-TB storage & slow transfers blow cost/time. | Already streamed parquet shards directly (`Phase 1` finished in `5m 01s`). |
| **10** | **S3 `2:36:06`** | **Check HF token role (`write` vs `read`) before training finishes.** | Already verified: `HF_AUTH: OK user=Sunny8804 role=write`. |
| **11** | **S8 `1:30:29`, `1:37:05`** | **Serving UX bugs:** Missing sample prompts & accidentally leaving `max_new_tokens=1`. | `UI_DASHBOARD_PLAN.md` includes 4 one-click biomedical test presets + explicit `max_new_tokens` slider (`32–256`, default `128`). |
| **12** | **S3 `1:00:48`** | **Perplexity `< 10` ≠ smart assistant:** PPL only measures next-token fit on your corpus; pair with downstream evals. | Phase 9 tracks PPL **and** `PubMedQA`, `MedMCQA`, numeric grounding, refusal F1, and pairwise win rate. |
| **13** | **S2 `2:18:13`** | **Byte-level BPE advantage:** Typos/rare medical terms never hit `<UNK>`—they split into bytes (slight fertility hit, zero lost info). | Already trained custom `16,384` byte-level BPE (`4.89 cpt` vs GPT-2's `4.06`). |
| **14** | **S4 `2:26:11`** | **Cheap cross-account Volume copy:** Moving artifacts uses CPU only; only GPU is expensive. | Keep clean modular `/data/` layout so artifacts are always portable. |
| **15** | **S6 `1:14:46` / S3 `2:09:26`** | **Doc vs reality drift:** His `plan.md` said `70/20/10`, actual corpus was `40/40/20` — always document real measured numbers. | Our `/data/analytics/*.json` logs real measured numbers directly into the UI & model cards. |
| **16** | **S6 (Judge bias)** | **Judge rewarding lazy refusals:** Model got high scores for saying *"I don't have enough info"* even on answerable questions! | Report **answerable accuracy/grounding** separately from **unanswerable refusal F1** so lazy refusals never inflate win rate. |
| **17** | **S6 (`0:25:48`)** | **RAFT `20%` no-golden still over-refused:** Lecturer explicitly noted cutting RAFT refusals from `20%` down to `5–10%`. | Tuned `post_modal.py::build_and_train_raft_remote` to **`10%` no-golden refusals** (`0.10`). |
| **18** | **S8 (Deploy)** | **Special tokens & `<context>` tags leaking into UI output.** | Enforce `skip_special_tokens=True` + strip `<\|...\|>` tags in HF Space server. |
| **19** | **S8 (`1:029`)** | **Stream tokens instead of blocking:** Streaming makes even CPU inference feel snappy to recruiters. | Note streaming response (SSE / readable stream) for HF Space `app.py` + Playground UI. |

*(Minor transcript notes skipped: whiteboard drawing typo on RoPE `S1 1:32:17`, token-ID copy typo `S1 0:58:48`, and wrong Modal URL shared live `S5 1:13:49`.)*
