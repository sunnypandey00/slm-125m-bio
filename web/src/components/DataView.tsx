import { BpeTokensSvg } from "./BpeTokensSvg";
import { DataFunnelSvg } from "./DataFunnelSvg";
import type { SlmData } from "../types";

export function DataView({ data }: { data: SlmData }) {
  const bySrc = data.data.phase4_by_source;
  const pc = data.data.post_curation;
  const order = ["pubmed-articles", "pubmed-abstracts", "fineweb-edu", "med-textbooks"];
  const fills = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-ref)"];
  const labels: Record<string, string> = {
    "pubmed-articles": "PubMed Central full papers",
    "pubmed-abstracts": "PubMed abstracts",
    "fineweb-edu": "fineweb-edu (pretrain only)",
    "med-textbooks": "MedRAG textbooks",
  };

  let offset = 0;
  const segments = order.map((k, idx) => {
    const share = bySrc[k]?.share_pct ?? 0;
    const seg = { key: k, share, start: offset, fill: fills[idx], label: labels[k], tokM: (bySrc[k]?.train_tokens ?? 0) / 1e6 };
    offset += share;
    return seg;
  });

  const funnel = [
    { label: "Streamed documents", val: 2800725, note: "4 public corpora" },
    { label: "Deterministic cleaning", val: 2758314, note: "2,038 boilerplate stripped" },
    { label: "LSH + exact dedup", val: 2757134, note: "1,100 near-dups (12.2 s)" },
    { label: "13-gram decontam", val: 2756961, note: "173 benchmark overlaps removed" },
  ];

  const postSplits = [
    { split: "Stage 1: Instruct", train: pc.instruct_train, val: pc.instruct_val, note: "6 balanced format tasks" },
    { split: "Stage 2: QA-SFT", train: pc.sft_train, val: pc.sft_val, note: "18K closed-book + 2K grounded" },
    { split: "Stage 3: RL Preferences", train: pc.prefs_total, val: pc.rl_prompts, note: `${pc.prefs_swap_pct}% MedGemma-2 swap agreement` },
    { split: "Stage 4: Multi-doc RAFT", train: pc.raft_train, val: pc.raft_val, note: "1 gold + 3 distractors, 10% no-gold" },
  ];

  const bpeRows = data.data.phase3.benchmarks;

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>1.63B tokens and 51K curated post-train rows</h1>
            <p>
              Zero document overlap between train, RL, and eval splits. Decontaminated against 637K benchmark 13-grams.
            </p>
          </div>

          <figure className="specimen" aria-label="Corpus source share stacked bar">
            <svg viewBox="0 0 760 72" width="100%" role="img" aria-label="Stacked horizontal bar of corpus token shares">
              {segments.map((s) => (
                <rect
                  key={s.key}
                  className="svg-bar"
                  x={12 + (s.start / 100) * 736}
                  y={16}
                  width={Math.max(4, (s.share / 100) * 736 - 2)}
                  height={32}
                  rx="2"
                  fill={s.fill}
                />
              ))}
            </svg>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-lg)", marginTop: "var(--space-sm)" }}>
              {segments.map((s) => (
                <div key={s.key} style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)", fontSize: "var(--text-sm)" }}>
                  <span style={{ width: 12, height: 12, borderRadius: 2, background: s.fill, display: "inline-block" }} aria-hidden="true" />
                  <span style={{ color: "var(--color-ink)" }}>{s.label}</span>
                  <span className="num" style={{ color: "var(--color-muted)" }}>{s.share.toFixed(1)}% ({s.tokM.toFixed(0)}M)</span>
                </div>
              ))}
            </div>
            <figcaption className="specimen-caption">
              76.9% biomedical text + 23.1% fineweb-edu for pretraining fluency; fineweb-edu excluded from all post-training.
            </figcaption>
          </figure>
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Post-training dataset curation</h2>
            <p>
              {pc.raw_total.toLocaleString()} raw synthetic rows filtered to 54,229 zero-leakage rows ({pc.doc_overlap} overlap).{" "}
              <a
                href="https://huggingface.co/datasets/Sunny8804/slm-125m-bio-posttrain"
                target="_blank"
                rel="noreferrer"
                style={{ color: "var(--color-ink)", textDecoration: "underline", textUnderlineOffset: "3px" }}
              >
                Browse post-training dataset on Hugging Face
              </a>
            </p>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Stage split</th>
                  <th className="num-col">Train / Pairs</th>
                  <th className="num-col">Val / Prompts</th>
                  <th>Composition</th>
                </tr>
              </thead>
              <tbody>
                {postSplits.map((p) => (
                  <tr key={p.split}>
                    <td className="model-name">{p.split}</td>
                    <td className="num-col">{p.train.toLocaleString()}</td>
                    <td className="num-col">{p.val.toLocaleString()}</td>
                    <td>{p.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="section section--clay">
        <div className="shell split-2">
          <div>
            <div className="section-head">
              <h2>Hygiene funnel</h2>
              <p>Deterministic cleaning, 4x8 banded LSH, and 13-gram PubMedQA/MedMCQA decontamination.</p>
            </div>
            <DataFunnelSvg />
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Stage</th>
                    <th className="num-col">Documents</th>
                    <th>Removed</th>
                  </tr>
                </thead>
                <tbody>
                  {funnel.map((f) => (
                    <tr key={f.label}>
                      <td className="model-name">{f.label}</td>
                      <td className="num-col">{f.val.toLocaleString()}</td>
                      <td>{f.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <div className="section-head">
              <h2>Custom 16K BPE gain</h2>
              <p>4.89 vs 4.06 chars/token against GPT-2 50K (+20.4% tighter compression).</p>
            </div>
            <BpeTokensSvg />
            <figure className="specimen specimen--paper" aria-label="Tokenizer compression comparison chart">
              <div style={{ display: "flex", gap: "var(--space-lg)", fontSize: "var(--text-sm)", marginBottom: "var(--space-xs)" }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: "6px", color: "var(--color-ink)", fontWeight: 500 }}>
                  <span style={{ width: 10, height: 10, borderRadius: 2, background: "var(--chart-1)", display: "inline-block" }} aria-hidden="true" />
                  Custom 16K BPE
                </span>
                <span style={{ display: "inline-flex", alignItems: "center", gap: "6px", color: "var(--color-muted)" }}>
                  <span style={{ width: 10, height: 10, borderRadius: 2, background: "var(--chart-ref)", display: "inline-block" }} aria-hidden="true" />
                  GPT-2 50K
                </span>
              </div>
              <svg viewBox="0 0 460 220" width="100%" role="img" aria-label="Our 16K BPE versus GPT-2 50K chars per token">
                {bpeRows.map((b, i) => {
                  const y = 20 + i * 48;
                  const bioW = (b.bio_chars_per_tok / 8) * 280;
                  const gptW = (b.gpt2_chars_per_tok / 8) * 280;
                  const names = ["Meningitis dose", "HbA1c trial stat", "Histopathology", "Acute dyspnea"];
                  return (
                    <g key={i}>
                      <text x="8" y={y + 11} fill="var(--color-ink)" fontSize="13.5" fontWeight="500" fontFamily="var(--font-body)">
                        {names[i] ?? `Sample ${i + 1}`}
                      </text>
                      <rect className="svg-bar" x="128" y={y + 1} width={bioW} height="13" rx="2" fill="var(--chart-1)" />
                      <text x={134 + bioW} y={y + 12} fill="var(--color-ink)" fontSize="12.5" fontWeight="500" fontFamily="var(--font-metric)">{b.bio_chars_per_tok}</text>
                      <rect className="svg-bar" x="128" y={y + 17} width={gptW} height="11" rx="2" fill="var(--chart-ref)" />
                      <text x={134 + gptW} y={y + 27} fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-metric)">{b.gpt2_chars_per_tok}</text>
                    </g>
                  );
                })}
              </svg>
              <figcaption className="specimen-caption">
                Chars per token on clinical benchmarks (higher is tighter). Peak gain: 7.15 vs 4.89 on histopathology.
              </figcaption>
            </figure>
          </div>
        </div>
      </section>
    </div>
  );
}
