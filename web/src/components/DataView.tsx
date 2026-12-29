import { BpeTokensSvg } from "./BpeTokensSvg";
import { DataFunnelSvg } from "./DataFunnelSvg";
import type { SlmData } from "../types";

export function DataView({ data }: { data: SlmData }) {
  const bySrc = data.data.phase4_by_source;
  const order = ["pubmed-articles", "pubmed-abstracts", "fineweb-edu", "med-textbooks"];
  const fills = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-ref)"];
  const labels: Record<string, string> = {
    "pubmed-articles": "PubMed Central full papers",
    "pubmed-abstracts": "PubMed titles and abstracts",
    "fineweb-edu": "fineweb-edu fluency (excluded from SFT)",
    "med-textbooks": "MedRAG core textbooks",
  };

  let offset = 0;
  const segments = order.map((k, idx) => {
    const share = bySrc[k]?.share_pct ?? 0;
    const seg = { key: k, share, start: offset, fill: fills[idx], label: labels[k], tokM: (bySrc[k]?.train_tokens ?? 0) / 1e6 };
    offset += share;
    return seg;
  });

  const funnel = [
    { label: "Streamed documents", val: 2800725, note: "Raw public parquet streams" },
    { label: "After deterministic cleaning", val: 2758314, note: "2,038 boilerplate lines stripped" },
    { label: "After LSH and exact dedup", val: 2757134, note: "1,100 near-dups removed in 12.2 s" },
    { label: "After 13-gram decontam", val: 2756961, note: "173 benchmark overlaps stripped" },
  ];

  const bpeRows = data.data.phase3.benchmarks;

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>1.63B clean tokens with zero leakage</h1>
            <p>
              Realized composition after deterministic cleaning, vectorized 4×8 banded LSH deduplication, and 13-gram decontamination against PubMedQA and MedMCQA.
            </p>
          </div>

          {/* Stacked horizontal corpus bar */}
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
                  <span className="num" style={{ color: "var(--color-muted)" }}>{s.share.toFixed(2)}% ({s.tokM.toFixed(1)}M)</span>
                </div>
              ))}
            </div>
            <figcaption className="specimen-caption">
              76.9% biomedical text paired with 23.1% fineweb-edu for general fluency during pretraining only. fineweb-edu is strictly excluded from SFT, RL, and eval pools.
            </figcaption>
          </figure>
        </div>
      </section>

      <section className="section section--clay">
        <div className="shell split-2">
          <div>
            <div className="section-head">
              <h2>Hygiene funnel</h2>
              <p>637,381 evaluation 13-grams loaded from PubMedQA and MedMCQA. Training and evaluation splits remain strictly disjoint.</p>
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
              <p>4.89 chars/token versus GPT-2 50K at 4.06 chars/token (+20.4% tighter compression, exact round-trip verified).</p>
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
                Chars per token across four clinical benchmarks (higher is tighter). Highest gain occurs on histopathology (7.15 vs 4.89).
              </figcaption>
            </figure>
          </div>
        </div>
      </section>
    </div>
  );
}
