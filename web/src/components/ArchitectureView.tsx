import { ArchitectureSvg } from "./ArchitectureSvg";
import type { SlmData } from "../types";

export function ArchitectureView({ data }: { data: SlmData }) {
  const maxCost = Math.max(...data.cost_ledger.map((c) => c.usd));

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>Every parameter accounted for</h1>
            <p>1:1 Hugging Face LlamaForCausalLM geometry trained from random initialization with tied embeddings.</p>
          </div>
          <ArchitectureSvg />
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Compute breakdown ($24.10 total)</h2>
            <p>Pretraining accounts for 83% of total compute; all post-training, ablations, evaluations, and serving totaled under $3.</p>
          </div>

          <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-xl)" }} aria-label="Pipeline compute breakdown chart">
            <svg viewBox="0 0 740 310" width="100%" role="img" aria-label="Horizontal bars showing USD compute per pipeline stage">
              {data.cost_ledger.map((c, i) => {
                const y = 18 + i * 24;
                const w = Math.max(3, (c.usd / maxCost) * 440);
                return (
                  <g key={c.stage}>
                    <text x="208" y={y + 14} textAnchor="end" fill="var(--color-ink)" fontSize="13.5" fontFamily="var(--font-body)">
                      {c.stage}
                    </text>
                    <rect
                      className="svg-bar"
                      x="220"
                      y={y + 2}
                      width={w}
                      height="15"
                      rx="2"
                      fill={c.kind === "pretrain" ? "var(--chart-1)" : c.kind === "post" ? "var(--chart-2)" : "var(--chart-ref)"}
                    />
                    <text x={228 + w} y={y + 14} fill="var(--color-ink)" fontSize="13" fontWeight="500" fontFamily="var(--font-body)" style={{ fontVariantNumeric: "lining-nums tabular-nums" }}>
                      ${c.usd.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </svg>
            <figcaption className="specimen-caption">
              Full cloud compute including container startup overhead. Live CPU serving runs scale-to-zero (~$0.05 total across testing).
            </figcaption>
          </figure>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Hardware</th>
                  <th className="num-col">Compute USD</th>
                </tr>
              </thead>
              <tbody>
                {data.cost_ledger.map((c) => (
                  <tr key={c.stage}>
                    <td className="model-name">{c.stage}</td>
                    <td>{c.hw}</td>
                    <td className="num-col">${c.usd.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
