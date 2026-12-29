import { ComputeRingSvg } from "./ComputeRingSvg";
import type { SlmData } from "../types";

export function ComputeView({ data }: { data: SlmData }) {
  const maxCost = Math.max(...data.cost_ledger.map((c) => c.usd));

  const totals = {
    pretrain: data.cost_ledger.filter((c) => c.kind === "pretrain").reduce((s, c) => s + c.usd, 0),
    post: data.cost_ledger.filter((c) => c.kind === "post").reduce((s, c) => s + c.usd, 0),
    eval: data.cost_ledger.filter((c) => c.kind === "eval").reduce((s, c) => s + c.usd, 0),
  };
  const grand = totals.pretrain + totals.post + totals.eval;

  const groups = [
    { key: "pretrain", label: "Data & Pretraining", usd: totals.pretrain, fill: "var(--chart-1)", note: "8xH100 DDP pretraining + corpus prep" },
    { key: "post", label: "Post-Training (SFT, RL, RAFT)", usd: totals.post, fill: "var(--chart-3)", note: "4xH100 SFT, DPO, GRPO, RLAIF, RAFT" },
    { key: "eval", label: "Evals & KL Ablations", usd: totals.eval, fill: "var(--chart-ref)", note: "Single-doc, multi-doc, and KL sweeps" },
  ];

  const segments = groups.map((g) => ({
    ...g,
    share: (g.usd / grand) * 100,
  }));

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>Training compute in $23.93</h1>
            <p>
              Measured GPU and CPU compute across data preparation, 8xH100 pretraining, all post-training stages, and evaluation.
            </p>
          </div>

          <div className="figures-row" style={{ marginBottom: "var(--space-2xl)" }}>
            <div className="figure-item">
              <span className="figure-num">$23.93</span>
              <span className="figure-label">Total training compute</span>
              <span className="figure-note">Data prep, pretraining, alignment, and evals</span>
            </div>
            <div className="figure-item">
              <span className="figure-num">$21.38</span>
              <span className="figure-label">Data & pretraining</span>
              <span className="figure-note">89.3% of total ($20.11 for two 8xH100 epochs)</span>
            </div>
            <div className="figure-item">
              <span className="figure-num">$2.55</span>
              <span className="figure-label">Post-training & evals</span>
              <span className="figure-note">$1.55 alignment runs + $1.00 evals and ablations</span>
            </div>
          </div>

          <ComputeRingSvg slices={segments} grand={grand} />
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Stage-by-stage ledger</h2>
            <p>Every GPU and CPU job logged directly from Modal's metered usage report.</p>
          </div>

          <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-xl)" }} aria-label="Stage by stage compute bar chart">
            <svg viewBox="0 0 740 280" width="100%" role="img" aria-label="Horizontal bars showing compute USD per pipeline stage">
              {data.cost_ledger.map((c, i) => {
                const y = 16 + i * 24;
                const w = Math.max(4, (c.usd / maxCost) * 430);
                return (
                  <g key={c.stage}>
                    <text x="218" y={y + 14} textAnchor="end" fill="var(--color-ink)" fontSize="13.5" fontFamily="var(--font-body)">
                      {c.stage}
                    </text>
                    <rect x="230" y={y + 2} width="430" height="15" rx="2" fill="var(--color-track)" />
                    <rect
                      className="svg-bar"
                      x="230"
                      y={y + 2}
                      width={w}
                      height="15"
                      rx="2"
                      fill={c.kind === "pretrain" ? "var(--chart-1)" : c.kind === "post" ? "var(--chart-3)" : "var(--chart-ref)"}
                    />
                    <text x="670" y={y + 14} fill="var(--color-ink)" fontSize="12.5" fontWeight="500" fontFamily="var(--font-metric)" style={{ fontVariantNumeric: "var(--num-style)" }}>
                      ${c.usd.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </svg>
            <figcaption className="specimen-caption">
              Two 8xH100 pretraining epochs account for $20.11 (84.0%); all post-training ($1.55) and eval/ablation runs ($1.00) totaled $2.55.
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
