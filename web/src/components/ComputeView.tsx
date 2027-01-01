import { ComputeRingSvg } from "./ComputeRingSvg";
import type { SlmData } from "../types";

export function ComputeView({ data }: { data: SlmData }) {
  const maxCost = Math.max(...data.cost_ledger.map((c) => c.usd));

  const totals = {
    pretrain: data.cost_ledger.filter((c) => c.kind === "pretrain").reduce((s, c) => s + c.usd, 0),
    post: data.cost_ledger.filter((c) => c.kind === "post" || c.kind === "eval").reduce((s, c) => s + c.usd, 0),
    retry: data.cost_ledger.filter((c) => c.kind === "retry").reduce((s, c) => s + c.usd, 0),
  };
  const grand = totals.pretrain + totals.post + totals.retry;

  const groups = [
    { key: "pretrain", label: "Phase 1: Corpus & Pretraining", usd: totals.pretrain, fill: "var(--chart-1)", note: "CPU shards + 8xH100 2-epoch DDP" },
    { key: "post", label: "Phase 2: Post-Training & Eval", usd: totals.post, fill: "var(--chart-3)", note: "1xH100 data gen, SFT, RL, RAFT, judge" },
    { key: "retry", label: "Retries & Ablations", usd: totals.retry, fill: "var(--chart-ref)", note: "First-pass flaws, KL & ordering sweeps" },
  ];

  const segments = groups.map((g) => ({
    ...g,
    share: (g.usd / grand) * 100,
  }));

  const barH = 26;
  const svgH = 24 + data.cost_ledger.length * barH;

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>Combined compute: ${grand.toFixed(2)}</h1>
            <p>
              Phase 1 pretraining, Phase 2 post-training, and all retries logged from hardware meters.
            </p>
          </div>

          <div className="figures-row" style={{ marginBottom: "var(--space-2xl)" }}>
            <div className="figure-item">
              <span className="figure-num">${grand.toFixed(2)}</span>
              <span className="figure-label">Total GPU and CPU compute</span>
              <span className="figure-note">All training, generation, retries, and evals</span>
            </div>
            <div className="figure-item">
              <span className="figure-num">${totals.pretrain.toFixed(2)}</span>
              <span className="figure-label">Phase 1 pretraining</span>
              <span className="figure-note">8xH100 DDP (35m 30s) + CPU corpus prep</span>
            </div>
            <div className="figure-item">
              <span className="figure-num">${(totals.post + totals.retry).toFixed(2)}</span>
              <span className="figure-label">Phase 2 + retries</span>
              <span className="figure-note">${totals.post.toFixed(2)} final runs + ${totals.retry.toFixed(2)} retries</span>
            </div>
          </div>

          <ComputeRingSvg slices={segments} grand={grand} />
        </div>
      </section>

      <section className="section section--clay">
        <div className="shell">
          <div className="section-head">
            <h2>Top failures that cost extra (${totals.retry.toFixed(2)})</h2>
            <p>Real issues from earlier passes and ablations, their cost, and the fix.</p>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Failure or ablation</th>
                  <th>Phase</th>
                  <th className="num-col">Extra USD</th>
                  <th>What broke</th>
                  <th>Fix shipped</th>
                </tr>
              </thead>
              <tbody>
                {data.cost_failures.map((f) => (
                  <tr key={f.failure}>
                    <td className="model-name">{f.failure}</td>
                    <td>{f.phase}</td>
                    <td className="num-col">${f.extra_usd.toFixed(2)}</td>
                    <td>{f.impact}</td>
                    <td>{f.fix}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Full Phase 1 and Phase 2 ledger</h2>
            <p>Hardware specs and metered USD per stage.</p>
          </div>

          <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-xl)" }} aria-label="Stage by stage compute bar chart">
            <svg viewBox={`0 0 740 ${svgH}`} width="100%" role="img" aria-label="Horizontal bars showing USD compute per pipeline stage">
              {data.cost_ledger.map((c, i) => {
                const y = 12 + i * barH;
                const w = Math.max(4, (c.usd / maxCost) * 390);
                return (
                  <g key={c.stage}>
                    <text x="252" y={y + 14} textAnchor="end" fill="var(--color-ink)" fontSize="13" fontFamily="var(--font-body)">
                      {c.stage}
                    </text>
                    <rect x="264" y={y + 2} width="390" height="15" rx="2" fill="var(--color-track)" />
                    <rect
                      className="svg-bar"
                      x="264"
                      y={y + 2}
                      width={w}
                      height="15"
                      rx="2"
                      fill={c.kind === "pretrain" ? "var(--chart-1)" : c.kind === "retry" ? "var(--chart-ref)" : "var(--chart-3)"}
                    />
                    <text x="664" y={y + 14} fill="var(--color-ink)" fontSize="12.5" fontWeight="500" fontFamily="var(--font-metric)" style={{ fontVariantNumeric: "var(--num-style)" }}>
                      ${c.usd.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </svg>
            <figcaption className="specimen-caption">
              Pretraining ($21.38) is 54.6% of total spend; final Phase 2 runs ($12.31) are 31.5%; retries and ablations ($5.45) are 13.9%.
            </figcaption>
          </figure>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Phase</th>
                  <th>Hardware</th>
                  <th className="num-col">USD</th>
                </tr>
              </thead>
              <tbody>
                {data.cost_ledger.map((c) => (
                  <tr key={c.stage}>
                    <td className="model-name">{c.stage}</td>
                    <td>{c.phase}</td>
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
