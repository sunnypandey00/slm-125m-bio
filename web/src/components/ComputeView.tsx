import type { SlmData, ViewKey } from "../types";

export function ComputeView({ data, onNavigate }: { data: SlmData; onNavigate: (v: ViewKey) => void }) {
  const maxCost = Math.max(...data.cost_ledger.map((c) => c.usd));

  const totals = {
    pretrain: data.cost_ledger.filter((c) => c.kind === "pretrain").reduce((s, c) => s + c.usd, 0),
    post: data.cost_ledger.filter((c) => c.kind === "post").reduce((s, c) => s + c.usd, 0),
    eval: data.cost_ledger.filter((c) => c.kind === "eval").reduce((s, c) => s + c.usd, 0),
    ops: data.cost_ledger.filter((c) => c.kind === "ops").reduce((s, c) => s + c.usd, 0),
  };
  const grand = totals.pretrain + totals.post + totals.eval + totals.ops;

  const groups = [
    { key: "pretrain", label: "Data & Pretraining", usd: totals.pretrain, fill: "var(--chart-1)" },
    { key: "post", label: "Post-Training (SFT, RL, RAFT)", usd: totals.post, fill: "var(--chart-2)" },
    { key: "eval", label: "Evals & KL Ablations", usd: totals.eval, fill: "var(--chart-3)" },
    { key: "ops", label: "Hosting, Sync & Ops", usd: totals.ops, fill: "var(--chart-ref)" },
  ];

  let cursor = 0;
  const segments = groups.map((g) => {
    const share = (g.usd / grand) * 100;
    const seg = { ...g, share, start: cursor };
    cursor += share;
    return seg;
  });

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>End-to-end compute in $24.10</h1>
            <p>
              Full measured cloud compute across data processing, 8xH100 pretraining, all post-training stages, evaluations, and live serving.
            </p>
          </div>

          <div className="figures-row" style={{ marginBottom: "var(--space-2xl)" }}>
            <div className="figure-item">
              <span className="figure-num">$24.10</span>
              <span className="figure-label">Total project compute</span>
              <span className="figure-note">From raw corpus streaming to live deployed API</span>
            </div>
            <div className="figure-item">
              <span className="figure-num">83%</span>
              <span className="figure-label">Pretraining share</span>
              <span className="figure-note">$20.11 across 2 epochs on 8xH100 (35.5 min)</span>
            </div>
            <div className="figure-item">
              <span className="figure-num">$0.00</span>
              <span className="figure-label">Idle serving cost</span>
              <span className="figure-note">Scale-to-zero Modal CPU API + Cloudflare edge</span>
            </div>
          </div>

          <figure className="specimen" aria-label="Compute allocation stacked bar">
            <svg viewBox="0 0 760 66" width="100%" role="img" aria-label="Stacked horizontal bar of compute share by category">
              {segments.map((s) => (
                <rect
                  key={s.key}
                  className="svg-bar"
                  x={10 + (s.start / 100) * 740}
                  y={16}
                  width={Math.max(5, (s.share / 100) * 740 - 2)}
                  height={32}
                  rx="2"
                  fill={s.fill}
                />
              ))}
            </svg>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-lg)", marginTop: "var(--space-sm)" }}>
              {segments.map((s) => (
                <div key={s.key} style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)", fontSize: "var(--text-sm)" }}>
                  <span style={{ width: 11, height: 11, borderRadius: 2, background: s.fill, display: "inline-block" }} aria-hidden="true" />
                  <span style={{ color: "var(--color-ink)", fontWeight: 500 }}>{s.label}</span>
                  <span className="num" style={{ color: "var(--color-muted)" }}>${s.usd.toFixed(2)} ({s.share.toFixed(1)}%)</span>
                </div>
              ))}
            </div>
            <figcaption className="specimen-caption">
              Includes container startup and teardown overhead. Synthetic data generation and swapped judging ran on free-tier Gemini endpoints ($0).
            </figcaption>
          </figure>
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Stage-by-stage ledger</h2>
            <p>Every GPU and CPU job logged directly from Modal's metered usage report.</p>
          </div>

          <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-xl)" }} aria-label="Stage by stage compute bar chart">
            <svg viewBox="0 0 740 304" width="100%" role="img" aria-label="Horizontal bars showing compute USD per pipeline stage">
              {data.cost_ledger.map((c, i) => {
                const y = 16 + i * 24;
                const w = Math.max(4, (c.usd / maxCost) * 430);
                return (
                  <g key={c.stage}>
                    <text x="218" y={y + 14} textAnchor="end" fill="var(--color-ink)" fontSize="13.5" fontFamily="var(--font-body)">
                      {c.stage}
                    </text>
                    <rect x="230" y={y + 2} width="430" height="15" rx="2" fill="var(--color-paper-2)" />
                    <rect
                      className="svg-bar"
                      x="230"
                      y={y + 2}
                      width={w}
                      height="15"
                      rx="2"
                      fill={c.kind === "pretrain" ? "var(--chart-1)" : c.kind === "post" ? "var(--chart-2)" : "var(--chart-ref)"}
                    />
                    <text x="670" y={y + 14} fill="var(--color-ink)" fontSize="13" fontWeight="500" fontFamily="var(--font-body)" style={{ fontVariantNumeric: "lining-nums tabular-nums" }}>
                      ${c.usd.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </svg>
            <figcaption className="specimen-caption">
              Two 8xH100 pretraining epochs account for $20.11 (83.4%); all post-training ($1.55) and eval/ablation runs ($1.00) totaled $2.55.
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

      <section className="section section--ink">
        <div className="shell" style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)", alignItems: "flex-start" }}>
          <h2>Built for near-zero ongoing cost</h2>
          <p style={{ maxWidth: "58ch" }}>
            Static web delivery runs on Cloudflare Workers edge (unlimited static bandwidth), and the Modal CPU inference container scales to zero after 60 seconds of inactivity (~$0.004 per demo visit).
          </p>
          <button type="button" className="btn btn--leaf" onClick={() => onNavigate("playground")}>
            Open live playground
          </button>
        </div>
      </section>
    </div>
  );
}
