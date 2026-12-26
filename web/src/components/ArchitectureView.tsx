import { ArchitectureSvg } from "./ArchitectureSvg";
import { CORE_MODELS, type SlmData } from "../types";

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
            <h2>End-to-end compute ledger ($24.03 total)</h2>
            <p>Full cloud compute across CPU preprocessing, 8×H100 pretraining, nine post-training and ablation variants, and evaluation, including container startup overhead.</p>
          </div>

          <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-xl)" }} aria-label="Phase by phase Modal cost chart">
            <svg viewBox="0 0 740 310" width="100%" role="img" aria-label="Horizontal bars showing billed USD per pipeline stage">
              {data.cost_ledger.map((c, i) => {
                const y = 18 + i * 24;
                const w = Math.max(3, (c.usd / maxCost) * 440);
                return (
                  <g key={c.stage}>
                    <text x="200" y={y + 13} textAnchor="end" fill="var(--color-ink)" fontSize="13" fontFamily="var(--font-body)">
                      {c.stage}
                    </text>
                    <rect
                      className="svg-bar"
                      x="212"
                      y={y + 2}
                      width={w}
                      height="14"
                      rx="2"
                      fill={c.kind === "pretrain" ? "var(--chart-1)" : c.kind === "post" ? "var(--chart-2)" : "var(--chart-ref)"}
                    />
                    <text x={220 + w} y={y + 13} fill="var(--color-ink)" fontSize="12" fontFamily="var(--font-body)" style={{ fontVariantNumeric: "lining-nums tabular-nums" }}>
                      ${c.usd.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </svg>
            <figcaption className="specimen-caption">
              Pretraining epochs represent 84% of total compute; all post-training runs, multi-doc ablations, and evaluations totaled $2.78.
            </figcaption>
          </figure>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Date</th>
                  <th>Hardware</th>
                  <th className="num-col">Compute USD</th>
                </tr>
              </thead>
              <tbody>
                {data.cost_ledger.map((c) => (
                  <tr key={c.stage}>
                    <td className="model-name">{c.stage}</td>
                    <td>{c.day}</td>
                    <td>{c.hw}</td>
                    <td className="num-col">${c.usd.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="shell">
          <div className="section-head">
            <h2>KV-cache inference benchmark (launch-bound honesty)</h2>
            <p>At batch size 1 and 128-token prompt on H100, Python loop and kernel-launch overhead mask KV-cache compute savings.</p>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Checkpoint</th>
                  <th className="num-col">KV cache tok/s</th>
                  <th className="num-col">No cache tok/s</th>
                  <th className="num-col">Speedup</th>
                </tr>
              </thead>
              <tbody>
                {CORE_MODELS.map((k) => {
                  const m = data.evals.metrics[k];
                  return (
                    <tr key={k}>
                      <td className="model-name">{k}</td>
                      <td className="num-col">{(m.kv_cache_tok_s ?? 0).toFixed(1)}</td>
                      <td className="num-col">{(m.no_cache_tok_s ?? 0).toFixed(1)}</td>
                      <td className="num-col">{(m.kv_speedup_x ?? 1).toFixed(2)}×</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
