import { ArchitectureSvg } from "./ArchitectureSvg";
import { RopeWheelSvg } from "./RopeWheelSvg";
import { SwiGluSvg } from "./SwiGluSvg";
import { TransformerBlockSvg } from "./TransformerBlockSvg";
import type { ViewKey } from "../types";

const CHOICES = [
  { name: "RMSNorm", replaced: "LayerNorm", reason: "Zero mean-centering or bias; faster, stable pre-norm in bf16." },
  { name: "SwiGLU FFN", replaced: "GELU MLP", reason: "Gated SiLU (3,072 dim) carries 67.5% of total parameter capacity." },
  { name: "RoPE (theta 10,000)", replaced: "Learned abs. pos", reason: "Rotates Q and K pairs for exact relative distance up to 1,024 tokens." },
  { name: "Tied Embeddings", replaced: "Separate LM head", reason: "Shares input/output weights, saving 12.58M parameters (10%)." },
];

export function ArchitectureView({ onNavigate }: { onNavigate: (v: ViewKey) => void }) {
  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>125.8M Llama decoder</h1>
            <p>
              Random-init LlamaForCausalLM with 12 layers, 768 dim, and custom 16K BPE.
            </p>
          </div>
          <TransformerBlockSvg />
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Parameter budget</h2>
            <p>Every parameter accounted for across embeddings, norms, attention, and SwiGLU.</p>
          </div>
          <ArchitectureSvg />
        </div>
      </section>

      <section className="section">
        <div className="shell">
          <div className="section-head">
            <h2>Core design choices</h2>
            <p>Modern decoder defaults without extra parameter overhead.</p>
          </div>
          <SwiGluSvg />
          <RopeWheelSvg />
          <div className="table-wrap" style={{ marginBottom: "var(--space-xl)" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Component</th>
                  <th>Replaced</th>
                  <th>Why</th>
                </tr>
              </thead>
              <tbody>
                {CHOICES.map((c) => (
                  <tr key={c.name}>
                    <td className="model-name">{c.name}</td>
                    <td>{c.replaced}</td>
                    <td>{c.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button type="button" className="btn" onClick={() => onNavigate("compute")}>
            View compute ledger
          </button>
        </div>
      </section>
    </div>
  );
}
