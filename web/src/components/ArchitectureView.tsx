import { ArchitectureSvg } from "./ArchitectureSvg";
import { RopeWheelSvg } from "./RopeWheelSvg";
import { SwiGluSvg } from "./SwiGluSvg";
import { TransformerBlockSvg } from "./TransformerBlockSvg";
import type { ViewKey } from "../types";

const CHOICES = [
  { name: "RMSNorm", replaced: "LayerNorm", reason: "Drops mean-centering and bias terms for faster, stable pre-norm scaling in bf16." },
  { name: "SwiGLU FFN", replaced: "GELU MLP", reason: "Uses gated SiLU activation (intermediate 3,072) for stronger expressivity at matched parameter count." },
  { name: "RoPE (theta 10,000)", replaced: "Learned abs. pos", reason: "Encodes relative token distance directly inside Q and K dot products up to 1,024 context." },
  { name: "Tied Embeddings", replaced: "Separate LM head", reason: "Shares input and output matrices, saving 12.58M parameters (nearly 10% of the entire model)." },
];

export function ArchitectureView({ onNavigate }: { onNavigate: (v: ViewKey) => void }) {
  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>Inside the 125.8M Llama decoder</h1>
            <p>
              Standard Hugging Face LlamaForCausalLM geometry trained from random initialization with a custom 16K byte-level BPE vocabulary.
            </p>
          </div>
          <TransformerBlockSvg />
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Every parameter accounted for</h2>
            <p>Two-thirds of total capacity sits in the gated SwiGLU feed-forward blocks across twelve decoder layers.</p>
          </div>
          <ArchitectureSvg />
        </div>
      </section>

      <section className="section">
        <div className="shell">
          <div className="section-head">
            <h2>Core design choices</h2>
            <p>Modern decoder defaults that replaced GPT-2 components without adding unnecessary parameter overhead.</p>
          </div>
          <SwiGluSvg />
          <RopeWheelSvg />
          <div className="table-wrap" style={{ marginBottom: "var(--space-xl)" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Component</th>
                  <th>Replaced</th>
                  <th>Why it helps</th>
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
            View compute breakdown
          </button>
        </div>
      </section>
    </div>
  );
}
