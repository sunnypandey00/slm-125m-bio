import { useState } from "react";

interface LayerInfo {
  id: string;
  name: string;
  shape: string;
  params: string;
  why: string;
}

const LAYERS: LayerInfo[] = [
  { id: "tok", name: "Input Tokens & Tied Embedding", shape: "[B, 1024] -> [B, 1024, 768]", params: "12,582,912", why: "Maps 16,384 custom biomedical BPE tokens into 768-dim vectors; shared directly with the LM output head." },
  { id: "norm1", name: "Pre-RMSNorm (Attention)", shape: "[B, 1024, 768]", params: "768 / layer", why: "Scales activations by root-mean-square with zero mean-centering or bias, stabilizing deep bf16 training." },
  { id: "attn", name: "Causal MHA + RoPE (12 heads)", shape: "12 x [B, 1024, 64]", params: "2,359,296 / layer", why: "Computes Q, K, V, and O projections with rotary position embeddings (theta = 10,000) and causal masking." },
  { id: "norm2", name: "Pre-RMSNorm (FFN)", shape: "[B, 1024, 768]", params: "768 / layer", why: "Normalizes the residual stream before the gated feed-forward block in each of the 12 decoder layers." },
  { id: "mlp", name: "SwiGLU Feed-Forward Network", shape: "768 -> 3072 -> 768", params: "7,077,888 / layer", why: "Multiplies SiLU-gated gate and up projections before projecting down, carrying 67.5% of total capacity." },
  { id: "head", name: "Final RMSNorm & Tied LM Head", shape: "[B, 1024, 768] -> [B, 1024, 16384]", params: "768 (head tied)", why: "Reuses the input embedding matrix transposed to output next-token logits, saving 12.58M duplicate parameters." },
];

export function TransformerBlockSvg() {
  const [active, setActive] = useState("attn");
  const info = LAYERS.find((l) => l.id === active) ?? LAYERS[2];

  const Node = ({ id, y, h, title, sub }: { id: string; y: number; h: number; title: string; sub: string }) => {
    const sel = id === active;
    return (
      <g
        className="svg-node"
        tabIndex={0}
        role="button"
        aria-pressed={sel}
        onClick={() => setActive(id)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setActive(id);
          }
        }}
      >
        <rect
          x="74"
          y={y}
          width="272"
          height={h}
          rx="6"
          fill={sel ? "var(--color-selected-bg)" : "var(--color-well)"}
          stroke={sel ? "var(--color-selected-border)" : "var(--color-rule-2)"}
          strokeWidth={sel ? "1.6" : "1"}
        />
        <text x="210" y={y + 21} textAnchor="middle" fill={sel ? "var(--color-selected-fg)" : "var(--color-ink)"} fontFamily="var(--font-display)" fontSize="14.5" fontWeight="var(--display-weight)">
          {title}
        </text>
        <text x="210" y={y + 39} textAnchor="middle" fill={sel ? "var(--color-selected-sub)" : "var(--color-muted)"} fontFamily="var(--font-metric)" fontSize="11.5">
          {sub}
        </text>
      </g>
    );
  };

  return (
    <div className="split-2" style={{ alignItems: "center" }}>
      <figure className="specimen" aria-label="Interactive Llama decoder block schematic">
        <svg viewBox="0 0 420 448" width="100%" role="img" aria-label="Decoder block signal flow from tokens through 12 layers to logits">
          {/* 12x decoder group box */}
          <rect x="34" y="84" width="352" height="296" rx="8" fill="var(--tint-moss)" stroke="var(--color-rule-2)" strokeWidth="1" />
          <text x="48" y="102" fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="12" fontWeight="600">
            Repeated 12x (decoder stack)
          </text>

          {/* Main vertical flow rail */}
          <line x1="210" y1="68" x2="210" y2="386" stroke="var(--color-rule-2)" strokeWidth="1.5" />
          <line className="svg-flow" x1="210" y1="68" x2="210" y2="386" stroke="var(--color-accent)" strokeWidth="1.8" opacity="0.65" />

          {/* Residual skip rails */}
          <path d="M 210 112 L 58 112 L 58 240 L 203 240" fill="none" stroke="var(--color-accent)" strokeWidth="1.4" opacity="0.78" />
          <path d="M 210 249 L 58 249 L 58 368 L 203 368" fill="none" stroke="var(--color-accent)" strokeWidth="1.4" opacity="0.78" />
          <circle cx="210" cy="240" r="7" fill="var(--color-well)" stroke="var(--color-accent)" strokeWidth="1.4" />
          <text x="210" y="244" textAnchor="middle" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="11" fontWeight="600">+</text>
          <circle cx="210" cy="368" r="7" fill="var(--color-well)" stroke="var(--color-accent)" strokeWidth="1.4" />
          <text x="210" y="372" textAnchor="middle" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="11" fontWeight="600">+</text>
          <text x="52" y="180" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="11" fontWeight="500" textAnchor="end">skip</text>
          <text x="52" y="314" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="11" fontWeight="500" textAnchor="end">skip</text>

          <Node id="tok" y={16} h={52} title="Token Embedding" sub="16,384 x 768 (tied)" />
          <Node id="norm1" y={120} h={46} title="Pre-RMSNorm" sub="zero-bias, eps 1e-5" />
          <Node id="attn" y={176} h={52} title="Causal MHA + RoPE" sub="12 heads, dim 64, theta 10K" />
          <Node id="norm2" y={256} h={46} title="Pre-RMSNorm" sub="residual stream norm" />
          <Node id="mlp" y={310} h={48} title="SwiGLU MLP" sub="768 -> 3,072 -> 768" />
          <Node id="head" y={386} h={52} title="RMSNorm + Tied LM Head" sub="logits over 16,384 tokens" />
        </svg>
        <figcaption className="specimen-caption">
          Select any stage to inspect tensor shapes and why this block was chosen.
        </figcaption>
      </figure>

      <div key={info.id} className="animate-view" style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
        <h3>{info.name}</h3>
        <p>{info.why}</p>
        <dl className="meta-list">
          <dt>Tensor shape</dt>
          <dd>{info.shape}</dd>
          <dt>Parameter count</dt>
          <dd>{info.params}</dd>
          <dt>Residual stream</dt>
          <dd>Pre-norm + skip connection</dd>
          <dt>Training dtype</dt>
          <dd>bfloat16 (8xH100 DDP)</dd>
        </dl>
      </div>
    </div>
  );
}
