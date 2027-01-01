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
        <text x="210" y={y + 20} textAnchor="middle" fill={sel ? "var(--color-selected-fg)" : "var(--color-ink)"} fontFamily="var(--font-display)" fontSize="14.5" fontWeight="var(--display-weight)">
          {title}
        </text>
        <text x="210" y={y + 37} textAnchor="middle" fill={sel ? "var(--color-selected-sub)" : "var(--color-muted)"} fontFamily="var(--font-metric)" fontSize="11.5">
          {sub}
        </text>
      </g>
    );
  };

  return (
    <div className="split-2" style={{ alignItems: "center" }}>
      <figure className="specimen" aria-label="Interactive Llama decoder block schematic">
        <svg viewBox="0 0 420 502" width="100%" role="img" aria-label="Top-to-bottom decoder block signal flow from tokens through 12 layers to logits">
          <defs>
            <marker id="block-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 1 1.2 L 7 4 L 1 6.8" fill="none" stroke="var(--color-accent)" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
            </marker>
          </defs>

          {/* 12x decoder group */}
          <rect x="30" y="84" width="360" height="346" rx="8" fill="var(--tint-moss)" stroke="var(--color-rule-2)" strokeWidth="1" />
          <text x="44" y="101" fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="12" fontWeight="600">
            Repeated 12x (decoder stack)
          </text>

          {/* Directional main flow */}
          <g fill="none" stroke="var(--color-rule-2)" strokeWidth="1.5">
            <path d="M 210 66 L 210 116" markerEnd="url(#block-arrow)" />
            <path d="M 210 164 L 210 180" markerEnd="url(#block-arrow)" />
            <path d="M 210 232 L 210 246" markerEnd="url(#block-arrow)" />
            <path d="M 210 262 L 210 278" markerEnd="url(#block-arrow)" />
            <path d="M 210 326 L 210 342" markerEnd="url(#block-arrow)" />
            <path d="M 210 390 L 210 404" markerEnd="url(#block-arrow)" />
            <path d="M 210 420 L 210 438" markerEnd="url(#block-arrow)" />
          </g>

          {/* Animated flow pulse */}
          <line className="svg-flow" x1="210" y1="66" x2="210" y2="438" stroke="var(--color-accent)" strokeWidth="1.6" opacity="0.6" />

          {/* Residual skip rails */}
          <path d="M 210 109 L 54 109 L 54 255 L 201 255" fill="none" stroke="var(--color-accent)" strokeWidth="1.5" opacity="0.85" markerEnd="url(#block-arrow)" />
          <path d="M 210 269 L 54 269 L 54 413 L 201 413" fill="none" stroke="var(--color-accent)" strokeWidth="1.5" opacity="0.85" markerEnd="url(#block-arrow)" />
          <circle cx="210" cy="255" r="7" fill="var(--color-well)" stroke="var(--color-accent)" strokeWidth="1.5" />
          <text x="210" y="259" textAnchor="middle" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="11" fontWeight="600">+</text>
          <circle cx="210" cy="413" r="7" fill="var(--color-well)" stroke="var(--color-accent)" strokeWidth="1.5" />
          <text x="210" y="417" textAnchor="middle" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="11" fontWeight="600">+</text>
          <text x="48" y="186" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="11" fontWeight="500" textAnchor="end">skip</text>
          <text x="48" y="346" fill="var(--color-accent)" fontFamily="var(--font-body)" fontSize="11" fontWeight="500" textAnchor="end">skip</text>

          <Node id="tok" y={16} h={50} title="Token Embedding" sub="16,384 x 768 (tied)" />
          <Node id="norm1" y={118} h={46} title="Pre-RMSNorm" sub="zero-bias, eps 1e-5" />
          <Node id="attn" y={182} h={50} title="Causal MHA + RoPE" sub="12 heads, dim 64, theta 10K" />
          <Node id="norm2" y={280} h={46} title="Pre-RMSNorm" sub="residual stream norm" />
          <Node id="mlp" y={344} h={46} title="SwiGLU MLP" sub="768 -> 3,072 -> 768" />
          <Node id="head" y={440} h={48} title="RMSNorm + Tied LM Head" sub="logits over 16,384 tokens" />
        </svg>
        <figcaption className="specimen-caption">
          Signal flows top to bottom; residual skips add back at each (+). Select any block to inspect shapes.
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
