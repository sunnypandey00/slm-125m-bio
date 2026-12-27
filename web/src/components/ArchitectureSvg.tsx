import { useState } from "react";

interface BlockSpec {
  id: string;
  label: string;
  params: number;
  formula: string;
  detail: string;
}

const BLOCKS: BlockSpec[] = [
  {
    id: "embed",
    label: "Token embedding (tied LM head)",
    params: 12582912,
    formula: "16,384 × 768 = 12,582,912",
    detail: "Shared input and output projection eliminates a duplicate 12.6M-parameter matrix.",
  },
  {
    id: "norm",
    label: "Pre-RMSNorm layers (24 + final)",
    params: 19200,
    formula: "(2 × 12 + 1) × 768 = 19,200",
    detail: "Zero-bias root-mean-square normalization before attention and SwiGLU sublayers (eps 1e-5).",
  },
  {
    id: "attn",
    label: "12× MHA + RoPE (Q, K, V, O)",
    params: 28311552,
    formula: "12 × 4 × 768 × 768 = 28,311,552",
    detail: "12 attention heads (head dim 64) with rotary position embeddings (theta = 10,000), ctx 1,024.",
  },
  {
    id: "mlp",
    label: "12× SwiGLU MLP (gate, up, down)",
    params: 84934656,
    formula: "12 × 3 × 768 × 3,072 = 84,934,656",
    detail: "Gated SiLU feed-forward block accounts for 67.49% of total model capacity.",
  },
];

export function ArchitectureSvg() {
  const [sel, setSel] = useState<string>("mlp");
  const total = 125848320;
  const current = BLOCKS.find((b) => b.id === sel) ?? BLOCKS[3];

  return (
    <div className="split-2">
      <figure className="specimen" aria-label="Interactive 125.8M Llama transformer anatomy diagram">
        <svg viewBox="0 0 460 320" width="100%" role="img" aria-label="Stacked parameter share and layer diagram">
          {/* Animated proportional bars */}
          {BLOCKS.map((b, i) => {
            const pct = (b.params / total) * 100;
            const y = 26 + i * 68;
            const w = Math.max(8, (b.params / total) * 340);
            const active = b.id === sel;
            return (
              <g
                key={b.id}
                className="svg-node"
                tabIndex={0}
                role="button"
                aria-pressed={active}
                onClick={() => setSel(b.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setSel(b.id);
                  }
                }}
              >
                <text x="16" y={y + 12} fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="14" fontWeight="500">
                  {b.label}
                </text>
                <rect x="16" y={y + 22} width="340" height="22" rx="3" fill="var(--color-track)" stroke="var(--color-rule)" strokeWidth="1" />
                <rect
                  className="svg-bar"
                  x="16"
                  y={y + 22}
                  width={w}
                  height="22"
                  rx="3"
                  fill={active ? "var(--color-selected-bar)" : i === 3 ? "var(--chart-1)" : "var(--chart-2)"}
                />
                <text
                  x="368"
                  y={y + 38}
                  fill="var(--color-ink)"
                  fontFamily="var(--font-metric)"
                  fontSize="13"
                  fontWeight="500"
                  style={{ fontVariantNumeric: "var(--font-num-style)" }}
                >
                  {pct.toFixed(pct < 1 ? 2 : 1)}%
                </text>
              </g>
            );
          })}

          <line x1="16" y1="292" x2="444" y2="292" stroke="var(--color-rule-2)" strokeWidth="1" />
          <text x="16" y="312" fill="var(--color-muted)" fontFamily="var(--font-body)" fontSize="13">
            Total verified HF params (LlamaForCausalLM, tied)
          </text>
          <text
            x="444"
            y="312"
            textAnchor="end"
            fill="var(--color-ink)"
            fontFamily="var(--font-metric)"
            fontSize="13"
            fontWeight="500"
            style={{ fontVariantNumeric: "var(--font-num-style)" }}
          >
            125,848,320
          </text>
        </svg>
        <figcaption className="specimen-caption">
          Select any bar to inspect the exact parameter equation.
        </figcaption>
      </figure>

      <div key={current.id} className="animate-view" style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
        <h3>{current.label}</h3>
        <p>{current.detail}</p>
        <dl className="meta-list">
          <dt>Equation</dt>
          <dd>{current.formula}</dd>
          <dt>Parameter share</dt>
          <dd>{((current.params / total) * 100).toFixed(2)}% of total</dd>
          <dt>Hidden / Heads</dt>
          <dd>768 dim, 12 heads (64 head dim)</dd>
          <dt>Precision / Context</dt>
          <dd>bfloat16, 1,024 tokens, 16,384 vocab</dd>
          <dt>Training compute</dt>
          <dd>$23.93 across pretraining, alignment, and evals</dd>
        </dl>
      </div>
    </div>
  );
}
