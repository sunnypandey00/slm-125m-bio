import { useState } from "react";

interface StageInfo {
  id: string;
  label: string;
  sub: string;
  x: number;
  y: number;
  detail: string;
  metric: string;
}

const STAGES: StageInfo[] = [
  { id: "corpus", label: "Corpus", sub: "4 sources", x: 18, y: 38, detail: "Streamed PubMed Central, PubMed abstracts, MedRAG textbooks, and fineweb-edu parquet shards.", metric: "2.80M streamed docs" },
  { id: "dedup", label: "LSH dedup", sub: "12.2 s", x: 158, y: 38, detail: "Vectorized 4×8 banded NumPy LSH plus 13-gram decontamination against PubMedQA and MedMCQA.", metric: "1,100 near-dups, 173 contam removed" },
  { id: "bpe", label: "16K BPE", sub: "+20.4%", x: 298, y: 38, detail: "Fresh byte-level BPE with seven chat tokens, outperforming GPT-2 50K on clinical prose.", metric: "4.89 vs 4.06 chars/token" },
  { id: "pretrain", label: "Pretrain", sub: "8×H100", x: 438, y: 38, detail: "125,848,320 random-init Llama params trained 2 epochs (3.26B tokens seen, bf16 DDP).", metric: "Val PPL 14.48 ($20.11 compute)" },
  { id: "sft", label: "SFT", sub: "11,627", x: 18, y: 156, detail: "Loss-masked grounded QA plus 1,200 multi-task rows on held-out biomedical chunks, 9.99% refusal cap.", metric: "Grounding 72.3% to 97.7%" },
  { id: "dpo", label: "DPO", sub: "Safe KL", x: 158, y: 156, detail: "Position-swapped judge filtered 47.9% flips; safe KL preserves answers, loose KL tests collapse.", metric: "Val reward acc 82.6%" },
  { id: "grpo", label: "GRPO", sub: "Rule RL", x: 278, y: 156, detail: "Critic-free RL using deterministic numeric grounding, refusal, format, and diversity rewards.", metric: "98.2% grounding (tuned)" },
  { id: "rlaif", label: "RLAIF", sub: "PPO", x: 398, y: 156, detail: "Bradley-Terry reward model paired with KL-regularized PPO on strictly disjoint prompts.", metric: "52.5% win rate vs SFT" },
  { id: "raft", label: "RAFT", sub: "20W / 0L", x: 18, y: 274, detail: "One golden passage beside three distractors with 18.94% no-golden abstention rows.", metric: "Multi-doc F1 0.724 vs SFT 0.418" },
  { id: "eval", label: "Eval", sub: "9 models", x: 298, y: 274, detail: "Held-out single-doc and 4-passage distractor benchmarks with position-swapped 95% CIs.", metric: "$23.93 training compute" },
];

export function PipelineSvg() {
  const [active, setActive] = useState<string>("pretrain");
  const current = STAGES.find((s) => s.id === active) ?? STAGES[3];

  return (
    <figure className="specimen animate-rise animate-delay-1" aria-label="Interactive biomedical SLM pipeline diagram">
      <svg
        viewBox="0 0 572 352"
        width="100%"
        role="img"
        aria-label="Ten-stage biomedical SLM pipeline from corpus through evaluation"
        style={{ display: "block", overflow: "visible" }}
      >
        <defs>
          <marker id="pipe-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1 L 7 4 L 1 7" fill="none" stroke="var(--color-accent)" strokeWidth="1.4" strokeLinecap="round" />
          </marker>
        </defs>

        {/* Static connector rails */}
        <g fill="none" stroke="var(--color-rule-2)" strokeWidth="1.5">
          <path d="M 134 68 L 158 68" markerEnd="url(#pipe-arrow)" />
          <path d="M 274 68 L 298 68" markerEnd="url(#pipe-arrow)" />
          <path d="M 414 68 L 438 68" markerEnd="url(#pipe-arrow)" />
          <path d="M 496 98 L 496 124 Q 496 132 488 132 L 84 132 Q 76 132 76 140 L 76 156" markerEnd="url(#pipe-arrow)" />
          <path d="M 134 186 L 158 186" markerEnd="url(#pipe-arrow)" />
          <path d="M 258 186 L 278 186" markerEnd="url(#pipe-arrow)" />
          <path d="M 378 186 L 398 186" markerEnd="url(#pipe-arrow)" />
          <path d="M 76 216 L 76 274" markerEnd="url(#pipe-arrow)" />
          <path d="M 134 304 L 298 304" markerEnd="url(#pipe-arrow)" />
          <path d="M 456 216 L 456 250 Q 456 258 448 258 L 356 258 Q 348 258 348 266 L 348 274" markerEnd="url(#pipe-arrow)" />
        </g>

        {/* Animated signal pulses */}
        <g fill="none" stroke="var(--color-accent)" strokeWidth="1.8" opacity="0.65">
          <path className="svg-flow" d="M 134 68 L 158 68 M 274 68 L 298 68 M 414 68 L 438 68" />
          <path className="svg-flow" d="M 496 98 L 496 124 Q 496 132 488 132 L 84 132 Q 76 132 76 140 L 76 156" />
          <path className="svg-flow" d="M 134 304 L 298 304" />
        </g>

        {/* Pipeline stage nodes */}
        {STAGES.map((st) => {
          const isSel = st.id === active;
          const w = st.id === "dpo" || st.id === "grpo" || st.id === "rlaif" ? 100 : st.id === "eval" ? 140 : 116;
          return (
            <g
              key={st.id}
              className="svg-node"
              transform={`translate(${st.x}, ${st.y})`}
              onClick={() => setActive(st.id)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  setActive(st.id);
                }
              }}
              tabIndex={0}
              role="button"
              aria-pressed={isSel}
              aria-label={`${st.label}: ${st.metric}`}
            >
              <rect
                width={w}
                height="60"
                rx="5"
                fill={isSel ? "var(--color-ink)" : "var(--color-paper-hi)"}
                stroke={isSel ? "var(--color-ink)" : "var(--color-rule-2)"}
                strokeWidth={isSel ? "1.6" : "1"}
              />
              <text
                x="12"
                y="26"
                fill={isSel ? "var(--color-paper)" : "var(--color-ink)"}
                fontFamily="var(--font-display)"
                fontSize="16"
                fontWeight="600"
              >
                {st.label}
              </text>
              <text
                x="12"
                y="45"
                fill={isSel ? "var(--color-accent-2)" : "var(--color-muted)"}
                fontFamily="var(--font-body)"
                fontSize="12.5"
                fontWeight="500"
              >
                {st.sub}
              </text>
            </g>
          );
        })}

        {/* Causal attention mask glyph */}
        <g transform="translate(492, 278)" aria-hidden="true" className="botanical-drift">
          {[0, 1, 2, 3].map((r) =>
            [0, 1, 2, 3].map((c) => (
              <rect
                key={`${r}-${c}`}
                x={c * 13}
                y={r * 13}
                width="10"
                height="10"
                rx="2"
                fill={c <= r ? (c === r ? "var(--chart-1)" : "var(--tint-moss)") : "var(--color-paper)"}
                stroke={c <= r ? "var(--chart-1)" : "var(--color-rule)"}
                strokeWidth="1"
              />
            ))
          )}
        </g>
      </svg>

      <figcaption className="specimen-caption">
        <strong style={{ color: "var(--color-ink)", fontFamily: "var(--font-body)", fontWeight: 500 }}>{current.label}</strong>
        {": "}
        {current.detail}{" "}
        <span className="num" style={{ color: "var(--color-ink)", fontFamily: "var(--font-body)", fontWeight: 500 }}>
          {current.metric}.
        </span>
      </figcaption>
    </figure>
  );
}
