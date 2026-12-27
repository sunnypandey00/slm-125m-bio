import { useState } from "react";

interface StageInfo {
  id: string;
  label: string;
  sub: string;
  x: number;
  y: number;
  w: number;
  detail: string;
  metric: string;
}

const STAGES: StageInfo[] = [
  { id: "corpus", label: "Corpus", sub: "4 sources", x: 18, y: 26, w: 118, detail: "Streamed PubMed Central, PubMed abstracts, MedRAG textbooks, and fineweb-edu parquet shards.", metric: "2.80M streamed docs" },
  { id: "dedup", label: "LSH dedup", sub: "12.2 s", x: 158, y: 26, w: 118, detail: "Vectorized 4×8 banded NumPy LSH plus 13-gram decontamination against PubMedQA and MedMCQA.", metric: "1,100 near-dups, 173 contam removed" },
  { id: "bpe", label: "16K BPE", sub: "+20.4%", x: 298, y: 26, w: 118, detail: "Fresh byte-level BPE with seven chat tokens, outperforming GPT-2 50K on clinical prose.", metric: "4.89 vs 4.06 chars/token" },
  { id: "pretrain", label: "Pretrain", sub: "8×H100", x: 438, y: 26, w: 118, detail: "125,848,320 random-init Llama params trained 2 epochs (3.26B tokens seen, bf16 DDP).", metric: "Val PPL 14.48 ($20.11)" },
  { id: "sft", label: "SFT", sub: "11,627", x: 18, y: 184, w: 110, detail: "Loss-masked grounded QA plus 1,200 multi-task rows on held-out biomedical chunks, 9.99% refusal cap.", metric: "Grounding 72.3% to 97.7% (n=240)" },
  { id: "dpo", label: "DPO", sub: "Safe / Loose", x: 188, y: 116, w: 136, detail: "Branched directly from SFT on position-bias-filtered preference triplets (47.9% flips dropped).", metric: "Val reward acc 82.6%" },
  { id: "grpo", label: "GRPO", sub: "Tight / Tuned", x: 188, y: 184, w: 136, detail: "Branched directly from SFT using critic-free deterministic grounding and refusal rewards.", metric: "98.2% grounding (tuned, n=160)" },
  { id: "rlaif", label: "RLAIF", sub: "Safe / Loose", x: 188, y: 252, w: 136, detail: "Branched directly from SFT with a Bradley-Terry reward model and KL-regularized PPO.", metric: "52.5% win rate vs SFT" },
  { id: "raft", label: "RAFT", sub: "20W / 0L", x: 188, y: 320, w: 136, detail: "Branched directly from SFT with 1 golden passage, 3 distractors, and 18.94% no-golden rows.", metric: "Multi-doc F1 0.724 vs SFT 0.418" },
  { id: "eval", label: "Eval", sub: "9 models", x: 400, y: 184, w: 132, detail: "Evaluates Base, SFT, and all 7 RL/RAFT variants on single-doc and 4-passage distractor benchmarks with position-swapped 95% CIs.", metric: "$23.93 training compute" },
];

export function PipelineSvg() {
  const [active, setActive] = useState<string>("pretrain");
  const current = STAGES.find((s) => s.id === active) ?? STAGES[3];

  return (
    <figure className="specimen animate-rise animate-delay-1" aria-label="Interactive biomedical SLM pipeline diagram">
      <svg
        viewBox="0 0 572 396"
        width="100%"
        role="img"
        aria-label="Ten-stage biomedical SLM pipeline showing four parallel post-training branches from SFT"
        style={{ display: "block" }}
      >
        <defs>
          <marker id="pipe-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1 L 7 4 L 1 7" fill="none" stroke="var(--color-accent)" strokeWidth="1.4" strokeLinecap="round" />
          </marker>
        </defs>

        {/* Pretraining serial chain */}
        <g fill="none" stroke="var(--color-rule-2)" strokeWidth="1.5">
          <path d="M 136 55 L 158 55" markerEnd="url(#pipe-arrow)" />
          <path d="M 276 55 L 298 55" markerEnd="url(#pipe-arrow)" />
          <path d="M 416 55 L 438 55" markerEnd="url(#pipe-arrow)" />
          {/* Pretrain to SFT */}
          <path d="M 497 84 L 497 96 Q 497 102 491 102 L 79 102 Q 73 102 73 108 L 73 184" markerEnd="url(#pipe-arrow)" />

          {/* Parallel fan-out from SFT */}
          <path d="M 128 213 L 154 213 L 154 145 L 188 145" markerEnd="url(#pipe-arrow)" />
          <path d="M 128 213 L 188 213" markerEnd="url(#pipe-arrow)" />
          <path d="M 128 213 L 154 213 L 154 281 L 188 281" markerEnd="url(#pipe-arrow)" />
          <path d="M 128 213 L 154 213 L 154 349 L 188 349" markerEnd="url(#pipe-arrow)" />

          {/* Fan-in to Eval */}
          <path d="M 324 145 L 362 145 L 362 213 L 400 213" markerEnd="url(#pipe-arrow)" />
          <path d="M 324 213 L 400 213" markerEnd="url(#pipe-arrow)" />
          <path d="M 324 281 L 362 281 L 362 213 L 400 213" markerEnd="url(#pipe-arrow)" />
          <path d="M 324 349 L 362 349 L 362 213 L 400 213" markerEnd="url(#pipe-arrow)" />
        </g>

        {/* Animated flow pulses */}
        <g fill="none" stroke="var(--color-accent)" strokeWidth="1.6" opacity="0.65">
          <path className="svg-flow" d="M 136 55 L 158 55 M 276 55 L 298 55 M 416 55 L 438 55" />
          <path className="svg-flow" d="M 497 84 L 497 96 Q 497 102 491 102 L 79 102 Q 73 102 73 108 L 73 184" />
          <path className="svg-flow" d="M 128 213 L 188 213 M 324 213 L 400 213" />
        </g>

        {/* Stage nodes */}
        {STAGES.map((st) => {
          const isSel = st.id === active;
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
                width={st.w}
                height="58"
                rx="6"
                fill={isSel ? "var(--color-selected-bg)" : "var(--color-well)"}
                stroke={isSel ? "var(--color-selected-border)" : "var(--color-rule-2)"}
                strokeWidth={isSel ? "1.6" : "1"}
              />
              <text
                x="12"
                y="25"
                fill={isSel ? "var(--color-selected-fg)" : "var(--color-ink)"}
                fontFamily="var(--font-display)"
                fontSize="15.5"
                fontWeight="var(--display-weight)"
              >
                {st.label}
              </text>
              <text
                x="12"
                y="43"
                fill={isSel ? "var(--color-selected-sub)" : "var(--color-muted)"}
                fontFamily="var(--font-metric)"
                fontSize="12"
                fontWeight="500"
              >
                {st.sub}
              </text>
            </g>
          );
        })}

        {/* Prevent transform override */}
        <g transform="translate(494, 326)" aria-hidden="true">
          <g className="botanical-drift">
            {[0, 1, 2, 3].map((r) =>
              [0, 1, 2, 3].map((c) => (
                <rect
                  key={`${r}-${c}`}
                  x={c * 13}
                  y={r * 13}
                  width="10"
                  height="10"
                  rx="2"
                  fill={c <= r ? (c === r ? "var(--chart-1)" : "var(--color-cool-soft)") : "var(--color-inset)"}
                  stroke={c <= r ? "var(--chart-1)" : "var(--color-rule)"}
                  strokeWidth="1"
                />
              ))
            )}
          </g>
        </g>
      </svg>

      <figcaption className="specimen-caption">
        <strong style={{ color: "var(--color-ink)", fontFamily: "var(--font-body)", fontWeight: 600 }}>{current.label}</strong>
        {": "}
        {current.detail}{" "}
        <span className="num" style={{ color: "var(--color-ink)", fontFamily: "var(--font-body)", fontWeight: 600 }}>
          {current.metric}.
        </span>
      </figcaption>
    </figure>
  );
}
