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
  { id: "corpus", label: "Corpus", sub: "1.63B tok", x: 16, y: 20, w: 116, detail: "PubMed articles, abstracts, MedRAG textbooks, and fineweb-edu cleaned and LSH deduplicated.", metric: "2.76M clean docs" },
  { id: "bpe", label: "16K BPE", sub: "+20.4%", x: 152, y: 20, w: 116, detail: "Custom byte-level biomedical tokenizer with 7 chat special tokens.", metric: "4.89 vs 4.06 chars/tok" },
  { id: "pretrain", label: "Base", sub: "8xH100", x: 288, y: 20, w: 116, detail: "125.8M random-init Llama trained 2 epochs (3.26B tokens seen, bf16 DDP).", metric: "Val PPL 14.48" },
  { id: "instruct", label: "Instruct", sub: "9,432 rows", x: 424, y: 20, w: 132, detail: "6 balanced format tasks (summarize, extract JSON, compare, paraphrase, bullets, order).", metric: "95% valid JSON" },
  { id: "sft", label: "SFT", sub: "20K QA", x: 16, y: 190, w: 108, detail: "18K closed-book + 2K grounded QA with dual-mode prompt templates.", metric: "0% false closed refusal" },
  { id: "dpo", label: "DPO", sub: "80.8% win", x: 166, y: 120, w: 116, detail: "Length-normalized per-token DPO on 2,336 MedGemma-2 swapped pairs.", metric: "2.9% rep, 100% num" },
  { id: "grpo", label: "GRPO", sub: "100% faith", x: 166, y: 190, w: 116, detail: "1,200 prompts x 6 online rollouts with verifiable rewards and k3 KL.", metric: "98.6% numeric" },
  { id: "rlaif", label: "RLAIF+PPO", sub: "84.5% RM", x: 166, y: 260, w: 116, detail: "Bradley-Terry reward model + 180 KL-clipped PPO updates.", metric: "99.5% numeric" },
  { id: "raft", label: "RAFT", sub: "0.795 F1", x: 320, y: 120, w: 112, detail: "Trained on top of DPO with 19,442 multi-doc rows (1 gold + 3 distractors, 10% no-gold).", metric: "7.30/10 MedGemma-2" },
  { id: "eval", label: "Dual Eval", sub: "6 models", x: 454, y: 190, w: 102, detail: "4 benchmarks + MedGemma-2-26B pointwise and swapped head-to-head judging.", metric: "$39.14 total compute" },
];

export function PipelineSvg() {
  const [active, setActive] = useState<string>("raft");
  const current = STAGES.find((s) => s.id === active) ?? STAGES[8];

  return (
    <figure className="specimen animate-rise animate-delay-1" aria-label="Interactive biomedical SLM pipeline diagram">
      <svg
        viewBox="0 0 572 344"
        width="100%"
        role="img"
        aria-label="Pipeline showing Corpus to Base to Instruct to SFT, branching into DPO, GRPO, and RLAIF+PPO, then DPO into RAFT, and all six checkpoints into Dual Eval"
        style={{ display: "block" }}
      >
        <defs>
          <marker id="pipe-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1 L 7 4 L 1 7" fill="none" stroke="var(--color-accent)" strokeWidth="1.4" strokeLinecap="round" />
          </marker>
        </defs>

        {/* Static pipeline rails */}
        <g fill="none" stroke="var(--color-rule-2)" strokeWidth="1.5">
          {/* Row 1 serial */}
          <path d="M 132 49 L 152 49" markerEnd="url(#pipe-arrow)" />
          <path d="M 268 49 L 288 49" markerEnd="url(#pipe-arrow)" />
          <path d="M 404 49 L 424 49" markerEnd="url(#pipe-arrow)" />

          {/* Instruct to SFT */}
          <path d="M 490 78 L 490 94 Q 490 100 484 100 L 76 100 Q 70 100 70 106 L 70 190" markerEnd="url(#pipe-arrow)" />

          {/* SFT to 3 parallel RL */}
          <path d="M 124 219 L 144 219 L 144 149 L 166 149" markerEnd="url(#pipe-arrow)" />
          <path d="M 124 219 L 166 219" markerEnd="url(#pipe-arrow)" />
          <path d="M 124 219 L 144 219 L 144 289 L 166 289" markerEnd="url(#pipe-arrow)" />

          {/* DPO to RAFT */}
          <path d="M 282 149 L 320 149" markerEnd="url(#pipe-arrow)" />

          {/* Fan-in to Dual Eval */}
          <path d="M 432 149 L 444 149 L 444 219 L 454 219" markerEnd="url(#pipe-arrow)" />
          <path d="M 282 219 L 454 219" markerEnd="url(#pipe-arrow)" />
          <path d="M 282 289 L 444 289 L 444 219 L 454 219" markerEnd="url(#pipe-arrow)" />
        </g>

        {/* Animated winning path */}
        <g fill="none" stroke="var(--color-accent)" strokeWidth="1.7" opacity="0.72">
          <path className="svg-flow" d="M 132 49 L 152 49 M 268 49 L 288 49 M 404 49 L 424 49" />
          <path className="svg-flow" d="M 490 78 L 490 94 Q 490 100 484 100 L 76 100 Q 70 100 70 106 L 70 190" />
          <path className="svg-flow" d="M 124 219 L 144 219 L 144 149 L 166 149 M 282 149 L 320 149 M 432 149 L 444 149 L 444 219 L 454 219" />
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
                x="11"
                y="25"
                fill={isSel ? "var(--color-selected-fg)" : "var(--color-ink)"}
                fontFamily="var(--font-display)"
                fontSize="14.5"
                fontWeight="var(--display-weight)"
              >
                {st.label}
              </text>
              <text
                x="11"
                y="43"
                fill={isSel ? "var(--color-selected-sub)" : "var(--color-muted)"}
                fontFamily="var(--font-metric)"
                fontSize="11.5"
                fontWeight="500"
              >
                {st.sub}
              </text>
            </g>
          );
        })}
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
