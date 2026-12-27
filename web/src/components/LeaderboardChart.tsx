import { useState } from "react";
import { CORE_MODELS, MODEL_META, type ModelKey, type SlmData } from "../types";

type MetricMode = "multidoc" | "grounding" | "refusal" | "winrate" | "ppl";

const CHART_MODELS: ModelKey[] = ["base", "sft", "dpo", "grpo", "grpo_bold", "rlaif", "raft"];

export function LeaderboardChart({ data }: { data: SlmData }) {
  const [mode, setMode] = useState<MetricMode>("multidoc");
  const models = mode === "winrate" ? CORE_MODELS : CHART_MODELS;
  const maxVal = mode === "ppl" ? 32 : 100;
  const ticks = mode === "ppl" ? [0, 8, 16, 24, 32] : [0, 25, 50, 75, 100];

  const getValue = (key: ModelKey) => {
    if (mode === "multidoc") return (data.evals.ablation.multidoc[key]?.refusal_f1 ?? 0) * 100;
    const m = data.evals.ablation.single[key] ?? data.evals.metrics[key];
    if (mode === "grounding") return m.numeric_grounding_pct ?? 0;
    if (mode === "refusal") return m.refusal_f1 * 100;
    if (mode === "ppl") return m.val_ppl;
    if (key === "sft") return 50;
    return (data.evals.winrates[`${key}_vs_sft`]?.win_rate ?? 0.5) * 100;
  };

  const formatVal = (key: ModelKey) => {
    if (mode === "multidoc") {
      const m = data.evals.ablation.multidoc[key];
      return m ? `${m.refusal_f1.toFixed(3)} (rec ${m.refusal_recall.toFixed(2)})` : "-";
    }
    const m = data.evals.ablation.single[key] ?? data.evals.metrics[key];
    if (mode === "grounding") return `${(m.numeric_grounding_pct ?? 0).toFixed(2)}%`;
    if (mode === "refusal") return m.refusal_f1.toFixed(3);
    if (mode === "ppl") return m.val_ppl.toFixed(2);
    if (key === "sft") return "baseline (50%)";
    const wr = data.evals.winrates[`${key}_vs_sft`];
    return `${(wr.win_rate * 100).toFixed(1)}% ± ${(wr.ci95_half_width * 100).toFixed(1)}%`;
  };

  const svgH = 68 + models.length * 34;

  return (
    <div>
      <div className="pill-row" role="group" aria-label="Leaderboard metric selector">
        <button type="button" className="tab-pill" aria-pressed={mode === "multidoc"} onClick={() => setMode("multidoc")}>
          Multi-doc RAFT F1
        </button>
        <button type="button" className="tab-pill" aria-pressed={mode === "grounding"} onClick={() => setMode("grounding")}>
          Numeric grounding %
        </button>
        <button type="button" className="tab-pill" aria-pressed={mode === "refusal"} onClick={() => setMode("refusal")}>
          Single-doc refusal F1
        </button>
        <button type="button" className="tab-pill" aria-pressed={mode === "winrate"} onClick={() => setMode("winrate")}>
          Win rate vs SFT (95% CI)
        </button>
        <button type="button" className="tab-pill" aria-pressed={mode === "ppl"} onClick={() => setMode("ppl")}>
          Shared raw val PPL
        </button>
      </div>

      <figure className="specimen specimen--paper" aria-label="Model evaluation bar chart">
        <svg viewBox={`0 0 780 ${svgH}`} width="100%" role="img" aria-label={`Model comparison by ${mode}`}>
          {ticks.map((t) => {
            const x = 116 + (t / maxVal) * 480;
            return (
              <g key={t}>
                <line
                  x1={x}
                  y1={18}
                  x2={x}
                  y2={svgH - 42}
                  stroke={mode === "winrate" && t === 50 ? "var(--color-ink)" : "var(--color-rule)"}
                  strokeWidth={mode === "winrate" && t === 50 ? 1.2 : 1}
                />
                <text x={x} y={svgH - 20} textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-body)" fontSize="12.5">
                  {mode === "winrate" && t === 50 ? "50% (tie)" : mode === "refusal" || mode === "multidoc" ? (t / 100).toFixed(2) : mode === "ppl" ? t : `${t}%`}
                </text>
              </g>
            );
          })}

          {models.map((key, i) => {
            const y = 28 + i * 34;
            const val = getValue(key);
            const barW = Math.max(2, (val / maxVal) * 480);
            const isLead =
              (mode === "multidoc" && key === "raft") ||
              (mode === "grounding" && key === "grpo_bold") ||
              (mode === "refusal" && (key === "sft" || key === "grpo")) ||
              (mode === "winrate" && key === "rlaif") ||
              (mode === "ppl" && key === "base");

            const wr = key === "sft" ? null : data.evals.winrates[`${key}_vs_sft`];
            const ciLo = wr ? 116 + Math.max(0, wr.win_rate - wr.ci95_half_width) * 480 : 0;
            const ciHi = wr ? 116 + Math.min(1, wr.win_rate + wr.ci95_half_width) * 480 : 0;

            return (
              <g key={`${mode}-${key}`}>
                <text x="104" y={y + 15} textAnchor="end" fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="13.5" fontWeight="500">
                  {MODEL_META[key].short}
                </text>

                {mode !== "winrate" ? (
                  <>
                    <rect x="116" y={y + 2} width="480" height="19" rx="3" fill="var(--color-track)" />
                    <rect
                      className="svg-bar"
                      x="116"
                      y={y + 2}
                      width={barW}
                      height="19"
                      rx="3"
                      fill={isLead ? "var(--color-selected-bar)" : key === "base" ? "var(--chart-ref)" : "var(--chart-1)"}
                      style={{ animationDelay: `${i * 45}ms` }}
                    />
                  </>
                ) : (
                  <g>
                    {wr ? (
                      <>
                        <line x1={ciLo} y1={y + 11} x2={ciHi} y2={y + 11} stroke="var(--color-ink)" strokeWidth="2" />
                        <line x1={ciLo} y1={y + 5} x2={ciLo} y2={y + 17} stroke="var(--color-ink)" strokeWidth="1.6" />
                        <line x1={ciHi} y1={y + 5} x2={ciHi} y2={y + 17} stroke="var(--color-ink)" strokeWidth="1.6" />
                        <circle cx={116 + wr.win_rate * 480} cy={y + 11} r="6" fill={wr.significant_vs_50 ? "var(--color-accent)" : isLead ? "var(--chart-1)" : "var(--chart-2)"} />
                      </>
                    ) : (
                      <circle cx={116 + 0.5 * 480} cy={y + 11} r="5" fill="var(--color-paper)" stroke="var(--color-ink)" strokeWidth="2" />
                    )}
                  </g>
                )}

                <text x="610" y={y + 15} fill="var(--color-ink)" fontFamily="var(--font-metric)" fontSize="12.5" fontWeight={isLead ? "500" : "400"} style={{ fontVariantNumeric: "var(--font-num-style)" }}>
                  {formatVal(key)}
                </text>
              </g>
            );
          })}
        </svg>
        <figcaption className="specimen-caption">
          {mode === "multidoc" && "4-passage distractor RAG (60 golden + 3 distractors, 60 no-golden): RAFT jumped F1 from 0.418 (SFT) to 0.724 (+30.6 pp)."}
          {mode === "grounding" && "Share of generated numbers verified directly inside the source passage (n = 160). GRPO (tuned) reached 98.21%."}
          {mode === "refusal" && "Harmonic mean of refusal precision and recall on held-out single-passage QA (n = 160)."}
          {mode === "winrate" && "Single-passage position-swapped judge (n = 60). Multi-doc RAFT vs SFT scored 66.7% ± 6.0% (20W / 0L, significant)."}
          {mode === "ppl" && "Shared held-out raw biomedical validation slice. Lower is better; post-training reflects normal alignment tax."}
        </figcaption>
      </figure>
    </div>
  );
}
