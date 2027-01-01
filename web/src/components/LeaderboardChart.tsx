import { useState } from "react";
import { MODEL_META, MODELS_ORDER, type ModelKey, type SlmData } from "../types";

type MetricMode = "multidoc_f1" | "multidoc_mg" | "singledoc_mg" | "winrate" | "rep";

export function LeaderboardChart({ data }: { data: SlmData }) {
  const [mode, setMode] = useState<MetricMode>("multidoc_f1");
  const isScore10 = mode === "multidoc_mg" || mode === "singledoc_mg";
  const maxVal = isScore10 ? 10 : 100;
  const ticks = isScore10 ? [0, 2.5, 5, 7.5, 10] : [0, 25, 50, 75, 100];

  const getValue = (key: ModelKey) => {
    const m = data.evals.models[key];
    if (mode === "multidoc_f1") return m.multidoc.refusal_f1 * 100;
    if (mode === "multidoc_mg") return m.multidoc.medgemma_10;
    if (mode === "singledoc_mg") return m.singledoc.medgemma_10;
    if (mode === "rep") return m.singledoc.rep_4gram_pct;
    if (key === "sft") return 50;
    return m.h2h_vs_sft?.decisive_win_rate_pct ?? 0;
  };

  const formatVal = (key: ModelKey) => {
    const m = data.evals.models[key];
    if (mode === "multidoc_f1") return `${m.multidoc.refusal_f1.toFixed(3)} (${m.multidoc.answerable_recall_pct}% ans)`;
    if (mode === "multidoc_mg") return `${m.multidoc.medgemma_10.toFixed(2)} / 10 (${m.multidoc.pass_7plus_pct}% >=7)`;
    if (mode === "singledoc_mg") return `${m.singledoc.medgemma_10.toFixed(2)} / 10 (${m.singledoc.pass_7plus_pct}% >=7)`;
    if (mode === "rep") return `${m.singledoc.rep_4gram_pct.toFixed(1)}% (lower better)`;
    if (key === "sft") return "baseline (50%)";
    if (!m.h2h_vs_sft) return "n/a";
    const [lo, hi] = m.h2h_vs_sft.wilson_95_ci;
    return `${m.h2h_vs_sft.decisive_win_rate_pct.toFixed(1)}% [${lo}-${hi}%]`;
  };

  const models = mode === "winrate" ? MODELS_ORDER.filter((k) => k !== "base") : MODELS_ORDER;
  const svgH = 68 + models.length * 36;

  return (
    <div>
      <div className="pill-row" role="group" aria-label="Leaderboard metric selector">
        <button type="button" className="tab-pill" aria-pressed={mode === "multidoc_f1"} onClick={() => setMode("multidoc_f1")}>
          Multi-doc RAFT F1
        </button>
        <button type="button" className="tab-pill" aria-pressed={mode === "multidoc_mg"} onClick={() => setMode("multidoc_mg")}>
          Multi-doc MedGemma (/10)
        </button>
        <button type="button" className="tab-pill" aria-pressed={mode === "singledoc_mg"} onClick={() => setMode("singledoc_mg")}>
          Single-doc MedGemma (/10)
        </button>
        <button type="button" className="tab-pill" aria-pressed={mode === "winrate"} onClick={() => setMode("winrate")}>
          Swapped Win vs SFT
        </button>
        <button type="button" className="tab-pill" aria-pressed={mode === "rep"} onClick={() => setMode("rep")}>
          4-gram Repetition
        </button>
      </div>

      <figure className="specimen specimen--paper" aria-label="Six-model evaluation chart">
        <svg viewBox={`0 0 780 ${svgH}`} width="100%" role="img" aria-label={`Six-model comparison by ${mode}`}>
          {ticks.map((t) => {
            const x = 116 + (t / maxVal) * 440;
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
                <text x={x} y={svgH - 20} textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-body)" fontSize="12">
                  {mode === "winrate" && t === 50 ? "50% tie" : mode === "multidoc_f1" ? (t / 100).toFixed(2) : isScore10 ? t : `${t}%`}
                </text>
              </g>
            );
          })}

          {models.map((key, i) => {
            const y = 28 + i * 36;
            const val = getValue(key);
            const barW = Math.max(2, (val / maxVal) * 440);
            const isLead =
              (mode === "multidoc_f1" && key === "raft") ||
              (mode === "multidoc_mg" && key === "raft") ||
              (mode === "singledoc_mg" && key === "raft") ||
              (mode === "winrate" && key === "dpo") ||
              (mode === "rep" && key === "dpo");

            const wr = data.evals.models[key].h2h_vs_sft;
            const ciLo = wr ? 116 + (wr.wilson_95_ci[0] / 100) * 440 : 0;
            const ciHi = wr ? 116 + (wr.wilson_95_ci[1] / 100) * 440 : 0;

            return (
              <g key={`${mode}-${key}`}>
                <text x="104" y={y + 15} textAnchor="end" fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="13.5" fontWeight="500">
                  {MODEL_META[key].short}
                </text>

                {mode !== "winrate" ? (
                  <>
                    <rect x="116" y={y + 2} width="440" height="19" rx="3" fill="var(--color-track)" />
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
                        <circle cx={116 + (wr.decisive_win_rate_pct / 100) * 440} cy={y + 11} r="6" fill={isLead || key === "raft" ? "var(--color-accent)" : "var(--chart-2)"} />
                      </>
                    ) : (
                      <circle cx={116 + 0.5 * 440} cy={y + 11} r="5" fill="var(--color-paper)" stroke="var(--color-ink)" strokeWidth="2" />
                    )}
                  </g>
                )}

                <text x="568" y={y + 15} fill="var(--color-ink)" fontFamily="var(--font-metric)" fontSize="12.5" fontWeight={isLead ? "600" : "400"} style={{ fontVariantNumeric: "var(--num-style)" }}>
                  {formatVal(key)}
                </text>
              </g>
            );
          })}
        </svg>
        <figcaption className="specimen-caption">
          {mode === "multidoc_f1" && "4-passage distractor retrieval (n = 300, 10% unanswerable): RAFT leads at 0.795 F1 and 94.8% answerable recall."}
          {mode === "multidoc_mg" && "MedGemma-2-26B pointwise score on 4-passage retrieval (n = 300): RAFT leads at 5.27/10 (44.3% >= 7)."}
          {mode === "singledoc_mg" && "MedGemma-2-26B pointwise score on single-doc QA (n = 240): RAFT leads at 7.30/10 (68.3% >= 7)."}
          {mode === "winrate" && "Position-swapped head-to-head vs SFT (n = 300) with Wilson 95% CIs: DPO 80.8%, RAFT 69.6%."}
          {mode === "rep" && "Share of responses containing repeated 4-grams (lower is cleaner): DPO cuts repetition to 2.9%."}
        </figcaption>
      </figure>
    </div>
  );
}
