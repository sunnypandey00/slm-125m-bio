import { useState } from "react";
import type { RaftAblationRow } from "../types";

type AblationView = "singledoc" | "multidoc";

export function KlCollapseSvg({ ablations }: { ablations: RaftAblationRow[] }) {
  const [view, setView] = useState<AblationView>("singledoc");
  const isSingle = view === "singledoc";

  return (
    <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-xl)" }} aria-label="RAFT ordering and KL ablation chart">
      <div className="pill-row" role="group" aria-label="Ablation metric toggle" style={{ marginBottom: "var(--space-sm)" }}>
        <button type="button" className="tab-pill" aria-pressed={isSingle} onClick={() => setView("singledoc")}>
          Single-doc val F1 and refusal
        </button>
        <button type="button" className="tab-pill" aria-pressed={!isSingle} onClick={() => setView("multidoc")}>
          Multi-doc RAFT F1 and recall
        </button>
      </div>

      <svg viewBox="0 0 740 162" width="100%" role="img" aria-label="Comparison of DPO to RAFT, DPO to RAFT with KL, and SFT to RAFT">
        {ablations.map((row, idx) => {
          const y = 18 + idx * 46;
          const val = isSingle ? row.singledoc_f1 * 100 : row.multidoc_f1 * 100;
          const sub = isSingle ? `refusal ${row.singledoc_ref_pct.toFixed(1)}%` : `ans ${row.multidoc_ans_pct.toFixed(1)}%`;
          const w = Math.max(8, (val / 100) * 360);
          const isWinner = idx === 0;
          return (
            <g key={`${view}-${row.label}`}>
              <text x="192" y={y + 15} textAnchor="end" fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="13.5" fontWeight={isWinner ? "600" : "500"}>
                {row.label}
              </text>
              <rect x="206" y={y + 2} width="360" height="20" rx="3" fill="var(--color-track)" />
              <rect
                className="svg-bar"
                x="206"
                y={y + 2}
                width={w}
                height="20"
                rx="3"
                fill={isWinner ? "var(--color-selected-bar)" : idx === 1 ? "var(--chart-1)" : "var(--chart-ref)"}
                style={{ animationDelay: `${idx * 70}ms` }}
              />
              <text
                x="578"
                y={y + 16}
                fill="var(--color-ink)"
                fontFamily="var(--font-metric)"
                fontSize="12.5"
                fontWeight={isWinner ? "600" : "400"}
                style={{ fontVariantNumeric: "var(--num-style)" }}
              >
                {(val / 100).toFixed(3)} ({sub})
              </text>
            </g>
          );
        })}
      </svg>

      <figcaption className="specimen-caption">
        {isSingle
          ? "DPO before RAFT hit 0.952 val F1 (95.2% refusal), beating SFT to RAFT by +14.2 pts on refusal recall."
          : "With 10% clean no-golden data on a DPO parent, no-KL RAFT led multi-doc F1 (0.760 vs 0.717 with KL)."}
      </figcaption>
    </figure>
  );
}
