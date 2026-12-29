import { useState } from "react";

type KlMode = "verifiable" | "loose";

export function KlCollapseSvg() {
  const [mode, setMode] = useState<KlMode>("verifiable");
  const isSafe = mode === "verifiable";

  return (
    <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-xl)" }} aria-label="Interactive KL leash and refusal collapse diagram">
      <div className="pill-row" role="group" aria-label="KL regime selector" style={{ marginBottom: "var(--space-sm)" }}>
        <button type="button" className="tab-pill" aria-pressed={isSafe} onClick={() => setMode("verifiable")}>
          Tuned verifiable KL (GRPO)
        </button>
        <button type="button" className="tab-pill" aria-pressed={!isSafe} onClick={() => setMode("loose")}>
          Loose preference KL (DPO / PPO)
        </button>
      </div>

      <svg viewBox="0 0 740 214" width="100%" role="img" aria-label="Policy trajectory along KL divergence showing grounded ridge versus refusal collapse cliff">
        {/* Safe and cliff zones */}
        <rect x="64" y="20" width="380" height="142" rx="4" fill="var(--tint-moss)" />
        <rect x="444" y="20" width="268" height="142" rx="4" fill="var(--tint-clay)" />
        <line x1="444" y1="20" x2="444" y2="162" stroke="var(--color-clay)" strokeWidth="1.3" strokeDasharray="5 5" />

        <text x="80" y="39" fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="12.5" fontWeight="600">
          Grounded regime (low KL drift)
        </text>
        <text x="458" y="39" fill="var(--color-clay)" fontFamily="var(--font-body)" fontSize="12.5" fontWeight="600">
          Reward-hacking cliff (100% lazy refusal)
        </text>

        {/* Axes */}
        <line x1="64" y1="162" x2="712" y2="162" stroke="var(--color-rule-2)" strokeWidth="1.2" />
        <line x1="64" y1="20" x2="64" y2="162" stroke="var(--color-rule-2)" strokeWidth="1.2" />
        <text x="388" y="192" textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-body)" fontSize="12">
          Policy drift KL(pi || pi_SFT)
        </text>
        <text x="24" y="96" textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-body)" fontSize="12" transform="rotate(-90 24 96)">
          Grounding %
        </text>

        {/* Trajectory curves */}
        <path
          d="M 118 82 C 210 66, 300 58, 392 56"
          fill="none"
          stroke="var(--chart-1)"
          strokeWidth={isSafe ? "3" : "1.6"}
          opacity={isSafe ? 1 : 0.4}
          strokeLinecap="round"
        />
        <path
          d="M 118 82 C 250 84, 380 88, 456 106 C 516 122, 562 146, 636 150"
          fill="none"
          stroke="var(--color-clay)"
          strokeWidth={!isSafe ? "3" : "1.6"}
          opacity={!isSafe ? 1 : 0.4}
          strokeLinecap="round"
        />

        {/* Animated active pulse */}
        <path
          key={mode}
          className="svg-flow"
          d={isSafe ? "M 118 82 C 210 66, 300 58, 392 56" : "M 118 82 C 250 84, 380 88, 456 106 C 516 122, 562 146, 636 150"}
          fill="none"
          stroke={isSafe ? "var(--color-accent)" : "var(--color-clay)"}
          strokeWidth="2.4"
        />

        {/* SFT anchor */}
        <circle cx="118" cy="82" r="6" fill="var(--color-well)" stroke="var(--color-ink)" strokeWidth="2" />
        <text x="118" y="106" textAnchor="middle" fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="12" fontWeight="600">
          SFT (97.7%)
        </text>

        {/* GRPO endpoint */}
        <circle cx="392" cy="56" r={isSafe ? "8" : "5.5"} fill="var(--chart-1)" stroke="var(--color-well)" strokeWidth="2" />
        <text x="392" y="80" textAnchor="middle" fill="var(--color-ink)" fontFamily="var(--font-metric)" fontSize="12" fontWeight="600">
          GRPO tuned (98.2%)
        </text>

        {/* Collapse endpoint */}
        <circle cx="636" cy="150" r={!isSafe ? "8" : "5.5"} fill="var(--color-clay)" stroke="var(--color-well)" strokeWidth="2" />
        <text x="614" y="134" textAnchor="middle" fill="var(--color-clay)" fontFamily="var(--font-metric)" fontSize="12" fontWeight="600">
          DPO / PPO loose (80/80 FP)
        </text>
      </svg>

      <figcaption className="specimen-caption">
        {isSafe
          ? "Rule-based GRPO (kl = 0.01) stayed inside the grounded regime, lifting numeric grounding to 98.21% with zero refusal collapse."
          : "Loosening KL on preference-based DPO (beta = 0.05) and RLAIF PPO (kl = 0.02) triggered 100% lazy refusal (80/80 false positives)."}
      </figcaption>
    </figure>
  );
}
