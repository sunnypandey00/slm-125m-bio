import { useState } from "react";

interface Slice {
  key: string;
  label: string;
  usd: number;
  share: number;
  fill: string;
  note: string;
}

export function ComputeRingSvg({ slices, grand }: { slices: Slice[]; grand: number }) {
  const [activeKey, setActiveKey] = useState<string>(slices[0]?.key ?? "pretrain");
  const active = slices.find((s) => s.key === activeKey) ?? slices[0];

  const R = 74;
  const C = 2 * Math.PI * R;
  let acc = 0;

  return (
    <figure className="specimen" aria-label="Interactive compute allocation donut chart">
      <div className="ring-layout">
        <svg viewBox="0 0 210 210" width="210" height="210" role="img" aria-label="Compute allocation ring chart across pretraining, post-training, and evaluations" style={{ flexShrink: 0 }}>
          {/* Base track ring */}
          <circle cx="105" cy="105" r={R} fill="none" stroke="var(--color-track)" strokeWidth="20" />

          <g transform="rotate(-90 105 105)">
            {slices.map((s, idx) => {
              const len = Math.max(4, (s.share / 100) * C - 3);
              const offset = -acc;
              acc += (s.share / 100) * C;
              const isSel = s.key === active?.key;
              return (
                <circle
                  key={s.key}
                  className="svg-ring-arc"
                  cx="105"
                  cy="105"
                  r={R}
                  fill="none"
                  stroke={s.fill}
                  strokeWidth={isSel ? "24" : "20"}
                  strokeDasharray={`${len} ${C}`}
                  strokeDashoffset={offset}
                  strokeLinecap="butt"
                  style={{ cursor: "pointer", animationDelay: `${idx * 120}ms`, transition: "stroke-width var(--dur-short) var(--ease-out)" }}
                  onMouseEnter={() => setActiveKey(s.key)}
                  onClick={() => setActiveKey(s.key)}
                />
              );
            })}
          </g>

          <text
            x="105"
            y="99"
            textAnchor="middle"
            fill="var(--color-ink)"
            fontFamily="var(--font-metric)"
            fontSize="24"
            fontWeight="700"
            style={{ fontVariantNumeric: "var(--num-style)" }}
          >
            ${active ? active.usd.toFixed(2) : grand.toFixed(2)}
          </text>
          <text x="105" y="120" textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-body)" fontSize="12.5" fontWeight="500">
            {active ? `${active.share.toFixed(1)}% of $${grand.toFixed(2)}` : "Total compute"}
          </text>
        </svg>

        <div className="ring-legend">
          {slices.map((s) => {
            const isSel = s.key === active?.key;
            return (
              <button
                key={s.key}
                type="button"
                className="ring-item"
                aria-pressed={isSel}
                onMouseEnter={() => setActiveKey(s.key)}
                onClick={() => setActiveKey(s.key)}
              >
                <span className="ring-swatch" style={{ background: s.fill }} aria-hidden="true" />
                <span className="ring-copy">
                  <span className="ring-title">{s.label}</span>
                  <span className="ring-note">{s.note}</span>
                </span>
                <span className="num ring-val">${s.usd.toFixed(2)}</span>
              </button>
            );
          })}
        </div>
      </div>
      <figcaption className="specimen-caption">
        Hover or select a slice to inspect exact spend. Synthetic generation and swapped judging ran on free-tier endpoints ($0).
      </figcaption>
    </figure>
  );
}
