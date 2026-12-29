export function DataFunnelSvg() {
  const stages = [
    { label: "Streamed", val: "2.80M", note: "4 public corpora", w: 416, fill: "var(--chart-3)" },
    { label: "Cleaned", val: "2.76M", note: "-2,038 boilerplate", w: 382, fill: "var(--chart-2)" },
    { label: "LSH dedup", val: "2.76M", note: "-1,180 dups in 12.2 s", w: 350, fill: "var(--chart-1)" },
    { label: "Decontam", val: "2.76M", note: "-173 eval overlaps", w: 320, fill: "var(--color-accent)" },
  ];

  return (
    <figure className="specimen specimen--paper" style={{ marginBottom: "var(--space-lg)" }} aria-label="Animated data hygiene pipeline funnel">
      <svg viewBox="0 0 460 198" width="100%" role="img" aria-label="Four-stage data hygiene funnel from 2.80M streamed documents to 2.76M clean decontaminated documents">
        {/* Center flow rail */}
        <line x1="230" y1="18" x2="230" y2="180" stroke="var(--color-rule)" strokeWidth="1.2" />
        <line className="svg-flow" x1="230" y1="18" x2="230" y2="180" stroke="var(--color-accent)" strokeWidth="1.6" opacity="0.55" />

        {stages.map((st, idx) => {
          const y = 12 + idx * 45;
          const x = (460 - st.w) / 2;
          return (
            <g key={st.label} className="svg-node">
              <rect
                className="svg-funnel-tier"
                x={x}
                y={y}
                width={st.w}
                height="34"
                rx="5"
                fill="var(--color-well)"
                stroke="var(--color-rule-2)"
                strokeWidth="1"
                style={{ animationDelay: `${idx * 90}ms` }}
              />
              <rect
                className="svg-bar"
                x={x}
                y={y}
                width="6"
                height="34"
                rx="3"
                fill={st.fill}
                style={{ animationDelay: `${idx * 90}ms` }}
              />
              <text x={x + 16} y={y + 21} fill="var(--color-ink)" fontFamily="var(--font-body)" fontSize="13" fontWeight="600">
                {st.label}
              </text>
              <text x="230" y={y + 21} textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-body)" fontSize="11.5">
                {st.note}
              </text>
              <text
                x={x + st.w - 14}
                y={y + 21}
                textAnchor="end"
                fill="var(--color-ink)"
                fontFamily="var(--font-metric)"
                fontSize="12.5"
                fontWeight="600"
                style={{ fontVariantNumeric: "var(--num-style)" }}
              >
                {st.val}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="specimen-caption">
        Every document passes deterministic filtering, 4×8 banded NumPy LSH, and 13-gram benchmark decontamination.
      </figcaption>
    </figure>
  );
}
