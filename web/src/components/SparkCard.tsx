export function SparkCard({
  title,
  headline,
  note,
  values,
  unit,
}: {
  title: string;
  headline: string;
  note: string;
  values: number[];
  unit: string;
}) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const W = 280;
  const H = 64;
  const pts = values.map((v, i) => {
    const x = (i / Math.max(1, values.length - 1)) * W;
    const y = H - 8 - ((v - min) / Math.max(1e-6, max - min)) * (H - 16);
    return { x, y };
  });
  const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
  const fillD = `${d} L ${W} ${H} L 0 ${H} Z`;
  const last = pts[pts.length - 1];
  const gradId = `spark-${title.replace(/[^a-z0-9]/gi, "").toLowerCase()}`;

  return (
    <figure className="specimen specimen--paper" style={{ margin: 0 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "var(--space-sm)", marginBottom: "var(--space-xs)" }}>
        <span style={{ fontWeight: 600, color: "var(--color-ink)" }}>{title}</span>
        <span className="num" style={{ fontFamily: "var(--font-metric)", fontSize: "1.25rem", fontWeight: "var(--metric-weight)", letterSpacing: "var(--metric-tracking)", color: "var(--color-ink)", fontVariantNumeric: "var(--font-num-style)" }}>
          {headline}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height="64" role="img" aria-label={`${title} curve in ${unit}`}>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--chart-1)" stopOpacity="0.18" />
            <stop offset="100%" stopColor="var(--chart-1)" stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={fillD} fill={`url(#${gradId})`} />
        <path className="svg-draw" pathLength={1} d={d} fill="none" stroke="var(--chart-1)" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
        {last && <circle cx={last.x} cy={last.y} r="3.5" fill="var(--color-well)" stroke="var(--chart-1)" strokeWidth="2" />}
      </svg>
      <figcaption className="specimen-caption">{note}</figcaption>
    </figure>
  );
}
