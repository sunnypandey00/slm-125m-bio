import { useState } from "react";

export function RopeWheelSvg() {
  const [posQ, setPosQ] = useState(18);
  const [posK, setPosK] = useState(6);

  const theta = 0.14;
  const angQ = posQ * theta;
  const angK = posK * theta;
  const rel = posQ - posK;
  const R = 64;
  const cx = 110;
  const cy = 104;

  const qx = cx + R * Math.cos(-angQ);
  const qy = cy + R * Math.sin(-angQ);
  const kx = cx + R * Math.cos(-angK);
  const ky = cy + R * Math.sin(-angK);
  const dot = Math.cos(angQ - angK);

  return (
    <figure className="specimen" style={{ marginBottom: "var(--space-xl)" }} aria-label="Interactive RoPE rotary position embedding diagram">
      <div className="ring-layout">
        <svg viewBox="0 0 220 212" width="220" height="212" role="img" aria-label="Rotary embedding unit circle rotating query and key vectors by token position" style={{ flexShrink: 0 }}>
          {/* Unit circle */}
          <circle cx={cx} cy={cy} r={R} fill="var(--color-well)" stroke="var(--color-rule-2)" strokeWidth="1.2" />
          <line x1={cx - R - 10} y1={cy} x2={cx + R + 10} y2={cy} stroke="var(--color-rule)" strokeWidth="1" />
          <line x1={cx} y1={cy - R - 10} x2={cx} y2={cy + R + 10} stroke="var(--color-rule)" strokeWidth="1" />

          {/* Key vector */}
          <line x1={cx} y1={cy} x2={kx} y2={ky} stroke="var(--chart-2)" strokeWidth="2.4" strokeLinecap="round" />
          <circle cx={kx} cy={ky} r="5.5" fill="var(--chart-2)" stroke="var(--color-well)" strokeWidth="1.5" />
          <text x={kx + (kx >= cx ? 10 : -14)} y={ky + 4} fill="var(--color-muted)" fontFamily="var(--font-metric)" fontSize="12" fontWeight="600">
            k
          </text>

          {/* Query vector */}
          <line x1={cx} y1={cy} x2={qx} y2={qy} stroke="var(--color-accent)" strokeWidth="2.6" strokeLinecap="round" />
          <circle cx={qx} cy={qy} r="6" fill="var(--color-accent)" stroke="var(--color-well)" strokeWidth="1.5" />
          <text x={qx + (qx >= cx ? 10 : -14)} y={qy + 4} fill="var(--color-ink)" fontFamily="var(--font-metric)" fontSize="12" fontWeight="700">
            q
          </text>

          <circle cx={cx} cy={cy} r="3" fill="var(--color-ink)" />
          <text x={cx} y="198" textAnchor="middle" fill="var(--color-muted)" fontFamily="var(--font-metric)" fontSize="12">
            cos((m-n)theta) = {dot.toFixed(2)}
          </text>
        </svg>

        <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)", flex: "1 1 auto", width: "100%" }}>
          <div>
            <h3>Interactive RoPE relative rotation</h3>
            <p style={{ color: "var(--color-muted)", fontSize: "var(--text-sm)", marginTop: "var(--space-2xs)" }}>
              Scrub query and key positions to see how rotating 2D head pairs encodes exact relative distance (m - n = {rel}) inside Q·K without learned position tables.
            </p>
          </div>
          <div className="controls-grid">
            <div className="field">
              <label htmlFor="rope-q">Query token pos m: {posQ}</label>
              <input id="rope-q" type="range" min={0} max={48} step={1} value={posQ} onChange={(e) => setPosQ(Number(e.target.value))} />
            </div>
            <div className="field">
              <label htmlFor="rope-k">Key token pos n: {posK}</label>
              <input id="rope-k" type="range" min={0} max={48} step={1} value={posK} onChange={(e) => setPosK(Number(e.target.value))} />
            </div>
          </div>
        </div>
      </div>
    </figure>
  );
}
