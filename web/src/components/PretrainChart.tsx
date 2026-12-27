import { useState } from "react";
import type { SlmData } from "../types";

type CurveKey = "val_ppl" | "loss" | "lr" | "grad_norm" | "tps";

export function PretrainChart({ data }: { data: SlmData }) {
  const [metric, setMetric] = useState<CurveKey>("val_ppl");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const isEval = metric === "val_ppl";
  const points = isEval
    ? data.pretrain.eval_curve.map((p) => ({ x: p.step, tok: p.tokens_m, y: p.val_ppl, epoch: p.epoch }))
    : data.pretrain.train_curve.map((p) => ({
        x: p.step,
        tok: p.tokens_m,
        y: metric === "loss" ? p.loss : metric === "lr" ? p.lr * 1e4 : metric === "grad_norm" ? p.grad_norm : p.tps,
        epoch: p.epoch,
      }));

  const maxX = 6218;
  const ys = points.map((p) => p.y);
  const rawMax = Math.max(...ys);
  const minY = metric === "val_ppl" ? 12 : metric === "loss" ? 2 : 0;
  const maxY = rawMax * 1.06;

  const W = 740;
  const H = 290;
  const padL = 62;
  const padR = 24;
  const padT = 22;
  const padB = 42;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;

  const sx = (x: number) => padL + (x / maxX) * innerW;
  const sy = (y: number) => padT + innerH - ((y - minY) / Math.max(1e-6, maxY - minY)) * innerH;

  const pathD = points.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(" ");
  const firstPt = points[0];
  const lastPt = points[points.length - 1];
  const fillD = `${pathD} L ${sx(lastPt.x).toFixed(1)} ${(padT + innerH).toFixed(1)} L ${sx(firstPt.x).toFixed(1)} ${(padT + innerH).toFixed(1)} Z`;
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => minY + (maxY - minY) * f);
  const ep1X = sx(3109);
  const activePt = hoverIdx !== null ? points[Math.min(points.length - 1, Math.max(0, hoverIdx))] : points[points.length - 1];

  const unitLabel =
    metric === "val_ppl"
      ? "val PPL"
      : metric === "loss"
        ? "loss"
        : metric === "lr"
          ? "×10⁻⁴ LR"
          : metric === "grad_norm"
            ? "grad norm"
            : "M tok/s";

  return (
    <div>
      <div className="pill-row" role="group" aria-label="Pretraining curve selector">
        <button type="button" className="tab-pill" aria-pressed={metric === "val_ppl"} onClick={() => setMetric("val_ppl")}>Val perplexity</button>
        <button type="button" className="tab-pill" aria-pressed={metric === "loss"} onClick={() => setMetric("loss")}>Train loss</button>
        <button type="button" className="tab-pill" aria-pressed={metric === "lr"} onClick={() => setMetric("lr")}>Cosine LR</button>
        <button type="button" className="tab-pill" aria-pressed={metric === "grad_norm"} onClick={() => setMetric("grad_norm")}>Grad norm</button>
        <button type="button" className="tab-pill" aria-pressed={metric === "tps"} onClick={() => setMetric("tps")}>Throughput</button>
      </div>

      <figure className="specimen" aria-label={`Pretraining ${unitLabel} chart`}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          width="100%"
          role="img"
          aria-label={`Measured pretraining curve for ${unitLabel} across 6218 steps`}
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * W;
            const targetStep = ((relX - padL) / innerW) * maxX;
            let best = 0;
            let dist = Infinity;
            points.forEach((p, idx) => {
              const d = Math.abs(p.x - targetStep);
              if (d < dist) {
                dist = d;
                best = idx;
              }
            });
            setHoverIdx(best);
          }}
        >
          <defs>
            <linearGradient id="pretrain-fade" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--chart-1)" stopOpacity="0.16" />
              <stop offset="100%" stopColor="var(--chart-1)" stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* Horizontal gridlines */}
          {yTicks.map((t, i) => (
            <g key={i}>
              <line x1={padL} y1={sy(t)} x2={W - padR} y2={sy(t)} stroke="var(--color-rule)" strokeWidth="1" />
              <text x={padL - 10} y={sy(t) + 4} textAnchor="end" fill="var(--color-muted)" fontSize="12.5" fontFamily="var(--font-metric)">
                {t.toFixed(metric === "val_ppl" ? 1 : 2)}
              </text>
            </g>
          ))}

          {/* Epoch boundary marker */}
          <line x1={ep1X} y1={padT} x2={ep1X} y2={padT + innerH} stroke="var(--color-rule-2)" strokeWidth="1.2" />
          <text x={ep1X - 8} y={padT + 14} textAnchor="end" fill="var(--color-muted)" fontSize="12.5" fontFamily="var(--font-body)">
            Epoch 1 (1.63B)
          </text>
          <text x={W - padR} y={padT + 14} textAnchor="end" fill="var(--color-muted)" fontSize="12.5" fontFamily="var(--font-body)">
            Epoch 2 (3.26B)
          </text>

          {/* Soft gradient fill */}
          <path d={fillD} fill="url(#pretrain-fade)" />

          {/* Animated stroke line */}
          <path
            key={metric}
            className="svg-draw"
            pathLength={1}
            d={pathD}
            fill="none"
            stroke="var(--chart-1)"
            strokeWidth="2.4"
            strokeLinejoin="round"
            strokeLinecap="round"
          />

          {/* Eval dots */}
          {isEval &&
            points.map((p) => (
              <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r="4" fill="var(--color-paper)" stroke="var(--chart-1)" strokeWidth="1.8" />
            ))}

          {/* Active crosshair */}
          {activePt && (
            <g>
              <line x1={sx(activePt.x)} y1={padT} x2={sx(activePt.x)} y2={padT + innerH} stroke="var(--color-accent)" strokeWidth="1" opacity="0.55" />
              <circle cx={sx(activePt.x)} cy={sy(activePt.y)} r="6" fill="var(--color-accent)" />
            </g>
          )}

          {/* X-axis ticks */}
          {[0, 1500, 3109, 4500, 6218].map((s) => (
            <text key={s} x={sx(s)} y={H - 12} textAnchor="middle" fill="var(--color-muted)" fontSize="11.5" fontFamily="var(--font-metric)">
              {s.toLocaleString()}
            </text>
          ))}
        </svg>

        <figcaption className="specimen-caption">
          Step <span className="num">{activePt.x.toLocaleString()}</span> ({(activePt.tok / 1000).toFixed(2)}B tokens seen):{" "}
          <strong style={{ color: "var(--color-ink)", fontFamily: "var(--font-metric)", fontWeight: 500 }} className="num">
            {activePt.y.toFixed(metric === "val_ppl" ? 2 : 3)} {unitLabel}
          </strong>
          {metric === "val_ppl" ? " (y-axis starts at 12 to show epoch 2 flattening clearly)." : "."}
        </figcaption>
      </figure>
    </div>
  );
}
