import { LeaderboardChart } from "./LeaderboardChart";
import { PipelineSvg } from "./PipelineSvg";
import type { SlmData, ViewKey } from "../types";

export function OverviewView({ data, onNavigate }: { data: SlmData; onNavigate: (v: ViewKey) => void }) {
  return (
    <div className="animate-view">
      {/* Stage hero band */}
      <section className="hero">
        <div className="shell hero-grid">
          <div className="hero-copy animate-rise">
            <h1>Biomedical SLM trained from scratch</h1>
            <p className="hero-lede">
              A 125.8M Llama-style model with custom 16K BPE tokenization, five post-training stages, and measured evaluation intervals.
            </p>
            <div className="hero-actions">
              <button type="button" className="btn btn--primary" onClick={() => onNavigate("playground")}>
                Open playground
              </button>
              <button type="button" className="btn" onClick={() => onNavigate("training")}>
                Explore analytics
              </button>
            </div>
            <p className="disclaimer-note">
              Research showcase only, not medical advice. All nine checkpoints live on Hugging Face.
            </p>
          </div>
          <PipelineSvg />
        </div>
      </section>

      {/* Monumental old-style figures */}
      <section className="section">
        <div className="shell">
          <div className="figures-row">
            <div className="figure-item animate-rise animate-delay-1">
              <div className="figure-head">
                <span className="figure-num">125.8M</span>
                <svg className="figure-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <rect x="3" y="4" width="18" height="4" rx="1.5" stroke="currentColor" strokeWidth="1.5" />
                  <rect x="3" y="10" width="18" height="4" rx="1.5" stroke="currentColor" strokeWidth="1.5" opacity="0.72" />
                  <rect x="3" y="16" width="18" height="4" rx="1.5" stroke="currentColor" strokeWidth="1.5" opacity="0.45" />
                </svg>
              </div>
              <span className="figure-label">Verified Llama parameters</span>
              <span className="figure-note">Random init, tied embeddings, 12 layers, 16,384 vocab</span>
            </div>
            <div className="figure-item animate-rise animate-delay-2">
              <div className="figure-head">
                <span className="figure-num">1.63B</span>
                <svg className="figure-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path d="M4 7h6M14 7h6M4 12h10M18 12h2M4 17h4M12 17h8" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
                  <circle cx="12" cy="7" r="1.5" fill="currentColor" />
                  <circle cx="16" cy="12" r="1.5" fill="currentColor" />
                  <circle cx="10" cy="17" r="1.5" fill="currentColor" />
                </svg>
              </div>
              <span className="figure-label">Packed training tokens</span>
              <span className="figure-note">3.26B seen across 2 epochs, zero padding waste</span>
            </div>
            <div className="figure-item animate-rise animate-delay-3">
              <div className="figure-head">
                <span className="figure-num">$23.93</span>
                <svg className="figure-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <rect x="6" y="6" width="12" height="12" rx="2" stroke="currentColor" strokeWidth="1.5" />
                  <path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" opacity="0.7" />
                  <rect x="9.5" y="9.5" width="5" height="5" rx="1" fill="currentColor" opacity="0.35" />
                </svg>
              </div>
              <span className="figure-label">Total training compute</span>
              <span className="figure-note">Data prep, pretraining, alignment, and evals</span>
            </div>
          </div>
        </div>
      </section>

      {/* Interactive six-model leaderboard */}
      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>How each training stage performs on unseen passages</h2>
            <p>
              Compare how each stage performs on multi-document retrieval, factual grounding, and safe abstention.
            </p>
          </div>
          <LeaderboardChart data={data} />
        </div>
      </section>

      {/* Editorial ink statement */}
      <section className="section section--ink">
        <div className="shell findings-grid">
          <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-lg)", alignItems: "flex-start" }}>
            <h2>Three findings that held up</h2>
            <ul className="findings-list">
              <li>
                <span className="findings-num">20W / 0L</span>
                <span>RAFT beat SFT on multi-document RAG (66.7% ± 6.0%, +30.6 pp refusal F1).</span>
              </li>
              <li>
                <span className="findings-num">98.2%</span>
                <span>Tuned verifiable GRPO led numeric grounding without collapse; looser-KL DPO and PPO hit 100% lazy refusals.</span>
              </li>
              <li>
                <span className="findings-num">47.9%</span>
                <span>Position-swapped judging caught and dropped order-biased flips during preference curation.</span>
              </li>
            </ul>
            <button type="button" className="btn btn--leaf" onClick={() => onNavigate("architecture")}>
              Inspect 125.8M architecture
            </button>
          </div>

          <svg className="findings-art" viewBox="0 0 240 240" fill="none" aria-hidden="true">
            <g className="botanical-drift">
              {[0, 1, 2, 3, 4].map((r) =>
                [0, 1, 2, 3, 4].map((c) => {
                  const active = c <= r;
                  const diag = c === r;
                  return (
                    <rect
                      key={`${r}-${c}`}
                      x={24 + c * 40}
                      y={24 + r * 40}
                      width="28"
                      height="28"
                      rx="5"
                      fill={diag ? "var(--color-band-ink-num)" : active ? "color-mix(in oklab, var(--color-band-ink-num) 22%, transparent)" : "transparent"}
                      stroke={active ? "var(--color-band-ink-num)" : "var(--color-band-ink-rule)"}
                      strokeWidth="1.2"
                      opacity={diag ? 0.92 : active ? 0.72 : 0.45}
                    />
                  );
                })
              )}
              <path
                className="svg-flow"
                d="M 38 38 L 78 78 L 118 118 L 158 158 L 198 198"
                stroke="var(--color-band-ink-fg)"
                strokeWidth="1.5"
                opacity="0.65"
              />
            </g>
          </svg>
        </div>
      </section>
    </div>
  );
}
