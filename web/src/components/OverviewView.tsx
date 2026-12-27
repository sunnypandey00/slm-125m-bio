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
              <span className="figure-num">125.8M</span>
              <span className="figure-label">Verified Llama parameters</span>
              <span className="figure-note">Random init, tied embeddings, 12 layers, 16,384 vocab</span>
            </div>
            <div className="figure-item animate-rise animate-delay-2">
              <span className="figure-num">1.63B</span>
              <span className="figure-label">Packed training tokens</span>
              <span className="figure-note">3.26B seen across 2 epochs, zero padding waste</span>
            </div>
            <div className="figure-item animate-rise animate-delay-3">
              <span className="figure-num">$24.10</span>
              <span className="figure-label">Total cloud compute</span>
              <span className="figure-note">Data prep, pretraining, alignment, and live serving</span>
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
        <div className="shell" style={{ display: "flex", flexDirection: "column", gap: "var(--space-lg)", alignItems: "flex-start" }}>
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
      </section>
    </div>
  );
}
