import { useState } from "react";
import { PretrainChart } from "./PretrainChart";
import { SparkCard } from "./SparkCard";
import { ALL_MODELS, MODEL_META, type SlmData } from "../types";

export function TrainingView({ data }: { data: SlmData }) {
  const samples = data.pretrain.samples;
  const [stepIdx, setStepIdx] = useState(Math.max(0, samples.length - 1));
  const curSample = samples[stepIdx];

  const sftLosses = data.post.sft_train.curve.filter((c) => typeof c.loss === "number").map((c) => c.loss as number);
  const grpoRewards = data.post.grpo.curve.map((c) => c.reward);
  const rlaifScores = data.post.rlaif.ppo_curve.map((c) => c.rm_score);
  const raftLosses = data.post.raft_train.curve.filter((c) => typeof c.loss === "number").map((c) => c.loss as number);
  const ab = data.evals.ablation;
  const aw = data.evals.ablation_winrates;

  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>Two epochs to 14.48 val perplexity</h1>
            <p>
              Measured on 8×H100 single-node DDP at ~1.80M tokens/sec across 6,218 steps. Hover to inspect individual readings.
            </p>
          </div>
          <PretrainChart data={data} />
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Qualitative evolution across pretraining</h2>
            <p>Scrub from step 500 to step 6,218 to inspect the same three raw biomedical probe completions.</p>
          </div>
          <div className="field" style={{ maxWidth: "460px", marginBottom: "var(--space-lg)" }}>
            <label htmlFor="evo-slider">
              Checkpoint step {curSample?.step.toLocaleString()} (val PPL {curSample?.val_ppl})
            </label>
            <input
              id="evo-slider"
              type="range"
              min={0}
              max={Math.max(0, samples.length - 1)}
              value={stepIdx}
              onChange={(e) => setStepIdx(Number(e.target.value))}
            />
          </div>
          <div className="output-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))" }}>
            {curSample?.samples.map((s, i) => (
              <div className="output-well" style={{ background: "var(--color-paper)" }} key={i}>
                <span style={{ fontSize: "var(--text-sm)", fontWeight: 500, color: "var(--color-muted)" }}>{s.prompt}</span>
                <p style={{ fontSize: "var(--text-sm)", color: "var(--color-ink)", lineHeight: 1.55 }}>{s.completion}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="shell">
          <div className="section-head">
            <h2>Five post-training branches on disjoint pools</h2>
            <p>Pool A holds SFT and RAFT; Pool B holds DPO, GRPO, and RLAIF/PPO; Pool D is held out strictly for final evaluation.</p>
          </div>
          <div className="spark-grid">
            <SparkCard title="Grounded SFT" headline="0.930 loss" note="11,627 clean records, 9.99% refusal cap, 692 steps on 4×H100 ($0.62 compute)." values={sftLosses} unit="cross-entropy loss" />
            <SparkCard title="GRPO (G = 4)" headline="98.21% num" note="Bold verifiable GRPO avoided collapse and hit top single-doc numeric grounding." values={grpoRewards} unit="reward" />
            <SparkCard title="RLAIF + PPO" headline="52.5% win" note="Conservative PPO kept safety; loosening KL to 0.02 triggered 100% refusal hacking." values={rlaifScores} unit="RM score" />
            <SparkCard title="True RAFT" headline="20W / 0L" note="Beat SFT significantly on 4-passage distractor RAG (66.7% ± 6.0%, F1 0.724)." values={raftLosses} unit="RAFT loss" />
          </div>
        </div>
      </section>

      <section className="section section--clay">
        <div className="shell">
          <div className="section-head">
            <h2>Conservative vs bold RL and multi-doc RAFT ablation</h2>
            <p>
              Loosening KL caused textbook lazy-refusal reward hacking on DPO bold and RLAIF bold (80/80 false refusals). Deterministic verifiable rewards kept GRPO bold grounded with zero collapse.
            </p>
          </div>
          <div className="table-wrap" style={{ marginBottom: "var(--space-xl)" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num-col">Val PPL</th>
                  <th className="num-col">Single Num %</th>
                  <th className="num-col">Single F1</th>
                  <th className="num-col">Multi-doc F1</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {ALL_MODELS.map((k) => {
                  const s = ab.single[k];
                  const m = ab.multidoc[k];
                  return (
                    <tr key={k}>
                      <td className="model-name">{MODEL_META[k].short}</td>
                      <td className="num-col">{s.val_ppl.toFixed(3)}</td>
                      <td className="num-col">{s.numeric_grounding_pct !== null ? `${s.numeric_grounding_pct.toFixed(2)}%` : "collapse"}</td>
                      <td className="num-col">{s.refusal_f1.toFixed(3)}</td>
                      <td className="num-col">{m.refusal_f1.toFixed(3)}</td>
                      <td>{MODEL_META[k].role}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Head-to-head (n = 60, position-swapped)</th>
                  <th className="num-col">W / T / L</th>
                  <th className="num-col">Win rate (±95% CI)</th>
                  <th className="num-col">Answerable</th>
                  <th className="num-col">Unanswerable</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="model-name">Multi-doc RAFT vs SFT</td>
                  <td className="num-col">{aw.multidoc_raft_vs_sft.wins} / {aw.multidoc_raft_vs_sft.ties} / {aw.multidoc_raft_vs_sft.losses}</td>
                  <td className="num-col">{(aw.multidoc_raft_vs_sft.win_rate * 100).toFixed(1)}% ± {(aw.multidoc_raft_vs_sft.ci95_half_width * 100).toFixed(1)}% (sig.)</td>
                  <td className="num-col">{(aw.multidoc_raft_vs_sft.answerable.win_rate * 100).toFixed(1)}%</td>
                  <td className="num-col">{(aw.multidoc_raft_vs_sft.unanswerable.win_rate * 100).toFixed(1)}%</td>
                </tr>
                <tr>
                  <td className="model-name">Single-doc GRPO bold vs SFT</td>
                  <td className="num-col">{aw.single_grpo_bold_vs_sft.wins} / {aw.single_grpo_bold_vs_sft.ties} / {aw.single_grpo_bold_vs_sft.losses}</td>
                  <td className="num-col">{(aw.single_grpo_bold_vs_sft.win_rate * 100).toFixed(1)}% ± {(aw.single_grpo_bold_vs_sft.ci95_half_width * 100).toFixed(1)}%</td>
                  <td className="num-col">{(aw.single_grpo_bold_vs_sft.answerable.win_rate * 100).toFixed(1)}%</td>
                  <td className="num-col">{(aw.single_grpo_bold_vs_sft.unanswerable.win_rate * 100).toFixed(1)}%</td>
                </tr>
                <tr>
                  <td className="model-name">Multi-doc GRPO bold vs SFT</td>
                  <td className="num-col">{aw.multidoc_grpo_bold_vs_sft.wins} / {aw.multidoc_grpo_bold_vs_sft.ties} / {aw.multidoc_grpo_bold_vs_sft.losses}</td>
                  <td className="num-col">{(aw.multidoc_grpo_bold_vs_sft.win_rate * 100).toFixed(1)}% ± {(aw.multidoc_grpo_bold_vs_sft.ci95_half_width * 100).toFixed(1)}%</td>
                  <td className="num-col">{(aw.multidoc_grpo_bold_vs_sft.answerable.win_rate * 100).toFixed(1)}%</td>
                  <td className="num-col">{(aw.multidoc_grpo_bold_vs_sft.unanswerable.win_rate * 100).toFixed(1)}%</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
