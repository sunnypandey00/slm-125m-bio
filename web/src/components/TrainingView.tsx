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
            <h2>Five post-training methods on disjoint data</h2>
            <p>Each method trains on strictly separated biomedical splits with zero overlap against final evaluation.</p>
          </div>
          <div className="spark-grid">
            <SparkCard title="Supervised FT (SFT)" headline="0.930 loss" note="11,627 clean records, 9.99% refusal cap, 692 steps on 4×H100 ($0.62)." values={sftLosses} unit="cross-entropy loss" />
            <SparkCard title="GRPO (Tuned KL)" headline="98.2% num" note="Deterministic rule-based RL avoided collapse and reached top grounding." values={grpoRewards} unit="reward" />
            <SparkCard title="RLAIF + PPO (Safe KL)" headline="52.5% win" note="Safe KL preserved answers; loose KL triggered 100% refusal hacking." values={rlaifScores} unit="RM score" />
            <SparkCard title="RAFT (Multi-Doc RAG)" headline="20W / 0L" note="Beat SFT significantly on 4-passage distractor RAG (F1 0.724 vs 0.418)." values={raftLosses} unit="RAFT loss" />
          </div>
        </div>
      </section>

      <section className="section section--clay">
        <div className="shell">
          <div className="section-head">
            <h2>Full nine-model comparison</h2>
            <p>
              Loosening KL caused lazy-refusal collapse on DPO (loose) and RLAIF (loose). Rule-based GRPO (tuned) stayed grounded with zero collapse, while RAFT led multi-document RAG.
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
                  <th>Takeaway</th>
                </tr>
              </thead>
              <tbody>
                {ALL_MODELS.map((k) => {
                  const s = ab.single[k];
                  const m = ab.multidoc[k];
                  return (
                    <tr key={k}>
                      <td className="model-name">{MODEL_META[k].label}</td>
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
                  <td className="model-name">RAFT (RAG) vs SFT (multi-doc)</td>
                  <td className="num-col">{aw.multidoc_raft_vs_sft.wins} / {aw.multidoc_raft_vs_sft.ties} / {aw.multidoc_raft_vs_sft.losses}</td>
                  <td className="num-col">{(aw.multidoc_raft_vs_sft.win_rate * 100).toFixed(1)}% ± {(aw.multidoc_raft_vs_sft.ci95_half_width * 100).toFixed(1)}% (sig.)</td>
                  <td className="num-col">{(aw.multidoc_raft_vs_sft.answerable.win_rate * 100).toFixed(1)}%</td>
                  <td className="num-col">{(aw.multidoc_raft_vs_sft.unanswerable.win_rate * 100).toFixed(1)}%</td>
                </tr>
                <tr>
                  <td className="model-name">GRPO (tuned) vs SFT (single-doc)</td>
                  <td className="num-col">{aw.single_grpo_bold_vs_sft.wins} / {aw.single_grpo_bold_vs_sft.ties} / {aw.single_grpo_bold_vs_sft.losses}</td>
                  <td className="num-col">{(aw.single_grpo_bold_vs_sft.win_rate * 100).toFixed(1)}% ± {(aw.single_grpo_bold_vs_sft.ci95_half_width * 100).toFixed(1)}%</td>
                  <td className="num-col">{(aw.single_grpo_bold_vs_sft.answerable.win_rate * 100).toFixed(1)}%</td>
                  <td className="num-col">{(aw.single_grpo_bold_vs_sft.unanswerable.win_rate * 100).toFixed(1)}%</td>
                </tr>
                <tr>
                  <td className="model-name">GRPO (tuned) vs SFT (multi-doc)</td>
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
