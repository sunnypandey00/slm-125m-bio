import { KlCollapseSvg } from "./KlCollapseSvg";
import { PretrainChart } from "./PretrainChart";
import { SparkCard } from "./SparkCard";
import { MODEL_META, MODELS_ORDER, type SlmData } from "../types";

export function TrainingView({ data }: { data: SlmData }) {
  return (
    <div className="animate-view">
      <section className="section section--open" style={{ paddingTop: "var(--space-2xl)" }}>
        <div className="shell">
          <div className="section-head">
            <h1>Pretraining to 14.48 val perplexity</h1>
            <p>
              8xH100 single-node DDP at 1.80M tokens/sec across 6,218 steps (3.26B seen).
            </p>
          </div>
          <PretrainChart data={data} />
        </div>
      </section>

      <section className="section section--moss">
        <div className="shell">
          <div className="section-head">
            <h2>Post-training stages</h2>
            <p>Strictly disjoint biomedical splits, assistant-only loss masking, step-gated checks.</p>
          </div>
          <div className="spark-grid">
            <SparkCard
              title="Stage 1: Instruct"
              headline={`${data.post.instruct.best_val_ppl.toFixed(2)} PPL`}
              note={`${data.post.instruct.train_count.toLocaleString()} rows across 6 tasks, 95% valid JSON.`}
              values={data.post.instruct.curve}
              unit="loss"
            />
            <SparkCard
              title="Stage 2: QA-SFT"
              headline={`${data.post.sft.best_val_ppl.toFixed(2)} PPL`}
              note={`${data.post.sft.train_count.toLocaleString()} dual-mode QA rows, 0% false closed refusal.`}
              values={data.post.sft.curve}
              unit="loss"
            />
            <SparkCard
              title="Stage 3: DPO"
              headline="80.8% win"
              note={`${data.post.dpo.train_pairs.toLocaleString()} train / ${data.post.dpo.val_pairs} val MedGemma-2 pairs, beta ${data.post.dpo.beta}.`}
              values={data.post.dpo.curve}
              unit="DPO loss"
            />
            <SparkCard
              title="Stage 4: RAFT"
              headline="0.795 F1"
              note={`${data.post.raft.train_count.toLocaleString()} multi-doc rows (10% no-gold) on top of DPO.`}
              values={data.post.raft.curve}
              unit="RAFT loss"
            />
          </div>
        </div>
      </section>

      <section className="section section--clay">
        <div className="shell">
          <div className="section-head">
            <h2>Six-model final benchmark</h2>
            <p>
              4-passage RAFT (n = 300), single-doc QA (n = 240), and closed-book QA (n = 200), judged by MedGemma-2-26B.
            </p>
          </div>

          <div className="table-wrap" style={{ marginBottom: "var(--space-xl)" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num-col">Multi-doc F1</th>
                  <th className="num-col">Multi-doc Ans %</th>
                  <th className="num-col">Multi-doc /10</th>
                  <th className="num-col">Single-doc F1</th>
                  <th className="num-col">Single-doc /10</th>
                  <th className="num-col">Single Faith</th>
                  <th className="num-col">Swapped Win</th>
                </tr>
              </thead>
              <tbody>
                {MODELS_ORDER.map((k) => {
                  const m = data.evals.models[k];
                  const wr = m.h2h_vs_sft ? `${m.h2h_vs_sft.decisive_win_rate_pct.toFixed(1)}%` : k === "sft" ? "Baseline" : "-";
                  return (
                    <tr key={k}>
                      <td className="model-name">{MODEL_META[k].short}</td>
                      <td className="num-col">{m.multidoc.refusal_f1.toFixed(3)}</td>
                      <td className="num-col">{m.multidoc.answerable_recall_pct.toFixed(1)}%</td>
                      <td className="num-col">{m.multidoc.medgemma_10.toFixed(2)}</td>
                      <td className="num-col">{m.singledoc.refusal_f1.toFixed(3)}</td>
                      <td className="num-col">{m.singledoc.medgemma_10.toFixed(2)}</td>
                      <td className="num-col">{m.singledoc.faithfulness_pct.toFixed(1)}%</td>
                      <td className="num-col">{wr}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="section-head">
            <h2>RAFT ordering and KL ablation</h2>
            <p>
              Running DPO before RAFT lifted single-doc refusal by +14.2 pts over SFT to RAFT.
            </p>
          </div>

          <KlCollapseSvg ablations={data.post.raft_ablations} />

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>RAFT variant</th>
                  <th>Parent</th>
                  <th className="num-col">KL beta</th>
                  <th className="num-col">Multi-doc F1</th>
                  <th className="num-col">Single-doc F1</th>
                  <th className="num-col">Single Refusal</th>
                  <th className="num-col">Closed Jaccard</th>
                </tr>
              </thead>
              <tbody>
                {data.post.raft_ablations.map((row) => (
                  <tr key={row.label}>
                    <td className="model-name">{row.label}</td>
                    <td>{row.parent}</td>
                    <td className="num-col">{row.kl_beta.toFixed(2)}</td>
                    <td className="num-col">{row.multidoc_f1.toFixed(3)}</td>
                    <td className="num-col">{row.singledoc_f1.toFixed(3)}</td>
                    <td className="num-col">{row.singledoc_ref_pct.toFixed(1)}%</td>
                    <td className="num-col">{row.closed_jacc_pct.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
