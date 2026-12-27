export type ViewKey = "overview" | "playground" | "data" | "training" | "architecture" | "compute";

export type ModelKey = "base" | "sft" | "dpo" | "dpo_bold" | "grpo" | "grpo_bold" | "rlaif" | "rlaif_bold" | "raft";

export interface EvalMetric {
  val_loss?: number;
  val_ppl: number;
  numeric_grounding_pct: number | null;
  numeric_n: number;
  refusal_precision: number;
  refusal_recall: number;
  refusal_f1: number;
  avg_output_tokens: number;
  kv_cache_tok_s?: number;
  no_cache_tok_s?: number;
  kv_speedup_x?: number;
  tp?: number;
  fp?: number;
  fn?: number;
  tn?: number;
}

export interface WinRateBucket {
  n: number;
  wins: number;
  ties: number;
  losses: number;
  swapped_disagree: number;
  win_rate: number;
  ci95_half_width: number;
  significant_vs_50: boolean;
}

export interface WinRateEntry extends WinRateBucket {
  answerable: WinRateBucket;
  unanswerable: WinRateBucket;
}

export interface RecordedExample {
  id: string;
  mode: string;
  prompt: string;
  context: string;
  answerable: boolean;
  outputs: Partial<Record<ModelKey, string>>;
}

export interface SlmData {
  summary: {
    params: number;
    train_tokens: number;
    val_tokens: number;
    tokens_seen: number;
    bio_cpt: number;
    gpt2_cpt: number;
    tokenizer_gain_pct: number;
    best_val_ppl: number;
    total_usd: number;
  };
  data: {
    phase1: {
      sources: Record<string, { streamed: number; kept: number; est_tokens: number; boilerplate_lines: number; reasons: Record<string, number> }>;
      total_est_tokens: number;
    };
    phase2: {
      sources: Record<string, { kept: number; est_tokens: number; reasons: Record<string, number> }>;
      lsh: { indexed: number; near_dups: number };
      eval_ngrams_loaded: number;
    };
    phase3: {
      vocab_size: number;
      avg_bio_cpt: number;
      avg_gpt2_cpt: number;
      benchmarks: Array<{
        text: string;
        bio_tokens: number;
        gpt2_tokens: number;
        bio_chars_per_tok: number;
        gpt2_chars_per_tok: number;
        roundtrip_exact: boolean;
      }>;
    };
    phase4_by_source: Record<string, { train_tokens: number; val_tokens: number; share_pct: number }>;
    pools: {
      pool_counts: Record<string, number>;
      eval_ngrams_loaded: number;
      ngram13_overlaps: Record<string, number>;
    };
  };
  pretrain: {
    train_curve: Array<{ step: number; epoch: number; tokens_m: number; loss: number; lr: number; grad_norm: number; tps: number }>;
    eval_curve: Array<{ step: number; epoch: number; tokens_m: number; val_loss: number; val_ppl: number }>;
    samples: Array<{ step: number; val_ppl: number; samples: Array<{ prompt: string; completion: string }> }>;
  };
  post: {
    sft_data: {
      raw_pairs: number;
      clean_records: number;
      answerable: number;
      refusals: number;
      refusal_share_pct: number;
      drops: Record<string, number>;
      learned_token_pct: number;
    };
    sft_train: {
      epochs: number;
      steps: number;
      best_val_loss: number;
      best_val_ppl: number;
      usd_train: number;
      curve: Array<{ step: number; loss?: number; val_loss?: number; val_ppl?: number }>;
    };
    curation: {
      total: number;
      rlaif_kept: number;
      swapped_disagree: number;
      identical: number;
      contrast_added: number;
      final_prefs: number;
    };
    dpo: { beta: number; lr: number; steps: number; val_reward_acc: number; val_mean_margin: number; usd_train: number };
    grpo: { group_size: number; kl_coef: number; mean_reward_first5: number; mean_reward_last5: number; usd_train: number; curve: Array<{ step: number; reward: number; kl: number }> };
    rlaif: { rm_train_pairs: number; rm_val_pairs: number; rm_val_pairwise_acc: number; ppo_steps: number; kl_coef: number; usd_train: number; ppo_curve: Array<{ step: number; rm_score: number; kl: number }> };
    raft_data: { records: number; train_count: number; val_count: number; no_golden_pct: number };
    raft_train: { epochs: number; steps: number; best_val_loss: number; best_val_ppl: number; usd_train: number; curve: Array<{ step: number; loss?: number; val_loss?: number }> };
    dpo_bold: { beta: number; lr: number; steps: number; val_reward_acc: number; val_mean_margin: number; usd_train: number };
    grpo_bold: { kl_coef: number; mean_reward_first5: number; mean_reward_last5: number; usd_train: number; curve: Array<{ step: number; reward: number; kl: number }> };
    rlaif_bold: { kl_coef: number; ppo_steps: number; usd_train: number };
  };
  evals: {
    metrics: Record<string, EvalMetric>;
    eval_n: number;
    winrates: Record<string, WinRateEntry>;
    ablation: {
      single_n: number;
      multidoc_n: number;
      single: Record<ModelKey, EvalMetric>;
      multidoc: Record<ModelKey, EvalMetric>;
    };
    ablation_winrates: {
      single_grpo_bold_vs_sft: WinRateEntry;
      multidoc_raft_vs_sft: WinRateEntry;
      multidoc_grpo_bold_vs_sft: WinRateEntry;
      collapse_samples: Record<string, string>;
    };
  };
  cost_ledger: Array<{ stage: string; hw: string; usd: number; kind: string }>;
  recorded_examples: RecordedExample[];
}

export const MODEL_META: Record<ModelKey, { label: string; short: string; role: string; isHf: boolean }> = {
  base: { label: "Pretrained Base", short: "Base", role: "Raw biomedical text completion", isHf: true },
  sft: { label: "Supervised FT (SFT)", short: "SFT", role: "Grounded QA and refusal baseline", isHf: true },
  dpo: { label: "DPO (Safe KL)", short: "DPO (safe)", role: "Preference-aligned, conservative KL", isHf: true },
  dpo_bold: { label: "DPO (Loose KL, Over-Refusal)", short: "DPO (loose)", role: "Refusal reward-hacking ablation", isHf: true },
  grpo: { label: "GRPO (Tight KL)", short: "GRPO (tight)", role: "Rule-based RL, exact filtering", isHf: true },
  grpo_bold: { label: "GRPO (Tuned KL)", short: "GRPO (tuned)", role: "Best numeric grounding (98.2%)", isHf: true },
  rlaif: { label: "RLAIF + PPO (Safe KL)", short: "RLAIF (safe)", role: "Reward-model PPO, conservative KL", isHf: true },
  rlaif_bold: { label: "RLAIF + PPO (Loose KL, Over-Refusal)", short: "RLAIF (loose)", role: "Refusal reward-hacking ablation", isHf: true },
  raft: { label: "RAFT (Multi-Doc RAG)", short: "RAFT (RAG)", role: "Finds evidence among distractors (20W / 0L)", isHf: true },
};

export const CORE_MODELS: ModelKey[] = ["base", "sft", "dpo", "grpo", "rlaif", "raft"];
export const ALL_MODELS: ModelKey[] = ["base", "sft", "dpo", "dpo_bold", "grpo", "grpo_bold", "rlaif", "rlaif_bold", "raft"];
export const MODAL_API_URL = "https://mesunnypandey2016--slm-125m-bio-api-web-app.us-east.modal.run";
