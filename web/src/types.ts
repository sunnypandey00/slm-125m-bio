export type ViewKey = "overview" | "playground" | "data" | "training" | "architecture" | "compute";

export type ModelKey = "base" | "sft" | "dpo" | "grpo" | "rlaif" | "raft";

export interface GroundedEval {
  n: number;
  answerable_recall_pct: number;
  refusal_recall_pct: number;
  refusal_precision_pct: number;
  refusal_f1: number;
  faithfulness_pct: number;
  numeric_grounding_pct: number | null;
  word_jaccard_pct: number | null;
  rep_4gram_pct: number;
  eos_stop_pct: number;
  avg_tokens: number;
  medgemma_10: number;
  pass_7plus_pct: number;
}

export interface ClosedEval {
  n: number;
  word_jaccard_pct: number;
  spurious_refusal_pct: number;
  rep_4gram_pct: number;
  eos_stop_pct: number;
  avg_tokens: number;
  medgemma_10?: number;
  pass_7plus_pct?: number;
}

export interface H2HEntry {
  vs: string;
  strict_wins: number;
  strict_losses: number;
  ties_or_flips: number;
  decisive_win_rate_pct: number;
  wilson_95_ci: [number, number];
}

export interface ModelEvalBundle {
  multidoc: GroundedEval;
  singledoc: GroundedEval;
  closed_disjoint: ClosedEval;
  closed_shared: ClosedEval;
  h2h_vs_sft: H2HEntry | null;
}

export interface RaftAblationRow {
  label: string;
  parent: string;
  kl_beta: number;
  multidoc_f1: number;
  multidoc_ans_pct: number;
  singledoc_f1: number;
  singledoc_ref_pct: number;
  closed_jacc_pct: number;
}

export interface CostItem {
  stage: string;
  phase: string;
  hw: string;
  usd: number;
  kind: "pretrain" | "post" | "eval" | "retry";
}

export interface CostFailure {
  failure: string;
  phase: string;
  extra_usd: number;
  impact: string;
  fix: string;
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
    published_models: number;
    raft_multidoc_f1: number;
    raft_singledoc_medgemma: number;
    dpo_winrate_pct: number;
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
    post_curation: {
      raw_total: number;
      instruct_train: number;
      instruct_val: number;
      sft_train: number;
      sft_val: number;
      raft_train: number;
      raft_val: number;
      rl_prompts: number;
      doc_overlap: number;
      prefs_total: number;
      prefs_swap_pct: number;
    };
  };
  pretrain: {
    train_curve: Array<{ step: number; epoch: number; tokens_m: number; loss: number; lr: number; grad_norm: number; tps: number }>;
    eval_curve: Array<{ step: number; epoch: number; tokens_m: number; val_loss: number; val_ppl: number }>;
    samples: Array<{ step: number; val_ppl: number; samples: Array<{ prompt: string; completion: string }> }>;
  };
  post: {
    instruct: { train_count: number; init_val_ppl: number; best_val_ppl: number; json_valid_pct: number; curve: number[] };
    sft: { train_count: number; init_val_ppl: number; best_val_ppl: number; curve: number[] };
    dpo: { train_pairs: number; val_pairs: number; beta: number; nll_alpha: number; val_reward_acc: number; curve: number[] };
    grpo: { n_prompts: number; group_size: number; kl_coef: number; curve: number[] };
    rlaif: { rm_val_acc: number; ppo_steps: number; kl_coef: number; curve: number[] };
    raft: { train_count: number; best_val_ppl: number; no_golden_pct: number; curve: number[] };
    raft_ablations: RaftAblationRow[];
  };
  evals: {
    judge_model: string;
    models: Record<ModelKey, ModelEvalBundle>;
  };
  cost_ledger: CostItem[];
  cost_failures: CostFailure[];
  recorded_examples: RecordedExample[];
}

export const MODEL_META: Record<ModelKey, { label: string; short: string; role: string; repo: string }> = {
  base: {
    label: "Base — Pretrained Foundation",
    short: "Base",
    role: "Raw biomedical continuation",
    repo: "slm-125m-bio-base",
  },
  sft: {
    label: "SFT — Instruction & QA Fine-Tuned",
    short: "SFT",
    role: "Dual-mode instruction and QA",
    repo: "slm-125m-bio-sft",
  },
  dpo: {
    label: "DPO — Preference-Aligned",
    short: "DPO",
    role: "80.8% win vs SFT, lowest repetition",
    repo: "slm-125m-bio-dpo",
  },
  grpo: {
    label: "GRPO — Group-Relative RL",
    short: "GRPO",
    role: "100% single-doc faithfulness",
    repo: "slm-125m-bio-grpo",
  },
  rlaif: {
    label: "RLAIF + PPO — Reward-Model PPO",
    short: "RLAIF + PPO",
    role: "84.5% RM acc, 99.5% numeric",
    repo: "slm-125m-bio-rlaif",
  },
  raft: {
    label: "RAFT — Multi-Document Reader",
    short: "RAFT",
    role: "#1 overall (0.795 F1, 7.30/10)",
    repo: "slm-125m-bio-raft",
  },
};

export const MODELS_ORDER: ModelKey[] = ["base", "sft", "dpo", "grpo", "rlaif", "raft"];
export const MODAL_API_URL = "https://mesunnypandey2016--slm-125m-bio-api-web-app.us-east.modal.run";
