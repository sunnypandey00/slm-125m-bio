from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

# Project identity
PROJECT = "slm-125m-bio"
HF_REPO = "Sunny8804/slm-125m-bio-base"

# Volume paths
VOLUME_NAME = "slm-125m-bio"
DATA_ROOT = "/data"
CLEAN_DIR = f"{DATA_ROOT}/clean"
CORPUS_DIR = f"{DATA_ROOT}/corpus"
TOKENIZER_DIR = f"{DATA_ROOT}/tokenizer"
TOKENS_DIR = f"{DATA_ROOT}/tokens"
TRAIN_TOKENS_DIR = f"{TOKENS_DIR}/train"
VAL_TOKENS_DIR = f"{TOKENS_DIR}/val"
CKPT_DIR = f"{DATA_ROOT}/checkpoints"
BASE_CKPT_DIR = f"{CKPT_DIR}/base"
RESUME_CKPT_PATH = f"{CKPT_DIR}/ckpt.pt"
ANALYTICS_DIR = f"{DATA_ROOT}/analytics"
METRICS_PATH = f"{ANALYTICS_DIR}/phase5_metrics.jsonl"
SAMPLES_PATH = f"{ANALYTICS_DIR}/phase5_samples.jsonl"

# Secret name
HF_SECRET_NAME = "huggingface-token"


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 16_384
    hidden_size: int = 768
    intermediate_size: int = 3_072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_key_value_heads: int = 12
    max_position_embeddings: int = 1_024
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    tie_word_embeddings: bool = True
    attention_bias: bool = False

    def to_llama_kwargs(self) -> dict:
        # Build HF kwargs
        return {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_theta": self.rope_theta,
            "rms_norm_eps": self.rms_norm_eps,
            "hidden_act": self.hidden_act,
            "tie_word_embeddings": self.tie_word_embeddings,
            "attention_bias": self.attention_bias,
        }

    def approx_params(self) -> int:
        # Estimate total parameters
        emb = self.vocab_size * self.hidden_size
        h, i = self.hidden_size, self.intermediate_size
        kv = self.num_key_value_heads * (h // self.num_attention_heads)
        attn = h * h + 2 * (h * kv) + h * h
        mlp = 3 * h * i
        per_layer = attn + mlp + 2 * h
        return emb + self.num_hidden_layers * per_layer


MODEL = ModelConfig()

# Reserved special tokens
SPECIAL_TOKENS: Mapping[str, str] = {
    "bos_token": "<|bos|>",
    "eos_token": "<|eos|>",
    "pad_token": "<|pad|>",
    "unk_token": "<|unk|>",
}
EXTRA_CHAT_TOKENS: tuple[str, ...] = (
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
)


@dataclass(frozen=True)
class Source:
    name: str
    hf_id: str
    token_budget: int
    text_field: str
    split: str = "train"
    config_name: str | None = None
    near_dedup: bool = False
    decontam: bool = False
    fineweb_shards: int | None = None


# Biomedical 80/20 mix
DATA_MIX: tuple[Source, ...] = (
    Source(
        name="pubmed-articles",
        hf_id="common-pile/pubmed_filtered",
        token_budget=800_000_000,
        text_field="text",
        split="train",
        config_name="default",
        near_dedup=True,
        decontam=True,
    ),
    Source(
        name="pubmed-abstracts",
        hf_id="MedRAG/pubmed",
        token_budget=750_000_000,
        text_field="contents",
        split="train",
        config_name="default",
        near_dedup=True,
        decontam=True,
    ),
    Source(
        name="med-textbooks",
        hf_id="MedRAG/textbooks",
        token_budget=50_000_000,
        text_field="contents",
        split="train",
        config_name="default",
        near_dedup=False,
        decontam=True,
    ),
    Source(
        name="fineweb-edu",
        hf_id="HuggingFaceFW/fineweb-edu",
        token_budget=400_000_000,
        text_field="text",
        split="train",
        config_name="sample-10BT",
        near_dedup=False,
        decontam=False,
        fineweb_shards=4,
    ),
)

TARGET_TOKENS: int = 2_000_000_000
CHARS_PER_TOKEN: float = 4.0

# Holdout eval benchmarks
EVAL_HOLDOUT: tuple[tuple[str, str, str], ...] = (
    ("qiaojin/PubMedQA", "pqa_labeled", "train"),
    ("openlifescienceai/medmcqa", "default", "validation"),
    ("openlifescienceai/medmcqa", "default", "test"),
)


@dataclass(frozen=True)
class CleanConfig:
    min_line_chars: int = 35
    max_nonalnum_ratio: float = 0.35
    min_doc_chars: int = 300
    repetition_top_k: int = 10
    max_repetition_ratio: float = 0.50
    ngram_n: int = 4
    lang_sample_chars: int = 5_000
    ascii_fast_pass: float = 0.985
    ascii_fast_drop: float = 0.85


CLEAN = CleanConfig()

# Packing settings
SEQ_LEN: int = 1_024
VAL_EVERY_N_WINDOWS: int = 100
TOKENS_DTYPE: str = "uint16"


@dataclass(frozen=True)
class TrainConfig:
    seq_len: int = SEQ_LEN
    micro_batch_size: int = 32
    global_batch_tokens: int = 524_288
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_tokens: int = 100_000_000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95
    ckpt_every_steps: int = 500
    log_every_steps: int = 20
    eval_every_steps: int = 500
    seed: int = 1337


TRAIN = TrainConfig()

# Evolution probe prompts
PROBE_PROMPTS: tuple[str, ...] = (
    "In a randomized controlled trial evaluating metformin versus placebo in patients with type 2 diabetes,",
    "The mechanism of action of beta-blockers involves competitive antagonism of",
    "Pathological examination of the biopsy specimen revealed",
)

# Modal GPU rates
GPU_RATE_PER_SEC: Mapping[str, float] = {
    "B200": 0.001736,
    "H200": 0.001261,
    "H100": 0.001097,
    "A100-80GB": 0.000694,
    "A100-40GB": 0.000583,
    "A10G": 0.000306,
    "L4": 0.000222,
    "T4": 0.000164,
}
PRETRAIN_GPU = "H100"
PRETRAIN_GPU_COUNT = 8
BUDGET_CAP_USD = 25.0
PRETRAIN_EPOCHS = 2

# Pipeline stage order
STAGES: tuple[str, ...] = (
    "measure",
    "clean",
    "dedup",
    "tokenizer",
    "tokenize",
    "pretrain",
    "hf_push",
)


if __name__ == "__main__":
    p = MODEL.approx_params()
    est_tokens = TARGET_TOKENS * PRETRAIN_EPOCHS
    est_usd = (est_tokens / 1e9) * 5.17
    print(f"project: {PROJECT} -> {HF_REPO}")
    print(
        f"model: {p:,} params (~{p/1e6:.1f}M) | vocab {MODEL.vocab_size} | "
        f"{MODEL.num_hidden_layers}L/{MODEL.hidden_size}d/"
        f"{MODEL.num_attention_heads}h kv={MODEL.num_key_value_heads}"
    )
    print(
        f"mix: {', '.join(f'{s.name}={s.token_budget/1e6:.0f}M' for s in DATA_MIX)} "
        f"(target {TARGET_TOKENS/1e9:.1f}B unique)"
    )
    print(
        f"pretrain: {PRETRAIN_EPOCHS} epochs (~{est_tokens/1e9:.1f}B seen, "
        f"~{est_tokens/p:.0f} tok/param) | {PRETRAIN_GPU_COUNT}x{PRETRAIN_GPU} | "
        f"est ~${est_usd:.1f} | cap ${BUDGET_CAP_USD:.1f}"
    )
    print(f"stages: {' -> '.join(STAGES)}")
