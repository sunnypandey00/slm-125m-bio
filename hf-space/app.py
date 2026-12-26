from __future__ import annotations

import os
import time
from collections import OrderedDict

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

HF_USER = "Sunny8804"
MAX_LOADED = 2

MODELS = {
    "base": {"repo": f"{HF_USER}/slm-125m-bio-base", "label": "Base (2-epoch pretrain)", "chat": False},
    "sft": {"repo": f"{HF_USER}/slm-125m-bio-sft", "label": "SFT (grounded QA)", "chat": True},
    "dpo": {"repo": f"{HF_USER}/slm-125m-bio-dpo", "label": "DPO (preference aligned)", "chat": True},
    "grpo": {"repo": f"{HF_USER}/slm-125m-bio-grpo", "label": "GRPO (verifiable rewards)", "chat": True},
    "rlaif": {"repo": f"{HF_USER}/slm-125m-bio-rlaif", "label": "RLAIF + PPO", "chat": True},
    "raft": {"repo": f"{HF_USER}/slm-125m-bio-raft", "label": "RAFT (distractor reader)", "chat": True},
}

SYSTEM_PROMPT = (
    "You are a biomedical assistant. Answer the question using ONLY the "
    "provided context. If the answer is not contained in the context, say you do "
    "not have enough information to answer."
)

app = FastAPI(title="SLM-125M-Bio Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https://.*\.pages\.dev|http://localhost:\d+|http://127\.0\.0\.1:\d+",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

cache: OrderedDict[str, tuple[AutoModelForCausalLM, AutoTokenizer]] = OrderedDict()


class GenerateRequest(BaseModel):
    model_id: str = Field(default="sft")
    prompt: str = Field(..., min_length=1, max_length=1200)
    context: str = Field(default="", max_length=3500)
    temperature: float = Field(default=0.0, ge=0.0, le=1.2)
    top_p: float = Field(default=0.95, ge=0.1, le=1.0)
    max_new_tokens: int = Field(default=96, ge=16, le=256)


def get_model(model_key: str) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    # Load LRU checkpoint
    if model_key not in MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model_id: {model_key}")
    if model_key in cache:
        cache.move_to_end(model_key)
        return cache[model_key]
    while len(cache) >= MAX_LOADED:
        old_key, (old_model, _) = cache.popitem(last=False)
        del old_model
    repo = MODELS[model_key]["repo"]
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32)
    model.eval()
    cache[model_key] = (model, tok)
    return model, tok


def format_prompt(model_key: str, question: str, context: str) -> str:
    # Match training template
    if not MODELS[model_key]["chat"]:
        if context.strip():
            return f"{context.strip()}\n\nQuestion: {question.strip()}\nAnswer:"
        return question.strip()
    user = f"<context>\n{context.strip()}\n</context>\n\nQuestion: {question.strip()}"
    return (
        f"<|bos|><|system|>\n{SYSTEM_PROMPT}<|eos|>\n"
        f"<|user|>\n{user}<|eos|>\n<|assistant|>\n"
    )


@app.get("/health")
def health() -> dict:
    # Return server health
    return {"status": "ok", "loaded_models": list(cache.keys()), "device": "cpu"}


@app.get("/models")
def list_models() -> dict:
    # List available checkpoints
    return {
        "models": [
            {"id": key, **meta, "loaded": key in cache}
            for key, meta in MODELS.items()
        ]
    }


@app.post("/generate")
def generate(req: GenerateRequest) -> dict:
    # Run CPU inference
    t0 = time.perf_counter()
    model, tok = get_model(req.model_id)
    text_in = format_prompt(req.model_id, req.prompt, req.context)
    inputs = tok(text_in, return_tensors="pt", return_token_type_ids=False, add_special_tokens=False)
    max_in = max(64, 1024 - req.max_new_tokens)
    input_ids = inputs["input_ids"]
    if input_ids.shape[1] > max_in:
        input_ids = input_ids[:, -max_in:]
    attn = torch.ones_like(input_ids)
    t_gen = time.perf_counter()
    with torch.no_grad():
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attn,
            "max_new_tokens": req.max_new_tokens,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": tok.eos_token_id,
            "use_cache": True,
        }
        if req.temperature > 0.0:
            kwargs.update({"do_sample": True, "temperature": req.temperature, "top_p": req.top_p})
        else:
            kwargs.update({"do_sample": False})
        out = model.generate(**kwargs)
    total_ms = (time.perf_counter() - t0) * 1000.0
    gen_ms = max(1.0, (time.perf_counter() - t_gen) * 1000.0)
    comp_ids = out[0][input_ids.shape[1] :]
    text_out = tok.decode(comp_ids, skip_special_tokens=True).strip()
    n_comp = int(comp_ids.shape[0])
    return {
        "model_id": req.model_id,
        "text": text_out,
        "prompt_tokens": int(input_ids.shape[1]),
        "completion_tokens": n_comp,
        "load_ms": round(max(0.0, total_ms - gen_ms), 1),
        "total_ms": round(total_ms, 1),
        "tok_per_sec": round(n_comp / (gen_ms / 1000.0), 1),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
