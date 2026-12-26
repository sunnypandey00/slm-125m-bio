from __future__ import annotations

import os
import time
from collections import OrderedDict

import modal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import config

APP_NAME = "slm-125m-bio-api"
app = modal.App(APP_NAME)

api_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "safetensors==0.4.5",
        "fastapi==0.115.6",
        "pydantic==2.10.4",
    )
    .add_local_python_source("config")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=False)

MODELS = {
    "base": {"path": config.BASE_CKPT_DIR, "label": "Base (2-epoch pretrain)", "chat": False},
    "sft": {"path": f"{config.CKPT_DIR}/sft", "label": "SFT (grounded QA)", "chat": True},
    "dpo": {"path": f"{config.CKPT_DIR}/dpo", "label": "DPO (conservative)", "chat": True},
    "dpo_bold": {"path": f"{config.CKPT_DIR}/dpo_bold", "label": "DPO (bold)", "chat": True},
    "grpo": {"path": f"{config.CKPT_DIR}/grpo", "label": "GRPO (conservative)", "chat": True},
    "grpo_bold": {"path": f"{config.CKPT_DIR}/grpo_bold", "label": "GRPO (bold)", "chat": True},
    "rlaif": {"path": f"{config.CKPT_DIR}/rlaif", "label": "RLAIF + PPO (conservative)", "chat": True},
    "rlaif_bold": {"path": f"{config.CKPT_DIR}/rlaif_bold", "label": "RLAIF + PPO (bold)", "chat": True},
    "raft": {"path": f"{config.CKPT_DIR}/raft", "label": "RAFT (distractor reader)", "chat": True},
}

SYSTEM_PROMPT = (
    "You are a biomedical assistant. Answer the question using ONLY the "
    "provided context. If the answer is not contained in the context, say you do "
    "not have enough information to answer."
)


class GenerateRequest(BaseModel):
    model_id: str = Field(default="sft")
    prompt: str = Field(..., min_length=1, max_length=1200)
    context: str = Field(default="", max_length=4000)
    temperature: float = Field(default=0.0, ge=0.0, le=1.2)
    top_p: float = Field(default=0.95, ge=0.1, le=1.0)
    max_new_tokens: int = Field(default=96, ge=16, le=256)


@app.function(
    image=api_image,
    volumes={config.DATA_ROOT: volume},
    cpu=2.0,
    memory=4096,
    min_containers=0,
    max_containers=2,
    scaledown_window=60,
    timeout=120,
)
@modal.asgi_app()
def web_app():
    # Mount FastAPI inference
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    api = FastAPI(title="SLM-125M-Bio API", version="1.0.0")
    api.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"https://.*\.(pages|workers)\.dev|http://localhost:\d+|http://127\.0\.0\.1:\d+",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    cache: OrderedDict[str, tuple[AutoModelForCausalLM, AutoTokenizer]] = OrderedDict()
    max_loaded = 2

    def load_model(key: str):
        if key not in MODELS:
            raise HTTPException(status_code=400, detail=f"Unknown model_id: {key}")
        path = MODELS[key]["path"]
        if not os.path.exists(f"{path}/config.json"):
            raise HTTPException(status_code=404, detail=f"Checkpoint not ready: {key}")
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        while len(cache) >= max_loaded:
            _, (old_m, _) = cache.popitem(last=False)
            del old_m
        tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
        model.eval()
        cache[key] = (model, tok)
        return model, tok

    def build_prompt(key: str, question: str, context: str) -> str:
        if not MODELS[key]["chat"]:
            return f"{context.strip()}\n\nQuestion: {question.strip()}\nAnswer:" if context.strip() else question.strip()
        user = f"<context>\n{context.strip()}\n</context>\n\nQuestion: {question.strip()}"
        return f"<|bos|><|system|>\n{SYSTEM_PROMPT}<|eos|>\n<|user|>\n{user}<|eos|>\n<|assistant|>\n"

    @api.get("/health")
    def health():
        return {"status": "ok", "loaded_models": list(cache.keys()), "device": "cpu"}

    @api.get("/models")
    def models():
        out = []
        for k, meta in MODELS.items():
            if os.path.exists(f"{meta['path']}/config.json"):
                out.append({"id": k, "label": meta["label"], "chat": meta["chat"], "loaded": k in cache})
        return {"models": out}

    @api.post("/generate")
    def generate(req: GenerateRequest):
        t0 = time.perf_counter()
        model, tok = load_model(req.model_id)
        text_in = build_prompt(req.model_id, req.prompt, req.context)
        encoded = tok(text_in, return_tensors="pt", return_token_type_ids=False, add_special_tokens=False)
        input_ids = encoded["input_ids"]
        max_in = max(64, 1024 - req.max_new_tokens)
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

    return api
