from __future__ import annotations

import os

import modal

import config

APP_NAME = "slm-125m-bio-push-bold"
app = modal.App(APP_NAME)

push_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==0.34.4")
    .add_local_python_source("config")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=False)
HF_USER = "Sunny8804"


@app.function(
    image=push_image,
    volumes={config.DATA_ROOT: volume},
    secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)],
    timeout=60 * 15,
)
def push_one(folder_name: str, repo_name: str) -> str:
    # Push bold checkpoint
    from huggingface_hub import HfApi

    local_dir = f"{config.CKPT_DIR}/{folder_name}"
    repo_id = f"{HF_USER}/{repo_name}"
    token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {folder_name} ablation checkpoint",
    )
    print(f"PUSHED https://huggingface.co/{repo_id}", flush=True)
    return repo_id


@app.local_entrypoint()
def main():
    # Push all three
    targets = [
        ("dpo_bold", "slm-125m-bio-dpo-bold"),
        ("grpo_bold", "slm-125m-bio-grpo-bold"),
        ("rlaif_bold", "slm-125m-bio-rlaif-bold"),
    ]
    for folder, repo in targets:
        push_one.remote(folder, repo)
