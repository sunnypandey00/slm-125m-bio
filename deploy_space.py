from __future__ import annotations

import os

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.abspath(__file__))
SPACE_DIR = os.path.join(ROOT, "hf-space")
REPO_ID = "Sunny8804/slm-125m-bio-space"


def load_hf_token() -> str:
    # Load HF token
    env_path = os.path.join(ROOT, ".env.local")
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("HUGGINGFACE_TOKEN="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("Missing HUGGINGFACE_TOKEN")


def main() -> None:
    # Deploy CPU Space
    token = load_hf_token()
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        folder_path=SPACE_DIR,
        repo_id=REPO_ID,
        repo_type="space",
        commit_message="Deploy 6-model CPU inference Space",
    )
    print(f"DEPLOYED SPACE https://huggingface.co/spaces/{REPO_ID}")


if __name__ == "__main__":
    main()
