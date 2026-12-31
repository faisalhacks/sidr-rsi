"""Push `Mohaaxa/sidr-math-1.5b-soup` directly from Modal Volume `/cache/r4_merged/R4-M1` to Hugging Face.

Uses Modal's existing secret `huggingface-pilot` (contains HF_TOKEN; never printed!) so
your laptop never has to upload 3 GB of safetensors.

Dry-run by default. Pass `--push` to upload publicly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
CARD_PATH = ROOT / "release" / "sidr-math-1.5b-soup" / "README.md"
REPO_ID = "Mohaaxa/sidr-math-1.5b-soup"

app = modal.App("sidr-rsi-hf-push")
hf_cache = modal.Volume.from_name("sidr-rsi-hf-cache", create_if_missing=False)
image = modal.Image.debian_slim(python_version="3.11").uv_pip_install("huggingface-hub>=0.26")


@app.function(
    image=image,
    cpu=2,
    timeout=600,
    volumes={"/cache": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-pilot")],
)
def push_model_remote(repo_id: str, card_md: str, model_dir: str = "/cache/r4_merged/R4-M1") -> str:
    import os
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing inside Modal secret 'huggingface-pilot'.")

    target = Path(model_dir)
    if not (target / "config.json").is_file():
        raise FileNotFoundError(f"Merged checkpoint not found at {target}")

    (target / "README.md").write_text(card_md, encoding="utf-8")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    url = api.upload_folder(
        folder_path=str(target),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Release sidr-math-1.5b-soup (R4-M1): 3-way equal RLVR soup + full eval card",
    )
    return f"https://huggingface.co/{repo_id}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--model-dir", default="/cache/r4_merged/R4-M1")
    parser.add_argument("--card", default=str(CARD_PATH))
    parser.add_argument("--push", action="store_true", help="Actually upload to Hugging Face")
    args = parser.parse_args()

    card_path = Path(args.card)
    card_md = card_path.read_text(encoding="utf-8")
    print(f"Target HF repo: {args.repo_id}")
    print(f"Modal dir:      {args.model_dir}")
    print(f"Model card:     {card_path} ({len(card_md)} chars)")
    if not args.push:
        print("DRY-RUN complete. Run with --push to publish from Modal datacenter.")
        return 0

    with modal.enable_output():
        with app.run():
            url = push_model_remote.remote(args.repo_id, card_md, args.model_dir)
    print(f"PUBLISHED: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
