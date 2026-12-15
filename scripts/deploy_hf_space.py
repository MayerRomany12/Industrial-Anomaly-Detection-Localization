r"""One-command automated deployment of the Qualora FastAPI Backend + Models to Hugging Face.

What this script does automatically:
1. Authenticates with your Hugging Face Write Token (`--token hf_...` or `$HF_TOKEN`).
2. Creates a free Hugging Face Dataset repository (`<your-username>/qualora-assets`) to store
   your trained model checkpoints and the compact 294 MB unseen test samples (instead of 5 GB).
3. Creates & deploys a free Hugging Face Docker Space (`<your-username>/qualora-api`, 16 GB RAM)
   configured with `HF_ASSETS_REPO=<your-username>/qualora-assets` and prints your live HTTPS API
   URL immediately (`https://<your-username>-qualora-api.hf.space`).
4. Uploads the demo test samples + trained model checkpoints smallest-first with resumable uploads.

Usage:
    .\.venv\Scripts\python.exe scripts/deploy_hf_space.py --token hf_YOUR_WRITE_TOKEN
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SPACE_README_TEMPLATE = """---
title: Qualora Industrial Anomaly API
emoji: 🔷
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Qualora — FastAPI Industrial Anomaly Detection & Localization Engine

Live backend powering the **Qualora** React (Vercel) & Streamlit Cloud applications across all 15 MVTec AD categories.
- Interactive OpenAPI Docs: `/docs`
- Health Check: `/api/health`
"""


def _stage_demo_mvtec(mvtec_root: Path, stage_dir: Path) -> int:
    """Copy only the compact unseen test samples & ground-truth masks used by the UI (~294 MB)."""
    from src.data.constants import MVTEC_CATEGORIES

    demo_root = stage_dir / "demo_mvtec"
    count = 0
    for cat in MVTEC_CATEGORIES:
        test_dir = mvtec_root / cat / "test"
        gt_root = mvtec_root / cat / "ground_truth"
        if not test_dir.is_dir():
            continue
        for sub in sorted(test_dir.iterdir()):
            if not sub.is_dir():
                continue
            limit = 6 if sub.name == "good" else 3
            files = sorted([p for p in sub.iterdir() if p.is_file()])[:limit]
            for img_path in files:
                dst = demo_root / cat / "test" / sub.name / img_path.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, dst)
                count += 1

                if sub.name != "good" and gt_root.is_dir():
                    gt_sub = gt_root / sub.name
                    if gt_sub.is_dir():
                        expected_stem = f"{img_path.stem}_mask"
                        for cand in gt_sub.iterdir():
                            if cand.is_file() and cand.stem == expected_stem:
                                gt_dst = demo_root / cat / "ground_truth" / sub.name / cand.name
                                gt_dst.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(cand, gt_dst)
                                count += 1
    return count


def _stage_space_code(stage_dir: Path) -> None:
    """Stage clean backend source files for the Hugging Face Docker Space."""
    (stage_dir / "README.md").write_text(SPACE_README_TEMPLATE, encoding="utf-8")
    shutil.copy2(REPO_ROOT / "Dockerfile", stage_dir / "Dockerfile")
    shutil.copy2(REPO_ROOT / "requirements.txt", stage_dir / "requirements.txt")

    ignore_pycache = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
    shutil.copytree(REPO_ROOT / "src", stage_dir / "src", ignore=ignore_pycache)
    shutil.copytree(REPO_ROOT / "backend", stage_dir / "backend", ignore=ignore_pycache)

    eval_src = REPO_ROOT / "results" / "evaluation"
    if eval_src.is_dir():
        shutil.copytree(eval_src, stage_dir / "results" / "evaluation", ignore=ignore_pycache)

    summary_md = REPO_ROOT / "docs" / "Evaluation_Comparison_Summary.md"
    if summary_md.is_file():
        (stage_dir / "docs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary_md, stage_dir / "docs" / "Evaluation_Comparison_Summary.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Qualora FastAPI + Models to Hugging Face.")
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Hugging Face Write Token (starts with hf_...).",
    )
    parser.add_argument(
        "--space-name",
        default="qualora-api",
        help="Name for the Hugging Face Docker Space (default: qualora-api).",
    )
    parser.add_argument(
        "--assets-name",
        default="qualora-assets",
        help="Name for the Hugging Face Dataset repo storing weights (default: qualora-assets).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["autoencoder", "patchcore", "efficientad", "padim"],
        choices=["autoencoder", "patchcore", "efficientad", "padim"],
        help="Which trained models to upload (ordered smallest-first by default).",
    )
    parser.add_argument(
        "--skip-samples",
        action="store_true",
        help="Skip uploading the 294 MB unseen test demo samples.",
    )
    args = parser.parse_args()

    token = args.token.strip()
    if not token:
        print("ERROR: Missing Hugging Face Write Token. Pass --token hf_XXXX")
        sys.exit(1)

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    user_info = api.whoami()
    username = user_info["name"]

    space_repo = f"{username}/{args.space_name}"
    assets_repo = f"{username}/{args.assets_name}"
    slug_user = username.lower().replace("_", "-")
    slug_space = args.space_name.lower().replace("_", "-")
    live_url = f"https://{slug_user}-{slug_space}.hf.space"

    print("=" * 72)
    print(f"Authenticated as Hugging Face user : {username}")
    print(f"Assets Dataset Repo                : https://huggingface.co/datasets/{assets_repo}")
    print(f"Docker Space Repo                  : https://huggingface.co/spaces/{space_repo}")
    print(f"LIVE FASTAPI BACKEND URL           : {live_url}")
    print("=" * 72)

    # 1. Create Assets Dataset Repo
    print("\n[1/3] Creating Hugging Face Assets Repo...")
    api.create_repo(repo_id=assets_repo, repo_type="dataset", private=False, exist_ok=True)

    # 2. Create & Push Docker Space Code immediately so Docker starts building right away!
    print("\n[2/3] Creating & deploying Hugging Face Docker Space (builds in ~2 mins)...")
    api.create_repo(
        repo_id=space_repo,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )
    api.add_space_variable(repo_id=space_repo, key="HF_ASSETS_REPO", value=assets_repo)

    with tempfile.TemporaryDirectory(prefix="qualora_space_") as tmp_space:
        stage_path = Path(tmp_space)
        _stage_space_code(stage_path)
        api.upload_folder(
            repo_id=space_repo,
            repo_type="space",
            folder_path=str(stage_path),
            commit_message="Deploy Qualora FastAPI Docker Space",
        )
    print(f"  -> Space code uploaded! Building at: https://huggingface.co/spaces/{space_repo}")

    # 3. Upload Demo Samples + Model Checkpoints (Smallest first so app goes live fast!)
    print("\n[3/3] Uploading demo test samples & model checkpoints to Assets Repo...")
    mvtec_root = REPO_ROOT / "mvtec_anomaly_detection"
    if not args.skip_samples and mvtec_root.is_dir():
        with tempfile.TemporaryDirectory(prefix="qualora_demo_") as tmp_demo:
            tmp_demo_path = Path(tmp_demo)
            num_files = _stage_demo_mvtec(mvtec_root, tmp_demo_path)
            print(f"  -> Uploading {num_files} unseen demo test images & GT masks (~294 MB)...")
            api.upload_folder(
                repo_id=assets_repo,
                repo_type="dataset",
                folder_path=str(tmp_demo_path / "demo_mvtec"),
                path_in_repo="demo_mvtec",
                commit_message="Upload compact MVTec unseen demo test samples & masks",
            )
            print("  -> Demo test samples uploaded!")

    artifacts_root = REPO_ROOT / "artifacts"
    for model_name in args.models:
        model_dir = artifacts_root / model_name
        if not model_dir.is_dir():
            print(f"  -> Skipping '{model_name}' (folder {model_dir} not found locally).")
            continue
        print(f"  -> Uploading trained weights for '{model_name}'...")
        api.upload_folder(
            repo_id=assets_repo,
            repo_type="dataset",
            folder_path=str(model_dir),
            path_in_repo=f"artifacts/{model_name}",
            commit_message=f"Upload {model_name} 15-category checkpoints",
        )
        print(f"  -> '{model_name}' (15/15 categories) is now LIVE in the cloud!")

    print("\n" + "=" * 72)
    print("ALL DONE! Your 24/7 Cloud Backend URL is:")
    print(f"  {live_url}")
    print("\nPaste this URL as:")
    print(f"  - Vercel Env Var      : VITE_API_BASE_URL = {live_url}")
    print(f"  - Streamlit Secret    : API_BASE_URL = \"{live_url}\"")
    print("=" * 72)


if __name__ == "__main__":
    main()
