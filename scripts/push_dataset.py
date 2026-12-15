#!/usr/bin/env python3
"""Upload a local LeRobot dataset to your Hugging Face account, so Colab can train on it.

Usage (inside your lerobot conda env, after `hf auth login` with a WRITE token):

  python push_dataset.py ~/.cache/huggingface/lerobot/local/so101_act_pilot YOUR_HF_USERNAME/so101_act_pilot

Add --private to keep the dataset private (Colab can still read it with your token).
Run it again after recording more demos: it re-uploads and moves the version tag,
which LeRobot needs to download the newest copy.
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RevisionNotFoundError


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload a local LeRobot dataset to the Hugging Face Hub.")
    ap.add_argument("folder", help="local dataset folder (the one containing meta/, data/, videos/)")
    ap.add_argument("repo_id", help="where to upload it, e.g. YOUR_HF_USERNAME/so101_act_pilot")
    ap.add_argument("--private", action="store_true", help="make the dataset private")
    args = ap.parse_args()

    root = Path(args.folder).expanduser()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        sys.exit(f"No LeRobot dataset found at {root} (missing meta/info.json). Check the folder path.")
    if args.repo_id.count("/") != 1 or args.repo_id.startswith("local/"):
        sys.exit("The second argument must be YOUR_HF_USERNAME/dataset_name, e.g. dv123/so101_act_pilot")

    info = json.loads(info_path.read_text())
    version = info.get("codebase_version")
    cameras = [k for k, f in info.get("features", {}).items() if f.get("dtype") == "video"]
    print(f"Found: {info.get('total_episodes')} demos, {info.get('total_frames')} frames at {info.get('fps')} fps")
    print(f"Cameras: {', '.join(cameras) or 'none'}    Format: {version}")
    if not version:
        sys.exit("meta/info.json has no codebase_version, so the upload can't be tagged. Send me this output.")

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        sys.exit("Not logged in to Hugging Face. Run `hf auth login` with a WRITE token, then try again.")
    print(f"Logged in as: {user}")
    if args.repo_id.split("/")[0] != user:
        print(f"Note: uploading to '{args.repo_id.split('/')[0]}', not your username '{user}'.")

    print("Uploading (a minute or two for 25 demos)...")
    api.create_repo(args.repo_id, repo_type="dataset", private=True if args.private else None, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=str(root),
        repo_type="dataset",
        ignore_patterns=["images/"],  # temporary frames, not part of the dataset
    )

    # LeRobot downloads the commit tagged with the dataset format version, so (re)point the tag here.
    with contextlib.suppress(RevisionNotFoundError):
        api.delete_tag(args.repo_id, tag=version, repo_type="dataset")
    api.create_tag(args.repo_id, tag=version, repo_type="dataset")

    print(f"\nDone. Dataset: https://huggingface.co/datasets/{args.repo_id}")
    print(f"Use this in Colab: --dataset.repo_id={args.repo_id}")


if __name__ == "__main__":
    main()
