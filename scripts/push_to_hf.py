#!/usr/bin/env python3
"""Upload processed Parquet splits to a private Hugging Face Hub dataset repository."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

TIER_FILES: dict[str, list[str]] = {
    "50k": ["train_50k.parquet", "val.parquet", "test_random.parquet", "test_scaffold.parquet", "dataset_stats.json"],
    "100k": ["train_100k.parquet", "val.parquet", "test_random.parquet", "test_scaffold.parquet", "dataset_stats.json"],
    "full": [
        "train_50k.parquet",
        "train_100k.parquet",
        "train_full.parquet",
        "val.parquet",
        "test_random.parquet",
        "test_scaffold.parquet",
        "dataset_stats.json",
    ],
    "smoke": ["train_full.parquet", "val.parquet", "test_random.parquet", "test_scaffold.parquet", "dataset_stats.json"],
}


def push_dataset(
    data_dir: Path,
    repo_id: str,
    tier: str = "full",
    private: bool = True,
) -> None:
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    wanted = TIER_FILES[tier]
    uploaded: list[str] = []
    for fname in wanted:
        local_path = data_dir / fname
        if not local_path.exists():
            print(f"[skip] {local_path} does not exist")
            continue
        path_in_repo = f"data/{fname}" if fname.endswith(".parquet") else fname
        print(f"[upload] {local_path} -> hf://datasets/{repo_id}/{path_in_repo}")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
        )
        uploaded.append(path_in_repo)

    print(f"Uploaded {len(uploaded)} files to private={private} repo '{repo_id}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push processed dataset to Hugging Face Hub")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Target HF dataset repo, e.g. username/chemqwen-spectra-smiles",
    )
    parser.add_argument(
        "--tier",
        choices=["smoke", "50k", "100k", "full"],
        default="full",
        help="Which split files to upload",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Make the HF repo public (default is private)",
    )
    args = parser.parse_args()
    push_dataset(
        data_dir=args.data_dir,
        repo_id=args.repo_id,
        tier=args.tier,
        private=not args.public,
    )


if __name__ == "__main__":
    main()
