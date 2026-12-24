"""Unit tests for incremental SFT utilities (checkpoint sorting and unseen-molecule slicing)."""

from pathlib import Path

from datasets import Dataset

from chemqwen.train.sft import filter_and_slice_train_dataset, find_latest_checkpoint


def test_find_latest_checkpoint_sorts_numerically(tmp_path: Path):
    for step in (150, 450, 900, 1000, 1200):
        (tmp_path / f"checkpoint-{step}").mkdir()
    # String sort would wrongly pick checkpoint-900; numeric sort must pick checkpoint-1200
    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None
    assert Path(latest).name == "checkpoint-1200"


def test_find_latest_checkpoint_empty(tmp_path: Path):
    assert find_latest_checkpoint(tmp_path) is None


def test_filter_and_slice_excludes_seen_and_is_disjoint_across_offsets():
    ds = Dataset.from_dict(
        {
            "inchikey_14": [f"IK{i:012d}" for i in range(100)],
            "user_prompt": [f"p{i}" for i in range(100)],
            "target_smiles": ["CCO"] * 100,
        }
    )
    seen = {f"IK{i:012d}" for i in range(20)}

    stage_1b = filter_and_slice_train_dataset(
        ds, excluded_inchikeys=seen, seed=42, train_offset=0, max_train_samples=30
    )
    stage_1c = filter_and_slice_train_dataset(
        ds, excluded_inchikeys=seen, seed=42, train_offset=30, max_train_samples=30
    )

    ik_1b = set(stage_1b["inchikey_14"])
    ik_1c = set(stage_1c["inchikey_14"])
    assert len(ik_1b) == 30
    assert len(ik_1c) == 30
    assert ik_1b.isdisjoint(seen)
    assert ik_1c.isdisjoint(seen)
    assert ik_1b.isdisjoint(ik_1c)


def test_filter_and_slice_refined_full_modality_ratio_and_zero_overlap():
    from chemqwen.data.prompt_builder import ALL_MODALITIES

    full_key = ",".join(ALL_MODALITIES)
    n = 400
    ds = Dataset.from_dict(
        {
            "inchikey_14": [f"IK{i:012d}" for i in range(n)],
            "user_prompt": [f"p{i}" for i in range(n)],
            "target_smiles": ["CCO"] * n,
            # ~65% full-5 + formula, 35% partial
            "include_formula": [i % 10 != 0 for i in range(n)],
            "active_modalities": [full_key if (i % 20) < 14 else "h_nmr,c_nmr" for i in range(n)],
        }
    )
    stage_1a = {f"IK{i:012d}" for i in range(50)}

    stage_1b = filter_and_slice_train_dataset(
        ds, excluded_inchikeys=stage_1a, seed=42, train_offset=0, max_train_samples=100
    )
    stage_1c = filter_and_slice_train_dataset(
        ds,
        excluded_inchikeys=stage_1a,
        seed=42,
        train_offset=100,
        max_train_samples=100,
        full_modality_ratio=0.85,
    )

    ik_1b = set(stage_1b["inchikey_14"])
    ik_1c = set(stage_1c["inchikey_14"])
    assert len(ik_1c) == 100
    assert ik_1c.isdisjoint(stage_1a)
    assert ik_1c.isdisjoint(ik_1b)

    full_cnt = sum(
        1
        for inc, mods in zip(stage_1c["include_formula"], stage_1c["active_modalities"], strict=True)
        if inc and mods == full_key
    )
    assert full_cnt == 85

