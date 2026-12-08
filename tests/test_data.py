"""Meaningful governance checks: identity, preservation, freeze and source types."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data import (RAW_COLUMNS, RAW_FINANCIAL_FEATURES, SPLIT_NAMES,
                      load_split, make_splits, normalize_raw, validate_data,
                      verify_splits, write_splits)


def example_data(n=1000):
    frame = pd.DataFrame({name: np.zeros(n, dtype=np.int64) for name in RAW_COLUMNS})
    frame["ID"] = np.arange(1, n + 1)
    frame["LIMIT_BAL"] = 10000
    frame["AGE"] = 30
    frame["SEX"] = 1
    frame["EDUCATION"] = 0  # Undocumented code must survive normalization.
    frame["MARRIAGE"] = 0
    frame["PAY_0"] = -2
    frame["BILL_AMT1"] = -500
    frame["y"] = (np.arange(n) % 5 == 0).astype("int64")
    return frame


def test_five_splits_exact_stratified_disjoint_complete_and_repeatable():
    frame = example_data(30000)
    left = make_splits(frame)
    right = make_splits(frame.sample(frac=1, random_state=99))
    seen = set()
    for name in SPLIT_NAMES:
        expected = 18000 if name == "train" else 3000
        assert len(left[name]) == expected
        assert left[name].y.mean() == pytest.approx(0.2)
        assert set(left[name].ID).isdisjoint(seen)
        seen.update(left[name].ID)
        pd.testing.assert_frame_equal(left[name], right[name])
    assert seen == set(frame.ID)


def test_original_negative_and_unknown_codes_and_identical_profiles_survive():
    frame = example_data()
    normalized = normalize_raw(frame.rename(columns={"y": "default payment next month"}))
    pd.testing.assert_frame_equal(normalized, frame)
    merged = pd.concat(make_splits(normalized).values()).sort_values("ID").reset_index(drop=True)
    pd.testing.assert_frame_equal(merged, frame)
    assert len(merged.drop_duplicates(subset=RAW_FINANCIAL_FEATURES)) == 1


@pytest.mark.parametrize("column,value", [("ID", 0), ("LIMIT_BAL", 0), ("y", 2),
                                           ("PAY_AMT1", -1), ("PAY_0", 10)])
def test_rejects_severe_invalids(column, value):
    frame = example_data()
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_data(frame)


def test_rejects_duplicate_id_missing_nonfinite_and_fractional_fields():
    duplicate = example_data()
    duplicate.loc[0, "ID"] = duplicate.loc[1, "ID"]
    with pytest.raises(ValueError, match="unique"):
        validate_data(duplicate)
    with pytest.raises(ValueError, match="missing"):
        normalize_raw(example_data().drop(columns="AGE"))
    for value in [float("nan"), float("inf"), 1.5]:
        frame = example_data().astype(float)
        frame.loc[0, "AGE"] = value
        with pytest.raises(ValueError):
            normalize_raw(frame)


def test_write_once_verify_repeat_and_detect_tampering(tmp_path):
    splits = make_splits(example_data())
    manifest = write_splits(splits, "source-digest", root=tmp_path)
    assert manifest["random_seed"] == 42
    assert verify_splits(tmp_path)["frozen"] is True
    before = (tmp_path / "data/processed/train.csv").read_bytes()
    assert write_splits(splits, "source-digest", root=tmp_path) == manifest
    assert (tmp_path / "data/processed/train.csv").read_bytes() == before
    pd.testing.assert_frame_equal(load_split("train", root=tmp_path), splits["train"])
    with pytest.raises(ValueError, match="Source changed"):
        write_splits(splits, "different-source", root=tmp_path)
    path = tmp_path / "data/processed/train.csv"
    path.write_bytes(before + b"\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_splits(tmp_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_split("train", root=tmp_path)


def test_never_adopts_unmanifested_csvs(tmp_path):
    folder = tmp_path / "data/processed"
    folder.mkdir(parents=True)
    example_data().to_csv(folder / "train.csv", index=False)
    with pytest.raises(ValueError, match="Missing split manifest"):
        write_splits(make_splits(example_data()), "source", root=tmp_path)


def test_schema_matches_source_and_feature_contract():
    from pathlib import Path
    schema_path = Path(__file__).resolve().parents[1] / "data/schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["format"]["raw_columns"] == RAW_COLUMNS
    assert schema["model_input"]["raw_financial_features"] == RAW_FINANCIAL_FEATURES
    assert len(schema["columns"]) == 25
    assert len(schema["derived_columns"]) == 6
