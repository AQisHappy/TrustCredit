"""Canonical UCI credit data, quality audit and immutable five-way split.

Run ``python -m src.data --prepare`` from the project root.  No imputation,
scaling, clipping or other statistics are fitted in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET = "y"
ID_COLUMN = "ID"
SENSITIVE_FEATURES = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]
STATUS_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]
RAW_FINANCIAL_FEATURES = ["LIMIT_BAL", *STATUS_COLUMNS, *BILL_COLUMNS, *PAYMENT_COLUMNS]
RAW_COLUMNS = ["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
               *STATUS_COLUMNS, *BILL_COLUMNS, *PAYMENT_COLUMNS, "y"]
SPLIT_NAMES = ["train", "prob_cal", "conf_cal", "validation", "test"]
SPLIT_FRACTIONS = {"train": 0.6, "prob_cal": 0.1, "conf_cal": 0.1,
                   "validation": 0.1, "test": 0.1}
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
SOURCE_FILENAME = "default of credit card clients.xls"


def sha256_file(path: str | Path) -> str:
    """Hash the bytes of a file, without embedding machine-specific paths."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _root(root: str | Path | None) -> Path:
    return PROJECT_ROOT if root is None else Path(root)


def download_raw(root: str | Path | None = None) -> Path:
    """Download the official ZIP and extract only the expected XLS member."""
    folder = _root(root) / "data" / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    xls = folder / SOURCE_FILENAME
    if xls.exists():
        return xls
    archive = folder / "uci_default_credit.zip"
    if not archive.exists():
        request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "TrustCredit-course/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            archive.write_bytes(response.read())
    with zipfile.ZipFile(archive) as bundle:
        members = [item for item in bundle.namelist() if Path(item).name == SOURCE_FILENAME]
        if len(members) != 1:
            raise ValueError("Official archive must contain exactly one expected XLS file")
        xls.write_bytes(bundle.read(members[0]))
    return xls


def normalize_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names/types while preserving every original value/row."""
    data = frame.copy()
    data.columns = [str(name).strip() for name in data.columns]
    aliases = {"default payment next month": "y", "default.payment.next.month": "y", "Y": "y"}
    data = data.rename(columns=aliases)
    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names after normalization")
    missing = sorted(set(RAW_COLUMNS) - set(data.columns))
    extra = sorted(set(data.columns) - set(RAW_COLUMNS))
    if missing or extra:
        raise ValueError(f"Unexpected raw schema: missing={missing}, extra={extra}")
    data = data.loc[:, RAW_COLUMNS]
    for column in RAW_COLUMNS:
        numeric = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"Missing/nonfinite values in {column}; investigate source before preparing")
        if not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError(f"Noninteger values in original integer field {column}")
        data[column] = numeric.astype("int64")
    validate_data(data)
    return data


def read_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".xls":
        frame = pd.read_excel(path, header=1, engine="xlrd")
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("Raw source must be the official XLS or normalized CSV")
    return normalize_raw(frame)


def validate_data(data: pd.DataFrame, expected_rows: int | None = None) -> None:
    """Reject invalid structure; never silently drop duplicates/outliers."""
    if list(data.columns) != RAW_COLUMNS:
        raise ValueError("Data must use the canonical raw column order")
    if expected_rows is not None and len(data) != expected_rows:
        raise ValueError(f"Expected {expected_rows} samples, found {len(data)}")
    values = data.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing/nonfinite raw values require explicit investigation")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Raw fields must be integers")
    if data.ID.duplicated().any() or (data.ID <= 0).any():
        raise ValueError("ID must be positive and unique")
    if not data.y.isin([0, 1]).all():
        raise ValueError("Target y must be binary 0/1")
    if (data.LIMIT_BAL <= 0).any():
        raise ValueError("LIMIT_BAL must be positive")
    if (data.AGE <= 0).any():
        raise ValueError("AGE must be positive")
    if (data[PAYMENT_COLUMNS] < 0).any().any():
        raise ValueError("Unexpected negative payment amount; investigate source")
    if not data[STATUS_COLUMNS].apply(lambda column: column.between(-2, 9)).all().all():
        raise ValueError("Unexpected repayment status outside [-2,9]; investigate source")


def audit_data(data: pd.DataFrame) -> dict:
    """Observable quality facts, including anomalies retained intentionally."""
    financial_profile_duplicates = data.duplicated(subset=RAW_FINANCIAL_FEATURES, keep=False)
    non_id = [column for column in RAW_COLUMNS if column != "ID"]
    return {
        "schema_version": "1.0",
        "rows": int(len(data)),
        "columns": int(data.shape[1]),
        "missing_by_column": {column: int(data[column].isna().sum()) for column in RAW_COLUMNS},
        "dtypes": {column: str(data[column].dtype) for column in RAW_COLUMNS},
        "observed_ranges": {column: {"min": int(data[column].min()), "max": int(data[column].max())}
                            for column in RAW_COLUMNS},
        "target_counts": {str(value): int(count) for value, count in data.y.value_counts().sort_index().items()},
        "default_rate": float(data.y.mean()),
        "duplicate_id_count": int(data.ID.duplicated().sum()),
        "duplicate_complete_row_count": int(data.duplicated().sum()),
        "rows_sharing_all_financial_features": int(financial_profile_duplicates.sum()),
        "rows_sharing_all_non_id_fields": int(data.duplicated(subset=non_id, keep=False).sum()),
        "negative_bill_counts": {column: int((data[column] < 0).sum()) for column in BILL_COLUMNS},
        "status_code_counts": {column: {str(value): int(count) for value, count in
                                       data[column].value_counts().sort_index().items()} for column in STATUS_COLUMNS},
        "demographic_code_counts": {column: {str(value): int(count) for value, count in
                                            data[column].value_counts().sort_index().items()}
                                    for column in ["SEX", "EDUCATION", "MARRIAGE"]},
        "unexplained_demographic_counts": {
            "SEX": int((~data.SEX.isin([1, 2])).sum()),
            "EDUCATION": int((~data.EDUCATION.isin([1, 2, 3, 4])).sum()),
            "MARRIAGE": int((~data.MARRIAGE.isin([1, 2, 3])).sum()),
        },
        "handling": {
            "rows_removed": 0,
            "negative_bills": "preserved verbatim; nonnegative clipping is confined to derived ratio numerators",
            "status_minus2_and_zero": "preserved; official source description does not define these codes",
            "undocumented_demographic_codes": "preserved numerically; unknown labels only in descriptive/audit presentation",
            "identical_profiles": "retained as distinct IDs; profile overlap may make evaluation optimistic",
            "outliers": "extremes reported, no winsorization or deletion",
            "statistical_fitting": "none; downstream imputers/scalers must fit Train only",
        },
    }


def make_splits(data: pd.DataFrame, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Fixed stratified sequence: test, validation, conf_cal, prob_cal, train."""
    if seed != 42:
        raise ValueError("Canonical project split requires seed=42; do not independently re-split")
    validate_data(data)
    remaining = data.sort_values("ID", kind="stable").reset_index(drop=True)
    output: dict[str, pd.DataFrame] = {}
    for name, fraction in [("test", 0.1), ("validation", 1 / 9), ("conf_cal", 1 / 8), ("prob_cal", 1 / 7)]:
        remaining, held_out = train_test_split(remaining, test_size=fraction, stratify=remaining.y,
                                               random_state=seed, shuffle=True)
        output[name] = held_out.sort_values("ID", kind="stable").reset_index(drop=True)
    output["train"] = remaining.sort_values("ID", kind="stable").reset_index(drop=True)
    return {name: output[name] for name in SPLIT_NAMES}


def _profile_overlap(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Count shared distinct financial profiles, not shared customer IDs."""
    profiles = {name: set(pd.util.hash_pandas_object(frame[RAW_FINANCIAL_FEATURES], index=False).tolist())
                for name, frame in splits.items()}
    return {f"{left}__{right}": len(profiles[left] & profiles[right])
            for i, left in enumerate(SPLIT_NAMES) for right in SPLIT_NAMES[i + 1:]}


def write_splits(splits: dict[str, pd.DataFrame], raw_sha256: str,
                 root: str | Path | None = None, overwrite: bool = False) -> dict:
    """Write once, then verify frozen files on repeat calls."""
    folder = _root(root) / "data" / "processed"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "split_manifest.json"
    existing = manifest_path.exists() or any((folder / f"{name}.csv").exists() for name in SPLIT_NAMES)
    if existing and not overwrite:
        manifest = verify_splits(root)
        if manifest["normalized_raw_sha256"] != raw_sha256:
            raise ValueError("Source changed; frozen splits will not be silently overwritten")
        for name in SPLIT_NAMES:
            saved = pd.read_csv(folder / f"{name}.csv")
            if not saved.equals(splits[name]):
                raise ValueError("Frozen split differs from deterministic split; explicit --overwrite required")
        return manifest
    all_ids: set[int] = set()
    for name in SPLIT_NAMES:
        validate_data(splits[name])
        ids = set(splits[name].ID.tolist())
        if ids & all_ids:
            raise ValueError("Overlapping sample IDs between splits")
        all_ids |= ids
    manifest = {
        "schema_version": "1.0", "random_seed": 42,
        "method": "stratified train_test_split in order Test=0.1, Validation=1/9, Conf-Cal=1/8, Prob-Cal=1/7; sort ID",
        "normalized_raw_sha256": raw_sha256,
        "python_version": platform.python_version(), "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "frozen": True,
        "test_access_rule": "No training, preprocessing fit, tuning or strategy selection on Test",
        "splits": {},
        "financial_profile_overlap_between_splits": _profile_overlap(splits),
        "overlap_note": "Different IDs with identical financial profiles are retained, so independence is at customer-ID level only",
    }
    for name in SPLIT_NAMES:
        path = folder / f"{name}.csv"
        frame = splits[name]
        frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        manifest["splits"][name] = {
            "file": f"data/processed/{name}.csv", "fraction": SPLIT_FRACTIONS[name],
            "rows": len(frame), "default_count": int(frame.y.sum()), "default_rate": float(frame.y.mean()),
            "sha256": sha256_file(path),
            "id_sha256": hashlib.sha256(",".join(map(str, frame.ID)).encode("utf-8")).hexdigest(),
        }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_splits(root: str | Path | None = None) -> dict:
    """Verify byte hashes, valid schemas, label totals and ID disjointness."""
    folder = _root(root) / "data" / "processed"
    manifest_path = folder / "split_manifest.json"
    if not manifest_path.exists():
        raise ValueError("Missing split manifest; refuse to assume existing CSVs are canonical")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seen: set[int] = set()
    for name in SPLIT_NAMES:
        path = folder / f"{name}.csv"
        details = manifest["splits"][name]
        if not path.exists() or sha256_file(path) != details["sha256"]:
            raise ValueError(f"Frozen split hash mismatch: {name}")
        frame = pd.read_csv(path)
        validate_data(frame, expected_rows=details["rows"])
        if int(frame.y.sum()) != details["default_count"]:
            raise ValueError(f"Target total mismatch: {name}")
        ids = set(frame.ID.tolist())
        if seen & ids:
            raise ValueError("Overlapping sample IDs between frozen splits")
        seen |= ids
    return manifest


def load_split(name: str, root: str | Path | None = None) -> pd.DataFrame:
    """Load one canonical raw-field split, with ID/demographics/y retained.

    Pass its records through ``build_features`` for model input.  Loading Test
    is explicit: callers remain responsible for respecting the freeze rule.
    """
    if name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {name!r}; choose from {SPLIT_NAMES}")
    folder = _root(root) / "data" / "processed"
    manifest_path = folder / "split_manifest.json"
    if not manifest_path.exists():
        raise ValueError("Prepare and freeze canonical splits before loading")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = folder / f"{name}.csv"
    details = manifest["splits"][name]
    if sha256_file(path) != details["sha256"]:
        raise ValueError(f"Frozen split hash mismatch: {name}")
    frame = pd.read_csv(path)
    validate_data(frame, expected_rows=details["rows"])
    return frame


def prepare(root: str | Path | None = None, source: str | Path | None = None,
            overwrite: bool = False) -> dict:
    """Convert official data, report quality, and create/verify canonical splits."""
    project = _root(root)
    source_path = Path(source) if source is not None else download_raw(project)
    frame = read_raw(source_path)
    validate_data(frame, expected_rows=30000)
    raw_csv = project / "data" / "raw" / "default_credit.csv"
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw_csv, index=False, encoding="utf-8", lineterminator="\n")
    manifest = write_splits(make_splits(frame), sha256_file(raw_csv), project, overwrite=overwrite)
    quality = audit_data(frame)
    quality["source"] = {
        "url": SOURCE_URL, "download_url": DOWNLOAD_URL,
        "source_file": source_path.name, "source_sha256": sha256_file(source_path),
        "normalized_file": "data/raw/default_credit.csv", "normalized_sha256": sha256_file(raw_csv),
        "license": "CC BY 4.0", "doi": "10.24432/C55S3H",
    }
    quality["split_rows"] = {name: manifest["splits"][name]["rows"] for name in SPLIT_NAMES}
    quality["financial_profile_overlap_between_splits"] = manifest["financial_profile_overlap_between_splits"]
    results = project / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "data_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true", help="Download/convert/audit/create or verify frozen splits")
    action.add_argument("--verify", action="store_true", help="Check hashes and ID disjointness without loading source XLS")
    parser.add_argument("--source", type=Path, help="Existing official XLS or normalized CSV")
    parser.add_argument("--root", type=Path, help="Project root; default inferred from this module")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace existing frozen splits; coordinate with all members first")
    args = parser.parse_args()
    manifest = prepare(args.root, args.source, args.overwrite) if args.prepare else verify_splits(args.root)
    print(json.dumps({"verified": True, "splits": {name: details["rows"] for name, details in manifest["splits"].items()}}, indent=2))


if __name__ == "__main__":
    main()
