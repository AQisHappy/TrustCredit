import hashlib
import json

import pytest

from scripts.member3_checkout import repair


def fixture(root, contents):
    frozen = b"def risk():\r\n    return 1\r\n"
    (root / "src").mkdir()
    (root / "artifacts").mkdir()
    (root / "src/decision.py").write_bytes(contents)
    (root / "artifacts/member3_freeze.json").write_text(json.dumps({
        "sha256": {"src/decision.py": hashlib.sha256(frozen).hexdigest()}
    }))
    return frozen


def test_eol_restoration_preserves_exact_original_frozen_hash(tmp_path):
    frozen = fixture(tmp_path, b"def risk():\n    return 1\n")
    assert repair(tmp_path) == "restored_exact_frozen_CRLF_bytes"
    assert (tmp_path / "src/decision.py").read_bytes() == frozen


def test_matching_frozen_bytes_are_unchanged(tmp_path):
    frozen = fixture(tmp_path, b"def risk():\r\n    return 1\r\n")
    assert repair(tmp_path) == "already_matches_frozen_bytes"
    assert (tmp_path / "src/decision.py").read_bytes() == frozen


def test_actual_source_changes_are_never_overwritten(tmp_path):
    changed = b"def risk():\n    return 2\n"
    fixture(tmp_path, changed)
    with pytest.raises(ValueError, match="refusing"):
        repair(tmp_path)
    assert (tmp_path / "src/decision.py").read_bytes() == changed
