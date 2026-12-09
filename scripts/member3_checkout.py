"""Restore original frozen source EOL bytes for previously checked-out clones.

Only an exact hash match after CRLF restoration is allowed. Never repairs logic.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def repair(root=ROOT):
    record = json.loads((root / "artifacts/member3_freeze.json").read_text(encoding="utf-8"))
    name = "src/decision.py"
    path = root / name
    original = path.read_bytes()
    expected = record["sha256"][name]
    if hashlib.sha256(original).hexdigest() == expected:
        return "already_matches_frozen_bytes"
    restored = original.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(restored).hexdigest() != expected:
        raise ValueError("Source differs beyond EOL conversion; refusing to overwrite local changes")
    path.write_bytes(restored)
    return "restored_exact_frozen_CRLF_bytes"


if __name__ == "__main__":
    print(repair())
