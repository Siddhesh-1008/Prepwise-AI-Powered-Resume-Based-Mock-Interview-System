"""Non-secret application identity for correlating diagnostics to loaded code."""

import hashlib
from pathlib import Path


def compute_build_id() -> str:
    """Hash application Python sources; no environment values or user data included."""
    app_root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(app_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(app_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()[:24]}"
