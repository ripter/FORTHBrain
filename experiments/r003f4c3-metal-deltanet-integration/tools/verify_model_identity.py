#!/usr/bin/env python3
"""Verify read-only model identities (size + SHA-256) and record evidence."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EV = Path(__file__).resolve().parents[1] / "evidence"
MODELS = {
    "qwen35-0.8b": {
        "path": str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
        "expected_size": None,
        "expected_sha256": None,
    },
    "qwen38-27b": {
        "path": str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"),
        "expected_size": 31457991680,
        "expected_sha256": "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
    },
}


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    out = {"source": "tools/verify_model_identity.py", "models": {}}
    ok = True
    for name, spec in MODELS.items():
        p = Path(spec["path"])
        if not p.exists():
            out["models"][name] = {"path": spec["path"], "exists": False, "ok": False}
            ok = False
            continue
        size = p.stat().st_size
        digest = sha256_file(p)
        m_ok = True
        if spec["expected_size"] is not None:
            m_ok = m_ok and size == spec["expected_size"]
        if spec["expected_sha256"] is not None:
            m_ok = m_ok and digest == spec["expected_sha256"]
        out["models"][name] = {
            "path": spec["path"],
            "exists": True,
            "size_bytes": size,
            "sha256": digest,
            "expected_size": spec["expected_size"],
            "expected_sha256": spec["expected_sha256"],
            "ok": bool(m_ok),
        }
        ok = ok and m_ok
        print(f"MODEL {name} size={size} sha256={digest} ok={m_ok}")
    out["ok"] = ok
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "model-identity.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
