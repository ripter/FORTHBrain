"""Portable path and dependency discovery for FORTHBrain tests.

Resolves repository-relative paths, configurable environment overrides, and
generic host locations without hardcoding developer-specific home directories.

Supported environment variables:
  FORTHBRAIN_GFORTH      Explicit path to gforth-fast or gforth binary.
  GFORTH_FAST / GFORTH   Fallback Gforth binary overrides.
  FORTHBRAIN_MODELS_DIR  Directory containing GGUF model files (default: build/models).
  FORTHBRAIN_SMOLLM2     Explicit path to SmolLM2-135M-Instruct-Q4_0.gguf.
  FORTHBRAIN_QWEN35_08B  Explicit path to Qwen3.5-0.8B-UD-Q8_K_XL.gguf.
  FORTHBRAIN_QWEN38_27B  Explicit path to Qwen3.8-27B-UD-Q8_K_XL.gguf.
  FORTHBRAIN_LIBDIR      Directory containing compiled libforth*.dylib libraries.
  FORTHBRAIN_LLAMA_BIN   Directory containing pinned llama.cpp reference binaries.
  XDG_CACHE_HOME         Writable cache directory for Gforth libcc wrappers.
"""
from __future__ import annotations

import json
import os
import shutil
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"

SMOLLM2_FILENAME = "SmolLM2-135M-Instruct-Q4_0.gguf"
QWEN08B_FILENAME = "Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
QWEN27B_FILENAME = "Qwen3.8-27B-UD-Q8_K_XL.gguf"


def _load_local_config() -> dict:
    cfg_path = ROOT / ".forthbrain.local.json"
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


_LOCAL_CFG = _load_local_config()


def _cfg(env_key: str, json_key: str | None = None) -> str | None:
    val = os.environ.get(env_key)
    if val:
        return val
    if json_key and json_key in _LOCAL_CFG and _LOCAL_CFG[json_key]:
        return str(_LOCAL_CFG[json_key])
    return None


def models_dir() -> Path:
    val = _cfg("FORTHBRAIN_MODELS_DIR", "models_dir")
    if val:
        return Path(val).expanduser()
    return BUILD / "models"


def resolve_model(env_key: str, json_key: str, filename: str) -> Path:
    explicit = _cfg(env_key, json_key)
    if explicit:
        return Path(explicit).expanduser()
    candidate = models_dir() / filename
    if candidate.exists():
        return candidate
    fallback = BUILD / "models" / filename
    if fallback.exists():
        return fallback
    return candidate


def smollm2_model() -> Path:
    return resolve_model("FORTHBRAIN_SMOLLM2", "smollm2_model", SMOLLM2_FILENAME)


def qwen08b_model() -> Path:
    return resolve_model("FORTHBRAIN_QWEN35_08B", "qwen08b_model", QWEN08B_FILENAME)


def qwen27b_model() -> Path:
    return resolve_model("FORTHBRAIN_QWEN38_27B", "qwen27b_model", QWEN27B_FILENAME)


def resolve_gforth(*, fast: bool = True) -> str:
    env_keys = ("FORTHBRAIN_GFORTH", "GFORTH_FAST", "GFORTH") if fast else ("FORTHBRAIN_GFORTH", "GFORTH", "GFORTH_FAST")
    for key in env_keys:
        val = _cfg(key, "gforth_fast" if fast else "gforth")
        if val and Path(val).expanduser().is_file():
            return str(Path(val).expanduser())
    names = ("gforth-fast", "gforth") if fast else ("gforth", "gforth-fast")
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    home_bin = Path.home() / "local" / "gforth-1.0.2" / "bin"
    for name in names:
        cand = home_bin / name
        if cand.is_file():
            return str(cand)
    return names[0]


def resolve_llama_bin() -> Path:
    val = _cfg("FORTHBRAIN_LLAMA_BIN", "llama_bin")
    if val:
        return Path(val).expanduser()
    return BUILD / "pinned-llama-build" / "bin"


def require_file(path: Path, env_hint: str) -> Path:
    if not path.exists():
        raise unittest.SkipTest(
            f"optional resource not found: {path} (configure via {env_hint}; see docs/models.md)"
        )
    return path


def require_smollm2() -> Path:
    return require_file(smollm2_model(), "FORTHBRAIN_SMOLLM2 or FORTHBRAIN_MODELS_DIR")


def require_qwen08b() -> Path:
    return require_file(qwen08b_model(), "FORTHBRAIN_QWEN35_08B or FORTHBRAIN_MODELS_DIR")


def require_qwen27b() -> Path:
    return require_file(qwen27b_model(), "FORTHBRAIN_QWEN38_27B or FORTHBRAIN_MODELS_DIR")


def require_native_lib(name: str = "libforth_q4q8.dylib") -> Path:
    libdir = Path(os.environ.get("FORTHBRAIN_LIBDIR", str(BUILD)))
    p = libdir / name
    if not p.exists():
        raise unittest.SkipTest(
            f"optional native library not built: {p} (run: sh bench/build-engine.sh)"
        )
    return p


def require_llama_lib(name: str = "libggml-cpu.dylib") -> Path:
    p = resolve_llama_bin() / name
    if not p.exists():
        raise unittest.SkipTest(
            f"optional pinned llama.cpp reference library not built: {p} (run: sh bench/build-reference-llama.sh)"
        )
    return p


def apply_model_env(env: dict[str, str]) -> dict[str, str]:
    """Propagate resolved model/Gforth paths to subprocess environments when available."""
    m_dir = _cfg("FORTHBRAIN_MODELS_DIR", "models_dir")
    if m_dir:
        env.setdefault("FORTHBRAIN_MODELS_DIR", str(Path(m_dir).expanduser()))
    for env_key, path_fn in (
        ("FORTHBRAIN_SMOLLM2", smollm2_model),
        ("FORTHBRAIN_QWEN35_08B", qwen08b_model),
        ("FORTHBRAIN_QWEN38_27B", qwen27b_model),
    ):
        p = path_fn()
        if p.exists():
            env.setdefault(env_key, str(p))
    gf = resolve_gforth(fast=True)
    if Path(gf).is_file():
        env.setdefault("FORTHBRAIN_GFORTH", gf)
    return env


def default_env(*, libdir: Path | str | None = None, cache_dir: Path | str | None = None,
                portable_core: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.setdefault("TERM", "xterm-256color")
    if cache_dir is not None:
        env["XDG_CACHE_HOME"] = str(cache_dir)
    else:
        env.setdefault("XDG_CACHE_HOME", str(BUILD / "gforth-cache"))
    if portable_core:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
        env["FORTHBRAIN_CONFIG"] = "portable"
        env.pop("FORTHBRAIN_LIBDIR", None)
    elif libdir is not None:
        env["FORTHBRAIN_LIBDIR"] = str(libdir)
    else:
        env.setdefault("FORTHBRAIN_LIBDIR", str(BUILD))
    return apply_model_env(env)


# Convenience constants for tests that import module-level attributes.
GFORTH_FAST = resolve_gforth(fast=True)
GFORTH = resolve_gforth(fast=False)
SMOLLM2_MODEL = smollm2_model()
QWEN08B_MODEL = qwen08b_model()
QWEN27B_MODEL = qwen27b_model()
LLAMA_BIN = resolve_llama_bin()
