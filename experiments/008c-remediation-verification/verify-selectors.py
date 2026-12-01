#!/usr/bin/env python3
"""Check printed deferred bindings for full, narrow, and custom configurations."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
TEMP = "/private/var/folders/7q/gswjs6k54fx6y9pk9kj4vksm0000gn/T/opencode"
SOURCE = f"""
include {ROOT / 'src/kv-cache.fs'}
: custom-silu-008c ( g u d n -- ) silu-mul-f32 ;
forthbrain-use-portable
." BEGIN_PORTABLE" cr forthbrain-ops-info ." END_PORTABLE" cr
forthbrain-use-native
." BEGIN_NATIVE" cr forthbrain-ops-info ." END_NATIVE" cr
' custom-silu-008c is op-silu-mul
model-use-portable attn-use-neon-gqa3
." BEGIN_NARROW" cr forthbrain-ops-info ." END_NARROW" cr
forthbrain-use-native
." BEGIN_NATIVE_AFTER_CUSTOM" cr forthbrain-ops-info ." END_NATIVE_AFTER_CUSTOM" cr
forthbrain-use-portable
." BEGIN_PORTABLE_AFTER_CUSTOM" cr forthbrain-ops-info ." END_PORTABLE_AFTER_CUSTOM" cr
bye
"""


def bindings(out, label):
    body = out.split(f"BEGIN_{label}\n", 1)[1].split(f"END_{label}", 1)[0]
    return {line.split("->", 1)[0].strip(): line.split("->", 1)[1].strip()
            for line in body.splitlines() if "->" in line}


def main():
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(ROOT / "build"),
               XDG_CACHE_HOME=str(ROOT / "build/gforth-cache-008c"))
    with tempfile.TemporaryDirectory(prefix="008c-select-", dir=TEMP) as td:
        path = Path(td) / "check.fs"
        path.write_text(SOURCE)
        p = subprocess.run(["gforth-fast", str(path)], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=60, check=True)
    portable = bindings(p.stdout, "PORTABLE")
    native = bindings(p.stdout, "NATIVE")
    narrow = bindings(p.stdout, "NARROW")
    custom = bindings(p.stdout, "NATIVE_AFTER_CUSTOM")
    restored = bindings(p.stdout, "PORTABLE_AFTER_CUSTOM")
    expected_p = {
        "matvec-q4-q8": "gemv-q4-q8-scalar",
        "op-matvec-q4_1": "gemv-q4_1-q8_1-scalar",
        "op-matvec-q8_0": "gemv-q8_0-q8_0-scalar",
        "op-quant-q8_0": "quantize-f32>q8_0-scalar",
        "op-quant-q8_1": "quantize-f32>q8_1-scalar",
        "op-attn-cached": "causal-gqa-attn-cached-f32",
        "op-attn": "causal-gqa-attn-f32",
        "op-rmsnorm": "rms-norm-f32",
        "op-rope": "rope-norm-f32",
        "op-silu-mul": "silu-mul-f32",
        "op-block": "transformer-block-forward",
        "op-block-kv": "transformer-block-cached",
        "op-lm-head": "model-lm-head-one",
    }
    expected_n = dict(expected_p, **{
        "matvec-q4-q8": "gemv-q4-q8-forth-fused4",
        "op-matvec-q4_1": "gemv-q4_1-q8_1-forth-fused2",
        "op-matvec-q8_0": "gemv-q8_0-q8_0-forth-fused2",
        "op-quant-q8_0": "quantize-f32>q8_0-forth-neon",
        "op-quant-q8_1": "quantize-f32>q8_1-forth-neon",
        "op-attn-cached": "causal-gqa-attn-cached-neon-stages",
    })
    assert portable == expected_p, (portable, expected_p)
    assert native == expected_n, (native, expected_n)
    assert narrow["op-silu-mul"] == "custom-silu-008c"
    assert narrow["op-attn-cached"] == "causal-gqa-attn-cached-neon-gqa3"
    assert custom["op-silu-mul"] == "custom-silu-008c"
    assert restored == expected_p
    print(p.stdout, end="")
    print("All printed bindings matched direct inspection of the expected deferred words.")
    print("NOTE: native selector preserves custom non-model/non-cached-attention bindings.")


if __name__ == "__main__":
    main()
