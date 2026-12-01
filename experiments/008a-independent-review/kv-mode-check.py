#!/usr/bin/env python3
"""Diagnose the old KV test's two distinct attention modes, without editing it."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("checkout", type=Path)
args = parser.parse_args()
root = args.checkout.resolve()
sys.path.insert(0, str(root))
from tests.oracle_model_forward import get_oracle  # noqa: E402

model = root / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
ref = get_oracle(model).forward_cached([504, 3575, 282, 4649, 314], quantized_activations=True)
with tempfile.TemporaryDirectory(prefix="kv-modes-") as temp:
    p = Path(temp)
    source = f'''
s" {root / "src/kv-cache.fs"}" included
s" {model}" brain-open
1 model-alloc 5 kv-alloc
create toks 504 , 3575 , 282 , 4649 , 314 ,
create logits 49152 4 * allot
: sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;
model-use-portable attn-use-neon-stages kv-reset
toks 5 logits model-cached-prefill
kv-k-base 30 5 * 192 * 4 * s" {p / "mixed-k.bin"}" sv
logits 49152 4 * s" {p / "mixed-logits.bin"}" sv
model-use-portable attn-use-portable kv-reset
toks 5 logits model-cached-prefill
kv-k-base 30 5 * 192 * 4 * s" {p / "portable-k.bin"}" sv
logits 49152 4 * s" {p / "portable-logits.bin"}" sv
kv-free model-free brain-close bye
'''
    script = p / "mode.fs"
    script.write_text(source)
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(root / "build"))
    run = subprocess.run(["gforth-fast", str(script)], cwd=root, env=env,
                         capture_output=True, text=True, timeout=180, check=True)
    output = {}
    for mode in ("mixed", "portable"):
        keys = np.fromfile(p / f"{mode}-k.bin", dtype="<f4").reshape(30, 5, 192)
        logits = np.fromfile(p / f"{mode}-logits.bin", dtype="<f4")
        output[mode] = {
            "attention": "neon-stages" if mode == "mixed" else "portable",
            "k_layer27_max_abs_vs_python": float(np.max(np.abs(keys[27] - ref["k_cache"][27]))),
            "all_k_max_abs_vs_python": float(np.max(np.abs(keys - ref["k_cache"]))),
            "last_logits_max_abs_vs_python": float(np.max(np.abs(logits - ref["logits"][-1]))),
        }
    print(json.dumps(output, indent=2))
