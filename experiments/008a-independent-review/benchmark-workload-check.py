#!/usr/bin/env python3
"""Check actual emitted counts/IDs for the 007D generation timing inputs, untimed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("checkout", type=Path)
args = parser.parse_args()
root = args.checkout.resolve()
fixtures = json.loads((root / "tests/token_fixtures.json").read_text())["fixtures"]
tok32 = next(row["tokens"] for row in fixtures if row["name"] == "seq32_forth_apple_silicon")
toks = tok32 * 32
model = root / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
lines = [
    f's" {root / "src/generate-cached.fs"}" included',
    f's" {model}" brain-open 256 cgen-alloc 0 cgen-stream-on ! 4 model-parallel-lmhead-on',
    "create tokens " + " ".join(f"{token} ," for token in toks[:37]),
    ": show-ids ( -- ) cgen-n-gen @ 0 do cgen-out-ids i cells + @ . loop cr ;",
]
for nprompt, nnew in ((5, 16), (5, 64), (37, 16), (37, 64)):
    lines += [
        f'tokens {nprompt} {nnew} cgen-from-tokens drop '
        f'." COUNT {nprompt} {nnew} " cgen-n-gen @ . cgen-stop-reason @ . show-ids'
    ]
lines.append("model-parallel-off cgen-free brain-close bye")
with tempfile.TemporaryDirectory(prefix="bench-workload-") as temp:
    script = Path(temp) / "workload.fs"
    script.write_text("\n".join(lines) + "\n")
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(root / "build"))
    run = subprocess.run(["gforth-fast", str(script)], cwd=root, env=env, capture_output=True,
                         text=True, timeout=120, check=True)
    results = []
    for line in run.stdout.splitlines():
        if not line.startswith("COUNT "):
            continue
        _, nprompt, nnew, count, stop, *ids = line.split()
        nprompt, nnew, count, stop = map(int, (nprompt, nnew, count, stop))
        ids = list(map(int, ids))
        assert len(ids) == count
        cmd = [str(root / "build/llama-capture-tok-gen"), "--gen", str(model), "4",
               str(nnew), "0", "-"] + list(map(str, toks[:nprompt]))
        reference = subprocess.run(cmd, cwd=root, capture_output=True, text=True,
                                   timeout=90, check=True)
        refline = next(x for x in reference.stdout.splitlines() if x.startswith("GEN_IDS="))
        refids = list(map(int, refline.removeprefix("GEN_IDS=").split(",")))
        results.append({"prompt_tokens": nprompt, "requested": nnew, "forth_emitted": count,
                        "forth_stop_reason": stop, "llama_emitted": len(refids),
                        "same_generated_ids": ids == refids,
                        "forth_ids": ids, "llama_ids": refids})
print(json.dumps({"fixture": "seq32_forth_apple_silicon repeated", "cases": results}, indent=2))
