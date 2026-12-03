"""Re-score existing 009H captures. No inference. Paths are relative to repo root."""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from tests.gguf_ref import parse_gguf_independent

p = Path("build/scratch-009h/discrepancy")
cap = p / "llama_cap19"
model = Path(sys.argv[1])
info = parse_gguf_independent(model)
t = next(t for t in info.tensors if t.name == "blk.0.attn_norm.weight")
w = np.fromfile(model, dtype="<f4", offset=t.file_offset, count=t.nelems)
x = np.fromfile(cap / "model.input_embed.bin", "<f4").reshape(19, -1)
ref = np.fromfile(cap / "attn_norm-0.bin", "<f4").reshape(x.shape)
eps = np.float32(info.kv["qwen35.attention.layer_norm_rms_epsilon"][1])
xd = x.astype("d")
# Use the same serial addition order as the Forth scalar loop.
ss = np.add.accumulate(xd * xd, axis=1)[:, -1:]
scale = 1 / np.sqrt(ss / x.shape[1] + eps)
single = (xd * scale * w).astype("f")
two = (xd * scale).astype("f") * w
ss_ref = np.add.accumulate((x * x).astype("d"), axis=1)[:, -1:]
scale_ref = np.float32(1) / np.sqrt((ss_ref / x.shape[1]).astype("f") + eps)
matched = x * scale_ref * w
for name, a in (("single", single), ("two", two), ("cpu_source", matched)):
    print(name, "pos0_diff_lanes", np.count_nonzero(a[0] != ref[0]),
          "all_diff_lanes", np.count_nonzero(a != ref), "max_abs", np.max(abs(a-ref)))
for name, a in (("capture", ref), ("single", single), ("two", two)):
    blocks = a.reshape(19, -1, 32)
    b = blocks[9, 21]
    i = np.argmax(abs(b))
    print(name, "pos9_block21_lanes0_peak", b[0], i, b[i],
          "stored_scale_bits", hex(int(np.float16(abs(b[i])/np.float32(127)).view("H"))))
for path in (cap / "model.input_embed.bin", cap / "attn_norm-0.bin", cap / "result_output.bin"):
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
for width in (1024, 3584):
    packed = {name: np.fromfile(p / f"ident_k{width}_{name}.q8", "u1").reshape(-1, 34)
              for name in ("port", "neon", "ggml")}
    print("archived packed rows", width, "blocks", len(packed["port"]), "diff_bytes",
          {name: int(np.count_nonzero(data != packed["port"])) for name, data in packed.items()})
logits = np.fromfile(cap / "result_output.bin", "<f4").reshape(19, -1)
for directory in sorted(p.glob("s19_*")):
    f = np.fromfile(directory / "logits.bin", "<f4").reshape(logits.shape)
    delta = abs(f-logits).max(axis=1)
    cos = np.sum(f.astype("d") * logits, axis=1) / (
        np.linalg.norm(f.astype("d"), axis=1) * np.linalg.norm(logits.astype("d"), axis=1))
    print(directory.name, "peak", delta.max(), "abs_fail", np.where(delta > .5)[0],
          "cos_min", cos.min(), "cos_fail", np.where(cos < .9995)[0],
          "top1", sum(f.argmax(axis=1) == logits.argmax(axis=1)))
