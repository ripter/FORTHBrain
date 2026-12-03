"""Read GGUF metadata and the tensor directory, never the tensor payloads."""

import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from tests.gguf_ref import parse_gguf_independent

model = parse_gguf_independent(Path(sys.argv[1]))
template = model.kv["tokenizer.chat_template"][1].encode()
trunk = [t for t in model.tensors if t.name.startswith("blk.")
         and int(t.name.split(".")[1]) < 64]
print(json.dumps({
    "file": Path(model.path).name,
    "file_bytes": model.file_size, "alignment": model.alignment,
    "tensors": model.n_tensors, "kv_entries": model.n_kv,
    "metadata": {k: v for k, (_, v) in model.kv.items() if k.startswith("qwen35.")
                 or k in ("general.architecture", "tokenizer.ggml.pre")},
    "template_sha256": hashlib.sha256(template).hexdigest(),
    "template_exact": template == Path("chat/templates/qwen38-27b.txt").read_bytes(),
    "trunk_types": collections.Counter(t.type_name for t in trunk),
    "trunk_tensor_bytes": sum(t.nbytes for t in trunk),
    "ffn_down_by_type": collections.Counter(t.type_name for t in trunk
                                             if t.name.endswith("ffn_down.weight")),
    "selected": {t.name: [t.type_name, t.dims, t.nbytes] for t in model.tensors
                 if not t.name.startswith("blk.") or t.name.startswith(("blk.0.", "blk.3.", "blk.64."))}
}, indent=2))
