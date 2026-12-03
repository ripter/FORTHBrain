"""Compare the actual layer-4 convolution and matrix slots on real layer-3 outputs."""
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from tests.test_qwen_ssm_009h1 import run_driver

root = Path("build/009hr")
src = Path("build/scratch-009h/discrepancy/llama_cap19/l_out-3.bin")
with tempfile.TemporaryDirectory(dir=root) as tmp:
    work = Path(tmp)
    inputs = work / "inputs"
    np.fromfile(src, "<f4", count=3 * 1024).tofile(inputs)
    for mode in ("portable", "native"):
        dest = work / mode
        dest.mkdir()
        run_driver("tests/qwen35-recurrent-009f.fs", 4, inputs, dest / "out",
                   dest, mode == "native")
    for step in range(3):
        for kind, stride_bytes in (("conv_state", 6144 * 3 * 4),
                                   ("state", 16 * 128 * 128 * 4)):
            arrays = []
            for mode in ("portable", "native"):
                file = work / mode / f"{kind}-{step}.bin"
                arrays.append(np.fromfile(file, "u1", count=stride_bytes, offset=3*stride_bytes))
            a, b = arrays
            assert a.size == b.size == stride_bytes
            print(step, kind, "bytes", a.size, "nonzero_bytes", np.count_nonzero(a),
                  "different_bytes", np.count_nonzero(a != b))
