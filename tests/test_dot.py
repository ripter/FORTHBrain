"""Independent deterministic FP32-storage fixtures; Python stdlib only."""
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SEED = 0xF047B
F32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]


def cases():
    r = random.Random(SEED)
    base = [
        ("empty", [], []), ("single", [2.5], [-3]),
        ("hand", [1, 2, 3], [4, -5, 6]),
        ("zeros", [0]*32, [1]*32), ("ones", [1]*128, [1]*128),
        ("signs", [(-1)**i for i in range(33)], [1]*33),
        ("cancel", [1e8, 1, -1e8, 0.125], [1]*4),
        ("range", [1e15, 1e-15, -1e15], [1e-15, 1e15, 1e-15]),
    ]
    for n in (3, 4, 15, 16, 17, 31, 32, 33, 127, 128, 129, 512, 1024, 4096, 8192):
        base.append((f"random-{n}", [r.uniform(-1,1) for _ in range(n)],
                     [r.uniform(-1,1) for _ in range(n)]))
    return [(name, [F32(v) for v in x], [F32(v) for v in y]) for name,x,y in base]


def reference(x, y):
    return math.fsum(a*b for a,b in zip(x,y))


def criterion(x, y, got):
    # gamma_k <= k*u/(1-k*u); generous bound for up to n rounded FP32
    # fused/non-fused and different reduction trees, plus absolute floor.
    # This is fixed before inspecting optimized results.
    ref = reference(x,y)
    u = 2**-24
    n = len(x)
    gamma = (2*n*u)/(1-2*n*u) if 2*n*u < 1 else float("inf")
    bound = max(2e-6, 4*gamma*math.fsum(abs(a*b) for a,b in zip(x,y)))
    return abs(got-ref) <= bound, abs(got-ref), abs(got-ref)/abs(ref) if ref else None, bound


def forth_result(x, y, word="dot-f32", offset=0):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)/"data.bin"
        p.write_bytes(b"\0"*offset + struct.pack("<"+ "f"*len(x), *x) +
                      struct.pack("<"+"f"*len(y), *y))
        n = len(x)
        # read into allocated buffer; no Forth arithmetic in the test oracle.
        source="src/arm64/bind.fs" if word=="dot-forth-native" else "src/dot-product.fs"
        script = f'''include {ROOT}/{source}
create buf {8*n+offset+16} allot
s" {p}" r/o open-file throw value fd
buf {8*n+offset} fd read-file throw drop
fd close-file throw
buf {offset} + dup {4*n} + {n} {word} f. cr bye
'''
        env=dict(os.environ,FORTHBRAIN_LIBDIR=str(BUILD))
        proc = subprocess.run(["gforth","-e",script],text=True,capture_output=True,env=env)
        if proc.returncode: raise RuntimeError(proc.stderr)
        return float(proc.stdout.strip())


def load_candidates():
    scalar=ct.CDLL(str(BUILD/"libscalar.dylib"))
    neon=ct.CDLL(str(BUILD/"libneon.dylib"))
    forth=ct.CDLL(str(BUILD/"libforthneon.dylib"))
    out={}
    for name,lib,symbol,typ in [
        ("scalar-f32",scalar,"dot_scalar",ct.c_float),
        ("scalar-f64",scalar,"dot_scalar_f64",ct.c_double),
        ("c-neon",neon,"dot_neon",ct.c_float),
        ("forth-neon",forth,"dot_forth_neon",ct.c_float)]:
        fn=getattr(lib,symbol)
        fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t]
        fn.restype=typ
        out[name]=fn
    ggml_path=Path(os.environ.get("GGML_CPU_LIB",
        str(BUILD/"pinned-llama-build/bin/libggml-cpu.dylib")))
    if ggml_path.exists():
        ggml=ct.CDLL(str(ggml_path))
        fn=ggml.ggml_vec_dot_f32
        fn.argtypes=[ct.c_int,ct.POINTER(ct.c_float),ct.c_size_t,ct.c_void_p,
                     ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int]
        fn.restype=None
        def actual_ggml(x,y,n):
            v=ct.c_float()
            fn(n,ct.byref(v),0,x,0,y,0,1)
            return v.value
        out["ggml-cpu"]=actual_ggml
    return out


def run_checks():
    funcs=load_candidates()
    results=[]
    for name,x,y in cases():
        n=len(x)
        for offset in (0,4) if n else (0,):
            raw=ct.create_string_buffer(8*n+offset+16)
            addr=ct.addressof(raw)+offset
            ct.memmove(addr,struct.pack("<"+"f"*n,*x),4*n)
            ct.memmove(addr+4*n,struct.pack("<"+"f"*n,*y),4*n)
            values={k:fn(addr,addr+4*n,n) for k,fn in funcs.items()}
            # Limit subprocess tests to representative fixtures; both Forth words.
            if n<=129:
                values.update({k:forth_result(x,y,k,offset)
                               for k in ("dot-f32","dot-f32-ptr","dot-forth-native")})
            for k,v in values.items():
                ok,err,rel,bound=criterion(x,y,v)
                results.append(dict(fixture=name,offset=offset,candidate=k,n=n,
                                    actual=v,reference=reference(x,y),absolute_error=err,
                                    relative_error=rel,bound=bound,pass_check=ok))
    return results


def special_checks():
    funcs=load_candidates()
    rows=[]
    tiny=2**-149
    fixtures=[("nan",[float("nan")],[1.0],"nan"),
              ("infinity",[float("inf")],[1.0],"positive-infinity"),
              ("indeterminate",[float("inf")],[0.0],"nan"),
              ("subnormal",[tiny],[1.0],"positive-subnormal"),
              ("overflow",[F32(3e38),F32(3e38)],[2.0,2.0],"mode-dependent")]
    for label,x,y,expected in fixtures:
        n=len(x)
        a=(ct.c_float*n)(*x)
        b=(ct.c_float*n)(*y)
        for name,fn in funcs.items():
            value=fn(ct.addressof(a),ct.addressof(b),n)
            want="finite" if label=="overflow" and name=="scalar-f64" else (
                "positive-infinity" if label=="overflow" else expected)
            ok={"nan":math.isnan(value),"positive-infinity":value==float("inf"),
                "positive-subnormal":0<value<2**-126,
                "finite":math.isfinite(value)}[want]
            rows.append(dict(category="special",fixture=label,candidate=name,
                             actual=str(value),expected=want,pass_check=ok))
        for name in ("dot-f32","dot-f32-ptr","dot-forth-native"):
            value=forth_result(x,y,name)
            want=("finite" if label=="overflow" and name!="dot-forth-native"
                  else "positive-infinity" if label=="overflow" else expected)
            ok={"nan":math.isnan(value),"positive-infinity":value==float("inf"),
                "positive-subnormal":0<value<2**-126,
                "finite":math.isfinite(value)}[want]
            rows.append(dict(category="special",fixture=label,candidate=name,
                             actual=str(value),expected=want,pass_check=ok))
    return rows


class DotTest(unittest.TestCase):
    def test_all(self):
        rows=run_checks()+special_checks()
        BUILD.mkdir(exist_ok=True)
        out_dir = (ROOT/"experiments/001-dot-product") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES")=="1" else (BUILD/"test-reports/001-dot-product")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir/"correctness-results.json").write_text(
            json.dumps(dict(seed=SEED,rows=rows),indent=2)+"\n")
        failures=[r for r in rows if not r["pass_check"]]
        self.assertFalse(failures, failures[:10])


if __name__=="__main__":
    unittest.main()
