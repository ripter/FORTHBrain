"""Validate exact Experiment 001 benchmark buffers, separately from timing.

Produces compressed per-buffer results. No candidate controls generation or
the reference. The supplemental cap is fixed before running this program.
"""
import argparse
import csv
import ctypes as ct
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tests"))
from test_dot import load_candidates, SEED

SIZES = [32,128,512,1024,2048,4096,8192,16384,65536,1048576,16777216]
FORTH_WORDS = [("gforth","dot-f32","fp64"),
               ("gforth","dot-f32-ptr","fp64"),
               ("gforth","dot-forth-native","fp32"),
               ("gforth-fast","dot-f32","fp64"),
               ("gforth-fast","dot-f32-ptr","fp64"),
               ("gforth-fast","dot-forth-native","fp32"),
               ("gforth-itc","dot-f32","fp64"),
               ("gforth-itc","dot-f32-ptr","fp64")]


def forth_batch(x, y, n, buffers, engine, word, path):
    source = "src/arm64/bind.fs" if word=="dot-forth-native" else "src/dot-product.fs"
    script = f'''include {ROOT}/{source}
{8*n*buffers} allocate throw value buf
s" {path}" r/o open-file throw value fd
buf {8*n*buffers} fd read-file throw {8*n*buffers} <> abort" short read"
fd close-file throw
: run-all ( -- )
  {buffers} 0 ?do
    buf i {4*n} * + buf {4*n*buffers} + i {4*n} * + {n} {word}
    f. cr
  loop ;
run-all bye
'''
    env=dict(os.environ,FORTHBRAIN_LIBDIR=str(ROOT/"build"))
    p=subprocess.run([engine,"-e",script],capture_output=True,text=True,env=env)
    if p.returncode:
        raise RuntimeError(f"{engine}/{word} n={n}: {p.stderr[-1500:]}")
    result=[float(line) for line in p.stdout.splitlines()]
    if len(result)!=buffers:
        raise RuntimeError(f"{engine}/{word} n={n}: expected {buffers}, got {len(result)}")
    return result


def limits(n, scale):
    u=2**-24
    k=2*n
    original=max(2e-6,4*(k*u/(1-k*u))*scale) if k*u<1 else None
    # Supplemental *stricter* accuracy ceiling, fixed before measurements;
    # 1e-5 sum|xy| bounds a per-term backward perturbation of 1e-5.
    # At n=2^24 original gamma_(2n) is undefined; the finite ceiling alone
    # defines acceptance. It is applied to every candidate and input pair.
    supplemental=max(2e-6,1e-5*scale)
    return original, min(original,supplemental) if original is not None else supplemental


def one(n, condition, funcs, writer, include_forth=True):
    buffers=1 if condition=="warm" else max(2,min(8192,(64*1024*1024)//(8*n)))
    total=n*buffers
    rng=np.random.default_rng(SEED+n+buffers)
    x=rng.uniform(-1,1,total).astype(np.float32)
    y=rng.uniform(-1,1,total).astype(np.float32)
    digest=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
    # Confirm against original raw archive, not just a copy of its formula.
    with (ROOT/"experiments/001-dot-product/raw-results.csv").open() as f:
        archived=next((row for row in csv.DictReader(f)
                       if int(row["n"])==n and row["condition"]==condition
                       and row["candidate"]=="forth-neon"),None)
    if not archived or archived["sha256"]!=digest:
        raise RuntimeError(f"archived checksum mismatch: {n} {condition}")

    # File layout for Forth: x[all buffers], y[all buffers].
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"buffers.bin"
        with path.open("wb") as f:
            f.write(x.tobytes());f.write(y.tobytes())
        forth={}
        for engine,word,mode in FORTH_WORDS if include_forth else ():
            print(f"  {engine}/{word}",flush=True)
            forth[f"{engine}/{word}"]=(mode,forth_batch(x,y,n,buffers,engine,word,path))

    # Compute reference from *binary32 stored values* in binary64 products.
    # math.fsum is used for both signed and absolute products, not NumPy dot.
    # Work one pair at a time to avoid materializing double-sized giant arrays.
    for j in range(buffers):
        xa=x[j*n:(j+1)*n]; ya=y[j*n:(j+1)*n]
        ref=math.fsum(float(a)*float(b) for a,b in zip(xa,ya))
        scale=math.fsum(abs(float(a)*float(b)) for a,b in zip(xa,ya))
        original,bound=limits(n,scale)
        addrx=xa.ctypes.data; addry=ya.ctypes.data
        vals={k:("fp64" if k=="scalar-f64" else "fp32",f(addrx,addry,n))
              for k,f in funcs.items()}
        vals.update({k:(mode,outputs[j]) for k,(mode,outputs) in forth.items()})
        for name,(mode,value) in vals.items():
            err=abs(value-ref)
            writer.writerow([n,condition,buffers,j,digest,name,mode,
                             repr(ref),repr(scale),repr(value),repr(err),
                             repr(err/abs(ref)) if ref else "",
                             repr(err/scale) if scale else "",
                             repr(original) if original is not None else "",
                             repr(bound),err<=bound])
        if j%2048==0 and j:
            print(f"  referenced {j}/{buffers}",flush=True)
    return dict(n=n,condition=condition,buffers=buffers,sha256=digest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sizes",type=int,nargs="*",default=SIZES)
    p.add_argument("--conditions",nargs="*",default=["warm","rotating"])
    p.add_argument("--stem",default="")
    p.add_argument("--ggml-only",action="store_true")
    args=p.parse_args()
    fields=["n","condition","buffers","buffer_index","sha256","candidate","mode",
            "reference","sum_abs_products","actual","absolute_error","relative_error",
            "scale_normalized_error","original_bound","effective_bound","pass_check"]
    funcs=load_candidates()
    if args.ggml_only: funcs={"ggml-cpu":funcs["ggml-cpu"]}
    records=[]
    with gzip.open(OUT/(args.stem+"benchmark-buffer-correctness.csv.gz"),"wt",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields)
        for n in args.sizes:
            for cond in args.conditions:
                print(f"n={n} {cond}",flush=True)
                records.append(one(n,cond,funcs,w,not args.ggml_only))
    (OUT/(args.stem+"input-checksums.json")).write_text(json.dumps(records,indent=2)+"\n")
