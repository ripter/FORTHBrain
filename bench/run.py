"""Batched native timing; separate Forth-interface timing; stdlib + numpy data generation."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import random
import statistics as st
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.output_paths import resolve_output_dir
OUT=resolve_output_dir("001-dot-product")
SIZES=[32,128,512,1024,2048,4096,8192,16384,65536,1048576,16777216]
SEED=0xF047B
GGML=Path(os.environ.get("GGML_CPU_LIB",str(ROOT/"build/pinned-llama-build/bin/libggml-cpu.dylib")))
NAMES=["scalar-f32","scalar-f64","c-neon","forth-neon","ggml-cpu"]

def pointers(arr,n,buffers):
    return (ct.c_void_p*buffers)(*(arr.ctypes.data+4*n*i for i in range(buffers)))

def native(samples, min_ms, sizes):
    libs={"scalar-f32":("libscalar.dylib","dot_scalar",0),
          "scalar-f64":("libscalar.dylib","dot_scalar_f64",1),
          "c-neon":("libneon.dylib","dot_neon",0),
          "forth-neon":("libforthneon.dylib","dot_forth_neon",0)}
    # Keep libraries alive through the whole benchmark.
    handles=[ct.CDLL(str(ROOT/"build"/v[0])) for v in libs.values()]
    funcs={k:(getattr(handles[i],v[1]),v[2]) for i,(k,v) in enumerate(libs.items())}
    if GGML.exists():
        handles.append(ct.CDLL(str(GGML)))
        funcs["ggml-cpu"]=(handles[-1].ggml_vec_dot_f32,2)
    timer=ct.CDLL(str(ROOT/"build/libtimer.dylib"))
    timer.timed_batch.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_void_p),
       ct.POINTER(ct.c_void_p),ct.c_size_t,ct.c_size_t,ct.c_size_t]
    timer.timed_batch.restype=ct.c_double
    timer.observed_result.restype=ct.c_double
    raw=[]
    for n in sizes:
        for condition in ("warm","rotating"):
            # 64 MiB logical input working set for rotating n>=4096;
            # smaller rotating sets are *not* claimed cache-displaced.
            buffers=1 if condition=="warm" else max(2,min(8192,(64*1024*1024)//(8*n)))
            total=n*buffers
            rng=np.random.default_rng(SEED+n+buffers)
            x=rng.uniform(-1,1,total).astype(np.float32)
            y=rng.uniform(-1,1,total).astype(np.float32)
            digest=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
            xp,yp=pointers(x,n,buffers),pointers(y,n,buffers)
            print(f"native n={n} {condition} buffers={buffers} bytes={8*total}",flush=True)
            iters={}
            for name,(fn,kind) in funcs.items():
                t=timer.timed_batch(fn,kind,xp,yp,n,buffers,3)
                iters[name]=min(2000000,max(1,int(min_ms*1e6/max(t,1))))
                timer.timed_batch(fn,kind,xp,yp,n,buffers,min(iters[name],100))
            for s in range(samples):
                order=list(funcs)
                random.Random(SEED+n+s).shuffle(order)
                for name in order:
                    fn,kind=funcs[name]
                    ns=timer.timed_batch(fn,kind,xp,yp,n,buffers,iters[name])
                    raw.append(dict(candidate=name,mode="fp64" if kind==1 else "fp32",
                        condition=condition,n=n,buffers=buffers,working_set_bytes=8*total,
                        sha256=digest,sample=s,iterations=iters[name],ns_per_dot=ns,
                        observed=timer.observed_result(),timer="mach_absolute_time/batch"))
    return raw

def forth(samples,sizes,native_interface_only=False):
    raw=[]
    for n in sizes:
        rng=np.random.default_rng(SEED+n+1)
        x=rng.uniform(-1,1,n).astype(np.float32)
        y=rng.uniform(-1,1,n).astype(np.float32)
        digest=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"data.bin"
            path.write_bytes(x.tobytes()+y.tobytes())
            for engine in ("gforth","gforth-fast","gforth-itc"):
                for word in (("dot-f32","dot-f32-ptr","dot-forth-native")
                             if engine != "gforth-itc" else ("dot-f32","dot-f32-ptr")):
                    if native_interface_only and word!="dot-forth-native": continue
                    if native_interface_only and engine=="gforth-itc": continue
                    # Gforth utime is microsecond resolution. Each sample has
                    # ~20ms duration; observe results via a FP64 batch sum.
                    source="src/arm64/bind.fs" if word=="dot-forth-native" else "src/dot-product.fs"
                    script=f'''include {ROOT}/{source}
{8*n} allocate throw value buf
s" {path}" r/o open-file throw value fd
buf {8*n} fd read-file throw drop fd close-file throw
: one ( -- ) ( F: r -- r' ) buf buf {4*n} + {n} {word} f+ ;
: sample ( iters -- ) 0e utime drop swap 0 ?do one loop
  utime drop swap - f. . cr ;
'''
                    # f. prints accumulation then elapsed integer; parsable.
                    # calibration in a separate invocation
                    calibration=max(1,min(100,65536*100//n))
                    script+=f"{calibration} sample bye\n"
                    env=dict(os.environ,FORTHBRAIN_LIBDIR=str(ROOT/"build"))
                    p=subprocess.run([engine,"-e",script],capture_output=True,text=True,env=env)
                    if p.returncode: raise RuntimeError(p.stderr)
                    elapsed=int(p.stdout.strip().split()[-1])
                    iters=min(1000000,max(1,int(20000*calibration/max(elapsed,1))))
                    script=script.rsplit(f"{calibration} sample bye",1)[0]+f"{iters} sample\n"*samples+"bye\n"
                    p=subprocess.run([engine,"-e",script],capture_output=True,text=True,env=env)
                    if p.returncode: raise RuntimeError(p.stderr)
                    lines=p.stdout.strip().splitlines()
                    for s,line in enumerate(lines):
                        parts=line.split()
                        us=int(parts[-1])
                        raw.append(dict(candidate=f"{engine}/{word}",
                            mode="fp32" if word=="dot-forth-native" else "fp64",
                            condition="warm",n=n,buffers=1,working_set_bytes=8*n,
                            sha256=digest,sample=s,iterations=iters,ns_per_dot=1000*us/iters,
                            observed=parts[0],timer="Gforth utime/batch"))
                    print(f"forth n={n} {engine}/{word} iters={iters}",flush=True)
    return raw

def summarize(raw):
    groups={}
    for r in raw:
        groups.setdefault((r["candidate"],r["condition"],r["n"]),[]).append(r)
    output=[]
    for (name,cond,n),rows in groups.items():
        n=int(n)
        values=sorted(float(r["ns_per_dot"]) for r in rows)
        med=st.median(values)
        q=st.quantiles(values,n=4,method="inclusive") if len(values)>1 else [med]*3
        output.append(dict(candidate=name,mode=rows[0]["mode"],condition=cond,n=n,
            working_set_bytes=rows[0]["working_set_bytes"],buffers=rows[0]["buffers"],
            samples=len(rows),iterations=rows[0]["iterations"],median_ns=med,
            min_ns=values[0],max_ns=values[-1],iqr_ns=q[2]-q[0],
            ns_per_element=med/n,gflops=2*n/med,logical_gbs=8*n/med))
    lookup={(r["candidate"],r["condition"],r["n"]):r["median_ns"] for r in output}
    for r in output:
        for other,key in (("scalar-f32","relative_scalar_f32"),("c-neon","relative_optimized_c"),
                          ("ggml-cpu","relative_ggml")):
            base=lookup.get((other,r["condition"],r["n"]))
            r[key]=base/r["median_ns"] if base and r["mode"]=="fp32" and r["candidate"] in NAMES else ""
    return output

def save(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--samples",type=int,default=15)
    p.add_argument("--min-ms",type=float,default=20)
    p.add_argument("--forth",action="store_true")
    p.add_argument("--native",action="store_true")
    p.add_argument("--native-interface-only",action="store_true")
    p.add_argument("--sizes",type=int,nargs="*",default=SIZES)
    args=p.parse_args()
    rows=[]
    if (OUT/"raw-results.csv").exists():
        with (OUT/"raw-results.csv").open() as f: rows=list(csv.DictReader(f))
    if args.native or not (args.forth or args.native_interface_only):
        rows+=native(args.samples,args.min_ms,args.sizes)
    if args.forth or args.native_interface_only:
        rows+=forth(args.samples,args.sizes,args.native_interface_only)
    save("raw-results.csv",rows)
    save("summary-results.csv",summarize(rows))
