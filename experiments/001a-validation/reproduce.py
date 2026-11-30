"""Re-run Experiment 001 measurement code without writing into its archive."""
import csv
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location("fb_run",ROOT/"bench/run.py")
run=importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
SIZES=run.SIZES

def cmd(*args):
    p=subprocess.run(args,text=True,capture_output=True)
    return p.stdout.strip() if p.returncode==0 else f"exit {p.returncode}: {p.stderr.strip()}"

def snapshot():
    lines=cmd("ps","-axo","pid,ppid,pcpu,rss,comm").splitlines()
    active=[line for line in lines[1:] if any(k in line.lower() for k in
            ("llama-server","ollama","vllm","mlx_lm","lm studio","lmstudio"))]
    if active:
        raise RuntimeError("active inference detected: "+repr(active))
    top=sorted(lines[1:],key=lambda s:float(s.split()[2]) if len(s.split())>=3 else 0,
               reverse=True)[:16]
    return dict(timestamp=cmd("date","-Iseconds"),power=cmd("pmset","-g","batt"),
                therm=cmd("pmset","-g","therm"),memory=cmd("memory_pressure"),
                active_inference=active,top_cpu_processes=top,
                luallm_mcp=[line for line in lines if "mcp_server.py" in line],
                note="No precise core affinity, frequency, cache state, or thermal telemetry established")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pinned-only",action="store_true")
    args=parser.parse_args()
    if args.pinned_only:
        binary=ROOT/"build/pinned-llama-build/bin/libggml-cpu.dylib"
        if run.GGML.resolve()!=binary.resolve():
            raise RuntimeError(f"Set GGML_CPU_LIB={binary} before pinned run")
        before=snapshot()
        rows=run.native(15,15,SIZES)
        run.OUT=HERE
        run.save("pinned-raw-results.csv",rows)
        run.save("pinned-summary-results.csv",run.summarize(rows))
        (HERE/"pinned-environment.json").write_text(json.dumps(dict(
            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            source_revision="fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
            before=before,after=snapshot(),samples=15,min_ms=15,
            note="Pinned GGML CPU only differs; other candidates repeated for contemporaneous comparison"),indent=2)+"\n")
        sys.exit(0)
    revision=cmd("git","rev-parse","HEAD")
    state=cmd("git","status","--short")
    old=ROOT/"experiments/001-dot-product"
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
            for f in old.iterdir() if f.is_file()}
    before=snapshot()
    (HERE/"environment.json").write_text(json.dumps(dict(baseline_revision=revision,
        working_tree_before=state,original_archive_sha256=hashes,
        before=before,benchmark=dict(samples=15,min_ms=15,sizes=SIZES,
        native_conditions=["warm","rotating"],interface_condition="warm",
        original_implementation="bench/run.py",python=sys.version)),indent=2)+"\n")
    # Same code, input seeds, calibration, interleaving, samples; no output to 001.
    rows=run.native(15,15,SIZES)
    rows+=run.forth(15,SIZES,native_interface_only=True)
    run.OUT=HERE
    run.save("raw-results.csv",rows)
    run.save("summary-results.csv",run.summarize(rows))
    env=json.loads((HERE/"environment.json").read_text())
    env["after"]=snapshot()
    env["working_tree_after"]=cmd("git","status","--short")
    env["original_archive_unchanged"]=all(
        hashlib.sha256((old/name).read_bytes()).hexdigest()==digest
        for name,digest in hashes.items())
    (HERE/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
