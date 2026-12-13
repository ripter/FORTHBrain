#!/usr/bin/env python3
"""009I.6.R — assemble the JSON deliverables from the raw logs.

Usage: python3 build/tmp/009i6r/scripts/make_json.py   (repository root)
Writes into experiments/009i6r-cpu-optimization-closure/.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = next((c for c in Path(__file__).resolve().parents if (c / "forthbrain.fs").exists()), Path.cwd())
TMP = ROOT / "build/tmp/009i6r"
LOGS = TMP / "logs"
OUT = ROOT / "experiments/009i6r-cpu-optimization-closure"
START = "b986f5661a6c65921f27caec1127ef951031f41b"
PREV = "ebe086460fedbf6401bc7d0d5b8c637214652c99"
R002 = "/Users/<user>/dev/.worktrees/FORTHBrain/r002"
R002_HEAD = "0fc033800f7dcf74cbbf6a8e943dd3211779e384"
MODEL = "MiniMax-M4 (openrouter/minimax/minimax-m4); no Claude/Anthropic model or subagent"


def sh(cmd: list[str], cwd: Path = ROOT) -> str:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True).stdout


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name: str) -> str:
    p = LOGS / name
    return p.read_text(errors="replace") if p.exists() else ""


def parse_logit_cases(text: str, prefix: str = "LOGIT_CHECK", tag_prefix: str = "LOGIT_TAG") -> list[dict]:
    cases = []
    cur: dict = {}
    for ln in text.splitlines():
        if ln.startswith(tag_prefix):
            cur = {
                k: v
                for k, v in (tok.split("=", 1) for tok in ln.split()[1:] if "=" in tok)
                if k in ("cfg", "nw")
            }
        m = re.search(prefix + r"\s+case=(\S+)\s+bytes_differ=(\d+)", ln)
        if m:
            c = {"case": m.group(1), "bytes_differ": int(m.group(2))}
            c.update(cur)
            cases.append(c)
    return cases


def parse_dispatch(text: str, key: str) -> dict | None:
    m = re.search(key + r"((?:\s+[a-z_]+=\d+)+)", text)
    if not m:
        return None
    return {k: int(v) for k, v in re.findall(r"([a-z_]+)=(\d+)", m.group(1))}


def production_dispatch() -> dict:
    mv = read("model-validation-08b.log")
    es = read("elem-state-08b.log")
    sm = read("smollm2-validation.log")
    q27 = read("qwen27b-qualification-009i6r.log")
    ec = read("elem-contract-main.log")
    srv = TMP / "data/server-bench-raw.json"
    doc: dict = {
        "assignment": "009I.6.R",
        "starting_commit": START,
        "model_used": MODEL,
        "environment": {
            "gforth": "1.0.2 (/Users/<user>/local/gforth-1.0.2/bin/gforth-fast)",
            "FORTHBRAIN_LIBDIR": "build",
            "XDG_CACHE_HOME": "build/tmp/009i6r/gforth-cache",
            "OPENBLAS_NUM_THREADS": "1",
            "TERM": "xterm-256color",
        },
        "binding_identity": {
            "source": "tests/elem-contract-009i6.fs (check-contract-reg)",
            "result": "PASS" if "ELEM_CONTRACT_009I6_PASS" in ec else "MISSING",
            "checks": [
                "incumbent rmsnorm default after forthbrain-use-native",
                "native rmsnorm/silu/sigmoid/vecadd bound after forthbrain-elem-on (single worker)",
                "pool-silu-mul / pool-sigmoid-mul bound with 4 workers",
                "portable words restored by forthbrain-elem-off",
            ],
        },
        "qwen35_08b": {
            "model": "/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
            "vocab_size": 248320,
            "logit_bytes": 993280,
            "workload": "p16 (16 tokens) + 2 decode steps, nw=8, B=8",
            "production_dispatch_counts": parse_dispatch(mv, "DISPATCH_COUNTS"),
            "archived_counts_match": parse_dispatch(mv, "DISPATCH_COUNTS")
            == {"rmsnorm": 6734, "silu_mul": 378, "sigmoid_mul": 102, "vec_add": 144},
            "complete_logit_cases": len(parse_logit_cases(mv)),
            "zero_diff_cases": sum(1 for c in parse_logit_cases(mv) if c["bytes_differ"] == 0),
            "max_bytes_differ": max((c["bytes_differ"] for c in parse_logit_cases(mv)), default=None),
            "cases": parse_logit_cases(mv),
            "durable_state_test": {
                "result": "PASS" if "ELEM_STATE_009I6_PASS" in es else "MISSING",
                "production_dispatch_counts": parse_dispatch(es, "ELEM_DISPATCH"),
            },
            "raw_logs": ["logs/model-validation-08b.log", "logs/elem-state-08b.log"],
        },
        "smollm2_135m": {
            "model": "build/models/SmolLM2-135M-Instruct-Q4_0.gguf",
            "production_dispatch_counts": parse_dispatch(sm, "SMOLLM2_DISPATCH_COUNTS"),
            "complete_logit_cases": len(parse_logit_cases(sm)),
            "zero_diff_cases": sum(1 for c in parse_logit_cases(sm) if c["bytes_differ"] == 0),
            "cases": parse_logit_cases(sm),
            "raw_log": "logs/smollm2-validation.log",
        },
    }
    if q27:
        cases = parse_logit_cases(q27, "Q27B_LOGIT")
        q27b = read("qwen27b-qualification-reps5-009i6r.log")
        cases_b = parse_logit_cases(q27b, "Q27B_LOGIT")
        doc["qwen38_27b"] = {
            "model": "/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf",
            "status": "MEASURED (bounded real-model run; see qwen27b-qualification.md)",
            "workload": "W3 (55 prompt tokens) + 1 sampled token (no decode forward), nw=10, B=8, cap=4096",
            "production_dispatch_counts": parse_dispatch(q27, "Q27B_DISPATCH_COUNTS"),
            "complete_logit_cases": len(cases),
            "zero_diff_cases": sum(1 for c in cases if c["bytes_differ"] == 0),
            "max_bytes_differ": max((c["bytes_differ"] for c in cases), default=None),
            "cases": cases,
            "raw_log": "logs/qwen27b-qualification-009i6r.log",
            "second_run": {
                "complete_logit_cases": len(cases_b),
                "zero_diff_cases": sum(1 for c in cases_b if c["bytes_differ"] == 0),
                "production_dispatch_counts": parse_dispatch(q27b, "Q27B_DISPATCH_COUNTS"),
                "raw_log": "logs/qwen27b-qualification-reps5-009i6r.log",
            },
        }
    else:
        doc["qwen38_27b"] = {"status": "NOT RUN (see qwen27b-qualification.md)"}
    if srv.exists():
        d = json.loads(srv.read_text())
        doc["server_selection"] = [
            {
                "config": c["config"],
                "args": c["args"],
                "health_elem": c["health"]["model"].get("elem"),
                "health_gemm": c["health"]["model"].get("gemm"),
                "health_execution": c["health"]["model"].get("execution"),
                "turn1_text": c["turn1_text"],
                "turn2_text": c["turn2_text"],
            }
            for c in d["configs"]
        ]
        doc["server_outputs_identical"] = (
            d["configs"][0]["turn1_text"] == d["configs"][1]["turn1_text"] == d["configs"][2]["turn1_text"]
            and d["configs"][0]["turn2_text"] == d["configs"][1]["turn2_text"] == d["configs"][2]["turn2_text"]
        )
    doc["cli_selection"] = "tests.test_009i6_native_elementwise.test_05_cli_elem_selection_and_domain_guards (focused regression)"
    return doc


def persistent_state() -> dict:
    mv = read("model-validation-08b.log")
    sm = read("smollm2-validation.log")
    q27 = read("qwen27b-qualification-009i6r.log")
    state_names = ("incr", "cont", "edited", "sw.", "custom.op", "dyn", "portable")
    mv_cases = [c for c in parse_logit_cases(mv) if any(k in c["case"] for k in state_names)]
    sm_cases = [c for c in parse_logit_cases(sm) if any(k in c["case"] for k in state_names)]
    doc: dict = {
        "assignment": "009I.6.R",
        "starting_commit": START,
        "model_used": MODEL,
        "signature_extensions_reviewed": {
            "q35_sig_cells": "10 -> 11 (action-of op-vec-add)",
            "q35r_sig_cells": "15 -> 16",
            "q35m_sig_pairs": "34 -> 35",
            "kv_sig_cells": "13 -> 14",
        },
        "qwen35_08b": {
            "state_cases": mv_cases,
            "zero_diff_cases": sum(1 for c in mv_cases if c["bytes_differ"] == 0),
            "internal_assertions": (
                "The probe asserts, and exits non-zero on failure: reused=8/new=8 with full_replay=false "
                "(r002+elem and strict+r002+elem), committed continuation step, edited-history full replay, "
                "incumbent<->elem-native signature and cache invalidation with replay reason state-invalidated, "
                "rejection of an unqualified custom op-matmul-f16 with ARCH-BATCH-FB-CUSTOM-OP sequential fallback, "
                "dynamic-context dirty slots (15 and 250) with exact reset byte counts and intact tails, and "
                "portable fallback parity. The run exited 0 with 009I6_MODEL_VALIDATION_PASS."
            ),
            "raw_log": "logs/model-validation-08b.log",
        },
        "smollm2_135m": {
            "state_cases": sm_cases,
            "zero_diff_cases": sum(1 for c in sm_cases if c["bytes_differ"] == 0),
            "internal_assertions": "elem-on/elem-off invalidate the KV signature and cache; incremental reuse (reused=8) and portable fallback asserted by the probe (exit 0).",
            "raw_log": "logs/smollm2-validation.log",
        },
    }
    if q27:
        cases = parse_logit_cases(q27, "Q27B_LOGIT")
        st = [c for c in cases if any(k in c["case"] for k in ("incr", "cont", "edited", "sw.", "dyn"))]
        m = re.search(r"Q27B_DYN dirty_w3=(\d+)\s+reset_bytes_w3=(\d+)\s+dirty_card=(\d+)\s+reset_bytes_card=(\d+)\s+slot_bytes=(\d+)", q27)
        doc["qwen38_27b"] = {
            "status": "MEASURED (bounded real-model run)",
            "state_cases": st,
            "zero_diff_cases": sum(1 for c in st if c["bytes_differ"] == 0),
            "dynamic_context": (
                {
                    "dirty_w3": int(m.group(1)),
                    "reset_bytes_w3": int(m.group(2)),
                    "dirty_card": int(m.group(3)),
                    "reset_bytes_card": int(m.group(4)),
                    "slot_bytes": int(m.group(5)),
                }
                if m
                else None
            ),
            "internal_assertions": (
                "Asserted by the probe (exit 0): incremental reuse reused=32 with full_replay=false; edited history "
                "forces replay; committed continuation step; incumbent->elem-native invalidates signature and cache "
                "and forces replay; elem-native->incumbent invalidates; unqualified custom op-matmul-f16 rejected; "
                "dirty-slot reset bytes proportional to dirty slots with intact tails."
            ),
            "not_verified_on_27b": "portable fallback (fb-use-portable) was not run on the 27B because portable 27B prefill is impractical; it is verified on 0.8B and SmolLM2.",
            "raw_log": "logs/qwen27b-qualification-009i6r.log",
        }
    else:
        doc["qwen38_27b"] = {"status": "NOT RUN"}
    return doc


def parse_llama(text: str) -> dict:
    out: dict = {"w3_batch": [], "w3_seq": []}
    for ln in text.splitlines():
        if ln.startswith("LLAMA_LOAD "):
            out["load"] = {k: int(v) for k, v in (t.split("=", 1) for t in ln.split()[1:] if "=" in t and v_is_int(t))}
        elif ln.startswith("LLAMA_GEN work=W3 "):
            rec = dict(t.split("=", 1) for t in ln.split()[1:] if "=" in t)
            key = "w3_batch" if rec.get("mode") == "batch_prefill" else "w3_seq"
            out[key].append({
                "rep": int(rec["rep"]),
                "prompt_tokens": int(rec["prompt"]),
                "generated_tokens": int(rec["gen"]),
                "forward_calls": int(rec["fwd_calls"]),
                "prefill_us": int(rec["prefill_us"]),
                "decode_fwd_us": int(rec["decode_fwd_us"]),
                "sample_us": int(rec["sample_us"]),
                "ids": rec["ids"],
            })
        elif ln.startswith("LLAMA_RSS "):
            out["max_rss_bytes"] = int(ln.split("max_rss_bytes=")[1])
    for key in ("w3_batch", "w3_seq"):
        rows = out[key]
        if rows:
            pf = sorted(r["prefill_us"] for r in rows)
            dc = sorted(r["decode_fwd_us"] for r in rows)
            med_pf = (pf[len(pf) // 2] if len(pf) % 2 else (pf[len(pf) // 2 - 1] + pf[len(pf) // 2]) / 2)
            med_dc = (dc[len(dc) // 2] if len(dc) % 2 else (dc[len(dc) // 2 - 1] + dc[len(dc) // 2]) / 2)
            out[key + "_summary"] = {
                "n": len(rows),
                "median_prefill_us": med_pf,
                "prefill_tok_per_s": round(rows[0]["prompt_tokens"] / (med_pf / 1e6), 2),
                "median_decode_fwd_us": med_dc,
                "decode_tok_per_s": round(rows[0]["forward_calls"] / (med_dc / 1e6), 3),
            }
    return out


def v_is_int(tok: str) -> bool:
    try:
        int(tok.split("=", 1)[1])
        return True
    except ValueError:
        return False


def performance() -> dict:
    doc: dict = {
        "assignment": "009I.6.R",
        "starting_commit": START,
        "model_used": MODEL,
        "host": {
            "model": "Mac15,9 (MacBook Pro, Apple M3 Max, 16 cores: 12 P + 4 E, 128 GiB)",
            "os": sh(["sw_vers"]).replace("\n", "; "),
            "owner_service": "llama-server PID 2062 (Qwen4-35B-A3B-UD-Q8_K_XL, -ngl 999, port 8080) resident and idle throughout; never terminated",
            "snapshots": "logs/host-state-*.txt",
        },
        "model_digests": {
            "Qwen3.8-27B-UD-Q8_K_XL.gguf": "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
            "Qwen3.5-0.8B-UD-Q8_K_XL.gguf": "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805",
            "source": "logs/qwen27b-model-sha256.txt (recomputed in this review; identical to README and 009I.4A records)",
        },
        "archived_reference_values_ms": {
            "card_184": {"incumbent": 1029.1, "elem_native": 700.5, "r002_elem_native": 662.5},
            "long_328": {"incumbent": 1894.1, "elem_native": 1324.9, "r002_elem_native": 1266.9},
            "server_turn1": {"incumbent": 985.2, "elem_native": 664.3, "r002_elem_native": 630.0},
        },
    }
    for name, key in (
        ("small-model-bench-009i6r.json", "qwen35_08b_complete_model"),
        ("server-bench-009i6r.json", "qwen35_08b_server"),
        ("qwen27b-qualification-009i6r.json", "qwen38_27b_complete_model_run_a_n3"),
        ("qwen27b-qualification-reps5-009i6r.json", "qwen38_27b_complete_model_run_b_n5"),
    ):
        p = TMP / "data" / name
        if p.exists():
            doc[key] = json.loads(p.read_text())
    for name, key in (
        ("llama-pinned-repack1-009i6r.log", "llama_cpp_pinned_repack_on"),
        ("llama-pinned-repack0-009i6r.log", "llama_cpp_pinned_repack_off_mmap"),
    ):
        text = read(name)
        if text:
            doc[key] = parse_llama(text)
            doc[key]["raw_log"] = "logs/" + name
    seq = TMP / "data/bench-sequence-results.json"
    if seq.exists():
        doc["sequence"] = json.loads(seq.read_text())
    return doc


def focused() -> dict:
    text = read("focused-regression-009i6r.log")
    ran = re.search(r"Ran (\d+) tests in ([0-9.]+)s", text)
    ok = len(re.findall(r"\.\.\. ok$", text, flags=re.M))
    skipped = len(re.findall(r"\.\.\. skipped", text))
    failed = len(re.findall(r"\.\.\. (FAIL|ERROR)", text))
    suites = re.findall(r"^(test_\S+ \(tests\.[\w.]+\))", text, flags=re.M)
    return {
        "assignment": "009I.6.R",
        "command": "python3 -m unittest -v tests.test_009i6_native_elementwise tests.test_009i5c_batched_gemm "
        "tests.test_009i5b_acceptance tests.test_009i5a_acceptance tests.test_server_compat_010c1 "
        "tests.test_dynamic_context_010c2 tests.test_terminal_rendering_009i3a1",
        "discovered": int(ran.group(1)) if ran else None,
        "duration_seconds": float(ran.group(2)) if ran else None,
        "passed": ok,
        "failed_or_errored": failed,
        "skipped": skipped,
        "status": "PASS" if ran and failed == 0 and ok == int(ran.group(1)) else ("MISSING" if not ran else "CHECK"),
        "archived_reference": {"discovered": 39, "passed": 39, "failed": 0, "errored": 0, "skipped": 0, "duration_seconds": 660.337},
        "raw_log": "logs/focused-regression-009i6r.log",
        "note": "The complete 364-test broad regression was not re-run (archived 364/364, 2474.012 s).",
    }


def ls_tree(rev: str) -> dict[str, str]:
    out = sh(["git", "ls-tree", "-r", rev, "--", "experiments/"])
    files = {}
    for ln in out.splitlines():
        meta, path = ln.split("\t", 1)
        _mode, _typ, blob = meta.split()
        files[path] = blob
    return files


def archive_integrity() -> dict:
    prev = ls_tree(PREV)
    head = ls_tree(START)
    hist_prev = {p: b for p, b in prev.items() if not p.startswith("experiments/009i6-native-elementwise/")}
    hist_head = {p: b for p, b in head.items() if not p.startswith("experiments/009i6-native-elementwise/")}
    changed = sorted(p for p in hist_head if p in hist_prev and hist_head[p] != hist_prev[p])
    missing = sorted(p for p in hist_prev if p not in hist_head)
    added = sorted(p for p in hist_head if p not in hist_prev)
    removed = [p for p in missing if not p.startswith("experiments/009i6-native-elementwise/")]
    status = sh(["git", "status", "--porcelain"]).splitlines()
    tracked_mod = [ln for ln in status if not ln.startswith("??")]
    drafts = {}
    for name in ("tests/qwen27b-exec-009i2b.fs", "tests/qwen27b-generate-009i2b.fs"):
        p = ROOT / name
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", name], cwd=ROOT, capture_output=True).returncode == 0
        drafts[name] = {"sha256": sha256(p), "untracked": not tracked}
    r002_head = sh(["git", "rev-parse", "HEAD"], cwd=Path(R002)).strip()
    r002_status = sh(["git", "status", "--porcelain"], cwd=Path(R002)).strip()
    pids = sorted(p.name for p in (TMP / "pids").glob("*")) if (TMP / "pids").exists() else []
    return {
        "assignment": "009I.6.R",
        "starting_commit": START,
        "previous_independently_verified_commit": PREV,
        "model_used": MODEL,
        "historical_experiments_vs_previous_verified_commit": {
            "method": "git ls-tree blob ids (content hashes) for every tracked file under experiments/, excluding experiments/009i6-native-elementwise/",
            "files_at_previous_commit": len(hist_prev),
            "files_at_starting_commit": len(hist_head),
            "content_changed": changed,
            "removed": removed,
            "added_outside_009i6": added,
            "byte_identical": len(changed) == 0 and len(removed) == 0,
        },
        "working_tree": {
            "tracked_modifications": tracked_mod,
            "untracked": [ln[3:] for ln in status if ln.startswith("??")],
            "note": "Recorded immediately before the assignment commit. After that commit the only untracked paths are the two protected recovery drafts.",
        },
        "protected_recovery_drafts": drafts,
        "protected_draft_reference_sha256": {
            "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
            "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
        },
        "r002_worktree": {
            "path": R002,
            "expected_head": R002_HEAD,
            "actual_head": r002_head,
            "matches": r002_head == R002_HEAD,
            "status_clean": r002_status == "",
        },
        "owned_process_records_remaining": pids,
    }


def fresh_checkout() -> dict:
    head = (LOGS / "fresh-clone-head.txt").read_text().strip() if (LOGS / "fresh-clone-head.txt").exists() else None
    build = read("fresh-clone-build.log")
    rcs: list[tuple[str, str]] = []
    cur = ""
    for ln in build.splitlines():
        if ln.startswith("== "):
            cur = ln[3:].strip()
        elif ln.startswith("rc=") and cur:
            rcs.append((cur, ln[3:].strip()))
            cur = ""

    def tail(name: str, n: int = 3) -> str:
        lines = [ln for ln in read(name).splitlines() if "dlopen(" not in ln and "ld: warning" not in ln]
        return "\n".join(lines[-n:])

    return {
        "assignment": "009I.6.R",
        "clone_head": head,
        "model_used": MODEL,
        "build_scripts": [{"script": s, "rc": int(r)} for s, r in rcs],
        "bench_build_sh_completed": (TMP / "fresh-clone/build/libforthneon.dylib").exists(),
        "results": {
            "portable_cli_no_build": {"log": "logs/fresh-clone-cli-portable.log", "ok": "Hello" in read("fresh-clone-cli-portable.log")},
            "cli_auto_no_build_cold_cache": {"log": "logs/fresh-clone-cli-auto-coldcache.log", "ok": "model loaded" in read("fresh-clone-cli-auto-coldcache.log"), "tail": tail("fresh-clone-cli-auto-coldcache.log", 2)},
            "server_portable_no_build_cold_cache": {"log": "logs/fresh-clone-server-portable-coldcache.log", "ok": "listening:" in read("fresh-clone-server-portable-coldcache.log"), "tail": tail("fresh-clone-server-portable-coldcache.log", 2)},
            "native_cli_complete_build": {"log": "logs/fresh-clone-cli-native.log", "ok": "NATIVE / NEON" in read("fresh-clone-cli-native.log")},
            "server_portable_complete_build": {"log": "logs/fresh-clone-server-portable-fullbuild.log", "ok": "listening:" in read("fresh-clone-server-portable-fullbuild.log")},
            "durable_contract_test": {"log": "logs/fresh-clone-elem-contract.log", "ok": "ELEM_CONTRACT_009I6_PASS" in read("fresh-clone-elem-contract.log")},
            "activation_example": {"log": "logs/fresh-clone-activation-demo.log", "ok": "ACT_FEASIBILITY_PASS" in read("fresh-clone-activation-demo.log"), "tail": tail("fresh-clone-activation-demo.log", 2)},
            "activation_feasibility_current_api": {"log": "logs/activation-feasibility.log", "ok": "ACT_FEASIBILITY_PASS" in read("activation-feasibility.log")},
        },
        "not_run": "bench/build-all.sh (fetches and builds the pinned llama.cpp reference; needs network and CMake)",
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "production-dispatch-verification.json").write_text(json.dumps(production_dispatch(), indent=1) + "\n")
    (OUT / "persistent-state-verification.json").write_text(json.dumps(persistent_state(), indent=1) + "\n")
    (OUT / "independent-performance-results.json").write_text(json.dumps(performance(), indent=1) + "\n")
    (OUT / "focused-regression-results.json").write_text(json.dumps(focused(), indent=1) + "\n")
    (OUT / "archive-integrity.json").write_text(json.dumps(archive_integrity(), indent=1) + "\n")
    (OUT / "fresh-checkout-verification.json").write_text(json.dumps(fresh_checkout(), indent=1) + "\n")
    print("wrote JSON deliverables to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
