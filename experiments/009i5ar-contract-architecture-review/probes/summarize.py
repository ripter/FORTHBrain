"""Validate raw probe observations and write machine-readable review evidence."""

import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
import subprocess

from run_model import GFORTH, ROOT, START, TEMP
from verify_archives import REVIEW_START, R002, R002_HEAD


ARCHIVE = Path(__file__).resolve().parent.parent
LOGS = TEMP / "logs"
CAPTURES = TEMP / "captures"
HISTORICAL = ROOT / "experiments/009i5a/evidence"
MODEL_SHA = {
    "Qwen3.5-0.8B-UD-Q8_K_XL.gguf": "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805",
    "Qwen3.8-27B-UD-Q8_K_XL.gguf": "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
}
LOGIT_BYTES = 248320 * 4


def emit(name, content):
    (ARCHIVE / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n")


def log(name):
    return (LOGS / f"{name}.log").read_text()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fields(line):
    values = re.findall(r"([A-Za-z0-9_]+)=\s*(\S+)", line)
    return {key: int(value) if re.fullmatch(r"-?\d+", value) else value for key, value in values}


def prefixed(text, prefix):
    return [line for line in text.splitlines() if line.startswith(prefix)]


def cases(text, prefix):
    return {line.split()[1]: fields(line) for line in prefixed(text, prefix)}


def read_capture(case, phase):
    return (CAPTURES / f"{case}-{phase}.bin").read_bytes()


def compare(a, b):
    assert len(a) == len(b) == LOGIT_BYTES
    return {
        "bytes": len(a),
        "bytes_differ": sum(x != y for x, y in zip(a, b, strict=True)),
        "reference_sha256": digest(a),
        "observed_sha256": digest(b),
    }


def float_metrics(a, b):
    reference = [item[0] for item in struct.iter_unpack("<f", a)]
    observed = [item[0] for item in struct.iter_unpack("<f", b)]
    assert all(math.isfinite(x) for x in reference) and all(math.isfinite(x) for x in observed)
    differences = [x - y for x, y in zip(reference, observed, strict=True)]
    denominator = math.sqrt(math.fsum(x * x for x in reference) * math.fsum(y * y for y in observed))
    return {
        "finite_logits_compared": len(differences),
        "max_abs": max(map(abs, differences)),
        "rmse": math.sqrt(math.fsum(x * x for x in differences) / len(differences)),
        "cosine": math.fsum(x * y for x, y in zip(reference, observed, strict=True)) / denominator,
        "argmax_reference": max(range(len(reference)), key=reference.__getitem__),
        "argmax_observed": max(range(len(observed)), key=observed.__getitem__),
    }


def model_observation(label):
    text = log(label)
    assert "MODEL_REVIEW_OK" in text
    prefill = fields(prefixed(text, "PREFILL")[0])
    decode_line = prefixed(text, "DECODE")[0]
    decode = fields(decode_line)
    decode["ids"] = [int(tok) for tok in decode_line.split("ids=")[1].split()]
    decode["forward_steps"] = decode["committed"] - prefill["committed"]
    return {"prefill": prefill, "decode": decode}


def numerical():
    reference_dir = HISTORICAL / "pre-change"
    manifest = json.loads((reference_dir / "reference-manifest.json").read_text())
    report = json.loads((HISTORICAL / "a2-identity.json").read_text())
    assert len(manifest) == len(report["results"]) == 8
    actual_models = dict(re.findall(r"/([^/]+\.gguf)\)= (\w+)", log("model-sha256")))
    assert actual_models == MODEL_SHA

    identity = {}
    model_cases = {}
    for size in ("08b", "27b"):
        for prompt in ("w2", "long32"):
            case = f"{size}-{prompt}"
            label = f"final-native-{case}"
            model_cases[case] = model_observation(label)
            assert model_cases[case]["prefill"]["eff"] == 8
            assert model_cases[case]["prefill"]["fallback"] == "none"
            for phase in ("prefill", "decode"):
                name = f"{case}-{phase}.bin"
                reference = (reference_dir / name).read_bytes()
                identity[name] = compare(reference, read_capture(label, phase))
                row = identity[name]
                prior = report["results"][name]
                assert row["reference_sha256"] == manifest[name] == prior["pre_sha256"]
                assert row["observed_sha256"] == prior["post_sha256"]
                assert row["bytes_differ"] == prior["bytes_differ"] == 0
    total = sum(row["bytes"] for row in identity.values())
    assert total == report["bytes_compared"] == 7946240

    independent = {}
    for case in (
        "native-08b-w2", "native-08b-long32", "portable-08b-w2",
        "serial-08b-w2", "hook-08b-w2", "forced-27b-long32",
    ):
        start, final = (f"{version}-{case}" for version in ("start", "final"))
        trial = {"before": model_observation(start), "after": model_observation(final)}
        for phase in ("prefill", "decode"):
            trial[phase] = compare(read_capture(start, phase), read_capture(final, phase))
            assert trial[phase]["bytes_differ"] == 0
        independent[case] = trial
    assert independent["forced-27b-long32"]["after"]["decode"]["forward_steps"] == 1
    assert model_cases["27b-long32"]["decode"]["forward_steps"] == 0
    for version in ("start", "final"):
        for mode in ("portable", "serial"):
            assert "NATIVE_WORD=0" in log(f"{version}-{mode}-08b-w2")
        assert "HOOK_CALLS=792" in log(f"{version}-hook-08b-w2")

    portable = {}
    for mode in ("native", "portable"):
        label = f"final-{mode}-08b-w2"
        reference = "final-serial-08b-w2"
        assert model_observation(label)["decode"]["ids"] == model_observation(reference)["decode"]["ids"]
        for phase in ("prefill", "decode"):
            a, b = read_capture(reference, phase), read_capture(label, phase)
            portable[f"{mode}-{phase}"] = compare(a, b) | float_metrics(a, b)
    emit("numerical-verification", {
        "implementation_start": START,
        "implementation_end": REVIEW_START,
        "model_sha256": actual_models,
        "workload": {
            "path": "fb-generate-tokens -> arch-prefill -> q35m-prefill -> q35m-prefill-exec",
            "requested_batch": 8,
            "requested_generation": 8,
            "workers": {"08b": 8, "27b": 10},
            "contexts": {"08b": 320, "27b": 128},
            "prompts": {"w2": 13, "long32": 32},
            "sampler": "greedy except for the explicitly labelled fixed-token trial",
            "logits_per_vector": 248320,
        },
        "archived_reference": {
            "claimed_producer": START,
            "manifest": "../009i5a/evidence/pre-change/reference-manifest.json",
            "post_digest_report": "../009i5a/evidence/a2-identity.json",
            "limitation": "The archive contains pre-change vectors and reported post digests, but no original post binaries, per-run resolved bindings, model digest attestations, or pre-change execution logs.",
        },
        "fresh_final_vs_archived_bytes_compared": total,
        "fresh_final_vs_archive": identity,
        "production_observations": model_cases,
        "independent_before_after": independent,
        "serial_portable_reference": {
            "definition": "Fresh portable-only process, 1 worker, B=1, same w2 history and committed decode token sequence",
            "comparisons": portable,
            "criterion": "Native vs portable difference is descriptive; byte identity is required within the same implementation/profile across commits.",
        },
        "coverage": "All elements of the two output vectors per case, not all intermediate steps. Archived 27B long32 emits EOG at the first sample and contains the same vector twice; fixed-token trial separately exercises one real decode step on both revisions.",
    })


def production():
    text = log("production")
    assert "PRODUCTION_OBSERVATIONS_COMPLETE" in text
    observations = cases(text, "CASE ")
    states = cases(text, "STATE ")
    reuse = cases(text, "REUSE ")
    comparisons = {key: val for row in prefixed(text, "COMPARE ") for key, val in fields(row).items()}
    assert comparisons["equivalent_q8_bytes_differ"] == comparisons["change_replay_bytes_differ"] == 0
    assert comparisons["raw_reuse_vs_fresh_bytes_differ"] > 0
    assert observations["equivalent_q8_alternative"]["alternative_matmul_calls"] > 0
    assert states["changed_raw_only"]["valid"] == 1 and reuse["changed_raw_only"]["reused"] == 8
    pool = log("pool")
    assert "POOL_OBSERVATIONS_COMPLETE" in pool
    emit("production-path-verification", {
        "implementation": REVIEW_START,
        "model": "Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
        "entry_point": "fb-generate-tokens / fb-generate-tokens-incremental / fb-continue",
        "requested_batch": 8,
        "batch_trials_tokens": 8,
        "cases": observations,
        "state": states,
        "reuse": reuse,
        "pending_checks": cases(text, "PENDING "),
        "profile_boundary": fields(prefixed(text, "PROFILE ")[0]),
        "comparisons": comparisons,
        "changed_raw": fields(prefixed(text, "CHANGED_RAW ")[0]),
        "gemm": [fields(row) for row in prefixed(pool, "GEMM ")],
        "gemm_family_ids": {"1": "Q8_0", "2": "BF16", "3": "FP16"},
        "gemm_recovery": fields(prefixed(pool, "POOL_ERRORS ")[0]),
        "gemm_restrictions": {key: value for row in prefixed(pool, "RESTRICT ") for key, value in fields(row).items()},
        "bindings_and_package_lifecycle_log": "evidence/lifecycle.log",
    })


def timing():
    trials = {}
    rates = {}
    for index, version in enumerate(("start", "final", "final", "start")):
        label = f"timing-{index}-{version}"
        text = log(label)
        assert "MODEL_REVIEW_OK" in text
        timings = [fields(line) for line in prefixed(text, "TIMING")]
        assert len(timings) == 5
        assert all(t["workers"] == t["eff"] == 8 and t["committed"] == 20 for t in timings)
        dispatch = [fields(line) for line in prefixed(text, "DISPATCH")]
        assert len(dispatch) == 8
        rates[label] = {
            metric: median(row[metric] for row in timings[1:])
            for metric in ("prefill_us", "decode_us")
        } | {
            f"gemm_m{m}_ns_per_call": median(
                row["elapsed_us"] * 1000 / row["reps"] for row in dispatch[2:] if row["m"] == m
            )
            for m in (8, 96)
        }
        trials[label] = {"model": timings, "dispatch": dispatch, "medians_after_warmups": rates[label]}
    labels = list(rates)
    deltas = {
        key: [(rates[labels[b]][key] / rates[labels[a]][key] - 1) * 100 for a, b in ((0, 1), (3, 2))]
        for key in rates[labels[0]]
    }
    emit("performance-sanity", {
        "implementation_start": START,
        "implementation_end": REVIEW_START,
        "host": {"hardware": "Mac15,9, Apple M3 Max, 12P+4E, 128 GiB", "os": "macOS 27.2.1", "gforth": "1.0.2 arm64 (gforth-fast)"},
        "method": "Serial ABBA processes; same local model, immutable dylib copies and libcc cache, 8 workers, B=8 and greedy w2. Discard first model sample and first call batch per dispatch shape. No model advisor or other review workload ran during timing. No CPU pinning or control of external load.",
        "decode_forwards_per_trial": 7,
        "dispatch_shape": {"family": "BF16", "batch": 2, "k": 32, "m": [8, 96]},
        "runs": trials,
        "paired_change_percent_final_vs_start": deltas,
        "finding": "No material 0.8B model overhead resolved in this sample; B=8 held. Tiny inline GEMM added about 15 ns per call. Worker-dispatched microbenchmark moved in opposite directions across pairs; do not infer a trend.",
    })


def preserve_logs():
    evidence = ARCHIVE / "evidence"
    evidence.mkdir(exist_ok=True)
    masks = (
        "production.log", "production-initial.log", "pool*.log", "lifecycle.log",
        "zero-align-*.log", "model-sha256.log", "flake-*.log", "archived-*.log",
        "worker-throw.log", "partition-compat.log", "qwen-worker-reuse.log",
        "start-*-*b-*.log", "final-*-*b-*.log", "timing-*.log",
        "capture-runner.log", "force-step-runner.log",
    )
    for mask in masks:
        for source in LOGS.glob(mask):
            text = source.read_text()
            clean = "\n".join(line.rstrip() for line in text.splitlines()).rstrip()
            (evidence / source.name).write_text(clean + "\n")
    native = sorted((ROOT / "build").glob("libforth*.dylib"))
    for file in native:
        assert file.read_bytes() == (TEMP / "baseline/build" / file.name).read_bytes()
    metadata = {
        "versions": {
            "gforth": subprocess.check_output([GFORTH, "--version"], stderr=subprocess.STDOUT, text=True).strip(),
            "macos": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
        },
        "native_library_sha256": {file.name: digest(file.read_bytes()) for file in native},
        "r002_tool_review": {
            "head": R002_HEAD,
            "worktree": str(R002),
            "canary_and_ab_scenarios": 4,
            "ab_comparisons_reporting_tokens_batch_workers_and_zero_bad_blocks": 9,
        },
        "logged_broad_regression": {"baseline_pass": 273, "first_post_pass": 275, "first_post_failed": 1, "final_pass": 276},
    }
    (evidence / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    production()
    numerical()
    timing()
    preserve_logs()
