"""Reproduce numerical policy transitions and incumbent parity in private source snapshots."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[3]
STATE = "tests/contract-state-009i5a5.fs"
MODEL_PROBE = ROOT / "experiments/009i5ar-contract-architecture-review/probes/model.fs"
MODELS = {
    "08b": "Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
    "27b": "Qwen3.8-27B-UD-Q8_K_XL.gguf",
}
CASES = ("unchanged", "incompatible", "gap-batchcapable", "gap-qualify",
         "gap-forwarder", "forwarded-gemv")
VECTOR_BYTES = 248320 * 4


def run(tree, out, tag, size, words, settings, portable=False):
    env = {key: value for key, value in os.environ.items() if not key.startswith("FORTHBRAIN_")}
    cache = tree / "build/tmp/009i5a2/regression-cache"
    if not cache.exists():
        cache = tree / "build/gforth-cache"
    env.update(
        TERM="xterm-256color",
        OPENBLAS_NUM_THREADS="1",
        XDG_CACHE_HOME=str(cache),
        REVIEW_MODEL=str(ROOT.parent / "localGGUF" / MODELS[size]),
        **settings,
    )
    if portable:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    else:
        env["FORTHBRAIN_LIBDIR"] = str(tree / "build")
    log = out / "logs" / f"{tag}.log"
    with log.open("xb") as stream:
        subprocess.run(["gforth-fast", *map(str, words)], cwd=tree, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=500, check=True)
    return log.read_text()


def compare(a, b):
    first, second = a.read_bytes(), b.read_bytes()
    assert len(first) == len(second) == VECTOR_BYTES
    return {
        "bytes": VECTOR_BYTES,
        "different_bytes": sum(x != y for x, y in zip(first, second, strict=True)),
        "first_sha256": hashlib.sha256(first).hexdigest(),
        "second_sha256": hashlib.sha256(second).hexdigest(),
    }


def write(out, name, data):
    (out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


def state(tree, out, revision, size, case, order):
    tag = f"state-{revision}-{size}-{case}-{order}"
    vector = out / "captures" / f"{tag}.bin"
    text = run(tree, out, tag, size, [STATE], {
        "REVIEW_LARGE": str(int(size == "27b")),
        "TEST_STATE_CASE": case,
        "TEST_STATE_ORDER": order,
        "TEST_STATE_OBSERVE": str(int(revision == "before")),
        "TEST_LOGITS": str(vector),
    })
    assert "009I5A5_STATE_OK" in text
    return vector, {
        "log": f"evidence/logs/{tag}.log",
        "gates": re.findall(r"GATE eligible=.*", text),
        "compatibility": next(iter(re.findall(r"COMPAT signature=.*", text)), None),
        "execution": re.search(r"STATE reused=.*", text).group(),
    }


def policy(before, after, out):
    persistence, reproductions = {}, {}
    fresh_after = {}
    for size, cases in (("08b", CASES), ("27b", ("gap-batchcapable",))):
        for case in cases:
            label = f"{size}-{case}"
            a, observed = state(after, out, "after", size, case, "incremental")
            b, fresh = state(after, out, "after", size, case, "fresh")
            fresh_after[label] = b
            parity = compare(a, b)
            persistence[label] = {"incremental": observed, "fresh": fresh, "comparison": parity}
            write(out, "persistent-state-validation", persistence)
            assert parity["different_bytes"] == 0, label
            if size != "08b":
                continue
            old, old_observed = state(before, out, "before", size, case, "incremental")
            old_fresh, old_fresh_observed = state(before, out, "before", size, case, "fresh")
            reproductions[case] = {
                "before_incremental": old_observed,
                "before_fresh": old_fresh_observed,
                "before_incremental_vs_before_fresh": compare(old, old_fresh),
                "after_incremental": observed,
                "after_fresh": fresh,
                "after_incremental_vs_after_fresh": parity,
                "before_fresh_vs_after_fresh": compare(old_fresh, b),
            }
            write(out, "before-after-reproductions", reproductions)
            assert reproductions[case]["before_fresh_vs_after_fresh"]["different_bytes"] == 0
            print("policy:", label, flush=True)
    alternate = compare(fresh_after["08b-unchanged"], fresh_after["08b-forwarded-gemv"])
    persistence["fresh_incumbent_vs_fresh_rowloop_gemv"] = alternate
    write(out, "persistent-state-validation", persistence)
    assert alternate["different_bytes"] > 0
    assert reproductions["forwarded-gemv"]["before_incremental_vs_before_fresh"]["different_bytes"] > 0


def incumbent(before, after, out):
    results = {}
    for size, prompt, mode, hook, action in (
        ("08b", "w2", "native", 0, "capture"),
        ("08b", "w2", "native", 1, "capture"),
        ("08b", "w2", "portable", 0, "capture"),
        ("08b", "w2", "serial", 0, "capture"),
        ("27b", "long32", "native", 0, "force-step"),
    ):
        label = f"{size}-{prompt}-{mode}-{'hook' if hook else action}"
        observations = {}
        paths = {}
        for revision, tree in (("before", before), ("after", after)):
            tag = f"incumbent-{revision}-{label}"
            paths[revision] = {phase: out / "captures" / f"{tag}-{phase}.bin"
                               for phase in ("prefill", "decode")}
            text = run(tree, out, tag, size, ["forthbrain.fs", MODEL_PROBE], {
                "REVIEW_SIZE": size,
                "REVIEW_PROMPT": prompt,
                "REVIEW_MODE": mode,
                "REVIEW_HOOK": str(hook),
                "REVIEW_ACTION": action,
                "REVIEW_PREFILL": str(paths[revision]["prefill"]),
                "REVIEW_DECODE": str(paths[revision]["decode"]),
            }, portable=mode != "native")
            assert "MODEL_REVIEW_OK" in text
            observations[revision] = {
                "log": f"evidence/logs/{tag}.log",
                "observations": re.findall(r"^(?:PREFILL|DECODE|HOOK_CALLS|NATIVE_WORD).*", text, re.M),
            }
        comparisons = {phase: compare(paths["before"][phase], paths["after"][phase])
                       for phase in ("prefill", "decode")}
        assert observations["before"]["observations"] == observations["after"]["observations"]
        effective = 1 if hook or mode == "serial" else 8
        assert all(f"eff={effective} " in data["observations"][1] for data in observations.values())
        assert ("HOOK_CALLS=0 " not in observations["after"]["observations"][-1]) == bool(hook)
        results[label] = {"runs": observations, "before_vs_after": comparisons}
        write(out, "numerical-parity-results", results)
        assert all(result["different_bytes"] == 0 for result in comparisons.values()), label
        print("incumbent:", label, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--suite", choices=("policy", "incumbent", "all"), default="all")
    args = parser.parse_args()
    before, after, out = map(Path.resolve, (args.baseline, args.candidate, args.output))
    for directory in ("logs", "captures"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    if args.suite in {"policy", "all"}:
        policy(before, after, out)
    if args.suite in {"incumbent", "all"}:
        incumbent(before, after, out)


if __name__ == "__main__":
    main()
