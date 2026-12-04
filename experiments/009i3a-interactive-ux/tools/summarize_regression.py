"""Summarize 009I.3A focused/broad logs and archive integrity."""
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build/009i3a"
ARCHIVE = ROOT / "experiments/009i3a-interactive-ux"


def summarize(path):
    data = path.read_bytes()
    text = data.decode()
    count, interval = re.search(r"^Ran (\d+) tests? in ([\d.]+)s$", text, re.M).groups()
    outcome = "OK" if re.search(r"^OK$", text, re.M) else "FAILED"
    nonpasses = {
        name: int(re.search(rf"\b{name}=(\d+)\b", text)[1])
        if re.search(rf"\b{name}=(\d+)\b", text) else 0
        for name in ("failures", "errors", "skipped")
    }
    assert outcome == "OK", (outcome, text[-5000:])
    return dict(
        attempted=int(count),
        passed=int(count) - sum(nonpasses.values()),
        **nonpasses,
        duration_seconds=float(interval),
        outcome=outcome,
        raw_log=str(path.relative_to(ROOT)),
        raw_sha256=hashlib.sha256(data).hexdigest(),
    )


focused = summarize(ARCHIVE / "evidence/focused.log")
broad = summarize(ARCHIVE / "evidence/broad-unittest.log")
broad["started_at"] = (ARCHIVE / "evidence/broad-started.txt").read_text().strip()
broad["command"] = "python3 -m unittest discover -s tests -p 'test_*.py' -v"
focused["modules"] = [
    "tests.test_interactive_ux_009i3a",
    "tests.test_public_engine_009b",
    "tests.test_qwen27b_interactive_009i3",
    "tests.test_qwen_generation_009g3",
    "tests.test_text_generation",
    "tests.test_qwen_foundations_009d",
    "tests.test_r001_2_deltanet_contracts",
    "tests.test_r001m_silu_buffer_contract",
    "tests.test_009hr1_remediation.Test009HR1Forth.test_04_27b_guard_remains_enabled",
]
integrity = json.loads((ARCHIVE / "archive-integrity.json").read_text())
model = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
with model.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
assert digest == "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
start = datetime.fromtimestamp((ROOT / "src/progress.fs").stat().st_birthtime,
                               timezone.utc)
end = datetime.now(timezone.utc)
report = dict(
    experiment="009I.3A",
    implementation_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
    model=dict(path=str(model), bytes=model.stat().st_size, sha256=digest),
    focused=focused,
    broad=broad,
    previous_broad_baseline={"passed": 220, "failures": 0, "errors": 0, "skipped": 0},
    archive_integrity=integrity,
    development_clock=dict(
        started_at=start.isoformat(),
        verification_completed_at=end.isoformat(),
        elapsed_seconds=round((end - start).total_seconds()),
    ),
)
(ARCHIVE / "regression-results.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
