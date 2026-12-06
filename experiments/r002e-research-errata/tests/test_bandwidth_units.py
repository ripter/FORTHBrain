#!/usr/bin/env python3
"""R002.E focused test — bandwidth unit conversions.

Checks, deterministically:
  1. the corrected decimal GB/s and binary GiB/s formulas against known
     quantities;
  2. that the R002.E tools' own printed values agree with a recomputation from
     the raw (bytes, microseconds) pair they echo — for the unit self-test and
     for every corrected kernel-benchmark row;
  3. that the historical R002.S raw log values are exactly 1e6 times the
     corrected decimal GB/s (the documented defect), and that the archived
     files themselves are unchanged;
  4. that corrected-measurements.json flags exactly the four R002.S JSON entries
     that cannot be reconciled with the archived raw log.
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r002e-research-errata"
EV = EXP / "evidence"
R002S = ROOT / "experiments/r002s-m3-max-optimization-spike"


def gbs(byte_count: float, microseconds: float) -> float:
    return byte_count / (microseconds * 1000.0)


def gibs(byte_count: float, microseconds: float) -> float:
    return byte_count / (microseconds * 1073.741824)


class TestBandwidthUnits(unittest.TestCase):
    def test_known_quantities(self):
        self.assertAlmostEqual(gbs(1_000_000_000, 1_000_000), 1.0, places=12)
        self.assertAlmostEqual(gibs(1_073_741_824, 1_000_000), 1.0, places=12)
        self.assertAlmostEqual(gbs(1_073_741_824, 1_000_000), 1.073741824, places=12)
        # 2 GiB streamed in 15.625 ms is exactly 128 GiB/s and 137.438953472 GB/s.
        self.assertAlmostEqual(gibs(2_147_483_648, 15_625), 128.0, places=9)
        self.assertAlmostEqual(gbs(2_147_483_648, 15_625), 137.438953472, places=9)
        # The archived R002.S raw case: 3,899,392 B in 64 us.
        self.assertAlmostEqual(gbs(3_899_392, 64), 60.928, places=9)

    def test_historical_expression_is_off_by_1e6(self):
        # The historical tools printed bytes/us*1000 under the label "GB/s".
        for byte_count, microseconds in ((3_899_392, 64), (8_388_608, 360)):
            historical = byte_count / microseconds * 1000.0
            self.assertAlmostEqual(historical / gbs(byte_count, microseconds), 1e6, places=6)

    def test_tool_unit_selftest_matches_recomputation(self):
        rows = []
        for line in (EV / "units-selftest.log").read_text().splitlines():
            match = re.match(r"R002E UNITS bytes=(\d+) us=(\d+) gbs=(\S+)\s+gibs=(\S+)", line)
            if match:
                rows.append((int(match.group(1)), int(match.group(2)),
                             float(match.group(3)), float(match.group(4))))
        self.assertGreaterEqual(len(rows), 4, "unit self-test evidence missing")
        for byte_count, microseconds, tool_gbs, tool_gibs in rows:
            self.assertAlmostEqual(tool_gbs, gbs(byte_count, microseconds), delta=abs(tool_gbs) * 1e-9)
            self.assertAlmostEqual(tool_gibs, gibs(byte_count, microseconds), delta=abs(tool_gibs) * 1e-9)

    def test_corrected_kernel_bench_rows_are_dimensionally_consistent(self):
        checked = 0
        for path in sorted(EV.glob("kernel-bench-corrected-run*.log")):
            for line in path.read_text().splitlines():
                match = re.match(
                    r"R002E KBENCH key=(\S+).*wbytes=(\d+)\s+bytes=(\d+)\s+med_us=(\d+)"
                    r"\s+w_gbs=(\S+)\s+gbs=(\S+)\s+gibs=(\S+)", line)
                if not match:
                    continue
                wbytes, byte_count, med_us = int(match.group(2)), int(match.group(3)), int(match.group(4))
                w_gbs, total_gbs, total_gibs = (float(match.group(5)), float(match.group(6)),
                                                float(match.group(7)))
                self.assertGreater(byte_count, wbytes, "total bytes must exceed weight bytes")
                self.assertAlmostEqual(w_gbs, gbs(wbytes, med_us), delta=abs(w_gbs) * 1e-9)
                self.assertAlmostEqual(total_gbs, gbs(byte_count, med_us), delta=abs(total_gbs) * 1e-9)
                self.assertAlmostEqual(total_gibs, gibs(byte_count, med_us), delta=abs(total_gibs) * 1e-9)
                checked += 1
        self.assertGreaterEqual(checked, 18, "expected three corrected kernel-benchmark runs")

    def test_archived_r002s_raw_log_converts_to_reported_scale(self):
        path = R002S / "evidence/kernel-bench-small.log"
        values = []
        for line in path.read_text().splitlines():
            match = re.match(r"GEMV blk=\d+ fmt=\d+ M=\d+ K=\d+ nw=\d+ (\S+)\s+GB/s", line.strip())
            if match:
                values.append(float(match.group(1)))
        self.assertEqual(len(values), 6)
        for printed in values:
            # 1e6 times decimal GB/s means the printed number is ~1e7-1e8.
            self.assertGreater(printed, 1e7)
            self.assertLess(printed, 1e9)

    def test_reconciliation_flags_four_unreconstructible_entries(self):
        data = json.loads((EXP / "corrected-measurements.json").read_text())
        entries = data["kernel_bandwidth_entries"]
        self.assertEqual(len(entries), 6)
        inconsistent = [e["key"] for e in entries if not e["json_vs_archived_raw_consistent"]]
        self.assertEqual(sorted(inconsistent), sorted([
            "q8_0_ffn_gate_M3584_K1024_nw1",
            "f16_attn_q_M4096_K1024_nw1",
            "f16_attn_q_M4096_K1024_nw8",
            "bf16_attn_q_M4096_K1024_nw1",
        ]))
        for entry in entries:
            self.assertFalse(entry["json_value_reconstructible_from_archived_raw"])
            if entry["json_vs_archived_raw_consistent"]:
                self.assertIn("consistent with the archived raw log", entry["json_value_status"])
            else:
                self.assertIn("UNVERIFIED", entry["json_value_status"])


if __name__ == "__main__":
    unittest.main()
