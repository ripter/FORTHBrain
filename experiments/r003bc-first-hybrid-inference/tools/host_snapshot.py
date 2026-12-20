#!/usr/bin/env python3
"""Capture non-invasive host resource context for R003.B/C evidence."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

commands = [
    ["sysctl", "hw.memsize", "vm.swapusage"],
    ["memory_pressure"], ["vm_stat"], ["uptime"], ["pmset", "-g", "thermlog"],
    ["ps", "-axo", "pid,rss,pcpu,comm,args"],
]
chunks = ["UTC " + datetime.now(timezone.utc).isoformat()]
for command in commands:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        output = result.stdout
        if command[0] == "ps":
            output = "\n".join(line for line in output.splitlines() if any(
                term in line for term in ("llama-server", "ollama", "gforth", "run-server"))) + "\n"
        chunks.append("$ " + " ".join(command) + "\n" + output +
                      (f"exit={result.returncode}\n" if result.returncode else ""))
    except (OSError, subprocess.TimeoutExpired) as error:
        chunks.append("$ " + " ".join(command) + f"\nunavailable: {error}\n")
text = "\n\n".join(chunks)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(text)
else:
    print(text, end="")
