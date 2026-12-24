#!/usr/bin/env python3
"""R003.G.2B — Adapted R003.G.1 diagnostic profile bridge builder.
Reads archived production bridge.m read-only and writes the diagnostic copy
under build/tmp/r003g2b/profile-lib/.

The archived production bridge source is read-only. This script copies its
text in memory, adds pipeline-name tagging and optional dispatch counters, and
compiles the diagnostic dylib under build/tmp/r003g1/lib/. Normal inference
with counting disabled executes the same encode/wait path; profiling invariance
is verified by forth/verify-profiling-invariance.fs.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/r003f4c3-metal-deltanet-integration/metal/bridge.m"
TMP = ROOT / "build/tmp/r003g2b"
LIBDIR = TMP / "lib"
OUT = LIBDIR / "libforthbrain_metal.dylib"

KP_BLOCK = r'''
// ---------------------------------------------------------------------------
// R003.G.2B (adapted R003.G.1) diagnostic per-kernel dispatch counter (disabled by default).
// Reads the pipeline's associated function name (set at pipeline creation)
// and tallies dispatch count + total dispatched threads. Host-side only;
// never changes dispatch order, geometry, barriers, or command-buffer layout.
// ---------------------------------------------------------------------------
#define FBM_KPROF_MAX 256
#define FBM_KPROF_NAME 128
static char fbm_kprof_name_key;
typedef struct fbm_kprof_entry_s {
    char name[FBM_KPROF_NAME];
    uint64_t dispatches;
    uint64_t threads;
} fbm_kprof_entry_t;
static int fbm_kprof_enabled = 0;
static fbm_kprof_entry_t fbm_kprof_entries[FBM_KPROF_MAX];
static uint64_t fbm_kprof_len = 0;

void fbm_kprof_set_enabled(int enabled) { fbm_kprof_enabled = enabled ? 1 : 0; }
int fbm_kprof_is_enabled(void) { return fbm_kprof_enabled; }
void fbm_kprof_reset(void) {
    fbm_kprof_len = 0;
    memset(fbm_kprof_entries, 0, sizeof(fbm_kprof_entries));
}
uint64_t fbm_kprof_count(void) { return fbm_kprof_len; }
uint64_t fbm_kprof_get(uint64_t idx, char *name, uint64_t name_cap,
                       uint64_t *dispatches, uint64_t *threads) {
    if (idx >= fbm_kprof_len || !name || name_cap == 0) return 0;
    const fbm_kprof_entry_t *e = &fbm_kprof_entries[idx];
    snprintf(name, (size_t)name_cap, "%s", e->name);
    if (dispatches) *dispatches = e->dispatches;
    if (threads) *threads = e->threads;
    return e->dispatches;
}
static void fbm_kprof_note(void *pipeline_handle, uint64_t thread_count) {
    if (!fbm_kprof_enabled || !pipeline_handle) return;
    id pipeline = (__bridge id)pipeline_handle;
    NSString *label = (NSString *)objc_getAssociatedObject(pipeline, &fbm_kprof_name_key);
    const char *name = label ? label.UTF8String : "(unnamed)";
    if (!name) name = "(unnamed)";
    for (uint64_t i = 0; i < fbm_kprof_len; i++) {
        if (strcmp(fbm_kprof_entries[i].name, name) == 0) {
            fbm_kprof_entries[i].dispatches++;
            fbm_kprof_entries[i].threads += thread_count;
            return;
        }
    }
    if (fbm_kprof_len >= FBM_KPROF_MAX) return;
    fbm_kprof_entry_t *e = &fbm_kprof_entries[fbm_kprof_len++];
    snprintf(e->name, FBM_KPROF_NAME, "%s", name);
    e->dispatches = 1;
    e->threads = thread_count;
}
'''

PIPE_PATCH_OLD = """        return (__bridge_retained void *)pipeline;
    }
}

uint64_t fbm_pipeline_max_threads"""

PIPE_PATCH_NEW = """        objc_setAssociatedObject(pipeline, &fbm_kprof_name_key, name,
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        return (__bridge_retained void *)pipeline;
    }
}

uint64_t fbm_pipeline_max_threads"""

DISPATCH_OLD = "        [encoder dispatchThreads:grid threadsPerThreadgroup:group];"
DISPATCH_NEW = ("        [encoder dispatchThreads:grid threadsPerThreadgroup:group];\n"
                "        fbm_kprof_note((__bridge void *)pipeline, (uint64_t)grid_x * (uint64_t)grid_y * (uint64_t)grid_z);")


def patched_source() -> str:
    s = BASE.read_text()
    if "#import <objc/runtime.h>" not in s:
        s = s.replace("#import <unistd.h>", "#import <unistd.h>\n#import <objc/runtime.h>", 1)
    marker = "// Explicit ownership evidence independent of MTLDevice allocator pooling."
    if "FBM_KPROF_MAX" not in s:
        s = s.replace(marker, KP_BLOCK + "\n" + marker, 1)
    if "fbm_kprof_name_key, name" not in s:
        if PIPE_PATCH_OLD not in s:
            raise RuntimeError("pipeline patch anchor not found")
        s = s.replace(PIPE_PATCH_OLD, PIPE_PATCH_NEW, 1)
    if "fbm_kprof_note(pipeline" not in s:
        if DISPATCH_OLD not in s:
            raise RuntimeError("dispatch patch anchor not found")
        s = s.replace(DISPATCH_OLD, DISPATCH_NEW)
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--print-source", action="store_true")
    a = ap.parse_args()
    src = patched_source()
    if a.print_source:
        print(src)
        return 0
    sha_src = hashlib.sha256(src.encode()).hexdigest()
    print(f"profile_bridge_source_sha256={sha_src} bytes={len(src)}")
    if a.check:
        return 0
    LIBDIR.mkdir(parents=True, exist_ok=True)
    # link/copy all other production libraries so FORTHBRAIN_LIBDIR can be the
    # diagnostic directory without changing any top-level production file.
    build = ROOT / "build"
    for p in build.glob("*.dylib"):
        if p.name == "libforthbrain_metal.dylib":
            continue
        dst = LIBDIR / p.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(p.resolve())
    pdir = LIBDIR / "models"
    if not pdir.exists():
        pdir.symlink_to((build / "models").resolve())
    src_path = TMP / "bridge-profile.m"
    src_path.write_text(src)
    cmd = [
        "clang", "-dynamiclib", "-fobjc-arc", "-fmodules",
        f"-fmodules-cache-path={ROOT / 'build/cache/clang-modules'}",
        "-Wall", "-Wextra", "-Werror", "-mmacosx-version-min=11.0",
        "-framework", "Foundation", "-framework", "Metal", "-framework", "CoreFoundation",
        "-install_name", str(OUT), "-o", str(OUT), str(src_path),
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
