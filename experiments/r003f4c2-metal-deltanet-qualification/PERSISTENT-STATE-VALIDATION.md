# R003.F.4C.2 — Persistent-State and Connected-Chain Validation

Scope note: this assignment's persistent-state evidence comes from the
fixture-driven harness (`forth/qualify-delta-fixture.fs`) used by
`tools/campaign.py`. Each case is a **real persistent-state exercise** in the
sense that matters for ownership: the recurrent state is uploaded exactly once
and stays GPU-owned across every token and every chunk; the CPU reference state
is never re-uploaded between steps.

## 1. What was exercised (all cases in `evidence/delta-campaign.json`)

| Property | How it was exercised | Result |
|---|---|---|
| GPU owns the persistent state across tokens | one upload, then every token executed on the GPU; no CPU state between tokens | all cases, `0` differences |
| Sequential dependency across tokens | multi-token cases (`B = 2, 3, 5`) | `0` differences |
| Chunked execution with irregular boundaries | `R4C2_CHUNK` splits `"1 2 2"`, `"2 1"`, `"1 1"`; each chunk is its own command buffer, state stays GPU-resident across chunks | `0` differences |
| Batched execution | tokens batched inside one dispatch (`B = 2..5`) and split across dispatches | `0` differences |
| Fresh initialisation and reset | every case installs the fixture state; the repeat run re-installs the pristine state and re-executes | `0` differences |
| Repeated execution | `R4C2_REPEAT=1` compares run 1 against run 2 for outputs *and* state | `0` repeat differences |
| CPU↔GPU state transfer | upload (fixture → GPU) and download (GPU → comparison) both validated by the state diffs | `0` differences |
| Command-buffer lifetime / leaks | every run reports `live_bufs` and `live_grps` after `gx-ctx-destroy` | `0` live buffers, `0` live groups |
| Stack balance | `depth` / `fdepth` deltas captured before and after | `0` in every case |

Shapes covered for state ownership: 27B (`n_v=48, n_k=16, s_k=128`, state
`786 432` f32 = 3.1 MiB per context), 0.8B (`n_v=16`: 1.05 MiB), and the
general path (`s_k ∈ {6,7,127,129}`).

## 2. What was **not** exercised (explicitly out of this assignment's runs)

* **Interleaved independent contexts.** The `gx-ctx` design supports multiple
  contexts and per-context state buffers, but every run here used a single
  context. Cross-context isolation ("no accidental reuse of another
  conversation's state") is therefore *designed for, not demonstrated*.
* **Multi-layer offsets.** All cases used `nlin = 1`; per-layer state offset
  arithmetic in a multi-layer persistent buffer remains untested (it was
  already listed as untested in R003.F.4C.1 §4).
* **Failure recovery, abort-with-recurrent-writes, and destroy ordering during
  an open command buffer.**
* **Dirty-state and ownership state-machine transitions** (`GX-REC-CPU`,
  `GX-REC-GPU`, `GX-REC-BOTH-CLEAN`, invalidate) beyond the ordinary
  upload/run/download path.
* **A connected multi-operation chain** (conv → delta → head-norm → gate →
  projection) — this requires the unqualified head-normalization step
  (`HEAD-NORMALIZATION.md`), so it was deliberately not assembled rather than
  assembled with an unqualified component.
* **State inspection / intervention taps** (`GX-TAP-SSM-*`) against GPU-resident
  intermediate data.

## 3. Consequence for integration

The DeltaNet component demonstrates single-context, single-layer persistent
state with exact results, including irregular chunking and reset. Before
production adoption, R003.F.4C.3 must add: (i) a two-context interleaved test
with distinct fixture states, (ii) a two-layer offset test, (iii) a fault
injection on the encode path, and (iv) the taps/inspection boundary test —
these are listed with concrete acceptance criteria in `R003F4C3-HANDOFF.md`.

## 4. Ownership and observability invariant to preserve

The harness deliberately keeps Forth in control of state ownership: uploads and
downloads are explicit Forth calls (`gx-rec-upload-from-cpu`,
`gx-rec-download-to-cpu`), and the GPU is never allowed to read a CPU-side
state buffer implicitly. Any future connected chain must keep that invariant,
plus the intervention boundary: a researcher's replaced operation or
observation hook must be able to intervene between *any* two operations, which
means GPU-resident state must be downloadable at a tap without silently
replacing the executed operation.
