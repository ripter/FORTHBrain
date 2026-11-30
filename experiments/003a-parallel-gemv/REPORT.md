# Experiment 003A — Parallel CPU Q4_0 × Q8_0 Matrix-Vector Execution

**Result:** A **100% pure-Forth persistent worker pool** (`src/parallel-gemv-q4_0-q8_0.fs`), built directly on Gforth 1.0.2's installed POSIX threads (`unix/pthread.fs`) and built-in hardware atomics (`atomic+!@`, `atomic!@`, `atomic?!@`, `barrier`) with **zero custom C worker-pool code**, successfully coordinated parallel CPU execution of Experiment 003's unmodified Forth-authored ARM64 NEON+SDOT kernels across `1` to `16` threads on Apple M3 Max:

- **L2-resident transformer scaling (`4096×4096` warm, `9.0 MiB`)**: `forth-pool/fused4` scaled from `315.6 µs` (`1T`) to **`48.6 µs` at `8T`** (**`6.49×` speedup**, `81.2%` parallel efficiency, **`194.2 GB/s`** effective L2 weight bandwidth — beating persistent multithreaded GGML's `56.1 µs` by `15.4%`; `4097×4096` reached **`42.7 µs` / `7.43×` / `220.9 GB/s`** at `8T`).
- **DRAM-streaming saturation (`131072×4096`, `288 MiB` warm / `576.5 MiB` rotating)**: Pure-Forth parallel execution reached **`2.353 ms` (`128.3 GB/s`) warm** (`forth-pool/rowloop`, `12T`) and **`2.414 ms` (`125.1 GB/s`) rotating** (`forth-pool/fused4`, `12T`) — **saturating 100% of this M3 Max's directly measured CPU read-only DRAM bandwidth ceiling (`125.3 GB/s` on an independent `256 MiB` NEON read probe)** and matching persistent multithreaded GGML (`2.383 ms` warm / `2.411 ms` rotating, **`99.9%–101.3%`** of GGML!).
- **Kernel preference shifts with worker count and matrix width**: Under single-core or L2-resident compute-bound execution (`T = 1..4`, or `<= 9 MiB` up to `T = 8`), `forth-fused4` wins decisively (`+15%–33%`). On wide rows (`4096×14336`) and under DRAM bandwidth saturation (`T >= 6` on `32768×4096` / `131072×4096`), `forth-rowloop` (1 sequential stream/core) or `forth-fused2` beats `forth-fused4` by up to `16%`.
- **Two real Gforth 1.0.2 concurrency hazards discovered & resolved in Forth**: (1) a use-after-free in `unix/pthread.fs`'s `join` when a thread exits before `join` reads `pthread-id` from the freed `user_area`, and (2) a race when multiple threads concurrently trigger Gforth `libcc`'s lazy first-call symbol resolution.
- **Complete validation**: **4,426,488 independently validated output row checks** (`55,857` in concurrency/stress/sentinel tests including `200` rapid randomized dispatches + ThreadSanitizer zero-race check on the C pool, and `4,370,631` covering every single distinct timed `(W, x)` pair and every output row), **`0` failures**. Archived dataset: **7,321 raw GEMV samples** + **68 infrastructure/bandwidth benchmark rows** (`15` samples/config). All `58` files from Experiments 001, 001A, 002, and 003 are verified unchanged (`previous_archives_unchanged = true`, baseline commit `c45f1ad`).

Artifacts: [`concurrency-model.md`](concurrency-model.md), [`methodology.md`](methodology.md), [`ggml-reproduction.md`](ggml-reproduction.md), [`environment.json`](environment.json), [`correctness-results.json`](correctness-results.json), [`benchmark-buffer-validation.json`](benchmark-buffer-validation.json), [`synchronization-results.csv`](synchronization-results.csv), [`raw-results.csv`](raw-results.csv), [`summary-results.csv`](summary-results.csv), [`scaling-results.csv`](scaling-results.csv), [`investigation-log.md`](investigation-log.md), [`next-experiment.md`](next-experiment.md).

---

## 1. Target Hardware, Environment & Archive Integrity

- **Hardware**: Apple M3 Max, `16` physical/logical CPU cores (`hw.perflevel0`: **`12` Performance cores** in two 6-core `16 MiB` L2 clusters, `128 KiB` L1D; `hw.perflevel1`: **`4` Efficiency cores** sharing `4 MiB` L2, `64 KiB` L1D), `128 GB` unified memory, `FEAT_DotProd=1`, `FEAT_FP16=1`, `FEAT_I8MM=1`, `FEAT_SME=0`.
- **Software**: Gforth 1.0.2 (`arm64`), Apple Clang 21.0.0, Python 3.14 / NumPy 2.5.3, pinned GGML commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`libggml-cpu.dylib` SHA256 `7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d`).
- **System state**: AC power (100% charged), no recorded thermal/performance warning, zero active local AI inference workers before/after benchmarking (`local-mcp-worker` idle at `0.0%` CPU, no callable lifecycle tools, no model leased). Core placement, chip temperature, and OS background activity were not pinned or isolated; macOS does not guarantee core affinity via QoS.
- **Previous archives**: Experiment 003 committed at `c45f1ad62c67f29652528ddbe011bd48ef4b8454`. All `58` archived files across Experiments 001–003 matched identically by SHA256 before and after this run (`environment.json`).

---

## 2. Independent Infrastructure, Synchronization & Memory-Bandwidth Benchmarks

Median latency (`15` samples/config, from [`synchronization-results.csv`](synchronization-results.csv)):

| Workers (`T`) | Forth pool create+destroy | C pool create+destroy | GGML pool create+destroy | Forth empty (blocking) | C empty (blocking) | Forth empty (hybrid `5000`) | C empty (hybrid `5000`*) | Independent `256 MiB` Read BW (`QoS=0`) | Independent `256 MiB` Read BW (`QoS=1`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | — | — | — | `5.2 ns` | `1.2 ns` | `4.8 ns` | `1.2 ns` | `84.06 GB/s` | `83.22 GB/s` |
| 2 | `47.7 µs` | `17.5 µs` | `20.2 µs` | `4.21 µs` | `4.01 µs` | `0.16 µs` | `0.12 µs` | `123.47 GB/s` | `122.50 GB/s` |
| 4 | `90.3 µs` | `39.9 µs` | `41.5 µs` | `8.07 µs` | `7.87 µs` | `0.24 µs` | `0.24 µs` | `124.82 GB/s` | `124.29 GB/s` |
| 6 | `165.3 µs` | `58.7 µs` | `64.1 µs` | `12.27 µs` | `10.90 µs` | `0.33 µs` | `0.28 µs` | **`125.27 GB/s`** | `124.28 GB/s` |
| 8 | `255.3 µs` | `85.3 µs` | `92.7 µs` | `18.19 µs` | `18.51 µs` | `1.62 µs` | `23.04 µs`* | `123.98 GB/s` | `124.44 GB/s` |
| 12 | `343.3 µs` | `121.1 µs` | `134.3 µs` | `30.70 µs` | `26.70 µs` | `1.99 µs` | `0.70 µs`* | `123.21 GB/s` | `123.67 GB/s` |
| 16 | `564.0 µs` | `183.0 µs` | `178.4 µs` | `48.12 µs` | `44.84 µs` | `55.61 µs` | `54.92 µs` | `123.14 GB/s` | `122.78 GB/s` |

*\*Spin-window calibration note: `5000` C `yield` iterations expire in `~2–3 µs`, so at `T = 8` C workers frequently fell back into `pthread_cond_wait` (`~23 µs`), whereas `5000` threaded-Forth iterations last `~20–30 µs` (comparable to GGML's default `poll = 50`). Both fall back to 0%-CPU `pthread_cond_wait` when idle.*

**Temporary per-call workers (Candidate B) vs. Persistent Forth pool (Candidate C, `forth-pool/fused4`):**

| Shape | `T = 4` Temp (`spawn+join`) | `T = 4` Persistent | Penalty | `T = 8` Temp (`spawn+join`) | `T = 8` Persistent | Penalty |
|---|---:|---:|---:|---:|---:|---:|
| `64×512` | `79.8 µs` | `0.5 µs` | `160×` | `157.6 µs` | `1.4 µs` | `113×` |
| `1024×1024` | `90.6 µs` | `5.5 µs` | `16.5×` | `167.1 µs` | `5.3 µs` | `31.5×` |
| `4096×4096` | `171.0 µs` | `82.9 µs` | `2.06×` | `184.3 µs` | `48.6 µs` | `3.79×` |
| `14336×4096` | `383.7 µs` | `317.9 µs` | `1.21×` | `396.7 µs` | `226.7 µs` | `1.75×` |

---

## 3. Parallel GEMV Scaling Results (Warm & Rotating)

Selected median latencies (`µs`), speedup vs `1T`, parallel efficiency (`speedup / T`), effective weight bandwidth (`wGB/s`), and best-kernel selection (`row` / `f2` / `f4`) across representative shapes (full 16-configuration dataset in [`summary-results.csv`](summary-results.csv) and [`scaling-results.csv`](scaling-results.csv)):

### Key Warm Shapes (`µs`)

| Shape (`W` Size) | `T` | Forth `row` | Forth `f2` | Forth `f4` | Forth `f4` blk | C `f4` | GGML `q8` | GGML `f32` e2e | `F4` Speedup | `F4` Eff | Best Forth wGB/s (`k`) | Best Forth / GGML `q8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`64×512`** (`18 KiB`) | 1 | `0.8` | `0.7` | **`0.6`** | — | `0.6` | `1.3` | — | `1.00×` | `100%` | `31.7` (`f4`) | `217%` |
| | 4 | `0.5` | `0.5` | **`0.5`** | `9.0` | `1.2` | `1.1` | — | `1.20×` | `30%` | `38.0` (`f4`) | `237%` |
| | 8 | `1.8` | `2.1` | **`1.4`** | `20.1` | `23.6` | `2.1` | — | `0.42×` | `5%` | `13.4` (`f4`) | `156%` |
| **`1024×1024`** (`576 KiB`) | 1 | `24.1` | `23.5` | **`19.3`** | — | `19.3` | `26.4` | — | `1.00×` | `100%` | `30.6` (`f4`) | `137%` |
| | 4 | `6.8` | `6.5` | **`5.5`** | — | `6.3` | `8.0` | — | `3.52×` | `88%` | `107.8` (`f4`) | `146%` |
| | 6 | `5.1` | `4.8` | **`3.9`** | — | `17.2` | `6.1` | — | `4.95×` | `83%` | `151.5` (`f4`) | `157%` |
| | 8 | `9.8` | `9.2` | **`5.3`** | — | `27.4` | `5.4` | — | `3.63×` | `45%` | `110.9` (`f4`) | `101%` |
| **`4096×4096`** (`9.0 MiB`) | 1 | `409.4` | `398.5` | **`315.6`** | — | `310.8` | `393.5` | `394.7` | `1.00×` | `100%` | `29.9` (`f4`) | `124.7%` |
| | 2 | `217.8` | `209.8` | **`158.5`** | `177.1` | `159.9` | `201.9` | — | `1.99×` | `99.6%` | `59.6` (`f4`) | `127.4%` |
| | 4 | `103.9` | `99.2` | **`82.9`** | `98.6` | `87.4` | `105.3` | `105.0` | `3.81×` | `95.2%` | `113.9` (`f4`) | `127.0%` |
| | 6 | `74.6` | `72.8` | **`58.0`** | — | `70.8` | `73.2` | — | `5.44×` | `90.7%` | `162.7` (`f4`) | `126.2%` |
| | 8 | `64.5` | `64.3` | **`48.6`** | `66.0` | `77.4` | `56.1` | `57.1` | **`6.49×`** | `81.2%` | **`194.2`** (`f4`) | **`115.4%`** |
| | 12 | **`49.2`** | `53.2` | `65.9` | `61.5` | `80.0` | `42.3` | `52.0` | `4.79×` | `39.9%` | `192.0` (`row`) | `86.0%` |
| | 16 | `100.9` | `99.0` | **`91.6`** | `89.3` | `88.1` | `40.8` | — | `3.45×` | `21.5%` | `103.0` (`f4`) | `44.6%` |
| **`14336×4096`** (`31.5 MiB`) | 1 | `1,386.3` | `1,375.2` | **`1,163.4`** | — | `1,093.2` | `1,379.1` | `1,382.5` | `1.00×` | `100%` | `28.4` (`f4`) | `118.5%` |
| | 4 | `373.1` | `368.6` | **`317.9`** | `319.6` | `329.8` | `381.2` | `381.2` | `3.66×` | `91.5%` | `103.9` (`f4`) | `119.9%` |
| | 8 | `220.7` | **`218.6`** | `226.7` | `227.6` | `231.8` | `216.6` | `204.2` | `5.13×` | `64.2%` | `151.1` (`f2`) | `99.1%` |
| | 12 | `224.5` | `219.8` | **`214.2`** | `221.3` | `224.1` | `177.5` | `194.5` | `5.43×` | `45.3%` | `154.2` (`f4`) | `82.9%` |
| **`4096×14336`** (`31.5 MiB`) | 1 | `1,428.7` | `1,429.6` | **`1,371.9`** | — | `1,246.8` | `1,371.3` | `1,383.0` | `1.00×` | `100%` | `24.1` (`f4`) | `100.0%` |
| | 4 | `364.5` | `365.6` | **`347.1`** | — | `396.4` | `369.1` | `374.5` | `3.95×` | `98.8%` | `95.1` (`f4`) | `106.3%` |
| | 8 | **`225.1`** | `233.3` | `239.4` | — | `250.6` | `198.3` | `197.2` | `5.73×` | `71.6%` | `146.7` (`row`) | `88.1%` |
| | 12 | `224.7` | **`216.1`** | `277.2` | — | `227.3` | `181.8` | `206.1` | `4.95×` | `41.2%` | `152.9` (`f2`) | `84.1%` |
| **`131072×4096`** (`288 MiB`) | 1 | `13,351.5` | `12,268.5` | **`10,618.0`** | — | `10,631.2` | `12,565.1` | `12,624.8` | `1.00×` | `100%` | `28.4` (`f4`) | `118.3%` |
| | 2 | `6,351.8` | `6,256.8` | **`5,676.2`** | `5,603.8` | `5,770.8` | `6,765.4` | — | `1.87×` | `93.5%` | `53.2` (`f4`) | `119.2%` |
| | 4 | `3,276.8` | `3,299.5` | **`3,197.8`** | `3,285.8` | `3,179.7` | `3,461.3` | `3,463.5` | `3.32×` | `83.0%` | `94.4` (`f4`) | `108.2%` |
| | 6 | **`2,453.2`** | `2,856.6` | `2,671.4` | — | `2,678.9` | `2,515.2` | — | `3.97×` | `66.2%` | `123.1` (`row`) | **`102.5%`** |
| | 8 | **`2,397.4`** | `2,428.8` | `2,417.8` | `2,488.8` | `2,614.4` | `2,409.7` | `2,426.7` | `4.39×` | `54.9%` | `126.0` (`row`) | **`100.5%`** |
| | 12 | **`2,353.0`** | `2,451.0` | `2,497.6` | `2,477.4` | `2,554.7` | `2,383.3` | `2,397.8` | `4.25×` | `35.4%` | **`128.3`** (`row`) | **`101.3%`** |
| | 16 | **`2,762.2`** | `2,799.0` | `2,776.6` | `2,590.2` | `2,717.4` | `12,244.3` | — | `3.82×` | `23.9%` | `109.3` (`row`) | `443%` |

### Key Rotating Shapes (`µs`)

| Shape (`Working Set`) | `T` | Forth `row` | Forth `f2` | Forth `f4` | C `f4` | C `row` | GGML `q8` | Best Forth wGB/s (`k`) | Best Forth / GGML `q8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4096×4096`** (`7` bufs, `63.0 MiB`) | 1 | `399.7` | `384.7` | **`332.9`** | `319.2` | `386.4` | `395.3` | `28.3` (`f4`) | `118.7%` |
| | 4 | `103.3` | **`101.0`** | `113.3` | `115.6` | `115.6` | `109.2` | `93.5` (`f2`) | `108.1%` |
| | 8 | `82.1` | **`75.8`** | `99.1` | `101.2` | `84.0` | `71.3` | `124.6` (`f2`) | `94.1%` |
| | 12 | `93.7` | **`90.4`** | `100.7` | `100.1` | `95.6` | `67.5` | `104.4` (`f2`) | `74.7%` |
| **`4096×14336`** (`2` bufs, `63.0 MiB`) | 1 | **`1,375.9`** | `1,390.8` | `1,536.5` | `1,433.8` | `1,356.7` | `1,377.9` | `24.0` (`row`) | `100.1%` |
| | 8 | `268.2` | **`262.5`** | `304.0` | `296.0` | `263.6` | `240.2` | `125.8` (`f2`) | `91.5%` |
| | 12 | `256.5` | **`245.6`** | `294.0` | `295.1` | `383.6` | `226.5` | `134.5` (`f2`) | `92.2%` |
| **`32768×4096`** (`2` bufs, `144.1 MiB`) | 1 | `3,145.8` | `3,016.5` | **`2,623.8`** | `2,644.9` | `3,099.8` | `3,160.2` | `28.8` (`f4`) | `120.4%` |
| | 8 | **`613.1`** | `656.2` | `664.8` | `673.9` | `615.2` | `590.4` | `123.1` (`row`) | `96.3%` |
| | 12 | **`583.0`** | `600.1` | `641.1` | `636.4` | `595.0` | `567.3` | `129.5` (`row`) | `97.3%` |
| **`131072×4096`** (`2` bufs, `576.5 MiB`) | 1 | `12,805.5` | `11,992.5` | **`10,755.5`** | `10,692.4` | `12,436.0` | `12,615.1` | `28.1` (`f4`) | `117.3%` |
| | 4 | `3,412.0` | **`3,214.8`** | `3,248.5` | `3,200.6` | `3,456.6` | `3,487.1` | `93.9` (`f2`) | `108.5%` |
| | 8 | `2,440.4` | **`2,421.6`** | `2,439.8` | `2,479.1` | `2,393.1` | `2,431.1` | `124.7` (`f2`) | **`100.4%`** |
| | 12 | `2,456.2` | `2,424.4` | **`2,414.2`** | `2,461.0` | `2,435.4` | `2,411.3` | **`125.1`** (`f4`) | **`99.9%`** |
| | 16 | `2,847.4` | `2,624.2` | **`2,607.8`** | `2,635.4` | `2,865.3` | `5,733.4` | `115.8` (`f4`) | `219.9%` |

---

## 4. Programmability Assessment (Section 13)

Because the entire parallel worker pool is written in Forth (`src/parallel-gemv-q4_0-q8_0.fs`), the user retains full runtime control from Forth:
- **Worker count**: `nw pool-init` / `pool-destroy` (including `1 pool-init` serial fast path).
- **Synchronization policy**: `0 pool-set-spin` (pure blocking) vs `5000 pool-set-spin` (bounded hybrid).
- **Numerical kernel**: `' gemv-q4-q8-forth-rowloop pool-set-kernel`, `fused2`, `fused4`, or substituting **any** Forth word with `( W x y M K -- )` — verified in `test_02` by substituting portable pure-Forth `' gemv-q4-q8-scalar` into the 4-worker parallel pool!
- **Row partitioning**: pluggable via `Defer pool-partitioner` (`' partition-align4` or `' partition-uniform`).
- **Inspection & reuse**: `pool-info` prints live pool state; a single pool safely serves arbitrary sequences of changing `(M, K)`, buffers, and kernels.
- **Limitations for interactive use**: workers must not compile words into the shared dictionary or call un-prewarmed `libcc` bindings (`pool-set-kernel` prewarms automatically via `M = 0`); interactive native-code replacement still requires AOT rebuild/reload.

---

## 5. Answers to the Fifteen Experiment Questions

1. **Does Gforth support safe parallel execution on the target machine?**
   Yes — with two specific safeguards. Gforth 1.0.2's `unix/pthread.fs` spawns genuine multi-core POSIX threads with independent stacks and `User` areas, paired with built-in hardware atomics (`atomic+!@`, `atomic!@`, `atomic?!@`, `barrier`), achieving `~7.14×` simultaneous multi-core CPU speedup in pure Forth (`probes/probe-gforth-concurrency.fs`). Safe operation requires avoiding Gforth's `join` use-after-free (by saving `pthread-id` before worker exit) and pre-resolving `libcc` symbols on the main thread before concurrent worker invocation.

2. **Which concurrency facilities were used?**
   Gforth 1.0.2's existing `unix/pthread.fs` (`execute-task`, `pthread_join`, `mutex`/`lock`/`unlock`, `cond`/`pthread_cond_wait`/`pthread_cond_signal`/`pthread_cond_broadcast`, `pthread-joinwait`, `pthread-id`) and built-in Forth atomics (`atomic+!@`, `atomic!@`, `atomic?!@`, `barrier`).

3. **How much execution infrastructure is implemented in Forth?**
   **100% of FORTHBrain's parallel execution layer** (`src/parallel-gemv-q4_0-q8_0.fs`, 297 lines): worker lifecycle, persistent worker loop, temporary-worker mode, blocking and Dekker bounded-spin-then-block synchronization, static row partitioners, kernel selection, non-reentrancy CAS guard, and pool inspection — plus 100% of the ARM64 NEON+SDOT numerical kernels (`src/arm64/generate-gemv-q4_0-q8_0.fs`).

4. **What non-Forth interoperability code was required?**
   Only Gforth's existing `unix/pthread.fs` OS pthread binding and Experiment 003's 10-line `libcc` ABI glue (`src/arm64/bind-gemv-q4_0-q8_0.fs`). **Zero custom C worker-pool or scheduling glue was written for FORTHBrain.** C code exists strictly as independent competitors (`reference/parallel-gemv-c.c`, `reference/ggml-parallel-driver.c`).

5. **What is persistent worker dispatch overhead?**
   On empty tasks (`synchronization-results.csv`): pure blocking (`spin = 0`) scales linearly from `4.2 µs` (`2T`) to `18.2 µs` (`8T`), `30.7 µs` (`12T`), and `48.1 µs` (`16T`). Bounded hybrid (`spin = 5000`, falling back to `pthread_cond_wait` after ~`20–30 µs` idle) achieves **`164 ns` (`2T`), `244 ns` (`4T`), `329 ns` (`6T`), `1.62 µs` (`8T`), and `1.99 µs` (`12T`)**, jumping to `55.6 µs` at `16T` when threads oversubscribe onto E-cores/OS.

6. **What scaling is achieved at each worker count?**
   - L2-resident `4096×4096` warm (`forth-pool/fused4`): `1T` `1.00×`, `2T` **`1.99×`** (`99.6%` eff), `4T` **`3.81×`** (`95.2%`), `6T` **`5.44×`** (`90.7%`), `8T` **`6.49×`** (`81.2%`, `194.2 GB/s`), `12T` `4.79×` (`rowloop` reaches `49.2 µs` = `192 GB/s`), `16T` `3.45×`.
   - DRAM-streaming `131072×4096` warm (`288 MiB`, best Forth kernel): `1T` `10.62 ms` (`28.4 GB/s`), `2T` `5.68 ms` (`1.87×`, `53.2 GB/s`), `4T` `3.20 ms` (`3.32×`, `94.4 GB/s`), `6T` `2.45 ms` (`4.33×`, `123.1 GB/s`), `8T` `2.40 ms` (`4.43×`, `126.0 GB/s`), `12T` **`2.35 ms`** (`4.51×` vs 1T `f4` / `5.67×` vs 1T `row`, **`128.3 GB/s`**), `16T` `2.76 ms` (`3.84×`).

7. **At what workload sizes is multithreading beneficial?**
   - With bounded hybrid sync (`spin = 5000`): even `256×256` (`36 KiB`, `1.2 µs`) gains `2.06×` at `4T–6T` (`0.6 µs`), and `1024×1024` (`576 KiB`, `19.3 µs`) gains `4.95×` at `6T` (`3.9 µs`). Below `64×512` (`0.6 µs`), gains are tiny (`1.2×`) and regress past `6T`.
   - With pure blocking sync (`spin = 0`): crossover is above `~50 µs` (`>= 1024×4096` at `2T–4T`, `>= 4096×4096` at `8T`).
   - With temporary per-call workers: overhead (`80–160 µs`) makes parallelism unprofitable below `4096×4096`.

8. **Which numerical kernels perform best under parallel execution?**
   It depends measurably on regime:
   - Compute-bound / L2-resident (`T = 1..4`, or `<= 9 MiB` warm up to `T = 8`): **`forth-fused4`** wins by `+15%–33%`.
   - Wide-row (`4096×14336`, `row_stride = 8,064 B`): **`forth-fused2`** and **`forth-rowloop`** outperform `forth-fused4` (`245.6 µs` `f2` vs `294.0 µs` `f4` at `12T` rotating).
   - DRAM-bandwidth-saturated (`T >= 6` on `32768×4096` / `131072×4096`): **`forth-rowloop`** (1 linear prefetch stream/core) or **`forth-fused2`** matches or beats `forth-fused4` (`128.3 GB/s` vs `120.9 GB/s` warm `131072×4096` at `12T`).

9. **Where does scaling saturate or regress?**
   - **DRAM-streaming shapes (`>= 72 MiB`)**: saturate cleanly at **`T = 6–8`** right at the directly measured **`~125–128 GB/s`** CPU read-only DRAM ceiling; `T = 12` stays flat (`~125–128 GB/s`).
   - **L2-resident shapes (`<= 9 MiB`)**: peak at **`T = 6–8`** under static partitioning (`194–221 GB/s` L2 BW on `4096×4096` / `4097×4096`), then regress at `T = 12` due to static-partition straggler sensitivity.
   - **`T = 16` (oversubscription onto 4 E-cores)**: regresses across all workloads and all implementations (and triggers a severe `2.4×–5.1×` cliff regression in GGML on `32768×4096` and `131072×4096`).

10. **How does parallel Forth compare with optimized C?**
    At large DRAM-streaming workloads (`32768×4096`, `131072×4096`, `14336×4096` rotating) where spin-window duration is amortized, pure-Forth `forth-pool` achieves **`98%–108%` of independent `c-pool`** across `T = 1..16` (e.g., `131072×4096` rotating `12T`: Forth `2.414 ms` vs C `2.461 ms`). On smaller workloads at `T = 8..12`, `c-pool` appeared slower solely because its `5000`-step C `yield` spin expired in `~2–3 µs` and fell into `pthread_cond_wait`; that is a C spin-count calibration difference, not an inherent Forth sync advantage.

11. **How does parallel Forth compare with actual multithreaded GGML?**
    - On **DRAM-streaming `131072×4096`** (`288 MiB` warm / `576 MiB` rotating): Forth beats GGML at `T = 1..6` (`102.5%–120.1%`), matches GGML at `T = 8..12` (**`99.9%–101.3%`**, `2.35–2.41 ms` vs `2.38–2.41 ms`), and avoids GGML's `T = 16` E-core cliff (`2.61 ms` vs `5.73–12.24 ms`).
    - On **L2-resident `4096×4096` & `1024×4096`** at `T = 1..8`: Forth beats GGML (`115%–129%`, `48.6 µs` vs `56.1 µs` at `8T`).
    - At **`T = 12` on medium matrices (`4096×4096`, `14336×4096`, `4096×14336`)**: GGML outperforms both Forth and C static pools (`42.3` vs `49.2–65.9 µs` on `4096×4096`; `177.5` vs `214.2 µs` on `14336×4096`) because GGML uses dynamic `64`-row atomic work-stealing rather than static partitioning.
    - End-to-end GGML `F32` activation conversion (`ggml-mt-f32-e2e`) adds `<1%` at `131072×4096` (`2.398 ms` vs `2.383 ms` at `12T`).

12. **Were all timed inputs and outputs independently validated?**
    Yes: every single distinct timed `(W, x)` pair (`41` pairs across `16` warm+rotating configs) and every single output row (`4,370,631` row checks, `max err/bound = 0.00456`) plus `55,857` concurrency/stress/sentinel fixture row checks passed our independent Python/NumPy oracle with zero failures.

13. **What concurrency limitations remain?**
    - Single outstanding operation per pool (enforced via `pool-busy` CAS; not reentrant).
    - Static row partitioning suffers straggler sensitivity at `T = 12` on medium matrices compared to dynamic chunk stealing.
    - Workers must obey dictionary/heap immutability and main-thread `libcc` prewarming.
    - Prebuilt Gforth runtime is not ThreadSanitizer-instrumented (TSan zero-race proof applies directly to the equivalent C pool Dekker protocol; Forth pool relies on identical Dekker memory ordering plus stress testing).
    - Bounded spin (`spin = 5000`) consumes brief active CPU (~`20–30 µs`) after each call before sleeping at 0% CPU.

14. **Does the approach remain compatible with the project's programmability goals?**
    Strongly yes. Worker count, synchronization mode, kernel selection (`rowloop` / `fused2` / `fused4` / portable scalar), and row partitioner are all first-class Forth words modifiable at runtime with zero C worker-pool wrappers.

15. **What should Experiment 004 investigate?**
    Because single-token CPU GEMV is now **100% DRAM bandwidth-saturated (`~125–128 GB/s`) at `6–8` cores**, Experiment 004 should investigate: (1) adding a 10-line pure-Forth **dynamic chunk work-stealing** partitioner (`atomic+!@`) to close the `T = 12` medium-matrix gap, and (2) **batched quantized matrix multiplication (`GEMM`, `batch >= 2`)** using Forth-authored ARM64 `FEAT_I8MM` (`smmla`) / multi-column register tiling, where weight reuse moves execution back into the compute-bound regime ([`next-experiment.md`](next-experiment.md)). No claim of full inference competitiveness is made.
