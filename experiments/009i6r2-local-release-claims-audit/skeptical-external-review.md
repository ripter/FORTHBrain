# 009I.6.R2 — Skeptical External Review

**Prompt answered:** "If I encountered FORTHBrain on GitHub or r/Forth as an outside
developer, what questions or objections would I raise?" Written from that perspective,
separating legitimate technical objections from personal preference, with the documentation
response each deserves.

## 1. "Benchmark fairness — you're comparing against a strawman llama.cpp."

**Legitimate objection, partially addressed.** The archived comparison is careful (same
model file, same 55 token IDs, same day, both repack modes, conservative decode
convention), but an outsider will immediately ask:

- *Why 10 threads?* Your own 009I.4A data shows llama.cpp decode peaking at 12 threads,
  and W3 prefill was still scaling at 10 — you never showed llama.cpp at its best.
  **Response:** the claim is stated "at 10 threads for both engines", which is fair as
  far as it goes; but 011A should either sweep llama.cpp threads for the W3 prompt or
  keep the qualifier impossible to miss. Do not publish "2.2× faster than llama.cpp"
  without "at 10 CPU threads".
- *Why a November llama.cpp build?* The pinned commit is ~3.5 weeks old at measurement
  time and llama.cpp moves fast. **Response:** disclose the commit and date; offer to
  re-run against a current revision before release (the driver is archived).
- *55 tokens?* That's a chat-message-length prompt, not a real workload. **Response:**
  correct — the claim is explicitly single-prompt-length. The 185-token card point shows
  FORTHBrain holding ~18 tok/s, but llama.cpp was not measured there. Publish the range
  as "short-prompt (55-token) prefill" and nothing more.
- *What about the models where you're slower?* On 0.8B, llama.cpp is ~3.4× faster on
  prefill. **Response:** this must be stated in the same breath as the 27B win. The
  archive (H4/U1) already says so; the public page must too.

**Preference, not objection:** "benchmarks on one host prove nothing." True in general;
the project already frames everything as one-host results. Acceptable for a preview.

## 2. "'Written in Forth' — really? There's C in your build chain."

**Legitimate objection with a honest answer.** Gforth is the runtime; `libcc` generates C
ABI wrappers compiled by clang at runtime; the kernels are ARM64 assembly *emitted* by
Forth generators; research competitors are C. None of this is disqualifying, but the
short slogan invites the gotcha. **Response:** publish the precise one-liner — "written
in Forth on Gforth, with Forth-generated native ARM64 kernels and runtime-generated C ABI
glue" — and keep "no llama.cpp runtime dependency" (which is fully true and verifiable
from the source). The r/Forth audience will actually respect the assembly generators more
than the slogan; lead with what's demonstrable (`/ops`, the generators in `src/arm64/`).

## 3. "Reproducibility — can I run any of this?"

**Legitimate objection, currently the weakest area.** As of HEAD: no Gforth install
instructions (RB-2), no-build paths fail (RB-1), tests are developer-path-bound (RB-3),
the activation example is broken (RB-4), the engine-only build is undocumented (RB-5),
and the two Qwen models used in every headline have no download source. An outsider
cannot reproduce a single headline number today. **Response:** fix RB-1…RB-5 and X3
before preview, and ship the fresh-clone verification script as a release gate. Until
then, any "reproducible research" wording is aspirational. The *archives themselves* are
genuinely good — raw logs, host snapshots, negative results, errata — and should be
presented as such; the reproducibility gap is in the entry path, not the record.

## 4. "Numerical correctness — bit-identical to what, exactly?"

**Legitimate objection, well-defended if worded carefully.** The within-engine parity
evidence is strong (598 cases, independent Python reference, adversarial differential
check, 52 complete-logit comparisons, negative injections). The overreach risk is saying
"numerically equivalent to llama.cpp". **Response:** state the two scopes separately —
bit-identical to FORTHBrain's own portable contract (strong evidence); bounded greedy
token sequences matched against pinned llama.cpp (13/55-token prompts). Never fuse them.

## 5. "Only three models, one of which I can't download."

**Legitimate objection.** Three qualified configurations, two without acquisition
sources, one architecture family (`qwen35`) shared by two of them, and a 27B that runs a
text trunk only. **Response:** the supported-model matrix is honest and per-configuration;
keep it prominent, fix the acquisition gap (X3), and never imply family-wide support.
For a preview this breadth is acceptable *if labeled* "early developer preview: three
qualified configurations".

## 6. "AI-assisted development — who wrote this?"

**Legitimate question; the project's answer is unusually good.** Reports record which
model did the work (Gemini 4 Neon/Carbon, MiniMax-M4), independent reviews are separate
assignments, errata retract previous agents' claims, and contaminated benchmarks are
preserved *and discredited*. Commit metadata, however, shows 203 commits under the owner's
identity (with a Gmail address) and 2 under a MiniMax identity — an outsider will notice
the discrepancy between "AI-built" and the author field. **Response:** owner decision on
metadata (no history rewrite without authorization); a short "how this project is built"
note in the release docs turning the disclosure practice into a feature would defuse the
objection better than silence.

## 7. "The research archive is 127 MiB of logs — how do I navigate it?"

**Preference, with a real kernel.** The archive's completeness is a strength, but a
newcomer needs a map: which claims are current, which are superseded (009I.5C
contamination, R002 retractions, 008 activation errata, 009I.4D hardware line), and where
the live evidence is. **Response:** the 011A "superseded results and corrections" index
(previously recommended) is the right fix; also consider a top-level `STATUS.md` listing
current vs superseded headline numbers.

## 8. "Is the 'programmable neural computer' thing real or marketing?"

**Legitimate objection with a strong answer.** Activation observation/intervention/restoration
is implemented and tested (`src/act-probe.fs`; feasibility probe: +5.0 intervention
changes 151,361 of 196,608 logit bytes, restore is bit-exact); operations are replaceable
at runtime; the engine is embeddable without the CLI. What is *not* real: "sentiment
neuron", semantic control, Brainware, learning. **Response:** demonstrate it (Demo C with
the fixed example), state the 008 errata boundary in the same paragraph, and let the
"unconditional output-label logit bias" finding stand on its own — it's honest and
interesting.

## 9. "How is this different from llama.cpp/Ollama/Whisper.cpp?"

**Legitimate objection; the answer exists but is not yet the headline.** FORTHBrain is
not trying to be a fast general inference engine (it loses to llama.cpp on small models);
it is an inspectable, programmable, Forth-hosted neural computation platform where LLM
inference is the first application. The differentiators — runtime operation substitution,
activation intervention, portable-vs-native contract testing, embeddability — are real but
invisible unless demonstrated. **Response:** lead the preview with the programmability
demos, keep performance claims strictly qualified, and state plainly where FORTHBrain is
slower (0.8B prefill, portable mode).

## 10. Overall external impression the documentation should engineer

A skeptical but fair outsider should finish with: "the claims are narrowly stated and
the evidence is archived; the entry path is rough; the programmability story is real."
Every qualification in this audit exists to make that sentence true. The single biggest
reputation risk is not any false claim — it is a newcomer hitting RB-1 on first run and
concluding the whole repository is broken before reading anything.