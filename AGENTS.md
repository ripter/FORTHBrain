# FORTHBrain research rules

Keep portable numerical kernels in Forth. Forth-authored assembly or machine code is allowed; C/C++ numerical implementations are independent competitors only. Python is for independent validation and orchestration. Identify and separate minimal interoperability infrastructure. Do not wrap a C kernel as a Forth kernel, fork Gforth, or implement a compiler. Preserve raw measurements and failed attempts; never relax correctness for a candidate. Compare identical input buffers, numerical modes, cache conditions, and threading. This repository is Experiment 001, not an inference engine. No GPU, model loader, Brainware, or general tensor library.

Do not use Claude/Anthropic models for this project. Local model advisors, if available, must not run concurrently with timing and must not alter correctness criteria or other users' services.
