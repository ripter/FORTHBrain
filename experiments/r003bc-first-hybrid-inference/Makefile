# R003.B/C experimental Metal projection and hybrid inference.
EXP_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(EXP_DIR)/../..)
BUILD := $(ROOT)/build/tmp/r003bc
LIBDIR := $(ROOT)/build
METAL_LIB := $(LIBDIR)/libforthbrain_metal.dylib
NATIVE_SENTINEL := $(LIBDIR)/libforth_elementwise.dylib
GFORTH ?= $(shell command -v gforth-fast 2>/dev/null || command -v gforth 2>/dev/null || echo "$(HOME)/local/gforth-1.0.2/bin/gforth-fast")
CLANG ?= clang
PYTHON ?= python3
MODEL ?= $(wildcard $(HOME)/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf)
BACKEND ?= metal
MAX_NEW ?= 4
RUNS ?= 1
RELOAD ?= 0
SAMPLER ?= greedy
PROMPT ?= The capital of France is
LOGITS ?=
RUN_ENV = XDG_CACHE_HOME="$(BUILD)/cache" FORTHBRAIN_LIBDIR="$(LIBDIR)" \
	FORTHBRAIN_QWEN35_08B="$(MODEL)" FORTHBRAIN_MODELS_DIR="$(dir $(MODEL))"
PROBE_ENV = $(RUN_ENV) R003_BACKEND="$(BACKEND)" R003_MAX_NEW="$(MAX_NEW)" \
	R003_RUNS="$(RUNS)" R003_RELOAD="$(RELOAD)" R003_SAMPLER="$(SAMPLER)" \
	R003_PROMPT="$(PROMPT)" R003_LOGITS="$(LOGITS)"

.PHONY: metal-build metal-chat inference-probe projection-bench projection-control projection-measure model-measure server-test test verify-archives verify-processes clean-own
metal-build: $(METAL_LIB) $(NATIVE_SENTINEL)
	@mkdir -p "$(BUILD)/cache" "$(BUILD)/pids" "$(LIBDIR)/models"
	@if [ -n "$(MODEL)" ] && [ -f "$(MODEL)" ]; then \
		ln -sfn "$(abspath $(MODEL))" "$(LIBDIR)/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"; \
	fi
	@echo "Metal and native CPU libraries are ready in $(LIBDIR)"

$(METAL_LIB): $(EXP_DIR)/metal/bridge.m
	@mkdir -p "$(LIBDIR)" "$(BUILD)/cache"
	$(CLANG) -dynamiclib -fobjc-arc -fmodules -Wall -Wextra -Werror \
		-mmacosx-version-min=11.0 -framework Foundation -framework Metal \
		-framework CoreFoundation -install_name "$(METAL_LIB)" -o "$(METAL_LIB)" "$<"

$(NATIVE_SENTINEL): $(ROOT)/bench/build-engine.sh
	cd "$(ROOT)" && FORTHBRAIN_GFORTH="$(GFORTH)" sh bench/build-engine.sh

metal-chat: metal-build
	@XDG_CACHE_HOME="$(BUILD)/cache" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) FORTHBRAIN_CONFIG=metal FORTHBRAIN_STATS=1 \
		FORTHBRAIN_WORKERS="$${FORTHBRAIN_WORKERS:-8}" \
		FORTHBRAIN_BATCH_SIZE="$${FORTHBRAIN_BATCH_SIZE:-8}" \
		$(GFORTH) $(EXP_DIR)/forth/chat.fs

inference-probe: metal-build
	@mkdir -p "$(BUILD)"
	@XDG_CACHE_HOME="$(BUILD)/cache" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(PROBE_ENV) $(GFORTH) $(EXP_DIR)/forth/inference-probe.fs

projection-bench: metal-build
	@XDG_CACHE_HOME="$(BUILD)/cache" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) R003_NEURAL_REPEATS="$${R003_NEURAL_REPEATS:-5}" \
		R003_NEURAL_MODE=all R003_NEURAL_CSV=1 R003_METAL_KERNEL=q8_0_projection_simd \
		$(GFORTH) $(EXP_DIR)/forth/projection-bench.fs

projection-control: metal-build
	@XDG_CACHE_HOME="$(BUILD)/cache" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) R003_NEURAL_REPEATS="$${R003_NEURAL_REPEATS:-5}" \
		R003_NEURAL_MODE=all R003_NEURAL_CSV=1 R003_METAL_KERNEL=q8_0_projection \
		$(GFORTH) $(EXP_DIR)/forth/projection-bench.fs

projection-measure: metal-build
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/run_projection_benchmarks.py

model-measure: metal-build
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/run_model_benchmarks.py
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/run_model_benchmarks.py --native-r002-only

server-test: metal-build
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/run_server_test.py

test: metal-build
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/run_focused_tests.py

verify-archives:
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/verify_archives.py

verify-processes:
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/verify_processes.py

clean-own: verify-processes
