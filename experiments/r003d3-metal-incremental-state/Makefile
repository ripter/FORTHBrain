# R003.D.3 incremental Metal state reuse.
EXP_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(EXP_DIR)/../..)
BUILD := $(ROOT)/build/tmp/r003d3
CACHE := $(ROOT)/build/cache
LIBDIR := $(ROOT)/build
METAL_LIB := $(LIBDIR)/libforthbrain_metal.dylib
NATIVE_SENTINEL := $(LIBDIR)/libforth_elementwise.dylib
GFORTH ?= $(shell command -v gforth-fast 2>/dev/null || command -v gforth 2>/dev/null || echo "$(HOME)/local/gforth-1.0.2/bin/gforth-fast")
CLANG ?= clang
PYTHON ?= python3
MODEL ?= $(wildcard $(HOME)/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf)
METAL_MODE ?= grouped
METAL_BATCH ?= 16
METAL_REUSE ?= on
METAL_CHAT_SERIALIZER ?=
RUN_ENV = TMPDIR="$(BUILD)" XDG_CACHE_HOME="$(CACHE)" FORTHBRAIN_LIBDIR="$(LIBDIR)" \
	FORTHBRAIN_QWEN35_08B="$(MODEL)" FORTHBRAIN_MODELS_DIR="$(dir $(MODEL))" \
	FORTHBRAIN_METAL_MODE="$(METAL_MODE)"

.PHONY: metal-build metal-chat metal-compare group-bridge-test batch-contract-test
metal-build: $(METAL_LIB) $(NATIVE_SENTINEL)
	@mkdir -p "$(BUILD)/pids" "$(CACHE)" "$(LIBDIR)/models"
	@if [ -n "$(MODEL)" ] && [ -f "$(MODEL)" ]; then \
		ln -sfn "$(abspath $(MODEL))" "$(LIBDIR)/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"; \
	fi
	@echo "R003.D.3 Metal and native CPU libraries are ready in $(LIBDIR)"

$(METAL_LIB): $(EXP_DIR)/metal/bridge.m
	@mkdir -p "$(LIBDIR)" "$(CACHE)/clang-modules"
	$(CLANG) -dynamiclib -fobjc-arc -fmodules -fmodules-cache-path="$(CACHE)/clang-modules" -Wall -Wextra -Werror \
		-mmacosx-version-min=11.0 -framework Foundation -framework Metal \
		-framework CoreFoundation -install_name "$(METAL_LIB)" -o "$(METAL_LIB)" "$<"

$(NATIVE_SENTINEL): $(ROOT)/bench/build-engine.sh
	cd "$(ROOT)" && FORTHBRAIN_GFORTH="$(GFORTH)" sh bench/build-engine.sh

metal-chat: metal-build
	@TMPDIR="$(BUILD)" XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) FORTHBRAIN_CONFIG=metal FORTHBRAIN_STATS=1 \
		FORTHBRAIN_WORKERS="$${FORTHBRAIN_WORKERS:-8}" \
		FORTHBRAIN_BATCH_SIZE="$${FORTHBRAIN_BATCH_SIZE:-$(METAL_BATCH)}" \
		FORTHBRAIN_STATE_REUSE="$${FORTHBRAIN_STATE_REUSE:-$(METAL_REUSE)}" \
		$(if $(strip $(METAL_CHAT_SERIALIZER)),FORTHBRAIN_CHAT_SERIALIZER="$(strip $(METAL_CHAT_SERIALIZER))",) \
		$(GFORTH) $(EXP_DIR)/forth/chat.fs

group-bridge-test: metal-build
	@mkdir -p "$(BUILD)/pids" "$(CACHE)"
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/group-bridge-test.fs
	@for phase in group_command group_encoder group_encode group_commit group_wait group_gpu_error; do \
		echo "--- fault $$phase ---"; \
		cd "$(ROOT)" && $(RUN_ENV) FORTHBRAIN_METAL_FAIL="$$phase" $(GFORTH) $(EXP_DIR)/forth/group-bridge-test.fs || exit 1; \
	done

batch-contract-test: metal-build
	@mkdir -p "$(BUILD)/pids" "$(CACHE)"
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/batch-contract-test.fs

metal-compare: metal-build
	@mkdir -p "$(BUILD)/pids" "$(CACHE)"
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/run_conv_benchmark.py --quick
