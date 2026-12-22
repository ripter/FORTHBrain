# R003.F.4C.3 — GPU-resident DeltaNet / Conv1D production integration (0.8B + 27B).
EXP_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(EXP_DIR)/../..)
BUILD := $(ROOT)/build/tmp/r003f4c3
CACHE := $(ROOT)/build/cache
LIBDIR := $(ROOT)/build
LOCAL_LIBDIR := $(BUILD)/lib
METAL_LIB := $(LIBDIR)/libforthbrain_metal.dylib
LOCAL_METAL_LIB := $(LOCAL_LIBDIR)/libforthbrain_metal_r003f4c3.dylib
NATIVE_SENTINEL := $(LIBDIR)/libforth_elementwise.dylib
GFORTH ?= $(shell command -v gforth-fast 2>/dev/null || command -v gforth 2>/dev/null || echo "$(HOME)/local/gforth-1.0.2/bin/gforth-fast")
CLANG ?= clang
PYTHON ?= python3
MODEL ?= $(wildcard $(HOME)/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf)
MODEL_27B ?= $(wildcard $(HOME)/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf)
METAL_MODEL ?= qwen38-27b
METAL_MODE ?= grouped
METAL_WEIGHT_MODE ?= nocopy
METAL_KERNEL ?= opt
METAL_BF16 ?= auto
METAL_BF16_GROUP ?= 1
METAL_GRAPH ?= 2
METAL_BATCH ?= 32
METAL_WORKERS ?= 10
METAL_CONTEXT ?= 4096
METAL_REUSE ?= on
METAL_CHAT_SERIALIZER ?=
METAL_GEMM ?= r002
METAL_ELEM ?= native
RUN_ENV = TMPDIR="$(BUILD)" XDG_CACHE_HOME="$(CACHE)" FORTHBRAIN_LIBDIR="$(LIBDIR)" \
	FORTHBRAIN_QWEN35_08B="$(MODEL)" FORTHBRAIN_QWEN38_27B="$(MODEL_27B)" \
	FORTHBRAIN_MODELS_DIR="$(dir $(MODEL))" \
	FORTHBRAIN_METAL_MODE="$(METAL_MODE)" \
	FORTHBRAIN_METAL_WEIGHT_MODE="$(METAL_WEIGHT_MODE)" \
	FORTHBRAIN_METAL_KERNEL="$(METAL_KERNEL)" \
	FORTHBRAIN_METAL_BF16="$(METAL_BF16)" \
	FORTHBRAIN_METAL_BF16_GROUP="$(METAL_BF16_GROUP)" \
	FORTHBRAIN_METAL_GRAPH="$(METAL_GRAPH)"

.PHONY: metal-build local-build metal-chat kernels-assemble kernels-check
metal-build: $(EXP_DIR)/metal/kernels.metal $(METAL_LIB) $(LOCAL_METAL_LIB) $(NATIVE_SENTINEL)
	@mkdir -p "$(BUILD)/pids" "$(CACHE)" "$(LIBDIR)/models"
	@if [ -n "$(MODEL)" ] && [ -f "$(MODEL)" ]; then \
		ln -sfn "$(abspath $(MODEL))" "$(LIBDIR)/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"; \
	fi
	@if [ -n "$(MODEL_27B)" ] && [ -f "$(MODEL_27B)" ]; then \
		ln -sfn "$(abspath $(MODEL_27B))" "$(LIBDIR)/models/Qwen3.8-27B-UD-Q8_K_XL.gguf"; \
	fi
	@echo "R003.F.4C.3 Metal and native CPU libraries are ready in $(LIBDIR)"

local-build: $(LOCAL_METAL_LIB)
	@echo "R003.F.4C.3 local Metal library ready: $(LOCAL_METAL_LIB)"

kernels-assemble:
	$(PYTHON) "$(EXP_DIR)/tools/assemble_kernels.py"

kernels-check:
	$(PYTHON) "$(EXP_DIR)/tools/assemble_kernels.py" --check

$(EXP_DIR)/metal/kernels.metal: $(EXP_DIR)/metal/r003f4b-base-kernels.metal $(EXP_DIR)/metal/r003f4c-tables.metal $(EXP_DIR)/metal/r003f4c3-kernels.metal $(EXP_DIR)/tools/assemble_kernels.py
	$(PYTHON) "$(EXP_DIR)/tools/assemble_kernels.py"

$(METAL_LIB): $(EXP_DIR)/metal/bridge.m
	@mkdir -p "$(LIBDIR)" "$(CACHE)/clang-modules"
	$(CLANG) -dynamiclib -fobjc-arc -fmodules -fmodules-cache-path="$(CACHE)/clang-modules" -Wall -Wextra -Werror \
		-mmacosx-version-min=11.0 -framework Foundation -framework Metal \
		-framework CoreFoundation -install_name "$(METAL_LIB)" -o "$(METAL_LIB)" "$<"

$(LOCAL_METAL_LIB): $(EXP_DIR)/metal/bridge.m
	@mkdir -p "$(LOCAL_LIBDIR)" "$(CACHE)/clang-modules"
	$(CLANG) -dynamiclib -fobjc-arc -fmodules -fmodules-cache-path="$(CACHE)/clang-modules" -Wall -Wextra -Werror \
		-mmacosx-version-min=11.0 -framework Foundation -framework Metal \
		-framework CoreFoundation -install_name "$(LOCAL_METAL_LIB)" -o "$(LOCAL_METAL_LIB)" "$<"

$(NATIVE_SENTINEL): $(ROOT)/bench/build-engine.sh
	cd "$(ROOT)" && FORTHBRAIN_GFORTH="$(GFORTH)" sh bench/build-engine.sh

metal-chat: metal-build $(EXP_DIR)/metal/kernels.metal
	@TMPDIR="$(BUILD)" XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) FORTHBRAIN_CONFIG=metal FORTHBRAIN_STATS=1 \
		FORTHBRAIN_MODEL="$(METAL_MODEL)" \
		FORTHBRAIN_WORKERS="$(METAL_WORKERS)" \
		FORTHBRAIN_BATCH_SIZE="$(METAL_BATCH)" \
		FORTHBRAIN_CONTEXT="$(METAL_CONTEXT)" \
		FORTHBRAIN_STATE_REUSE="$(METAL_REUSE)" \
		$(if $(strip $(METAL_CHAT_SERIALIZER)),FORTHBRAIN_CHAT_SERIALIZER="$(strip $(METAL_CHAT_SERIALIZER))",) \
		$(if $(strip $(METAL_GEMM)),FORTHBRAIN_GEMM="$(strip $(METAL_GEMM))",) \
		$(if $(strip $(METAL_ELEM)),FORTHBRAIN_ELEM="$(strip $(METAL_ELEM))",) \
		$(GFORTH) $(EXP_DIR)/forth/chat.fs
