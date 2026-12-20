# R003.A isolated experiment interface; does not alter FORTHBrain production.
EXP_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(EXP_DIR)/../..)
BUILD := $(ROOT)/build/tmp/r003
LIBDIR := $(BUILD)/lib
CACHE := $(BUILD)/cache
LIB := $(LIBDIR)/libforthbrain_metal.dylib
NATIVE_DIR := $(BUILD)/native
NATIVE_Q8 := $(LIBDIR)/libforth_q8_0.dylib
NATIVE_GEMM := $(LIBDIR)/libforth_gemm.dylib
GFORTH ?= gforth
CLANG ?= clang
PYTHON ?= python3
M ?= 64
K ?= 256
N ?= 32
B ?= 2
REPEATS ?= 5
OP ?= all
CSV ?= 0
MODEL ?= $(wildcard $(HOME)/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf)
NEURAL_REPEATS ?= 3
NEURAL_MODE ?= all
NEURAL_CSV ?= 1
STRESS_REPEATS ?= 2000
RUN_ENV = XDG_CACHE_HOME="$(CACHE)" FORTHBRAIN_LIBDIR="$(LIBDIR)"
DEMO_ENV = $(RUN_ENV) R003_M="$(M)" R003_K="$(K)" R003_N="$(N)" \
	R003_B="$(B)" R003_REPEATS="$(REPEATS)" R003_OP="$(OP)" R003_CSV="$(CSV)"

.PHONY: metal-demo neural-demo neural-measure neural-stress html demo probe error-probe test measure verify-archives clean-results

$(LIB): $(EXP_DIR)/metal/bridge.m
	@mkdir -p "$(LIBDIR)" "$(CACHE)" "$(BUILD)/pids"
	$(CLANG) -dynamiclib -fobjc-arc -fmodules -Wall -Wextra -Werror \
		-mmacosx-version-min=11.0 -framework Foundation -framework Metal \
		-framework CoreFoundation -install_name "$(LIB)" -o "$(LIB)" "$<"

$(NATIVE_Q8): $(ROOT)/src/arm64/generate-q8_0-q8_0.fs
	@mkdir -p "$(NATIVE_DIR)" "$(LIBDIR)"
	cd "$(ROOT)" && $(GFORTH) src/arm64/generate-q8_0-q8_0.fs > "$(NATIVE_DIR)/q8_0.s"
	$(CLANG) -c -arch arm64 -mcpu=native+dotprod "$(NATIVE_DIR)/q8_0.s" -o "$(NATIVE_DIR)/q8_0.o"
	$(CLANG) -arch arm64 -dynamiclib "$(NATIVE_DIR)/q8_0.o" -o "$(NATIVE_Q8)"

$(NATIVE_GEMM): $(ROOT)/src/arm64/generate-gemm.fs
	@mkdir -p "$(NATIVE_DIR)" "$(LIBDIR)"
	cd "$(ROOT)" && $(GFORTH) src/arm64/generate-gemm.fs > "$(NATIVE_DIR)/gemm.s"
	$(CLANG) -c -arch arm64 -mcpu=native+dotprod "$(NATIVE_DIR)/gemm.s" -o "$(NATIVE_DIR)/gemm.o"
	$(CLANG) -arch arm64 -dynamiclib "$(NATIVE_DIR)/gemm.o" -o "$(NATIVE_GEMM)"

probe: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/probe-milestone1.fs

error-probe: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/error-probe.fs

metal-demo: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(DEMO_ENV) $(GFORTH) $(EXP_DIR)/forth/demo.fs

neural-demo: $(LIB) $(NATIVE_Q8) $(NATIVE_GEMM)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) FORTHBRAIN_QWEN35_08B="$(MODEL)" \
		R003_NEURAL_REPEATS="$(NEURAL_REPEATS)" R003_NEURAL_MODE="$(NEURAL_MODE)" \
		R003_NEURAL_CSV="$(NEURAL_CSV)" $(GFORTH) $(EXP_DIR)/forth/neural.fs

neural-stress: $(LIB) $(NATIVE_Q8) $(NATIVE_GEMM)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) R003_NEURAL_MODE=large R003_NEURAL_CSV=0 \
		R003_NEURAL_REPEATS="$(STRESS_REPEATS)" $(GFORTH) $(EXP_DIR)/forth/neural.fs

neural-measure: $(LIB) $(NATIVE_Q8) $(NATIVE_GEMM)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) FORTHBRAIN_QWEN35_08B="$(MODEL)" \
		R003_NEURAL_REPEATS="$(NEURAL_REPEATS)" R003_NEURAL_MODE=all R003_NEURAL_CSV=1 \
		$(PYTHON) $(EXP_DIR)/tools/run_benchmark.py \
		--log "$(EXP_DIR)/evidence/measurements-neural.log" \
		--task r003-neural -- $(GFORTH) $(EXP_DIR)/forth/neural.fs
	@cat "$(EXP_DIR)/evidence/measurements-neural.log"

html:
	$(PYTHON) $(EXP_DIR)/tools/render_results.py

demo: metal-demo

test: $(LIB) $(NATIVE_Q8) $(NATIVE_GEMM)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(DEMO_ENV) R003_TEST=1 R003_CSV=1 \
		$(GFORTH) $(EXP_DIR)/forth/demo.fs
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/error-probe.fs
	cd "$(ROOT)" && $(RUN_ENV) R003_NEURAL_TEST=1 R003_NEURAL_CSV=1 \
		R003_NEURAL_REPEATS=2 $(GFORTH) $(EXP_DIR)/forth/neural.fs

verify-archives:
	$(PYTHON) $(EXP_DIR)/tools/verify_archives.py

measure: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(DEMO_ENV) R003_CSV=1 \
		$(PYTHON) $(EXP_DIR)/tools/run_benchmark.py \
		--log "$(EXP_DIR)/evidence/measurements-m2.log" \
		--task r003-synthetic -- $(GFORTH) $(EXP_DIR)/forth/demo.fs
	@cat "$(EXP_DIR)/evidence/measurements-m2.log"

clean-results:
	@rm -f "$(BUILD)"/results.jsonl "$(BUILD)"/results.html
