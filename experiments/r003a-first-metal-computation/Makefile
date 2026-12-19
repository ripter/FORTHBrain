# R003.A isolated experiment interface; does not alter FORTHBrain production.
EXP_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(EXP_DIR)/../..)
BUILD := $(ROOT)/build/tmp/r003
LIBDIR := $(BUILD)/lib
CACHE := $(BUILD)/cache
LIB := $(LIBDIR)/libforthbrain_metal.dylib
GFORTH ?= gforth
CLANG ?= clang
M ?= 64
K ?= 256
N ?= 32
B ?= 2
REPEATS ?= 5
OP ?= all
CSV ?= 0
RUN_ENV = XDG_CACHE_HOME="$(CACHE)" FORTHBRAIN_LIBDIR="$(LIBDIR)"
DEMO_ENV = $(RUN_ENV) R003_M="$(M)" R003_K="$(K)" R003_N="$(N)" \
	R003_B="$(B)" R003_REPEATS="$(REPEATS)" R003_OP="$(OP)" R003_CSV="$(CSV)"

.PHONY: metal-demo demo probe test measure clean-results

$(LIB): $(EXP_DIR)/metal/bridge.m
	@mkdir -p "$(LIBDIR)" "$(CACHE)" "$(BUILD)/pids"
	$(CLANG) -dynamiclib -fobjc-arc -fmodules -Wall -Wextra -Werror \
		-mmacosx-version-min=11.0 -framework Foundation -framework Metal \
		-framework CoreFoundation -install_name "$(LIB)" -o "$(LIB)" "$<"

probe: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/probe-milestone1.fs

metal-demo: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(DEMO_ENV) $(GFORTH) $(EXP_DIR)/forth/demo.fs

demo: metal-demo

test: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(DEMO_ENV) R003_TEST=1 R003_CSV=1 \
		$(GFORTH) $(EXP_DIR)/forth/demo.fs

measure: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(DEMO_ENV) R003_CSV=1 \
		$(GFORTH) $(EXP_DIR)/forth/demo.fs > "$(EXP_DIR)/evidence/measurements-m2.log" 2>&1
	@cat "$(EXP_DIR)/evidence/measurements-m2.log"

clean-results:
	@rm -f "$(BUILD)"/results.jsonl "$(BUILD)"/results.html
