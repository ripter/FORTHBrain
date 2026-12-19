# R003.A isolated experiment interface; does not alter FORTHBrain production.
EXP_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(EXP_DIR)/../..)
BUILD := $(ROOT)/build/tmp/r003
LIBDIR := $(BUILD)/lib
CACHE := $(BUILD)/cache
LIB := $(LIBDIR)/libforthbrain_metal.dylib
GFORTH ?= gforth
CLANG ?= clang
RUN_ENV = XDG_CACHE_HOME="$(CACHE)" FORTHBRAIN_LIBDIR="$(LIBDIR)"

.PHONY: metal-demo demo probe test clean-results

$(LIB): $(EXP_DIR)/metal/bridge.m
	@mkdir -p "$(LIBDIR)" "$(CACHE)" "$(BUILD)/pids"
	$(CLANG) -dynamiclib -fobjc-arc -fmodules -Wall -Wextra -Werror \
		-mmacosx-version-min=11.0 -framework Foundation -framework Metal \
		-framework CoreFoundation -install_name "$(LIB)" -o "$(LIB)" "$<"

probe: $(LIB)
	@XDG_CACHE_HOME="$(CACHE)" $(ROOT)/tools/cli/ensure-gforth-libcc.sh
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/probe-milestone1.fs

# Replaced by the full owner demonstration after Milestone 2; keeping this
# target useful at every checkpoint is intentional.
metal-demo: probe
demo: metal-demo

test: probe

clean-results:
	@rm -f "$(BUILD)"/results.jsonl "$(BUILD)"/results.html
