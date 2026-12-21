# R003.F.3A BF16 Metal reference foundations (non-production experiment).
EXP_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(EXP_DIR)/../..)
BUILD := $(ROOT)/build/tmp/r003f3a
LIBDIR := $(BUILD)/lib
CACHE := $(ROOT)/build/cache
METAL_LIB := $(LIBDIR)/libforthbrain_metal_r003f3a.dylib
GFORTH ?= $(shell command -v gforth-fast 2>/dev/null || command -v gforth 2>/dev/null || echo "$(HOME)/local/gforth-1.0.2/bin/gforth-fast")
CLANG ?= clang
PYTHON ?= python3
RUN_ENV = TMPDIR="$(BUILD)" XDG_CACHE_HOME="$(CACHE)" FORTHBRAIN_LIBDIR="$(ROOT)/build" \
	FORTHBRAIN_R003F3A_LIBDIR="$(LIBDIR)"

.PHONY: metal-build smoke probe qual focused verify-archive clean-lib

metal-build: $(METAL_LIB)

$(METAL_LIB): $(EXP_DIR)/metal/bridge.m
	@mkdir -p "$(LIBDIR)" "$(CACHE)/clang-modules"
	$(CLANG) -dynamiclib -fobjc-arc -fmodules -fmodules-cache-path="$(CACHE)/clang-modules" -Wall -Wextra -Werror \
		-mmacosx-version-min=11.0 -framework Foundation -framework Metal \
		-framework CoreFoundation -install_name "$(METAL_LIB)" -o "$(METAL_LIB)" "$<"

smoke: metal-build
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/smoke.fs

probe: metal-build
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/inventory_bf16.py | tee $(EXP_DIR)/evidence/bf16-inventory.log
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/cpu_arithmetic_probe.py | tee $(EXP_DIR)/evidence/cpu-arithmetic-probe.log
	cd "$(ROOT)" && $(RUN_ENV) $(GFORTH) $(EXP_DIR)/forth/cpu-portable-probe.fs 2>&1 | tee $(EXP_DIR)/evidence/cpu-portable-probe.log
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/metal_capability_probe.py | tee $(EXP_DIR)/evidence/metal-capability-probe.log

qual: metal-build
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/run_qualification.py

focused: metal-build
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/run_focused_regressions.py

verify-archive:
	cd "$(ROOT)" && $(PYTHON) $(EXP_DIR)/tools/verify_archive_integrity.py
