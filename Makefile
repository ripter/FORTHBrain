# FORTHBrain release interface (tag-based, permanent across versions).
#
#   make release-check VERSION=v0.1.0-alpha.2   # non-publishing preflight
#   make release       VERSION=v0.1.0-alpha.2   # publish the validated candidate
#   make release-status VERSION=v0.1.0-alpha.2  # optional read-only status check
#
# The version must be supplied explicitly on every invocation. See
# docs/releasing.md for the release policy and one-time GitHub configuration.

PYTHON ?= python3
RELEASE_TOOL := tools/release/release.py
VERSION ?=
RELEASE_STATUS_ARGS ?=

define require_version
	@if [ -z "$(strip $(VERSION))" ]; then \
		echo "error: VERSION is required (for example: make $@ VERSION=v0.1.0-alpha.2)" >&2; \
		exit 2; \
	fi
endef

.PHONY: release-check release release-status metal-build metal-chat metal-compare

# R003.F.3B experimental targets; ordinary CPU builds and startup do not load Metal.
METAL_MODEL ?= qwen35-0.8b
METAL_MODE ?= grouped
METAL_WEIGHT_MODE ?= nocopy
METAL_KERNEL ?= q8opt
METAL_BF16 ?= auto
METAL_BF16_GROUP ?= 1
# R003.G.2C strict BF16 kernel selector forwarded to the Metal backend
# (inc | a7 | a7all). An explicit FORTHBRAIN_METAL_BF16_KERNEL in the
# environment takes precedence.
METAL_BF16_KERNEL ?= a7
ifeq ($(origin FORTHBRAIN_METAL_BF16_KERNEL), undefined)
export FORTHBRAIN_METAL_BF16_KERNEL := $(METAL_BF16_KERNEL)
endif
# R003.G.2D strict recurrent gating/decay/sigmoid kernel selector
# (inc | opt). An explicit FORTHBRAIN_METAL_REC_KERNEL takes precedence.
METAL_REC_KERNEL ?= opt
ifeq ($(origin FORTHBRAIN_METAL_REC_KERNEL), undefined)
export FORTHBRAIN_METAL_REC_KERNEL := $(METAL_REC_KERNEL)
endif
METAL_GRAPH ?= 2
METAL_BATCH ?= 32
METAL_WORKERS ?= 8
METAL_CONTEXT ?= 2048
METAL_REUSE ?= on
METAL_CHAT_SERIALIZER ?=
METAL_GEMM ?=
METAL_ELEM ?=
METAL_VSUM ?=
metal-build:
	@$(MAKE) -C experiments/r003f4c3-metal-deltanet-integration metal-build

metal-chat:
	@$(if $(strip $(METAL_VSUM)),FORTHBRAIN_METAL_VSUM="$(strip $(METAL_VSUM))",) \
		$(MAKE) -C experiments/r003f4c3-metal-deltanet-integration metal-chat \
		METAL_MODEL="$(METAL_MODEL)" METAL_MODE="$(METAL_MODE)" \
		METAL_WEIGHT_MODE="$(METAL_WEIGHT_MODE)" METAL_KERNEL="$(METAL_KERNEL)" \
		METAL_BF16="$(METAL_BF16)" METAL_BF16_GROUP="$(METAL_BF16_GROUP)" \
		METAL_GRAPH="$(METAL_GRAPH)" \
		METAL_BATCH="$(METAL_BATCH)" \
		METAL_WORKERS="$(METAL_WORKERS)" METAL_CONTEXT="$(METAL_CONTEXT)" \
		METAL_REUSE="$(METAL_REUSE)" METAL_CHAT_SERIALIZER="$(METAL_CHAT_SERIALIZER)" \
		METAL_GEMM="$(METAL_GEMM)" METAL_ELEM="$(METAL_ELEM)"

metal-compare:
	@$(MAKE) -C experiments/r003f2-metal-tiled-prefill metal-compare

release-check:
	$(require_version)
	@$(PYTHON) $(RELEASE_TOOL) check --version "$(strip $(VERSION))"

release:
	$(require_version)
	@$(PYTHON) $(RELEASE_TOOL) release --version "$(strip $(VERSION))"

release-status:
	$(require_version)
	@$(PYTHON) $(RELEASE_TOOL) status --version "$(strip $(VERSION))" $(RELEASE_STATUS_ARGS)
