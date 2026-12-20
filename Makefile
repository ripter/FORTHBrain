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

# R003.D.3 experimental targets; ordinary CPU builds and startup do not load Metal.
METAL_MODE ?= grouped
METAL_BATCH ?= 16
METAL_REUSE ?= on
METAL_CHAT_SERIALIZER ?=
metal-build:
	@$(MAKE) -C experiments/r003d3-metal-incremental-state metal-build

metal-chat:
	@$(MAKE) -C experiments/r003d3-metal-incremental-state metal-chat \
		METAL_MODE="$(METAL_MODE)" METAL_BATCH="$(METAL_BATCH)" \
		METAL_REUSE="$(METAL_REUSE)" METAL_CHAT_SERIALIZER="$(METAL_CHAT_SERIALIZER)"

metal-compare:
	@$(MAKE) -C experiments/r003d3-metal-incremental-state metal-compare

release-check:
	$(require_version)
	@$(PYTHON) $(RELEASE_TOOL) check --version "$(strip $(VERSION))"

release:
	$(require_version)
	@$(PYTHON) $(RELEASE_TOOL) release --version "$(strip $(VERSION))"

release-status:
	$(require_version)
	@$(PYTHON) $(RELEASE_TOOL) status --version "$(strip $(VERSION))" $(RELEASE_STATUS_ARGS)
