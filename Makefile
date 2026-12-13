# Rebuild the paper's tables and figures from the saved results in runs/, then run the tests.
#   make all
# PY runs the tests, PLOT runs the table and figure scripts (needs matplotlib). Both default to python.
PY   ?= python
PLOT ?= python

FIGS := $(sort $(wildcard paper/fig*.py))

.PHONY: all tables figures test

all: tables figures test

tables:
	$(PLOT) paper/make_tables.py

figures:
	for f in $(FIGS); do $(PLOT) $$f || exit 1; done

# One process per test file: several script folders define modules with the same names.
# Tests that need torch and transformers (pip install -e ".[gpu]") or the activation caches
# (not in the repository) are skipped with a message when those are absent.
NEEDS_TORCH := test_closeout_g123_forward test_closeout_g123_tokenization test_deeper_k_forward test_syllabus_h123 \
  test_syllabus_h123_forward test_syllabus_h123_jobs test_conference_b1_forward test_conference_p2x2_forward
NEEDS_CACHE := test_deeper_k_analysis test_deeper_k_jobs
HAVE_TORCH := $(shell $(PY) -c "import torch, transformers" >/dev/null 2>&1 && echo 1)
HAVE_CACHE := $(wildcard runs/closeout-g123-qwen3-3888387/g1.npz)
TESTS := $(sort $(patsubst tests/%.py,%,$(wildcard tests/test_*.py)))
SKIP := $(if $(HAVE_TORCH),,$(NEEDS_TORCH)) $(if $(HAVE_CACHE),,$(NEEDS_CACHE))
RUN_TESTS := $(filter-out $(SKIP),$(TESTS))

test:
	@if [ -n "$(strip $(filter $(SKIP),$(TESTS)))" ]; then echo "skipped (need torch or caches): $(filter $(SKIP),$(TESTS))"; fi
	cd tests && for t in $(RUN_TESTS); do \
	  out=$$(PYTHONPATH=$(CURDIR)/src PYTHONDONTWRITEBYTECODE=1 $(PY) -m unittest $$t 2>&1); rc=$$?; \
	  echo "$$t: $$(echo "$$out" | grep -E '^(Ran|OK|FAILED)' | tr '\n' ' ')"; \
	  [ $$rc -eq 0 ] || fail=1; done; \
	  test -z "$$fail"
