PYTHON ?= .venv/bin/python
export PYTHONPATH := $(CURDIR)/python
export PATH := $(CURDIR)/target/fuzz-tools/bin:$(PATH)

.PHONY: build test bench bench-reshard bench-window bench-recovery bench-pages bench-coordinator fuzz
build:
	cargo build --release --locked

test:
	cargo fmt --check
	cargo clippy --locked --all-features --all-targets -- -D warnings
	cargo test --locked
	cargo build --release --locked --features faults
	$(PYTHON) tests/failures.py
	$(PYTHON) tests/recovery.py
	$(PYTHON) tests/identity.py
	$(PYTHON) tests/pages.py
	$(PYTHON) tests/merge.py
	cargo build --release --locked
	$(PYTHON) tests/training.py

bench: build
	$(PYTHON) bench/cpu.py

bench-reshard: build
	$(PYTHON) bench/cpu.py --reshard

bench-window: build
	$(PYTHON) bench/window.py

bench-recovery: build
	$(PYTHON) bench/recovery.py

bench-pages: build
	$(PYTHON) bench/pages.py

fuzz:
	cargo +nightly fuzz run -s none ranges -- -runs=100000 -seed=42

bench-coordinator: build
	$(PYTHON) bench/coordinator.py
