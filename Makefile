BLOOD ?= $(HOME)/.blood/bin/blood
CARGO_FLAGS = --release --locked --manifest-path native/Cargo.toml
.PHONY: all test native verify smoke
all: native
	$(BLOOD) build -o asr
native:
	cargo build $(CARGO_FLAGS)
test: native
	cargo test $(CARGO_FLAGS)
	$(BLOOD) test
	$(BLOOD) test --seeds 64
verify: test
	$(BLOOD) check
	$(BLOOD) lint
	$(BLOOD) build -o asr
smoke: all
	python3 bench/smoke.py
