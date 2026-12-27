.PHONY: all native wasm test check miri kani clean

all: native wasm

native:
	cargo build --release

wasm:
	cargo build --locked --release --target wasm32-unknown-unknown
	cp target/wasm32-unknown-unknown/release/podcast_core.wasm ../web/podcast_core.wasm

test:
	cargo test

check:
	cargo fmt --all -- --check
	cargo clippy --all-targets -- -D warnings
	cargo test
	cargo deny check

miri:
	cargo +nightly miri test

kani:
	cargo kani

clean:
	cargo clean
