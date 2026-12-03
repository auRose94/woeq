#!/usr/bin/env bash
# Build the Python module and put it where PYTHONPATH=target/python finds it.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release -p woeq-py
case "$(uname)" in
    Darwin) suffix=dylib ;;
    *) suffix=so ;;
esac
mkdir -p target/python
cp "target/release/libwoeq_native.$suffix" target/python/woeq_native.so
echo "built target/python/woeq_native.so: import it with PYTHONPATH=target/python"
