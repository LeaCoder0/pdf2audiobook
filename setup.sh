#!/bin/sh
# Create the virtualenv and download the Kokoro voice model (about 350 MB).
set -eu
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
mkdir -p models
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -s "models/$f" ] || curl -fL --retry 3 -o "models/$f.part" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f"
  [ -s "models/$f" ] || mv "models/$f.part" "models/$f"
done
