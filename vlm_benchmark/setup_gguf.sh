#!/usr/bin/env bash
# Build a pinned CUDA llama-server; downloads runtime source, never model weights.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
revision=bd4f514db14d87fded667787a7a963bfbaa98e89
runtime="${GGUF_RUNTIME_DIR:-$PWD/outputs/vlm_benchmark/runtime}"
source_dir="$runtime/llama.cpp-$revision"
cuda_compiler="${CUDACXX:-/usr/local/cuda/bin/nvcc}"
mkdir -p "$runtime"
exec 9>"$runtime/setup.lock"
flock 9
if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
  archive="$runtime/$revision.tar.gz"
  curl -fL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$revision" -o "$archive.part"
  mv "$archive.part" "$archive"
  tar -xzf "$archive" -C "$runtime"
fi
cmake -S "$source_dir" -B "$source_dir/build" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$cuda_compiler" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-89}" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build "$source_dir/build" --target llama-server -j "${BUILD_JOBS:-4}"
ln -sfn "$source_dir/build/bin" "$runtime/bin"
"$runtime/bin/llama-server" --version
printf '\nReady: %s\n' "$runtime/bin/llama-server"
