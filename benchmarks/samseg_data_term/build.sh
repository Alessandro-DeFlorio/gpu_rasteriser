#!/usr/bin/env bash
# Builds the experiment libraries into scratch/samseg_bench (gitignored). Run from anywhere.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$repo/scratch/samseg_bench"
mkdir -p "$out"
nvcc="${CUDACXX:-/usr/local/cuda/bin/nvcc}"

# -arch=native: a stand-alone nvcc build otherwise targets the default architecture (build.md).
"$nvcc" -arch=native -std=c++20 -O3 --shared -Xcompiler -fPIC -Xptxas -v \
  -I "$repo/csrc/include" -o "$out/libsamseg_bench.so" "$here/samseg_kernels.cu" \
  2> "$out/ptxas.log" || { cat "$out/ptxas.log"; exit 1; }
grep -c "Used" "$out/ptxas.log" | xargs echo "kernels compiled:"
grep -i "spill\|stack" "$out/ptxas.log" | sort | uniq -c

# Same kernels with the prototype's --use_fast_math, to see what that flag is worth.
"$nvcc" -arch=native -std=c++20 -O3 --use_fast_math --shared -Xcompiler -fPIC \
  -I "$repo/csrc/include" -o "$out/libsamseg_bench_fastmath.so" "$here/samseg_kernels.cu"

g++ -std=c++20 -O3 -fopenmp -shared -fPIC -o "$out/libsamseg_cost_cpu.so" \
  "$here/samseg_cost_cpu.cpp"
echo "built"
