#!/usr/bin/env bash
# Builds the experiment libraries into scratch/samseg_bench (gitignored). Run from anywhere.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$repo/scratch/samseg_bench"
mkdir -p "$out"
nvcc="${CUDACXX:-/usr/local/cuda/bin/nvcc}"
# -arch=native: a stand-alone nvcc build otherwise targets the default architecture (build.md).
flags=(-arch=native -std=c++20 -O3 -DNDEBUG --shared -Xcompiler -fPIC -I "$repo/csrc/include")

# Prints the number of kernels and one line per distinct stack and spill report.
kernel_report() {
  grep -c "Used" "$1" | xargs echo "kernels compiled:"
  grep -i "spill\|stack" "$1" | sort | uniq -c
}

"$nvcc" "${flags[@]}" -Xptxas -v -o "$out/libsamseg_bench.so" "$here/samseg_kernels.cu" \
  2> "$out/ptxas.log" || { cat "$out/ptxas.log"; exit 1; }
kernel_report "$out/ptxas.log"

# Same kernels with the prototype's --use_fast_math, to see what that flag is worth.
"$nvcc" "${flags[@]}" --use_fast_math -o "$out/libsamseg_bench_fastmath.so" \
  "$here/samseg_kernels.cu"

# The Phase 5A candidates (brief I5). They include the library's private K3 headers.
"$nvcc" "${flags[@]}" -I "$repo/csrc/src" -Xptxas -v -o "$out/libsamseg_candidates.so" \
  "$here/candidates.cu" 2> "$out/ptxas_candidates.log" \
  || { cat "$out/ptxas_candidates.log"; exit 1; }
kernel_report "$out/ptxas_candidates.log"

g++ -std=c++20 -O3 -fopenmp -shared -fPIC -o "$out/libsamseg_cost_cpu.so" \
  "$here/samseg_cost_cpu.cpp"
echo "built"
