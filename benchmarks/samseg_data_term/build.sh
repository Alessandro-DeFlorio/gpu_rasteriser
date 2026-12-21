#!/usr/bin/env bash
# Builds the experiment libraries into scratch/samseg_bench (gitignored). Run from anywhere.
# Without arguments it builds everything, in parallel; arguments name single targets:
#   reduced fastmath candidates solver_check solver_check_cpu cost_cpu
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$repo/scratch/samseg_bench"
mkdir -p "$out"
nvcc="${CUDACXX:-/usr/local/cuda/bin/nvcc}"
# -arch=native: a stand-alone nvcc build otherwise targets the default architecture (build.md).
flags=(-arch=native -std=c++20 -O3 -DNDEBUG --shared -Xcompiler -fPIC -I "$repo/csrc/include")

build_target() {
  case "$1" in
    reduced)
      "$nvcc" "${flags[@]}" -Xptxas -v -o "$out/libsamseg_bench.so" "$here/samseg_kernels.cu"
      ;;
    fastmath)  # the same kernels with the prototype's --use_fast_math, to see what it is worth
      "$nvcc" "${flags[@]}" --use_fast_math -o "$out/libsamseg_bench_fastmath.so" \
        "$here/samseg_kernels.cu"
      ;;
    candidates)  # Phases 5A and 5A.1 (brief I5). Includes the library's private K3 headers.
      "$nvcc" "${flags[@]}" -I "$repo/csrc/src" -Xptxas -v -o "$out/libsamseg_candidates.so" \
        "$here/candidates.cu"
      ;;
    solver_check)
      "$nvcc" "${flags[@]}" -I "$repo/csrc/src" -Xptxas -v -o "$out/libsamseg_solver_check.so" \
        "$here/solver_check.cu"
      ;;
    solver_check_cpu)  # an overflow in a solver aborts the check
      g++ -std=c++20 -O2 -fopenmp -shared -fPIC -fsanitize=undefined \
        -fno-sanitize-recover=undefined -I "$repo/csrc/include" \
        -o "$out/libsamseg_solver_check_cpu.so" "$here/solver_check_cpu.cpp"
      ;;
    cost_cpu)
      g++ -std=c++20 -O3 -fopenmp -shared -fPIC -o "$out/libsamseg_cost_cpu.so" \
        "$here/samseg_cost_cpu.cpp"
      ;;
    *)
      echo "unknown target $1" >&2
      return 2
      ;;
  esac
}

targets=("$@")
if [ $# -eq 0 ]; then
  targets=(reduced fastmath candidates solver_check solver_check_cpu cost_cpu)
fi
pids=()
for target in "${targets[@]}"; do
  build_target "$target" 2> "$out/build_$target.log" &
  pids+=($!)
done
failed=0
for k in "${!targets[@]}"; do
  log="$out/build_${targets[$k]}.log"
  if ! wait "${pids[$k]}"; then
    cat "$log"
    echo "failed: ${targets[$k]}"
    failed=1
  elif grep -q "Used" "$log"; then
    # The number of kernels, and one line per distinct stack and spill report.
    echo "${targets[$k]}: $(grep -c "Used" "$log") kernels compiled"
    grep -i "spill\|stack" "$log" | sort | uniq -c
  fi
done
[ "$failed" -eq 0 ] && echo "built: ${targets[*]}"
