#!/bin/bash
#SBATCH -J output/compare_gpus
#SBATCH -o %x-%j.out
#SBATCH -c 32
#SBATCH --mem-per-cpu=3G
#SBATCH -t 30:00

# Times the current code and the previous formulas (tag pre-log-form) on one GPU. Choose it when
# submitting, from the root of the repository:
#
#   sbatch --gres=gpu:a100:1 scripts/ft3/exec/compare-gpus.sh
#   sbatch -p viz --gres=gpu:t4:1 scripts/ft3/exec/compare-gpus.sh
#
# Uses pinned memory, so that the CPU copies do not hide the time of the kernels.

module load cesga/2020 cuda/12.2.0
set -e

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
WORK=$PWD/build/compare-${SLURM_JOB_ID:-local}
echo "GPU: $GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# Generic code (the default), and code compiled for this GPU: they should take the same time
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
build() { # source, name, extra options
    cmake -S "$1" -B "$WORK/$2" -DCMAKE_BUILD_TYPE=Release -DBETA_BUILD_TESTS=OFF \
        -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$WORK/$2/lib" -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$WORK/$2/bin" "${@:3}" > "$WORK/$2.log" 2>&1
    cmake --build "$WORK/$2" -j 8 --target bench_base >> "$WORK/$2.log" 2>&1
}
mkdir -p "$WORK/old-source"
build "$PWD" generic
build "$PWD" native -DCMAKE_CUDA_ARCHITECTURES="$ARCH"

# The previous version always looks for pybind11, which is not needed here
git archive pre-log-form | tar -x -C "$WORK/old-source"
sed -i -e '/pybind11/d' -e '/add_library(BetaDistCuda/,$d' "$WORK/old-source/CMakeLists.txt"
cmake -S "$WORK/old-source" -B "$WORK/old" -DCMAKE_BUILD_TYPE=Release > "$WORK/old.log" 2>&1
cmake --build "$WORK/old" -j 8 --target bench_base >> "$WORK/old.log" 2>&1

export LC_ALL=C # decimal points in awk and printf
median() { grep '^Itr' | awk '{print $NF}' | tail -n +2 | sort -g | awk '{v[NR]=$1} END {printf "%.3f", 1000 * v[int((NR + 1) / 2)]}'; }

printf '%-8s %12s %18s %12s %12s %12s\n' function elements "alpha, beta" "old (ms)" "generic (ms)" "native (ms)"
for n in 4194304 100000000; do
    for f in betapdf betacdf; do
        for parameters in "0.1 0.1" "9.34 11.34" "120 45"; do
            set -- $parameters
            row=()
            for bench in "$WORK/old-source/bin" "$WORK/generic/bin" "$WORK/native/bin"; do
                row+=("$("$bench/bench_base" $n 8 cuda $f -p -a "$1" -b "$2" 2>&1 | median)")
            done
            printf '%-8s %12s %18s %12s %12s %12s\n' $f $n "$1, $2" "${row[@]}"
        done
    done
done
