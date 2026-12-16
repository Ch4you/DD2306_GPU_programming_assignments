#!/usr/bin/env bash
# Runs every experiment of the HW3 bonus and writes all outputs to ./results/.
# Usage (on the GPU machine, from this folder):  bash run_bonus.sh
# The 8192 case needs several minutes for the single-threaded FP64 CPU reference.
# No `set -e`: a failing profiler must not stop the remaining experiments.

SRC=hw3_wmma_gemm.cu
OUT=results
THREADS="32 64 128 256 512 1024"
mkdir -p "$OUT"

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
ARCH="sm_${CC}"
{
  echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), arch $ARCH"
  nvidia-smi -L
  nvcc --version | tail -n 2
  ncu --version | tail -n 1
  lscpu | grep 'Model name'
} 2>&1 | tee "$OUT/env.txt"

nvcc -O3 -arch=$ARCH -lineinfo "$SRC" -o "$OUT/wmma_gemm" || { echo "build failed"; exit 1; }
BIN="$OUT/wmma_gemm"

# --- Q1 and Q3: A(1024x2048) * B(2048x1024), all block sizes ----------------
"$BIN" 1024 2048 1024 10 $THREADS 2>&1 | tee "$OUT/required_run.txt"

# --- Q4: square size sweep ---------------------------------------------------
HEADER="m,n,p,kernel,threads,time_ms,max_rel_err,max_elem_rel_err,mean_elem_rel_err"
echo "$HEADER" > "$OUT/size_sweep.csv"
: > "$OUT/size_sweep.txt"
for CASE in "512 10" "1024 10" "2048 10" "4096 5" "8192 3"; do
  read -r S REPS <<< "$CASE"
  "$BIN" $S $S $S $REPS 256 2>&1 | tee "$OUT/run_$S.txt"
  cat "$OUT/run_$S.txt" >> "$OUT/size_sweep.txt"
  grep '^CSV,' "$OUT/run_$S.txt" | sed 's/^CSV,//' >> "$OUT/size_sweep.csv"
done

# --- Q2: Tensor Core utilisation with Nsight Compute -------------------------
# Tensor metric names differ between GPUs, so take them from this machine.
ncu --query-metrics > "$OUT/ncu_all_metrics.txt" 2>&1
grep -iE 'tensor|hmma' "$OUT/ncu_all_metrics.txt" > "$OUT/ncu_tensor_metric_names.txt"
BASES=$(awk '{print $1}' "$OUT/ncu_tensor_metric_names.txt")
METRICS="gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active"
for B in $BASES; do
  case "$B" in
    sm__pipe_tensor*cycles_active) METRICS="$METRICS,$B.avg.pct_of_peak_sustained_active,$B.avg.pct_of_peak_sustained_elapsed" ;;
    sm__inst_executed*tensor*|sm__inst_executed*hmma*|sm__ops*tensor*) METRICS="$METRICS,$B.sum" ;;
  esac
done
echo "$METRICS" | tr ',' '\n' > "$OUT/ncu_requested_metrics.txt"

profile() {   # profile <tag> <kernel> <threadsPerBlock>
  local TAG=$1 KERNEL=$2 T=$3
  NOCPU=1 ncu --clock-control none --set full --metrics "$METRICS" -k "$KERNEL" \
      --launch-count 1 --force-overwrite -o "$OUT/ncu_$TAG" \
      "$BIN" 1024 2048 1024 0 "$T" > "$OUT/ncu_${TAG}_log.txt" 2>&1
  ncu -i "$OUT/ncu_$TAG.ncu-rep" --page details > "$OUT/ncu_${TAG}_details.txt" 2>&1
  ncu -i "$OUT/ncu_$TAG.ncu-rep" --page raw --csv > "$OUT/ncu_${TAG}_raw.csv" 2>&1
}
for T in $THREADS; do profile "wmma_$T" wmma_gemm "$T"; done
profile "gemm_fp32" gemm 256          # contrast: this kernel uses no Tensor Cores

# One row per profiled launch with the occupancy and every tensor-related metric.
python3 - "$OUT" <<'PY'
import csv, glob, os, sys
out = sys.argv[1]
keep = ("launch__block_size", "launch__grid_size", "gpu__time_duration.sum",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "launch__occupancy_limit_registers", "launch__registers_per_thread")
rows, columns = [], ["run"]
for path in sorted(glob.glob(os.path.join(out, "ncu_*_raw.csv"))):
    with open(path, newline="") as f:
        data = list(csv.reader(f))
    start = next((i for i, r in enumerate(data) if r and r[0] == "ID"), None)
    if start is None or len(data) < start + 3:
        print("no profile data in", path)
        continue
    header, values = data[start], data[start + 2]     # header, units, first launch
    row = {"run": os.path.basename(path)[4:-8]}
    for name, value in zip(header, values):
        if name in keep or "tensor" in name.lower() or "hmma" in name.lower():
            row[name] = value
            if name not in columns:
                columns.append(name)
    rows.append(row)
with open(os.path.join(out, "ncu_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=columns)
    w.writeheader()
    w.writerows(rows)
for row in rows:
    print("\n" + row["run"])
    for name in columns[1:]:
        print(f"  {name} = {row.get(name, 'n/a')}")
PY

tar -czf bonus_results.tar.gz --exclude="$OUT/wmma_gemm" "$OUT"
echo
echo "Done. Send back: $(pwd)/bonus_results.tar.gz"
