# DD2360 HW3, Group 67

Changhe You (changhe@kth.se), Zekai Lin (zekail@kth.se)

The report used the school GPU, an NVIDIA H100 80GB HBM3 MIG `1g.10gb`
instance (16 SMs, compute capability 9.0), with CUDA 12.5 and Nsight Compute
2024.2.1. Set `-arch` to match your GPU (for example `sm_75` for a T4). Run the
commands below in bash from the folder of each question. `--clock-control none`
is needed on the school GPU.

## Q1. Histogram (`Q1/`)

```bash
nvcc -O3 -arch=sm_90 -lineinfo hw3_histogram.cu -o hw3_histogram
# usage: ./hw3_histogram N uniform|single-bin global|shared [repeats] [output.csv]

for n in 1024 10240 102400 1024000; do
  for d in uniform single-bin; do
    ./hw3_histogram $n $d global 30
    ./hw3_histogram $n $d shared 30 histogram_${n}_${d}.csv
  done
done

ncu --clock-control none --section LaunchStats --section Occupancy \
    -k histogram_kernel --launch-count 1 ./hw3_histogram 1024 uniform shared 1

python3 plot_histograms.py --data-dir .      # needs reportlab; writes figures/
```

`timings.txt` holds the benchmark output and `profile.txt` the profile used in
the report. The `histogram_*.csv` files are the plotted bin counts.

## Q2. Reduction (`Q2/`)

```bash
nvcc -O3 -arch=sm_90 -lineinfo hw3_reduction.cu -o hw3_reduction
# usage: ./hw3_reduction N [shared|warp] [repeats]

./hw3_reduction --header > timings.csv
for n in 512 1024 2048 4096 8192 16384 32768 65536 131072 262144; do
  for v in shared warp; do ./hw3_reduction $n $v 30 >> timings.csv; done
done

ncu --clock-control none --section LaunchStats --section Occupancy \
    -k reduction_warp_kernel --launch-skip 1 --launch-count 1 \
    ./hw3_reduction 262144 warp 1

python3 plot_reduction.py                    # needs reportlab; writes figures/
```

## Q3. BFS (`Q3/`)

`graph.h` is the unmodified course file.

```bash
nvcc -O3 -arch=sm_90 -lineinfo bfs.cu -o bfs
./bfs grid          # one run
./bfs rmat
./bfs grid 10       # median of 10 runs
./bfs rmat 10

M=gpu__time_duration.sum,dram__bytes_read.sum
M=$M,dram__throughput.avg.pct_of_peak_sustained_elapsed
M=$M,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
M=$M,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
M=$M,lts__t_sector_hit_rate.pct

ncu --clock-control none -k bfsLevelKernel --launch-skip 1023 --launch-count 1 \
    --metrics $M -o grid ./bfs grid
ncu --clock-control none -k bfsLevelKernel --launch-skip 1 --launch-count 1 \
    --metrics $M -o rmat ./bfs rmat
ncu -i grid.ncu-rep --page raw --csv > grid_profile.csv
ncu -i rmat.ncu-rep --page raw --csv > rmat_profile.csv
```

The program prints the level with the most frontier edges and the matching
`launch_skip` value (1023 for `grid`, 1 for `rmat`).

## Bonus. Tensor Core GEMM (`Bonus/`)

```bash
bash run_bonus.sh
```

The script builds `hw3_wmma_gemm.cu`, runs `A(1024x2048) * B(2048x1024)` with
six block sizes and the five square sizes, profiles each block size with Nsight
Compute, and writes everything to `results/`. It overwrites the files shipped
there. The 8192 case takes several minutes because of the single-threaded FP64
CPU reference.

```bash
# usage of the binary: results/wmma_gemm m n p [reps] [threadsPerBlock ...]
python3 plot_bonus.py --output figures/wmma_runtime.pdf      # needs matplotlib

# CPU replay of the WMMA error (needs _Float16 on x86: GCC 13+ or Clang 15+)
clang++ -O2 -std=c++17 error_model.cpp -o error_model && ./error_model
```
