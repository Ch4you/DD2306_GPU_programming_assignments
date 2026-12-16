# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Git repo for KTH DD2360 Applied GPU Programming assignments (folder names use "DD2306"). One directory per homework (`HW1/`, `HW2/`, `HW3/`). Branches are `main`, `HW2` and `HW3` (current). There is no shared build system, test suite or linter. Each question is a standalone set of CUDA `.cu` files, mostly compiled directly with `nvcc`; the llama2 and iPIC3D parts of HW2 have their own `Makefile`.

The host is macOS, so `nvcc` is not installed and CUDA code cannot be built or run locally. Don't claim a kernel works without saying it was not compiled. The student runs code on a separate GPU machine and brings the output files back.

## Layout

- `HW1/`: submitted report PDF and `HW1_Group67_Source/` (vector add, matrix multiply, QFT on QuEST), whose `README.md` has PowerShell build and profile commands.
- `HW2/`: `HW2.txt` is the assignment text.
  - `hw2-convolution.cu` (Q1), `hw2-gemm.cu` (Q2), `q3_llama2/` (llama2.c with `matmul` on the GPU), `bonus_ipic3d/` (particle mover on the GPU).
  - `run_q1.sh`, `run_q2.sh`, `run_q3.sh`, `run_bonus.sh` build, run and profile each part; `rerun_ncu.sh` repeats the Q1 and Q2 Nsight Compute steps.
  - `HW2_report/` is the LaTeX report.
- `HW3/`:
  - `Q1/` (shared-memory histogram and atomics), `Q2/` (floating-point reduction), `Q3/` (BFS on CSR graphs), `Bonus/` (Tensor Core GEMM with WMMA, run with `run_bonus.sh`).
  - `Report/Assignment3_Report.tex` is the report; `Report/drafts/` holds per-question drafts.
  - `HW3_Group67_Source/` is a copy packaged for submission; its `README.md` has the exact build, run and profile commands for every question.

## Conventions worth knowing

- Build pattern: `nvcc -O3 -arch=sm_<cc> -lineinfo file.cu -o file`. The `run_*.sh` scripts detect `<cc>` with `nvidia-smi`.
- Machines: HW1 was done on Windows with an RTX 5070 Ti (`sm_120`). HW3, and the HW2 profiling reruns, used a MIG instance of the school's GPU (HW3: H100 `1g.10gb`, 16 SMs, `sm_90`).
- On MIG, `ncu` needs `--clock-control none`.
- Profiling: Nsight Compute (`ncu`) for kernel metrics, Nsight Systems (`nsys profile --trace=cuda ...`) for timelines.
- The assignment text states that students are responsible for all submitted material and must be able to explain it without generative AI, so keep code and report text explainable.
- Lecture slides and the course-level `CLAUDE.md` live two levels up, at `../../`.
