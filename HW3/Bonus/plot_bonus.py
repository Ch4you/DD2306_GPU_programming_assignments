"""Bonus Q4: runtime bar chart and tables from results/size_sweep.csv."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SIZES = (512, 1024, 2048, 4096, 8192)
SERIES = (  # label, colour
    ("CPU (FP64, 1 thread)", "#257de0"),
    ("gemm() FP32", "#f47230"),
    ("tiled_gemm() FP32, 32x32", "#00b894"),
    ("wmma_gemm() FP16/FP32", "#f2a600"),
    ("wmma_gemm() + conversion", "#ee7fac"),
)
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def load(path, threads):
    with path.open(newline="") as f:
        rows = {(int(r["m"]), r["kernel"], int(r["threads"])): r for r in csv.DictReader(f)}

    def get(size, kernel, block):
        if (size, kernel, block) not in rows:
            raise SystemExit(f"missing result: size {size}, {kernel}, {block} threads in {path}")
        return rows[(size, kernel, block)]

    data = []
    for s in SIZES:
        cpu, basic = get(s, "cpu_fp64", 0), get(s, "gemm", 256)
        tiled, wmma = get(s, "tiled_gemm", 1024), get(s, "wmma_gemm", threads)
        convert = get(s, "convert_fp16", 256)
        times = [float(r["time_ms"]) for r in (cpu, basic, tiled, wmma)]
        times.append(times[-1] + float(convert["time_ms"]))
        data.append((s, times, (basic, tiled, wmma)))
    return data


def plot(data, output):
    plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    width = 0.16
    for i, (label, colour) in enumerate(SERIES):
        xs = [g + (i - 2) * width for g in range(len(data))]
        ax.bar(xs, [t[i] for _, t, _ in data], width * 0.88, color=colour, label=label, zorder=2)
    ax.set_yscale("log")
    ax.set_ylabel("Runtime (ms, log scale)")
    ax.set_xlabel("Matrix size N (A, B and C are N x N)")
    ax.set_xticks(range(len(data)), [str(s) for s, _, _ in data])
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(length=0, which="both")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"), dpi=200)


def tables(data):
    """Print LaTeX rows for the runtime table and the accuracy table."""
    print("% N & CPU & gemm & tiled & wmma & wmma+conv (ms) & CPU/wmma & gemm/wmma")
    for s, t, _ in data:
        cells = " & ".join(f"{v:.3f}" for v in t)
        print(f"{s} & {cells} & {t[0] / t[3]:.1f} & {t[1] / t[3]:.2f} \\\\")
    print("% N, kernel & max rel err & elementwise max & elementwise mean")
    for s, _, results in data:
        for r in results:
            errors = " & ".join(f"{float(r[k]):.2e}" for k in
                                ("max_rel_err", "max_elem_rel_err", "mean_elem_rel_err"))
            print(f"{s} & {r['kernel'].replace('_', chr(92) + '_')} & {errors} \\\\")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results" / "size_sweep.csv")
    parser.add_argument("--output", type=Path,
                        default=HERE.parent / "Report" / "figures" / "wmma_runtime.pdf")
    parser.add_argument("--threads", type=int, default=256, help="wmma_gemm block size to plot")
    args = parser.parse_args()
    data = load(args.input, args.threads)
    plot(data, args.output)
    tables(data)
    print(f"figure written to {args.output}")


if __name__ == "__main__":
    main()
