"""Rebuild the Q1 figures from the eight CSV files in the parent directory."""

import argparse
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


CASES = ((1024, 4), (10240, 40), (102400, 128), (1024000, 128))
BINS = 4096


def read_counts(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        if next(reader) != ["bin", "count"]:
            raise ValueError(f"{path}: expected bin,count")
        rows = [(int(bin_id), int(count)) for bin_id, count in reader]
    if [bin_id for bin_id, _ in rows] != list(range(BINS)):
        raise ValueError(f"{path}: invalid bin sequence")
    counts = [count for _, count in rows]
    if any(not 0 <= count <= 127 for count in counts):
        raise ValueError(f"{path}: counts must be between 0 and 127")
    return counts


def draw_panel(canvas, x, y, counts, size, blocks, color, y_ticks, y_max, single_bin):
    width, height = 197, 78
    ink = HexColor("#25354a")
    canvas.setFillColor(ink)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(x, y + height + 11, f"N = {size:,}   |   grid {blocks}, block 256")
    canvas.setFont("Helvetica", 8)
    for tick in y_ticks:
        grid_y = y + height * tick / y_max
        canvas.setStrokeColor(HexColor("#dce3eb"))
        canvas.setLineWidth(0.35)
        canvas.line(x, grid_y, x + width, grid_y)
        canvas.drawRightString(x - 5, grid_y - 2.7, str(tick))
    for tick in (0, 1024, 2048, 3072, 4095):
        tick_x = x + (tick + 0.5) * width / BINS
        canvas.drawCentredString(tick_x, y - 11, str(tick))

    canvas.setFillColor(color)
    bars = canvas.beginPath()
    bin_width = width / BINS
    for bin_id, count in enumerate(counts):
        if count:
            bars.rect(x + bin_id * bin_width, y, bin_width, height * count / y_max)
    canvas.drawPath(bars, fill=1, stroke=0)
    canvas.setStrokeColor(ink)
    canvas.setLineWidth(0.55)
    canvas.lines([(x, y, x + width, y), (x, y, x, y + height)])
    if single_bin:
        # The actual column is one bin wide on the common 4096-bin scale.
        tip_y = y + 127 * height / y_max
        canvas.setStrokeColor(color)
        canvas.lines([(x + 23, tip_y - 9, x + 1, tip_y),
                      (x + 1, tip_y, x + 6, tip_y - 5)])
        canvas.drawString(x + 26, tip_y - 12, "Bin 0 = 127")


def plot_distribution(data_dir, output_dir, distribution, color):
    fig = Canvas(str(output_dir / f"histogram_{distribution}.pdf"), pagesize=(492, 252))
    uniform_scales = ((range(5), 4), (range(0, 13, 3), 12),
                      (range(0, 51, 10), 50), ((0, 64, 127), 140))
    single_bin = distribution == "single-bin"
    for idx, (size, blocks) in enumerate(CASES):
        counts = read_counts(data_dir / f"histogram_{size}_{distribution}.csv")
        ticks, limit = ((0, 64, 127), 140) if single_bin else uniform_scales[idx]
        draw_panel(fig, 45 + (idx % 2) * 233, 147 - (idx // 2) * 113,
                   counts, size, blocks, HexColor(color), ticks, limit, single_bin)
    fig.setFillColor(HexColor("#25354a"))
    fig.setFont("Helvetica", 9)
    fig.drawCentredString(246, 5, "Bin index")
    fig.saveState()
    fig.translate(10, 126)
    fig.rotate(90)
    fig.drawCentredString(0, 0, "Saturated count")
    fig.restoreState()
    fig.save()


def main():
    report_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=report_dir.parent)
    args = parser.parse_args()
    output_dir = report_dir / "figures"
    output_dir.mkdir(exist_ok=True)
    plot_distribution(args.data_dir, output_dir, "uniform", "#205c91")
    plot_distribution(args.data_dir, output_dir, "single-bin", "#a34f22")


if __name__ == "__main__":
    main()
