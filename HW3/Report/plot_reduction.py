"""Rebuild the Q2 CPU/GPU timing figure from Q2/timings.csv."""

import argparse
import csv
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


SIZES = tuple(512 * 2**i for i in range(10))
SERIES = (
    ("CPU", "warp", "cpu_us", "#475569"),
    ("Shared, device", "shared", "gpu_device_us", "#76aed1"),
    ("Warp, device", "warp", "gpu_device_us", "#205c91"),
    ("Warp, with transfers", "warp", "gpu_transfer_us", "#a34f22"),
)


def load_timings(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    data = {(int(row["n"]), row["variant"]): row for row in rows}
    expected = {(size, variant) for size in SIZES for variant in ("shared", "warp")}
    if len(rows) != len(expected) or data.keys() != expected:
        raise ValueError("Expected one shared and one warp result for each of the ten sizes")
    if any(row["validation"] != "PASS" for row in rows):
        raise ValueError("Every result must pass CPU validation")
    return data


def plot(data, output):
    fig = Canvas(str(output), pagesize=(492, 242))
    ink = HexColor("#25354a")
    left, base, width, height = 50, 37, 428, 168
    log_floor, log_span = math.log10(0.1), math.log10(200 / 0.1)

    def y(value):
        if not math.isfinite(value) or value < 0.1 or value > 200:
            raise ValueError(f"Timing outside chart scale: {value}")
        return base + height * (math.log10(value) - log_floor) / log_span

    fig.setFont("Helvetica", 8)
    fig.setFillColor(ink)
    for tick in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200):
        fig.setStrokeColor(HexColor("#dce3eb"))
        fig.setLineWidth(0.45)
        fig.line(left, y(tick), left + width, y(tick))
        fig.drawRightString(left - 5, y(tick) - 2.7, str(tick))

    group_width, bar_width = width / len(SIZES), 7
    for index, size in enumerate(SIZES):
        center = left + (index + 0.5) * group_width
        fig.setFillColor(ink)
        label = "512" if size == 512 else f"{size // 1024}K"
        fig.drawCentredString(center, base - 12, label)
        for series_index, (_, variant, field, color) in enumerate(SERIES):
            value = float(data[size, variant][field])
            fig.setFillColor(HexColor(color))
            fig.rect(center + (series_index - 2) * bar_width, base, bar_width - 0.8,
                     y(value) - base, fill=1, stroke=0)

    fig.setStrokeColor(ink)
    fig.lines([(left, base, left + width, base), (left, base, left, base + height)])
    for x, (label, _, _, color) in zip((50, 115, 227, 324), SERIES):
        fig.setFillColor(HexColor(color))
        fig.rect(x, 222, 8, 8, fill=1, stroke=0)
        fig.setFillColor(ink)
        fig.drawString(x + 12, 223, label)

    fig.setFont("Helvetica", 9)
    fig.drawCentredString(left + width / 2, 9, "Input length (K = 1,024 elements)")
    fig.saveState()
    fig.translate(13, base + height / 2)
    fig.rotate(90)
    fig.drawCentredString(0, 0, "Median time (microseconds, log scale)")
    fig.restoreState()
    fig.save()


def main():
    report_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, default=report_dir.parent / "Q2" / "timings.csv")
    args = parser.parse_args()
    output = report_dir / "figures" / "reduction_timings.pdf"
    output.parent.mkdir(exist_ok=True)
    plot(load_timings(args.timings), output)


if __name__ == "__main__":
    main()
