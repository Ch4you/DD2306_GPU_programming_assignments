#!/usr/bin/env python3
"""Break the GPU timeline of an nsys profile into: kernel running / copy only / nothing running.
Usage: python3 tile_breakdown.py a.sqlite [b.sqlite ...]   (export with: nsys export --type sqlite x.nsys-rep)
Profile with repetitions = 1 so the file holds one run."""
import sqlite3, sys, csv

def union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

def length(u): return sum(e - s for s, e in u)

def intersect(a, b):
    i = j = tot = 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s: tot += e - s
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return tot

rows = []
for f in sys.argv[1:]:
    c = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
    k = c.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    m = c.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
    uk, um = union(k), union(m)
    t0 = min(s for s, _ in k + m); t1 = max(e for _, e in k + m)
    span = t1 - t0; both = intersect(uk, um)
    kon, mon = length(uk), length(um)
    r = dict(file=f, span_ms=span/1e6,
             kernel_running_ms=kon/1e6,            # at least one kernel running (copy may also run)
             copy_only_ms=(mon-both)/1e6,           # copy running, no kernel
             idle_ms=(span-kon-mon+both)/1e6,       # nothing running
             copy_busy_pct=100*mon/span, kernel_busy_pct=100*kon/span,
             n_kernels=len(k), mean_kernel_us=sum(e-s for s, e in k)/len(k)/1e3,
             n_copies=len(m), mean_copy_us=sum(e-s for s, e in m)/len(m)/1e3)
    rows.append(r)
    print(f"{f}\n  span {r['span_ms']:.1f} ms = kernel running {r['kernel_running_ms']:.1f} + copy only {r['copy_only_ms']:.1f} + idle {r['idle_ms']:.1f}"
          f"\n  copy engine busy {r['copy_busy_pct']:.0f}%  kernel busy {r['kernel_busy_pct']:.0f}%"
          f"\n  {r['n_kernels']} kernels, mean {r['mean_kernel_us']:.1f} us;  {r['n_copies']} copies, mean {r['mean_copy_us']:.1f} us")
with open("tile_breakdown.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
