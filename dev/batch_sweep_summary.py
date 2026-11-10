"""Integration-loop throughput per --batch-budget from dev/batch_sweep.sh's timestamped logs.
An arm is a run of "N/M targets" progress lines; a new arm starts where N drops.  Rate = targets
done between each arm's first and last progress line over that span (compile and the first batch
excluded), summed over arms.
Usage: python dev/batch_sweep_summary.py [GLOB]   (default logs/desv/bsweep/bb_*.log)"""
import glob, re, sys
for p in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "logs/desv/bsweep/bb_*.log"), key=lambda s: int(re.search(r"bb_(\d+)", s)[1])):
    bb = int(re.search(r"bb_(\d+)", p)[1])
    rows = [l.split(" ", 1) for l in open(p) if " " in l]
    prog = [(float(t), *map(int, re.search(r"(\d+)/(\d+) targets", l).groups())) for t, l in rows
            if re.search(r"^\s+\d+/\d+ targets$", l.rstrip("\n"))]
    t0, tend = float(rows[0][0]), float(rows[-1][0])
    arms = []
    for t, d, n in prog:
        if not arms or d < arms[-1][-1][1]:
            arms.append([])
        arms[-1].append((t, d))
    arms = [a for a in arms if len(a) > 1]
    if not arms:
        print(f"bb {bb:7d}: no integration progress (failed early?)  wall {tend - t0:.0f} s"); continue
    spans = [a[-1][0] - a[0][0] for a in arms]
    done = [a[-1][1] - a[0][1] for a in arms]
    rate = sum(done) / sum(spans)
    print(f"{p}: bb {bb:7d} ({bb // 4096:2d} targets/batch): {prog[0][2]} targets/arm, arm loops "
          f"{'+'.join(f'{s:.0f}' for s in spans)} s, {rate:.1f} target-arms/s ({1000 / rate:.1f} ms each), "
          f"total wall {tend - t0:.0f} s")
