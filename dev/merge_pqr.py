"""Concatenate --save-pqr shards from dev/multi_gpu.sh into one PQR for a single --load-pqr solve.
The shards must be contiguous --target-offset/--n-targets slices; each holds its slice's pre-filtered
targets in catalog order (recentring drop and pre-filter are per row), so the concatenation is exactly
what one run over the union would have integrated.  target_rows becomes [first offset, total n]:
re-solve with --target-offset OFF --n-targets N matching it (bias.py checks both the slice and the moments).
Usage: python dev/merge_pqr.py OUT.npz SHARD.npz [SHARD.npz ...]"""
import sys
import numpy as np

out, paths = sys.argv[1], sys.argv[2:]
zs = sorted((np.load(p) for p in paths), key=lambda z: int(z["target_rows"][0]))
rows = [tuple(int(v) for v in z["target_rows"]) for z in zs]
for (o0, n0), (o1, _) in zip(rows, rows[1:]):
    assert n0 > 0 and o0 + n0 == o1, f"shards not contiguous: {rows}"
keys = [k for k in zs[0].files if k != "target_rows"]
assert all(set(z.files) == set(zs[0].files) for z in zs), "shards carry different arrays"
merged = {k: np.concatenate([z[k] for z in zs]) for k in keys}
total = sum(n for _, n in rows)
np.savez_compressed(out, target_rows=np.array([rows[0][0], total]), **merged)
print(f"wrote {out}: {len(merged['moments'])} integrated targets from {len(zs)} shards, rows [{rows[0][0]}, {total}]")
