"""Learned P(e) near e = 0 across training seeds on the same templates (2026-10-28).  CPU.

dev/concentration.py found s11 - s8 (bdg2w20) is a broad shift carried by round galaxies (|e| < 0.2), the same in
both realisations; s13 - s10 (bdg2w22) agrees.  Hypothesis: the seeds learned different cores of P(e).
Each stage (bulk, centroid) of each flow is sampled at g = 0 (centroid conditioned on the targets' Sigma_X,
as dev/tail_gate.py), kept above the template cut, and its 2-D ellipticity density per unit e-area,
p(e) = N(|e| bin) / (N_region pi (e_hi^2 - e_lo^2)), is compared with its own training templates in two regions:
the solve window (Mf 2200-90000, Mr/Mf 2.2-3.5) and the region carrying the shift (Mf 9k-20k, Mr/Mf 2.9-3.4).
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/pe_core.py [N_SAMPLES]
"""
import os
import sys

import equinox as eqx
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
import bias as B  # noqa: E402
import bulk  # noqa: E402
import shear  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D, FL = f"{S}/data", f"{S}/flows"
SX = f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 22
CUT = (1200.0, 1.5)
FLOWS = {"bdg2w20": [8, 11, 12], "bdg2w22": [10, 13]}
STAGES = {"bulk": "bulk_bw32wgd_{t}_s{s}.eqx",   # shear stage at g = 0 reproduces bulk exactly (checked)
          "centroid": "centroid_n15c_bw32wgd_{t}_s{s}.eqx"}
REGIONS = {"window": ((2200.0, 90000.0), (2.2, 3.5)), "hot": ((9000.0, 20000.0), (2.9, 3.4))}
EB = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
e_of = lambda v: np.hypot(v[:, 2], v[:, 3]) / v[:, 1]


def density(v):
    """{region: (p per |e| bin, Poisson relative error, region count)}"""
    out = {}
    for r, ((f0, f1), (r0, r1)) in REGIONS.items():
        rr = v[:, 1] / v[:, 0]
        sel = (v[:, 0] >= f0) & (v[:, 0] < f1) & (rr >= r0) & (rr < r1)
        h = np.histogram(e_of(v[sel]), EB)[0].astype(float)
        out[r] = (h / (sel.sum() * np.pi * np.diff(EB ** 2)), 1 / np.sqrt(np.maximum(h, 1)), sel.sum())
    return out


def sample(path, kind, m):
    fl = bulk.load_flow(path, m[:20000], key=jr.key(0), shear=kind != "bulk", centroid=kind == "centroid")
    c = (B.condition(jnp.zeros(2), jnp.asarray(fitsio.read(SX, rows=[0])["cov_odd"][0], jnp.float32))
         if kind == "centroid" else jnp.zeros(2) if kind == "shear" else None)
    f = eqx.filter_jit(lambda z: jax.vmap(lambda zi: fl.bijection.transform(zi, c))(z))
    z = fl.base_dist.sample(jr.key(1), (N,))
    x = np.concatenate([np.asarray(f(z[i:i + (1 << 18)]), np.float64) for i in range(0, N, 1 << 18)])
    x = x[np.isfinite(x).all(1)]
    return x[np.asarray(bulk.selected(x, CUT))]


res = {}
for t, seeds in FLOWS.items():
    m = np.asarray(shear.load(f"{D}/moments_bulgedisc_g2_{t}.fits")[0], np.float64)
    m = m[np.asarray(bulk.selected(m, CUT))]
    res[(t, "templates")] = density(m)
    for s in seeds:
        for k, pat in STAGES.items():
            res[(t, s, k)] = density(sample(f"{FL}/{pat.format(t=t, s=s)}", k, m))
            print(f"sampled {t} s{s} {k}", flush=True)

hdr = "  ".join(f"{a:.2f}-{b:.2f}" for a, b in zip(EB[:-1], EB[1:]))
for t, seeds in FLOWS.items():
    for r in REGIONS:
        pt, et, nt = res[(t, "templates")][r]
        print(f"\n=== {t}, region {r}: templates N={nt}; p(e) per unit e-area ===")
        print(f"{'':22s} |e| {hdr}")
        print(f"{'templates p':26s} " + "  ".join(f"{x:9.3f}" for x in pt))
        print(f"{'templates rel err':26s} " + "  ".join(f"{x:9.4f}" for x in et))
        for k in STAGES:
            for s in seeds:
                p, e, n = res[(t, s, k)][r]
                print(f"{f'{k} s{s} / templates':26s} " + "  ".join(f"{x:9.4f}" for x in p / pt))
        for k in STAGES:
            for s in seeds[1:]:
                p, e, _ = res[(t, s, k)][r]
                p0, e0, _ = res[(t, seeds[0], k)][r]
                print(f"{f'{k} s{s} / s{seeds[0]}':26s} " + "  ".join(f"{x:9.4f}" for x in p / p0)
                      + "   (sample err " + " ".join(f"{x:.4f}" for x in np.hypot(e, e0)[:3]) + " ...)")
np.save(f"{S}/final/nested/pe_core.npy", np.array([res], dtype=object))
print("\nPE CORE DONE")
