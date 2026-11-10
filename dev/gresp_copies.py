"""Centroid-stage g-response of each training seed vs its own training target, the lensed copy means (2026-10-28).  CPU.

dev/dmdg_seeds.py: the seed scatter is in the full chain's round-galaxy e-response (shear stages agree to <=0.1%).
Here, per template galaxy (copies' GALAXIES == templates), the chain's response exactly as train_sigmax's g_resp term
builds it -- z = chart(m0), u = shear(z; 0), then at g1 = +/-H: shear^-1 -> adapter^-1 -> centroid^-1 with the base
Sigma_X (GALAXIES cov_odd[0]) -> chart^-1 -- against the lensed copy means at +/-H (weighted_copy_mean(lens=True),
no noise-G term: the chains were trained with NOCG=1).  Metric: d e1/dg1 = (e1(+H) - e1(-H)) / 2H, e1 = M1/Mr.
Per |e| bin, in the solve window and in the region carrying the shift: copies mean, flow - copies per seed (paired,
same galaxies), and the residual's standard error (dominated by the copies' finite-sample noise).
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/gresp_copies.py [N_GALAXIES]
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
import bulk  # noqa: E402
import centroid as C  # noqa: E402
import shear  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D, FL = f"{S}/data", f"{S}/flows"
NG = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
H = 0.02
CUT = (1200.0, 1.5)
FLOWS = {"bdg2w20": ["bw32wgd:8", "bw32wgd:11", "bw32wgd:12"], "bdg2w22": ["bw32wgd:10", "bw32wgd:13"]}
if os.environ.get("GRESP_FLOWS"):   # e.g. "bdg2w20=bw32wgd:8,bw32wgd:11,bw32wgdm:8,bw32wgdm:11" (flow tag : seed)
    FLOWS = {k: v.split(",") for k, v in (x.split("=") for x in os.environ["GRESP_FLOWS"].split(";"))}
REGIONS = {"window": ((2200.0, 90000.0), (2.2, 3.5)), "hot": ((9000.0, 20000.0), (2.9, 3.4))}
EB = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
CH = 4096
e1 = lambda m: m[:, 2] / m[:, 1]


def chain_m(fl, m0, sx):
    chart, sh, ad, lay = C._chart(fl), C._shear_layer(fl), C._adapter_layer(fl), C._sigmax_layer(fl)
    cnd = lambda g: jnp.concatenate([jnp.array([g, 0.0], jnp.float32), sx])

    def one(mi):
        u = sh.transform(chart.transform(mi), cnd(0.0))
        out = []
        for g in (H, -H):
            zz = sh.inverse(u, cnd(g))
            zz = ad.inverse_and_log_det(zz, cnd(g))[0]
            out.append(chart.inverse(lay.inverse_and_log_det(zz, cnd(g))[0]))
        return jnp.stack(out)
    f = eqx.filter_jit(jax.vmap(one))
    return np.concatenate([np.asarray(f(jnp.asarray(m0[i:i + CH], jnp.float32)), np.float64)
                           for i in range(0, len(m0), CH)])


hdr = " ".join(f"{a:.2f}-{b:.2f}".rjust(10) for a, b in zip(EB[:-1], EB[1:]))
out = {}
for t, seeds in FLOWS.items():
    with fitsio.FITS(f"{D}/copies_bulgedisc_g2_{t}_tn15c.fits") as f:
        gal = f["GALAXIES"].read(rows=np.arange(NG))
        gcol = f["COPIES"].read_column("gal")
        nrow = int(np.searchsorted(gcol, NG))          # copies are grouped by gal, ascending
        assert np.all(np.diff(gcol[:nrow]) >= 0)
        del gcol
        copies = f["COPIES"][0:nrow]
    sx_np = np.asarray(gal["cov_odd"][0], np.float64)
    m0 = np.asarray(gal["moments"], np.float64)
    tgt = {}
    for g in (H, -H):
        mean, keep = C.weighted_copy_mean(copies, gal, sx_np, g=(g, 0.0), lens=True)
        full = np.full((NG, 5), np.nan)
        full[keep] = mean
        tgt[g] = full
    del copies
    r_cp = (e1(tgt[H]) - e1(tgt[-H])) / (2 * H)
    m_train = shear.load(f"{D}/moments_bulgedisc_g2_{t}.fits")[0]
    r_fl = {}
    for s in seeds:
        fl = bulk.load_flow(f"{FL}/centroid_n15c_{s.split(':')[0]}_{t}_s{s.split(':')[1]}.eqx", m_train[:20000], key=jr.key(0),
                            shear=True, centroid=True, adapter=True)
        mp = chain_m(fl, m0, jnp.asarray(sx_np, jnp.float32))
        r_fl[s] = (e1(mp[:, 0]) - e1(mp[:, 1])) / (2 * H)
        print(f"done {t} s{s}", flush=True)
    out[t] = dict(m0=m0, r_cp=r_cp, r_fl=r_fl)

    e = np.hypot(m0[:, 2], m0[:, 3]) / m0[:, 1]
    rr = m0[:, 1] / m0[:, 0]
    ok = np.asarray(bulk.selected(m0, CUT)) & np.isfinite(r_cp)
    for r, ((f0, f1), (r0, r1)) in REGIONS.items():
        reg = ok & (m0[:, 0] >= f0) & (m0[:, 0] < f1) & (rr >= r0) & (rr < r1)
        bins = [reg & (e >= a) & (e < b) for a, b in zip(EB[:-1], EB[1:])]
        print(f"\n=== {t}, region {r} ({reg.sum()} galaxies), d e1/dg1 ===  |e| {hdr}")
        print(f"{'N':30s} " + " ".join(f"{w.sum():10d}" for w in bins))
        print(f"{'copies mean':30s} " + " ".join(f"{r_cp[w].mean():+10.4f}" for w in bins))
        for s in seeds:
            d = r_fl[s] - r_cp
            print(f"{f'flow s{s} - copies':30s} " + " ".join(f"{d[w].mean():+10.5f}" for w in bins))
            print(f"{'   se':30s} " + " ".join(f"{d[w].std() / np.sqrt(w.sum()):10.5f}" for w in bins))
        for s in seeds[1:]:
            d = r_fl[s] - r_fl[seeds[0]]
            print(f"{f'flow s{s} - s{seeds[0]}':30s} " + " ".join(f"{d[w].mean():+10.5f}" for w in bins))
np.save(f"{S}/final/nested/gresp_copies{os.environ.get('GRESP_OUT', '')}.npy", np.array([out], dtype=object))
print("\nGRESP COPIES DONE")
