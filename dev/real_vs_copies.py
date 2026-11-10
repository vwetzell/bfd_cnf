"""Copies vs the pixel process, paired per galaxy (2026-11-09).  CPU, no flow.  Rule: FINAL_VALIDATION_RESULTS.md
"Copies vs pixel process".

For each noiseless bulgedisc_g2 galaxy (template PSF, target noise NOISE):
  real   K noise fields x antithetic sign; the galaxy rendered at g1 = +-H with the SAME field, measured exactly as the
         catalogs are (sim._measure: recenter; badcenter pairs dropped): mean of (M1(+) - M1(-)) / 2H.  ctrl = the
         noiseless galaxy's own FD at H (its O(H^2) error is subtracted from real).
  model  the pipeline's noisy-target likelihood with the flow equal to the copies,
         P(D) ~ J(D) SUM_u da L(X_u) N(D - M_u; C)  (bias.py TARGET_JAC; Tr(B C) = 0 checked per galaxy),
         whose mean is the copy mean of M1 + (C grad J / J)_M1 under weights da L(X) J(M): d/dg1 of that.
  copies the same without the J-tilt term (= dev/copy_label_render.py's R_gal; asserted equal to copy_label_recentre.label).
ref = the galaxy's analytic template dm_dg (M1, g1).
Usage: python dev/real_vs_copies.py OUT.npz [N_PER_BIN_SCALE] [K] [PROCS]      (SELFTEST=1: 3 galaxies)
"""
import os
import sys

sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import fitsio
import bfd
from multiprocessing import get_context
from imsims import sim, copies as CP
from copy_label_recentre import label

D = "../bfd_cnf_imsims/data/"
OUT = sys.argv[1]
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
K = int(sys.argv[3]) if len(sys.argv) > 3 else 25
PROCS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
N_ALL, SEED, POP, NOISE, H, SRANGE = 500000, 0, "bulgedisc_g2", 2.289, 0.01, 1.5
EDGES = [2200, 3500, 6000, 12000, 30000, 90000]
NBIN = [6000, 6000, 4000, 2000, 1000]
SHARE = np.array([0.175, 0.248, 0.261, 0.205, 0.111])     # Fisher share per bin on the targets (mx4 s7, fixed pops)
_P = CP._P


def tcols(tl):
    ev = np.array([np.asarray(t.even, float) for t in tl]); od = np.array([np.asarray(t.odd, float) for t in tl])
    return ev[:, :, _P.D0], ev[:, :, _P.DG1], od[:, :, _P.D0], od[:, :, _P.DG1], np.array([t.nda for t in tl])


def model_resp(m, Dm, X, DX, da, Si, C, tilt=True):
    """d/dg1 of the weighted mean of f = M1 (+ (C grad J / (J + TrBC))_M1), weights da exp(-X Si X / 2) (J + TrBC)."""
    trbc = 0.25 * (C[1, 1] - C[2, 2] - C[3, 3])
    J = 0.25 * (m[:, 1] ** 2 - m[:, 2] ** 2 - m[:, 3] ** 2) + trbc
    dJ = 0.5 * (m[:, 1] * Dm[:, 1] - m[:, 2] * Dm[:, 2] - m[:, 3] * Dm[:, 3])
    grad = lambda a: 0.5 * np.stack([0 * a[:, 0], a[:, 1], -a[:, 2], -a[:, 3], 0 * a[:, 0]], 1)
    lw = np.log(da) - 0.5 * np.einsum("ni,ij,nj->n", X, Si, X) + np.log(J)
    lw1 = -np.einsum("ni,ij,nj->n", DX, Si, X) + dJ / J
    w = np.exp(lw - lw.max()); w /= w.sum()
    f, f1 = m[:, 2].copy(), Dm[:, 2].copy()
    if tilt:
        t = grad(m) @ C[2] / J
        f += t
        f1 += grad(Dm) @ C[2] / J - t * dJ / J
    return w @ f1 + w @ ((f - w @ f) * (lw1 - w @ lw1))


def one(args):
    i, g, off = args
    wt = bfd.KBlackmanHarris(weightSigma=sim.WEIGHT_SIGMA)
    _, draw = sim.POPULATIONS[POP]
    gal, gp, gm = (draw(g, shear=(s, 0.0)) for s in (0.0, H, -H))
    mc0 = sim._measure(gal, wt, NOISE)
    cov = mc0.getCovariance(); C = np.asarray(cov.even, float); odd = np.asarray(cov.odd, float)
    m0 = np.asarray(mc0.getMoment(0.0, 0.0).even, float)
    ref = float(np.asarray(mc0.getTemplate(0.0, 0.0).even, float)[2, _P.DG1])
    kw = dict(sigmaXY=np.sqrt(odd[0, 0]), sigmaFlux=np.sqrt(C[0, 0]), sn_min=0.0, sigmaMax=CP.SIGMA_MAX * SRANGE,
              sigmaStep=CP.SIGMA_STEP / SRANGE, xy_max=CP.XY_MAX, xy_offset=off)
    r = mc0.makeTemplates(**kw)
    if not r[0] or r[1][0] is None:
        return None
    m, Dm, X, DX, da = tcols(r[1])
    Si = np.linalg.inv(odd)
    rcop, rmod = model_resp(m, Dm, X, DX, da, Si, C, tilt=False), model_resp(m, Dm, X, DX, da, Si, C)
    m1 = lambda img: (lambda mc: (float(np.asarray(mc.getMoment(0.0, 0.0).even)[2]),
                                  sim.fill_row(np.zeros(1, sim.ROW_DTYPE)[0], mc)["badcenter"]))(sim._measure(img, wt, NOISE))
    ctrl = (m1(gp)[0] - m1(gm)[0]) / (2 * H)
    rs, nbad = [], 0
    for k in range(K):
        n = np.random.default_rng([SEED, 7, i, k]).normal(0.0, NOISE, gal.shape)
        for s in (1.0, -1.0):
            (a, ba), (b, bb) = m1(gp + s * n), m1(gm + s * n)
            if ba or bb:
                nbad += 1
                continue
            rs.append((a - b) / (2 * H))
    rs = np.array(rs)
    return (i, m0, ref, rcop, rmod, ctrl, rs.mean(), rs.var(ddof=1) / len(rs), len(rs), nbad,
            float(4 * 0.25 * (C[1, 1] - C[2, 2] - C[3, 3]) / C[1, 1]),
            float(label(m, Dm, X, DX, da, Si, np.array([0]), np.zeros(len(m), int))[0][0]))


def report(z):
    Mf, sr = z["m0"][:, 0], z["m0"][:, 1] / z["m0"][:, 0]
    real = z["real"] - (z["ctrl"] - z["ref"])
    print(f"{len(Mf)} galaxies; badcenter pairs {z['nbad'].sum()} of {z['nbad'].sum() + z['nval'].sum()}; "
          f"FD ctrl/ref-1 median {1e3 * np.median(z['ctrl'] / z['ref'] - 1):+.4f}e-3; max |copies - label| "
          f"{np.max(np.abs(z['rcop'] - z['lab']) / np.abs(z['ref'])):.1e}; max |TrBC/Crr| {np.max(np.abs(z['trbc'])):.1e}")
    print("x1e-3 of <ref>     n   real/ref-1  model/ref-1  copies/ref-1  tilt part   (real-model)/ref   (real-copies)/ref")
    D, E = [], []
    for b in range(5):
        k = (Mf >= EDGES[b]) & (Mf < EDGES[b + 1]) & (sr >= 2.2) & (sr < 3.5)
        R = z["ref"][k].mean(); f = lambda x: 1e3 * (x[k].mean() / R - 1)
        d = 1e3 * (real[k] - z["rmod"][k]) / R; dc = 1e3 * (real[k] - z["rcop"][k]) / R
        D.append(d.mean()); E.append(d.std(ddof=1) / np.sqrt(k.sum()))
        print(f"Mf {EDGES[b]:>5}-{EDGES[b + 1]:<5} {k.sum():5d}  {f(real):+9.2f}  {f(z['rmod']):+10.2f}  {f(z['rcop']):+11.2f}  "
              f"{f(z['rmod']) - f(z['rcop']):+8.2f}   {D[-1]:+8.3f} +- {E[-1]:.3f}   {dc.mean():+8.3f} +- {dc.std(ddof=1) / np.sqrt(k.sum()):.3f}")
    DF, EF = float(SHARE @ D), float(np.sqrt(SHARE ** 2 @ np.square(E)))
    v = "COPIES" if DF <= -0.4 and DF <= -2 * EF else "NOT COPIES" if DF > -0.4 + 2 * EF else "INCONCLUSIVE"
    print(f"Delta_F (Fisher-weighted real - model) = {DF:+.3f} +- {EF:.3f} e-3   VERDICT {v}")


if __name__ == "__main__":
    T = np.asarray(fitsio.read(D + "moments_bulgedisc_g2_bdg2nw.fits", columns=["moments"])["moments"], float)
    sr = T[:, 1] / T[:, 0]
    nb = [3] * 5 if os.environ.get("SELFTEST") else [int(n * SCALE) for n in NBIN]
    rows = np.sort(np.concatenate([np.flatnonzero((T[:, 0] >= lo) & (T[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5))[:n]
                                   for lo, hi, n in zip(EDGES[:-1], EDGES[1:], nb)]))
    sample, _ = sim.POPULATIONS[POP]
    rng = np.random.default_rng(SEED)
    pop = sample(N_ALL, rng)
    offsets = rng.random((N_ALL, 2)) - 0.5
    with get_context("forkserver").Pool(PROCS) as p:
        out = [r for r in p.imap_unordered(one, [(int(i), pop[i], offsets[i]) for i in rows], chunksize=4) if r is not None]
    keys = ["idx", "m0", "ref", "rcop", "rmod", "ctrl", "real", "real_var", "nval", "nbad", "trbc", "lab"]
    z = {k: np.array(v) for k, v in zip(keys, zip(*out))}
    np.savez(OUT, **z)
    report(z)
    print(f"wrote {OUT}\nREAL_VS_COPIES DONE", flush=True)
