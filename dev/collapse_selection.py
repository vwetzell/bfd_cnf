"""Selection side of the collapse test (dev/collapse_test.py): P_s, Q_s, R_s from the copy cloud vs the collapsed
(point-per-template) prior, and the m1 each gives on a saved flow PQR.  (2026-10-26)  DIAGNOSTIC ONLY, GPU.

As dev/copies_selection_terms.py (bias.py's fd stencil at h, window_prob with taper 0.05 150 and jac full, kernel
C_M - <C_tmpl>, copies lensed by their own derivatives, eq-36 weights with X and |J| lensed, bias.py's physical
guard at every stencil point), at the one fixed target condition, for two priors on the SAME kept copies:
  cloud      every copy, weight w_u(g), F(m_u(g))
  collapsed  one atom per galaxy at mbar_G(g) = <m_u(g)>_w, weight W_G(g) = SUM_u w_u(g), F(mbar_G(g))
Two normalisations, as copies_selection_terms: global (SUM w F / SUM w) and per galaxy (each template unit mass at
every g; the centroid layer is a bijection and carries no W_G).  Target Q/R held fixed (the flow's PQR); N_ns from
each window's solve log.  Jackknife over 32 galaxy chunks, paired (both priors from the same chunks).
Usage: python dev/collapse_selection.py PQR LOGDIR
"""
import re, sys
sys.path.insert(0, "."); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, jax, jax.numpy as jnp
import bias as B
from imsims.copies import log_weights, log_jacobian

D = "../bfd_cnf_imsims/data/"
COP, TD, TGT = D + "copies_bulgedisc_g2_bdg2w_tn15c.fits", D + "moments_bulgedisc_g2_bdg2w.fits", D + "targets_bdg2w_g0_1m_desv_fixed.fits"
PQR, LOGS = sys.argv[1], sys.argv[2]
H, NCH, SUB = 0.005, 32, 131072
B.WINDOW_TAPER = (0.05, 150.0)
WIN = {"full90k": ((2.2, 3.5), (2200, 90000)), "sel20k": ((2.2, 3.5), (2200, 20000)), "cv6win": ((2.2, 3.2), (3000, 20000)),
       **{f"u{u}": ((2.2, u / 10), (2200, 90000)) for u in (33, 34, 36, 37, 38)}}
STENCIL = [(0, 0), (H, 0), (-H, 0), (0, H), (0, -H), (H, H), (H, -H), (-H, H), (-H, -H)]
sx = np.asarray(fitsio.read(TGT, rows=[0], columns=["cov_odd"])["cov_odd"][0], np.float64)
kern = jnp.asarray(B.load_cov(TGT) - B.template_cov(TD), jnp.float32)


@jax.jit
def Fall(m):
    return jnp.stack([B.window_prob(m, kern, size, flux) for size, flux in WIN.values()])


def F(m):
    return np.concatenate([np.asarray(Fall(jnp.asarray(m[j:j + SUB], jnp.float32)), np.float64)
                           for j in range(0, len(m), SUB)], 1)


f = fitsio.FITS(COP)["COPIES"]
gal = f.read_column("gal")
cuts = np.flatnonzero(np.diff(gal)) + 1
bounds = [0] + [int(cuts[np.searchsorted(cuts, k * len(gal) // NCH)]) for k in range(1, NCH)] + [len(gal)]
del gal, cuts
nw, ns = len(WIN), len(STENCIL)
# [prior][norm]: numerator (NCH, stencil, window) and denominator (NCH, stencil)
S = {(p, n): np.zeros((NCH, ns, nw)) for p in ("cloud", "point") for n in ("global", "gal")}
W = {n: np.zeros((NCH, ns)) for n in ("global", "gal")}
nbad = [0, 0]   # copies dropped (unphysical or non-finite F), galaxies dropped (non-finite F at the collapsed atom)
for ci, (i0, i1) in enumerate(zip(bounds[:-1], bounds[1:])):
    c = f.read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"], rows=np.arange(i0, i1))
    m0 = np.asarray(c["moments"], np.float64)
    lens = lambda g1, g2: (m0 + g1 * c["dm_dg"][:, 0] + g2 * c["dm_dg"][:, 1] + 0.5 * g1 * g1 * c["d2m_dg2"][:, 0]
                           + g1 * g2 * c["d2m_dg2"][:, 1] + 0.5 * g2 * g2 * c["d2m_dg2"][:, 2])
    phys = np.all([(ml[:, 0] > 0) & B.bulk.physical(ml) for ml in (lens(*g) for g in STENCIL)], axis=0)
    Fcs = [F(lens(*g)) for g in STENCIL]                 # (windows, copies) per stencil point
    # as copies_selection_terms: a copy with non-finite F at ANY stencil point is dropped at all nine, from BOTH priors
    phys &= np.all([np.isfinite(x).all(0) for x in Fcs], axis=0)
    _, inv = np.unique(c["gal"], return_inverse=True)
    ng = int(inv.max()) + 1
    per = []
    for si, (g1, g2) in enumerate(STENCIL):
        ml = lens(g1, g2)
        lw = log_weights(c, sx, g=np.array([g1, g2])) + log_jacobian(ml) - log_jacobian(m0)
        w = np.where(np.isfinite(lw) & phys, np.exp(lw), 0.0)
        Wg = np.bincount(inv, weights=w, minlength=ng)
        mb = np.stack([np.bincount(inv, weights=w * ml[:, k], minlength=ng) for k in range(5)], 1) / np.maximum(Wg, 1e-300)[:, None]
        per.append((w, Wg, mb))
    ok = np.all([p[1] > 0 for p in per], axis=0)          # galaxies with mass at every stencil point
    assert np.all([B.bulk.physical(p[2][ok]) & (p[2][ok, 0] > 0) for p in per]), "a collapsed atom left the physical region"
    Fps = [np.zeros((nw, ng)) for _ in STENCIL]
    for si, (w, Wg, mb) in enumerate(per):
        Fps[si][:, ok] = F(mb[ok])
    okp = ok & np.all([np.isfinite(x).all(0) for x in Fps], axis=0)
    nbad[0] += int((~phys).sum()); nbad[1] += int((ok & ~okp).sum())
    ok = okp
    for si, (w, Wg, mb) in enumerate(per):
        Fc, Fp = Fcs[si], Fps[si][:, ok]
        Fw = np.where(w > 0, Fc * w, 0.0)
        Sg = np.stack([np.bincount(inv, weights=Fw[k], minlength=ng) for k in range(nw)])[:, ok]
        S["cloud", "global"][ci, si] = Sg.sum(1)
        S["point", "global"][ci, si] = (Fp * Wg[ok]).sum(1)
        W["global"][ci, si] = Wg[ok].sum()
        S["cloud", "gal"][ci, si] = (Sg / Wg[ok]).sum(1)
        S["point", "gal"][ci, si] = Fp.sum(1)
        W["gal"][ci, si] = ok.sum()
    print(f"  chunk {ci + 1}/{NCH}: {ok.sum()} galaxies", file=sys.stderr, flush=True)
    del c, per, Fcs, Fps


def terms(S_, W_):
    P = S_ / W_[:, None]
    qs = np.stack([P[1] - P[2], P[3] - P[4]], 1) / (2 * H)
    rs = np.zeros((nw, 2, 2))
    rs[:, 0, 0] = (P[1] - 2 * P[0] + P[2]) / H ** 2
    rs[:, 1, 1] = (P[3] - 2 * P[0] + P[4]) / H ** 2
    rs[:, 0, 1] = rs[:, 1, 0] = (P[5] - P[6] - P[7] + P[8]) / (4 * H ** 2)
    return P[0], qs, rs


z = np.load(PQR)
qr = {k: (z[f"{k}_q"], z[f"{k}_r"]) for k in ("plus", "minus")}
fin, sane = B.sane_targets(qr); keep = fin & sane
q = {a: (qr[a][0][keep], qr[a][1][keep]) for a in qr}
num = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
setup = {}
for name, (size, flux) in WIN.items():
    txt = open(f"{LOGS}/solve_{name}_sd0.log").read()
    nns = list(map(int, re.search(r"excluded \(drives the correction\): plus (\d+), minus (\d+)", txt).groups()))
    sel = tuple(B.window_mask(z[f"obs_{a}"], size, flux)[keep] for a in ("plus", "minus"))
    flow = (float(re.search(r"P_s = " + num, txt)[1]),
            float(re.search(r"R_s = \[\[" + num, txt)[1]),
            float(re.search(r"windowed, corrected:\s+m1 = " + num, txt)[1]))
    setup[name] = (nns, sel, flow)


def m1(name, ps, qs, rs):
    nns, sel, _ = setup[name]
    return B.bias(q["plus"][0], q["plus"][1], q["minus"][0], q["minus"][1], 0.02, sel=sel,
                  ns=((nns[0], ps, qs, rs), (nns[1], ps, qs, rs)))[0]


print(f"dropped: {nbad[0]} copies, {nbad[1]} galaxies")
err = lambda v: np.sqrt((NCH - 1) / NCH * ((v - v.mean()) ** 2).sum())
for norm in ("global", "gal"):
    Wt = W[norm]
    t = {p: terms(S[p, norm].sum(0), Wt.sum(0)) for p in ("cloud", "point")}
    jk = {p: [terms(S[p, norm].sum(0) - S[p, norm][i], Wt.sum(0) - Wt[i]) for i in range(NCH)] for p in ("cloud", "point")}
    print(f"\n#### normalisation: {norm};  m1 x1e3 on {PQR} with each prior's selection terms (target Q/R fixed)")
    print(f"{'window':>8s} {'P_s cloud':>9s} {'point-cloud':>12s} {'R_s11 cloud':>11s} {'point-cloud':>12s}"
          f" {'m1 cloud':>9s} {'m1 point':>9s} {'point-cloud':>16s}   flow: P_s R_s11 m1")
    for k, name in enumerate(WIN):
        mc = m1(name, t["cloud"][0][k], t["cloud"][1][k], t["cloud"][2][k])
        mp = m1(name, t["point"][0][k], t["point"][1][k], t["point"][2][k])
        dj = np.array([m1(name, a[0][k], a[1][k], a[2][k]) - m1(name, b[0][k], b[1][k], b[2][k])
                       for a, b in zip(jk["point"], jk["cloud"])])
        dps = t["point"][0][k] - t["cloud"][0][k]
        drs = t["point"][2][k, 0, 0] - t["cloud"][2][k, 0, 0]
        fl = setup[name][2]
        print(f"{name:>8s} {t['cloud'][0][k]:>9.4f} {dps:>+12.2e} {t['cloud'][2][k, 0, 0]:>+11.4f} {drs:>+12.2e}"
              f" {1e3 * mc:>+9.2f} {1e3 * mp:>+9.2f} {1e3 * (mp - mc):>+9.3f}±{1e3 * err(dj):.3f}"
              f"   {fl[0]:.4f} {fl[1]:+.4f} {1e3 * fl[2]:+.2f}")
