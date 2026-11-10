"""DIAGNOSTIC ONLY -- flow-free selection terms from the template copies, to bisect the desv size-ceiling residual.
(2026-10-17; user: "give it a shot".  Production selection terms stay flow-only.)

bias.py's fd path, P_s(g) = mean over prior draws of window_prob(m(g), K) with the 9-point stencil at h, but the
draws are the culled noisy-template copies (tn15c): each galaxy at one random target condition (its Sigma_X in
the eq-36 weight, its C_M - <C_tmpl> as K), each copy lensed by its own dm_dg/d2m_dg2, weight
log_weights(g) with |J| lensed, self-normalised at every stencil point.  window_prob carries --window-taper
0.05 150 and --window-jacobian full like the runs.  Each window is then re-solved on the saved 1M PQR with these
terms (N_ns from that window's solve log) next to the flow's own terms from the same log.  Jackknife over 32
galaxy chunks for the copies' terms and the m1 they give.  Two normalisations: global self-normalised and
per galaxy (each template's copies sum to one at every stencil point) (target Q/R held fixed: their bootstrap bar is common).
Usage: python dev/copies_selection_terms.py [PQR] [LOGDIR]   (defaults pqr/nersc/desv_tnc15c_bw32_1m.npz pqr/nersc)
Env (2026-10-23): DATA dir, COPIES / TGT (zero-arm targets: C_M, Sigma_X) / TD (templates: <C_tmpl>) file names, OUT sums
file; windows without a solve_<tag>.log in LOGDIR are skipped (a "_run1" tag falls back to the plain one).
"""
import os, re, sys
sys.path.insert(0, "."); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, jax, jax.numpy as jnp, bfd
import bias as B
from imsims.copies import log_weights, log_jacobian

D = os.environ.get("DATA", "../bfd_cnf_imsims/data") + "/"
PQR = sys.argv[1] if len(sys.argv) > 1 else "pqr/nersc/desv_tnc15c_bw32_1m.npz"
LOGS = sys.argv[2] if len(sys.argv) > 2 else "pqr/nersc"
H, NCH, SUB = 0.005, 32, 131072
NROWS = int(os.environ.get("NROWS", 0))              # quick-test limit on copies rows
B.WINDOW_TAPER = (0.05, 150.0)
WIN = {  # name: (log tag, size, flux)
    "full90k": ("full90k_sd0", (2.2, 3.5), (2200, 90000)), "sel20k": ("sel20k_sd0_run1", (2.2, 3.5), (2200, 20000)),
    "sz34": ("sz34_sd0", (2.2, 3.4), (2200, 20000)), "sz33": ("sz33_sd0", (2.2, 3.3), (2200, 20000)),
    "sz32": ("sz32_sd0", (2.2, 3.2), (2200, 20000)), "sz31": ("sz31_sd0", (2.2, 3.1), (2200, 20000)),
    "sz30": ("sz30_sd0", (2.2, 3.0), (2200, 20000)), "fl3k": ("fl3k_sd0", (2.2, 3.5), (3000, 20000)),
    "cv6win": ("cv6win_sd0", (2.2, 3.2), (3000, 20000)),
    # 2026-10-25: the bw32wg_s6 upper-edge scan (full90k with Mr/Mf upper moved) and its mapped / bright-edge solves
    **{f"u{u}": (f"u{u}_sd0", (2.2, u / 10), (2200, 90000)) for u in (33, 34, 36, 37, 38)},
    "e_fhi": ("e_fhi", (2.2, 3.5), (2200, 92575)), "map90k": ("map90k_sd0", (2.272, 3.677), (2278, 92575))}
STENCIL = [(0, 0), (H, 0), (-H, 0), (0, H), (0, -H), (H, H), (H, -H), (-H, H), (-H, -H)]
rng = np.random.default_rng(0)

for k_, (log_, _, _) in list(WIN.items()):
    if not os.path.exists(f"{LOGS}/solve_{log_}.log"):
        if os.path.exists(f"{LOGS}/solve_{log_.replace('_run1', '')}.log"):
            WIN[k_] = (log_.replace("_run1", ""),) + WIN[k_][1:]
        else:
            del WIN[k_]
print("windows:", list(WIN))
tg = fitsio.read(D + os.environ.get("TGT", "targets_bdg2_g0_1m_desv.fits"), columns=["cov", "cov_odd"])
sx_t = np.asarray(tg["cov_odd"], np.float64)
kern = np.asarray(bfd.MomentCovariance.bulkUnpack(tg["cov"]), np.float32)
kern = kern - B.template_cov(D + os.environ.get("TD", B.TRAIN_DATA["bulgedisc_g2n_1m_desv"])).astype(np.float32)
del tg


@jax.jit
def Fall(m, k):   # (9 windows,) window_prob at one stencil point
    return jnp.stack([B.window_prob(m, k, size, flux) for _, size, flux in WIN.values()])


f = fitsio.FITS(D + os.environ.get("COPIES", "copies_bulgedisc_g2_bdg2d_tn15c.fits"))["COPIES"]
gal = f.read_column("gal", rows=np.arange(NROWS or f.get_nrows()))
cuts = np.flatnonzero(np.diff(gal)) + 1
bounds = [0] + [int(cuts[np.searchsorted(cuts, k * len(gal) // NCH)]) for k in range(1, NCH)] + [len(gal)]
t_gal = rng.integers(0, len(sx_t), int(gal.max()) + 1)
S = np.zeros((NCH, len(STENCIL), len(WIN)))           # sum w F
W = np.zeros((NCH, len(STENCIL)))                      # sum w
SG = np.zeros((NCH, len(STENCIL), len(WIN)))          # per-galaxy normalised: sum over galaxies of (sum w F / sum w)
NG = np.zeros((NCH, len(STENCIL)))                     # galaxies with weight at every stencil point
n_unphys, n_nonfinF, f_rng = 0, 0, [np.inf, -np.inf]
for ci, (i0, i1) in enumerate(zip(bounds[:-1], bounds[1:])):
    c = f.read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"], rows=np.arange(i0, i1))
    m0 = np.asarray(c["moments"], np.float64)
    t = t_gal[c["gal"]]
    _, inv = np.unique(c["gal"], return_inverse=True); ng = int(inv.max()) + 1
    Wg, Sg = np.zeros((len(STENCIL), ng)), np.zeros((len(STENCIL), len(WIN), ng))
    lens = lambda g1, g2: (m0 + g1 * c["dm_dg"][:, 0] + g2 * c["dm_dg"][:, 1] + 0.5 * g1 * g1 * c["d2m_dg2"][:, 0]
                           + g1 * g2 * c["d2m_dg2"][:, 1] + 0.5 * g2 * g2 * c["d2m_dg2"][:, 2])
    # bias.py's selection guard (2026-10-23): physical (Mf > 0, J > 0) at EVERY stencil point, else the copy is dropped
    # at all nine -- window_prob's F is a probability only for J > 0 (it reached 1e300 on unguarded copies here)
    phys = np.all([(ml[:, 0] > 0) & B.bulk.physical(ml) for ml in (lens(*g) for g in STENCIL)], axis=0)
    n_unphys += int((~phys).sum())
    # F at every stencil point first: a copy whose F is non-finite at ANY point is dropped at all nine (paired), the
    # copies' analogue of bias.py's finiteness mask -- E[J] under the kernel can vanish (float32) for physical copies too
    Fs = np.empty((len(STENCIL), len(WIN), len(m0)))
    for si, g in enumerate(STENCIL):
        ml = lens(*g)
        for j in range(0, len(ml), SUB):
            sl = slice(j, j + SUB)
            Fs[si, :, sl] = np.asarray(Fall(jnp.asarray(ml[sl], jnp.float32), jnp.asarray(kern[t[sl]])), np.float64)
    finF = np.isfinite(Fs).all(axis=(0, 1))
    n_nonfinF += int((phys & ~finF).sum())
    phys &= finF
    for si, (g1, g2) in enumerate(STENCIL):
        ml = lens(g1, g2)
        lw = log_weights(c, sx_t[t], g=np.array([g1, g2])) + log_jacobian(ml) - log_jacobian(m0)
        w = np.where(np.isfinite(lw) & phys, np.exp(lw), 0.0)
        W[ci, si] = w.sum()
        Wg[si] = np.bincount(inv, weights=w, minlength=ng)
        F = Fs[si]
        Fw = np.where(w > 0, F * w, 0.0)
        f_rng[0], f_rng[1] = min(f_rng[0], F[:, w > 0].min(initial=np.inf)), max(f_rng[1], F[:, w > 0].max(initial=-np.inf))
        S[ci, si] += Fw.sum(1)
        for k in range(len(WIN)):
            Sg[si, k] += np.bincount(inv, weights=Fw[k], minlength=ng)
    ok = np.all(Wg > 0, axis=0)
    SG[ci] = (Sg[:, :, ok] / Wg[:, None, ok]).sum(-1); NG[ci] = ok.sum()
    print(f"  chunk {ci + 1}/{NCH} rows {i1}/{len(gal)}", file=sys.stderr, flush=True)


def terms(S_, W_):
    P = S_ / W_[:, None]                                # (9 stencil, windows)
    ps = P[0]
    qs = np.stack([P[1] - P[2], P[3] - P[4]], 1) / (2 * H)
    rs = np.zeros((len(WIN), 2, 2))
    rs[:, 0, 0] = (P[1] - 2 * P[0] + P[2]) / H ** 2
    rs[:, 1, 1] = (P[3] - 2 * P[0] + P[4]) / H ** 2
    rs[:, 0, 1] = rs[:, 1, 0] = (P[5] - P[6] - P[7] + P[8]) / (4 * H ** 2)
    return ps, qs, rs


num = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
z = np.load(PQR)
qr = {k: (z[f"{k}_q"], z[f"{k}_r"]) for k in ("plus", "minus")}
fin, sane = B.sane_targets(qr); keep = fin & sane
q = {a: (qr[a][0][keep], qr[a][1][keep]) for a in qr}
setup = {}
for name, (log, size, flux) in WIN.items():
    txt = open(f"{LOGS}/solve_{log}.log").read()
    flow_t = (float(re.search(r"P_s = " + num, txt)[1]),
              np.array(re.search(r"Q_s = \(" + num + r", " + num, txt).groups(), float),
              np.array(re.search(r"R_s = \[\[" + num + r", " + num + r"\], \[" + num + r", " + num, txt).groups(), float).reshape(2, 2))
    nns = list(map(int, re.search(r"excluded \(drives the correction\): plus (\d+), minus (\d+)", txt).groups()))
    sel = tuple(B.window_mask(z[f"obs_{a}"], size, flux)[keep] for a in ("plus", "minus"))
    setup[name] = (flow_t, nns, sel)


def m1(name, ps, qs, rs):
    _, nns, sel = setup[name]
    ns = ((nns[0], ps, qs, rs), (nns[1], ps, qs, rs))
    return B.bias(q["plus"][0], q["plus"][1], q["minus"][0], q["minus"][1], 0.02, sel=sel, ns=ns)[0]


print(f"copies dropped as unphysical at some stencil point: {n_unphys}, with non-finite F: {n_nonfinF}, of {len(gal)}; F on kept copies in [{f_rng[0]:.4g}, {f_rng[1]:.4g}]")
np.savez(os.environ.get("OUT", "logs/desv/copies_selection_terms_sums.npz"), S=S, W=W, SG=SG, NG=NG, windows=list(WIN))
for label, (S, W) in (("global (one sum over all copies)", (S, W)), ("per galaxy (each template unit mass at every g)", (SG, NG))):
    St, Wt = S.sum(0), W.sum(0)
    print(f"\n######## normalisation: {label}")
    wq = (Wt[1] - Wt[2]) / (2 * H) / Wt[0]; wr = (Wt[1] - 2 * Wt[0] + Wt[2]) / H ** 2 / Wt[0]
    print(f"copies total weight vs g1: dW/dg / W = {wq:+.4f}, d2W/dg2 / W = {wr:+.4f} (self-normalising removes this; 0 if the eq-36 weights keep unit mass under shear)")
    cps, cqs, crs = terms(St, Wt)
    jk = [terms(St - S[i], Wt - W[i]) for i in range(NCH)]
    print(f"{PQR}: copies selection terms (h = {H}, taper {B.WINDOW_TAPER}, jac full, kernel C_M - <C_tmpl>), "
          f"{len(gal)} copies in {NCH} galaxy chunks;  DIAGNOSTIC ONLY")
    print(f"{'window':>8s} {'P_s flow':>9s} {'copies':>8s} {'R_s11 flow':>11s} {'copies':>16s} "
          f"{'m1 flow terms':>14s} {'m1 copies terms':>22s} {'copies - flow':>22s}")
    for k, name in enumerate(WIN):
        (fps, fqs, frs), _, _ = setup[name]
        mf = m1(name, fps, fqs, frs)
        mc = m1(name, cps[k], cqs[k], crs[k])
        mj = np.array([m1(name, j[0][k], j[1][k], j[2][k]) for j in jk])
        err = lambda v: np.sqrt((NCH - 1) / NCH * ((v - v.mean()) ** 2).sum())
        r11j = np.array([j[2][k, 0, 0] for j in jk])
        print(f"{name:>8s} {fps:>9.4f} {cps[k]:>8.4f} {frs[0, 0]:>+11.4f} {crs[k, 0, 0]:>+8.4f}+/-{err(r11j):.4f} "
              f"{mf:>+14.5f} {mc:>+12.5f}+/-{err(mj):.5f} {mc - mf:>+12.5f}+/-{err(mj):.5f}")

    # window-to-window differences of m1 with the COPIES' terms, jackknife over the copies (selection MC only;
    # the target-sample part of each difference is the paired bootstrap already measured with the flow's terms)
    base = "sel20k"
    kb = list(WIN).index(base)
    mcb = m1(base, cps[kb], cqs[kb], crs[kb]); mjb = np.array([m1(base, j[0][kb], j[1][kb], j[2][kb]) for j in jk])
    print(f"\nrelative to {base}:  {'flow terms':>11s} {'copies terms':>24s}")
    for k, name in enumerate(WIN):
        if name in (base, "full90k"):
            continue
        (fps, fqs, frs), _, _ = setup[name]
        (bps, bqs, brs), _, _ = setup[base]
        df = m1(name, fps, fqs, frs) - m1(base, bps, bqs, brs)
        mj = np.array([m1(name, j[0][k], j[1][k], j[2][k]) for j in jk]) - mjb
        dc = m1(name, cps[k], cqs[k], crs[k]) - mcb
        print(f"{name:>8s}  {df:>+11.5f} {dc:>+12.5f}+/-{np.sqrt((NCH - 1) / NCH * ((mj - mj.mean()) ** 2).sum()):.5f}")
