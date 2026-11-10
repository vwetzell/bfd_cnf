"""Copy-label template-noise correction for the centroid stage (2026-11-07; GAUSSIAN_TOY_DERIVATION.md §8.5, FINAL_VALIDATION
RESULTS 5.21 "copy-label").  No noiseless information: pure-noise stamps + the noisy template's own copies.

The centroid stage's response label R = d mbar/dg1 is built from copies lensed with the noisy template's raw dm_dg and
dxy_dg, so it carries the template's sheared noise twice (§8.5):
  N_A   moment part, E[. | T] ~ -G grad ln p_t(T): corrected by centroid.py --noise-g (template G, the shear stage's term);
  N_rec recentring part, Cov_w(m, -X^T Sigma^-1 Xdot_n): the lensed template ODD noise in the copy weights (D9).
To leading order in the copy jitter, N_rec_a = -g_a^T J^-1 Xdot_n with g_a = dM_a/du at the template centroid, J = dX/du.
With g_a = -H_a J^-1 n_X + grad M_a,n (galaxy Hessian times the template's own centroid offset, plus noise gradient):
    c_rec_a = E[N_rec_a] = < J^-1 , H_a J^-1 K1 - K2_a >_F,
    K1_kj = Cov(n_X,k, Xdot_n,j),   K2_a,ij = Cov(d_i M_a,n, Xdot_n,j)          (pure noise, per unit C_ff)
J, H_a from a weighted least-squares fit of each template's copies (X_u = X0 + J u; m_u quadratic in u), weights
da |J(m_u)| N(X_u; 0, dSigma) at the target dSigma.  The corrected label is R - c_rec (with --noise-g for N_A).

Modes:
  noise  N    : K1, K2 from N unit-variance pure-noise stamps (FD gradients at +/-EPS)  -> logs/copy_label_K.npz
  exact       : K1, K2 with NO noise images (user 2026-11-07): bfd's getTemplate is real-linear in kval and white
                noise has independent Re/Im kval parts of variance kvar (getCovariance's own sum), so Cov(L, Xdot_j) =
                the odd DG1 column of getTemplate on kval := (L's Im representer) x kvar x 1j.  n_X,k = -SUM f_odd,k Im kval,
                d_i M_a = -SUM f_a k_i Im kval (origin shift exp(i k.d)).  Window, PSF and noise level only.
                -> logs/copy_label_K_exact.npz
                CHECK (pre-agreed 2026-11-07, before running): PASS if (a) the same route reproduces getCovariance's C_ff
                and C_XX to 1e-5 relative and (b) every structure coefficient (K1 s3; K2 f, r, c s3; 1 I; 2 A) agrees
                with the stamp values (logs/copy_label_K.npz, projected as in build) within 3 SE, SE from the Gaussian
                product variance (Var L Var Xdot + Cov^2)/N_stamps.  Then build uses the exact file by default.
  build [K [TEMPLATES COPIES SX_TARGETS OUT]] : c_rec (n_gal, 5) for g1, scaled by each template's C_ff
                (defaults: exact K, the bdg2w set here, -> logs/copy_label_corr.npz; train_chain.sh passes its own set)
  validate    : against the render labels (logs/copy_label_render{,2}.npz): see the gate below.
VALIDATION GATE (pre-agreed, before running validate): cells Mf 2200-3000 / 3000-4500 / 4500-8000 / 8000-20000 x
Mr/Mf C 2.6-3.2, S2 3.35-3.5, S3 3.5-3.7, S4 3.7-3.9; y = label noise error / |<ref>| x1e3, raw = R_cur - R_b, corrected
= R_cur + nG_1 - c_rec_1 - R_b (nG: the --noise-g term).  PASS if every S3/S4 cell with |y_raw| > 3 sd has
|y_corr| <= max(0.3 |y_raw|, 2 sd) AND every C/S2 cell has |y_corr| <= 2 sd + 1.0.  Otherwise FAIL: no retrain.
Usage: python dev/copy_label_corr.py noise 40000 | build | validate"""
import os
import sys

sys.path.insert(0, "."); sys.path.insert(0, "../bfd_cnf_imsims")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402

D = "../bfd_cnf_imsims/data/"
COP, TD = D + "copies_bulgedisc_g2_bdg2w_tn15c.fits", D + "moments_bulgedisc_g2_bdg2w.fits"
EPS = 0.05          # FD step for the origin gradient (pixels)


def _noise_block(args):
    import bfd
    from imsims import sim, copies as CP
    P = CP._P
    lo, hi = args
    wt = bfd.KBlackmanHarris(weightSigma=sim.WEIGHT_SIGMA)
    row = np.zeros(1, dtype=sim.ROW_DTYPE)[0]
    K1, K2, cff = np.zeros((2, 2)), np.zeros((5, 2, 2)), 0.0
    for i in range(lo, hi):
        img = np.random.default_rng([20261107, i]).normal(0.0, 1.0, (sim.STAMP_N, sim.STAMP_N))
        mc = sim._measure(img, wt, 1.0, recenter=False)
        sim.fill_row(row, mc)
        t0 = mc.getTemplate(0.0, 0.0)
        od = np.asarray(t0.odd, float)
        nX, nXd = od[:, P.D0], od[:, P.DG1]                 # odd moments, their g1 shear derivative (noise sheared)
        grad = np.zeros((5, 2))
        for k, (dx, dy) in enumerate(((EPS, 0.0), (0.0, EPS))):
            ep = np.asarray(mc.getTemplate(dx, dy).even, float)[:, P.D0]
            em = np.asarray(mc.getTemplate(-dx, -dy).even, float)[:, P.D0]
            grad[:, k] = (ep - em) / (2 * EPS)
        K1 += np.outer(nX, nXd)
        K2 += np.einsum("ai,j->aij", grad, nXd)
        cff += row["cov"][0]
    return K1, K2, cff


def noise(n):
    from multiprocessing import get_context
    step = 1000
    with get_context("forkserver").Pool(int(os.environ.get("NPROC", 24))) as p:
        parts = p.map(_noise_block, [(a, min(a + step, n)) for a in range(0, n, step)])
    K1, K2, cff = (sum(x[i] for x in parts) for i in range(3))
    K1, K2 = K1 / cff, K2 / cff                              # per unit C_ff (sum over stamps cancels)
    # bootstrap-free error: split halves
    h = len(parts) // 2
    K1a = sum(x[0] for x in parts[:h]) / sum(x[2] for x in parts[:h])
    K1b = sum(x[0] for x in parts[h:]) / sum(x[2] for x in parts[h:])
    np.savez("logs/copy_label_K.npz", K1=K1, K2=K2, n=n, eps=EPS)
    print(f"K1 (per unit C_ff) = {np.array2string(K1, precision=6)}  (half-split diff {np.abs(K1a - K1b).max():.2e})")
    for a, nm in enumerate("f r 1 2 c".split()):
        print(f"K2[{nm}] = {np.array2string(K2[a], precision=5)}")
    print("NOISE DONE")


def exact():
    """K1, K2 per unit C_ff from the window, PSF and noise level alone (fixed-PSF catalog: one calculator)."""
    import bfd
    from imsims import sim, copies as CP
    P = CP._P
    STRUCT = _structures()
    mc = sim._measure(np.zeros((sim.STAMP_N, sim.STAMP_N)), bfd.KBlackmanHarris(weightSigma=sim.WEIGHT_SIGMA), 1.0,
                      recenter=False)
    mc._set_wt_f()
    kvar, kx, ky = mc._kvar, mc._kx, mc._ky
    cv = mc.getCovariance()
    cff, cxx = float(cv.even[0, 0]), float(cv.odd[0, 0])

    def odd_tmpl(rep):                         # odd template (D0, DG1 columns) on kval := 1j * rep * kvar
        mc._kval = (1j * rep * kvar).astype(complex)
        o = np.asarray(mc.getTemplate(0.0, 0.0).odd, float)
        return o[:, P.D0], o[:, P.DG1]
    fo, fe = mc._wt_f_odd, mc._wt_f_even
    K1 = np.stack([odd_tmpl(-fo[k])[1] for k in range(2)])                       # K1[k, j]
    K2 = np.stack([np.stack([odd_tmpl(-fe[a] * kk)[1] for kk in (kx, ky)]) for a in range(5)])   # K2[a, i, j]
    cxx_t = odd_tmpl(-fo[0])[0][0]                                               # Var n_X via the same route
    mc._kval = (fe[0] * kvar).astype(complex)
    cff_t = float(np.asarray(mc.getTemplate(0.0, 0.0).even, float)[0, P.D0])
    print(f"(a) route vs getCovariance: C_ff rel {cff_t / cff - 1:+.1e}, C_XX rel {cxx_t / cxx - 1:+.1e}")
    ok_a = abs(cff_t / cff - 1) < 1e-5 and abs(cxx_t / cxx - 1) < 1e-5
    # SE of the stamp means: Var(Xdot_j) from k-space draws Im kval ~ N(0, kvar) (no image), Var(L) exact
    rng = np.random.default_rng(1)
    xd = []
    for _ in range(400):
        mc._kval = (1j * rng.normal(size=kvar.shape) * np.sqrt(kvar)).astype(complex)
        xd.append(np.asarray(mc.getTemplate(0.0, 0.0).odd, float)[:, P.DG1])
    vxd = np.var(xd, 0)
    vL1 = np.array([np.sum(fo[k] ** 2 * kvar) for k in range(2)])
    vL2 = np.array([[np.sum((fe[a] * kk) ** 2 * kvar) for kk in (kx, ky)] for a in range(5)])
    St = np.load("logs/copy_label_K.npz")
    n = int(St["n"])
    se1 = np.sqrt((vL1[:, None] * vxd[None] + (K1) ** 2) / n) / cff
    se2 = np.sqrt((vL2[:, :, None] * vxd[None, None] + K2 ** 2) / n) / cff
    K1, K2 = K1 / cff, K2 / cff
    np.savez("logs/copy_label_K_exact.npz", K1=K1, K2=K2, exact=True, cff=cff)
    ok_b = True
    print(f"{'':6s}{'struct':>7s}{'exact':>12s}{'stamps':>12s}{'SE':>9s}{'z':>7s}")
    for nm, ex, stv, se, B in [("K1", K1, St["K1"], se1, STRUCT["s3"])] + [
            (f"K2[{c}]", K2[a], St["K2"][a], se2[a], STRUCT[b]) for a, (c, b) in enumerate(zip("fr12c", ("s3", "s3", "I", "A", "s3")))]:
        coef = lambda M: np.sum(M * B) / np.sum(B * B)
        s = np.sqrt(np.sum((se * B) ** 2)) / np.sum(B * B)
        z = (coef(stv) - coef(ex)) / s
        ok_b &= abs(z) <= 3
        print(f"{nm:6s}{'':>7s}{coef(ex):12.5f}{coef(stv):12.5f}{s:9.5f}{z:+7.2f}   off-structure |exact| max "
              f"{np.abs(ex - coef(ex) * B).max():.1e}")
    print(f"CHECK: {'PASS' if ok_a and ok_b else 'FAIL'}  (a) {ok_a}  (b) {ok_b}")


def _structures():
    return {"s3": np.diag([1.0, -1.0]), "I": np.eye(2), "A": np.array([[0.0, 1.0], [-1.0, 0.0]])}


def fit_JH(c, si):
    """Per galaxy (segments of the copies table): J (2x2) from X_u = X0 + J u, g_a, H_a from m_u = m0 + g u + u'Hu/2;
    weighted LS, weights da |J(m)| N(X; 0, dSigma)."""
    u, X, m, da = (np.asarray(c[k], np.float64) for k in ("u", "xy", "moments", "da"))
    gal = c["gal"]
    jm = 0.25 * (m[:, 1] ** 2 - m[:, 2] ** 2 - m[:, 3] ** 2)
    lw = np.log(da) - 0.5 * np.einsum("ni,ij,nj->n", X, si, X) + np.log(np.where(jm > 0, jm, np.nan))
    st = np.flatnonzero(np.r_[True, gal[1:] != gal[:-1]])
    seg = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(gal)]))
    mx = np.fmax.reduceat(np.where(np.isfinite(lw), lw, -np.inf), st)
    w = np.where(np.isfinite(lw), np.exp(lw - mx[seg]), 0.0)
    A1 = np.column_stack([np.ones(len(u)), u])                                  # (n, 3)
    A2 = np.column_stack([A1, 0.5 * u[:, 0] ** 2, u[:, 0] * u[:, 1], 0.5 * u[:, 1] ** 2])   # (n, 6)
    N1 = np.add.reduceat(w[:, None, None] * A1[:, :, None] * A1[:, None, :], st)
    B1 = np.add.reduceat(w[:, None, None] * A1[:, :, None] * X[:, None, :], st)
    N2 = np.add.reduceat(w[:, None, None] * A2[:, :, None] * A2[:, None, :], st)
    B2 = np.add.reduceat(w[:, None, None] * A2[:, :, None] * m[:, None, :], st)
    ok = (np.linalg.cond(N2) < 1e12) & (np.linalg.cond(N1) < 1e12)
    N1[~ok], N2[~ok] = np.eye(3), np.eye(6)
    c1 = np.linalg.solve(N1, B1)                                                # (G, 3, 2): rows 1,2 = d X / d u
    c2 = np.linalg.solve(N2, B2)                                                # (G, 6, 5)
    J = np.transpose(c1[:, 1:3, :], (0, 2, 1))                                 # J[k, i] = dX_k / du_i
    H = np.stack([np.stack([c2[:, 3], c2[:, 4]], -1), np.stack([c2[:, 4], c2[:, 5]], -1)], -2)   # (G, 5, 2, 2)
    return gal[st], J, H, ok


def c_rec(J, H, K1, K2):
    """< J^-1 , H_a J^-1 K1 - K2_a >_F per galaxy and moment a.  J (G,2,2), H (G,5,2,2)."""
    Ji = np.linalg.inv(J)
    M = np.einsum("gaik,gkl,lj->gaij", H, Ji, K1) - K2[None]
    return np.einsum("gij,gaij->ga", Ji, M)


def build(kpath="logs/copy_label_K_exact.npz", td=TD, cop=COP, sxpath=D + "targets_bdg2w_g0_1m_desv_fixed.fits",
          outp="logs/copy_label_corr.npz"):
    import fitsio
    import bias as B
    K = np.load(kpath)
    print(f"K from {kpath}")
    # project onto the structures isotropy fixes for g1 (removes the stamps' MC noise): K1, K2_f, K2_r, K2_c ~ sigma_3,
    # K2_1 ~ I, K2_2 ~ [[0, 1], [-1, 0]]
    s3, I2, A2 = np.diag([1.0, -1.0]), np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]])
    pr = lambda M, B: np.sum(M * B) / np.sum(B * B) * B
    K1 = pr(K["K1"], s3)
    K2 = np.stack([pr(K["K2"][0], s3), pr(K["K2"][1], s3), pr(K["K2"][2], I2), pr(K["K2"][3], A2), pr(K["K2"][4], s3)])
    K = {"K1": K1, "K2": K2}
    print(f"symmetrised: K1 = {K1[0, 0]:+.4f} s3; K2 f {K2[0][0, 0]:+.4f} s3, r {K2[1][0, 0]:+.3f} s3, "
          f"1 {K2[2][0, 0]:+.3f} I, 2 {K2[3][0, 1]:+.3f} A, c {K2[4][0, 0]:+.2f} s3")
    print(f"templates {td}, copies {cop}, Sigma_X from {sxpath}")
    sx = np.asarray(fitsio.read(sxpath, rows=[0], columns=["cov_odd"])["cov_odd"][0], float)
    sx = sx - B.template_sigma_x(td)
    si = np.linalg.inv(np.array([[sx[0], sx[1]], [sx[1], sx[2]]]))
    cff = np.asarray(fitsio.read(td, columns=["cov"])["cov"][:, 0], np.float64)
    f = fitsio.FITS(cop)
    n_gal = f["GALAXIES"].get_nrows()
    gal = f["COPIES"].read(columns=["gal"])["gal"]
    st = np.flatnonzero(np.r_[True, gal[1:] != gal[:-1]])
    en = np.r_[st[1:], len(gal)]
    out = np.full((n_gal, 5), np.nan)
    Jall = np.full((n_gal, 2, 2), np.nan)
    step = 4000
    for a in range(0, len(st), step):
        b = min(a + step, len(st))
        c = f["COPIES"][int(st[a]):int(en[b - 1])]
        g, J, H, ok = fit_JH(c, si)
        cr = c_rec(J, H, K["K1"], K["K2"]) * cff[g][:, None]
        out[g[ok]] = cr[ok]
        Jall[g[ok]] = J[ok]
        if a % 20000 == 0:
            print(f"  {b}/{len(st)} galaxies", flush=True)
    out_path = outp
    tmp = out_path[:-4] + ".tmp.npz"
    np.savez(tmp, c=out, J=Jall, k=os.path.abspath(kpath), templates=os.path.abspath(td), copies=os.path.abspath(cop))
    os.replace(tmp, out_path)                               # atomic: a half-written file never looks finished
    print(f"wrote {out_path}: {np.isfinite(out[:, 0]).sum()} of {n_gal} galaxies; "
          f"c_rec M1 median {np.nanmedian(out[:, 2]):+.4g}")
    print("BUILD DONE")


def validate():
    import fitsio
    import jax.numpy as jnp
    import bulk
    import shear
    import jax.random as jr
    zs = [np.load(f) for f in ("logs/copy_label_render.npz", "logs/copy_label_render2.npz")]
    idx = np.concatenate([z["idx"] for z in zs])
    Rc, Rb, ref, T = (np.concatenate([np.asarray(z[k], np.float64) for z in zs]) for k in ("Rc", "Rb", "ref", "T"))
    corr = np.load("logs/copy_label_corr.npz")["c"][idx]
    t = fitsio.read(TD, columns=["moments", "cov"])
    m_train = np.asarray(t["moments"][:20000], np.float64)
    prior = bulk.load_flow("dev/j0b_local/gls_test/bulk_bw32j0_bdg2w_s7.eqx", m_train, key=jr.key(7))
    nG = np.concatenate([np.asarray(shear.noise_g_term(shear.bulk_score(prior, jnp.asarray(T[i:i + 8192], jnp.float32)),
                                                       t["cov"][idx[i:i + 8192], 0], D + "noiseG_bulgedisc_g2_bdg2w.npz"))[:, 0]
                         for i in range(0, len(T), 8192)])
    a_raw = Rc - Rb
    a_ng = a_raw + nG[:, 2]
    a_cor = a_ng - corr[:, 2]
    mf, r = T[:, 0], T[:, 1] / T[:, 0]
    FB = [(2200, 3000), (3000, 4500), (4500, 8000), (8000, 20000)]
    SB = {"C": (2.6, 3.2), "S2": (3.35, 3.5), "S3": (3.5, 3.7), "S4": (3.7, 3.9)}
    print("y x1e3 of |<ref>| (positive = label under-responds): raw | +noise-G only | +noise-G - c_rec   [n]")
    ok_all = True
    for f0, f1 in FB:
        for k, (lo, hi) in SB.items():
            s = (mf >= f0) & (mf < f1) & (r >= lo) & (r < hi) & np.isfinite(a_cor)
            if s.sum() < 100:
                continue
            R = abs(ref[s].mean())
            yv = [1e3 * x[s].mean() / R for x in (a_raw, a_ng, a_cor)]
            sd = [1e3 * x[s].std() / np.sqrt(s.sum()) / R for x in (a_raw, a_ng, a_cor)]
            if k in ("S3", "S4"):
                good = abs(yv[0]) <= 3 * sd[0] or abs(yv[2]) <= max(0.3 * abs(yv[0]), 2 * sd[2])
            else:
                good = abs(yv[2]) <= 2 * sd[2] + 1.0
            ok_all &= good
            print(f"  Mf {f0:>5}-{f1:<5} {k:2s}: {yv[0]:+8.2f}±{sd[0]:5.2f} | {yv[1]:+8.2f}±{sd[1]:5.2f} | "
                  f"{yv[2]:+8.2f}±{sd[2]:5.2f}  [{s.sum():5d}] {'ok' if good else 'FAIL'}")
    print("GATE: " + ("PASS" if ok_all else "FAIL (no retrain)"))
    print("VALIDATE DONE")


if __name__ == "__main__":
    {"noise": lambda: noise(int(sys.argv[2]) if len(sys.argv) > 2 else 40000), "exact": exact,
     "build": lambda: build(*sys.argv[2:]),
     "validate": validate}[sys.argv[1]]()
