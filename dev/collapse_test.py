"""What does the deterministic centroid layer cost?  Cloud vs collapsed, in BFD's own template sum.  (2026-10-26)  GPU.

The centroid layer maps each template G to ONE point, its eq.-36-weighted copy mean m_G(g), with mass W_G(g); the
flow's prior is that pushforward, divided by J per draw (bias.py TARGET_JAC).  BFD's eq. 36 sums every copy.  Same
copies (bdg2w tn15c, the wg chain's), same targets (real fixed, +/-g arms), same deconvolved kernel C = C_M - C_t and
Sigma_X - <Sigma_X,t> as the solves; no flow anywhere:
  cloud      L_c(D|g) = SUM_G SUM_u da N(X_u(g); 0, Sigma_X) N(D - m_u(g); C)          (the |J(u)| of w cancels the 1/J)
  collapsed  L_m(D|g) = SUM_G W_G(g)/J(mbar_G(g)) N(D - mbar_G(g); C),  W_G = SUM_u w_u,  mbar_G = <m_u>_w,
             w_u = da |J(m_u(g))| N(X_u(g); 0, Sigma_X)       (= the layer's training target, perfectly fitted)
Copies lensed by their own dm_dg/d2m_dg2 and dxy_dg/d2xy_dg2 (g1 only).  Both censored below the template cut on the
atom's own moments (bias.py --template-cut).  No noise-G term: a common label modification, not the question here.
Per target: q = dlnL/dg1, r = d2lnL/dg1^2 at g = 0, analytic.  Errors: target bootstrap (paired.py) and a
leave-one-group-out jackknife over NJK galaxy groups (the template-sampling part).
Writes OUT_cloud.npz / OUT_mean.npz in paired.py's format; run `paired.py OUT_cloud.npz OUT_mean.npz` for the
per-bin target-bootstrap table (mean - cloud).
Usage: python dev/collapse_test.py NGAL NROWS OUT
"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "../bfd_cnf_imsims")
import fitsio, jax, jax.numpy as jnp, numpy as np
import bias as B

jax.config.update("jax_enable_x64", True)   # cross-chunk accumulation only; pairs are f32
D = "../bfd_cnf_imsims/data/"
COP, TD = D + "copies_bulgedisc_g2_bdg2w_tn15c.fits", D + "moments_bulgedisc_g2_bdg2w.fits"
TGT = D + "targets_bdg2w_{}_1m_desv_fixed.fits"
G, NJK, CUT, TC, KC = 0.02, 32, (1200.0, 1.5), 512, 8192
FB = [2200, 3000, 4500, 8000, 20000, 90000]


def log_s(m, m1, m2):
    """log(Mr^2 - M1^2 - M2^2) and its first two g-derivatives (the 1/4 of J drops out of every derivative)."""
    s = m[:, 1] ** 2 - m[:, 2] ** 2 - m[:, 3] ** 2
    s1 = 2 * (m[:, 1] * m1[:, 1] - m[:, 2] * m1[:, 2] - m[:, 3] * m1[:, 3])
    s2 = 2 * (m1[:, 1] ** 2 + m[:, 1] * m2[:, 1] - m1[:, 2] ** 2 - m[:, 2] * m2[:, 2] - m1[:, 3] ** 2 - m[:, 3] * m2[:, 3])
    return np.log(s), s1 / s, s2 / s - (s1 / s) ** 2


def atoms(c, Si, gal):
    """(A, M): A (n, 3) = log mass and its g-derivatives, M (3, n, 5) = position and its g-derivatives, for the cloud
    (per copy) and the collapse (per galaxy)."""
    X, X1, X2 = c["xy"], c["dxy_dg"][:, 0], c["d2xy_dg2"][:, 0]
    q = lambda a, b: np.einsum("ni,ij,nj->n", a, Si, b)
    a0, a1, a2 = np.log(c["da"]) - 0.5 * q(X, X), -q(X1, X), -q(X1, X1) - q(X2, X)
    m, m1, m2 = c["moments"], c["dm_dg"][:, 0], c["d2m_dg2"][:, 0]
    cloud = np.stack([a0, a1, a2], 1), np.stack([m, m1, m2])
    j0, j1, j2 = log_s(m, m1, m2)
    lw0, lw1, lw2 = a0 + j0, a1 + j1, a2 + j2
    st = np.flatnonzero(np.r_[True, gal[1:] != gal[:-1]])
    seg = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(gal)]))
    mx = np.maximum.reduceat(lw0, st)
    w = np.exp(lw0 - mx[seg])
    W = np.add.reduceat(w, st)
    avg = lambda x: np.add.reduceat(w[:, None] * x if x.ndim == 2 else w * x, st) / (W[:, None] if x.ndim == 2 else W)
    l1b = avg(lw1)
    lW0, lW1, lW2 = np.log(W) + mx, l1b, avg(lw2 + lw1 ** 2) - l1b ** 2
    mb = avg(m)
    lt = (lw1 - l1b[seg])[:, None]
    mb1 = avg(m1) + avg((m - mb[seg]) * lt)
    mb2 = avg(lt ** 2 * m + 2 * lt * m1 + (lw2 - lW2[seg])[:, None] * m + m2)
    k0, k1, k2 = log_s(mb, mb1, mb2)
    mean = np.stack([lW0 - k0, lW1 - k1, lW2 - k2], 1), np.stack([mb, mb1, mb2])
    return cloud, mean, st


def fd_check(c, Si, gal, h=1e-4):
    """Analytic collapsed derivatives against central differences of the lensed copies (f64)."""
    def lens(g):
        cc = {k: c[k] for k in c}
        cc["moments"] = c["moments"] + g * c["dm_dg"][:, 0] + 0.5 * g * g * c["d2m_dg2"][:, 0]
        cc["xy"] = c["xy"] + g * c["dxy_dg"][:, 0] + 0.5 * g * g * c["d2xy_dg2"][:, 0]
        return atoms(cc, Si, gal)[1]
    (A, M), (Ap, Mp), (Am, Mm) = lens(0.0), lens(h), lens(-h)
    # a few copies sit on the J > 0 boundary (|e| ~ 0.99, w ~ 0) and cross it under any lens: skip their galaxies
    ok = np.isfinite(Ap).all(1) & np.isfinite(Am).all(1)
    A, Ap, Am, M, Mp, Mm = A[ok], Ap[ok], Am[ok], M[:, ok], Mp[:, ok], Mm[:, ok]
    for k, (x, xp, xm) in enumerate([(A[:, 0], Ap[:, 0], Am[:, 0])] + [(M[0][:, i], Mp[0][:, i], Mm[0][:, i]) for i in range(5)]):
        d1, d2 = (xp - xm) / (2 * h), (xp - 2 * x + xm) / h ** 2
        e1 = np.max(np.abs(d1 - (A[:, 1] if k == 0 else M[1][:, k - 1])) / (np.abs(d1) + 1e-6 * np.abs(x).max()))
        e2 = np.max(np.abs(d2 - (A[:, 2] if k == 0 else M[2][:, k - 1])) / (np.abs(d2) + 1e-4 * np.abs(d2).max()))
        assert e1 < 1e-4 and e2 < 1e-2, (k, e1, e2)   # O(h^2) truncation reaches ~2e-5; a wrong formula is O(1)
    print(f"fd_check ok on {ok.sum()} of {len(ok)} galaxies")


@jax.jit
def pair_sums(zD, A, Wm, W1, W2):
    """Per target: running (max, SUM e, SUM e l1, SUM e (l2 + l1^2)) over atom chunks; e = exp(l - max)."""
    def body(carry, x):
        M, S = carry
        a, wm, w1, w2 = x
        d = zD[:, None, :] - wm[None]
        l0 = a[None, :, 0] - 0.5 * jnp.sum(d * d, -1)
        l1 = a[None, :, 1] + jnp.sum(w1[None] * d, -1)
        l2 = a[None, :, 2] + jnp.sum(w2[None] * d, -1) - jnp.sum(w1 * w1, -1)[None]
        mx = jnp.maximum(jnp.max(l0, 1), -1e20)
        e = jnp.exp(l0 - mx[:, None])
        s = jnp.stack([e.sum(1), (e * l1).sum(1), (e * (l2 + l1 * l1)).sum(1)], 1).astype(jnp.float64)
        Mn = jnp.maximum(M, mx.astype(jnp.float64))
        return (Mn, S * jnp.exp(M - Mn)[:, None] + s * jnp.exp(mx - Mn)[:, None]), None
    n = zD.shape[0]
    (M, S), _ = jax.lax.scan(body, (jnp.full(n, -1e30), jnp.zeros((n, 3))), (A, Wm, W1, W2))
    return M, S


def sums(zD, A, Mo, L):
    """(T, 4) per-target sums for one atom set, padded to KC (pad mass -1e30)."""
    keep = (Mo[0][:, 0] >= CUT[0]) & (Mo[0][:, 1] >= CUT[1] * Mo[0][:, 0]) & np.isfinite(A).all(1)
    A, Mo = A[keep], Mo[:, keep]
    n = -(-len(A) // KC) * KC
    pad = lambda x, v: np.concatenate([x, np.full((n - len(x),) + x.shape[1:], v)])
    Ap = pad(A, 0.0); Ap[len(A):, 0] = -1e30
    sh = lambda x: jnp.asarray(x.reshape(-1, KC, x.shape[-1]), jnp.float32)
    Aj, Ws = sh(Ap), [sh(pad(Mo[i] @ L, 0.0)) for i in range(3)]
    out = []
    for i in range(0, len(zD), TC):
        M, S = pair_sums(jnp.asarray(zD[i:i + TC], jnp.float32), Aj, *Ws)
        out.append(np.concatenate([np.asarray(M)[:, None], np.asarray(S)], 1))
    return np.concatenate(out), int((~keep).sum())


def combine(P):
    """(T, k, 4) group sums -> q, r over the k groups."""
    M = P[..., 0].max(1)
    S = (P[..., 1:] * np.exp(P[..., 0] - M[:, None])[..., None]).sum(1)
    q = S[:, 1] / S[:, 0]
    return q, S[:, 2] / S[:, 0] - q * q


def stat(qp, rp, qm, rm, wp, wm):
    a = ((qp * wp).sum() - (qm * wm).sum()) / (2 * G)
    r = -((rp * wp).sum() + (rm * wm).sum()) / 2
    return a, r, a / r


def main():
    ngal, nrows, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    sx = fitsio.read(TGT.format("g1p02"), rows=[0], columns=["cov_odd"])["cov_odd"][0] - B.template_sigma_x(TD)
    Si = np.linalg.inv(np.array([[sx[0], sx[1]], [sx[1], sx[2]]]))
    C = B.load_cov(TGT.format("g1p02")) - B.template_cov(TD)
    assert C.shape == (5, 5) and np.allclose(C, B.load_cov(TGT.format("g1m02")) - B.template_cov(TD))
    L = np.linalg.cholesky(np.linalg.inv(C))           # |(D - m) L|^2 = (D - m)^T C^-1 (D - m)
    obs = {k: fitsio.read(TGT.format(k), columns=["moments"])["moments"].astype(np.float64) for k in ("g1p02", "g1m02", "g0")}
    inw = lambda o: (o[:, 1] / o[:, 0] >= 2.2) & (o[:, 1] / o[:, 0] < 3.9) & (o[:, 0] >= 2200) & (o[:, 0] < 90000)
    cand = np.flatnonzero(inw(obs["g1p02"]) | inw(obs["g1m02"]))
    rows = np.sort(np.random.default_rng(1).choice(cand, min(nrows, len(cand)), replace=False))
    op, om = obs["g1p02"][rows], obs["g1m02"][rows]
    zD = np.concatenate([op, om]) @ L
    print(f"{len(rows)} target rows of {len(cand)}; Sigma_X {sx}, C sd {np.sqrt(np.diag(C)).round(1)}")

    # Galaxies stream in NJK contiguous blocks (the copies are grouped by gal, in random galaxy order), one jackknife
    # group each, so only one block's f64 copies are ever in memory.
    f = fitsio.FITS(COP)["COPIES"]
    gal = f.read_column("gal")
    edge = np.searchsorted(gal, np.linspace(0, ngal, NJK + 1).round().astype(int)); del gal
    cols = ["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"]
    res = {"cloud": [], "mean": []}
    for j in range(NJK):
        raw = f.read(columns=cols, rows=np.arange(edge[j], edge[j + 1]))
        c = {k: np.asarray(raw[k], np.float64) for k in cols[1:]}
        g = np.asarray(raw["gal"], np.int64); del raw
        if j == 0:
            s_ = np.searchsorted(g, g[0] + 200)
            fd_check({k: v[:s_] for k, v in c.items()}, Si, g[:s_])
        cloud, mean, _ = atoms(c, Si, g); del c
        for name, (A, Mo) in (("cloud", cloud), ("mean", mean)):
            p, k = sums(zD, A, Mo, L)
            res[name].append(p)
            print(f"block {j} {name}: {len(A)} atoms, {k} censored", flush=True)
        del cloud, mean, A, Mo
    res = {k: np.stack(v, 1) for k, v in res.items()}
    for k, P in res.items():
        print(f"{k}: targets with no mass {int((P[..., 1].sum(1) == 0).sum())}")
    n = len(rows)
    for name, P in res.items():
        q, r = combine(P)
        np.savez(f"{out}_{name}.npz", moments=obs["g0"][rows], obs_plus=op, obs_minus=om, target_rows=rows,
                 plus_q=q[:n, None], minus_q=q[n:, None], plus_r=r[:n, None, None], minus_r=r[n:, None, None], sums=P)

    sel = lambda o, s_, f_: (o[:, 1] / o[:, 0] >= s_[0]) & (o[:, 1] / o[:, 0] < s_[1]) & (o[:, 0] >= f_[0]) & (o[:, 0] < f_[1])
    def jk(s_, f_):
        wp, wm = sel(op, s_, f_), sel(om, s_, f_)
        def d(Pc, Pm):
            (qc, rc), (qm, rm) = combine(Pc), combine(Pm)
            ac, rc_, xc = stat(qc[:n], rc[:n], qc[n:], rc[n:], wp, wm)
            am, rm_, xm = stat(qm[:n], rm[:n], qm[n:], rm[n:], wp, wm)
            return np.array([xm - xc, am / ac - 1, rm_ / rc_ - 1, xc - 1])
        full = d(res["cloud"], res["mean"])
        loo = np.array([d(np.delete(res["cloud"], j, 1), np.delete(res["mean"], j, 1)) for j in range(NJK)])
        sd = np.sqrt((NJK - 1) / NJK * ((loo - loo.mean(0)) ** 2).sum(0))
        return "  ".join(f"{k} {1e3 * v:+6.2f}±{1e3 * e:.2f}" for k, v, e in zip(("diff", "A", "-r", "cloud-1"), full, sd)) + f"  (n {int(wp.sum())})"
    print("mean - cloud, x1e3, template jackknife errors; flux bins at Mr/Mf 2.2-3.3")
    for lo, hi in zip(FB[:-1], FB[1:]):
        print(f"  Mf {lo}-{hi}: ", jk((2.2, 3.3), (lo, hi)))
    for s_ in (3.3, 3.5, 3.8):
        print(f"  window 2.2-{s_}: ", jk((2.2, s_), (2200, 90000)))


if __name__ == "__main__":
    main()
