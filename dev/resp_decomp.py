"""DIAGNOSTIC: per-galaxy shear response of the centroid chain, decomposed.  GPU.
(2026-10-18)  train-sigmax's --g-resp(2) terms compare the chain's per-galaxy first / second shear difference
(frozen shear layer transport, then the centroid layer at [g, Sigma_X]) with the copies' lensed means.  Here, per
galaxy in chart z at the base Sigma_X, H = 0.02, for the first N training galaxies:
  T  copies' lensed weighted means (the training target)           P  the template itself lensed (no centroid)
  S  the frozen shear layer's transport of the template            C  the full chain (S, then the centroid layer)
rms over galaxies of (C - T), (S - P), (T - P), (C - S), each / rms(T), per z-slot; first (d+ - d-) and second
(d+ + d- - 2 d0) differences.  Usage: PYTHONPATH=. python dev/resp_decomp.py COPIES TRAIN_DATA FLOW [FLOW ...]
"""
import sys
sys.path.insert(0, ".")
import numpy as np, fitsio, jax, jax.numpy as jnp, equinox as eqx
import bulk, shear, centroid as CT

N, H = 20000, 0.02
cp, td, flows = sys.argv[1], sys.argv[2], sys.argv[3:]
with fitsio.FITS(cp) as f:
    gal = f["COPIES"].read_column("gal")
    copies = f["COPIES"].read(rows=np.arange(np.searchsorted(gal, N)))
    galaxies = f["GALAXIES"].read(rows=np.arange(N))
sx = galaxies["cov_odd"][0]
mean = {}
for s in (1, -1, 0):
    mean[s], keep = CT.weighted_copy_mean(copies, galaxies, sx, g=(s * H, 0.0), lens=True)
m0 = np.asarray(galaxies["moments"][keep], np.float64)
SEL = bulk.selected(m0, (1200.0, 1.5))   # above the template cut, as train-sigmax's fit rows
print(f'{SEL.sum()} of {len(m0)} above the template cut')
dm, d2m = (np.asarray(galaxies[c][keep], np.float64)[:, 0] for c in ("dm_dg", "d2m_dg2"))
phys = {s: m0 + s * H * dm + 0.5 * H * H * d2m * (s != 0) for s in (1, -1, 0)}
m_train = shear.load(td)[0]
for fp in flows:
    flow = bulk.load_flow(fp, m_train[:20000], shear=True, centroid=True)
    chart = CT._chart(flow)
    tf = lambda a: np.asarray(jax.vmap(chart.transform)(jnp.asarray(a, jnp.float32)), np.float64)
    sh, layer = CT._shear_layer(flow), CT._sigmax_layer(flow)
    inv = CT_inv = (lambda zz, cc: layer.inverse_and_log_det(zz, cc)[0])
    ad = CT._adapter_layer(flow)
    gen = inv if ad is None else (lambda zz, cc: inv(ad.inverse_and_log_det(zz, cc)[0], cc))
    zb = jnp.asarray(tf(m0), jnp.float32)
    cond = lambda s: jnp.concatenate([jnp.array([s * H, 0.0], jnp.float32), jnp.asarray(sx, jnp.float32)])
    fwd = eqx.filter_jit(jax.vmap(sh.transform, in_axes=(0, None)))
    shinv = eqx.filter_jit(jax.vmap(sh.inverse, in_axes=(0, None)))
    geninv = eqx.filter_jit(jax.vmap(gen, in_axes=(0, None)))
    u = fwd(zb, cond(0))
    S, C = {}, {}
    for s in (1, -1, 0):
        S[s] = np.asarray(shinv(u, cond(s)), np.float64)
        C[s] = np.asarray(geninv(jnp.asarray(S[s], jnp.float32), cond(s)), np.float64)
    T = {s: tf(mean[s]) for s in mean}; P = {s: tf(phys[s]) for s in phys}
    d1 = lambda d: (d[1] - d[-1])[SEL]
    d2 = lambda d: (d[1] + d[-1] - 2 * d[0])[SEL]
    print(f"\n{fp}: {len(m0)} galaxies, per z-slot rms / rms(T)")
    for lab, d in (("first  (d+ - d-)", d1), ("second (d+ + d- - 2 d0)", d2)):
        t = d(T); rt = t.std(0)
        print(f"  {lab}: rms(T) " + " ".join(f"{x:.2e}" for x in rt))
        for nm, x in (("C - T (loss)", d(C) - t), ("S - P (shear transport vs physical)", d(S) - d(P)),
                      ("T - P (centroid effect, the target)", t - d(P)), ("C - S (centroid layer adds)", d(C) - d(S))):
            print(f"    {nm:38s} rms " + " ".join(f"{v:6.3f}" for v in np.sqrt((x ** 2).mean(0)) / rt)
                  + "   mean " + " ".join(f"{v:+6.3f}" for v in x.mean(0) / rt))
    # sanity: shear round trip at g = 0, and the chain at g = 0 vs the copies' g = 0 mean (train-sigmax's dz target)
    print(f"  check: |S0 - zb| max {np.abs(S[0] - np.asarray(zb)).max():.2e};  rms(C0 - T0) / rms(T0 - zb) "
          + " ".join(f"{v:.3f}" for v in np.sqrt(((C[0] - T[0]) ** 2).mean(0)) / np.sqrt(((T[0] - np.asarray(zb)) ** 2).mean(0))))
    zl = np.asarray(eqx.filter_jit(jax.vmap(inv, in_axes=(0, None)))(zb, cond(0)), np.float64)
    print(f"  check: bare layer inverse at g=0 (train-sigmax's dz path): rms(zl - T0) / rms(T0 - zb) "
          + " ".join(f"{v:.3f}" for v in np.sqrt(((zl - T[0]) ** 2).mean(0)) / np.sqrt(((T[0] - np.asarray(zb)) ** 2).mean(0))))
    # end to end: the real flow, data -> base at g = 0 from the copies' g = 0 mean, then base -> data at +/-H
    full = flow.bijection                                     # base -> data
    to_base = eqx.filter_jit(jax.vmap(full.inverse, in_axes=(0, None)))
    to_data = eqx.filter_jit(jax.vmap(full.transform, in_axes=(0, None)))
    w = to_base(jnp.asarray(mean[0], jnp.float32), cond(0))
    E = {s: tf(np.asarray(to_data(w, cond(s)), np.float64)) for s in (1, -1, 0)}
    for lab, d in (("first", d1), ("second", d2)):
        t = d(T); rt = t.std(0)
        print(f"  end-to-end {lab}: rms(E - T)/rms(T) " + " ".join(f"{v:6.3f}" for v in np.sqrt(((d(E) - t) ** 2).mean(0)) / rt)
              + "   mean " + " ".join(f"{v:+6.3f}" for v in (d(E) - t).mean(0) / rt))
