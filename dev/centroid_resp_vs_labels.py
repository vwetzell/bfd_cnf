"""Trained flow's centroid-stage shear response vs its copy-mean labels, per template.  (2026-10-26)  GPU, one job.

For each template m0 (bdg2w, tn15c copies) at Sigma_w = Sigma_t - <Sigma_X,t> (what bias.py --deconvolve-sigmax uses):
  flow   d mbar/dg1 of the generative chain exactly as train_sigmax's g_resp term sees it (resp_resid: shear layer at
         g=0 forward, then shear^-1 -> adapter^-1 -> centroid^-1 at g = +-H, chart^-1 to raw moments), (m+ - m-)/2H
  label  the copy-mean label, analytic (dev/copy_label_recentre.label): what the g_resp targets are without --noise-g
  ng     the --noise-g term added to them (shear.noise_g_term, scored by the init shear flow's frozen bulk)
Reported per bin of template Mf, Mr/Mf 2.2-3.5, M1/g1, x1e3 of <label>: <flow - label> per flow, and <ng>.
Answers whether wgc - wg moved the flow by the label-level ~-10 or by the target-level ~-21 (section 12.13).
Usage: python dev/centroid_resp_vs_labels.py SHEAR_FLOW CENTROID_FLOW... [--ng NGAL]
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, jax, jax.numpy as jnp, jax.random as jr, equinox as eqx
import bias as B, bulk, shear, centroid as C
from copy_label_recentre import label
jax.config.update("jax_enable_x64", False)   # collapse_test (imported by label) turns it on; the flows are f32

argv = sys.argv[1:]
NG = 150000
if "--ng" in argv:
    k = argv.index("--ng"); NG = int(argv[k + 1]); del argv[k:k + 2]
SHEAR, FLOWS = argv[0], argv[1:]
D = "../bfd_cnf_imsims/data/"
TD, COP, NOISEG = D + "moments_bulgedisc_g2_bdg2w.fits", D + "copies_bulgedisc_g2_bdg2w_tn15c.fits", D + "noiseG_bulgedisc_g2_bdg2w.npz"
H = 0.02
sx_t = np.asarray(fitsio.read(D + "targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0], columns=["cov_odd"])["cov_odd"][0], float)
sx = sx_t - B.template_sigma_x(TD)
Si = np.linalg.inv(np.array([[sx[0], sx[1]], [sx[1], sx[2]]]))

# copy-mean labels, chunked over the first NG galaxies' copies
f = fitsio.FITS(COP)["COPIES"]
gal = f.read_column("gal"); nrow = int(np.searchsorted(gal, NG))
starts = np.flatnonzero(np.r_[True, np.diff(gal[:nrow]) != 0]); del gal
edges = list(starts[::20000]) + [nrow]
ids, lab = [], []
for i0, i1 in zip(edges[:-1], edges[1:]):
    c = f.read(columns=["gal", "moments", "xy", "da", "dm_dg", "dxy_dg"], rows=np.arange(i0, i1))
    g = np.asarray(c["gal"], np.int64)
    st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); seg = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(g)]))
    m, X = np.asarray(c["moments"], float), np.asarray(c["xy"], float)
    r, _ = label(m, np.asarray(c["dm_dg"][:, 0], float), X, np.asarray(c["dxy_dg"][:, 0], float), c["da"], Si, st, seg)
    ids.append(g[st]); lab.append(r)
    print(f"  labels: rows {i1}/{nrow}", file=sys.stderr, flush=True)
ids, lab = np.concatenate(ids), np.concatenate(lab)
t = fitsio.read(TD, columns=["moments", "cov"], rows=ids)
m0 = np.asarray(t["moments"], float)
ok = np.isfinite(lab) & np.asarray(bulk.selected(m0, (1200.0, 1.5)))
ids, lab, m0, cff = ids[ok], lab[ok], m0[ok], np.asarray(t["cov"][ok, 0], float)

m_train = shear.load(TD)[0]
prior = bulk.load_flow(SHEAR, m_train, key=jr.key(0), shear=True)
ng = shear.noise_g_term(shear.bulk_score(prior, jnp.asarray(m0)), cff, NOISEG)[:, 0, 2]

c_pm = [jnp.concatenate([jnp.array([s_, 0.0], jnp.float32), jnp.asarray(sx, jnp.float32)]) for s_ in (H, -H, 0.0)]


def flow_resp(path):
    flow = bulk.load_flow(path, m_train, key=jr.key(2), shear=True, centroid=True, flux_sas=None, adapter=True)
    chart, sh, layer, ad = C._chart(flow), C._shear_layer(flow), C._sigmax_layer(flow), C._adapter_layer(flow)
    inv = lambda zz, cc: layer.inverse_and_log_det(ad.inverse_and_log_det(zz, cc)[0], cc)[0]

    @jax.jit
    def one(mm):
        z = chart.transform(mm)
        u = sh.transform(z, c_pm[2])
        mp, mn = (chart.inverse(inv(sh.inverse(u, c), c)) for c in c_pm[:2])
        return (mp - mn) / (2 * H)
    return np.concatenate([np.asarray(jax.vmap(one)(jnp.asarray(m0[i:i + 8192], jnp.float32)), float)
                           for i in range(0, len(m0), 8192)])[:, 2]


resp = {p.rsplit("/", 1)[-1]: flow_resp(p) for p in FLOWS}
sr = m0[:, 1] / m0[:, 0]
rng = np.random.default_rng(0)
print(f"{len(ids)} templates (first {NG} galaxies, template cut), Sigma_w {np.round(sx, 1)}")
print("M1/g1, x1e3 of <label>, bootstrap errors; bins in template Mf, Mr/Mf 2.2-3.5")
for lo, hi in zip([1200, 2200, 3000, 4500, 8000], [2200, 3000, 4500, 8000, 20000]):
    k = np.flatnonzero((m0[:, 0] >= lo) & (m0[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5))
    r = lab[k].mean(); bs = rng.integers(0, len(k), (200, len(k)))
    fm = lambda x: f"{1e3 * x[k].mean() / r:+7.2f}±{1e3 * np.std(x[k][bs].mean(1)) / abs(r):.2f}"
    flows_ = "  ".join(f"{n.replace('centroid_n15c_', '').replace('.eqx', '')} {fm(v - lab)}" for n, v in resp.items())
    v = list(resp.values()); pair = f"  last - first flow {fm(v[-1] - v[0])}" if len(v) > 1 else ""
    print(f"  Mf {lo:>5}-{hi:<5} n {len(k):6d}  flow - label: {flows_}   noise-G term {fm(ng)}{pair}")
