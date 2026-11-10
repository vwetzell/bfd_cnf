"""Checkpoint smoke test: bw32 log_prob on 1000 fixed template rows (CPU), write or compare.
Usage: python dev/nersc/ckpt_smoke.py DATA_DIR FLOW write|compare REF.npz"""
import sys; sys.path.insert(0, ".")
import jax; jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp, jax.random as jr, numpy as np, fitsio, bfd
import bias as B, bulk, shear
d, flow_path, mode, ref = sys.argv[1:5]
m_train = shear.load(f"{d}/{B.TRAIN_DATA['bulgedisc_g2n_1m_desv']}")[0]
flow = bulk.load_flow(flow_path, m_train, key=jr.key(0), shear=True, centroid=True)
cat = fitsio.read(f"{d}/{B.CATALOGS['bulgedisc_g2n_1m_desv']['zero']}.fits", rows=np.arange(1000), columns=["cov", "cov_odd"])
cov = np.asarray(bfd.MomentCovariance.bulkUnpack(cat["cov"]))           # exercises bfd + numpy
x = jnp.asarray(m_train[np.random.default_rng(0).choice(len(m_train), 1000, replace=False)], jnp.float32)
c = jax.vmap(B.condition, in_axes=(None, 0))(jnp.zeros(2), jnp.asarray(cat["cov_odd"], jnp.float32))
lp = np.asarray(flow.log_prob(x, condition=c))
if mode == "write":
    np.savez(ref, lp=lp, cov=cov); print("wrote", ref, "finite", np.isfinite(lp).mean())
else:
    r = np.load(ref); ok = np.isfinite(r["lp"])
    rel = np.abs(lp[ok] - r["lp"][ok]).max() / np.abs(r["lp"][ok]).max()
    print(f"log_prob max rel diff {rel:.2e}  finite-mask equal {np.array_equal(ok, np.isfinite(lp))}  cov equal {np.allclose(cov, r['cov'])}")
    print("SMOKE PASS" if rel < 1e-5 and np.array_equal(ok, np.isfinite(lp)) else "SMOKE FAIL")
