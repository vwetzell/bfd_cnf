"""Graft a shear stage's coefficients into a trained centroid chain (2026-11-09 night): CENTROID's chain with SHEAR's
ShearResponse coefficients, written to OUT (+ sidecar), and SHEAR symlinked as OUT's shear_<name>.eqx so read-outs find the
matching prior.  Same graft as centroid.py --init (coeffs only, then bulk.sync_chart_constants); the bulk must be the same.
Usage: python dev/graft_shear.py CENTROID.eqx SHEAR.eqx OUT_DIR/centroid_n15c_<name>.eqx"""
import os, shutil, sys
sys.path.insert(0, ".")
import equinox as eqx
import jax.random as jr
import numpy as np
import bulk, shear
import centroid as C

cen, she, out = sys.argv[1:4]
m_train = shear.load("../bfd_cnf_imsims/data/moments_bulgedisc_g2_bdg2w.fits")[0]
fc = bulk.load_flow(cen, m_train, key=jr.key(2), shear=True, centroid=True, flux_sas=None, adapter=True)
fs = bulk.load_flow(she, m_train, key=jr.key(0), shear=True)
bc, bs = fc.bijection.bijection.bijections, fs.bijection.bijection.bijections
import jax
leaves = lambda bl: jax.tree.leaves(eqx.filter(list(bl), eqx.is_inexact_array))
d = max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(leaves([bc[0], *bc[C._shear_idx(fc) + 1:]]), leaves([bs[0], *bs[2:]])))
assert d < 1e-6, f"bulk differs between the two flows (max |diff| {d})"
fc = bulk.sync_chart_constants(eqx.tree_at(lambda f: C._shear_layer(f).coeffs, fc, C._shear_layer(fs).coeffs))
eqx.tree_serialise_leaves(out, fc)
shutil.copy(cen + ".json", out + ".json")
nm = os.path.basename(out).replace("centroid_n15c_", "").replace(".eqx", "")
for e in ("", ".json"):
    link = os.path.join(os.path.dirname(out), f"shear_{nm}.eqx{e}")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.abspath(she + e), link)
print(f"grafted {she} coeffs into {cen} -> {out} (bulk max diff {d:.1e})")
