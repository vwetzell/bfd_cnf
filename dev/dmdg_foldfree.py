"""dev/dmdg_seeds.py for the fold-free (monotone-bend) chains vs the old ones (2026-10-29).  CPU.

FINAL_VALIDATION_RESULTS.md 5.11: the fold-free chains under-respond ~ +0.45 e^2 in d e1/dg1.  Here each flow gets its
OWN target (dm_dg + noise-G term with ITS frozen bulk score): if the fold-free target itself moved with |e|, the cause
is the noise-G term via the bulk score; if the fold-free shear stage misses an unchanged target, it is the flow.
Original docstring follows.

Learned shear response dm/dg across training seeds vs the templates, by |e| (2026-10-28).

dev/pe_core.py: the seeds' P(e) at g = 0 agree to <=0.5%, so the s11 - s8 round-galaxy shift must be in the
g-dependence.  Per training template m, the flow's transport velocity at fixed latent,
  v(m) = d/dg T(T^-1(m; c(0)); c(g)) |_{g=0},     (2, 5): rows g1, g2; cols Mf, Mr, M1, M2, Mc,
for the shear stage alone (c = g) and the full chain (c = [g, Sigma_X], the targets' Sigma_X).  Target = what the
shear stage was fit to: the template's dm_dg + the noise-G term (shear.noise_g_term with the frozen bulk's score).
Scalars per template:  er = (v[0,M1] + v[1,M2]) / (2 Mr)            spin-0 ellipticity response
                       sr = (v[0,Mr] M1 + v[1,Mr] M2) / Mr^2         size response along e
                       fr = (v[0,Mf] M1 + v[1,Mf] M2) / (Mf Mr)      flux response along e
Reported by |e| bin in the solve window and in the region carrying the shift (Mf 9k-20k, Mr/Mf 2.9-3.4): target
mean, flow / target per seed for er, and paired seed differences (same templates) with standard errors.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/dmdg_foldfree.py [N_TEMPLATES]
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
import bias as B  # noqa: E402
import bulk  # noqa: E402
import shear  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D, FL = os.environ.get("DMDG_D", f"{S}/data"), os.environ.get("DMDG_FL", f"{S}/flows")   # local runs: dev/mono_local.sh
SXV = jnp.asarray(fitsio.read(f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0])["cov_odd"][0], jnp.float32)
NMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 120000
CUT = (1200.0, 1.5)
FLOWS = {"bdg2w20": ["wgd:8", "wgdf:8"], "bdg2w": ["wgd:7", "wgdf:7"]}
if os.environ.get("DMDG_FLOWS"):   # "set=v:seed,v:seed;set=..."
    FLOWS = {k: v.split(",") for k, v in (x.split("=") for x in os.environ["DMDG_FLOWS"].split(";"))}
STAGES = {"shear": "shear_bw32{v}_{t}_s{n}.eqx", "centroid": "centroid_n15c_bw32{v}_{t}_s{n}.eqx"}
STAGES = {k: STAGES[k] for k in os.environ.get("DMDG_STAGES", "shear,centroid").split(",")}
REGIONS = {"window": ((2200.0, 90000.0), (2.2, 3.5)), "hot": ((9000.0, 20000.0), (2.9, 3.4))}
EB = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6])
CH = 4096


def scalars(v, m):
    return {"er": (v[:, 0, 2] + v[:, 1, 3]) / (2 * m[:, 1]),
            "sr": (v[:, 0, 1] * m[:, 2] + v[:, 1, 1] * m[:, 3]) / m[:, 1] ** 2,
            "fr": (v[:, 0, 0] * m[:, 2] + v[:, 1, 0] * m[:, 3]) / (m[:, 0] * m[:, 1])}


def velocity(path, kind, m_train, m):
    fl = bulk.load_flow(path, m_train[:20000], key=jr.key(0), shear=True, centroid=kind == "centroid")
    cond = (lambda g: B.condition(g, SXV)) if kind == "centroid" else (lambda g: g)
    bij = fl.bijection

    def one(mi):
        z = bij.inverse(mi, cond(jnp.zeros(2)))
        return jax.jacfwd(lambda g: bij.transform(z, cond(g)))(jnp.zeros(2)).T     # (2, 5)
    f = eqx.filter_jit(jax.vmap(one))
    return np.concatenate([np.asarray(f(jnp.asarray(m[i:i + CH], jnp.float32)), np.float64)
                           for i in range(0, len(m), CH)]), fl


res = {}
for t, seeds in FLOWS.items():
    path = f"{D}/moments_bulgedisc_g2_{t}.fits"
    m_all, q_all, _ = shear.load(path)
    cff = fitsio.read(path, columns=["moments", "cov"])
    cff = cff["cov"][bulk.physical(np.asarray(cff["moments"], np.float64)), 0]
    rr = m_all[:, 1] / m_all[:, 0]
    keep = np.asarray(bulk.selected(m_all, CUT)) & (m_all[:, 0] >= 2200) & (m_all[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5)
    idx = np.flatnonzero(keep)[:NMAX]
    m, q, cff = m_all[idx], q_all[idx], cff[idx]
    res[t] = {"m": m}
    for s in seeds:
        for k, pat in STAGES.items():
            v, fl = velocity(f"{FL}/{pat.format(t=t, v=s.split(':')[0], n=s.split(':')[1])}", k, m_all, m)
            res[t][(s, k)] = scalars(v, m)
            if k == "shear":     # target: dm_dg + noise-G term, with THIS flow's frozen bulk score
                tgt = q + shear.noise_g_term(shear.bulk_score(fl, jnp.asarray(m)), cff, f"{D}/noiseG_bulgedisc_g2_{t}.npz")
                res[t][(s, "target")] = scalars(tgt, m)
                res[t]["dm_dg"] = scalars(q, m)
            print(f"done {t} s{s} {k}", flush=True)

hdr = " ".join(f"{a:.2f}-{b:.2f}".rjust(10) for a, b in zip(EB[:-1], EB[1:]))
for t, seeds in FLOWS.items():
    m = res[t]["m"]
    e = np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
    rr = m[:, 1] / m[:, 0]
    for r, ((f0, f1), (r0, r1)) in REGIONS.items():
        reg = (m[:, 0] >= f0) & (m[:, 0] < f1) & (rr >= r0) & (rr < r1)
        bins = [reg & (e >= a) & (e < b) for a, b in zip(EB[:-1], EB[1:])]
        print(f"\n=== {t}, region {r} ({reg.sum()} templates) ===          |e| {hdr}")
        print(f"{'N':34s} " + " ".join(f"{w.sum():10d}" for w in bins))
        for q_ in ("er", "sr", "fr"):
            print(f"--- {q_}")
            print(f"{'raw dm_dg mean':34s} " + " ".join(f"{res[t]['dm_dg'][q_][w].mean():+10.4f}" for w in bins))
            for s in seeds:
                T = res[t][(s, "target")][q_]
                print(f"{f'target ({s} bulk) mean':34s} " + " ".join(f"{T[w].mean():+10.4f}" for w in bins))
                for k in STAGES:
                    d = res[t][(s, k)][q_] - T
                    print(f"{f'{k} {s} - its target':34s} " + " ".join(f"{d[w].mean():+10.4f}" for w in bins))
            for k in STAGES:
                for s in seeds:
                    F = res[t][(s, k)][q_]
                    print(f"{f'{k} s{s} mean':34s} " + " ".join(f"{F[w].mean():+10.4f}" for w in bins))
            for k in STAGES:
                for s in seeds[1:]:
                    d = res[t][(s, k)][q_] - res[t][(seeds[0], k)][q_]
                    print(f"{f'{k} s{s} - s{seeds[0]} (se)':34s} "
                          + " ".join(f"{d[w].mean():+10.5f}" for w in bins))
                    print(f"{'   se':34s} " + " ".join(f"{d[w].std() / np.sqrt(w.sum()):10.5f}" for w in bins))
np.save(os.environ.get("DMDG_OUT", f"{S}/final/nested/foldfree/dmdg_foldfree.npy"), np.array([res], dtype=object))
print("\nDMDG FOLDFREE DONE")
