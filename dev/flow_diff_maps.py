"""Where in moment space do the final-validation flows differ?  (2026-10-28)  CPU.

Every flow solved the same galaxies and noise, so per-target Q and R are paired.  For flow k against the per-galaxy
flow mean (the K-comb of dev/final_analysis.py), first order in the difference, each target's share of the m1 offset
  delta g_i = R_tot^-1 w_i (dq_i + dr_i g_hat)        (g_hat = R_tot^-1 Q_tot, both of the K-comb, per arm)
  delta m1_i = (delta g_i^+ - delta g_i^-)_1 / 2g
plus one global piece from the flow's own selection terms (16-seed means); per realisation they sum to
m1_k - m1_comb (checked).  Binned on the g = 0 arm's noisy moments (no selection induced), pooled over the 8 g1
realisations of the full90k window, as:
  contrib   sum of delta m1_i per bin / 8          (x1e-3; sums over bins to the flow's offset minus the selection piece)
  dQ resp   sum w (dq1^+ - dq1^-)/2  / (g sum w (-r11))    fractional shear response carried by Q
  dR        sum w (dr11^+ + dr11^-)/2 / sum w r11          fractional difference in R11 (> 0: larger |R|)
P is not saved in the PQRs, so it is not mapped here.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/flow_diff_maps.py   -> $SCRATCH/bfd_cnf_desv/final/diffmaps/
"""
import os
import re
import sys

import numpy as np
import fitsio

sys.path.insert(0, ".")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import bias as B  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D, FV = f"{S}/data", f"{S}/final"
OUT = f"{FV}/diffmaps"
FLOWS = ["bw32wgd_bdg2w_s7", "bw32wgd_bdg2w20_s8", "bw32wgd_bdg2w21_s9", "bw32wgd_bdg2w22_s10"]
LAB = ["flow 1 (bdg2w)", "flow 2 (bdg2w20)", "flow 3 (bdg2w21)", "flow 4 (bdg2w22)"]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # dataviz categorical slots 1-4, fixed order
DIV = LinearSegmentedColormap.from_list("div", ["#104281", "#3987e5", "#f0efec", "#e34948", "#8f1d1c"])
POPS = ["fixed"] + [f"fixeds{k}" for k in range(4, 11)]
SIZE, FLUX, G = (2.2, 3.5), (2200.0, 90000.0), 0.02
B.WINDOW_TAPER, B.WINDOW_TAPER_M0, B.G_AXIS = (0.05, 150.0), None, 0
ARMS = ("plus", "minus")
FE = np.linspace(np.log10(1800), np.log10(1.0e5), 17)      # log10 Mf edges
RE = np.linspace(2.0, 3.7, 18)                               # Mr/Mf edges
EE = np.linspace(0.0, 0.8, 11)                               # |e| edges
f8 = lambda x: np.ascontiguousarray(np.asarray(x, np.float64))


def terms(flow, pop):
    """16-seed mean (P_s, Q_s, R_s) of the flow's full90k selection terms."""
    out = []
    for s in range(16):
        log = open(f"{FV}/runs/{flow}/{pop}/solve_full90k_sd{s}.log").read()
        z = np.load(re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", log).group(1))
        out.append((float(z["ps"]), f8(z["qs"]), f8(z["rs"])))
    return float(np.mean([t[0] for t in out])), np.mean([t[1] for t in out], 0), np.mean([t[2] for t in out], 0)


def load(pop):
    files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{pop}"]
    cat = {k: fitsio.read(f"{D}/{v}.fits", columns=["moments", "badcenter"]) for k, v in files.items()}
    keep = np.ones(len(cat["plus"]), bool)
    for v in cat.values():
        keep &= ~v["badcenter"].astype(bool)
    npop = fitsio.read_header(f"{D}/{files['plus']}.fits", ext=1)["NPOP"]
    nout = {k: npop - round(float(B.window_mask(f8(cat[k]["moments"])[keep], SIZE, FLUX).sum())) for k in ARMS}
    zs = {f: np.load(f"{FV}/runs/{f}/{pop}/desv_tnc15c_bw32_1m.npz") for f in FLOWS}
    key = lambda z: [r.tobytes() for r in f8(z["obs_plus"])]
    common = set.intersection(*(set(key(z)) for z in zs.values()))
    d = {}
    for f, z in zs.items():
        k = key(z)
        order = np.argsort([x for x in k])
        take = np.array([i for i in order if k[i] in common])   # same row order for every flow (sorted by bytes)
        d[f] = {n: f8(z[n])[take] for n in ("plus_q", "plus_r", "minus_q", "minus_r", "moments", "obs_plus", "obs_minus")}
    ref = d[FLOWS[0]]
    for f in FLOWS[1:]:
        assert np.array_equal(d[f]["obs_plus"], ref["obs_plus"]), "flows not row-aligned"
    return d, nout


def sel_pieces(t):
    ps, qs, rs = t
    return qs / (1 - ps), np.outer(qs, qs) / (1 - ps) ** 2 + rs / (1 - ps)


os.makedirs(OUT, exist_ok=True)
nf = len(FLOWS)
contrib = np.zeros((nf, len(FE) - 1, len(RE) - 1)); dq_num = np.zeros_like(contrib); dr_num = np.zeros_like(contrib)
den = np.zeros_like(contrib[0]); cnt = np.zeros_like(den)
c_e = np.zeros((nf, len(EE) - 1)); dq_e = np.zeros_like(c_e); dr_e = np.zeros_like(c_e); den_e = np.zeros(len(EE) - 1)
sel_piece = np.zeros((nf, len(POPS))); closure = []
for ip, pop in enumerate(POPS):
    d, nout = load(pop)
    T = {f: terms(f, pop) for f in FLOWS}
    tm = tuple(np.mean([T[f][j] for f in FLOWS], 0) for j in range(3))
    mean = {n: np.mean([d[f][n] for f in FLOWS], 0) for n in ("plus_q", "plus_r", "minus_q", "minus_r")}
    w = {k: B.window_mask(d[FLOWS[0]][f"obs_{k}"], SIZE, FLUX) for k in ARMS}
    m0 = d[FLOWS[0]]["moments"]
    lf, rr = np.log10(m0[:, 0]), m0[:, 1] / m0[:, 0]
    ee = np.hypot(m0[:, 2], m0[:, 3]) / m0[:, 1]
    ib = np.digitize(lf, FE) - 1, np.digitize(rr, RE) - 1
    ok2 = (ib[0] >= 0) & (ib[0] < len(FE) - 1) & (ib[1] >= 0) & (ib[1] < len(RE) - 1)
    ie = np.digitize(ee, EE) - 1
    oke = (ie >= 0) & (ie < len(EE) - 1)
    # K-comb per-arm totals (bias.ghat's non-conditional branch)
    a_q, a_r = sel_pieces(tm)
    Rt, gh = {}, {}
    for k in ARMS:
        Qt = w[k] @ mean[f"{k}_q"] - nout[k] * a_q
        Rt[k] = -np.tensordot(w[k], mean[f"{k}_r"], 1) + nout[k] * a_r
        gh[k] = np.linalg.solve(Rt[k], Qt)
    m_comb = B.bias(mean["plus_q"], mean["plus_r"], mean["minus_q"], mean["minus_r"], G,
                    sel=(w["plus"], w["minus"]), ns=tuple((nout[k],) + tm for k in ARMS))[0]
    rbar11 = 0.5 * (mean["plus_r"][:, 0, 0] + mean["minus_r"][:, 0, 0])
    wbar = 0.5 * (w["plus"] + w["minus"])
    np.add.at(den, (ib[0][ok2], ib[1][ok2]), (wbar * -rbar11)[ok2])
    np.add.at(cnt, (ib[0][ok2], ib[1][ok2]), wbar[ok2])
    np.add.at(den_e, ie[oke], (wbar * -rbar11)[oke])
    for j, f in enumerate(FLOWS):
        dg = {}
        for k in ARMS:
            dq = d[f][f"{k}_q"] - mean[f"{k}_q"]
            dr = d[f][f"{k}_r"] - mean[f"{k}_r"]
            per = w[k][:, None] * (dq + np.einsum("nab,b->na", dr, gh[k]))     # dQ_tot - dR_tot g_hat, per target
            dg[k] = np.linalg.solve(Rt[k], per.T).T
            fq, fr = sel_pieces(T[f])
            dsel = -nout[k] * (fq - a_q) - nout[k] * (fr - a_r) @ gh[k]
            dg[k + "_sel"] = np.linalg.solve(Rt[k], dsel)
        dm = (dg["plus"][:, 0] - dg["minus"][:, 0]) / (2 * G)
        sp = (dg["plus_sel"][0] - dg["minus_sel"][0]) / (2 * G)
        sel_piece[j, ip] = sp
        m_k = B.bias(d[f]["plus_q"], d[f]["plus_r"], d[f]["minus_q"], d[f]["minus_r"], G,
                     sel=(w["plus"], w["minus"]), ns=tuple((nout[k],) + T[f] for k in ARMS))[0]
        closure.append((j, pop, m_k - m_comb, dm.sum() + sp))
        np.add.at(contrib[j], (ib[0][ok2], ib[1][ok2]), dm[ok2] / len(POPS))
        np.add.at(c_e[j], ie[oke], dm[oke] / len(POPS))
        dqa = 0.5 * ((d[f]["plus_q"] - mean["plus_q"])[:, 0] * w["plus"] - (d[f]["minus_q"] - mean["minus_q"])[:, 0] * w["minus"])
        drs = 0.5 * ((d[f]["plus_r"] - mean["plus_r"])[:, 0, 0] * w["plus"] + (d[f]["minus_r"] - mean["minus_r"])[:, 0, 0] * w["minus"])
        np.add.at(dq_num[j], (ib[0][ok2], ib[1][ok2]), dqa[ok2])
        np.add.at(dr_num[j], (ib[0][ok2], ib[1][ok2]), -drs[ok2])
        np.add.at(dq_e[j], ie[oke], dqa[oke])
        np.add.at(dr_e[j], ie[oke], -drs[oke])
    print(f"{pop}: {len(m0)} common rows, m_comb {1e3 * m_comb:+.3f}e-3", flush=True)

print("\nclosure (x1e-3): exact m_k - m_comb vs sum of target shares + selection piece")
for j in range(nf):
    rows = [c for c in closure if c[0] == j]
    ex, lin = np.mean([c[2] for c in rows]), np.mean([c[3] for c in rows])
    print(f"  {LAB[j]}: exact {1e3 * ex:+.3f}  linear {1e3 * lin:+.3f}  of which selection terms {1e3 * sel_piece[j].mean():+.3f}")

with np.errstate(invalid="ignore", divide="ignore"):
    dq_map = dq_num / (G * den); dr_map = dr_num / den
    dq_1d = dq_e / (G * den_e); dr_1d = dr_e / den_e
thin = cnt < 30                       # bins with too little window weight
for a in (dq_map, dr_map):
    a[:, thin] = np.nan
np.savez(f"{OUT}/flow_diff_maps.npz", contrib=contrib, dq=dq_map, dr=dr_map, weight=cnt, fe=FE, re=RE,
         ee=EE, c_e=c_e, dq_e=dq_1d, dr_e=dr_1d, sel_piece=sel_piece, flows=np.array(FLOWS))

# Figure 1: 2D maps, one row per flow
ext = [RE[0], RE[-1], FE[0], FE[-1]]
fig, ax = plt.subplots(nf, 3, figsize=(12.5, 3.0 * nf), constrained_layout=True, sharex=True, sharey=True)
panels = [(1e3 * contrib, "share of m1 offset (×1e-3 per bin)"), (dq_map, "ΔQ shear response (fraction)"),
          (dr_map, "ΔR11 / R11 (fraction)")]
for c, (arr, title) in enumerate(panels):
    lim = np.nanpercentile(np.abs(arr), 99)
    for j in range(nf):
        im = ax[j, c].imshow(arr[j], origin="lower", aspect="auto", extent=ext, cmap=DIV, vmin=-lim, vmax=lim,
                             interpolation="nearest")
        ax[j, c].add_patch(plt.Rectangle((SIZE[0], np.log10(FLUX[0])), SIZE[1] - SIZE[0],
                                         np.log10(FLUX[1]) - np.log10(FLUX[0]), fill=False, ec="#55534e", lw=1, ls="--"))
        if c == 0:
            ax[j, c].set_ylabel(f"{LAB[j]}\nlog10 Mf")
        if j == 0:
            ax[j, c].set_title(title, fontsize=10)
        if j == nf - 1:
            ax[j, c].set_xlabel("Mr/Mf  (low = large galaxy)")
    fig.colorbar(im, ax=ax[:, c], shrink=0.6)
fig.suptitle("Flow k minus per-galaxy flow mean, full90k window (dashed), 8 realisations pooled", fontsize=11)
fig.savefig(f"{OUT}/flow_diff_maps_2d.png", dpi=130)

# Figure 2: the same quantities against |e|
xc = 0.5 * (EE[1:] + EE[:-1])
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
for c, (arr, title) in enumerate([(1e3 * c_e, "share of m1 offset (×1e-3 per bin)"),
                                  (dq_1d, "ΔQ shear response (fraction)"), (dr_1d, "ΔR11 / R11 (fraction)")]):
    ax[c].axhline(0, color="#a3a19b", lw=1)
    for j in range(nf):
        ax[c].plot(xc, arr[j], color=COL[j], lw=2, marker="o", ms=4, label=LAB[j])
    ax[c].set_title(title, fontsize=10); ax[c].set_xlabel("|e| of the g = 0 arm")
    ax[c].grid(alpha=0.25, lw=0.5)
ax[0].legend(fontsize=8, frameon=False)
fig.savefig(f"{OUT}/flow_diff_vs_e.png", dpi=130)
print(f"\nwrote {OUT}/flow_diff_maps_2d.png, flow_diff_vs_e.png, flow_diff_maps.npz")
