"""Flux-scaled Mr/Mf taper: tau(Mf) = sqrt(max(sigma*^2 - sigma(Mf)^2, 0)), sigma* = sigma(Mr/Mf) at Mf 10000, so
the total smoothing sqrt(sigma^2 + tau^2) never drops below its Mf = 10000 value.  The low-flux edge is hard (no tau_Mf).
Exploratory plot only (2026-10-15).
sigma(Mf) is the marginal 1-sigma of Mr/Mf at the upper size edge, from the median (Mf, Mr) C_M block of desv g = 0
targets near Mr/Mf 3.5 (C_M is ~flux-independent: sigma_f 221-245 over Mf 2200-60000).
Usage: python dev/plot_taper_scaled.py [--tag x6r] [--mf-ref 10000]
"""
import argparse, os, sys
import numpy as np, fitsio
sys.path.insert(0, "dev")
import plot_slides as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import norm  # noqa: E402


def edge_cov(r0, n=300000):
    import bfd
    d = fitsio.read(S.TARGETS, columns=["moments", "cov"], rows=range(n))
    m, C = d["moments"].astype(np.float64), np.asarray(bfd.MomentCovariance.bulkUnpack(d["cov"]), np.float64)
    near = (np.abs(m[:, 1] / m[:, 0] - r0) < 0.1) & (m[:, 0] > S.WIN_FLUX[0]) & (m[:, 0] < S.WIN_FLUX[1])
    return np.median(C[near][:, :2, :2], axis=0), near.sum()


def sig_ratio(mf, r0, c):   # marginal sd of Mr/Mf at (Mf, r0 Mf), linearised
    return np.sqrt(c[1, 1] - 2 * r0 * c[0, 1] + r0 ** 2 * c[0, 0]) / mf


def scaled_weight(lmf, r, tau):
    mf = 10.0 ** lmf
    t = np.maximum(tau(mf), 1e-12)
    return ((norm.cdf((r - S.WIN_SIZE[0]) / t) - norm.cdf((r - S.WIN_SIZE[1]) / t))
            * ((mf >= S.WIN_FLUX[0]) - norm.cdf((mf - S.WIN_FLUX[1]) / S.TAPER[1])))   # hard low-flux edge


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="x6r")
    ap.add_argument("--mf-ref", type=float, default=10000.0)
    ap.add_argument("--out", default="plots/slides")
    a = ap.parse_args()
    r0 = S.WIN_SIZE[1]
    c, k = edge_cov(r0)
    s_ref = sig_ratio(a.mf_ref, r0, c)
    tau = lambda mf: np.sqrt(np.maximum(s_ref ** 2 - sig_ratio(mf, r0, c) ** 2, 0.0))
    mf = np.logspace(np.log10(S.WIN_FLUX[0]), np.log10(S.WIN_FLUX[1]), 400)
    print(f"edge C from {k} targets: sigma_f {np.sqrt(c[0, 0]):.0f} sigma_r {np.sqrt(c[1, 1]):.0f} "
          f"rho {c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]):.3f};  sigma* = sigma(Mr/Mf | Mf {a.mf_ref:g}) = {s_ref:.4f}")
    for v in (2200, 5000, 10000, 20000, 50000, 90000):
        print(f"  Mf {v:6d}: sigma {sig_ratio(v, r0, c):.4f}  tau_scaled {float(tau(v)):.4f}  "
              f"total now {np.hypot(sig_ratio(v, r0, c), S.TAPER[0]):.4f}  scaled {np.hypot(sig_ratio(v, r0, c), tau(v)):.4f}")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(22, 9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    sg = sig_ratio(mf, r0, c)
    ax0.plot(mf, sg, c="purple", lw=2, label=r"target noise $\sigma_{M_r/M_f}$ (upper edge)")
    ax0.axhline(S.TAPER[0], c="tab:green", ls=":", lw=2, label=rf"current taper $\tau={S.TAPER[0]}$")
    ax0.plot(mf, np.hypot(sg, S.TAPER[0]), c="tab:green", lw=2, label=r"current total $\sqrt{\sigma^2+\tau^2}$")
    ax0.plot(mf, tau(mf), c="tab:orange", ls=":", lw=2.5, label=r"scaled taper $\tau(M_f)=\sqrt{\max(\sigma_*^2-\sigma^2,0)}$")
    ax0.plot(mf, np.hypot(sg, tau(mf)), c="tab:orange", lw=2.5, label=r"scaled total $=\max(\sigma,\sigma_*)$")
    ax0.axvline(a.mf_ref, c="grey", lw=1)
    ax0.axhline(s_ref, c="grey", lw=1, ls="--")
    ax0.text(a.mf_ref * 1.05, 0.3, rf"$M_f={a.mf_ref:g}$, $\sigma_*={s_ref:.3f}$", fontsize=14, color="grey")
    ax0.set_xscale("log"); ax0.set_yscale("log"); ax0.set_ylim(5e-3, 0.5)
    ax0.set_xlabel(r"$M_f$", fontsize=20); ax0.set_ylabel(r"smoothing width in $M_r/M_f$", fontsize=20)
    ax0.tick_params(labelsize=14); ax0.legend(fontsize=13, loc="lower left"); ax0.grid(alpha=0.3, which="both")
    ax0.set_title(rf"Mr/Mf smoothing at the upper edge ($M_r/M_f={r0}$)", fontsize=17)

    obs, flo = S.samples(a.tag, 500_000, True)
    xr, yr = S.RANGE[0], S.RANGE[1]
    lx, ly = np.linspace(*xr, 800), np.linspace(*yr, 800)
    W = scaled_weight(*np.meshgrid(lx, ly), tau)
    W0 = S.taper_weight(*np.meshgrid(lx, ly))
    im = ax1.imshow(W, origin="lower", extent=(*xr, *yr), aspect="auto", interpolation="bilinear", zorder=0, vmin=0,
                    vmax=1, cmap=S.matplotlib.colors.LinearSegmentedColormap.from_list("w", ["white", "#f5b971"]))
    ax1.contour(lx, ly, W, levels=[norm.cdf(-1), 0.5, norm.cdf(1)], colors="tab:orange", linewidths=[1.5, 2, 1.5],
                linestyles=[":", "-", ":"], zorder=3)
    ax1.contour(lx, ly, W0, levels=[norm.cdf(-1), norm.cdf(1)], colors="tab:green", linewidths=1, linestyles=":", zorder=3)
    for cc, col in ((obs, "tab:blue"), (flo, "k")):
        S.corner.hist2d(cc[:, 0], cc[:, 1], ax=ax1, bins=200, range=[xr, yr], color=col, smooth=2.0,
                        plot_datapoints=False, plot_density=False, fill_contours=False, no_fill_contours=True,
                        new_fig=False, contour_kwargs=dict(linewidths=1))
    for v, _, ex, ey in S.edge_ellipses((2200, 3500, 6000, 12000, 25000, 60000), r0):
        ax1.plot(ex, ey, c="purple", lw=1.5, zorder=6)
    ax1.axhline(S.STAR[1], c="tab:red", lw=1)
    ax1.set_xlim(xr); ax1.set_ylim(yr)
    ax1.set_xlabel(S.LABELS[0], fontsize=20); ax1.set_ylabel(S.LABELS[1], fontsize=20); ax1.tick_params(labelsize=14)
    for lab, kw in (("Templates (cut)", dict(c="tab:blue")), (f"Prior flow ({a.tag}, cut)", dict(c="k")),
                    ("scaled-taper w = 0.5", dict(c="tab:orange", lw=2)),
                    ("scaled-taper w = 0.16, 0.84 (edge $\\pm1\\tau$)", dict(c="tab:orange", ls=":")),
                    ("current taper w = 0.16, 0.84 (edge $\\pm1\\tau$)", dict(c="tab:green", ls=":")),
                    (r"Target 1$\sigma$ noise", dict(c="purple")), ("Stars", dict(c="tab:red"))):
        ax1.plot([], [], label=lab, **kw)
    ax1.legend(fontsize=12, loc="lower right", framealpha=0.9)
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.01).set_label("scaled-taper window weight w", size=16)
    ax1.set_title(r"Window weight with the flux-scaled $M_r/M_f$ taper, hard low-flux edge", fontsize=17)
    p = os.path.join(a.out, f"taper_scaled_{a.tag}.png")
    fig.savefig(p, dpi=120, bbox_inches="tight")
    print("saved", p)
