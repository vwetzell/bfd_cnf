"""Real vs closed loop, first order, per observed bin.  (2026-10-26)  Offline numpy.

Same flow solves both catalogs (real `fixed` renders and the `closednw2` exact-model generator), so the selection
terms are shared and the corrected real - closed gap is the uncorrected one.  Per bin b of each arm's OWN observed
moments (as the window does), with W = the full90k window (Mr/Mf 2.2-3.5, Mf 2200-90k):
  share  n_b / n_W                                     (P: the zeroth order, density)
  A_b    (sum q+ - sum q-)/2G / sum_W(-r)              (dP/dg: what the targets' response puts in the numerator)
  R_b    sum_b(-r) / sum_W(-r)                         (the model's Fisher weight in that bin)
  c_b    A_b - R_b: bin b's contribution to the windowed uncorrected m1 (sum_b c_b = m1_u)
Reported x1e3, real, closed, real - closed (independent catalogs: group bootstrap on each).
Usage: python dev/closed_real_first_order.py CLOSED.npz REAL.npz [more CLOSED REAL pairs...]
"""
import sys, numpy as np

G, W_S, W_F = 0.02, (2.2, 3.5), (2200, 90000)
BINS = {"Mf": (lambda o: o[:, 0], [2200, 3000, 4500, 8000, 20000, 90000]),
        "Mr/Mf": (lambda o: o[:, 1] / o[:, 0], [2.2, 2.6, 3.0, 3.2, 3.3, 3.4, 3.5])}


def win(o):
    s = o[:, 1] / o[:, 0]
    return (s >= W_S[0]) & (s < W_S[1]) & (o[:, 0] >= W_F[0]) & (o[:, 0] < W_F[1])


def stats(z, seed):
    """per bootstrap replicate (row 0 = the full sample): {(binning, b): (share, A, R, c)}"""
    op, om = z["obs_plus"], z["obs_minus"]
    wp, wm = win(op), win(om)
    rng = np.random.default_rng(seed); grp = rng.integers(0, 200, len(op))
    ks = np.vstack([np.arange(200), rng.integers(0, 200, (200, 200))])
    b = lambda x: np.bincount(grp, x, 200)[ks].sum(1)
    qp, qm = z["plus_q"][:, 0], z["minus_q"][:, 0]
    rp, rm = -z["plus_r"][:, 0, 0], -z["minus_r"][:, 0, 0]
    RW = (b(rp * wp) + b(rm * wm)) / 2
    NW = (b(wp.astype(float)) + b(wm.astype(float))) / 2
    out = {}
    for name, (f, e) in BINS.items():
        xp, xm = f(op), f(om)
        for lo, hi in zip(e[:-1], e[1:]):
            ip, im = wp & (xp >= lo) & (xp < hi), wm & (xm >= lo) & (xm < hi)
            A = (b(qp * ip) - b(qm * im)) / (2 * G) / RW
            R = (b(rp * ip) + b(rm * im)) / 2 / RW
            n = (b(ip.astype(float)) + b(im.astype(float))) / 2 / NW
            out[name, f"{lo}-{hi}"] = np.stack([n, A, R, A - R])
    tot = (b(qp * wp) - b(qm * wm)) / (2 * G) / RW - 1
    return out, tot


def fm(x): return f"{1e3 * x[0]:+8.1f}±{1e3 * x[1:].std():.1f}"


args = sys.argv[1:]
for cf, rf in zip(args[::2], args[1::2]):
    (c, ct), (r, rt) = stats(np.load(cf), 1), stats(np.load(rf), 2)
    print(f"### closed {cf.rsplit('/', 1)[-1]}  real {rf.rsplit('/', 1)[-1]}")
    print(f"  window uncorrected m1 x1e3: real {fm(rt)}  closed {fm(ct)}  real-closed {fm(rt - ct)}")
    print(f"  {'bin':>16s}  {'share: real-closed':>20s}  {'A: real-closed':>18s}  {'R: real-closed':>18s}"
          f"  {'c_b real':>14s} {'c_b closed':>14s} {'c_b real-closed':>16s}")
    for k in c:
        d = r[k] - c[k]
        print(f"  {k[0]:>5s} {k[1]:>10s}  {fm(d[0]):>20s}  {fm(d[1]):>18s}  {fm(d[2]):>18s}"
              f"  {fm(r[k][3]):>14s} {fm(c[k][3]):>14s} {fm(d[3]):>16s}")
