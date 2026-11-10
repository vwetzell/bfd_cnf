"""Exact (sympy, rational arithmetic) check of the analytic Q, S used by shear.qs_path_loss_analytic (2026-10-30).

Model (shear stage): chart xi = c(x); shear layer U(xi, g) = xi + A(xi).g + 1/2 g.B(xi).g EXACTLY (models.shear.
ShearResponse: `response` is z + Q.g + 1/2 g.R.g); frozen bulk log-density L(y).  log p(x | g) = L(U(xi, g)) +
log det dU/dxi + log det c'(x), the last g-free.  Claimed, at g = 0 (indices i, j over moments, a, b over g):

  Q_a  = L_i A_ia + d_i A_ia
  R_ab = L_ij A_ia A_jb + L_i B_iab + d_i B_iab - d_j A_ia d_i A_jb          S = R + Q Q^T

Part 1 checks these against direct differentiation of log p (random polynomials L, A, B, several points).
Part 2 checks the decomposition the training loss uses: along a template's shear path x(t) = m + t.D + 1/2 t.W.t,
xi(t) = c(x(t)), the loss needs (w Q)(t) and (w S)(t) to SECOND order in t at t = 0.  The bulk enters only through
G(t) = grad L(xi(t)) and H(t) = hess L(xi(t)), so replacing them by their second-order Taylor polynomials in t
(G0 + t G_t + 1/2 t t G_tt, same for H, the coefficients precomputed once per template from the frozen bulk) must
leave lq = sum_a [w Q_a^2 - 2 d_ta (w Q_a)] and ls = sum_ab [w S_ab^2 - 2 d_ta d_tb (w S_ab)] unchanged exactly.
Usage: <venv with sympy>/bin/python dev/qs_analytic_check.py
"""
import itertools
import random

import sympy as sp

random.seed(5)
d = 3                                          # moment dimension (the algebra is dimension-free; 3 keeps it fast)
xi = sp.symbols(f"xi0:{d}")
g = sp.symbols("g0:2")
t = sp.symbols("t0:2")
r = lambda: sp.Rational(random.randint(-6, 6), random.randint(1, 4))


def poly(vars_, deg):
    mons = [m for k in range(deg + 1) for m in itertools.combinations_with_replacement(vars_, k)]
    return sum(r() * sp.Mul(*m) for m in mons)


ys = sp.symbols(f"y0:{d}")
Lexpr = poly(ys, 4)
A = sp.Matrix(d, 2, lambda i, a: poly(xi, 2))
Bs = [[[None] * 2 for _ in range(2)] for _ in range(d)]
for i in range(d):
    for a in range(2):
        for b in range(a, 2):
            Bs[i][a][b] = Bs[i][b][a] = poly(xi, 2)
B = lambda i, a, b: Bs[i][a][b]


def U(gv):
    return [xi[i] + sum(A[i, a] * gv[a] for a in range(2))
            + sp.Rational(1, 2) * sum(B(i, a, b) * gv[a] * gv[b] for a in range(2) for b in range(2)) for i in range(d)]


def L_at(y):
    return Lexpr.subs(dict(zip(ys, y)), simultaneous=True)


def analytic_QR(G, H, at):
    """The claimed Q (2,), R (2, 2) from grad L = G, hess L = H, and A, B with their xi-derivatives at `at`."""
    sub = dict(zip(xi, at))
    Av = A.subs(sub)
    dA = [[[sp.diff(A[i, a], xi[j]).subs(sub) for j in range(d)] for a in range(2)] for i in range(d)]
    Q = [sum(G[i] * Av[i, a] for i in range(d)) + sum(dA[i][a][i] for i in range(d)) for a in range(2)]
    R = [[sum(H[i][j] * Av[i, a] * Av[j, b] for i in range(d) for j in range(d))
          + sum(G[i] * B(i, a, b).subs(sub) for i in range(d))
          + sum(sp.diff(B(i, a, b), xi[i]).subs(sub) for i in range(d))
          - sum(dA[i][a][j] * dA[j][b][i] for i in range(d) for j in range(d)) for b in range(2)] for a in range(2)]
    return Q, R


# ---- Part 1: Q, R against direct differentiation -------------------------------------------------------------
# Jacobian dU/dxi symbolically, then the point substituted, so only g stays symbolic (exact rationals throughout).
Uq = U(g)
J = sp.Matrix(d, d, lambda i, j: sp.diff(Uq[i], xi[j]))
gradL = [sp.diff(Lexpr, ys[i]) for i in range(d)]
hessL = [[sp.diff(gradL[i], ys[j]) for j in range(d)] for i in range(d)]
g0 = {g[0]: 0, g[1]: 0}
for k in range(4):
    pt = [r() for _ in range(d)]
    sub = dict(zip(xi, pt))
    Jp = J.subs(sub)
    assert Jp.subs(g0) == sp.eye(d)                       # U is the identity at g = 0
    logp = L_at([e.subs(sub) for e in Uq]) + sp.log(Jp.det())
    Qd = [sp.nsimplify(sp.diff(logp, g[a]).subs(g0)) for a in range(2)]
    Rd = [[sp.nsimplify(sp.diff(logp, g[a], g[b]).subs(g0)) for b in range(2)] for a in range(2)]
    G = [gv.subs(dict(zip(ys, pt))) for gv in gradL]
    H = [[h.subs(dict(zip(ys, pt))) for h in row] for row in hessL]
    Qa, Ra = analytic_QR(G, H, pt)
    assert all(Qa[a] - Qd[a] == 0 for a in range(2)), (Qa, Qd)
    assert all(Ra[a][b] - Rd[a][b] == 0 for a in range(2) for b in range(2)), (Ra, Rd)
    print(f"part 1 point {k}: Q {Qd}  R {Rd}  -- analytic EXACT", flush=True)

# ---- Part 2: the bulk only through 2nd-order Taylor of G(t), H(t) along the path --------------------------------
xs = sp.symbols(f"x0:{d}")
c = [poly(xs, 2) for _ in range(d)]            # a generic polynomial chart x -> xi
wexpr = 1 + poly(xs, 2) / 50                   # a smooth weight of x alone
m0 = [r() for _ in range(d)]
D = [[r() for _ in range(d)] for _ in range(2)]                     # D[a][k]
W = [[[r() for _ in range(d)] for _ in range(2)] for _ in range(2)]
for k in range(d):
    W[1][0][k] = W[0][1][k]
xt = [m0[k] + sum(t[a] * D[a][k] for a in range(2))
      + sp.Rational(1, 2) * sum(t[a] * t[b] * W[a][b][k] for a in range(2) for b in range(2)) for k in range(d)]
z0 = {t[0]: 0, t[1]: 0}
# raw (untruncated) path quantities: the exact side differentiates these directly
xit = [ci.subs(dict(zip(xs, xt)), simultaneous=True) for ci in c]
wt = wexpr.subs(dict(zip(xs, xt)), simultaneous=True)


def taylor2(e):
    """Second-order Taylor polynomial of e(t) about t = 0, by differentiation (no expansion of e)."""
    out = e.subs(z0)
    for a in range(2):
        out += t[a] * sp.diff(e, t[a]).subs(z0)
    for a in range(2):
        for b in range(2):
            out += sp.Rational(1, 2) * t[a] * t[b] * sp.diff(e, t[a], t[b]).subs(z0)
    return sp.expand(out)


def QS_path(taylor):
    Gt = [gv.subs(dict(zip(ys, xit)), simultaneous=True) for gv in gradL]
    Ht = [[h.subs(dict(zip(ys, xit)), simultaneous=True) for h in row] for row in hessL]
    if taylor:   # the bulk ONLY through the 2nd-order Taylor coefficients of G(t), H(t) -- what training stores
        Gt = [taylor2(e) for e in Gt]
        Ht = [[taylor2(e) for e in row] for row in Ht]
    Q, R = analytic_QR(Gt, Ht, xit)
    S = [[R[a][b] + Q[a] * Q[b] for b in range(2)] for a in range(2)]
    return Q, S


def losses(Q, S):
    """By differentiation then t = 0: no truncation anywhere."""
    w0 = wt.subs(z0)
    lq = sum((wt * Q[a]).subs(z0) ** 2 / w0 - 2 * sp.diff(wt * Q[a], t[a]).subs(z0) for a in range(2))
    ls = sum((wt * S[a][b]).subs(z0) ** 2 / w0 - 2 * sp.diff(wt * S[a][b], t[a], t[b]).subs(z0)
             for a in range(2) for b in range(2))
    return sp.nsimplify(lq), sp.nsimplify(ls)


full = losses(*QS_path(False))
tay = losses(*QS_path(True))
print(f"part 2: lq exact {full[0]}  taylor {tay[0]}")
print(f"        ls exact {full[1]}  taylor {tay[1]}")
assert sp.simplify(full[0] - tay[0]) == 0 and sp.simplify(full[1] - tay[1]) == 0
print("ALL EXACT")
