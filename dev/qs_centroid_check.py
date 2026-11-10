"""Exact (sympy, rational arithmetic) check of the analytic centroid-stage Q, R (2026-10-30).

Chain data -> base: chart, SigmaXBlockLayer (g-blind, frozen in phase 2), CentroidShearAdapter a(z) = z + V(z).g
(EXACTLY linear in g: models.bijections.CentroidShearAdapter._w), ShearResponse U(y, g) = y + A.g + 1/2 g.B.g
(exact), bulk L.  With z1 the frozen SigmaXBlockLayer output and F(y, g) = L(U(y, g)) + log det dU/dy:
  log p = F(z1 + V(z1).g, g) + log det(I + g_a dV_a(z1)) + (g-free terms)
Claimed, at g = 0:
  Q_a  = F_y . V_a + F_ga + tr dV_a
  R_ab = V_a^T F_yy V_b + V_a . F_y,gb + V_b . F_y,ga + F_ga,gb - tr(dV_a dV_b)
with F_y = grad L, F_g = the shear stage's Q, F_yy = hess L, F_yg = grad of the shear stage's Q, F_gg = its R.
Part 2: the phase-2 Q loss along a path x(t) needs z1(t) to first order and F_y, F_g at z1(t) to first order only.
Usage: <venv with sympy>/bin/python dev/qs_centroid_check.py
"""
import itertools
import random

import sympy as sp

random.seed(9)
d = 3
y = sp.symbols(f"y0:{d}")
g = sp.symbols("g0:2")
t = sp.symbols("t0:2")
r = lambda: sp.Rational(random.randint(-6, 6), random.randint(1, 4))


def poly(vars_, deg):
    mons = [m for k in range(deg + 1) for m in itertools.combinations_with_replacement(vars_, k)]
    return sum(r() * sp.Mul(*m) for m in mons)


ys = sp.symbols(f"u0:{d}")
Lexpr = poly(ys, 4)
A = sp.Matrix(d, 2, lambda i, a: poly(y, 2))
Bs = [[[None] * 2 for _ in range(2)] for _ in range(d)]
for i in range(d):
    for a in range(2):
        for b in range(a, 2):
            Bs[i][a][b] = Bs[i][b][a] = poly(y, 2)
V = sp.Matrix(d, 2, lambda i, a: poly(y, 2))          # adapter velocity, a(z) = z + V(z).g
half = sp.Rational(1, 2)


def U(yv, gv):
    sub = dict(zip(y, yv))
    return [yv[i] + sum(A[i, a].subs(sub, simultaneous=True) * gv[a] for a in range(2))
            + half * sum(Bs[i][a][b].subs(sub, simultaneous=True) * gv[a] * gv[b] for a in range(2) for b in range(2))
            for i in range(d)]


def F_full(yv, gv):
    """F(y, g) = L(U(y, g)) + log det dU/dy, y symbolic or numeric."""
    Uq = U(list(y), gv)
    J = sp.Matrix(d, d, lambda i, j: sp.diff(Uq[i], y[j]))
    sub = dict(zip(y, yv))
    return Lexpr.subs(dict(zip(ys, [e.subs(sub, simultaneous=True) for e in Uq])), simultaneous=True) + \
        sp.log(J.subs(sub, simultaneous=True).det())


g0 = {g[0]: 0, g[1]: 0}

# ---- Part 1 ---------------------------------------------------------------------------------------------------
# F's derivatives at g = 0 as functions of y (symbolic), by direct differentiation of F_full
Fs = F_full(list(y), list(g))
Fy = [sp.diff(Fs, y[i]).subs(g0) for i in range(d)]
Fg = [sp.diff(Fs, g[a]).subs(g0) for a in range(2)]
Fyy = [[sp.diff(Fs, y[i], y[j]).subs(g0) for j in range(d)] for i in range(d)]
Fyg = [[sp.diff(Fs, y[i], g[a]).subs(g0) for a in range(2)] for i in range(d)]
Fgg = [[sp.diff(Fs, g[a], g[b]).subs(g0) for b in range(2)] for a in range(2)]
for k in range(3):
    z1 = [r() for _ in range(d)]
    sub = dict(zip(y, z1))
    # direct: log p(g) = F(z1 + V(z1).g, g) + log det(I + g_a dV_a(z1)), only g symbolic
    Vz = V.subs(sub)
    a_g = [z1[i] + sum(Vz[i, a] * g[a] for a in range(2)) for i in range(d)]
    dV = [sp.Matrix(d, d, lambda i, j: sp.diff(V[i, a], y[j]).subs(sub)) for a in range(2)]
    Ja = sp.eye(d) + g[0] * dV[0] + g[1] * dV[1]
    # F at the point a_g with g symbolic: substitute y -> a_g into F_full's symbolic form
    logp = Fs.subs(dict(zip(y, a_g)), simultaneous=True) + sp.log(Ja.det())
    Qd = [sp.nsimplify(sp.diff(logp, g[a]).subs(g0)) for a in range(2)]
    Rd = [[sp.nsimplify(sp.diff(logp, g[a], g[b]).subs(g0)) for b in range(2)] for a in range(2)]
    ev = lambda e: sp.nsimplify(e.subs(sub, simultaneous=True))
    Fy_, Fg_ = [ev(e) for e in Fy], [ev(e) for e in Fg]
    Fyy_ = [[ev(e) for e in row] for row in Fyy]
    Fyg_ = [[ev(e) for e in row] for row in Fyg]
    Fgg_ = [[ev(e) for e in row] for row in Fgg]
    Qa = [sum(Fy_[i] * Vz[i, a] for i in range(d)) + Fg_[a] + dV[a].trace() for a in range(2)]
    Ra = [[sum(Vz[i, a] * Fyy_[i][j] * Vz[j, b] for i in range(d) for j in range(d))
           + sum(Vz[i, a] * Fyg_[i][b] + Vz[i, b] * Fyg_[i][a] for i in range(d))
           + Fgg_[a][b] - (dV[a] * dV[b]).trace() for b in range(2)] for a in range(2)]
    assert all(sp.simplify(Qa[a] - Qd[a]) == 0 for a in range(2)), (Qa, Qd)
    assert all(sp.simplify(Ra[a][b] - Rd[a][b]) == 0 for a in range(2) for b in range(2)), (Ra, Rd)
    print(f"part 1 point {k}: Q {Qd}  R {Rd}  -- analytic EXACT", flush=True)

# F_g and F_y are the shear stage's own Q and grad L (dev/qs_analytic_check.py's formulas): check that too
Gs = [sp.diff(Lexpr, ys[i]) for i in range(d)]
for k in range(2):
    pt = [r() for _ in range(d)]
    sub, subu = dict(zip(y, pt)), dict(zip(ys, pt))
    Qsh = [sum(Gs[i].subs(subu) * A[i, a].subs(sub) for i in range(d)) + sum(sp.diff(A[i, a], y[i]).subs(sub) for i in range(d))
           for a in range(2)]
    assert all(sp.simplify(sp.nsimplify(Fg[a].subs(sub)) - Qsh[a]) == 0 for a in range(2))
    assert all(sp.simplify(sp.nsimplify(Fy[i].subs(sub)) - Gs[i].subs(subu)) == 0 for i in range(d))
print("F_g = shear-stage Q, F_y = grad L: EXACT")

# ---- Part 2: the Q loss along a path needs z1(t), F_y(t), F_g(t) to FIRST order only ------------------------------
xs = sp.symbols(f"x0:{d}")
Zmap = [poly(xs, 2) for _ in range(d)]                  # chart then the frozen SigmaXBlockLayer, generic
m0 = [r() for _ in range(d)]
D = [[r() for _ in range(d)] for _ in range(2)]
xt = [m0[k] + sum(t[a] * D[a][k] for a in range(2)) for k in range(d)]
z1t = [zm.subs(dict(zip(xs, xt)), simultaneous=True) for zm in Zmap]
z0t = {t[0]: 0, t[1]: 0}


def Q_of(z1v, Fyv, Fgv):
    sub = dict(zip(y, z1v))
    Vz = V.subs(sub, simultaneous=True)
    trdV = [sum(sp.diff(V[i, a], y[i]).subs(sub, simultaneous=True) for i in range(d)) for a in range(2)]
    return [sum(Fyv[i] * Vz[i, a] for i in range(d)) + Fgv[a] + trdV[a] for a in range(2)]


def lq(Q):
    return sp.nsimplify(sum(Q[a].subs(z0t) ** 2 - 2 * sp.diff(Q[a], t[a]).subs(z0t) for a in range(2)))


Fy_t = [e.subs(dict(zip(y, z1t)), simultaneous=True) for e in Fy]
Fg_t = [e.subs(dict(zip(y, z1t)), simultaneous=True) for e in Fg]
exact = lq(Q_of(z1t, Fy_t, Fg_t))
taylor1 = lambda e: e.subs(z0t) + sum(t[a] * sp.diff(e, t[a]).subs(z0t) for a in range(2))
approx = lq(Q_of([taylor1(e) for e in z1t], [taylor1(e) for e in Fy_t], [taylor1(e) for e in Fg_t]))
print(f"part 2: lq exact {exact}\n        first-order stored terms {approx}")
assert sp.simplify(exact - approx) == 0
print("ALL EXACT")
