"""
shear.py
========
Phase 2: learn the shear conditioning of P(m | g, Sigma_X) by likelihood.

The flow LEARNS the g dependence rather than being handed a response map, because
for a real population the shear response is not a function of m at all: two
galaxies with identical moments have different higher-order structure and
respond differently.  What BFD needs is the density P(m|g) (paper eq. 10-13),
so the density is what the loss targets.

Training data is the sheared template population.  bfd computes each template's
shear derivatives analytically (paper appendix C) at high S/N, and imsims stores
them, so a template's lensed moments are exact:

    m_i(g) = m_i + Q_i g + 1/2 g . R_i . g

Draw a g per template, push it through, and maximise log P(m_i(g) | g).  When
templates that share m carry different (Q, R), those samples land in different
places and the flow learns the resulting spread.  Low-S/N target validation
comes later.

Usage:
    python shear.py train  --data ../bfd_cnf_imsims/data/moments.fits
    python shear.py derivs --data ../bfd_cnf_imsims/data/moments.fits
    python shear.py check  --data ../bfd_cnf_imsims/data/moments.fits
"""

from __future__ import annotations

import argparse
import time

import equinox as eqx
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

import train_loop

import bulk

# XLA picks matmul precision PER PROCESS, and on this flow that is worth ~1
# nat in the log-densities ([[tf32-breaks-paired-runs]]; `bias.py` has forced
# this since f1f3c92).  Training left unpinned is worse than imprecise, it is
# not comparable: two processes at the SAME seed landed at even log-dets of
# 0.019 and 1.430 -- different basins, not scatter -- which silently voided a
# paired experiment on 2026-08-20.  Costs ~7%.
jax.config.update("jax_default_matmul_precision", "highest")

from flowjax.bijections import Chain, Invert
from flowjax.distributions import Transformed

from models.bijections import CoeffNet, check_point_source
from models.shear import G_MAX, ShearResponse, dm_dg

# Second-order in g is the model (paper sec. 5.5), so training over a range wider
# than any real shear costs nothing and pins the quadratic term down properly.
# Re-exported from models.shear, which is where the layers can see it.

# Training steps fused into one `lax.scan` per dispatch; also the print interval.
REPORT = 500


def catalog_point_source(path, ext=1):
    """(PSRC, PSRC_MC) from a catalog's table header, else its primary header (dev/stamp_point_source.py), else None."""
    for e in (ext, 0):
        h = fitsio.read_header(path, e)
        if "PSRC" in h:
            return h["PSRC"], h["PSRC_MC"]
    return None


def load(path):
    """Moments and their exact shear derivatives, as float64 arrays, physical
    rows only (`bulk.physical`: J > 0).  Four J <= 0 rows in the DES-depth bdg2d
    templates wrecked the shear stage; no earlier training catalog has any, so
    their splits are unchanged."""
    check_point_source(catalog_point_source(path), path)
    t = fitsio.read(path)
    f64 = lambda a: np.asarray(a, dtype=np.float64)
    m = f64(t["moments"])
    ok = bulk.physical(m)
    return m[ok], f64(t["dm_dg"])[ok], f64(t["d2m_dg2"])[ok]


def load_labels(path):
    """The population's `red` flag if the catalog has one, else None.

    Only the two-type Sersic catalogs carry it; it is a diagnostic label, never
    an input to the flow -- nothing observable tells a target which type it is.
    """
    try:
        pop = fitsio.read(path, ext="POPULATION")
    except OSError:
        return None
    return np.asarray(pop["red"], dtype=bool) if "red" in pop.dtype.names else None


def lens(m, q, r, g):
    """Exact lensed moments of a template: m + Q.g + 1/2 g.R.g (batched)."""
    g1, g2 = g[:, 0], g[:, 1]
    quad = jnp.stack([0.5 * g1 * g1, g1 * g2, 0.5 * g2 * g2], axis=-1)
    return m + jnp.einsum("bi,bim->bm", g, q) + jnp.einsum("bi,bim->bm", quad, r)


def sample_g(key, n, g_max=G_MAX):
    """Uniform over the disc |g| <= g_max, so no direction is preferred."""
    k1, k2 = jr.split(key)
    ang = jr.uniform(k1, (n,), maxval=2 * jnp.pi)
    rad = g_max * jnp.sqrt(jr.uniform(k2, (n,)))
    return jnp.stack([rad * jnp.cos(ang), rad * jnp.sin(ang)], axis=-1)


def _antithetic(idx, gkey, g_max):
    """`(g, take)` for one antithetic batch over the templates `idx`.

    Template `take[k]` appears twice: at `+g[k]` and, `len(idx)` rows later, at
    `-g[k]`.  That pairing is the whole point -- the population scatter is what
    swamps the shear signal, it is common to the two rows of a pair, and it
    cancels in the gradient, leaving only the g dependence.

    Was inlined in `train`'s `step` and WRONG from at least 2026-08 until
    2026-08-20: it drew `idx.shape[0] // 2` shears, which made `g` half the
    length of the duplicated template list, so the trailing `[: g.shape[0]]`
    sliced the second copy off again.  The duplication was a no-op, `+g` and
    `-g` landed on DIFFERENT templates, no scatter cancelled, and the effective
    batch was half what `--batch` asked for.  `tests/test_shear.py::
    test_antithetic_pairing` is what stops it coming back.
    """
    g_half = sample_g(gkey, idx.shape[0], g_max)
    return jnp.concatenate([g_half, -g_half]), jnp.concatenate([idx, idx])


def _trainable(flow, bulk_frozen):
    """Filter spec selecting what the optimiser may move.

    Freezing the bulk matters more than it looks.  The g dependence is worth
    ~0.3 nats/galaxy against a ~35 nat total, so if the bulk is free it will
    happily absorb batch noise and drown the signal the shear layer needs.
    """
    if not bulk_frozen:
        return eqx.is_inexact_array
    spec = jax.tree.map(lambda _: False, flow)
    # Located BY TYPE, not by index: the chart is bijections[0] now and the
    # conditional layers follow it, so an index here silently froze the shear
    # layer and trained the chart instead.
    return eqx.tree_at(
        lambda f: _shear_layer(f), spec,
        replace=jax.tree.map(eqx.is_inexact_array, _shear_layer(flow)))


def _scale(m):
    """Per-moment normalisation [Mf, Mr, Mr, Mr, Mc].  Each moment is divided by
    its own magnitude, so the residuals are fractional and flux-blind -- except
    the spin-2 pair, which is divided by Mr because M1 and M2 pass through zero."""
    return jnp.stack([m[:, 0], m[:, 1], m[:, 1], m[:, 1], m[:, 4]], axis=-1)


def partial_norms(m, q_true, r_true):
    """Per-partial RMS of the truth: (2, 5) for Q, (3, 5) for R.

    dM1/dg1 has RMS ~0.37 against dM1/dg2's ~0.01 -- a factor ~27, 750x squared
    -- so an unnormalised mean over the (2, 5)/(3, 5) blocks supervises the ten
    Q partials and fifteen (three independent, g1g1/g1g2/g2g2) R partials
    wildly unevenly.  Dividing each by its own RMS over the batch it is
    measured on makes `train`'s derivative term a mean of equally-weighted
    residual/RMS pieces, which is exactly what `shear.check` and
    `dev/check_dmdg_components.py` report.
    """
    s = _scale(m)[:, None, :]
    return (jnp.sqrt(jnp.mean((q_true / s) ** 2, axis=0)),
            jnp.sqrt(jnp.mean((r_true / s) ** 2, axis=0)))




def gls_vec(d, m):
    """(n, 2, 5) derivative residuals (already divided by `_scale`) -> (n, 9), in each template's own e-frame (spin-2
    rotation of g and of the (M1, M2) pair by -arg(e), so a covariance learned from invariants is isotropic), with the
    exact identity dM2/dg1 = dM1/dg2 removed: its antisymmetric part is zero for every template and for the layer
    (variance 1e-18 of the largest, FINAL_VALIDATION_RESULTS 5.17)."""
    b = -jnp.arctan2(m[:, 3], m[:, 2])
    c, s = jnp.cos(b), jnp.sin(b)
    R = jnp.stack([jnp.stack([c, -s], -1), jnp.stack([s, c], -1)], -2)
    y = jnp.einsum("nab,nbk->nak", R, d)
    s2 = jnp.einsum("nak,nbk->nab", y[:, :, 2:4], R)
    y = jnp.concatenate([y[:, :, :2], s2, y[:, :, 4:]], axis=2)
    return jnp.stack([y[:, 0, 0], y[:, 0, 1], y[:, 0, 2], (y[:, 0, 3] + y[:, 1, 2]) / jnp.sqrt(2.0), y[:, 0, 4],
                      y[:, 1, 0], y[:, 1, 1], y[:, 1, 3], y[:, 1, 4]], -1)


def gls_vec2(d, m):
    """(n, 3, 5) second-derivative residuals [g1g1, g1g2, g2g2] (already divided by `_scale`) -> (n, 14): `gls_vec`'s
    e-frame for the second order (both g indices and the (M1, M2) pair rotated by -arg(e)), the symmetric g pair kept
    once, and the exact e-frame identity d2M2/dg1dg1 = d2M1/dg1dg2 removed (templates: |difference| <= 5e-7 of rms 0.41,
    2026-11-02; the layer's are both 0 to 3e-8)."""
    b = -jnp.arctan2(m[:, 3], m[:, 2])
    c, s = jnp.cos(b), jnp.sin(b)
    R = jnp.stack([jnp.stack([c, -s], -1), jnp.stack([s, c], -1)], -2)
    T = jnp.stack([jnp.stack([d[:, 0], d[:, 1]], 1), jnp.stack([d[:, 1], d[:, 2]], 1)], 1)   # (n, 2, 2, 5)
    y = jnp.einsum("nac,nbd,ncdk->nabk", R, R, T)
    s2 = jnp.einsum("nabk,nlk->nabl", y[..., 2:4], R)
    y = jnp.concatenate([y[..., :2], s2, y[..., 4:]], -1)
    return jnp.concatenate([y[:, 0, 0, :3], ((y[:, 0, 0, 3] + y[:, 0, 1, 2]) / jnp.sqrt(2.0))[:, None], y[:, 0, 0, 4:],
                            y[:, 0, 1, :2], y[:, 0, 1, 3:], y[:, 1, 1]], -1)


def _cov_inputs(m):
    """The four rotation invariants (log Mf, Mr/Mf, Mc/Mr, |e|^2) of the raw moments."""
    return jnp.stack([jnp.log(m[:, 0]), m[:, 1] / m[:, 0], m[:, 4] / m[:, 1],
                      (m[:, 2] ** 2 + m[:, 3] ** 2) / m[:, 1] ** 2], -1)


class DerivCov(eqx.Module):
    """TRAINING-ONLY head for `--deriv-gls`: the Cholesky factor L(m) of the conditional PRECISION of a template's
    derivative target given its moments, in `gls_vec`'s 9 e-frame components, a smooth function of the invariants (no
    binning).  With it the Q part of the deriv term is the Gaussian likelihood of D | m, so the mean is fit by
    generalised least squares -- the efficient estimator of the same E[D | m] -- instead of by the per-partial RMS
    normalisation, which weights the precise spin-0 trace (0.3-2% scatter) like the noisy partials (50-90%) and leaves
    the coherent response to each seed (FINAL_VALIDATION_RESULTS 5.17, dev/info_floor.py).  Not part of the saved flow.
    Starts at the targets' own per-component scale (last layer zeroed)."""
    net: CoeffNet
    mu: tuple = eqx.field(static=True)
    sd: tuple = eqx.field(static=True)
    d0: tuple = eqx.field(static=True)
    order: int = eqx.field(static=True, default=1)   # 2: the R target (`gls_vec2`, 14 components), `--deriv-gls2`

    def __init__(self, key, m, q, cut, order=1):
        self.order = order
        keep = np.asarray(bulk.selected(np.asarray(m), cut)) if cut else np.ones(len(m), bool)
        u = np.asarray(_cov_inputs(jnp.asarray(m[keep])))
        self.mu, self.sd = tuple(float(x) for x in u.mean(0)), tuple(float(x) for x in u.std(0))
        vec = gls_vec if order == 1 else gls_vec2
        y = np.asarray(vec(jnp.asarray(q[keep]) / _scale(jnp.asarray(m[keep]))[:, None, :], jnp.asarray(m[keep])))
        self.d0 = tuple(float(x) for x in -np.log(y.std(0)))
        net = CoeffNet(key, 4, len(np.tril_indices(len(self.d0))[0]), 64, 2, jax.nn.silu)
        self.net = eqx.tree_at(lambda n: (n.layers[-1].weight, n.layers[-1].bias), net,
                               (jnp.zeros_like(net.layers[-1].weight), jnp.zeros_like(net.layers[-1].bias)))

    def __call__(self, m):
        """(n, 5) -> L (n, K, K) lower triangular, positive diagonal, and sum log diag L (K = 9, or 14 for order 2)."""
        k = len(self.d0)
        tr = np.tril_indices(k)
        x = jax.vmap(self.net)((_cov_inputs(m) - jnp.asarray(self.mu)) / jnp.asarray(self.sd))
        L = jnp.zeros((m.shape[0], k, k)).at[:, tr[0], tr[1]].set(x)
        dg = jnp.exp(jnp.diagonal(L, axis1=1, axis2=2) + jnp.asarray(self.d0))
        return L.at[:, jnp.arange(k), jnp.arange(k)].set(dg), jnp.sum(jnp.log(dg), -1)


def gls_q_term(head, qq, q, s, m, logdet=True):
    """Per-template Gaussian NLL of the Q residual under `head`, per component: (|L^T y|^2 - log det Lambda) / 9.
    `logdet=False` drops the log det, which moves only the head: the convergence check watches the fit, not the head's
    ever-finer covariance (with it in, a GLS stage never plateaued -- spin-2 response flat for 120k steps, 2026-10-31)."""
    y = gls_vec((qq - q) / s, m)
    L, ld = head(m)
    return (jnp.sum(jnp.einsum("nji,nj->ni", L, y) ** 2, -1) - (2.0 * ld if logdet else 0.0)) / 9.0


def gls_r_term(head, rr, r, s, m, logdet=True):
    """`gls_q_term` for the R residual: `head` an order-2 DerivCov, 14 e-frame components (`gls_vec2`)."""
    y = gls_vec2((rr - r) / s, m)
    L, ld = head(m)
    return (jnp.sum(jnp.einsum("nji,nj->ni", L, y) ** 2, -1) - (2.0 * ld if logdet else 0.0)) / 14.0


def ibp_cross_div(layer, chart, head, m_i, cff_i, G, nq):
    """--noise-g-ibp (2026-11-09 night, FINAL_VALIDATION_RESULTS.md "shear stage under-responds at the size tail"): the
    score-free replacement, at one template, of the Q regression's cross term with the noise-G part of the target.
    With q = D_T + N, N = cff G grad log p, the per-template quadratic holds c(m) = h(m) . grad log p (linear in the
    score); E[h . grad log p] = -E[div h] (integration by parts over the template density), so the term is -div h,
    with no density model.  The two head-only pieces (|L^T y_N|^2, and D_T's cross term with N) are dropped: they move
    the covariance head, not the regression's optimum."""
    def c_of(mm, sc):
        qq = dm_dg(layer, mm, chart)[0][None]
        sv = _scale(mm[None])[:, None, :]
        N = cff_i * jnp.einsum("gij,j->gi", G, sc)[None]
        if head is None:
            return -2.0 * jnp.mean(qq * N / (sv * nq) ** 2)
        L, _ = head(mm[None])
        a = jnp.einsum("nji,nj->ni", L, gls_vec(qq / sv, mm[None]))
        b = jnp.einsum("nji,nj->ni", L, gls_vec(N / sv, mm[None]))
        return -2.0 * jnp.sum(a * b) / 9.0
    h = lambda mm: jax.grad(lambda sc: c_of(mm, sc))(jnp.zeros(5, mm.dtype))
    return -jnp.trace(jax.jacfwd(h)(m_i))


def bulk_score(flow, m, batch=2000):
    """grad_m log p_bulk at each training moment, with the shear layer peeled off.

    Q = score . u + div u, so this is the weight the ESTIMATOR puts on a response
    error -- and the reason a response fit that is uniformly excellent in the
    unweighted metric (slope 1.000, corr 0.999 on all ten partials) can still sit
    16x above its Var[Q|m] floor once contracted with the score.  Constant during
    shear training, because the bulk is frozen.
    """
    bij = [b for b in flow.bijection.bijection.bijections
           if not isinstance(b, ShearResponse)]
    bulk_flow = Transformed(flow.base_dist, Invert(Chain(bij).merge_chains()))
    g = eqx.filter_jit(jax.vmap(jax.grad(bulk_flow.log_prob)))
    return jnp.concatenate([g(m[i:i + batch]) for i in range(0, len(m), batch)])


def noise_g2_term(score, cff, g2_path):
    """cbar_i G2 grad log p_t(T_i), (n, 3, 5): the second-order counterpart of `noise_g_term` for the d2m_dg2 target
    ([g1g1, g1g2, g2g2]).  bfd's getTemplate shears the pixel noise at second order too, and G2 = Cov(dW, dM) per unit
    C_ff (`dev/noise_G2.py`, exact), so E[W_T | T] = E[w | T] - G2 grad log p_t(T) by the same Tweedie argument
    (TEMPLATE_NOISE_HIGHER_ORDER.md section 2).  Uncorrected, a GLS fit of the noisy R target shifted corrected m1 by
    +1.2 to +3.1e-3 on DES-depth templates and +0.1 on deep ones (RESULTS 5.21, 2026-11-03)."""
    G2 = np.load(g2_path)["G2"]
    return np.asarray(cff)[:, None, None] * np.einsum("gij,nj->ngi", G2, np.asarray(score))


def noise_g_term(score, cff, g_path):
    """G_i grad log p_t(T_i), (n, 2, 5): what regressing onto a noisy template's dm_dg leaves out.

    bfd's getTemplate shears the template's pixel noise along with the galaxy, and that noise
    in dm_dg is correlated with the moment noise (G = Cov(dD, dM), a pure noise-model quantity,
    `dev/noise_G.py`).  So E[D_T | T] = E[D(m) | T] - G grad log p_t(T) (Tweedie, any population),
    and a layer fit to D_T believes template noise shears -- +0.0006 to +0.0009 in desv corrected
    m1 (2026-10-09).  Adding this term to the target makes the layer's optimum the transport of the
    flow's own noisy-template density p_t under "galaxy shears, noise does not".  `score` is the
    flow's own grad log p_t (its frozen bulk); `cff` each template's own C_ff, since G is stored
    per unit C_ff.  Validated on bdg2d: pure-noise G = twin-extracted G to <1% for every galaxy
    type; the flow's score reproduces the measured noise term at 0.91-0.96 across the window."""
    G = np.load(g_path)["G"]
    return np.asarray(cff)[:, None, None] * np.einsum("gij,nj->ngi", G, np.asarray(score))


def shear_path(m, D, W, g):
    """phi(g) = m + g_a D_a + 1/2 g_a g_b W_ab: one template's moments along its own shear path.
    D (2, 5) = dm_dg, W (3, 5) = d2m_dg2 as [g1g1, g1g2, g2g2]."""
    W2 = jnp.stack([jnp.stack([W[0], W[1]]), jnp.stack([W[1], W[2]])])
    return m + g @ D + 0.5 * jnp.einsum("a,b,abk->k", g, g, W2)


def qs_of(lp, x):
    """(Q, S) of a model log p(x | g) at g = 0: Q = d log p/dg (2,), S = R + Q Q^T = (d2 p/dg2) / p (2, 2)."""
    g0 = jnp.zeros(2, x.dtype)
    Q = jax.grad(lp, 1)(x, g0)
    return Q, jax.hessian(lp, 1)(x, g0) + jnp.outer(Q, Q)


def qs_path_loss(lp, m, D, W, w=None, second=True):
    """Per-template integration-by-parts losses on the model's own Q and S (2026-10-30).

    The sheared population is the templates moved along their paths, E_{p_g}[f] = E_i[f(phi_i(g))], so at
    g = 0, for any smooth f: E_p[f Q*_a] = E_i[d_a f(phi_i)] and E_p[f S*_ab] = E_i[d_a d_b f(phi_i)], with
    Q* = d log p/dg and S* = R* + Q* Q*^T the TRUE ones.  Both sides are linear in the per-template D, W, so
    no conditional mean E[dm/dg | m] is needed.  With f = the model's own (weighted) Q, S:
      lq_i = sum_a  [w Q_a^2   - 2 d_a (w Q_a)(phi_i)]       E_i[lq] = E_p[w |Q - Q*|^2]   + const
      ls_i = sum_ab [w S_ab^2  - 2 d_a d_b (w S_ab)(phi_i)]   E_i[ls] = E_p[w ||S - S*||^2] + const
    S, not R: R* = S* - Q*^2 has no form linear in the templates; lq pins Q, so ls pins R.
    `w(x)`: a smooth weight of x ALONE (e.g. the selection probability at one reference covariance) --
    it must move with x along the path and must not depend on per-template labels, else the identity
    targets Q*(x | label).  Returns (lq, ls) for one template (ls = 0 with second=False)."""
    wt = (lambda x: 1.0) if w is None else w

    def wq(g):
        x = shear_path(m, D, W, g)
        Q, S = qs_of(lp, x)
        return wt(x) * Q, wt(x) * S

    g0 = jnp.zeros(2, m.dtype)
    (wQ, wS), w0 = wq(g0), wt(m)
    inv = jnp.where(w0 > 0, 1.0 / jnp.where(w0 > 0, w0, 1.0), 0.0)     # w Q^2 = (w Q)^2 / w; 0 where w = 0
    lq = jnp.sum(wQ * wQ) * inv - 2.0 * jnp.trace(jax.jacfwd(lambda g: wq(g)[0])(g0))
    if not second:
        return lq, jnp.zeros(())
    H = jax.jacfwd(jax.jacfwd(lambda g: wq(g)[1]))(g0)            # (2, 2, 2, 2): [ab, cd] = d_c d_d (w S_ab)
    ls = jnp.sum(wS * wS) * inv - 2.0 * jnp.einsum("abab->", H)
    return lq, ls


def bulk_logp_chart(flow):
    """log p_b(y): the frozen bulk's log-density in CHART coordinates (the layers after the chart and the shear
    layer, plus the base) -- L in `qs_from_parts`.  Shear-stage chains only ([chart, shear, *bulk])."""
    bij = flow.bijection.bijection.bijections
    assert isinstance(bij[1], ShearResponse) and not any(isinstance(b, ShearResponse) for b in bij[2:])
    return Transformed(flow.base_dist, Invert(Chain(list(bij[2:])).merge_chains())).log_prob


QS_NTERMS = 5 + 10 + 20 + 25 + 50 + 100


def qs_bulk_terms(flow, m, D, W, batch=512):
    """Per template, the frozen bulk's part of `qs_path_loss_analytic`, computed ONCE (the bulk does not train in
    the shear stage): G = grad L and H = hess L at xi(t) = chart(shear_path(t)), with their first and second
    t-derivatives at t = 0 -- G (5,), G_t (5, 2), G_tt (5, 2, 2), H (5, 5), H_t (5, 5, 2), H_tt (5, 5, 2, 2),
    flattened to (n, QS_NTERMS).  The losses read derivatives of order <= 2 in t only, so the 2nd-order Taylor
    polynomials in t built from these are exact for them (dev/qs_analytic_check.py, part 2)."""
    L, chart = bulk_logp_chart(flow), _chart(flow)

    def one(mi, Di, Wi):
        def gh(t):
            xi = chart.transform(shear_path(mi, Di, Wi, t))
            return jax.grad(L)(xi), jax.hessian(L)(xi)
        z = jnp.zeros(2, mi.dtype)
        parts = (gh(z), jax.jacfwd(gh)(z), jax.jacfwd(jax.jacfwd(gh))(z))
        return jnp.concatenate([p.ravel() for k in range(2) for p in (parts[0][k], parts[1][k], parts[2][k])])

    f = eqx.filter_jit(jax.vmap(one))
    return jnp.concatenate([f(m[i:i + batch], D[i:i + batch], W[i:i + batch]) for i in range(0, len(m), batch)])


def _unpack_terms(c):
    sizes, shapes = (5, 10, 20, 25, 50, 100), ((5,), (5, 2), (5, 2, 2), (5, 5), (5, 5, 2), (5, 5, 2, 2))
    out, k = [], 0
    for n_, s_ in zip(sizes, shapes):
        out.append(c[k:k + n_].reshape(s_))
        k += n_
    return out


def qs_from_parts(layer, xi, G, H):
    """Analytic (Q, S) of log p(x | g) = L(U(xi, g)) + log det dU/dxi + (chart term, g-free) at g = 0, where
    U = xi + A.g + 1/2 g.B.g is the shear layer EXACTLY (A, B = `response_tensors`), G = grad L, H = hess L:
      Q_a  = G_i A_ia + d_i A_ia
      R_ab = H_ij A_ia A_jb + G_i B_iab + d_i B_iab - d_j A_ia d_i A_jb,      S = R + Q Q^T
    Checked exactly (sympy, random polynomials) in dev/qs_analytic_check.py."""
    A, B = layer.response_tensors(xi)                                    # (5, 2), (5, 2, 2)
    dA = jax.jacfwd(lambda z: layer.response_tensors(z)[0])(xi)          # (5, 2, 5): d_j A_ia
    dB = jax.jacfwd(lambda z: layer.response_tensors(z)[1])(xi)          # (5, 2, 2, 5)
    Q = G @ A + jnp.einsum("iai->a", dA)
    R = (jnp.einsum("ia,ij,jb->ab", A, H, A) + jnp.einsum("i,iab->ab", G, B)
         + jnp.einsum("iabi->ab", dB) - jnp.einsum("iaj,jbi->ab", dA, dA))
    return Q, R + jnp.outer(Q, Q)


def qs_path_loss_analytic(layer, chart, terms, m, D, W, w=None, second=True):
    """`qs_path_loss` with the frozen bulk entering only through its precomputed `qs_bulk_terms` row: the same
    two losses, exactly (to float roundoff), but the derivatives taken each step run through the chart, the
    shear layer and a quadratic polynomial in t -- not through the 8-layer bulk (2026-10-30)."""
    G0, Gt, Gtt, H0, Ht, Htt = _unpack_terms(terms)
    wt = (lambda x: 1.0) if w is None else w

    def wq(t):
        x = shear_path(m, D, W, t)
        G = G0 + Gt @ t + 0.5 * jnp.einsum("iab,a,b->i", Gtt, t, t)
        H = H0 + Ht @ t + 0.5 * jnp.einsum("ijab,a,b->ij", Htt, t, t)
        Q, S = qs_from_parts(layer, chart.transform(x), G, H)
        return wt(x) * Q, wt(x) * S

    g0 = jnp.zeros(2, m.dtype)
    (wQ, wS), w0 = wq(g0), wt(m)
    inv = jnp.where(w0 > 0, 1.0 / jnp.where(w0 > 0, w0, 1.0), 0.0)
    lq = jnp.sum(wQ * wQ) * inv - 2.0 * jnp.trace(jax.jacfwd(lambda t: wq(t)[0])(g0))
    if not second:
        return lq, jnp.zeros(())
    Hs = jax.jacfwd(jax.jacfwd(lambda t: wq(t)[1]))(g0)
    return lq, jnp.sum(wS * wS) * inv - 2.0 * jnp.einsum("abab->", Hs)


QC_NTERMS = 5 + 10 + 5 + 10 + 2 + 4


def _centroid_parts(flow):
    """(chart, SigmaXBlockLayer, CentroidShearAdapter, F) of an adapter chain [chart, sxl, adapter, shear, *bulk],
    F(y, cond) = the frozen shear + bulk log-density in shear-input coordinates (shear log-det included)."""
    bij = flow.bijection.bijection.bijections
    assert isinstance(bij[3], ShearResponse) and type(bij[2]).__name__ == "CentroidShearAdapter"
    L = Transformed(flow.base_dist, Invert(Chain(list(bij[4:])).merge_chains())).log_prob

    def F(yv, cond):
        u, ld = bij[3].transform_and_log_det(yv, cond)
        return L(u) + ld
    return bij[0], bij[1], bij[2], F


def qc_frozen_terms(flow, m, D, cond, batch=512):
    """Phase-2 centroid stage (SigmaXBlockLayer frozen, adapter training): per point, the frozen parts of
    `q_path_loss_centroid`, computed ONCE -- z1 = sxl(chart(x)) and, with F the frozen shear + bulk density,
    F_y = grad_y F(z1, g=0) and F_g = d F/dg (the shear stage's own Q), each with its first derivative along the
    point's shear path x(t) = m + t.D: z1 (5,), z1_t (5, 2), F_y (5,), F_y,t (5, 2), F_g (2,), F_g,t (2, 2),
    flattened to (n, QC_NTERMS).  `cond` (5,) = [0, 0, C00, C01, C11], one Sigma_X for all points.  The Q loss
    reads first t-derivatives only, so first-order Taylor in t is exact for it (dev/qs_centroid_check.py, part 2)."""
    chart, sxl, _, F = _centroid_parts(flow)
    sx = cond[2:]

    def one(mi, Di):
        def parts(t):
            z1 = sxl.transform(chart.transform(mi + t @ Di), cond)
            Fy = jax.grad(lambda yv: F(yv, cond))(z1)
            Fg = jax.grad(lambda gv: F(z1, jnp.concatenate([gv, sx])))(jnp.zeros(2, mi.dtype))
            return z1, Fy, Fg
        z = jnp.zeros(2, mi.dtype)
        p0, p1 = parts(z), jax.jacfwd(parts)(z)
        return jnp.concatenate([p.ravel() for k in range(3) for p in (p0[k], p1[k])])

    f = eqx.filter_jit(jax.vmap(one))
    return jnp.concatenate([f(m[i:i + batch], D[i:i + batch]) for i in range(0, len(m), batch)])


def _unpack_qc(c):
    shapes = ((5,), (5, 2), (5,), (5, 2), (2,), (2, 2))
    out, k = [], 0
    for s_ in shapes:
        n_ = int(np.prod(s_))
        out.append(c[k:k + n_].reshape(s_))
        k += n_
    return out


def qc_from_parts(adapter, z1, Fy, Fg, sx):
    """Analytic Q of the adapter chain at g = 0: Q_a = F_y . V_a + F_ga + tr dV_a, V_a = the adapter's velocity
    for unit g_a (exactly linear in g).  Checked exactly in dev/qs_centroid_check.py."""
    Vof = lambda z: jax.jacfwd(lambda gv: adapter._w(z, jnp.concatenate([gv, sx])))(jnp.zeros(2, z.dtype))   # (5, 2)
    V = Vof(z1)
    trdV = jnp.einsum("iai->a", jax.jacfwd(Vof)(z1))
    return Fy @ V + Fg + trdV


def q_path_loss_centroid(adapter, terms, m, D, sx, w=None):
    """`qs_path_loss`'s Q loss for the phase-2 centroid stage, analytic: the frozen chart, SigmaXBlockLayer, shear
    layer and bulk enter only through their `qc_frozen_terms` row; each step differentiates only the adapter."""
    z1, z1t, Fy, Fyt, Fg, Fgt = _unpack_qc(terms)
    wt = (lambda x: 1.0) if w is None else w

    def wq(t):
        return wt(m + t @ D) * qc_from_parts(adapter, z1 + z1t @ t, Fy + Fyt @ t, Fg + Fgt @ t, sx)

    g0 = jnp.zeros(2, m.dtype)
    wQ, w0 = wq(g0), wt(m)
    inv = jnp.where(w0 > 0, 1.0 / jnp.where(w0 > 0, w0, 1.0), 0.0)
    return jnp.sum(wQ * wQ) * inv - 2.0 * jnp.trace(jax.jacfwd(wq)(g0))


def qs_path_loss_uv(lp, m, D, W, u, v, w=None, second=True):
    """`qs_path_loss` estimated along random +-1 directions u, v in g-space (independent, E[u u^T] = I):
    every sum over shear components is a trace, so sum_a d_a(w Q_a) = E_u[D_u (w u.Q)],
    sum_ab d_a d_b (w S_ab) = E_uv[D_u D_v (w u^T S v)], |Q|^2 = E[(u.Q)^2], ||S||^2 = E[(u^T S v)^2] --
    unbiased per template, in expectation equal to `qs_path_loss`.  All derivatives are single-direction
    forward-mode (jvp) chains: u.Q and u^T R v by jvp-of-jvp in the condition, then D_u, D_v along the shear
    path, instead of `qs_path_loss`'s full Jacobians over a reverse-mode inner gradient (2026-10-30)."""
    wt = (lambda x: 1.0) if w is None else w
    z = jnp.zeros(2, m.dtype)

    def inner(g):                                     # (w u.Q, w u^T S v) at phi(g)
        x = shear_path(m, D, W, g)
        lpx = lambda h: lp(x, h)
        uQ, uRv = jax.jvp(lambda h: jax.jvp(lpx, (h,), (u,))[1], (z,), (v,))
        if not second:
            return wt(x) * uQ, jnp.zeros(())
        vQ = jax.jvp(lpx, (z,), (v,))[1]
        return wt(x) * uQ, wt(x) * (uRv + uQ * vQ)

    if not second:
        (a0, _), (da, _) = jax.jvp(inner, (z,), (u,))
        w0 = wt(m)
        inv = jnp.where(w0 > 0, 1.0 / jnp.where(w0 > 0, w0, 1.0), 0.0)
        return a0 * a0 * inv - 2.0 * da, jnp.zeros(())
    d1 = lambda g: jax.jvp(inner, (g,), (u,))
    ((a0, b0), (da, _)), (_, (_, dbb)) = jax.jvp(d1, (z,), (v,))
    w0 = wt(m)
    inv = jnp.where(w0 > 0, 1.0 / jnp.where(w0 > 0, w0, 1.0), 0.0)
    return a0 * a0 * inv - 2.0 * da, b0 * b0 * inv - 2.0 * dbb


def train(flow, data, key, steps=6000, batch=1024, lr=3e-3, bulk_frozen=True,
          g_max=G_MAX, deriv_weight=0.0, score=None, score_weight=0.0,
          ema=0.0, val_set=None, check_every=5000, converge=None, stop_on="nod2", ckpt=None,
          cut=None, cut_samples=4096, cov=None, val_cov=None, jac_weight=0.0,
          q_loss=0.0, s_loss=0.0, qs_batch=256, deriv_gls=False,
          deriv_gls2=False, ibp=None):
    """Likelihood only by default: the g dependence is learned from P(m|g) alone.

    The cost is convergence.  The g dependence is worth ~0.3 nats/galaxy against
    a ~35 nat total, so on the NLL alone the signal is a small part of a noisy
    objective.  For the spin-2 (coherent, O(g)) part of the response that is
    merely slow: NLL alone recovers it (`dev/spin0_selfconsistent_levers.py`,
    `logs/spin0_levers.log`: M1/M2 alpha 0.96-0.97).  For the spin-0
    (flux/size/concentration) part it is not a rate, it is a floor: that
    response is ODD in the shape e, so it cancels in the population density at
    O(g) and only appears at O(g^2), ~400x weaker than the spin-2 signal at
    g_max=0.02 (measured Fisher information ~0.011/galaxy).  The same
    self-consistency control -- target exactly representable, bulk exactly
    correct, Var[Q|m] = 0 by construction, so every other explanation is
    excluded -- shows NLL alone recovering Mc at alpha ~ -0.03 (i.e. not at
    all), and shows every convergence knob failing to fix it: g_max 0.02 -> 0.10
    (25x more spin-0 signal, by the O(g^2) scaling) makes EVERY coefficient
    worse, including the previously-fine spin-2 ones; batch 1024 -> 65536 at
    fixed steps monotonically worsens the dm/dg residual against bfd truth
    (`logs/batch_probe_fixed/`) while held-out NLL does not move.  So
    `deriv_weight` is not a fine-tuning knob in the sense the rest of this
    project forbids one -- there is no value to search for that trades one
    metric against another.  It regresses the layer's own (dm/dg, d2m/dg2)
    (`models.shear.dm_dg`) onto bfd's exact per-template derivative, which is
    never itself fit to anything (an analytic derivative of a known moment
    integral, `bfd.MomentCalculator.getTemplate`, appendix C) -- the same
    target NLL alone cannot see because the population density it maximises
    is, to the precision that matters here, insensitive to it.  `deriv_weight
    = 1e4` is what makes the term (order 1e-2 to 1) comparable to the ~35 nat
    NLL; the self-consistency control at that weight recovers every
    coefficient to alpha = 1.00.
    """
    m, q, r = (jnp.asarray(a) for a in data)
    nq, nr = partial_norms(m, q, r) if deriv_weight else (None, None)
    # `cut`: the NLL is the soft censored likelihood on the LENSED moments, S log p(x | g) +
    # (1 - S) log P(unselected | g, C) (bulk.sel_prob / bulk.log_p_unselected, each template's own
    # covariance `cov`); the deriv regression keeps the templates `bulk.selected` at g = 0
    # (selecting on the regressor does not bias E[dm/dg | m]).
    covs = jnp.asarray(cov) if cut else None
    if cut:
        t_np, c_ref = bulk.noise_scale(np.concatenate([cov, val_cov]))
        t_tr, t_v = jnp.asarray(t_np[:len(cov)]), jnp.asarray(t_np[len(cov):][:20000])
    assert not (cut and score_weight), '--template-cut does not mask --score-weight'
    s0 = np.asarray(data[0])[:, [0, 1, 4]]
    box = (jnp.asarray(0.5 * s0.min(0)), jnp.asarray(2.0 * s0.max(0)))   # bulk.log_p_unselected's guard
    # Per-moment normalisation of the score-weighted term, <(score_i Q_i)^2>,
    # shape (5,).  Fractional like the `mse` above, so the two weights are on
    # the same scale -- and per moment, so Mr and Mc cannot trade against each
    # other on magnitude.
    ns = jnp.mean((score[:, None, :] * q) ** 2, axis=(0, 1)) if score_weight \
        else None
    # `val_set` given: train to convergence on it (`train_loop.fit`); `steps` unused.
    # `converge=False` with a `val_set`: fixed cosine schedule, held-out terms only logged.
    converge = val_set is not None if converge is None else converge
    opt = train_loop.guard(optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adam(lr if converge else optax.cosine_decay_schedule(lr, steps))))
    # `deriv_gls`: the DerivCov head trains alongside the shear layer and is dropped on return.
    head = DerivCov(jr.fold_in(key, 77), np.asarray(m), np.asarray(q), cut) if deriv_gls and deriv_weight else None
    # `deriv_gls2` (2026-11-02): the same for the R part, its own order-2 head.
    head2 = DerivCov(jr.fold_in(key, 78), np.asarray(m), np.asarray(r), cut, order=2) if deriv_gls2 and deriv_weight else None
    params, static = eqx.partition((flow, head, head2), (_trainable(flow, bulk_frozen), eqx.is_inexact_array, eqx.is_inexact_array))
    state = opt.init(params)
    # See bulk.py's `train` docstring at [[health-gate-every-stage-and-track-jobs]]:
    # per-step loss is noisy, so the last iterate is one noisy draw -- EMA
    # averages over the last ~1/(1-ema) steps instead.
    ema_params = params
    # `q_loss` / `s_loss` (2026-10-30): proper squared errors on the model's own Q and S = R + QQ^T
    # (`qs_path_loss`), computed ANALYTICALLY (`qs_path_loss_analytic`): the bulk is frozen, so it enters only through
    # `qs_bulk_terms`, precomputed once here; each step differentiates only the chart, the shear layer and a quadratic
    # in t (52 s compile / 4 ms per 256 templates vs 359 s / 27 ms by autodiff, dev/qs_bench.py; exact to 1e-13,
    # dev/qs_analytic_numcheck.py).  On `qs_batch` templates per step at g = 0, weighted by the selection probability
    # at the reference covariance (a function of x alone) under `cut`.  Normalised by flow-independent scales of the
    # targets, u_a = score . D_a with the frozen bulk's score: E[w |u|^2] and its square (bdg2w20 ~45 and ~2e3; a
    # trained flow's E|Q|^2 52, E||S||^2 5.0e3; the initial flow's own E|Q|^2 ~0.08 -- the shear layer starts unbent
    # -- blew the NLL up).  Use q_loss alone: corrected m depends on P and dP/dg errors only, d2P errors cancel against
    # R_s ([[corrected-m-first-order-bias-formula]]), and s_loss on noisy templates lacks the second-order
    # template-noise correction (Cov(noise in dm_dg)).
    qs_w = (lambda x: bulk.sel_prob(x, jnp.asarray(c_ref), cut)) if cut else None
    if q_loss or s_loss:
        assert bulk_frozen, "the analytic q/s losses precompute the frozen bulk's terms"
        u2 = jnp.sum(jnp.einsum("nk,nak->na", bulk_score(flow, m[:4096]), q[:4096]) ** 2, 1)
        w0 = jax.vmap(qs_w)(m[:4096]) if cut else jnp.ones(4096)
        nQ = float(jnp.mean(w0 * u2))
        nS = nQ * nQ   # not E[w|u|^4]: 6e8 on bdg2w20, a few below-cut tail rows (9.4e3 on kept rows); S ~ Q^2
        t0 = time.time()
        terms = qs_bulk_terms(flow, m, q, r)
        terms_ok = jnp.all(jnp.isfinite(terms), 1)
        terms = jnp.where(terms_ok[:, None], terms, 0.0)
        keep = np.asarray(terms_ok) & (np.asarray(bulk.selected(np.asarray(m), cut)) if cut else True)
        k0 = int(np.argmax(keep))   # a kept row with finite terms, for the swap
        print(f"q/s path loss: weights {q_loss} / {s_loss}, scales E[w|u|^2] {nQ:.4g}  squared {nS:.4g}; bulk terms "
              f"for {len(m)} templates in {time.time() - t0:.0f} s, {int((~terms_ok).sum())} non-finite rows dropped",
              flush=True)

    def one(carry, _, mult=1.0):
        params, state, key, ema_params = carry
        key, sk, gk = jr.split(key, 3)
        idx = jr.randint(sk, (batch // 2,), 0, m.shape[0])
        g, take = _antithetic(idx, gk, g_max)
        x = lens(m[take], q[take], r[take], g)

        def loss_fn(p):
            model, head_, head2_ = eqx.combine(p, static)
            if cut:
                sw = bulk.sel_prob(x, covs[take], cut)
                # ponytail: one pooled P(unselected) over fresh |g| <= g_max draws; its g dependence is O(g^2)
                lpu = bulk.log_p_unselected(model, jr.fold_in(gk, 1), cut_samples, cut, t_tr[take], c_ref,
                                            condition=sample_g(jr.fold_in(gk, 2), cut_samples, g_max), box=box)
                nll = -jnp.mean(jnp.where(sw > 0, sw * model.log_prob(x, condition=g), 0.0) + (1.0 - sw) * lpu)  # S=0 rows: 0*-inf
            else:
                nll = -jnp.mean(model.log_prob(x, condition=g))
            loss = nll
            aux = jnp.zeros(3)   # (q term, s term, swapped rows), weighted and normalised as in the loss
            if cut and jac_weight:
                # Censored templates' share (1 - S_i) of a smoothness penalty, moved to the flow's OWN
                # draws below the cut (weight 1 - S(x; C_ref)) -- bulk.py's censored jac term, same
                # weight.  Selected templates get no penalty (none before the cut either).
                gs = sample_g(jr.fold_in(gk, 3), cut_samples, g_max)
                xs = jax.lax.stop_gradient(model.sample(jr.fold_in(gk, 4), (), condition=gs))
                s0_ = xs[:, jnp.array([0, 1, 4])]
                okd = jnp.all(jnp.isfinite(xs), -1) & jnp.all((s0_ > box[0]) & (s0_ < box[1]), -1)
                xs = jnp.where(okd[:, None], xs, m[0])
                pc = shear_jacobian_penalty(model, xs)
                okd = okd & jnp.isfinite(jax.lax.stop_gradient(pc))
                pc = jnp.where(okd, pc, 0.0)
                pc = jnp.minimum(pc, 100.0 * jax.lax.stop_gradient(jnp.median(jnp.where(okd, pc, jnp.inf))))
                wc = jnp.where(okd, 1.0 - bulk.sel_prob(xs, jnp.asarray(c_ref)[None, :], cut), 0.0)
                pen_c = jnp.sum(wc * pc) / jnp.maximum(jnp.sum(wc), 1e-6)
                loss = loss + jac_weight * jnp.mean(1.0 - sw) * pen_c
            if q_loss or s_loss:
                j = idx[:qs_batch]
                lay, cha = _shear_layer(model), _chart(model)
                qs = lambda jj: jax.vmap(lambda c_, a_, b_, d_: jnp.stack(qs_path_loss_analytic(
                    lay, cha, c_, a_, b_, d_, qs_w, second=bool(s_loss))))(terms[jj], m[jj], q[jj], r[jj])
                # Rows with non-finite precomputed terms, or a non-finite loss (an overflow in the layer's
                # derivatives): jnp.where on the output would still NaN the gradient, so find them with a
                # gradient-free pass and swap in a kept row at zero weight.
                ok = terms_ok[j] & jnp.all(jnp.isfinite(jax.lax.stop_gradient(qs(j))), 1)
                j = jnp.where(ok, j, k0)
                l2 = jnp.where(ok[:, None], qs(j), 0.0)
                l2 = jnp.sum(l2, 0) / jnp.maximum(jnp.sum(ok), 1)
                loss = loss + q_loss * l2[0] / nQ + s_loss * l2[1] / nS
                aux = jnp.stack([q_loss * l2[0] / nQ, s_loss * l2[1] / nS, jnp.sum(~ok).astype(l2.dtype)])
            if not deriv_weight:
                return loss, jnp.concatenate([nll[None], aux])
            layer, chart = _shear_layer(model), _chart(model)
            qq, rr = jax.vmap(dm_dg, in_axes=(None, 0, None))(layer, m[idx], chart)
            if layer.coeffs.net_r is not None:
                # --shear-split: the R target must not move Q.  Corrected m depends only on P and dP/dg; d2P errors cancel
                # against R_s (RESIDUAL_DERIVATION eq. 1), yet the raw d2m/dg2 holds Q twice (chart curvature, the inverse
                # map's (grad Q) Q), and with one shared net a noisy R target moved Q by +1.4e-3 in m1 (RESULTS 5.21,
                # xt/dens).  So Q's net is a constant inside the R term; only net_r learns from it.
                lay_r = eqx.tree_at(lambda l: l.coeffs.net, layer,
                                    jax.tree.map(lambda v: jax.lax.stop_gradient(v) if eqx.is_array(v) else v,
                                                 layer.coeffs.net))
                rr = jax.vmap(dm_dg, in_axes=(None, 0, None))(lay_r, m[idx], chart)[1]
            s = _scale(m[idx])[:, None, :]
            qt = q[idx] if ibp is None else ibp[2][idx]   # --noise-g-ibp: regress on the raw D_T ...
            per_q = (gls_q_term(head_, qq, qt, s, m[idx]) if head_ is not None
                     else jnp.mean(((qq - qt) / s / nq) ** 2, axis=(1, 2)))
            if ibp is not None:   # ... plus the score-free cross term with the noise-G part (ibp_cross_div)
                per_q = per_q + jax.vmap(lambda mi, ci: ibp_cross_div(layer, chart, head_, mi, ci, ibp[0], nq))(
                    m[idx], ibp[1][idx])
            per = per_q + (gls_r_term(head2_, rr, r[idx], s, m[idx]) if head2_ is not None
                           else jnp.mean(((rr - r[idx]) / s / nr) ** 2, axis=(1, 2)))
            if cut:
                sm = bulk.selected(m[idx], cut)
                mse = jnp.sum(jnp.where(sm, per, 0.0)) / jnp.maximum(jnp.sum(sm), 1)
            else:
                mse = jnp.mean(per)
            loss = loss + deriv_weight * mse
            if score_weight:
                # Score-weighted, but NOT contracted.  Contracting first --
                # mean((score . dq)^2) -- is the metric the estimator is actually
                # sensitive to, and supervising it directly does cut that metric
                # 28x for free.  It also leaves a four-dimensional null space per
                # template, and the optimiser walks straight into it: Mr and Mc
                # each grew ~10x on the extreme-score tail while anti-aligning,
                # so the contraction cancelled to 0.04 out of a ~90 sum and m1
                # merely changed sign (see `flows/shear_v3_sw.eqx`).  Weighting
                # each moment by the score SEPARATELY keeps the part that
                # matters -- that the tail is where the estimator looks -- and
                # removes the direction the exploit lived in.
                d = score[idx][:, None, :] * (qq - q[idx])
                loss = loss + score_weight * jnp.mean(
                    jnp.mean(d ** 2, axis=(0, 1)) / ns)
            return loss, jnp.concatenate([nll[None], aux])

        (loss, nll), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = opt.update(grads, state, params)
        params = eqx.apply_updates(params, jax.tree.map(lambda u: mult * u, updates))
        if ema:
            ema_params = jax.tree_util.tree_map(
                lambda e, q: ema * e + (1.0 - ema) * q, ema_params, params)
        return (params, state, key, ema_params), (loss, nll)

    # One `lax.scan` per REPORT steps rather than one dispatch per step.  A
    # batch-1024 pass through this flow is ~1e8 FLOPs -- microseconds of real
    # compute -- against ~10 ms of Python dispatch and kernel-launch latency per
    # step, which held the GPU at 33-43% SM.  Scanning moves the whole inner
    # loop inside one jit, so the launches happen once per chunk instead of once
    # per step.  The RNG stream is unchanged: same `jr.split(key, 3)` in the same
    # order, so this is a speed change and not a numerical one.
    @eqx.filter_jit
    def run(params, state, key, ema_params, n, mult=1.0):
        return jax.lax.scan(lambda c, x: one(c, x, mult),
                            (params, state, key, ema_params), None, length=n)

    def report(step, out):
        losses, nlls = out
        nl, tq, ts, nb = (float(x) for x in nlls[-1])
        qs_ = (f"  q term {tq:.2f}  s term {ts:.2f}  swapped {nb:.0f}" if q_loss or s_loss else "")
        if deriv_weight or q_loss or s_loss:
            print(f"step {step:6d}  loss {float(losses[-1]):.4f}  nll {nl:.4f}{qs_}", flush=True)
        else:
            print(f"step {step:6d}  nll {float(losses[-1]):.4f}", flush=True)

    if val_set is not None:
        # The FULL objective, per point: the NLL alone does not see the
        # response (see the docstring: batch 65536 worsened dm/dg while
        # held-out NLL did not move), so the stop must watch the deriv term too.
        # `stop_on`: "total" = NLL + both deriv terms; "nod2" (default) drops the
        # d2m/dg2 term; "dm" = the dm/dg term alone.  Why nod2 (2026-10-12,
        # logs/desv/shear_s4c.log, noisy templates): the held-out d2m/dg2 misfit
        # RISES (+9%) as training goes on while dm/dg improves and the NLL is flat,
        # so "total" stopped every desv shear stage at 5k-10k steps, still at the
        # full LR, where the spin-2 response swings +/-15e-3 between checks (the
        # seed scatter).  Annealed, it settles within 1e-3 in the window.  d2m/dg2
        # errors cannot move the corrected m (they cancel against R_s).
        vm, vq, vr = (jnp.asarray(x[:20000]) for x in val_set)
        vg = sample_g(jr.key(99), vm.shape[0])
        vx = lens(vm, vq, vr, vg)
        sel_m = bulk.selected(vm, cut) if cut else jnp.ones(vm.shape[0], bool)
        if cut:
            vc = jnp.asarray(val_cov[:20000])
            S_vx = bulk.sel_prob(vx, vc, cut)

        @eqx.filter_jit
        def val_terms(p):
            model, head_, head2_ = eqx.combine(p, static)
            nll_ = -model.log_prob(vx, condition=vg)
            if cut:   # the training objective per point; fixed-key draws, so checks pair
                nll_ = S_vx * nll_ - (1.0 - S_vx) * bulk.log_p_unselected(
                    model, jr.key(98), 65536, cut, t_v, c_ref, condition=sample_g(jr.key(97), 65536, g_max))
            if not deriv_weight:
                return nll_, jnp.zeros_like(nll_), jnp.zeros_like(nll_), jnp.zeros(()), jnp.zeros(4)
            layer, chart = _shear_layer(model), _chart(model)
            qq, rr = jax.vmap(dm_dg, in_axes=(None, 0, None))(layer, vm, chart)
            # 2026-12-17: the GLS heads' log-precision above their init (d0), max and 99.9th pct over the kept val
            # templates -- the measurement behind a principled cap (the free exp(net + d0) has no ceiling).
            def lp_(hd):
                if hd is None:
                    return jnp.zeros(2)
                ex = jnp.log(jnp.diagonal(hd(vm)[0], axis1=1, axis2=2)) - jnp.asarray(hd.d0)
                ex = jnp.where(sel_m[:, None], ex, -jnp.inf).max(1)
                return jnp.stack([ex.max(), jnp.nanpercentile(jnp.where(sel_m, ex, jnp.nan), 99.9)])
            sc = _scale(vm)[:, None, :]
            # held-out spin-2 response amplitude: mean d(M1/Mr)/dg1, layer / templates - 1
            de1 = lambda d: jnp.where(sel_m, (d[:, 0, 2] - vm[:, 2] / vm[:, 1] * d[:, 0, 1]) / vm[:, 1], 0.0)
            # cut templates: deriv terms 0 (identical at every check, so the paired test is unaffected)
            tq_ = (gls_q_term(head_, qq, vq, sc, vm, logdet=False) if head_ is not None
                   else jnp.mean(((qq - vq) / sc / nq) ** 2, axis=(1, 2)))
            return (nll_, jnp.where(sel_m, deriv_weight * tq_, 0.0),
                    jnp.where(sel_m, deriv_weight * (gls_r_term(head2_, rr, vr, sc, vm, logdet=False) if head2_ is not None
                                                     else jnp.mean(((rr - vr) / sc / nr) ** 2, axis=(1, 2))), 0.0),
                    jnp.sum(de1(qq)) / jnp.sum(de1(vq)) - 1, jnp.concatenate([lp_(head_), lp_(head2_)]))

        n_check = [0]

        def val_fn(p):
            nll_, tq, tr, re1, hlp = (np.asarray(x, np.float64) for x in val_terms(p))
            n_check[0] += 1
            w = lambda x: np.mean(np.clip(x, *np.percentile(x, [0.1, 99.9])))
            print(f"val terms #{n_check[0]}: nll mean {nll_.mean():.4f} median {np.median(nll_):.4f} "
                  f"wins {w(nll_):.4f} max {nll_.max():.1f} | dm/dg {tq.mean():.2f} (wins {w(tq):.2f}) | "
                  f"d2m/dg2 {tr.mean():.2f} (wins {w(tr):.2f}) | spin-2 response {float(re1) * 1e3:+.2f}e-3 | "
                  f"GLS log-precision over init, Q head max {hlp[0]:.2f} p99.9 {hlp[1]:.2f}, R head max {hlp[2]:.2f} "
                  f"p99.9 {hlp[3]:.2f}", flush=True)
            if ckpt:
                eqx.tree_serialise_leaves(f"{ckpt}_{n_check[0]:03d}.eqx", eqx.combine(p, static)[0])
            return {"total": nll_ + tq + tr, "nod2": nll_ + tq, "dm": tq}[stop_on]

    if converge:

        def chunk_fn(carry, mult, n):
            params, state, key, ema_params = carry
            return run(params, state, key, ema_params, n, mult)

        last, _ = train_loop.fit(chunk_fn, (params, state, key, ema_params),
                                 lambda c: c[3] if ema else c[0], val_fn,
                                 chunk=REPORT, check_every=check_every, report=report)
        return eqx.combine(last, static)[0]

    done = 0
    while done < steps:
        n = min(REPORT, steps - done)
        (params, state, key, ema_params), (losses, nlls) = run(
            params, state, key, ema_params, n)
        done += n
        report(done - 1, (losses, nlls))
        if val_set is not None and done % check_every == 0:
            val_fn(ema_params if ema else params)
    return eqx.combine(ema_params if ema else params, static)[0]


def val_nll(flow, data, key, n=20000, cut=None):
    """Mean -log p on the first n val rows; with `cut`, kept rows only (as bulk.py's): below the template cut
    training fits only the censored mass, so the density at a censored point is unconstrained (2026-10-29)."""
    keep = bulk.selected(np.asarray(data[0][:n]), cut) if cut else slice(None)
    m, q, r = (jnp.asarray(a[:n][keep]) for a in data)
    g = sample_g(key, m.shape[0])
    return float(-jnp.mean(flow.log_prob(lens(m, q, r, g), condition=g)))


def _shear_layer(flow):
    """The ShearResponse inside the built flow.

    The chain is [raw2standard, shear, *bulk] data -> base (or
    [raw2standard, centroid, shear, *bulk] with the centroid layer), so the
    chart is index 0 and the shear layer follows it.
    """
    for b in flow.bijection.bijection.bijections:
        if isinstance(b, ShearResponse):
            return b
    raise ValueError("no ShearResponse in this flow")


def _chart(flow):
    """The RawMomentStandardize, which `dm_dg` needs to convert dz/dg to dm/dg."""
    return flow.bijection.bijection.bijections[0]


def shear_jacobian_penalty(flow, m):
    """Per-point (n,) sum of squared Jacobian entries of the shear layer's coefficient net w.r.t.
    its own (whitened) input -- `bulk.bulk_jacobian_penalty`'s analogue for this stage.  The layer's
    coefficients are bounded, but `ShearResponse.shear` uses dQ/dx, which is not: a steep net is
    how the censored desv x4 flow's draws at Mf ~ 20-100 collapsed to ~1e-40 at g = +/-0.005
    (selection terms R_s ~ 1e25; target R11 x260 from censored kernel draws, 2026-10-13).
    Input stop-gradient-ed, so the only path is "be smooth HERE"."""
    from models.shear import _invariants
    co, chart = _shear_layer(flow).coeffs, _chart(flow)

    def one(mi):
        f, a_, b_, q, _ = _invariants(jax.lax.stop_gradient(chart.transform(mi)))
        u = co.inputs(f, a_, b_, q)
        return jnp.sum(jax.jacfwd(co.net)(jax.lax.stop_gradient(u)) ** 2)
    return jax.vmap(one)(m)


def check(flow, data, n=4000, labels=None):
    """Compare the layer's own dm/dg at g=0 with bfd's exact values.

    Diagnostic only.  The layer is a transport that matches DENSITIES, so it is
    under no obligation to reproduce any individual template's response; it is
    meaningful only to the extent that the response really is a function of m,
    which `response_scatter` measures independently.
    """
    m, q_true, r_true = (jnp.asarray(a[:n]) for a in data)
    layer, chart = _shear_layer(flow), _chart(flow)
    q, r = jax.vmap(dm_dg, in_axes=(None, 0, None))(layer, m, chart)
    s = _scale(m)[:, None, :]
    groups = [("", slice(None))]
    if labels is not None:
        groups += [(" red", labels[:n]), (" blue", ~labels[:n])]
    print("\nlayer dm/dg vs bfd truth: RMS residual / RMS truth")
    print(f"{'':15s}" + "".join(f"{n_:>10s}"
                                for n_ in ["Mf", "Mr", "M1", "M2", "Mc"]))
    for name, pred, truth in (("dm/dg", q, q_true), ("d2m/dg2", r, r_true)):
        d = np.asarray((pred - truth) / s)
        t = np.asarray(truth / s)
        for tag, sel in groups:
            frac = (np.sqrt(np.mean(d[sel] ** 2, axis=(0, 1)))
                    / np.sqrt(np.mean(t[sel] ** 2, axis=(0, 1))))
            print(f"{name + tag:15s}" + "".join(f"{v:10.2%}" for v in frac))


def _spin2_AB(m, q_true):
    """The exact spin-2 response coefficients A, B of each template, from bfd.

    At g = 0 the equivariant response of `models.shear` is

        d(M1 + i M2)/dg1 = Mr (A + B e^2),   d(M1 + i M2)/dg2 = i Mr (A - B e^2)

    with A and B real, so both follow from `dm_dg` by inversion -- no fitting.
    Together they carry the entire first-order spin-2 response.
    """
    Mr = m[:, 1]
    e = (m[:, 2] + 1j * m[:, 3]) / Mr
    d1 = (q_true[:, 0, 2] + 1j * q_true[:, 0, 3]) / Mr
    d2 = (q_true[:, 1, 2] + 1j * q_true[:, 1, 3]) / Mr
    A, Be2 = 0.5 * (d1 - 1j * d2), 0.5 * (d1 + 1j * d2)
    # Both are real by parity; if they are not, the spin decomposition is wrong.
    assert np.abs(A.imag).max() < 1e-6 * np.abs(A.real).max()
    e_sq = np.abs(e) ** 2
    # B is Be2/e^2, which blows up as e -> 0.  Carry it as the pair (B, |e|^4)
    # instead: |e|^4 is exactly the weight B enters every later average with.
    with np.errstate(invalid="ignore", divide="ignore"):
        B = np.where(e_sq > 0, (Be2 / np.where(e_sq > 0, e * e, 1.0)).real, 0.0)
    return A.real, B, e_sq**2


def _spin0_a(m, q_true):
    """The exact first-order spin-0 response coefficient of Mf, Mr and Mc.

    The spin-0 structure at first order is dX/dg = X a_X Re(e* g), i.e.
    (dX/dg1, dX/dg2) = X a_X (e1, e2), so a_X inverts out of `dm_dg` with |e|^2
    as its natural weight -- a round galaxy has no first-order spin-0 response
    at all, and nothing to say about a_X.
    """
    Mr = m[:, 1]
    e = np.stack([m[:, 2] / Mr, m[:, 3] / Mr], axis=-1)
    e_sq = (e**2).sum(-1)
    X = m[:, [0, 1, 4]]
    num = np.einsum("bi,bij->bj", e, q_true[:, :, [0, 1, 4]])
    return num / (X * e_sq[:, None]), e_sq


def _poly(x, deg):
    """All monomials in the columns of `x` up to total degree `deg`."""
    import itertools

    x = (x - x.mean(0)) / x.std(0)
    cols = [np.ones(len(x))]
    for d in range(1, deg + 1):
        for p in itertools.combinations_with_replacement(range(x.shape[1]), d):
            cols.append(np.prod(x[:, p], axis=1))
    return np.stack(cols, axis=-1)


def _wls_resid(basis, y, w):
    """Weighted least-squares residual of y on basis."""
    s = np.sqrt(w)
    beta = np.linalg.lstsq(basis * s[:, None], y * s, rcond=None)[0]
    return y - basis @ beta


def response_scatter(m, q_true, labels=None, deg=4):
    """The share of the first-order shear response that the moments do not fix.

    A transport layer makes dm/dg a deterministic function of m, so it can only
    ever carry E[dm/dg | m].  What a flexible regression of the exact response
    coefficients on the flux-blind invariants CANNOT explain is Var[Q|m] -- the
    piece no deterministic layer can represent, and the floor on the resulting
    multiplicative bias (see the module docstring: the bias is ~Var[Q|m]/E[Q|m]^2
    and does not shrink with g).  Running it with and without the concentration
    k = Mc Mf/Mr^2 is what says whether modelling Mc is enough for a population,
    and it is a property of the population alone -- no trained flow involved.
    """
    A, B, w4 = _spin2_AB(m, q_true)
    a0, e_sq = _spin0_a(m, q_true)
    Mf, Mr, Mc = m[:, 0], m[:, 1], m[:, 4]
    r, k, q = Mr / Mf, Mc * Mf / (Mr * Mr), e_sq
    ones = np.ones(len(m))

    # (label, [(coefficient, its weight in the response), ...])
    parts = [("spin-2 (A, B)", [(A, ones), (B, w4)])]
    parts += [(f"spin-0 {n}", [(a0[:, i], e_sq)])
              for i, n in enumerate(["Mf", "Mr", "Mc"])]

    def frac(resid, terms, sel=slice(None)):
        num = sum(np.mean((d**2 * wt)[sel]) for d, (_, wt) in zip(resid, terms))
        den = sum(np.mean((c**2 * wt)[sel]) for c, wt in terms)
        return np.sqrt(num / den)

    bases = {name: _poly(np.stack(cols, axis=-1), deg)
             for name, cols in (("no Mc", (r, q)), ("with Mc", (r, k, q)))}
    print("\nfirst-order response scatter at fixed moments: "
          f"RMS unexplained / RMS response, {len(m)} templates")
    print("invariants regressed on: Mr/Mf, |e|^2 (no Mc) and + Mc Mf/Mr^2")
    header = f"{'component':18s}{'no Mc':>10s}{'with Mc':>10s}"
    if labels is not None:
        header += f"{'  red':>10s}{'  blue':>10s}   (with Mc)"
    print(header)
    for name, terms in parts:
        resid = {b: [_wls_resid(bases[b], c, wt) for c, wt in terms]
                 for b in bases}
        row = (f"{name:18s}{frac(resid['no Mc'], terms):10.2%}"
               f"{frac(resid['with Mc'], terms):10.2%}")
        if labels is not None:
            row += (f"{frac(resid['with Mc'], terms, labels):10.2%}"
                    f"{frac(resid['with Mc'], terms, ~labels):10.2%}")
        print(row)


def derivs_plot(flow, log10mf, mrmf, mcmr, m_range, n, out):
    """P and its shear derivatives over the (M1/Mr, M2/Mr) plane at fixed Mf, Mr/Mf."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Mf = 10.0**log10mf
    Mr = mrmf * Mf
    Mc = mcmr * Mr
    ax1 = np.linspace(-m_range, m_range, n)
    E1, E2 = np.meshgrid(ax1, ax1, indexing="ij")
    x = jnp.asarray(np.stack([np.full(E1.size, Mf), np.full(E1.size, Mr),
                              Mr * E1.ravel(), Mr * E2.ravel(),
                              np.full(E1.size, Mc)], axis=-1))

    def prob(row, g1, g2):
        return jnp.exp(flow.log_prob(row, condition=jnp.array([g1, g2])))

    ax = (0, None, None)
    g0 = (0.0, 0.0)
    P = np.asarray(jax.vmap(prob, ax)(x, *g0))
    d1 = np.asarray(jax.vmap(jax.grad(prob, 1), ax)(x, *g0))
    d2 = np.asarray(jax.vmap(jax.grad(prob, 2), ax)(x, *g0))
    H = jax.vmap(jax.hessian(prob, argnums=(1, 2)), ax)(x, *g0)
    h11, h12, h22 = (np.asarray(H[0][0]), np.asarray(H[0][1]), np.asarray(H[1][1]))

    # rows index M2/Mr (y), columns M1/Mr (x), to match the imshow extent
    plane = lambda a: a.reshape(n, n).T
    dmax = 0.5 * max(np.abs(d1).max(), np.abs(d2).max())
    hmax = 0.5 * max(np.abs(h11).max(), np.abs(h22).max())

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    panels = [
        (axes[0, 0], P, "Blues", None, r"$P$"),
        (axes[0, 1], d1, "RdBu", dmax, r"$\frac{\partial P}{\partial g_1}$"),
        (axes[0, 2], d2, "RdBu", dmax, r"$\frac{\partial P}{\partial g_2}$"),
        (axes[1, 0], h11, "RdBu", hmax, r"$\frac{\partial^2 P}{\partial g_1^2}$"),
        (axes[1, 1], h22, "RdBu", hmax, r"$\frac{\partial^2 P}{\partial g_2^2}$"),
        (axes[1, 2], h12, "RdBu", 0.5 * np.abs(h12).max(),
         r"$\frac{\partial^2 P}{\partial g_1 \partial g_2}$"),
    ]
    kw = dict(aspect="auto", origin="lower", interpolation="none",
              extent=(-m_range, m_range, -m_range, m_range))
    for a, field, cmap, absmax, label in panels:
        k = dict(kw, cmap=cmap)
        if absmax is not None:
            k.update(vmin=-absmax, vmax=absmax)
        im = a.imshow(plane(field), **k)
        a.set_xlabel(r"$M_1/M_r$", fontsize=20)
        a.set_ylabel(r"$M_2/M_r$", fontsize=20)
        a.axvline(0.0, color="grey", lw=1)
        a.axhline(0.0, color="grey", lw=1)
        plt.colorbar(im, ax=a).set_label(label=label, size=20)
    fig.suptitle(rf"$\log_{{10}}M_f = {log10mf:.3g}$ ($M_f = {Mf:.0f}$), "
                 rf"$M_r/M_f = {mrmf:.3g}$, $M_c/M_r = {mcmr:.3g}$, "
                 rf"$g = (0, 0)$", fontsize=22)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


def _flux_sas(s):
    """Parse "mu,sig,a,b" for `--flux-sas`; see `models.bijections.sas`."""
    v = tuple(float(x) for x in s.split(","))
    if len(v) != 4:
        raise argparse.ArgumentTypeError("--flux-sas needs mu,sig,a,b")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "check", "derivs", "scatter"])
    p.add_argument("--data", default="../bfd_cnf_imsims/data/moments.fits")
    p.add_argument("--flow", default="flows/shear.eqx")
    p.add_argument("--resume", default=None, metavar="SHEAR.eqx",
                   help="train: start from a trained shear chain (after the --init graft, so the bulk is the same) "
                        "instead of a fresh shear layer; pair with a small --lr and fixed --steps to anneal it")
    p.add_argument("--init", default="flows/bulk.eqx",
                   help="bulk checkpoint to warm-start from (train only)")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--converge", action=argparse.BooleanOptionalAction, default=True,
                   help="train until the held-out objective (NLL + deriv term) stops "
                        "improving (train_loop.fit); --steps is ignored")
    p.add_argument("--check-every", type=int, default=5000,
                   help="--converge: steps between held-out checks")
    p.add_argument("--stop-on", choices=["total", "nod2", "dm"], default="nod2",
                   help="--converge: held-out objective the stop test watches -- NLL + dm/dg + d2m/dg2 "
                        "terms (total), NLL + dm/dg (nod2), or the dm/dg term alone (dm)")
    p.add_argument("--ckpt", default=None, metavar="PREFIX",
                   help="save PREFIX_<check>.eqx at every held-out check; without --converge the "
                        "held-out terms are still logged every --check-every steps")
    p.add_argument("--g-max", type=float, default=G_MAX,
                   help="training shear disc radius. The spin-0 response is "
                        "odd in e, so it averages out of the population density "
                        "at O(g) and only shows up at O(g^2); the spin-2 "
                        "response is coherent and shows at O(g). Raising this "
                        "grows the spin-0 signal as g^2 against the spin-2 g, "
                        "which is the test of whether that is why NLL-only "
                        "training recovers spin-2 and not spin-0.")
    p.add_argument("--batch", type=int, default=16384,
                   help="templates per step (antithetic: batch//2 templates, "
                        "each at +g and -g). With the response supervision off "
                        "the g signal is a small part of a noisy NLL, and that "
                        "is a VARIANCE floor -- 4x the steps moves nothing, so "
                        "this is the knob that matters.")
    p.add_argument("--lr", type=float, default=6e-3,
                   help="shear-stage learning rate. It has never been tuned "
                        "UPWARD, and it moved the old noiseless metric 5x -- "
                        "more than every architectural axis combined.")
    p.add_argument("--noise-g-ibp", action="store_true",
                   help="(2026-11-09 night) the Q regression's noise-G part by integration by parts (no bulk score): "
                        "regress on raw dm_dg and add -div h (ibp_cross_div); the NLL's lensing keeps the score term")
    p.add_argument("--twin-data", default=None, metavar="TWIN.fits",
                   help="DIAGNOSTIC (2026-11-09 night): the same galaxies with the template noise field scaled by c (bdg2nw "
                        "for bdg2w); the target becomes the noise-free oracle (D_twin - c D)/(1 - c) per template (same for "
                        "d2m_dg2), with no score.  Needs --noise-g none.  c from the two catalogs' C_ff medians.")
    p.add_argument("--noise-g", default=None, metavar="G.npz",
                   help="add G grad log p_t to every template's dm_dg target "
                        "(noise_g_term; G from dev/noise_G.py) -- for noisy templates")
    p.add_argument("--noise-g2", default=None, metavar="G2.npz",
                   help="add G2 grad log p_t to every template's d2m_dg2 target (noise_g2_term; G2 from "
                        "dev/noise_G2.py): the second-order template-noise term -- for noisy templates")
    p.add_argument("--jac-weight", type=float, default=5.0,
                   help="with --template-cut: censored templates' share of a coefficient-net Jacobian "
                        "penalty, on the flow's own draws below the cut (use bulk's --jac-weight)")
    p.add_argument("--deriv-weight", type=float, default=1e4,
                   help="weight on regressing the layer's own dm/dg, d2m/dg2 "
                        "onto bfd's exact per-template derivative (never "
                        "itself fit to anything); 0 = off, pure NLL. Not a "
                        "value to search: NLL alone provably cannot identify "
                        "the spin-0 (flux/size/concentration) response at any "
                        "batch/steps/g_max (dev/spin0_selfconsistent_levers.py, "
                        "logs/spin0_levers.log, logs/batch_probe_fixed/) "
                        "because it is O(g^2) against spin-2's O(g) on an "
                        "isotropic population; 1e4 is what makes the term "
                        "comparable to the ~35 nat NLL and recovers alpha = "
                        "1.00 in that self-consistency control.")
    p.add_argument("--ema", type=float, default=0.9995,
                   help="EMA decay of the trained params (0 = return the last "
                        "iterate); e.g. 0.9995 averages over the last ~2k "
                        "steps. Same rationale as bulk.py's --ema -- see "
                        "[[health-gate-every-stage-and-track-jobs]].")
    p.add_argument("--q-loss", type=float, default=0.0,
                   help="weight of the integration-by-parts squared error on the model's own Q (qs_path_loss)")
    p.add_argument("--s-loss", type=float, default=0.0,
                   help="same for S = R + QQ^T, using d2m_dg2 (no second-order template-noise correction yet)")
    p.add_argument("--score-weight", type=float, default=0.0,
                   help="weight on a SCORE-WEIGHTED first-order response term, "
                        "mean((grad log p_bulk)_i (dm/dg - truth)_i)^2 per "
                        "moment i, each normalised by <(score_i Q_i)^2>. The "
                        "per-moment deriv loss is unweighted and fractional, so "
                        "it charges nothing for the ~1%% of templates -- low "
                        "flux, high Mr/Mf -- where the bulk score is large; "
                        "those templates carry 65-84%% of the squared response "
                        "error and the whole flux gradient in m1. Added to "
                        "`--deriv-weight`'s term, not a replacement.")
    p.add_argument("--deriv-gls", action=argparse.BooleanOptionalAction, default=True,
                   help="Q part of the deriv term as the Gaussian likelihood of D | m with a learned, smooth conditional "
                        "covariance (DerivCov, e-frame, training-only): generalised least squares for E[D | m] in place "
                        "of the per-partial RMS normalisation (FINAL_VALIDATION_RESULTS 5.17)")
    p.add_argument("--deriv-gls2", action=argparse.BooleanOptionalAction, default=True,
                   help="R part of the deriv term likewise: Gaussian likelihood of d2m_dg2 | m with its own learned "
                        "covariance (order-2 DerivCov, 14 e-frame components); unbinned (RESULTS 5.21, 2026-11-02)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--template-cut", type=float, nargs=2, default=[1200.0, 1.5], metavar=("MF", "MRMF"),
                   help="censor templates with measured Mf < MF or Mr/Mf < MRMF (bulk.log_p_unselected); "
                        "MUST match bulk's")
    p.add_argument("--cut-samples", type=int, default=4096,
                   help="model draws per step for --template-cut's log P(unselected | g)")
    p.add_argument("--flux-sas", type=_flux_sas, default=None,
                   help="fitted sinh-arcsinh warp of the flux axis as \"mu,sig,a,b\"; omit for the plain log10 this chart has always used. Gaussianises log10 Mf (skew 1.78 -> 0 on bulgedisc_v2). MUST match across bulk/shear/centroid/bias or the charts disagree.")
    p.add_argument("--log10mf", type=float, default=3.6)
    p.add_argument("--mrmf", type=float, default=3.3)
    p.add_argument("--mcmr", type=float, default=None,
                   help="Mc/Mr slice (default: the catalog median at this Mr/Mf). "
                        "Mc is nearly determined by the other moments, so an "
                        "off-locus slice lands where the population has no "
                        "support and P collapses to zero.")
    p.add_argument("--m-range", type=float, default=0.25)
    p.add_argument("--n", type=int, default=101)
    p.add_argument("--out", default="plots/shear_derivs.png")
    bulk.add_net_args(p)
    a = p.parse_args()
    # 2026-11-06: the settled recipe is the default (FINAL_VALIDATION_RESULTS.md 5.21); "--template-cut 0 0" turns the cut off.
    a.template_cut = a.template_cut if a.template_cut and any(a.template_cut) else None
    if a.mode == "train" and a.noise_g is None:
        p.error("--noise-g G.npz is required to train (the template-noise shear term); 'none' for noiseless templates")
    a.noise_g = None if a.noise_g == "none" else a.noise_g
    if a.mode == "train" and a.net_shear_split is None and "shear_split" not in bulk.net_kw(a.init):
        a.net_shear_split = 1   # settled: R-only coefficients from their own net (--shear-split 0: the joint net)

    data = load(a.data)
    if a.twin_data:   # diagnostic: the noise-free oracle target from a twin catalog (see --twin-data)
        assert a.noise_g is None and a.noise_g2 is None, "--twin-data replaces the noise-G terms: pass --noise-g none"
        tw, tt = fitsio.read(a.data, columns=["moments", "cov"]), fitsio.read(a.twin_data, columns=["moments", "cov", "dm_dg", "d2m_dg2"])
        ok_ = bulk.physical(np.asarray(tw["moments"], np.float64))
        c_tw = float(np.sqrt(np.median(tt["cov"].reshape(len(tt), -1)[:, 0]) / np.median(tw["cov"].reshape(len(tw), -1)[:, 0])))
        assert np.corrcoef(tw["moments"][ok_, 0], tt["moments"][ok_, 0])[0, 1] > 0.9999, "twin rows are not the same galaxies"
        f64 = lambda x: np.asarray(x, np.float64)[ok_]
        data = (data[0], (f64(tt["dm_dg"]) - c_tw * data[1]) / (1 - c_tw), (f64(tt["d2m_dg2"]) - c_tw * data[2]) / (1 - c_tw))
        print(f"--twin-data {a.twin_data}: oracle targets (D_twin - c D)/(1 - c), c = {c_tw:.4f}", flush=True)
    cov_all = bulk.load_cov(a.data) if a.template_cut else None   # rows aligned with `load`
    if a.mode == "scatter":
        # A property of the population, not of any trained flow -- no checkpoint.
        response_scatter(data[0], data[1], load_labels(a.data))
        return

    n_train = int(0.9 * len(data[0]))
    train_set = tuple(x[:n_train] for x in data)
    val_set = tuple(x[n_train:] for x in data)
    labels = load_labels(a.data)
    val_labels = None if labels is None else labels[n_train:]

    net = bulk.merged_net_kw(a, a.init if a.mode == "train" else a.flow)
    flow = bulk.build_flow(jr.key(a.seed), train_set[0], shear=True,
                           flux_sas=a.flux_sas, **net)

    if a.mode == "train":
        # Warm start the bulk from phase 1: it already knows p(m) at g=0, so the
        # optimiser only has to find the g dependence.
        if a.init:
            bulk_only = eqx.tree_deserialise_leaves(
                a.init, bulk.build_flow(jr.key(a.seed), train_set[0],
                                        flux_sas=a.flux_sas, **bulk.net_kw(a.init)))
            # `flow` is [raw2standard, shear, *bulk]; `bulk_only` is
            # [raw2standard, *bulk].  Graft every non-shear slot, in order.
            keep = [i for i, b in enumerate(flow.bijection.bijection.bijections)
                    if not isinstance(b, ShearResponse)]
            flow = eqx.tree_at(
                lambda f: [f.bijection.bijection.bijections[i] for i in keep],
                flow, list(bulk_only.bijection.bijection.bijections))
            # The graft replaced the CHART too, and `bulk.train` moved its
            # mean/std -- so the shear layer's frozen copies now describe a
            # chart that is not there.  See `bulk.sync_chart_constants`.  Passing
            # `train_set[0]` also resyncs `coeffs.u_mean/.u_white`, the coefficient
            # net's whitening stats -- stale by the same mechanism, unfixed until
            # now (see the docstring).
            flow = bulk.sync_chart_constants(flow, m_train=train_set[0])
            print(f"warm started bulk from {a.init}")
        if a.resume:   # continue a trained shear chain (same flags; pair with a small --lr, fixed --steps)
            flow = eqx.tree_deserialise_leaves(a.resume, flow)
            print(f"resumed the whole chain from {a.resume}")
        # After the graft, so it is THIS chain's bulk.  Frozen during training,
        # so once is enough.
        score = bulk_score(flow, jnp.asarray(train_set[0])) if a.score_weight \
            else None
        ibp = None
        if a.noise_g or a.noise_g2:
            t = fitsio.read(a.data, columns=["moments", "cov"])
            cff = t["cov"][bulk.physical(np.asarray(t["moments"], np.float64)), 0]
            if a.noise_g_ibp:   # the regression's noise-G part by integration by parts; the NLL keeps the score term
                assert a.noise_g, "--noise-g-ibp needs --noise-g G.npz"
                ibp = (jnp.asarray(np.load(a.noise_g)["G"], jnp.float32), jnp.asarray(cff[:n_train], jnp.float32),
                       jnp.asarray(train_set[1], jnp.float32))
                print("--noise-g-ibp: Q regression on raw dm_dg + the score-free divergence term", flush=True)
            sets = []
            for s_, c_ in ((train_set, cff[:n_train]), (val_set, cff[n_train:])):
                sc_ = bulk_score(flow, jnp.asarray(s_[0]))
                # Only where the deriv regression looks (train masks it to bulk.selected).  Below the
                # cut, near Mf -> 0, the score is huge: the term reached 18x rms dm_dg on m10r, its
                # masked residual overflowed and jnp.where's gradient NaN'd the shear stage (2026-10-23).
                keep_ = bulk.selected(s_[0], a.template_cut)[:, None, None] if a.template_cut else True
                d_ = np.where(keep_, noise_g_term(sc_, c_, a.noise_g), 0.0) if a.noise_g else 0.0
                d2_ = np.where(keep_, noise_g2_term(sc_, c_, a.noise_g2), 0.0) if a.noise_g2 else 0.0
                sets.append((s_[0], s_[1] + d_, s_[2] + d2_))
            if a.noise_g:
                print(f"--noise-G {a.noise_g}: rms term / rms dm_dg, g1 (f r 1 2 c) "
                      f"{np.round(d_[:, 0].std(0) / s_[1][:, 0].std(0), 4)}")
            if a.noise_g2:
                print(f"--noise-G2 {a.noise_g2}: rms term / rms d2m_dg2, g1g1 (f r 1 2 c) "
                      f"{np.round(d2_[:, 0].std(0) / s_[2][:, 0].std(0), 4)}")
            train_set, val_set = sets
        flow = train(flow, train_set, jr.key(a.seed + 1), steps=a.steps,
                     batch=a.batch, lr=a.lr, g_max=a.g_max,
                     deriv_weight=a.deriv_weight, score=score,
                     score_weight=a.score_weight, ema=a.ema,
                     val_set=val_set if a.converge or a.ckpt else None, check_every=a.check_every,
                     converge=a.converge, stop_on=a.stop_on, ckpt=a.ckpt,
                     cut=a.template_cut, cut_samples=a.cut_samples,
                     cov=cov_all[:n_train] if a.template_cut else None,
                     val_cov=cov_all[n_train:] if a.template_cut else None,
                     jac_weight=a.jac_weight, q_loss=a.q_loss, s_loss=a.s_loss, deriv_gls=a.deriv_gls,
                     deriv_gls2=a.deriv_gls2, ibp=ibp)
        print(f"val nll {val_nll(flow, val_set, jr.key(99), cut=a.template_cut):.4f}"
              + (" (kept rows)" if a.template_cut else ""))
        eqx.tree_serialise_leaves(a.flow, flow)
        bulk.save_net_kw(a.flow, net)
        print(f"wrote {a.flow}" + (f" (net sizes {net})" if net else ""))
        check(flow, val_set, labels=val_labels)
        return

    flow = eqx.tree_deserialise_leaves(a.flow, flow)
    if a.mode == "check":
        print(f"val nll {val_nll(flow, val_set, jr.key(99), cut=a.template_cut):.4f}"
              + (" (kept rows)" if a.template_cut else ""))
        check(flow, val_set, labels=val_labels)
    else:
        mcmr = a.mcmr
        if mcmr is None:
            M = data[0]
            near = np.abs(M[:, 1] / M[:, 0] - a.mrmf) < 0.05
            mcmr = float(np.median((M[:, 4] / M[:, 1])[near]))
            print(f"Mc/Mr slice from the catalog at Mr/Mf={a.mrmf}: {mcmr:.4f} "
                  f"({near.sum()} galaxies)")
        derivs_plot(flow, a.log10mf, a.mrmf, mcmr, a.m_range, a.n, a.out)


if __name__ == "__main__":
    main()
