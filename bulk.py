"""
bulk.py
=======
Phase 1: learn p(m) for the imsims Gaussian-galaxy population, using only the
*bulk* (unconditional) layers of the bfd_cnf flow.  m is the five even moments
[Mf, Mr, M1, M2, Mc].

The end goal is P(m | g, Sigma_X) of Bernstein et al. 2016 (MNRAS 459, 4467),
where m = [Mf, Mr, M1, M2] are the four even moments, g the shear and Sigma_X the
covariance of the odd/centroid moments the prior is marginalised over.  That flow
is built as

    base -> bulk -> shear(g) -> Sigma_X -> data

(`models.bijections.new_masked_autoregressive_flow`).  Here we build only the
first arrow and its data-space coordinate change, i.e. the same stack with the
two conditional layers removed:

    RawMomentStandardize  o  N x [EquivariantAutoregressiveLayer, Permute]

so the conditional layers can be slotted in later without retraining the bulk
from scratch.  Sigma_X is homoscedastic in the phase-1 sims (a pure noise
covariance under a fixed PSF and noise level), so conditioning on it would be
learning a constant -- which is exactly why it is left out for now.

Usage:
    python bulk.py train  --data ../bfd_cnf_imsims/data/moments.fits
    python bulk.py corner --data ../bfd_cnf_imsims/data/moments.fits
"""

from __future__ import annotations

import argparse
import json
import os

import equinox as eqx
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

import train_loop

# XLA picks matmul precision PER PROCESS, and on this flow that is worth ~1
# nat in the log-densities ([[tf32-breaks-paired-runs]]; `bias.py` has forced
# this since f1f3c92).  Training left unpinned is worse than imprecise, it is
# not comparable: two processes at the SAME seed landed at even log-dets of
# 0.019 and 1.430 -- different basins, not scatter -- which silently voided a
# paired experiment on 2026-08-20.  Costs ~7%.
jax.config.update("jax_default_matmul_precision", "highest")

from flowjax.bijections import Chain, Invert, Permute
from flowjax.distributions import MultivariateNormal, Transformed
from paramax import non_trainable

from models.bijections import (CentroidShearAdapter, EquivariantAutoregressiveLayer,
                               RawMomentStandardize, SigmaXBlockLayer,
                               concentration_phi, conc_slot, in_support, spin2_bound, E_MAX)
from models.centroid import CentroidMarginalize  # noqa: F401 -- kept importable, see build_flow
from models.shear import ShearResponse

# All six permutations of the three spin-0 slots.  These are the orderings each
# autoregressive layer should SEE -- see `_spin0_increments` for why that is not
# the same as the permutation inserted between layers.
_SPIN0_PERMS = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]]


def _spin0_increments(n_layers):
    """Permutations to insert BETWEEN layers so the cumulative ordering walks
    `_SPIN0_PERMS`.

    `Permute` sits after each autoregressive layer, so the orderings COMPOSE:
    what layer i sees is perm_0 . perm_1 . ... . perm_{i-1}, not perm_i.
    Inserting `_SPIN0_PERMS[i]` directly -- which this did -- therefore does not
    cycle the orderings at all.  Measured over the 8 layers it gave

        z0 (log10 Mf) the autoregressive head in 4 of 8 layers, against 2 each
        for z1 and z2, and presented only 4 of the 6 orderings,

    so the flux coordinate spent half the stack modelled unconditionally and
    some pairwise dependences were only ever seen in one direction -- both of
    which the design comment says must not happen.  The first inserted
    permutation was also the identity, so layers 0 and 1 saw the same ordering.

    `Permute` maps y[k] = x[perm[k]], so to go from ordering `cur` to `nxt` the
    increment is `cur^-1 . nxt`.
    """
    out = []
    for i in range(n_layers):
        cur, nxt = _SPIN0_PERMS[i % 6], _SPIN0_PERMS[(i + 1) % 6]
        pos = {v: k for k, v in enumerate(cur)}
        out.append([pos[v] for v in nxt])
    return out

LAYERS = 8
NN_WIDTH = 64
NN_DEPTH = 2
REPORT = 500  # training print cadence, reused as train()'s scan chunk size

# The flow works in t = [log10(Mf), logit(Mr/Mf / r*), logit(Mc/Mr / rc*),
# M1/Mr, M2/Mr] (RawMomentStandardize), standardised by the training set's own
# mean/std -- spin-0 first, spin-2 last.  Label the corner plot in it.
#
# Slots 1 and 2 are the BARE RATIOS.  They were logits once, and these labels
# went on saying so after `_forward_transform` dropped them -- so a reader
# comparing a plotted 3.15 against a catalog's Mr/Mf of 3.15 was told the axis
# was a logit.  Read `RawMomentStandardize._forward_transform`, not this
# comment, if they ever disagree again: that function IS the chart.
COORD_LABELS = [r"$\log_{10}M_f$", r"$M_r / M_f$",
                r"$M_c/M_r - \Phi(M_r/M_f)/(M_r/M_f)$",
                r"$M_1 / M_r$", r"$M_2 / M_r$"]
LABEL_FONTSIZE, TICK_LABELSIZE = 34, 24
# Mr/Mf ceiling: a point source, i.e. the PSF itself.  Anything at or above it is
# unresolved and carries no shape information -- the old repo drew it as the
# "stellar locus", and it is the same number here (same weight function).  It is
# now a hard boundary of the flow's chart, so it is defined next to the chart.
# Mc/Mr ceiling, the identical point-source argument one moment order up --
# see models.bijections.POINT_SOURCE_MC.
from models.bijections import POINT_SOURCE, POINT_SOURCE_MC, check_point_source  # noqa: E402,F401
from models.bijections import _W0, _bounded_log_scale  # noqa: E402
from models.shear import _Q_LOC, _Q_SCALE  # noqa: E402

# The target selection the real analysis applies, recorded here (not in
# bias.py, which shear.py cannot import without a cycle) so it is not
# re-invented per script.  A size window in Mr/Mf and a flux window in Mf, as
# on sky.  These are NOT yet wired into `bias.main` -- eq. (40)/(46)'s
# selection terms are owed before a cut may be applied to a bias measurement
# -- but they are what `dev/check_dmdg_components.py` restricts its
# comparison to, since the response outside the window is never used.
#
# Measured on bulgedisc: the size window keeps 76.4% (4.9% below 2.2, 18.7%
# above 3.5) and the flux window 94.9% standalone but only 3.1% more inside the
# size window -- the two are largely redundant, because the faint galaxies are
# mostly the small-Mr/Mf ones already cut (median Mf 2548 below Mr/Mf = 2.2
# against 5202 above).  Both together keep 74.1%.
SIZE_WINDOW = (2.2, 3.5)          # Mr/Mf
FLUX_WINDOW = (2500.0, 50000.0)   # Mf


def physical(m):
    """Rows with J = (Mr^2 - M1^2 - M2^2)/4 > 0.  J <= 0 (|e| >= 1) is clearly
    unphysical -- only template noise on faint galaxies makes it -- and the chart
    clips it at E_MAX, blowing up any loss evaluated there (user OK to cut, 2026-10-05)."""
    return (m[:, 1] > 0) & (m[:, 1] ** 2 > m[:, 2] ** 2 + m[:, 3] ** 2)


def selected(m, cut):
    """Hard template selection on MEASURED moments, `cut` = (Mf_min, Mr/Mf_min): Mf >= Mf_min and
    Mr >= (Mr/Mf_min) Mf, both linear in the moments (Fourier moments: low Mr/Mf = LARGE).  The
    faint, large, low-Mr templates below it made the chart's ratio coordinates explode and kept
    every stage wandering (2026-10-13).  Used where the selection is on a conditioning variable
    (centroid stage, shear deriv regression); the likelihoods use the soft `sel_prob`."""
    return (m[..., 0] >= cut[0]) & (m[..., 1] >= cut[1] * m[..., 0])


def sel_prob(m, cov, cut):
    """Soft template selection S(m; C) = Phi((Mf - Mf_min)/s_f) Phi((Mr - k Mf)/s_u), k = Mr/Mf_min,
    s_f^2 = C_ff, s_u^2 = Var(Mr - k Mf) from the template's OWN measured covariance (`cov` packed,
    bfd order: [0]=ff, [1]=fr, [5]=rr).  A randomised selection that depends only on observed
    (m, C), so `log_p_unselected`'s censored likelihood is exact for it; its width is the template
    noise, so it is the same cut as `selected`, smeared by what the template could have measured."""
    return _sel_widths(m, *sel_widths(cov, cut[1]), cut)


def sel_widths(cov, k):
    """(s_f, s_u) of `sel_prob`: the only two numbers of a template's covariance the selection sees."""
    return (jnp.sqrt(cov[..., 0]), jnp.sqrt(cov[..., 5] + k * k * cov[..., 0] - 2.0 * k * cov[..., 1]))


def _sel_widths(m, sf, su, cut):
    k = cut[1]
    return (jax.scipy.stats.norm.cdf((m[..., 0] - cut[0]) / sf)
            * jax.scipy.stats.norm.cdf((m[..., 1] - k * m[..., 0]) / su))


T_GRID = np.linspace(0.5, 1.5, 41)
# 2026-10-22: per-template PSFs (m10v) make s_u / s_f vary (0.80-1.44), so P(unselected | C_i) is a
# function of (s_f, s_u) / reference: a 2D table, same 0.025 step in s_f, 0.04 in s_u.
TF_GRID = np.linspace(0.5, 1.6, 45)
TU_GRID = np.linspace(0.5, 2.1, 41)


def noise_scale(cov):
    """(t, C_ref): every template covariance is ONE matrix times its noise level squared,
    C_i = t_i^2 C_ref (exact to 1e-6 on bdg2d; t 0.56-1.41), so P(unselected | C_i) is a function
    of t_i alone -- `log_p_unselected` tabulates it on T_GRID."""
    cov = np.asarray(cov, np.float64)
    ref = np.median(cov[:, 0])
    t = np.sqrt(cov[:, 0] / ref)
    c_ref = np.median(cov / (t * t)[:, None], axis=0)
    if np.allclose(cov, (t * t)[:, None] * c_ref, rtol=1e-4, atol=1e-6 * np.abs(c_ref).max()):
        assert t.min() >= T_GRID[0] and t.max() <= T_GRID[-1], f"noise scale {t.min():.3f}-{t.max():.3f} outside T_GRID"
        return t, c_ref
    # Shapes differ (per-template PSF): t = (s_f, s_u) / those of C_ref = the median covariance, (n, 2).
    # `cut` is not known here; k = 1.5 is every --template-cut in use -- asserted in log_p_unselected.
    c_ref = np.median(cov, axis=0)
    w, w0 = np.stack(sel_widths(cov, 1.5), 1), np.array(sel_widths(c_ref, 1.5))
    t = w / w0
    for j, (g, nm) in enumerate(((TF_GRID, "s_f"), (TU_GRID, "s_u"))):
        assert t[:, j].min() >= g[0] and t[:, j].max() <= g[-1], f"{nm} scale {t[:, j].min():.3f}-{t[:, j].max():.3f} outside its grid"
    return t, c_ref


def log_p_unselected(model, key, n, cut, t, c_ref, condition=None, box=None):
    """Per template, log(1 - E_model[S(x; t_i^2 C_ref)]) = log P(template i not selected | C_i),
    from `n` model draws: tabulated on T_GRID (a (41, n) matrix; a (B, n) one at B = 16384 sent ptxas
    past 150 s) and linearly interpolated at each `t` (B,) -> (B,).  `noise_scale` gives (t, c_ref).

    The censored likelihood: template i contributes S_i log p(m_i) + (1 - S_i) log P(unselected | C_i),
    the expectation over the randomised selection `sel_prob`.  That pins the flow's mass outside the
    selection (a truncated likelihood would leave it free), so the flow stays the full-population
    density and nothing downstream renormalises.

    Pathwise gradient through the draws x = T(z): only draws within a few s of a cut edge carry any
    (S' ~ 0 elsewhere).  The score-function version (d log p at stop-gradient draws) instead pushed
    log p UP at the flow's own draws anywhere in the unselected region -- which includes the
    Mr/Mf < 1.5 strip out to unbounded Mf -- and the bright tail fed on itself until it overflowed
    (Mf draws 4e7 -> 1e33 -> NaN, 5k-24k steps, logs/desv/censor_diag*.log).  Draws that are
    non-finite or whose spin-0 (Mf, Mr, Mc) leaves `box` (`tail_monotone_penalty`'s guard) are
    swapped for a good draw BEFORE the differentiated pass and dropped from the mean.
    dx/dtheta by the implicit-function theorem on the ANALYTIC inverse (the one log_prob uses):
    r = T^-1_theta(x) - z = 0 at the stop-gradient draw, so dx/dtheta = -J^-1 dr/dtheta with
    J = dT^-1/dx held fixed.  Differentiating the sampling direction itself unrolled the spin-2
    bisection into one kernel ptxas spent >10 min and 28 GB on (2026-10-13).
    `condition`: (n, c) per-draw conditions."""
    z = model.base_dist.sample(key, (n,))
    if condition is None:
        fwd, inv = model.bijection.transform, model.bijection.inverse
        cond = jnp.zeros((n, 0))
    else:
        fwd, inv, cond = model.bijection.transform, model.bijection.inverse, condition
    call = lambda f, a, c: f(a) if condition is None else f(a, c)
    x0 = jax.lax.stop_gradient(jax.vmap(lambda a, c: call(fwd, a, c))(z, cond))
    ok = jnp.all(jnp.isfinite(x0), -1)
    if box is not None:
        s0 = x0[:, jnp.array([0, 1, 4])]
        ok = ok & jnp.all((s0 > box[0]) & (s0 < box[1]), -1)
    # A draw whose J is singular/non-finite gives a NaN solve, and ONE NaN draw poisons the tabulated
    # P for every template (all 20000 val points non-finite at 65536 draws): screen the solve too.
    J = jax.lax.stop_gradient(jax.vmap(jax.jacrev(lambda a, c: call(inv, a, c)))(x0, cond))
    r0 = jax.lax.stop_gradient(jax.vmap(lambda a, c: call(inv, a, c))(x0, cond) - z)
    ok = ok & jnp.all(jnp.isfinite(J), (1, 2)) & jnp.all(jnp.isfinite(jnp.linalg.solve(J, r0[..., None])[..., 0]), -1)
    k = jnp.argmax(ok)
    x0, z, J = (jnp.where(ok.reshape((-1,) + (1,) * (v.ndim - 1)), v, v[k]) for v in (x0, z, J))
    r = jax.vmap(lambda a, c: call(inv, a, c))(x0, cond) - z
    d = jnp.linalg.solve(J, r[..., None])[..., 0]
    x = x0 - (d - jax.lax.stop_gradient(d))     # value: the draw; gradient: -J^-1 dr/dtheta
    if t.ndim == 2:   # per-template (s_f, s_u) scales: (45, 41) table, bilinear in both
        assert cut[1] == 1.5, "noise_scale's 2D widths assume --template-cut k = 1.5"
        sf0, su0 = sel_widths(jnp.asarray(c_ref), cut[1])
        gf, gu = jnp.asarray(TF_GRID), jnp.asarray(TU_GRID)
        s = jax.vmap(lambda f: jax.vmap(lambda u: jnp.sum(jnp.where(ok, _sel_widths(x, f * sf0, u * su0, cut), 0.0)))(gu))(gf)
        tab = s / jnp.maximum(jnp.sum(ok), 1)
        coords = jnp.stack([(t[:, 0] - gf[0]) / (gf[1] - gf[0]), (t[:, 1] - gu[0]) / (gu[1] - gu[0])])
        p_sel = jax.scipy.ndimage.map_coordinates(tab, coords, order=1)
        return jnp.log1p(-jnp.minimum(p_sel, 1.0 - 1.0 / n))
    tg = jnp.asarray(T_GRID)
    covg = (tg * tg)[:, None] * jnp.asarray(c_ref)[None, :]
    s = jnp.where(ok[None, :], sel_prob(x[None, :, :], covg[:, None, :], cut), 0.0)   # (41, n)
    p_sel = _interp_dense(t, tg, jnp.sum(s, 1) / jnp.maximum(jnp.sum(ok), 1))
    return jnp.log1p(-jnp.minimum(p_sel, 1.0 - 1.0 / n))


def _interp_dense(x, xp, fp):
    """`jnp.interp(x, xp, fp)`, same arithmetic, but fp[i-1], fp[i] are picked by one-hot sums (one nonzero term:
    exact) instead of gathers.  The gradient w.r.t. `fp` is then a column reduction; jnp.interp's is a scatter-add of
    every x into len(xp) bins, whose atomic contention was 1.8 ms of an 11 ms bulk step (2026-10-27).  The bin search
    compares all at once instead of jnp.searchsorted's sequential loop: same index."""
    n = xp.shape[0]
    i = jnp.clip(jnp.sum(x[:, None] >= xp[None, :], 1), 1, n - 1)   # searchsorted(xp, x, side='right')
    hi, lo = jax.nn.one_hot(i, n, dtype=fp.dtype), jax.nn.one_hot(i - 1, n, dtype=fp.dtype)
    f_lo, f_hi = jnp.sum(lo * fp, 1), jnp.sum(hi * fp, 1)
    x_lo, dx = jnp.sum(lo * xp, 1), jnp.sum(hi * xp, 1) - jnp.sum(lo * xp, 1)
    f = f_lo + ((x - x_lo) / dx) * (f_hi - f_lo)
    return jnp.where(x < xp[0], fp[0], jnp.where(x > xp[-1], fp[-1], f))


def load_cov(path):
    """Packed moment covariances, rows aligned with `load_moments`."""
    t = fitsio.read(path, columns=["moments", "cov"])
    return np.asarray(t["cov"], np.float64)[physical(np.asarray(t["moments"], np.float64))]


def load_moments(path):
    """Read the five even moments [Mf, Mr, M1, M2, Mc] from an imsims catalog,
    physical rows only (`physical`)."""
    m = np.asarray(fitsio.read(path)["moments"], dtype=np.float64)
    return m[physical(m)]


def to_coords(m, flux_sas=None):
    """Raw moments -> the flow's transformed coordinates t (for plotting).

    Mirrors `RawMomentStandardize._forward_transform`, including slots 1 and
    2's logits: this is what fixes the standardisation's mean/std, so the two
    must not drift apart.
    """
    f = np.log10(m[:, 0])
    if flux_sas is not None:
        mu, sig, a, b = flux_sas
        f = np.sinh((np.arcsinh((f - mu) / sig) - a) / b)
    r = m[:, 1] / m[:, 0]
    # Slot 2 through the chart's own `conc_slot` (Mc Mf / Mr^2, or the legacy
    # Mc/Mr - Phi(r)/r under BFD_MC_CHART=phi), never reimplemented here.
    # Slots 3, 4 through the chart's own `spin2_bound`, not the bare ratio: with
    # the E_MAX ceiling they differ by ~1/E_MAX even at small |e|.
    w = np.asarray(spin2_bound(m[:, 2] / m[:, 1], m[:, 3] / m[:, 1]))
    return np.stack([f, r, np.asarray(conc_slot(m[:, 0], m[:, 1], m[:, 4])), w[0], w[1]], axis=-1)


def coeff_stats(t, mean=None, std=None):
    """(mean, W, lo, hi): whitening of the ShearResponse coefficient net's four inputs, and their
    training range (`models.shear._Coeffs.inputs`' clamp under --shear-bound).

    `t` is the chart output for the training set.  The net sees
    `[z0, z1, z2, (|e|^2 - 2)/2]` in STANDARDISED coordinates, so reproduce that
    here and return the mean and inverse Cholesky factor of its covariance.
    See `models.shear._Coeffs.__call__` for why: those inputs have condition
    number ~2600 as they stand, with z1 and z2 correlated at 0.997.

    `mean`/`std` default to `t`'s own (matching `build_flow`'s freshly
    initialised chart, whose `RawMomentStandardize.mean/std` ARE `t.mean(0)`/
    `t.std(0)` at that point).  Pass the chart's TRAINED mean/std instead to
    recompute against the distribution `_Coeffs` actually sees post-training
    -- `RawMomentStandardize.mean/std` are trainable and move substantially
    (see `sync_chart_constants`), so the whitening built here at init goes
    stale exactly the way `chart_loc`/`chart_scale`/`e_scale` do.
    """
    mean = t.mean(0) if mean is None else np.asarray(mean)
    std = t.std(0) if std is None else np.asarray(std)
    z = (t - mean) / std
    q = z[:, 3] ** 2 + z[:, 4] ** 2
    u = np.stack([z[:, 0], z[:, 1], z[:, 2], (q - _Q_LOC) / _Q_SCALE], axis=-1)
    cov = np.cov(u.T) + 1e-8 * np.eye(4)
    return u.mean(0), np.linalg.inv(np.linalg.cholesky(cov)), u.min(0), u.max(0)


def build_flow(key, m_train, layers=LAYERS, nn_width=NN_WIDTH, nn_depth=NN_DEPTH,
               shear=False, centroid=False,
               flux_sas=None, adapter=False, shear_width=128, shear_depth=3,
               sigmax_width=32, sigmax_depth=2, adapter_width=32, mono_bend=0, shear_bound=0, shear_split=0, shear_edge0=0, shear_kin=0,
               adapter_order2=0, scale_inv=0, size_offset=0, mc_size=0, spin0_tri=0, cancel=0):
    """Bulk flow standardised against `m_train`; conditioned on g and/or Sigma_X.

    The generative stack is ``base -> bulk -> shear(g) -> centroid(Sigma_X) ->
    data``, and data -> base the chain is
    ``[raw2standard, centroid?, shear, *bulk]``.

    Since 16ece5c made the chart data-adjacent the conditional layers act in
    STANDARDISED coordinates, not raw moment space as this said before.  What
    keeps their coefficients comparable to the physics -- bfd's dm/dg for
    shear, the weighted copy means for centroid -- is that the supervision
    composes the chart back in (`shear.dm_dg(layer, m, chart)`), not the
    layers' own coordinates.  Centroid comes last because it happens last -- a galaxy is lensed
    on the sky and only then measured about a centroid somebody had to guess.

    `adapter=True` requires `shear=True, centroid=True`: the data -> base
    chain becomes ``[raw2standard, SigmaXBlockLayer(g_blind=True),
    CentroidShearAdapter, shear, *bulk]`` -- the centroid layer's shear
    dependence (`_A`/`net_K`/`_sigma_eff`) moves out into the cheap adapter,
    so the (now g-blind) centroid layer can be peeled off and evaluated once
    per draw outside the g-autodiff (`bias.split_centroid`).  The adapter's
    key is `jr.fold_in(k_centroid, 1)`, which does not perturb any existing
    key split -- `adapter=False` builds are bit-identical to before this was
    added.
    """
    if adapter and not (shear and centroid):
        raise ValueError("adapter=True requires shear=True, centroid=True")
    # Loud, not silent: slot 1's chart is undefined at or above the ceiling, so
    # a training set containing such a row would produce NaNs several layers
    # away from the cause.  Noisy moments DO reach up there -- they must be fed
    # through the convolution as latent draws, never straight into `log_prob`.
    t = to_coords(m_train, flux_sas)
    raw2standard = RawMomentStandardize(mean=t.mean(0), std=t.std(0),
                                        flux_sas=flux_sas)
    _u_stats = coeff_stats(t)

    key, k_shear, k_centroid = jr.split(key, 3)
    keys = jr.split(key, layers)
    _incs = _spin0_increments(layers)
    bulk = []
    for i, k in enumerate(keys):
        # Exactly ONE layer gets the spin-2 radial bend, the last one: the tail
        # index composes multiplicatively across layers, so a stack of them
        # bounds nothing (see `Spin2CouplingLayer`).  Last rather than first
        # because it acts on coordinates already close to the standard normal
        # base, where the map it has to make is the most predictable.
        bulk.append(EquivariantAutoregressiveLayer(
            k, nn_width, nn_depth, jax.nn.silu, bend=(i == 0), mono=bool(mono_bend)))
        # Cycle through all six orderings of the three SPIN-0 coordinates, so no
        # one of them is permanently the unconditional head of the autoregression
        # and every pairwise dependence gets modelled in both directions.  The
        # spin-2 pair (3, 4) is never touched: swapping M1/M2 would rotate the
        # shape by 45 degrees and destroy the equivariance.
        bulk.append(Permute(jnp.array(_incs[i] + [3, 4])))

    # Chain.transform runs in list order and maps data -> base, so the
    # data-adjacent layer comes first; Invert flips it for sampling.
    #
    # `raw2standard` is FIRST.  It is the fixed reparametrisation that brings raw
    # moments into a shape the flow can learn -- unbounded, roughly Gaussian --
    # and it is where the chart's point-source ceilings live.  Putting it at the
    # data boundary means the chart is enforced exactly ONCE, and no map
    # downstream of it can push a point off-chart.  Under the previous ordering
    # the conditional layers acted on raw moments BEFORE the chart, so a draw
    # that `bias.log_conv_is` had passed as in-domain could still be carried
    # across a ceiling by the shear layer -- a g-DEPENDENT seam.  That is gone by
    # construction here.
    #
    # After it, generative order still reads base -> bulk -> shear(g) ->
    # centroid(Sigma_X) -> data, so centroid is generatively last and hence
    # first among the conditional layers in this data -> base list.
    #
    # The cost: the conditional layers now respond in z, not in raw moments, so
    # their coefficients are no longer directly comparable to bfd's dm/dg.  See
    # models/shear.py's header.
    #
    # With both on, the chain carries one condition vector for the pair:
    # [g1, g2, C00, C01, C11].  Shear reads the first two, centroid the last three.
    cond = 5 if (shear and centroid) else None
    shear_layer = (ShearResponse(
        k_shear, nn_width=shear_width, nn_depth=shear_depth, cond_dim=cond or 2,
        # The chart's EFFECTIVE spin-2 std, not slot 3's own.
        # `RawMomentStandardize._effective` symmetrises the pair to
        # sqrt((s3^2 + s4^2)/2) -- that is what z3 and z4 are actually
        # divided by, so anything else here makes `response`'s "physical
        # units" wrong by the ratio.  It was `t.std(0)[3]`, which is 0.67%
        # off on bulgedisc and 1.8% off on a 1000-row subsample;
        # `dev/reparam_paired.py`'s constant-coefficient check is what
        # turned it up.
        e_scale=float(np.sqrt(0.5 * (t.std(0)[3] ** 2 + t.std(0)[4] ** 2))),
        u_mean=_u_stats[0], u_white=_u_stats[1],
        u_box=_u_stats[2:] if shear_bound else None, split_qr=bool(shear_split), edge0=int(shear_edge0), kinematic=bool(shear_kin),
        chart_loc=t.mean(0)[:3], chart_scale=t.std(0)[:3])
        if shear else None)
    # SigmaXBlockLayer (models/bijections.py) replaces CentroidMarginalize here:
    # a closed-form, invertible-by-construction block on the standardised
    # z-coordinates, conditioned on the same [g1, g2, C00, C01, C11] vector
    # (it converts C00/C01/C11 -> [log_scale, e1, e2] internally, see its
    # `_unpack`). `log_scale_mean`/`e_max` are calibrated to this population's
    # own Sigma_X (see `bulk.build_flow`'s docstring / HANDOFF for the
    # measurement) -- do not copy them to a different population without
    # re-checking `cov_odd`.
    # `size_loc` anchors net_size's multiplicative kappa at the chart's OWN
    # pre-standardisation mean/std of slot 1 (Mr/Mf logit), same `t` used to
    # build `raw2standard` a few lines above -- see `SigmaXCouplingLayer`'s
    # docstring ("c1 = mu1/sigma1 ... equals kappa x (Mr/Mf) on the
    # un-centred ratio").  Without it, `y1 = kappa*x1` is a pure scaling
    # through zero, and since `x1` is chart-standardised to zero population
    # mean, no constant kappa can produce a net population-level size shift
    # -- exactly why net_size never moved off its zero-shift plateau.
    # `adapter=True` makes the centroid layer `g_blind` (ignores g entirely,
    # see `SigmaXBlockLayer.g_blind`) and inserts `CentroidShearAdapter`
    # right after it to carry that dependence instead -- `jr.fold_in(
    # k_centroid, 1)` so this never perturbs the key `SigmaXBlockLayer`
    # itself gets, keeping `adapter=False` builds bit-identical to before.
    centroid_layer = ([SigmaXBlockLayer(k_centroid, nn_width=sigmax_width, nn_depth=sigmax_depth,
                                        full_cond_dim=cond or 3,
                                        log_scale_mean=10.8, e_max=0.1,
                                        size_loc=float(t.mean(0)[1] / t.std(0)[1]),
                                        g_blind=adapter, scale_inv=bool(scale_inv),
                                        nu_k=float(2 * np.log(10.0) * t.std(0)[0]), size_offset=bool(size_offset), mc_size=bool(mc_size),
                                        spin0_tri=int(spin0_tri), vel=(shear_layer if cancel else None))]
                      if centroid else [])
    adapter_layer = ([CentroidShearAdapter(
        jr.fold_in(k_centroid, 1), nn_width=adapter_width, log_scale_mean=10.8, e_max=0.1,
        e_scale=float(np.sqrt(0.5 * (t.std(0)[3] ** 2 + t.std(0)[4] ** 2))), order2=bool(adapter_order2),
        scale_inv=bool(scale_inv) or os.environ.get("BFD_ADAPTER_SI") == "1",   # env: 2026-11-09 diagnostic only
        nu_k=float(2 * np.log(10.0) * t.std(0)[0]))]
                     if adapter else [])
    head = centroid_layer + adapter_layer + ([shear_layer] if shear else [])
    bijection = Invert(Chain([raw2standard, *head, *bulk]).merge_chains())
    base = non_trainable(MultivariateNormal(jnp.zeros(5), jnp.eye(5)))
    return Transformed(base, bijection)


def chart_of(flow):
    """The `RawMomentStandardize` at the data boundary of a built flow.

    `build_flow` puts it first in the data -> base chain, and `Invert` wraps the
    chain, so it is `bijections[0]` whether or not the conditional layers are
    present.
    """
    return flow.bijection.bijection.bijections[0]


class SupportedFlow(eqx.Module):
    """A prior with an explicit physical support and a defensive density floor.

    Two independent corrections to what `flow.log_prob` returns, both of which
    exist because NLL training says NOTHING about regions with no training data,
    while the estimator's kernel draws visit them constantly:

    1. **Support indicator** (`models.bijections.in_support`).  The integration
       variable is a NOISELESS template moment, so the prior is exactly zero
       past the point-source bounds.  Measured: 99.9% of out-of-support draws
       were already being discarded as poisoned, so this barely moves the
       numbers -- what it buys is that the boundary is now the physical surface
       at an analytically known place, instead of wherever the flow's learned
       extrapolation happened to fall off a cliff.

    2. **Defensive floor**: `(1 - eps) P_flow + eps P_broad`, with `P_broad` a
       wide Gaussian in the chart's standardised coordinates -- "a galaxy could
       be anywhere physically allowed".  This is the part that carries weight.
       For targets far from the boundary, 30.7% of kernel draws were poisoned
       while comfortably INSIDE the support (0.08% outside): the flow answering
       `log p ~ -1e7` in supported regions it simply never saw in training.  The
       floor converts that into a controlled, smooth, tiny number.

       It also fixes the gradient, which is the part that actually reaches the
       shear estimate: where the flow's garbage dominates, `d(mixed)/d(lp)` is
       `(1-eps) e^lp / (...)`, which is ~0.  So a nonsense score contributes
       nothing to Q and R instead of contributing nonsense.

    This is a REGULARISED PRIOR, not an importance-sampling trick -- the
    estimand moves by O(eps), deliberately and computably, in exchange for
    removing values that were wrong by many orders of magnitude.  `eps` is a
    knob to be scanned, not a fitted parameter.

    `P_broad`'s normalisation is not corrected for the support truncation.  It
    does not need to be: an error of a factor `c` there is exactly equivalent to
    using `eps * c`, so it is absorbed into the knob.
    """

    flow: eqx.Module
    eps: float = eqx.field(static=True)
    broad_std: float = eqx.field(static=True)
    support: bool = eqx.field(static=True)

    def __init__(self, flow, eps=1e-3, broad_std=4.0, support=True):
        self.flow = flow
        self.eps = float(eps)
        self.broad_std = float(broad_std)
        self.support = bool(support)

    def __getattr__(self, name):
        # Forward `.bijection`, `.sample`, `.base_dist`, ... to the wrapped
        # flow.  Guarded against the fields themselves so unflattening, which
        # touches attributes before they are all set, cannot recurse.
        if name.startswith("__") or name in ("flow", "eps", "broad_std",
                                             "support"):
            raise AttributeError(name)
        return getattr(self.flow, name)

    def _log_broad(self, x):
        """log of a wide Gaussian on the chart's standardised coordinates,
        pushed back to raw-moment space by the chart's own log-det.

        flowjax's bijections assert their declared `shape`, so the chart has to
        be vmapped over leading axes by hand -- `flow.log_prob` does the same
        internally, which is why it accepts batches and this would not.
        """
        flat = x.reshape(-1, 5)
        z, lad = jax.vmap(chart_of(self.flow).transform_and_log_det)(flat)
        s = self.broad_std
        lb = (-0.5 * jnp.sum((z / s) ** 2, axis=-1)
              - 5.0 * jnp.log(s) - 2.5 * jnp.log(2.0 * jnp.pi) + lad)
        return lb.reshape(x.shape[:-1])

    def log_prob(self, x, condition=None):
        lp = self.flow.log_prob(x, condition=condition)
        # A non-finite flow value is garbage, not information; let the floor
        # carry those rows rather than propagating a NaN through the mixture.
        lp = jnp.where(jnp.isfinite(lp), lp, -jnp.inf)
        if self.eps <= 0.0:
            mixed = lp
        else:
            mixed = jnp.logaddexp(jnp.log1p(-self.eps) + lp,
                                  jnp.log(self.eps) + self._log_broad(x))
        if not self.support:
            return mixed
        return jnp.where(in_support(x), mixed, -jnp.inf)


def sync_chart_constants(flow, m_train=None):
    """Re-point every layer's FROZEN copy of the chart statistics at the chart
    it is actually sitting behind.  Call this after ANY warm-start graft.

    `build_flow` hands `ShearResponse` and `CentroidMarginalize` a copy of the
    raw sample's mean/std, but `RawMomentStandardize.mean/std` are TRAINABLE and
    `bulk.train` moves them -- on gauss2 the spin-2 std went 0.0402 -> 0.1566
    (3.9x) and log10(Mf)'s 0.296 -> 0.591.  So the moment a `--init` graft drops
    a trained chart in underneath a freshly built layer, the layer's copy
    describes a chart that is no longer there.

    For `ShearResponse` that is not cosmetic.  `_chart_spin0_jac` reconstructs
    logit(u) = chart_scale*z1 + chart_loc to build the 1/(1-u) size Jacobian,
    and `response` reconstructs the physical e = e_scale*(z3 + i z4); with stale
    constants both are wrong, in a way that VARIES ALONG z1, i.e. along Mr/Mf.
    Measured on gauss2 at 20k steps: that mismatch is the entire dm/dg error
    peak at Mr/Mf ~ 3.1 (bin frac_resid 6.36% -> 0.90%, flat everywhere after),
    and the derivative MSE improves 22x (8.9e-3 -> 4.1e-4).  It was NOT the
    NLL competing with the derivative term (identical peak with the NLL weight
    at 0), not the parameterisation, and not Var[Q|m] (measured floor 0.001,
    7x below the peak).

    `centroid.py` already did this for its own layer -- the same two lines, for
    the same reason -- and that is now here instead.

    `m_train` (the same raw moments the flow was/will be trained on) additionally
    resyncs `ShearResponse.coeffs.u_mean/.u_white`, the whitening stats for
    `_Coeffs`'s four net inputs.  Those are computed once by `coeff_stats` from
    the chart's PRE-TRAINING statistics and never touched by the loop below,
    even though `_Coeffs.__call__` whitens live against the chart's current
    (trained) mean/std -- so left unsynced, the whitening silently reverts to
    the ill-conditioned state (correlation 0.997, condition number ~2625) it
    exists to fix, for the entire duration of every `--init` warm start.
    Omit `m_train` to leave them as-is (matches the old behaviour).

    `CentroidMarginalize` has no coefficients of its own to graft or resync
    (see its module docstring) -- only its frozen chart `mean`/`std` need
    fixing here, same as any other layer downstream of the chart.
    """
    bij = flow.bijection.bijection.bijections
    chart = bij[0]
    e_scale = jnp.sqrt(0.5 * (chart.std[3] ** 2 + chart.std[4] ** 2))
    u_stats = None
    if m_train is not None:
        t = to_coords(np.asarray(m_train, dtype=np.float64))
        u_stats = coeff_stats(t, np.asarray(chart.mean), np.asarray(chart.std))
    for i, b in enumerate(bij):
        if isinstance(b, ShearResponse):
            getters = [lambda f, i=i: f.bijection.bijection.bijections[i].e_scale,
                       lambda f, i=i: f.bijection.bijection.bijections[i].chart_loc,
                       lambda f, i=i: f.bijection.bijection.bijections[i].chart_scale]
            values = [non_trainable(e_scale), non_trainable(chart.mean[:3]),
                      non_trainable(chart.std[:3])]
            if u_stats is not None:
                getters += [lambda f, i=i: f.bijection.bijection.bijections[i].coeffs.u_mean,
                            lambda f, i=i: f.bijection.bijection.bijections[i].coeffs.u_white]
                values += [non_trainable(jnp.asarray(u_stats[0], jnp.float32)),
                           non_trainable(jnp.asarray(u_stats[1], jnp.float32))]
                if b.bound:   # the box is in the same chart-standardised inputs, so it goes stale the same way
                    getters += [lambda f, i=i: f.bijection.bijection.bijections[i].coeffs.u_lo,
                                lambda f, i=i: f.bijection.bijection.bijections[i].coeffs.u_hi]
                    values += [non_trainable(jnp.asarray(u_stats[2], jnp.float32)),
                               non_trainable(jnp.asarray(u_stats[3], jnp.float32))]
            flow = eqx.tree_at(lambda f: [g(f) for g in getters], flow, values)
    # `CentroidShearAdapter` resyncs the SAME way as `ShearResponse.e_scale`
    # above, and for the identical reason -- it un-standardises z3, z4 by it
    # too (see `CentroidShearAdapter._w`).
    for i, b in enumerate(bij):
        if isinstance(b, CentroidShearAdapter):
            flow = eqx.tree_at(
                lambda f, i=i: f.bijection.bijection.bijections[i].e_scale,
                flow, non_trainable(e_scale))
    # SigmaXBlockLayer operates on already-standardised z, so it has no
    # frozen chart mean/std ARRAY to resync -- but its `_size_loc`
    # (`chart.mean[1] / chart.std[1]`, see `bulk.build_flow`'s docstring) is
    # exactly the same kind of frozen chart statistic as `ShearResponse`'s
    # `chart_loc`/`chart_scale` above, and was missed when this function was
    # first written: measured on gauss2_v3d, the fresh vs. trained chart's
    # mean[1]/std[1] differ by ~9% (8.057 vs 8.787), so `_size_loc` was stale
    # for the entire duration of every `--init` warm start (`centroid.py
    # train-sigmax`'s only caller of this function) -- and, since it used to
    # be a `static` python float rather than a pytree leaf, never reached the
    # serialized checkpoint at all, so even fixing it in memory during
    # training couldn't survive a save/load round trip.  Now a genuine
    # (non-trainable) array leaf, same as `chart_loc`/`chart_scale` above.
    for i, b in enumerate(flow.bijection.bijection.bijections):
        if isinstance(b, SigmaXBlockLayer):
            flow = eqx.tree_at(
                lambda f, i=i: f.bijection.bijection.bijections[i]._size_loc,
                flow, non_trainable(chart.mean[1] / chart.std[1]))
    # `scale_inv` centroid layers: nu_k = 2 ln10 chart.std[0] (slot 0 = standardised log10 Mf) -- a chart statistic,
    # stale after any graft exactly like `_size_loc`.
    for i, b in enumerate(flow.bijection.bijection.bijections):
        if isinstance(b, (SigmaXBlockLayer, CentroidShearAdapter)) and getattr(b, "scale_inv", False):
            flow = eqx.tree_at(
                lambda f, i=i: f.bijection.bijection.bijections[i]._nu_k,
                flow, non_trainable(2 * jnp.log(10.0) * chart.std[0]))
    # `SigmaXBlockLayer.vel` (the response cancellation's frozen shear snapshot): re-pointed at the chain's own,
    # just-synced ShearResponse, so the cancellation always uses the velocity the chain itself applies.
    for i, b in enumerate(flow.bijection.bijection.bijections):
        if isinstance(b, SigmaXBlockLayer) and b.vel is not None:
            sh = next(c for c in flow.bijection.bijection.bijections if isinstance(c, ShearResponse))
            flow = eqx.tree_at(lambda f, i=i: f.bijection.bijection.bijections[i].vel, flow, sh)
    for i, b in enumerate(flow.bijection.bijection.bijections):
        if isinstance(b, CentroidMarginalize):
            flow = eqx.tree_at(
                lambda f, i=i: [f.bijection.bijection.bijections[i].mean,
                                f.bijection.bijection.bijections[i].std],
                flow, [non_trainable(chart.mean), non_trainable(chart.std)])
    return flow


# Network sizes (2026-10-15, net-size ladder): `build_flow` kwargs -> trainer flag.  A flow built at
# non-default sizes carries them in a sidecar `<flow>.json`; `load_flow` and the trainers' --init /
# --chart-from read it, so every consumer rebuilds the right skeleton (a wrong one fails loudly).
NET_FLAGS = {"layers": "--bulk-layers", "nn_width": "--bulk-width", "nn_depth": "--bulk-depth",
             "shear_width": "--shear-width", "shear_depth": "--shear-depth",
             "sigmax_width": "--sigmax-width", "sigmax_depth": "--sigmax-depth",
             "adapter_width": "--adapter-width",
             "mono_bend": "--mono-bend",   # 1: the bend cannot fold (models.bijections._MONO_J); a flag, not a size
             "shear_bound": "--shear-bound",   # 1: physics-bounded shear response (models.shear._Coeffs.inputs,
                                               # project_to_physics); a flag, not a size
             "shear_split": "--shear-split",   # 1: R-only shear coefficients from their own net (_Coeffs.net_r); a flag
             "shear_edge0": "--shear-edge0",   # point-source taper (models.shear.project_to_physics edge0): 0 all terms,
                                               # 1 the e-independent terms only (2026-11-06), 2 none (2026-11-07); a flag
             "shear_kin": "--shear-kin",   # 1: kinematic spin-2 response, 2 rho (1-e^2) radial / 2 (rho + e^2 delta) tangential
                                           # (models.shear.project_to_physics kinematic, 2026-12-16); a flag
             "adapter_order2": "--adapter-order2",   # 1: the adapter's own second-order net (CentroidShearAdapter.net2); a flag
             "scale_inv": "--sx-scale-inv",   # 1: centroid layers see flux and Sigma_X only via nu = ln|Sigma_X|^1/2 - 2 ln Mf
             "size_offset": "--sx-size-offset",   # 1: additive size shift in the Sigma_X layer (SigmaXBlockLayer.net_size_add)
             "mc_size": "--sx-mc-size",   # 1: size-dependent concentration shift in the Sigma_X layer (SigmaXBlockLayer.net_mc_add)
             "spin0_tri": "--sx-spin0-tri",   # 1: the three spin-0 shifts share one triangular structure (SigmaXBlockLayer.net_t0/1/2); 2: without the |e| input
             "cancel": "--sx-cancel"}   # 1: analytic cancellation of the Sigma_X layer's implicit shear response (SigmaXBlockLayer.vel)   # 1: the three spin-0 shifts share one triangular structure (SigmaXBlockLayer.net_t0/1/2); 2: without the |e| input


def add_net_args(p):
    for k, flag in NET_FLAGS.items():
        p.add_argument(flag, dest=f"net_{k}", type=int, default=None,
                       help="network size (default: the --init/--chart-from flow's, else build_flow's)")


def net_kw(path):
    """Non-default network sizes of the flow at `path` ({} without a sidecar); checks the sidecar's point-source
    constants against this process's (2026-11-06)."""
    side = f"{path}.json"
    if not (path and os.path.exists(side)):
        return {}
    kw = json.load(open(side))
    check_point_source(kw.pop("point_source", None), path)
    return kw


def merged_net_kw(a, upstream=None):
    """`upstream`'s sidecar sizes overridden by whichever size flags were given."""
    kw = net_kw(upstream)
    kw.update({k: getattr(a, f"net_{k}") for k in NET_FLAGS if getattr(a, f"net_{k}") is not None})
    return kw


def save_net_kw(path, kw):
    """Write the sidecar next to the checkpoint at `path`: its non-default network sizes and (2026-11-06) the
    point-source chart constants it was trained with."""
    json.dump({**kw, "point_source": [POINT_SOURCE, POINT_SOURCE_MC]}, open(f"{path}.json", "w"))


def load_flow(path, m_train, key=None, **kw):
    """Build a flow matching `path`'s checkpoint and deserialise it.

    A checkpoint written with `adapter=True` has a different pytree leaf
    structure (one extra `CentroidShearAdapter` layer, plus `SigmaXBlockLayer`
    carrying its own `g_blind` flag -- static, so it does not itself change
    the leaf count) than one written with `adapter=False`, and `**kw` callers
    (`bias.py`, `dev/tail_gate.py`, `dev/flow_vs_truegal.py`) have no other way
    to know which a given `.eqx` file is.  Try `adapter=False` first (the
    overwhelmingly common case, and every checkpoint written before this was
    added) and fall back to `adapter=True` only if deserialising into it
    raises -- `eqx.tree_deserialise_leaves` raises on a leaf-count/shape
    mismatch, which is exactly the signal needed here. Re-raises the
    `adapter=False` error if BOTH fail, so a genuinely broken/missing file
    reports the ordinary (not the fallback's confusing) exception.

    Only meaningful when `kw` has `shear=True, centroid=True` -- `build_flow`
    itself rejects `adapter=True` otherwise, so with any other `kw` this is
    just `eqx.tree_deserialise_leaves(path, build_flow(key, m_train, **kw))`.
    """
    key = jr.key(0) if key is None else key
    kw = {**net_kw(path), **kw}
    if kw.get("scale_inv"):   # scale_inv layers exist only in adapter chains (SigmaXBlockLayer must be g_blind)
        kw.setdefault("adapter", True)
    flow = build_flow(key, m_train, **kw)
    if kw.get("adapter") or not (kw.get("shear") and kw.get("centroid")):
        # Caller already said which, or the adapter question doesn't even
        # arise for this `kw` -- one build, no fallback.
        return eqx.tree_deserialise_leaves(path, flow)
    try:
        return eqx.tree_deserialise_leaves(path, flow)
    except Exception as exc:
        try:
            return eqx.tree_deserialise_leaves(
                path, build_flow(key, m_train, **{**kw, "adapter": True}))
        except Exception:
            raise exc from None


def _bulk_layers(flow):
    """All 8 `EquivariantAutoregressiveLayer`s, in data->base (forward) order."""
    return [b for b in flow.bijection.bijection.bijections
            if hasattr(b, "spin0") and hasattr(b, "spin2")]


def _layer_jacobian_penalty(layer, xi):
    """Sum of squared Jacobian entries of every conditioner net inside one
    `EquivariantAutoregressiveLayer` (`spin0.net_ls1`, `spin0.net_ls2`,
    `spin2.net`), each at its own INPUT for this layer -- plus that layer's
    forward-transformed output, for the next layer's call.

    `xi` (this layer's input) is `stop_gradient`-ed first, so nothing here
    can reach back into the chart or an earlier layer's weights -- see
    `bulk_jacobian_penalty`'s docstring for why that boundary has to be
    structural, not just "don't differentiate the net's own input variable".
    """
    xi = jax.lax.stop_gradient(xi)
    s0 = layer.spin0
    ls0 = _bounded_log_scale(s0.log_scale0)
    z0 = (xi[0] - s0.loc0) * jnp.exp(-ls0)

    u1 = jnp.array([z0])
    p1 = jnp.sum(jax.jacfwd(s0.net_ls1)(u1) ** 2)
    loc1, ls1 = s0._loc_scale(s0.net_ls1, [z0])
    z1 = (xi[1] - loc1) * jnp.exp(-ls1)

    u2 = jnp.array([z0, z1])
    p2 = jnp.sum(jax.jacfwd(s0.net_ls2)(u2) ** 2)
    loc2, ls2 = s0._loc_scale(s0.net_ls2, [z0, z1])
    z2 = (xi[2] - loc2) * jnp.exp(-ls2)

    x_s0 = jnp.array([z0, z1, z2, xi[3], xi[4]])
    s2 = layer.spin2
    q = x_s0[3] ** 2 + x_s0[4] ** 2
    u3 = (jnp.concatenate([x_s0[:3], (jnp.log1p(q) - _W0)[None]])
          if s2.bend and not s2.mono else x_s0[:3])      # the `mono` bend's net reads spin-0 only
    p3 = jnp.sum(jax.jacfwd(s2.net)(u3) ** 2)

    x_out, _ = layer.transform_and_log_det(xi)
    return p1 + p2 + p3, x_out


def bulk_jacobian_penalty(flow, m_batch, *, reduce=True):
    """Mean, over `m_batch` and all 8 bulk layers, of the squared Jacobian
    entries of every conditioner net (`spin0.net_ls1`, `spin0.net_ls2`,
    `spin2.net`) w.r.t. its own input.

    Generalises `dev/bend_layer_check.py`'s finding beyond the ONE net that
    diagnosis targeted (the first layer's `bend=True` `spin2.net`, penalised
    alone in an earlier version of this function): re-running the fixed
    single-net penalty end-to-end (bulk -> shear -> centroid -> `bias.py` at
    2^24 selection draws) found the R_s estimator's worst leader had MOVED to
    a different point whose dominant steepness (37.8x the in-band control
    median, `jacobian_decomposition`-style) came from the SECOND bulk layer's
    `spin2.net` -- which has `bend=False` and so was never touched by the
    single-net penalty at all. That is direct evidence the instability is not
    one net's problem, so this penalises every conditioner net in every
    layer, not just the one diagnosis first found.

    Each layer's input is `stop_gradient`-ed before its nets see it (see
    `_layer_jacobian_penalty`), and the chart stays frozen via `train`'s
    `_trainable(freeze_chart=bool(jac_weight))` -- both boundaries `bend_
    jacobian_penalty`'s history showed are load-bearing, not optional.

    `reduce=False` skips the final batch mean and returns the raw per-point
    array (n,) instead, still summed over layers/nets as above -- for a
    caller (`train`'s self-sample term) that needs to MASK points before
    reducing, since one non-finite entry would otherwise poison a plain
    `jnp.mean` however it is computed downstream. `reduce=True` (the
    default) is unchanged and every existing caller keeps seeing exactly
    today's scalar.
    """
    chart = chart_of(flow)
    layers = _bulk_layers(flow)

    def one(m):
        x = chart.transform_and_log_det(m, None)[0]
        total = 0.0
        for layer in layers:
            p, x = _layer_jacobian_penalty(layer, x)
            total = total + p
        return total

    per_point = jax.vmap(one)(m_batch)
    return jnp.mean(per_point) if reduce else per_point


def _trainable(flow, freeze_chart):
    """Filter spec for `eqx.partition`: every inexact leaf, minus the chart's
    `mean`/`std` when `freeze_chart` -- see `bulk_jacobian_penalty`'s
    docstring for why `jac_weight` needs this closed structurally."""
    if not freeze_chart:
        return eqx.is_inexact_array
    spec = jax.tree.map(eqx.is_inexact_array, flow)
    chart = chart_of(flow)
    return eqx.tree_at(lambda f: chart_of(f), spec,
                        replace=jax.tree.map(lambda _: False, chart))


def tail_monotone_penalty(model, key, n, e_lo, box, fallback):
    """mean relu(d/d|e| log p(|e| | spin-0)) on |e| in [e_lo, E_MAX)  (2026-09-30).

    The marginal density in |e| must fall monotonically to 0 at the chart
    ceiling past the training data (`e_lo` = its max |e|).  cv3 seed 2 broke
    that: at a ~3 sigma spin-0 base corner one bulk layer's spin-2 stretch
    sat on its 0.01 bound, so 7.6e-6 of the mass piled AGAINST E_MAX, and
    those draws dominated faint targets' R ([[s2-bulk-e1-tail]]).  No data
    lives there, so the NLL never sees it.  Probe points: spin-0 from the
    model's own draws with the base widened 1.5x (to reach that corner),
    |e| uniform on [e_lo, E_MAX), random angle.  The radial marginal is
    2 pi |e| p(M1, M2 | .), hence the +1/|e|.  Points are stop-gradient-ed:
    the only path is "make the density fall here", never "move the probes".
    Probes whose spin-0 (Mf, Mr, Mc) leaves `box` (half the training min to
    twice its max) or whose slope is non-finite are swapped for `fallback`, a
    training row: early in training the widened draws land at Mf ~ 1e-26 or
    Mr < 0, finite in value but NaN in gradient, and a NaN in a discarded
    branch still poisons grads (same guard as `self_jac_weight`'s)."""
    k1, k2, k3 = jr.split(key, 3)
    m = jax.lax.stop_gradient(jax.vmap(model.bijection.transform)(
        1.5 * model.base_dist.sample(k1, (n,))))
    r = jr.uniform(k2, (n,), minval=e_lo, maxval=E_MAX * (1.0 - 1e-4))
    phi = jr.uniform(k3, (n,), maxval=2.0 * jnp.pi)
    lp = lambda rr, mi, ph: model.log_prob(
        mi.at[2].set(mi[1] * rr * jnp.cos(ph)).at[3].set(mi[1] * rr * jnp.sin(ph)))
    slope = jax.vmap(jax.grad(lp))
    s0 = m[:, jnp.array([0, 1, 4])]
    ok = jax.lax.stop_gradient(jnp.isfinite(slope(r, m, phi))
                               & jnp.all((s0 > box[0]) & (s0 < box[1]), 1))
    m = jnp.where(ok[:, None], m, fallback)
    return jnp.mean(jax.nn.relu(slope(r, m, phi) + 1.0 / r))


def spin0_tail_penalty(model, key, n, u_max):
    """mean sum_i log(max(|u_i|, U_i) / U_i) over the spin-0 chart coordinates u of widened base draws (2026-10-31).

    The spin-0 analogue of `tail_monotone_penalty`: no mass may run away past the data's spin-0 envelope.  A base
    corner (z1 ~ -2.5, z2 ~ +3.5, not an extreme draw) was carried by the spin-0 affine layers' extrapolated
    conditioners from ~10 to |u| ~ 1e4 before the chart (each layer's scale up to 100, the data-adjacent one pinned
    there), 8.6e-5 of the bulk's mass past |u| = 50 and an overflow in the chart's inverse for the unlucky slot
    (FINAL_VALIDATION_RESULTS.md 5.12; the fold-free bulks failed the tail gate on it).  No template lives there, so
    the NLL never sees it.  `u_max` (3,) = twice the training data's max |u| per slot, so the penalty is exactly zero
    wherever the data or a Gaussian-tailed extrapolation of it reaches; base widened 1.5x like the |e| probes.  The
    draws themselves are stop-gradient-ed but their path through the layers is not: the only gradient is "pull this
    corner back in".  Spin-0 slots depend on the spin-0 sublayers and the spin-0 permutations alone, so the spin-2
    sublayers (and the bend's bisection) are skipped; every step is affine with bounded scale, so u stays finite.
    `max` keeps log's gradient off |u| <= U, where it would be 0 * inf."""
    y = jax.lax.stop_gradient(1.5 * model.base_dist.sample(key, (n,)))
    for L in reversed(model.bijection.bijection.bijections[1:]):
        y = jax.vmap(L.spin0.inverse if isinstance(L, EquivariantAutoregressiveLayer) else L.inverse)(y)
    return jnp.mean(jnp.sum(jnp.log(jnp.maximum(jnp.abs(y[:, :3]), u_max) / u_max), 1))


_TRIU5 = np.triu_indices(5)


def unpack_cov(c):
    """(..., 15) packed bfd upper-triangle covariances -> (..., 5, 5)."""
    C = jnp.zeros(c.shape[:-1] + (5, 5), c.dtype).at[..., _TRIU5[0], _TRIU5[1]].set(c)
    return C + jnp.swapaxes(C, -1, -2) - C * jnp.eye(5, dtype=c.dtype)


def fold_penalty(model, key, m_batch, tau=0.2, e_spread=(0.5, 3.0), cov_batch=None, noise=0.0):
    """mean relu(tau - (1 + 2 q dh/dq))^2 at the free bend (2026-12-16): the bend's fold barrier.

    The free bend (mono_bend=0, s = exp(h(spin0, log1p q)), `Spin2CouplingLayer`) is a plain continuous stretch of |e|
    that reads all the moments; it folds only where d log T / d log q = 1 + 2 q dh/dq <= 0, and it did, on 6 of 8 bulks
    (FINAL_VALIDATION_RESULTS.md 5.10).  The capped tanh basis that replaced it (mono_bend=1) cannot fold but builds
    each support edge as a staircase of capped units, the rings (dev/ring_units.py).  This keeps the free stretch and
    only pushes back where it would come within `tau` of folding, so it is exactly zero on any map that stays clear
    of the fold: it does not shape the bend anywhere else.  Evaluated at the training batch with |e| spread by a random
    factor in `e_spread`, so the barrier also holds past the templates, where noisy targets' draws land (the 5.10
    folds were on targets' own observed moments); points are stop-gradient-ed.
    2026-12-17 (fb4: 3 of 4 bulks folded at fixed targets' faint, high-|e| moments PAST the templates in Mc/Mr and
    Mr/Mf, which an |e|-only spread never reaches): with `noise` > 0 each point first gets a draw of N(0, noise C_i),
    C_i the template's own measured covariance (`cov_batch`, packed), so all five moments wander as far as a target's
    do (DES targets: C = 13.94 C_template exactly).  Rows the draw leaves unphysical give non-finite mono: masked."""
    flow_layers = model.bijection.bijection.bijections
    L = next(b for b in flow_layers if isinstance(b, EquivariantAutoregressiveLayer) and b.spin2.bend)
    k = [i for i, b in enumerate(flow_layers) if b is L][0]
    kf, kn = jr.split(key)
    m0 = jax.lax.stop_gradient(m_batch)
    if noise:
        Lc = jnp.linalg.cholesky(unpack_cov(cov_batch.astype(m_batch.dtype)))
        m_batch = m_batch + jnp.sqrt(noise) * jnp.einsum("nij,nj->ni", Lc, jr.normal(kn, m_batch.shape, m_batch.dtype))
    f = jr.uniform(kf, (m_batch.shape[0], 1), minval=e_spread[0], maxval=e_spread[1])
    x = jax.lax.stop_gradient(m_batch.at[:, 2:4].multiply(f))
    def one(v):
        for b in flow_layers[:k]:
            v = b.transform(v)
        v = L.spin0.transform(v)
        q = v[3] ** 2 + v[4] ** 2
        return 1.0 + 2.0 * q * jax.grad(lambda t: L.spin2._h(v, t))(q)
    # A non-finite row poisons the gradient even under a masking `where` (0 * nan), so rows a stop-gradient probe
    # finds non-finite are swapped for their own unperturbed template point before the differentiated pass, and
    # then masked out.
    ok = jnp.isfinite(jax.lax.stop_gradient(jax.vmap(one)(x)))
    mono = jax.vmap(one)(jnp.where(ok[:, None], x, m0))
    return jnp.mean(jnp.where(ok & jnp.isfinite(mono), jax.nn.relu(tau - mono) ** 2, 0.0))


def train(flow, m_train, key, steps=4000, batch=1024, lr=1e-3, jac_weight=0.0,
          ema=0.0, self_jac_weight=0.0, self_jac_samples=512, m_val=None,
          check_every=5000, tail_weight=0.0, tail_samples=1024, cut=None, cut_samples=4096,
          cov_train=None, cov_val=None, spin0_tail_weight=0.0, fold_weight=0.0, fold_noise=0.0):
    # The power-law flux gives log10(Mf) a long tail, so an outlier batch can blow
    # the NLL up mid-training and never recover -- clip, then decay the step size.
    # `m_val` given: train to convergence on it (`train_loop.fit`: constant LR,
    # reduce-on-plateau, stop on a paired held-out test); `steps` is then unused.
    converge = m_val is not None
    opt = train_loop.guard(optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adam(lr if converge else optax.cosine_decay_schedule(lr, steps))))
    params, static = eqx.partition(flow, _trainable(flow, freeze_chart=bool(jac_weight)))
    state = opt.init(params)
    data = jnp.asarray(m_train)
    e_lo = float(np.max(np.hypot(m_train[:, 2], m_train[:, 3]) / m_train[:, 1]))
    s0 = np.asarray(m_train)[:, [0, 1, 4]]
    box = (jnp.asarray(0.5 * s0.min(0)), jnp.asarray(2.0 * s0.max(0)))
    # spin0_tail_penalty's envelope, from the chart as it starts (frozen whenever jac_weight is set)
    u_d = jnp.abs(jax.vmap(chart_of(flow).transform)(data)[:, :3])
    u_max = 2.0 * jnp.max(jnp.where(jnp.isfinite(u_d), u_d, 0.0), 0)
    # `cut`: soft censored likelihood, S_i log p(m_i) + (1 - S_i) log P(unselected | C_i)
    # (`sel_prob`, `log_p_unselected`); `cov_train`/`cov_val` are the templates' packed covariances.
    if cut:
        t_np, c_ref = noise_scale(np.concatenate([cov_train] + ([cov_val] if cov_val is not None else [])))
        t_tr = jnp.asarray(t_np[:len(cov_train)])
        S_tr = sel_prob(data, jnp.asarray(cov_train), cut)
    k0 = int(np.argmax(np.asarray(S_tr) > 0.5)) if cut else 0   # a kept row, for fallbacks
    # `ema` > 0: return the exponential average of the params instead of the
    # last iterate (per-step nll swings +-0.5 at batch 1024, so the final
    # iterate is one noisy draw -- see [[health-gate-every-stage-and-track-jobs]]).
    ema_params = params

    if fold_noise:
        assert fold_weight and cov_train is not None, "--fold-noise needs --fold-weight and the templates' covariances"
        cov_fold = jnp.asarray(cov_train, jnp.float32)

    def step(params, state, idx, key, mult):
        def loss_fn(p):
            model = eqx.combine(p, static)
            if cut:
                sw = S_tr[idx]
                lpu = log_p_unselected(model, jr.fold_in(key, 2), cut_samples, cut, t_tr[idx], c_ref, box=box)
                nll = -jnp.mean(jnp.where(sw > 0, sw * model.log_prob(data[idx]), 0.0) + (1.0 - sw) * lpu)  # S=0 rows: 0*-inf
            else:
                nll = -jnp.mean(model.log_prob(data[idx]))
            loss = nll
            if jac_weight and cut:
                # The uncut term is mean_i pen(m_i).  Censored templates' share, (1 - S_i), goes to the
                # flow's OWN draws in the censored region (weight 1 - S(x; C_ref)) instead: without it
                # nothing shapes the flow below the cut and bulk_x4 sent a base corner to Mf ~ 1e-4
                # (16 NaN draws in the tail gate, 2026-10-13).  Same weight as the data term, no new
                # knob; draws stop-gradient-ed, so the only path is "be smooth HERE" (see self_jac).
                pen = bulk_jacobian_penalty(model, data[idx], reduce=False)
                xs = jax.lax.stop_gradient(model.sample(jr.fold_in(key, 3), (cut_samples,)))
                s0 = xs[:, jnp.array([0, 1, 4])]
                okd = jnp.all(jnp.isfinite(xs), -1) & jnp.all((s0 > box[0]) & (s0 < box[1]), -1)
                xs = jnp.where(okd[:, None], xs, data[k0])
                okd = okd & jnp.isfinite(jax.lax.stop_gradient(bulk_jacobian_penalty(model, xs, reduce=False)))
                xs = jnp.where(okd[:, None], xs, data[k0])
                pc = bulk_jacobian_penalty(model, xs, reduce=False)
                pc = jnp.minimum(pc, 100.0 * jax.lax.stop_gradient(jnp.median(jnp.where(okd, pc, jnp.inf))))
                wc = jnp.where(okd, 1.0 - sel_prob(xs, jnp.asarray(c_ref)[None, :], cut), 0.0)
                pen_c = jnp.sum(wc * pc) / jnp.maximum(jnp.sum(wc), 1e-6)
                loss = loss + jac_weight * (jnp.sum(sw * pen) + jnp.sum(1.0 - sw) * pen_c) / sw.shape[0]
            elif jac_weight:
                loss = loss + jac_weight * bulk_jacobian_penalty(model, data[idx])
            if self_jac_weight:
                # Real templates can only teach smoothness where the training
                # catalog HAS points; the estimator's selection integral visits
                # the flow's own tails too, and a batch-mean penalty over real
                # data gets essentially zero gradient at a point the training
                # batch almost never lands on (diagnosed this session: a
                # pathological point >1.7 chart-units from its nearest real
                # template, yet 12th percentile of the flow's OWN draws). Sample
                # from the model itself each step so the penalty tracks
                # wherever the flow currently puts mass, self-correcting as
                # training moves it. `stop_gradient` is load-bearing (see
                # `_layer_jacobian_penalty`'s own docstring on this point): the
                # only gradient path must be "make the net smoother HERE", not
                # "move probability mass away from here", which is what an
                # un-stopped sampling-path gradient would let the optimiser do
                # instead.
                self_m = jax.lax.stop_gradient(model.sample(key, (self_jac_samples,)))
                # A self-sampled batch WILL periodically include a wild tail
                # point -- the model's own flux/size tail is heavy, the same
                # concern as the outlier-batch note on the plain NLL term
                # above -- whose per-point penalty is non-finite OUTRIGHT,
                # not just large. `clip_by_global_norm` only rescales an
                # ALREADY-FINITE gradient, so one non-finite entry reaching
                # `jnp.mean` poisons the whole step's loss and then Adam's
                # moment state PERMANENTLY (confirmed empirically resuming
                # from a fully converged checkpoint: nll 37.96 at step 500,
                # inf by step 1000). Masking the MEAN alone is not enough
                # either: `jnp.where(finite, per_point, 0.0)` still
                # differentiates the discarded branch in reverse mode, so a
                # NaN/inf forward value there gives a NaN/inf GRADIENT that
                # `0 *` does not clean up (0 * nan = nan). The only safe fix
                # is to keep the offending points OUT of the differentiated
                # computation in the first place: probe for them with a
                # `stop_gradient`-d forward pass (whose backward is an exact
                # zero, not "compute-then-discard", so a NaN inside it can
                # never reach `grads`), then swap those SELF-SAMPLED rows --
                # already `stop_gradient`-ed as a batch, so this changes no
                # gradient path -- for a real, already-known-finite catalog
                # row before the differentiated evaluation runs at all.
                probe = jax.lax.stop_gradient(
                    bulk_jacobian_penalty(model, self_m, reduce=False))
                finite = jnp.isfinite(probe)
                self_m_safe = jnp.where(finite[:, None], self_m, data[k0] if cut else data[idx[0]])
                per_point = bulk_jacobian_penalty(model, self_m_safe, reduce=False)
                # Second, separate guard: a point can be FAR steeper than the
                # rest of the batch while still being technically finite, and
                # dominate a plain mean exactly the way a NaN would. Cap every
                # point at a multiple of the batch's OWN median rather than a
                # hardcoded constant, so it self-adapts across populations and
                # training stages instead of needing its own re-tuned knob --
                # 100x mirrors `--window-guard`'s own "far past the pilot
                # median" tripwire elsewhere in this codebase (bias.py,
                # "100 to match the g2v3d/g2v3e runs").
                # The already-excluded (non-finite-probe) rows are pushed to
                # `inf` here, not included as 0, so a batch that is mostly
                # wild cannot drag the median down to ~0 and make the cap
                # vanish.
                med = jnp.median(jnp.where(finite, per_point, jnp.inf))
                cap = 100.0 * med
                capped = jnp.where(finite, jnp.minimum(per_point, cap), 0.0)
                count = jnp.sum(finite)
                # Mean over SURVIVING points only; an all-wild batch (should
                # not happen in practice, but costs nothing to guard) falls
                # back to a harmless 0.0 contribution rather than 0/0 -> nan.
                self_pen = jnp.where(count > 0,
                                     jnp.sum(capped) / jnp.maximum(count, 1),
                                     0.0)
                loss = loss + self_jac_weight * self_pen
            if tail_weight:
                loss = loss + tail_weight * tail_monotone_penalty(
                    model, jr.fold_in(key, 1), tail_samples, e_lo, box, data[k0] if cut else data[idx[0]])
            if spin0_tail_weight:
                loss = loss + spin0_tail_weight * spin0_tail_penalty(model, jr.fold_in(key, 4), tail_samples, u_max)
            if fold_weight:
                loss = loss + fold_weight * fold_penalty(model, jr.fold_in(key, 5), data[idx],
                                                         cov_batch=cov_fold[idx] if fold_noise else None, noise=fold_noise)
            return loss, nll
        (loss, nll), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = opt.update(grads, state, params)
        updates = jax.tree.map(lambda u: mult * u, updates)
        return eqx.apply_updates(params, updates), state, nll

    # The plain-Python `for i in range(steps)` loop this replaced dispatched ONE
    # tiny jitted `step` call per iteration, with an RNG draw (`jr.split` +
    # `jr.randint`) and -- when `ema > 0` -- an un-jitted `tree_map` EMA update
    # interleaved in between: each of those is a host round-trip the GPU sits
    # idle across, which is what pinned jac-weighted runs at ~38% utilisation.
    # Folding `REPORT` steps into one `jax.lax.scan`, wrapped in a single
    # `eqx.filter_jit`, means the host only round-trips once per chunk --
    # `REPORT` back-to-back GPU kernels get queued from ONE dispatch, and the
    # EMA update moves inside the jit too. `REPORT` also sets the print
    # cadence, so reporting stays essentially unchanged (one line per chunk).
    #
    # `idx` is now drawn as a single on-device `jr.randint(key, (n, batch), ...)`
    # per chunk rather than one `jr.randint` per step -- scan's per-step inputs
    # must already be on-device arrays, so drawing them one at a time would
    # reintroduce the same host round-trip this is meant to remove. This draws
    # the same DISTRIBUTION (uniform batch indices) but not the same SEQUENCE
    # as the old per-step draws, so training is no longer bit/value identical
    # to the pre-change code for a given `key` -- expected, not a bug.
    # `self_jac_weight`'s `model.sample` depends on the CURRENT params, which
    # change every step -- unlike `idx`'s batch indices (drawn once per chunk
    # below, since they don't depend on params), the sample key cannot be
    # pre-drawn outside the scan. It has to be threaded through the scan's own
    # carry and split ON DEVICE, once per step, or the fused loop this
    # scan/chunk structure exists for would need a host round-trip per step
    # again to hand it a fresh key -- exactly what folding `REPORT` steps into
    # one `lax.scan` was for.
    def scan_body(carry, idx, mult):
        params, state, ema_params, key = carry
        key, sk = jr.split(key)
        params, state, nll = step(params, state, idx, sk, mult)
        if ema:
            ema_params = jax.tree_util.tree_map(
                lambda e, q: ema * e + (1.0 - ema) * q, ema_params, params)
        return (params, state, ema_params, key), nll

    @eqx.filter_jit
    def run_chunk(params, state, ema_params, key, idx_chunk, mult=1.0):
        return jax.lax.scan(lambda c, x: scan_body(c, x, mult),
                            (params, state, ema_params, key), idx_chunk)

    if converge:
        mv = jnp.asarray(m_val[:20000])
        if cut:
            cv = jnp.asarray(cov_val[:20000])
            S_v = sel_prob(mv, cv, cut)
            t_v = jnp.asarray(t_np[len(cov_train):][:20000])

        @eqx.filter_jit
        def val_fn(p):
            model = eqx.combine(p, static)
            v = -model.log_prob(mv)
            if jac_weight:
                v = v + jac_weight * bulk_jacobian_penalty(model, mv, reduce=False)
            if cut:   # the training objective per point; fixed-key draws, so checks pair
                v = S_v * v - (1.0 - S_v) * log_p_unselected(model, jr.key(98), 65536, cut, t_v, c_ref)
            return v

        def chunk_fn(carry, mult, n):
            params, state, ema_params, key = carry
            key, sk, ck = jr.split(key, 3)
            idx_chunk = jr.randint(sk, (n, batch), 0, data.shape[0])
            (params, state, ema_params, _), nlls = run_chunk(
                params, state, ema_params, ck, idx_chunk, mult)
            return (params, state, ema_params, key), nlls

        last, _ = train_loop.fit(
            chunk_fn, (params, state, ema_params, key),
            lambda c: c[2] if ema else c[0], val_fn, chunk=REPORT, check_every=check_every,
            report=lambda i, nlls: print(f"step {i:5d}  nll {float(nlls[-1]):.4f}", flush=True))
        return eqx.combine(last, static)

    i = 0
    while i < steps:
        n = min(REPORT, steps - i)
        key, sk = jr.split(key)
        idx_chunk = jr.randint(sk, (n, batch), 0, data.shape[0])
        # Independent split for the scan's internal per-step key stream --
        # `sk` above only seeds `idx_chunk`'s batch draw and must not double
        # as the self-sample stream too.
        key, ck = jr.split(key)
        (params, state, ema_params, ck), nlls = run_chunk(
            params, state, ema_params, ck, idx_chunk)
        i += n
        print(f"step {i - 1:5d}  nll {float(nlls[-1]):.4f}")
    return eqx.combine(ema_params if ema else params, static)


def _split(m, frac=0.9):
    n = int(frac * len(m))
    return m[:n], m[n:]


def _flux_sas(s):
    """Parse "mu,sig,a,b" for `--flux-sas`; see `models.bijections.sas`."""
    v = tuple(float(x) for x in s.split(","))
    if len(v) != 4:
        raise argparse.ArgumentTypeError("--flux-sas needs mu,sig,a,b")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "corner"])
    p.add_argument("--data", default="../bfd_cnf_imsims/data/moments.fits")
    p.add_argument("--flow", default="flows/bulk.eqx")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--converge", action=argparse.BooleanOptionalAction, default=True,
                   help="train until the held-out objective (NLL + jac penalty) stops "
                        "improving (train_loop.fit); --steps is ignored")
    p.add_argument("--check-every", type=int, default=5000,
                   help="--converge: steps between held-out checks")
    p.add_argument("--jac-weight", type=float, default=0.0,
                   help="weight on an explicit Jacobian penalty (mean "
                        "squared gradient of every conditioner net in every "
                        "bulk layer, w.r.t. its own input); 0 = off, pure "
                        "NLL. Generalises the single-net penalty "
                        "dev/bend_layer_check.py's diagnosis first targeted, "
                        "after that version fixed one leader but a re-run "
                        "found the R_s estimator's next-worst leader's "
                        "steepness in a DIFFERENT layer's net entirely (see "
                        "bulk_jacobian_penalty).")
    p.add_argument("--self-jac-weight", type=float, default=0.0,
                   help="Weight of the self-sample smoothness penalty: same "
                        "bulk_jacobian_penalty term as --jac-weight, but evaluated "
                        "on points drawn from the model's OWN current distribution "
                        "each step rather than real training-catalog points. "
                        "Targets regions the training catalog doesn't cover but "
                        "the flow itself visits -- see "
                        "[[health-gate-every-stage-and-track-jobs]].")
    p.add_argument("--self-jac-samples", type=int, default=512,
                   help="Batch size for the self-sample penalty (--self-jac-weight).")
    p.add_argument("--tail-weight", type=float, default=1.0,
                   help="weight of tail_monotone_penalty: the |e| marginal must "
                        "fall monotonically to 0 between the data's max |e| and E_MAX")
    p.add_argument("--tail-samples", type=int, default=1024)
    p.add_argument("--spin0-tail-weight", type=float, default=1.0,
                   help="weight of spin0_tail_penalty: no mass past twice the data's spin-0 chart envelope "
                        "(the base-corner runaway that overflowed the chart, 2026-10-31)")
    p.add_argument("--fold-weight", type=float, default=0.0,
                   help="weight of fold_penalty: the free bend's (--mono-bend 0) fold barrier, zero unless "
                        "1 + 2 q dh/dq < 0.2 (2026-12-16; the continuous replacement for the capped mono basis)")
    p.add_argument("--fold-noise", type=float, default=0.0,
                   help="fold barrier points get N(0, FOLD_NOISE x the template's own covariance) noise first, so the "
                        "barrier covers where noisy targets' moments land (2026-12-17; DES targets: 13.94)")
    p.add_argument("--template-cut", type=float, nargs=2, default=[1200.0, 1.5], metavar=("MF", "MRMF"),
                   help="censor templates with measured Mf < MF or Mr/Mf < MRMF (log_p_unselected); "
                        "MUST match across bulk/shear/centroid")
    p.add_argument("--cut-samples", type=int, default=4096,
                   help="model draws per step for --template-cut's log P(unselected)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--ema", type=float, default=0.9995,
                   help="EMA decay of the trained params (0 = return the last "
                        "iterate); e.g. 0.9995 averages over the last ~2k steps")
    p.add_argument("--flux-sas", type=_flux_sas, default=None,
                   help="fitted sinh-arcsinh warp of the flux axis as \"mu,sig,a,b\"; omit for the plain log10 this chart has always used. Gaussianises log10 Mf (skew 1.78 -> 0 on bulgedisc_v2). MUST match across bulk/shear/centroid/bias or the charts disagree.")
    p.add_argument("--chart-from", default=None,
                   help="load the RawMomentStandardize mean/std from this "
                        "already-trained flow instead of the fresh "
                        "data-derived init, before training. Meant to pair "
                        "with --jac-weight, which freezes the chart entirely: "
                        "freezing it at its untrained init (rather than a "
                        "value close to what full NLL training would "
                        "converge to) starves the rest of the architecture "
                        "of the scaling it needs and can push the spin-2 "
                        "bend layer's log-det past its log1p(2 q dh) domain "
                        "for points a normally-trained chart never reaches "
                        "-- found when a first --jac-weight run without this "
                        "produced exactly that at one held-out point.")
    p.add_argument("--out", default="plots/bulk_corner.png")
    add_net_args(p)
    a = p.parse_args()
    # 2026-11-06: the settled recipe is the default (FINAL_VALIDATION_RESULTS.md 5.21); "--template-cut 0 0" turns the cut off.
    a.template_cut = a.template_cut if a.template_cut and any(a.template_cut) else None
    if a.mode == "train" and a.net_mono_bend is None:
        a.net_mono_bend = 1   # settled: the monotone spin-2 bend (--mono-bend 0: the free bend)

    m = load_moments(a.data)
    m_train, m_val = _split(m)
    cov_train, cov_val = _split(load_cov(a.data)) if a.template_cut else (None, None)
    key = jr.key(a.seed)
    k_build, k_train, k_sample = jr.split(key, 3)
    net = merged_net_kw(a, None if a.mode == "train" else a.flow)   # bulk sizes are never inherited
    flow = build_flow(k_build, m_train, flux_sas=a.flux_sas, **net)
    if a.chart_from:   # only the chart is copied, so the source may have other net sizes
        src = eqx.tree_deserialise_leaves(a.chart_from, build_flow(
            k_build, m_train, flux_sas=a.flux_sas, **net_kw(a.chart_from)))
        flow = eqx.tree_at(lambda f: chart_of(f), flow, replace=chart_of(src))

    if a.mode == "train":
        flow = train(flow, m_train, k_train, steps=a.steps, batch=a.batch,
                     lr=a.lr, jac_weight=a.jac_weight, ema=a.ema,
                     self_jac_weight=a.self_jac_weight,
                     self_jac_samples=a.self_jac_samples,
                     tail_weight=a.tail_weight, tail_samples=a.tail_samples, cut_samples=a.cut_samples,
                     m_val=m_val if a.converge else None, check_every=a.check_every,
                     cut=a.template_cut, cov_train=cov_train, cov_val=cov_val,
                     spin0_tail_weight=a.spin0_tail_weight, fold_weight=a.fold_weight, fold_noise=a.fold_noise)
        mv = m_val[selected(m_val, a.template_cut)] if a.template_cut else m_val
        msg = ""
        if a.template_cut:   # selected fraction: flow vs data, at the val rows' own covariances
            t_, c_ = noise_scale(cov_val)
            p_flow = 1.0 - np.exp(np.asarray(log_p_unselected(flow, jr.key(98), 65536, a.template_cut,
                                                             jnp.asarray(t_), c_))).mean()
            msg = (f" (kept rows); selected fraction flow {p_flow:.4f} vs data "
                   f"{float(np.mean(sel_prob(jnp.asarray(m_val), jnp.asarray(cov_val), a.template_cut))):.4f}")
        print(f"val nll {-jnp.mean(flow.log_prob(jnp.asarray(mv))):.4f}" + msg)
        eqx.tree_serialise_leaves(a.flow, flow)
        save_net_kw(a.flow, net)
        print(f"wrote {a.flow}" + (f" (net sizes {net})" if net else ""))
        return

    import matplotlib
    matplotlib.use("Agg")
    import corner
    import matplotlib.pyplot as plt

    flow = eqx.tree_deserialise_leaves(a.flow, flow)
    d = to_coords(m)
    s = to_coords(np.asarray(flow.sample(k_sample, (len(m),))))

    # Percentile ranges from the DATA so both sets share axes even if the flow
    # puts mass somewhere the data has none -- that mismatch is the thing to see.
    plot_range = [np.percentile(d[:, i], [0.05, 99.95]) for i in range(5)]
    # Zoom out on the three spin-0 axes: all are bounded by the population's own
    # cuts, so padding puts the point-source line and the empty margin beyond each
    # edge in frame -- that is where a flow leaking mass off the support shows up.
    for i in (0, 1, 2):
        plot_range[i] += 0.25 * np.ptp(plot_range[i]) * np.array([-1.0, 1.0])
    plot_range = [tuple(r) for r in plot_range]
    style = dict(labels=COORD_LABELS, bins=500, range=plot_range, smooth=5.0,
                 plot_density=False, plot_contours=True, fill_contours=False,
                 label_kwargs={"fontsize": LABEL_FONTSIZE})

    fig = plt.figure(figsize=(16, 16))
    corner.corner(d, fig=fig, color="tab:blue", plot_datapoints=True, smooth1d=1.0,
                  hist_kwargs={"label": "imsims moments"}, **style)
    corner.corner(s, fig=fig, color="tab:orange", plot_datapoints=False,
                  hist_kwargs={"label": "Prior flow"}, **style)

    # corner lays the panels out row-major in an N x N grid, so panel (i, j)
    # is axes[i*N + j] and only j <= i exists.  Derive the reference-line
    # positions from that rather than hard-coding indices for one N.
    n_c = len(COORD_LABELS)
    axs = fig.axes

    def mark(coord, value, **kw):
        """Draw `value` on every panel where `coord` is an axis."""
        for row in range(n_c):
            for col in range(row + 1):
                ax = axs[row * n_c + col]
                if col == coord:
                    ax.axvline(value, lw=1, color="tab:red", zorder=500, **kw)
                    kw = {}          # label once
                elif row == coord and row != col:
                    ax.axhline(value, lw=1, color="tab:red", zorder=500)

    mark(1, POINT_SOURCE, label="Point source")   # Mr/Mf unresolved ceiling
    mark(3, 0.0)                                  # M1/Mr
    mark(4, 0.0)                                  # M2/Mr
    axs[n_c + 1].legend(bbox_to_anchor=(0.0, 1.0), loc="lower left", fontsize=16)
    for ax in axs:
        ax.tick_params(axis="both", which="major", labelsize=TICK_LABELSIZE)

    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
