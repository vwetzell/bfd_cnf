"""
models/bijections.py
====================
Custom flowjax bijection classes used in the bfd_cnf normalizing-flow model:

  - RawMomentStandardize   — transforms raw moments to standardized coordinates
  - BoundedAffine          — affine bijection with bounded scale parameter
  - Spin0AutoregressiveLayer / Spin2CouplingLayer / EquivariantAutoregressiveLayer
  - ExplicitPolyLast / SigmaXCouplingLayer / EarlyChain
  - new_masked_autoregressive_flow

Helper functions: _bounded_log_scale, _bounded_scale, _inv_bounded_scale,
make_lower_tri_index, lower_tri_flat, _raw2std_jacobian_single_jax,
propagate_cov_to_std_jax.
"""

from __future__ import annotations

import os

from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import jax.nn as jnn
import jax.random as jr
import numpy as np
import equinox as eqx
from flowjax.bijections import AbstractBijection, Chain, Invert, Permute
from flowjax.distributions import AbstractDistribution, Transformed
from flowjax.utils import arraylike_to_array
from jaxtyping import Array, ArrayLike, Shaped
from paramax import Parameterize, AbstractUnwrappable, non_trainable, unwrap

# Mr/Mf ceiling: a point source, i.e. the PSF itself.  Anything at or above it
# is unresolved and carries no shape information.  It lives here rather than in
# `bulk` because `RawMomentStandardize` makes it a hard support boundary and
# `bulk` imports this module, not the other way round; `bulk.POINT_SOURCE`
# re-exports it.
#
# THIS IS A PROPERTY OF THE WEIGHT FUNCTION and must be recomputed whenever the
# weight changes -- it is sum(W k^2)/sum(W) over the k grid.  It was 3.976167
# for Harris's coefficients and stayed at that value through the switch to
# Nuttall's, whose true ceiling is 3.909604: stale by 1.7%.  That is not
# cosmetic.  The whole point of slot 1's logit is to put the support boundary
# at infinity so the density vanishes there on its own; with the ceiling set too
# high the real boundary lands at a FINITE logit (4.07 for the Nuttall
# catalogs, whose moments top out at Mr/Mf = 3.8925), i.e. an interior cliff the
# flow has to learn instead of one the chart handles for free.  It also made the
# "nothing lies above the ceiling" check vacuous.  3.692575 is the value for the
# second-order-safe window now in bfd/weightfunction.py.
# BFD_POINT_SOURCE overrides it for catalogs measured with another window (BFD_WEIGHT=harris, dev/desv_harris.sh).
# 2026-11-06: default = the current window (bfd [0.34, 0.4825, 0.16, 0.0175], kmax sqrt(1.28) pi/sigma) -- every current
# catalog; was 3.692575 (the 10-20 window).  Catalogs and flows record theirs (check_point_source).
POINT_SOURCE = float(os.environ.get("BFD_POINT_SOURCE", 3.901137))

# Mc/Mr ceiling, by the identical argument: a point source has Itilde/T = 1
# everywhere, so its moments are the pure weight moments and
# sum(W k^4)/sum(W k^2) is the point-source value of Mc/Mr, exactly as
# sum(W k^2)/sum(W) is the point-source value of Mr/Mf above.  Any extended
# galaxy has a positive, decreasing Itilde/T that downweights high k more than
# low k, so Mc/Mr sits strictly below this the same way Mr/Mf sits strictly
# below POINT_SOURCE -- verified on both catalogs (bulgedisc tops out at
# 6.6365, gauss2 at 6.5110).
#
# THIS IS A PROPERTY OF THE WEIGHT FUNCTION and must be recomputed whenever
# the weight changes, same as POINT_SOURCE above -- see that comment for what
# happens when it goes stale.
# BFD_POINT_SOURCE_MC overrides it like BFD_POINT_SOURCE: bfd's old Harris window (BFD_WEIGHT=harris) gives 7.291729
# (bfd MomentCalculator on a unit deconvolved point source, 2026-10-22).  Left at 6.662 it put 27.5% of the Harris
# templates outside the support bias.py imposes on its draws -- the compact end, Mr/Mf 3.2-3.5.
POINT_SOURCE_MC = float(os.environ.get("BFD_POINT_SOURCE_MC", 7.100407))   # 2026-11-06: was 6.662089 (10-20 window)
_PS_WARNED = set()


def check_point_source(stored, where):
    """`stored` = (Mr/Mf, Mc/Mr) point-source ceilings that a catalog (FITS header PSRC, PSRC_MC) or a flow (sidecar
    "point_source") was made with; this process's POINT_SOURCE / POINT_SOURCE_MC must equal them (2026-11-06).  A stale
    ceiling silently moves the chart's support boundary (FINAL_VALIDATION_RESULTS.md: R_s 2.7 instead of 0.1), so a
    mismatch raises; files written before the stamp (stored None) warn once."""
    if stored is None:
        if where not in _PS_WARNED:
            _PS_WARNED.add(where)
            print(f"WARNING: {where} records no point-source constants; assuming {POINT_SOURCE} / {POINT_SOURCE_MC}")
        return
    ps, mc = (float(x) for x in stored)
    if abs(ps / POINT_SOURCE - 1) > 1e-6 or abs(mc / POINT_SOURCE_MC - 1) > 1e-6:
        raise ValueError(f"{where} was made with point-source constants {ps:.6f} / {mc:.6f}, this process uses "
                         f"{POINT_SOURCE} / {POINT_SOURCE_MC}: export BFD_POINT_SOURCE={ps:.6f} BFD_POINT_SOURCE_MC={mc:.6f}")

# ---------------------------------------------------------------------------
# Concentration slot: Phi(r) = Mc/Mf of the isotropic Gaussian galaxy with
# Mr/Mf = r under the real (Blackman-Harris) weight.  For galaxy size tau,
# r = -2 L'(tau) and Phi = r^2 + 4 L''(tau), L = log A(tau).
#
# RULE: the chart is ANALYTIC -- no Newton solves.  The r -> tau inversion is
# done OFFLINE by `dev/fit_concentration_phi.py`, which fits 4 L''(tau(r)) by a
# degree-16 Chebyshev series on [_PHI_LO, _PHI_HI] (max error 3e-9, below
# float32).  Rerun it whenever the weight changes, like POINT_SOURCE.
# Past the ceiling tau is 0, so Phi = r^2 + 4 L''(0): continuous, and what the
# old Newton solve (tau floored) returned there too.
_PHI_LO = 0.2
_PHI_HI = 3.692575   # fit domain = the OLD (pre-10-20) window's ceiling; phi mode only reads pre-10-19 (old-window) checkpoints
_PHI_CHEB = np.array([4.5535647081633162, 5.6005110376959966, 0.956236998073689, -0.14122608159490377, -0.007261380903319817, 0.0034690538586551476, 7.7046442306933833e-06, -0.00018173476469048394, 2.2440947079721744e-05, 1.0732984557210446e-05, -3.8327364567307496e-06, -3.0069210082646145e-07, 4.7020234064157572e-07, -7.6094934123922515e-08, -3.735577602317745e-08, 1.9762318992030473e-08, -7.4780762313491637e-10])
_PHI_AT_PS = float(np.polynomial.chebyshev.Chebyshev(_PHI_CHEB, domain=[_PHI_LO, _PHI_HI])(_PHI_HI))


def concentration_phi(r):
    """Phi(r) = Mc/Mf for an isotropic Gaussian galaxy with Mr/Mf = r (see above)."""
    r = jnp.asarray(r)
    t = (2.0 * jnp.minimum(r, _PHI_HI) - (_PHI_HI + _PHI_LO)) / (_PHI_HI - _PHI_LO)
    # Clenshaw recurrence: analytic, differentiable, any shape/dtype.
    b1 = b2 = jnp.zeros_like(t)
    for c in _PHI_CHEB[:0:-1]:
        b1, b2 = 2.0 * t * b1 - b2 + c, b1
    lpp4 = t * b1 - b2 + _PHI_CHEB[0]
    return r * r + jnp.where(r < _PHI_HI, lpp4, _PHI_AT_PS)


_SPIN2_SERIES_EPS = 1e-4


def _atanh_over_rho(rho):
    """``atanh(rho)/rho``, safe at ``rho == 0``.

    Never evaluates ``arctanh`` AT the value that would divide 0/0, even on
    the branch `jnp.where` discards -- `jax.grad` differentiates both
    branches of a `where`, so an unmasked `arctanh(rho) / rho` would still
    produce a NaN gradient at `rho = 0` despite never being SELECTED.  Series
    to O(rho^4): ``atanh(rho)/rho = 1 + rho^2/3 + rho^4/5 + O(rho^6)``.
    """
    small = jnp.abs(rho) < _SPIN2_SERIES_EPS
    safe_rho = jnp.where(small, 1.0, rho)
    exact = jnp.arctanh(safe_rho) / safe_rho
    series = 1.0 + rho ** 2 / 3.0 + rho ** 4 / 5.0
    return jnp.where(small, series, exact)


def _tanh_over_s(s):
    """``tanh(s)/s``, safe at ``s == 0`` -- see `_atanh_over_rho`, same
    safe-where masking.  Series to O(s^4):
    ``tanh(s)/s = 1 - s^2/3 + 2*s^4/15 + O(s^6)``.

    float32 `jnp.tanh` saturates to exactly `1.0` for `|s|` as small as ~11
    (verified), not merely close to it -- `spin2_unbound` re-clips the
    RESULTING `(e1, e2)` after calling this (see its own comment), rather
    than trying to keep `tanh(s)` itself strictly below 1 here, since the
    final `ratio * w` multiply and the caller's `hypot` reintroduce their own
    rounding on top of whatever headroom a clip here would buy.
    """
    small = jnp.abs(s) < _SPIN2_SERIES_EPS
    safe_s = jnp.where(small, 1.0, s)
    exact = jnp.tanh(safe_s) / safe_s
    series = 1.0 - s ** 2 / 3.0 + 2.0 * s ** 4 / 15.0
    return jnp.where(small, series, exact)


#: Hard ceiling on the NOISELESS ellipticity |e| = hypot(M1, M2)/Mr (2026-09-30).
#: The chart maps |e| in [0, E_MAX) onto [0, inf), so no finite latent can reach
#: |e| = 1, where J = (Mr^2 - M1^2 - M2^2)/4 -> 0 and the paper model's 1/J weight
#: diverges.  Seed 2 of flows/cv2 put 2e-5 of its mass at |e| = 1.00000 (training
#: max 0.753) and that sliver alone halved R_s.  0.95 clears every training set
#: (max 0.8724, gauss2_fwd_g2v3) and caps 1/J at 1/(1 - E_MAX^2) ~ 10 x round.
#: BFD_LEGACY_CHART=1 restores the old |e| < 1 chart, for checkpoints written
#: before this (they carry no `e_max_tag` leaf, so they fail loudly otherwise).
E_MAX = 1.0 if os.environ.get("BFD_LEGACY_CHART") == "1" else 0.95

#: Chart slot 2 (2026-10-19, user): the dimensionless concentration Mc Mf / Mr^2 -- invariant under flux and
#: dilation (Mf ~ F, Mr ~ F s^2, Mc ~ F s^4), analytic, no fitted Phi.  BFD_MC_CHART=phi restores the old
#: Mc/Mr - Phi(Mr/Mf)/(Mr/Mf) slot for checkpoints written before this (they carry no `conc_tag` leaf).
MC_CHART_PHI = os.environ.get("BFD_MC_CHART") == "phi"


def conc_slot(Mf, Mr, Mc):
    """Chart slot 2, un-standardised (see MC_CHART_PHI)."""
    if MC_CHART_PHI:
        r = Mr / Mf
        return Mc / Mr - concentration_phi(r) / r
    return Mc * Mf / (Mr * Mr)


def conc_slot_inv(Mf, Mr, z2):
    """Mc from chart slot 2 (inverse of `conc_slot`)."""
    if MC_CHART_PHI:
        r = Mr / Mf
        return (z2 + concentration_phi(r) / r) * Mr
    return z2 * Mr * Mr / Mf


def spin2_bound(e1, e2):
    """Physical ellipticity ``(e1, e2) = (M1/Mr, M2/Mr)`` -> unbounded chart
    coordinate ``(w1, w2)``.

    ``rho = hypot(e1, e2)``; ``(w1, w2) = atanh(rho) * (e1, e2) / rho`` --
    identity in ANGLE, `atanh` in RADIUS, so it is rotation-equivariant (a
    scalar function of the modulus times the unit direction), matching every
    other spin-2 layer's equivariance requirement (see
    `RawMomentStandardize`'s "SYMMETRISED" docstring paragraph).

    This is the forward half of the fix for the 12%-of-draws physical-bound
    violation the bare-ratio chart allowed: see `spin2_unbound`, the actual
    enforcement point, for why a shared pair of functions rather than three
    independently-written copies matters -- this mirrors `_chart_spin0_jac`,
    which went stale in exactly this way (one call site's formula changed,
    the other two silently didn't) earlier this session.

    Legal to call with `rho >= 1` (a NOISY/measured ellipticity fed in by
    mistake): `rho` is clipped to `[0, 1 - 1e-7]` before `atanh` so this
    never produces `inf`/`nan`.  Real training data never approaches this
    (measured max `|e| = 0.8952` on one population) -- see
    `RawMomentStandardize`'s "POINT_SOURCE" docstring paragraph for the
    analogous existing clip on slot 1, and its "NOTE this makes the chart
    undefined..." paragraph for why this is legal at all: the flow only ever
    evaluates LATENT moments directly here, anything measured goes through
    `in_domain` first.
    """
    e1 = jnp.asarray(e1)
    e2 = jnp.asarray(e2)
    rho = jnp.hypot(e1, e2)
    rho = jnp.clip(rho, 0.0, E_MAX * (1.0 - 1e-7))
    # atanh(rho/E_MAX) * e/rho = atanh(r)/r * e/E_MAX with r = rho/E_MAX
    ratio = _atanh_over_rho(rho / E_MAX) / E_MAX
    return ratio * e1, ratio * e2


def spin2_unbound(w1, w2):
    """Inverse of `spin2_bound`.

    ``s = hypot(w1, w2)``; ``(e1, e2) = tanh(s) * (w1, w2) / s``.  This is
    the ACTUAL enforcement point for the hard physical bound
    `hypot(e1, e2) < 1`: `tanh` saturates strictly below 1 for any FINITE
    `s` MATHEMATICALLY, so no finite chart coordinate -- however large --
    can make the inverse map produce a point past the ceiling.  Verified
    finite out to `s ~ 1e6`.

    A final rescale below re-clips `hypot(e1, e2)` itself to at most
    `1 - 1e-6`, on top of the `tanh` above: `jnp.tanh` in float32 saturates
    to exactly `1.0` for `|s|` as small as ~11, and even the closed form's
    OWN `ratio * w` multiply plus this function's `hypot` reintroduce ~1 ULP
    of rounding on top of that -- both were observed to push `hypot(e1, e2)`
    fractionally past 1.0 (up to 1.0000001) on huge `|w|` without this.  The
    margin here is `1e-6`, ten times `spin2_bound`'s `1e-7` clip: a caller
    that recomputes `hypot(e1, e2)` with a DIFFERENT summation order (e.g.
    plain numpy rather than this function's own `jnp.hypot`) can differ from
    the value checked here by a few ULP, and `1e-6` was verified (not just
    argued) to survive that on a 5000-sample huge-`|w|` sweep where `1e-7`
    did not.  The rescale is a no-op (multiplies by 1.0) for any physical
    input; it only ever engages in the saturated regime this function exists
    to guard.
    """
    w1 = jnp.asarray(w1)
    w2 = jnp.asarray(w2)
    s = jnp.hypot(w1, w2)
    ratio = E_MAX * _tanh_over_s(s)
    e1, e2 = ratio * w1, ratio * w2
    rho_out = jnp.hypot(e1, e2)
    # Clamp the denominator AT the bound, not at 1e-30: same value, but at
    # rho = 0 the old tangent was c/(1e-30)^2 = inf (underflow), and
    # `jnp.minimum`'s JVP multiplies it by 0 -> NaN Jacobian at e = 0.
    rho_max = E_MAX * (1.0 - 1e-6)
    safety = jnp.minimum(1.0, rho_max / jnp.maximum(rho_out, rho_max))
    return e1 * safety, e2 * safety


def in_domain(m):
    """Rows whose raw moments the flow's chart can EVALUATE.

    With the bare-ratio chart this is only positivity of Mf and Mr: slots 1 and
    2 are `Mr/Mf` and `Mc/Mr`, which are finite for any positive denominator,
    and the log-det needs `log Mf` and `log Mr`.  There is deliberately no
    point-source ceiling here -- the chart must be able to represent moments
    past it, because noisy templates will land there.

    This is a NUMERIC domain, not a physical one.  For "where is the prior
    density nonzero", which is a different and stricter question, see
    :func:`in_support`.
    """
    # |e| < E_MAX without division: past it `spin2_bound` only clips, which
    # would hand a draw outside the prior's support a finite density.
    return ((m[..., 0] > 0) & (m[..., 1] > 0)
            & (m[..., 2] ** 2 + m[..., 3] ** 2 < (E_MAX * m[..., 1]) ** 2))


def in_support(m):
    """Rows inside the PHYSICAL support of the noiseless moment population.

    The integration variable in BFD's `int P(M|m) P(m|g) dm` is a NOISELESS
    template moment vector, so `P(m|g)` is identically zero wherever no
    noiseless galaxy can live.  That region is known analytically and is
    model-blind -- it follows from the positivity of the surface brightness
    against a known weight function, not from any galaxy model:

      * `Mf > 0`, `Mr > 0`;
      * `Mr/Mf < POINT_SOURCE` -- a point source is the SMALLEST an object can
        be, so it maximises the weighted k^2 moment per unit flux;
      * `Mc/Mr < POINT_SOURCE_MC` -- the same statement one k^2 higher.

    Both constants are the pure-weight-moment ratios of a delta convolved with
    the PSF, verified against `KBlackmanHarris`, and both hold on the v3
    noiseless catalog with margin (max 3.6835 vs 3.692575; 6.6488 vs 6.6621).

    This is what the flow's learned tails were approximating badly.  Imposing
    it explicitly costs nothing in accuracy -- 99.9% of out-of-support kernel
    draws were already being discarded as poisoned -- but it makes the boundary
    the PHYSICAL surface rather than wherever the flow's extrapolation happened
    to fall off a cliff, which is what the boundary term in `dP/dg` needs.

    Written without division so a row with `Mf <= 0` cannot produce a NaN that
    a downstream mask fails to stop.
    """
    Mf, Mr, Mc = m[..., 0], m[..., 1], m[..., 4]
    return ((Mf > 0) & (Mr > 0)
            & (Mr < POINT_SOURCE * Mf)
            & (Mc < POINT_SOURCE_MC * Mr))


def safe_point(m):
    """An in-domain stand-in for rows a mask will discard anyway.

    The chart is still EVALUATED on masked rows -- `jnp.where` evaluates both
    branches, and a NaN or an infinity in the discarded one still poisons the
    gradient -- so they need coordinates it can actually evaluate, at half of
    each point-source ceiling rather than merely below it.

    BOTH ceilings, and Mc last.  Clamping Mr DOWN raises Mc/Mr, so a row that
    only violated slot 1 comes out of the slot-1 clamp violating slot 2 --
    which is silent: the dummy's own derivative overflows, `jnp.where`
    multiplies it by zero, 0 * inf = NaN, and the caller discards the whole
    row.  That cost 18.9% of the noisy targets when `POINT_SOURCE_MC` was added
    without updating this function.

    The stand-in must satisfy :func:`in_support`, not merely :func:`in_domain`:
    once the prior carries an explicit support indicator, a dummy outside it
    gets `log p = -inf`, and `0 * -inf` is the same NaN this function exists to
    prevent.  Hence the ceilings are clamped here even though the chart itself
    no longer has them.
    """
    mf = jnp.maximum(m[..., 0], 1e-6)
    # Mr before Mc: clamping Mr DOWN raises Mc/Mr, so the concentration clamp
    # has to see the value Mr actually ends up with.
    mr = jnp.clip(m[..., 1], 1e-6, 0.5 * POINT_SOURCE * mf)
    mc = jnp.minimum(m[..., 4], 0.5 * POINT_SOURCE_MC * mr)
    # |e| to at most E_MAX/2 (in_domain's ceiling), against the clamped Mr.
    e = jnp.hypot(m[..., 2], m[..., 3])
    k = jnp.minimum(1.0, 0.5 * E_MAX * mr / jnp.maximum(e, 1e-30))
    return (m.at[..., 0].set(mf).at[..., 1].set(mr).at[..., 4].set(mc)
            .at[..., 2].multiply(k).at[..., 3].multiply(k))


# ---------------------------------------------------------------------------
# Bounded-scale helpers
# ---------------------------------------------------------------------------


#: Conditioner inputs are soft-clipped to +-this before reaching an MLP.  The
#: converged v3 bulk flow's largest conditioner input on real data is 10.1
#: (p99 = 4.4), so 20 is a no-op in-distribution: the p=6 clip below is within
#: 0.3% of the identity out to |u| = 10.
_COND_MAX = 20.0


def _soft_clip(u: jax.Array, bound: float = _COND_MAX) -> jax.Array:
    """Smoothly saturate ``u`` to ``(-bound, bound)``, near-identity inside.

    ``u / (1 + (u/bound)**6)**(1/6)``: within 0.3% of ``u`` for
    ``|u| < bound/2``, and flat to within 0.1% of ``bound`` by ``|u| = 2 bound``.

    This is what gives the flow LINEAR TAILS.  Without it, a coordinate a little
    outside the training envelope drives a conditioner MLP linearly, its
    ``_bounded_log_scale`` pins at ``max_scale``, and the resulting coordinate
    feeds the next layer's conditioner -- a runaway that took conditioner inputs
    to 6e5 and ``log p`` to -1e5 only 0.1 past the data.  With the inputs
    clipped, every ``loc`` and ``log_scale`` goes CONSTANT out there, so each
    layer degenerates to a plain affine map and the density's tail is Gaussian.

    Smooth rather than a hard ``clip`` because the score (and hence Q and R) is
    evaluated at targets that sit near the envelope, and a kink there would show
    up as a discontinuity in the shear response.
    """
    t = u / bound
    # Past |t| = 4 the closed form is within 1e-4 of the asymptote while t**6
    # overflows float32 for the 1e5-sized inputs this exists to tame, so branch.
    big = jnp.abs(t) > 4.0
    safe = jnp.where(big, 0.0, t)
    smooth = safe / (1.0 + safe ** 6) ** (1.0 / 6.0)
    return bound * jnp.where(big, jnp.sign(t) * (1.0 - 1e-4), smooth)


def _bounded_scale(u: jax.Array, min_scale: float, max_scale: float) -> jax.Array:
    """Map an unconstrained parameter to a bounded scale via sigmoid.

    Parameters
    ----------
    u : jax.Array
        Unconstrained parameter.
    min_scale : float
        Lower bound of the output range.
    max_scale : float
        Upper bound of the output range.

    Returns
    -------
    jax.Array
        Constrained scale in ``(min_scale, max_scale)``.
    """
    return min_scale + (max_scale - min_scale) * jnn.sigmoid(u)


def _inv_bounded_scale(s: jax.Array, min_scale: float, max_scale: float) -> jax.Array:
    """Inverse of :func:`_bounded_scale`; maps a constrained scale to unconstrained space.

    Parameters
    ----------
    s : jax.Array
        Constrained scale value in ``(min_scale, max_scale)``.
    min_scale : float
        Lower bound of the constrained range.
    max_scale : float
        Upper bound of the constrained range.

    Returns
    -------
    jax.Array
        Unconstrained parameter ``u`` such that ``_bounded_scale(u) ≈ s``.
    """
    s = (s - min_scale) / (max_scale - min_scale)
    s = jnp.clip(s, 1e-6, 1 - 1e-6)
    return jnp.log(s) - jnp.log1p(-s)


def _bounded_log_scale(
    u: jax.Array, min_scale: float = 1e-2, max_scale: float = 100.0
) -> jax.Array:
    """Map an unconstrained parameter to a log-scale bounded between log(min) and log(max).

    Parameters
    ----------
    u : jax.Array
        Unconstrained parameter.
    min_scale : float, optional
        Minimum allowed scale value.  Default is ``1e-2``.
    max_scale : float, optional
        Maximum allowed scale value.  Default is 100.

    Returns
    -------
    jax.Array
        Log-scale value in ``(log(min_scale), log(max_scale))``.
    """
    log_min = jnp.log(min_scale)
    log_max = jnp.log(max_scale)
    return log_min + (log_max - log_min) * jax.nn.sigmoid(u)


# ---------------------------------------------------------------------------
# Lower-triangular index helpers
# ---------------------------------------------------------------------------


def make_lower_tri_index(D: int) -> tuple[jax.Array, jax.Array]:
    """Return row and column indices of all lower-triangular elements of a D×D matrix.

    Parameters
    ----------
    D : int
        Matrix dimension.

    Returns
    -------
    tuple of jax.Array
        ``(row_indices, col_indices)`` of length ``D*(D+1)//2``.
    """
    mask = jnp.tril(jnp.ones((D, D), dtype=bool))
    return jnp.where(mask)


def lower_tri_flat(L: jax.Array, r_idx: jax.Array, c_idx: jax.Array) -> jax.Array:
    """Extract lower-triangular elements from a batch of matrices.

    Parameters
    ----------
    L : jax.Array, shape (..., D, D)
        Batch of matrices.
    r_idx : jax.Array, shape (K,)
        Row indices of the lower-triangular elements.
    c_idx : jax.Array, shape (K,)
        Column indices of the lower-triangular elements.

    Returns
    -------
    jax.Array, shape (..., K)
        Flattened lower-triangular values.
    """
    return L[..., r_idx, c_idx]


# ---------------------------------------------------------------------------
# Jacobian helpers for raw → standardized coordinate change
# ---------------------------------------------------------------------------


def _raw2std_jacobian_single_jax(
    raw_moments: jax.Array, std_scales: jax.Array
) -> jax.Array:
    """Compute the Jacobian matrix of the raw-to-standardised coordinate transform.

    The transform is
    ``z = [(log10 Mf - mean[0])/s[0],  (Mr/Mf - mean[1])/s[1],
           (M1/Mr - mean[2])/s[2],      (M2/Mr - mean[3])/s[3]]``
    and this function returns ``J = diag(1/s) @ dz0/dx``.

    Parameters
    ----------
    raw_moments : jax.Array, shape (4,)
        Raw moments ``[Mf, Mr, M1, M2]``.
    std_scales : jax.Array, shape (4,)
        Standardisation scales (``raw2standard.std``).

    Returns
    -------
    jax.Array, shape (4, 4)
        Jacobian ``dz/dx`` incorporating the standardisation scaling.
    """
    Mf = raw_moments[0]
    Mr = raw_moments[1]
    M1 = raw_moments[2]
    M2 = raw_moments[3]
    log10 = jnp.log(10.0)
    z = 0.0

    J = jnp.array(
        [
            [1.0 / (Mf * log10), z, z, z],
            [-Mr / Mf**2, 1.0 / Mf, z, z],
            [z, -M1 / Mr**2, 1.0 / Mr, z],
            [z, -M2 / Mr**2, z, 1.0 / Mr],
        ]
    )
    S = jnp.diag(1.0 / std_scales)
    return S @ J


def propagate_cov_to_std_jax(
    C_raw: jax.Array,
    raw_moments: jax.Array,
    std_scales: jax.Array,
) -> jax.Array:
    """Propagate a raw-moment covariance to standardised coordinates.

    Applies a first- plus second-order Jacobian correction, following the
    same formula as :func:`~bfd_cnf.data.transform_dataset_to_standard`.

    Parameters
    ----------
    C_raw : jax.Array, shape (4, 4)
        Covariance matrix in raw moment space.
    raw_moments : jax.Array, shape (4,)
        Raw moments ``[Mf, Mr, M1, M2]`` at which to evaluate the Jacobian.
    std_scales : jax.Array, shape (4,)
        Standardisation scales (``raw2standard.std``).

    Returns
    -------
    jax.Array, shape (4, 4)
        Covariance matrix in standardised coordinates (first + second order).
    """
    Mf = raw_moments[0]
    Mr = raw_moments[1]
    M1 = raw_moments[2]
    M2 = raw_moments[3]
    log10 = jnp.log(10.0)
    z = 0.0

    A = _raw2std_jacobian_single_jax(raw_moments, std_scales)
    Sigma1 = A @ C_raw @ A.T

    def row4(a, b, c, d):
        return jnp.array([a, b, c, d])

    H0 = jnp.stack(
        [
            row4(-1.0 / (Mf**2 * log10), z, z, z),
            row4(z, z, z, z),
            row4(z, z, z, z),
            row4(z, z, z, z),
        ]
    )
    H1 = jnp.stack(
        [
            row4(2.0 * Mr / Mf**3, -1.0 / Mf**2, z, z),
            row4(-1.0 / Mf**2, z, z, z),
            row4(z, z, z, z),
            row4(z, z, z, z),
        ]
    )
    H2 = jnp.stack(
        [
            row4(z, z, z, z),
            row4(z, 2.0 * M1 / Mr**3, -1.0 / Mr**2, z),
            row4(z, -1.0 / Mr**2, z, z),
            row4(z, z, z, z),
        ]
    )
    H3 = jnp.stack(
        [
            row4(z, z, z, z),
            row4(z, 2.0 * M2 / Mr**3, z, -1.0 / Mr**2),
            row4(z, z, z, z),
            row4(z, -1.0 / Mr**2, z, z),
        ]
    )
    H = jnp.stack([H0, H1, H2, H3], axis=0)

    def sigma2_element(i, j):
        return 0.5 * jnp.trace(H[i] @ C_raw @ H[j] @ C_raw)

    # Compute full Sigma2 matrix
    idx = jnp.arange(4)
    ii, jj = jnp.meshgrid(idx, idx, indexing="ij")
    Sigma2 = jax.vmap(jax.vmap(sigma2_element))(ii, jj)

    S = jnp.diag(1.0 / std_scales)
    Sigma2_std = S @ Sigma2 @ S
    return Sigma1 + Sigma2_std


# ---------------------------------------------------------------------------
# RawMomentStandardize
# ---------------------------------------------------------------------------


def sas(x, p):
    """sinh-arcsinh warp of the flux coordinate.  `p = (mu, sig, a, b)`.

    `log10 Mf` is the one badly non-Gaussian chart axis on a realistic
    population -- skew 1.775 and excess kurtosis 3.807 on bulgedisc_v2, against
    0.01 and 0.01 for gauss2, which the same stack fits cleanly.  The cause is a
    hard detection cut (Mf >= 300 exactly) with a power-law tail above, and the
    strain shows up as a bulk score that rings at 0.65 noise sigma where the
    true prior's turns over every 2.4 (HANDOFF.md, 2026-08-29).

    This is the two-parameter Jones-Pewsey family on the centred coordinate
    `w = (x - mu)/sig`.  It zeroes skew AND kurtosis exactly, is C-infinity,
    monotone for `b > 0`, inverts in closed form, and -- unlike a Box-Cox power
    with lambda < 0 -- stays UNBOUNDED, so it invents no support edge at the
    bright end where there is no physics.  It does not reach a quantile
    transform (Anderson-Darling 144 against 919 now and 0.15 for the rank map):
    no smooth two-parameter family Gaussianises a truncation.  It is the cheap
    test of whether the chart is what makes the score ring.

    `p = None` is the identity, which is the default everywhere, so every
    checkpoint written before this existed still means what it used to.
    """
    mu, sig, a, b = p
    return jnp.sinh((jnp.arcsinh((x - mu) / sig) - a) / b)


def sas_inv(y, p):
    """Inverse of `sas`, in closed form."""
    mu, sig, a, b = p
    return mu + sig * jnp.sinh(b * jnp.arcsinh(y) + a)


def sas_log_deriv(x, p):
    """log dS/dx, for the chart's log-det."""
    mu, sig, a, b = p
    w = (x - mu) / sig
    return (jnp.log(jnp.cosh((jnp.arcsinh(w) - a) / b))
            - jnp.log(b) - 0.5 * jnp.log1p(w ** 2) - jnp.log(sig))


class RawMomentStandardize(AbstractBijection):
    """
    Raw x = [Mf, Mr, M1, M2, Mc]   (bfd's even-moment order)
    Transformed z0 = [log10(Mf), Mr/Mf, Mc Mf/Mr^2, w1, w2]   (slot 2: `conc_slot`; the paragraph below on
    Mc/Mr - Phi(Mr/Mf)/(Mr/Mf) describes the BFD_MC_CHART=phi legacy slot)
    where (w1, w2) = spin2_bound(M1/Mr, M2/Mr) is the bounded radial
    reparameterisation of the raw ellipticity described below, not the bare
    ratio.
    Then standardized: z = (z0 - mean) / std

    Slot 1 carries the point-source ceiling `r* = POINT_SOURCE` as a HARD
    boundary: `Mr/Mf` is the galaxy's size in units of the PSF's, and `r*` is
    the PSF itself, so the true density is exactly zero at and above it.  With
    the bare ratio the flow had no way to know that and duly leaked mass past
    the edge, which is a wrong SCORE in the region every noisy target's
    convolution integral reaches through.  The logit closes the support by
    construction, at the cost of stretching the top of the population -- if
    that stretch turns out to cost more resolution than the closure buys,
    the map to try next is gentler (a power, or `-log(1 - r/r*)`), not absent.

    Slot 2 is `Mc/Mr - Phi(Mr/Mf)/(Mr/Mf)`, not the bare ratio, where `Phi(r)`
    (`concentration_phi` above) is the EXACT Mc/Mf an isotropic Gaussian
    galaxy of Mr/Mf = r would have under the real weight kernel (Blackman-
    Harris, `KBlackmanHarris`'s coefficients, via a fixed 64-point
    Gauss-Legendre quadrature -- see `concentration_phi`'s own comment for the
    derivation).  This supersedes the earlier Gaussian-WEIGHT shortcut
    `Mc/Mr = 2*(Mr/Mf)`, which was only exact for a Gaussian weight of any
    width and was off by ~10% at the point-source ceiling against the real
    kernel (it predicted `Mc/Mr|ps = 2*POINT_SOURCE = 7.385` against the true
    `POINT_SOURCE_MC = 6.662`).  `Phi` removes that mismatch by construction:
    at `r = POINT_SOURCE`, `Phi(r)/r = POINT_SOURCE_MC` exactly (the tau -> 0
    limit of the same derivation that gives `POINT_SOURCE`/`POINT_SOURCE_MC`
    their values).  Like the shortcut it replaces, this removes the dominant
    near-degenerate correlation between slots 1 and 2 that the bare-ratio
    chart left for the coupling layers to learn -- see the corner plot in
    `dev/leader_corner_plot.py`, where the templates trace a thin ridge from
    the bulk to the point-source corner in (Mr/Mf, Mc/Mr).  `POINT_SOURCE_MC`
    is therefore still no longer a simple bound on this slot alone (it is now
    the curve `z0_2 = POINT_SOURCE_MC - Phi(Mr/Mf)/(Mr/Mf)`, which vanishes at
    `Mr/Mf = POINT_SOURCE`); nothing here enforces it as a boundary -- see
    slot 1's note above, which already applies (this chart has no logit
    closure on either slot, just the affine standardisation below).

    NOTE this makes the chart undefined for `Mr/Mf >= r*` or `Mc/Mr >= rc*`,
    which real NOISY moments do reach (~1.8% of the deep targets for slot 1).
    That is legal only because the flow is the density of the LATENT moment: a
    noisy M never enters `log_prob` directly, only through
    `P(M) = INT dm P(m) L(M-m)`, whose draws are latent points.  Anything
    evaluating the flow at measured moments must mask on `in_domain` first --
    see `in_domain` above.

    The transformed order groups the three SPIN-0 coordinates first (0, 1, 2)
    and the spin-2 pair last (3, 4); the equivariant layers and the
    permutations between them rely on that split.  Mc/Mr carries the same units
    as Mr/Mf (both are k^2), so the two size-like coordinates share a scale.

    Slots 3, 4 carry a HARD boundary of their own: raw ellipticity
    `(e1, e2) = (M1/Mr, M2/Mr)` satisfies `hypot(e1, e2) < 1` by the same
    weight-kernel positivity argument as slot 1's `r*` ceiling (a provable
    bound, not a fitted one).  Rather than the bare ratio, slots 3 and 4 are
    `spin2_bound(e1, e2)` -- identity in angle, `atanh` in modulus -- whose
    inverse `spin2_unbound` GUARANTEES `hypot(e1, e2) < 1` for any finite
    chart coordinate, by construction (`tanh` saturates strictly below 1).
    Unlike slot 1's logit, this closes the boundary WITHOUT stretching the
    chart in angle, since the map is a scalar function of the modulus alone
    -- exactly the rotation-equivariance every other spin-2 layer already
    has (see "SYMMETRISED" below).  See `spin2_bound`/`spin2_unbound`'s own
    docstrings for the full derivation; they are shared with `models/shear.py`
    and `models/centroid.py` so the three call sites cannot independently
    drift apart the way `_chart_spin0_jac` once did.

    The spin-2 standardisation is SYMMETRISED (`_effective`), which is what
    keeps the whole stack isotropic.  Every other layer already is -- `Permute`
    never touches slots 3 and 4, `Spin0AutoregressiveLayer` never reads them,
    `Spin2CouplingLayer` applies one shared scale to both, the base is
    isotropic, and `ShearResponse` is spin-covariant by construction -- so a
    per-coordinate mean and std here is the only thing in the flow that can
    pick out a direction on the sky.  It is not a harmless initialisation
    either: `Spin2CouplingLayer` has no location parameter, so the flow's spin-2
    mean is ENTIRELY this `mean[3:]`, and `bulk.train` hands both slots to Adam
    independently.  Left free, they fit the training sample's shape-noise mean
    (~1e-4 in M1/Mr at 90k galaxies) and a spurious axis ratio (~5e-3), and a
    prior with a preferred direction reads out as additive shear bias.
    """

    mean: jax.Array
    std: jax.Array
    # Static: a fixed reparameterisation of the flux axis, not a fitted leaf.
    # `None` (the default) is the plain log10 this chart has always used.
    flux_sas: tuple | None = eqx.field(static=True, default=None)
    # Checkpoint tag for the E_MAX chart: an int leaf (never trained), absent
    # (None) in legacy mode, so an old checkpoint cannot load into the new chart.
    e_max_tag: jax.Array | None = None
    # Same for the Mc Mf / Mr^2 slot (`conc_slot`): absent in BFD_MC_CHART=phi mode.
    conc_tag: jax.Array | None = None

    def __init__(self, mean=None, std=None, flux_sas=None):
        self.flux_sas = None if flux_sas is None else tuple(
            float(v) for v in flux_sas)
        self.e_max_tag = None if E_MAX == 1.0 else jnp.array(round(E_MAX * 1e4), jnp.int32)
        self.conc_tag = None if MC_CHART_PHI else jnp.array(2, jnp.int32)
        """Initialise with optional mean and std for the standardisation step.

        Parameters
        ----------
        mean : array-like or None, optional
            Mean of the transformed coordinates.  Defaults to zeros.
        std : array-like or None, optional
            Standard deviation of the transformed coordinates.  Defaults to
            ones.
        """
        if mean is None:
            self.mean = jnp.zeros(5)
        else:
            self.mean = jnp.asarray(mean)
        if std is None:
            self.std = jnp.ones(5)
        else:
            self.std = jnp.asarray(std)

    def _effective(self):
        """(mean, std) with the spin-2 pair forced isotropic.

        Isotropy fixes both: the mean of (M1/Mr, M2/Mr) is exactly zero, and the
        two share one scale.  Applying it HERE rather than at construction means
        the optimiser cannot undo it -- the raw `mean[3:]` is simply never read,
        and `std[3:]` is read only through the rotation-invariant combination
        sqrt((s3^2 + s4^2)/2), i.e. half the trace of the spin-2 covariance.
        """
        spin2_scale = jnp.sqrt(0.5 * (self.std[3] ** 2 + self.std[4] ** 2))
        return (self.mean.at[3:].set(0.0), self.std.at[3:].set(spin2_scale))

    @property
    def shape(self):  # type: ignore[override]
        """Shape of the bijection input/output: ``(5,)``."""
        return (5,)

    @property
    def cond_shape(self):  # type: ignore[override]
        """Conditioning shape: ``None`` (unconditional)."""
        return None

    def _forward_transform(self, x):
        """Apply the raw-to-standardised coordinate change.

        Parameters
        ----------
        x : jax.Array, shape (..., 5)
            Raw moments ``[Mf, Mr, M1, M2, Mc]``.

        Returns
        -------
        z : jax.Array, shape (..., 4)
            Standardised coordinates.
        z0 : jax.Array, shape (..., 4)
            Intermediate un-standardised transformed coordinates.
        """
        Mf, Mr, M1, M2, Mc = (x[..., 0], x[..., 1], x[..., 2],
                              x[..., 3], x[..., 4])

        z0_0 = jnp.log10(Mf)
        if self.flux_sas is not None:
            z0_0 = sas(z0_0, self.flux_sas)
        z0_1 = Mr / Mf
        z0_2 = conc_slot(Mf, Mr, Mc)
        # Bounded radial reparameterisation of the raw ellipticity -- see
        # `spin2_bound`'s own docstring.  Replaces the bare ratio so that
        # `hypot(e1, e2) < 1` is a HARD bound on the inverse map, not merely
        # a property of well-behaved training data.
        z0_3, z0_4 = spin2_bound(M1 / Mr, M2 / Mr)

        z0 = jnp.stack([z0_0, z0_1, z0_2, z0_3, z0_4], axis=-1)
        mean, std = self._effective()
        z = (z0 - mean) / std
        return z, z0

    def _inverse_transform(self, z):
        """Invert the standardised-to-raw coordinate change.

        Parameters
        ----------
        z : jax.Array, shape (..., 4)
            Standardised coordinates.

        Returns
        -------
        x : jax.Array, shape (..., 5)
            Raw moments ``[Mf, Mr, M1, M2, Mc]``.
        z0 : jax.Array, shape (..., 4)
            Intermediate un-standardised coordinates.
        """
        mean, std = self._effective()
        z0 = z * std + mean
        log10_const = jnp.log(jnp.array(10.0, dtype=z0.dtype))
        l10 = (z0[..., 0] if self.flux_sas is None
               else sas_inv(z0[..., 0], self.flux_sas))
        Mf = jnp.exp(l10 * log10_const)
        Mr = z0[..., 1] * Mf
        Mc = conc_slot_inv(Mf, Mr, z0[..., 2])
        # Invert z0_3, z0_4 = spin2_bound(M1/Mr, M2/Mr): this is the step
        # that GUARANTEES hypot(M1/Mr, M2/Mr) < 1 for any finite z0[3:5] --
        # see `spin2_unbound`'s docstring.
        e1, e2 = spin2_unbound(z0[..., 3], z0[..., 4])
        M1 = e1 * Mr
        M2 = e2 * Mr
        x = jnp.stack([Mf, Mr, M1, M2, Mc], axis=-1).astype(z0.dtype)
        return x, z0

    def transform_and_log_det(self, x, condition=None):
        """Transform raw moments to standardised coordinates and compute the log-abs-det.

        Parameters
        ----------
        x : jax.Array, shape (..., 4)
            Raw moments.
        condition : ignored

        Returns
        -------
        z : jax.Array, shape (..., 4)
            Standardised output.
        log_abs_det : jax.Array, scalar
            Log absolute determinant of the Jacobian.
        """
        z, _ = self._forward_transform(x)
        Mf = x[..., 0]
        Mr = x[..., 1]
        M1 = x[..., 2]
        M2 = x[..., 3]
        Mc = x[..., 4]
        ln10 = jnp.log(jnp.array(10.0, dtype=Mf.dtype))
        # Triangular in the order (Mf, Mr, M1, M2, Mc) for the base map
        # [log10 Mf, Mr/Mf, Mc/Mr - Phi/r, M1/Mr, M2/Mr] (i.e. BEFORE the
        # spin-2 radial bound below): the only nonzero permutation gives
        # 1/(ln10 Mf) * 1/Mf * 1/Mr * 1/Mr * 1/Mr.
        # Slot 2's diagonal factor: 1/Mr (legacy Mc/Mr - Phi/r) or Mf/Mr^2 (Mc Mf/Mr^2).
        lad_geom = (-(2.0 * jnp.log(Mf) + 3.0 * jnp.log(Mr) + jnp.log(ln10)) if MC_CHART_PHI
                    else -(jnp.log(Mf) + 4.0 * jnp.log(Mr) + jnp.log(ln10)))
        # `spin2_bound` composes onto the last two factors of 1/Mr above
        # (the (M1, M2) -> (M1/Mr, M2/Mr) step is untouched, still 1/Mr
        # each): multiply the un-standardised Jacobian by
        # `det d(w1,w2)/d(e1,e2)`, the standard 2-D radial-map determinant
        # `f'(rho) * (f(rho)/rho)^(n-1)` with `f = atanh`, `n = 2`:
        #   f'(rho) = 1/(1-rho^2)                    (derivative of atanh)
        #   f(rho)/rho = atanh(rho)/rho = ratio       (same safe helper as
        #                                              spin2_bound itself)
        #   det = ratio / (1 - rho^2)
        #   log(det) = log(ratio) - log1p(-rho^2)
        # Uses the ORIGINAL x's (M1, M2, Mr), clipped the same way as
        # `spin2_bound` before `atanh` for consistency (this only matters
        # for `rho >= 1`, which never occurs on latent training data -- see
        # `spin2_bound`'s docstring).  Cheap closed form, not autodiff:
        # this runs per training row.  Checked against `jax.jacfwd` +
        # `slogdet` over the whole method by
        # `tests/test_bounded_chart.py::test_round_trip_and_log_det`.
        # With the E_MAX ceiling f = atanh(rho/E_MAX): f' = 1/(E_MAX (1 - r^2)),
        # f/rho = ratio/E_MAX, r = rho/E_MAX, so an extra -2 log E_MAX.
        rho = jnp.hypot(M1 / Mr, M2 / Mr)
        rho = jnp.clip(rho, 0.0, E_MAX * (1.0 - 1e-7))
        r = rho / E_MAX
        ratio = _atanh_over_rho(r)
        lad_radial = jnp.log(ratio) - jnp.log1p(-r ** 2) - 2.0 * jnp.log(E_MAX)
        lad_geom = lad_geom + lad_radial
        if self.flux_sas is not None:
            # Slot 0's own factor is now d sas(log10 Mf)/dMf, i.e. the plain
            # 1/(Mf ln10) already counted above TIMES dS/d(log10 Mf).
            lad_geom = lad_geom + sas_log_deriv(jnp.log10(Mf), self.flux_sas)
        lad_std = -jnp.sum(jnp.log(self._effective()[1]))
        return z, lad_geom + lad_std

    def inverse_and_log_det(self, y, condition=None):
        """Invert the standardisation and return the log-abs-det of the inverse.

        Parameters
        ----------
        y : jax.Array, shape (..., 4)
            Standardised coordinates.
        condition : ignored

        Returns
        -------
        x : jax.Array, shape (..., 4)
            Raw moments.
        log_abs_det : jax.Array, scalar
            Log absolute determinant of the inverse Jacobian.
        """
        x, _ = self._inverse_transform(y)
        lad_fwd = self.transform_and_log_det(x)[1]
        return x, -lad_fwd


# ---------------------------------------------------------------------------
# BoundedAffine
# ---------------------------------------------------------------------------


class BoundedAffine(AbstractBijection):
    """Affine bijection ``y = scale * x + loc`` with a bounded learnable scale.

    The scale parameter is stored in unconstrained space and mapped to
    ``(min_scale, max_scale)`` via :func:`_bounded_scale` so that it remains
    strictly positive and bounded during training.

    Parameters
    ----------
    loc : ArrayLike, optional
        Location parameter.  Default is 0.
    scale : ArrayLike, optional
        Initial scale value (will be converted to the unconstrained
        parametrisation).  Default is 1.
    min_scale : float, optional
        Lower bound for the scale.  Default is ``1e-3``.
    max_scale : float, optional
        Upper bound for the scale.  Default is 10.
    """

    shape: tuple[int, ...]
    cond_shape: ClassVar[None] = None
    loc: Array
    scale: Array | AbstractUnwrappable[Array]
    min_scale: float = eqx.field(static=True)
    max_scale: float = eqx.field(static=True)

    def __init__(
        self,
        loc: ArrayLike = 0,
        scale: ArrayLike = 1,
        *,
        min_scale: float = 1e-3,
        max_scale: float = 10.0,
    ):
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.loc, scale = jnp.broadcast_arrays(
            *(arraylike_to_array(a, dtype=float) for a in (loc, scale)),
        )
        self.shape = scale.shape

        # `scale` is the constrained init; convert to unconstrained param
        unconstrained_scale = _inv_bounded_scale(scale, min_scale, max_scale)

        self.scale = Parameterize(
            lambda u: _bounded_scale(u, min_scale, max_scale),
            unconstrained_scale,
        )

    def transform_and_log_det(self, x, condition=None):
        """Apply the affine map ``y = scale * x + loc``.

        Parameters
        ----------
        x : jax.Array
            Input array.
        condition : ignored

        Returns
        -------
        y : jax.Array
            Affine-transformed output.
        log_abs_det : jax.Array, scalar
            Log absolute determinant of the Jacobian.
        """
        s = self.scale
        return x * s + self.loc, jnp.log(jnp.abs(s)).sum()

    def inverse_and_log_det(self, y, condition=None):
        """Invert the affine map ``x = (y - loc) / scale``.

        Parameters
        ----------
        y : jax.Array
            Output-space array.
        condition : ignored

        Returns
        -------
        x : jax.Array
            Input-space array.
        log_abs_det : jax.Array, scalar
            Log absolute determinant of the inverse Jacobian.
        """
        s = self.scale
        return (y - self.loc) / s, -jnp.log(jnp.abs(s)).sum()


# ---------------------------------------------------------------------------
# CoeffNet
# ---------------------------------------------------------------------------


class CoeffNet(eqx.Module):
    """Simple MLP used to generate flow coefficients from conditioner inputs.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key for weight initialisation.
    in_dim : int
        Input dimensionality.  If 0, a single constant input is used.
    out_dim : int
        Output dimensionality.
    width : int
        Hidden-layer width.
    depth : int
        Number of hidden layers.
    activation : callable, optional
        Activation function applied between layers.  Default is
        ``jax.nn.relu``.
    """

    layers: tuple

    def __init__(self, key, in_dim, out_dim, width, depth, activation=jnn.relu):
        ks = jr.split(key, depth + 1)
        h = max(in_dim, 1)
        layers = []
        for i in range(depth):
            layers.append(eqx.nn.Linear(h, width, key=ks[i]))
            layers.append(activation)
            h = width
        layers.append(eqx.nn.Linear(h, out_dim, key=ks[-1]))
        self.layers = tuple(layers)

    def __call__(self, x):
        if x.shape[-1] == 0:
            x = jnp.zeros(x.shape[:-1] + (1,), dtype=x.dtype)
        # Every conditioner in the stack goes through here, so this one call is
        # what stops a coordinate outside the training envelope from driving the
        # loc/scale nets linearly.  See `_soft_clip`.
        x = _soft_clip(x)
        for layer in self.layers:
            x = layer(x)
        return x


# ---------------------------------------------------------------------------
# Spin0AutoregressiveLayer
# ---------------------------------------------------------------------------


class Spin0AutoregressiveLayer(AbstractBijection):
    """Autoregressive bijection on the three spin-0 components
    (flux, size, concentration).

    Transforms components 0, 1, 2 of the input vector with an affine
    autoregressive map:

    * ``z[0] = (x[0] - loc0) * exp(-s0)`` — unconditional affine.
    * ``z[1] = (x[1] - loc1(z[0])) * exp(-s1(z[0]))`` — conditioned on z[0].
    * ``z[2] = (x[2] - loc2(z[0], z[1])) * exp(-s2(z[0], z[1]))``.

    Leaves the spin-2 components 3 and 4 unchanged.  Which physical quantity
    sits in which slot is set by the permutation between layers, so each spin-0
    coordinate takes a turn as the unconditional one.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    nn_width : int
        Hidden width of the scale network.
    nn_depth : int
        Number of hidden layers in the scale network.
    activation : callable
        Activation function for the scale network.
    """

    loc0: jax.Array
    log_scale0: jax.Array
    net_ls1: CoeffNet
    net_ls2: CoeffNet

    def __init__(self, key, nn_width, nn_depth, activation):
        k1, k2 = jr.split(key, 2)
        # The head of the autoregression gets a free LOCATION as well as a
        # scale, which is what makes this an affine MAF step rather than a
        # scale-only one.  Without it the head coordinate could be stretched but
        # never re-centred -- and which coordinate is the head rotates with the
        # permutation, so the deficit followed whichever one was in slot 0.
        self.loc0 = jnp.zeros(())
        self.log_scale0 = jnp.zeros(())
        self.net_ls1 = CoeffNet(k1, 1, 2, nn_width, nn_depth, activation)
        self.net_ls2 = CoeffNet(k2, 2, 2, nn_width, nn_depth, activation)

    @property
    def shape(self):
        return (5,)

    @property
    def cond_shape(self):
        return None

    def _loc_scale(self, net, inputs):
        out = net(jnp.array(inputs))
        return out[0], _bounded_log_scale(out[1])

    def transform_and_log_det(self, x, condition=None):
        ls0 = _bounded_log_scale(self.log_scale0)
        z0 = (x[0] - self.loc0) * jnp.exp(-ls0)
        loc1, ls1 = self._loc_scale(self.net_ls1, [z0])
        z1 = (x[1] - loc1) * jnp.exp(-ls1)
        loc2, ls2 = self._loc_scale(self.net_ls2, [z0, z1])
        z2 = (x[2] - loc2) * jnp.exp(-ls2)
        y = x.at[0].set(z0).at[1].set(z1).at[2].set(z2)
        return y, -(ls0 + ls1 + ls2)

    def inverse_and_log_det(self, y, condition=None):
        ls0 = _bounded_log_scale(self.log_scale0)
        x0 = y[0] * jnp.exp(ls0) + self.loc0
        loc1, ls1 = self._loc_scale(self.net_ls1, [y[0]])
        x1 = y[1] * jnp.exp(ls1) + loc1
        loc2, ls2 = self._loc_scale(self.net_ls2, [y[0], y[1]])
        x2 = y[2] * jnp.exp(ls2) + loc2
        x = y.at[0].set(x0).at[1].set(x1).at[2].set(x2)
        return x, ls0 + ls1 + ls2


# ---------------------------------------------------------------------------
# Spin2CouplingLayer
# ---------------------------------------------------------------------------


#: Floor on |e|^2 for the bisection's log, and the radius below which the
#: inverse falls back on the q -> 0 stretch.
_Q_EPS = 1e-12

#: log1p(q) is centred on the population's mean |e|^2, which is 2 because the
#: chart standardises each spin-2 slot.
_W0 = 1.0986122886681098             # log(3) = log1p(2)

#: `mono` bend (2026-10-29): a MONOTONE NEURAL NET in u = log1p(q) - _W0, no knots and no spline.  The spin-0 conditioner
#: emits the weights of a one-hidden-layer tanh net in u whose weights are sign-constrained:
#:   h(q) = h_a - c u + sum_j alpha_j tanh(w_j u + beta_j),   alpha_j in (0, _MONO_A/J), w_j in (0, _MONO_W),
#:   c in (0, _MONO_C) -- all functions of the spin-0 point; where and how sharply it bends is learned.
#: The tanh sum only rises with u and dlog1p(q)/dlog q = q/(1+q) < 1, so
#:   d log T / d log q = 1 + 2 q h'(q) > 1 - 2 _MONO_C = 0.1     for every input and weight (it cannot fold;
#: FINAL_VALIDATION_RESULTS.md 5.10: the free bend folded on 6 of 8 bulks), and < 1 + 2 _MONO_A _MONO_W = 21 (the
#: steepness ceiling).  The q-part of 2h spans at most 4 _MONO_A = 8 nats plus 2 _MONO_C x the u range; h_a keeps the
#: free layer's (1e-4, 1e4) range on s^2.  At initialisation alpha, c ~ 2% of their caps: the bend starts ~unbent.
_MONO_J = 8
_MONO_A = 2.0
_MONO_W = 5.0
_MONO_C = 0.45
_MONO_B0 = -4.0                     # sigmoid offset of alpha and c at net output 0


class Spin2CouplingLayer(AbstractBijection):
    """Radial bijection on the spin-2 (shape) components conditioned on spin-0.

    Acts on q = |e|^2 = x3^2 + x4^2 through a monotone map T, and carries the
    pair along it: ``y[3:] = x[3:] * sqrt(T(q)/q)``.  Only |e| moves and its
    direction never does, which is what preserves spin-2 equivariance --
    anything treating the two components differently would pick out a direction
    on the sky.

    THE POINT OF T IS THAT IT IS NOT LINEAR.  A pure shared scale (T(q) = gamma
    q, what this layer used to be) makes the model's conditional shape density
    an isotropic GAUSSIAN, exactly, for every spin-0 point -- because the spin-0
    map never reads slots 3, 4, the whole stack collapses to

        b[0:3] = F(z[0:3]),   b[3:] = z[3:] * S(z[0:3])

    and the base is N(0, I).  Then |e|^2 at fixed (Mf, Mr/Mf, Mc/Mr) is
    exponential, i.e. var/mean^2 = 1 identically, and the spin-2 score is
    forced to be exactly linear in e.  The templates are not like that.
    Measured on bulgedisc_v3 by 600-nearest-neighbour spin-0 windows,
    var(|e|^2)/mean(|e|^2)^2 is 0.61 in the data against 1.45 for
    `flows/bulk_v3.eqx`: real |e| is a narrow shell, and the old architecture
    could only err on the over-dispersed side.  That is the one direction the
    spin-2 shear signal lives in.

    The map is a pure STRETCH of the spin-2 pair -- a scale, no shift --
    whose factor is a free function of |e| as well as of the spin-0 slots:

        y[3:] = x[3:] * s,     s = exp(h(z0, z1, z2, log1p(q))),   q = |e|^2

    `h` is just the conditioner MLP with `q` added as a fourth input.  Nothing
    about the profile in |e| is assumed: no analytic family, no basis, no
    spline.  Earlier versions of this layer parameterised it (a power tail,
    then an asymptotically linear rational) and both were the wrong kind of
    choice -- the power pinned its exponent at a stability ceiling, and the
    rational's learnable bend location was a flat direction that drifted.

    The Jacobian is still the radial one: with T(q) = q s(q)^2,

        T'(q) = s^2 (1 + 2 q dh/dq),   log-det = 2h + log1p(2 q dh/dq)

    since for a radial map in d = 2 det = (R/r) R'(r), and R = sqrt(T(r^2))
    collapses that to T'.  `dh/dq` is one scalar autodiff of the conditioner.

    **A free stretch is monotone only where 2 q dh/dq > -1, and that is not
    enforced -- deliberately.**  Ellipticity does not physically fold, so the
    job is to keep the flow out of that region, not to make it unreachable at
    the cost of contorting the map everywhere else.  Two things make it safe
    to leave unconstrained:

    * **It is loud, not silent.**  A fold makes `log1p` see an argument at or
      below -1, so the log-det is NaN at the step it happens rather than a
      quietly wrong density with two preimages.  (That silent-failure mode is
      real, but only if one takes log|det|, which this does not.)
    * **`_soft_clip` already handles the far field.**  Outside the training
      envelope the conditioner's inputs saturate, so `h` goes CONSTANT in q,
      `dh/dq -> 0`, and `T' -> s^2 > 0` on its own.  Folding is therefore
      confined to the region the data actually occupies, which is the region
      training can see and a diagnostic can check.

    `check_monotone` below reports the violated fraction; if a fit ever shows
    one, the fix is a hinge penalty on `1 + 2 q dh/dq` in `bulk.train`, not a
    change of parameterisation.

    The inverse has no closed form -- T(q) = q exp(2h(q)) is transcendental --
    so `shear` does a bisection on log q.  T is increasing wherever the map is
    valid, so that is unconditionally convergent, and it costs only `sample`:
    `log_prob`, which is every training step and every `bias.py` draw, uses
    the forward direction and is untouched.

    **Exactly one layer in the stack may set `bend`, and `bulk.build_flow`
    gives it to the FIRST one.**  First, because the spline's `interval` is a
    fixed range in |e|^2 and only the data-adjacent layer sees a coordinate
    whose scale is known -- there |e|^2 has mean 2 (the chart standardises the
    spin-2 slots) and tops out near 54.  Deeper in the stack the preceding
    scales have moved it somewhere the interval no longer matches.  One layer,
    because the bend COMPOSES MULTIPLICATIVELY: N stacked layers multiply their
    slope ratios, so bounding each one bounds the stack only by the Nth power.  Left free, all eight bent and pinned at the
    ceiling -- measured on the first 150k-step bulk fit, when this was a power
    family, per-layer median `a` of 2.97, 3.85, 2.04, 3.83, 3.65, 1.31, 0.31,
    0.33, product 43 and up to 2746, i.e. the stack mapped |e|^2 to |e|^86 in
    the tail.  That is finite on the training set it was fit to and a cliff
    just outside it: the next stage (shear) nudges a point outward, the
    coordinate overflows, the frozen bulk answers -inf, and the NLL is `inf`
    from step 21.  One bend is also all the data asks for -- going from the old
    architecture's forced var/mean^2 = 1 to the measured 0.57 needs a ~ 2, well
    inside a single layer's range.  The other layers keep the pure scale, which
    is what they always were.

    No change to the layer ORDERING is needed, and that is the reason for this
    particular design.  `Spin0AutoregressiveLayer` still reads only slots 0-2
    and `Permute` still never touches 3, 4, so the composite Jacobian is block
    lower triangular exactly as before and the two log-dets still add.  Nor
    does the spin-0 conditioner need |e|^2: the stack already factorises as
    p(spin-0) p(e | spin-0) with a fully general 3-D MAF for the first factor,
    so ALL the missing generality was in the second, and it is here.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    nn_width : int
        Hidden width of the coupling network.
    nn_depth : int
        Number of hidden layers.
    activation : callable
        Activation function.
    """

    net: CoeffNet
    bend: bool = eqx.field(static=True)
    mono: bool = eqx.field(static=True)

    def __init__(self, key, nn_width, nn_depth, activation, bend=False, mono=False):
        # ONLY ONE LAYER IN THE STACK MAY BEND -- see the class docstring.
        # Bending adds log1p(q) as a fourth conditioner input; without it this
        # is the plain spin-0-conditioned scale the layer has always been.
        # `mono` (bend only): the net reads spin-0 alone and outputs h_a and the
        # weights of a monotone tanh net in log1p(q) (see _MONO_J).
        self.bend = bool(bend)
        self.mono = bool(mono) and self.bend
        self.net = CoeffNet(key, 3 if (self.mono or not bend) else 4,
                            2 + 3 * _MONO_J if self.mono else 1, nn_width, nn_depth, activation)

    @property
    def shape(self):
        return (5,)

    @property
    def cond_shape(self):
        return None

    def _mono_coeffs(self, x):
        """(h_a, c, alpha, w, beta) of the `mono` bend: one net call on the spin-0 slots."""
        out = self.net(x[:3])
        J = _MONO_J
        return (_bounded_log_scale(out[0], 1e-4, 1e4) * 0.5,
                _MONO_C * jax.nn.sigmoid(out[1] + _MONO_B0),
                _MONO_A / J * jax.nn.sigmoid(out[2:2 + J] + _MONO_B0),
                _MONO_W * jax.nn.sigmoid(out[2 + J:2 + 2 * J]),
                out[2 + 2 * J:2 + 3 * J])

    @staticmethod
    def _mono_h(coeffs, q):
        """(h, dh/dq) of the `mono` bend at |e|^2 = q, closed form."""
        h_a, c, alpha, w, beta = coeffs
        u = jnp.log1p(q) - _W0
        t = jnp.tanh(w * u + beta)
        return (h_a - c * u + jnp.sum(alpha * t),
                (jnp.sum(alpha * w * (1.0 - t * t)) - c) / (1.0 + q))

    def _h(self, x, q):
        """log s, the log stretch, from the spin-0 slots and (if bending) q."""
        if self.mono:
            return self._mono_h(self._mono_coeffs(x), q)[0]
        u = x[:3] if not self.bend else jnp.concatenate(
            [x[:3], (jnp.log1p(q) - _W0)[None]])
        # (1e-4, 1e4) on the SQUARED stretch, i.e. s in (0.01, 100).  Wider
        # than `_bounded_log_scale`'s default, which left 1.59% of templates
        # sitting on the ceiling -- and it is a sigmoid, so a coefficient
        # that reaches it cannot come back.  The layer's original
        # log(1-c) - log_scale form had a comparable range.
        return _bounded_log_scale(self.net(u)[0], 1e-4, 1e4) * 0.5

    def _stretch(self, x, q):
        """(s, log T'(q)) at |e|^2 = q.  `log T'` IS the 5x5 log-det."""
        if not self.bend:
            h = self._h(x, q)
            return jnp.exp(h), 2.0 * h
        if self.mono:
            h, dh = self._mono_h(self._mono_coeffs(x), q)
            return jnp.exp(h), 2.0 * h + jnp.log1p(2.0 * q * dh)
        h, dh = jax.value_and_grad(lambda t: self._h(x, t))(q)
        return jnp.exp(h), 2.0 * h + jnp.log1p(2.0 * q * dh)

    def transform_and_log_det(self, x, condition=None):
        q = x[3] ** 2 + x[4] ** 2
        s, lad = self._stretch(x, q)
        return x.at[3].set(x[3] * s).at[4].set(x[4] * s), lad

    def inverse_and_log_det(self, y, condition=None):
        w = y[3] ** 2 + y[4] ** 2
        if not self.bend:
            s, lad = self._stretch(y, w)          # q-independent, so w serves
            inv = 1.0 / s
            return y.at[3].set(y[3] * inv).at[4].set(y[4] * inv), -lad
        # T(q) = q exp(2 h(q)) = w has no closed form; bisect on log q.  T is
        # increasing wherever the map is valid, so this cannot fail to bracket.
        # 48 halvings of a 32-decade bracket is far below float32 resolution.
        logw = jnp.log(jnp.maximum(w, _Q_EPS))
        # `mono`: the net is evaluated once, outside the loop; each halving is then closed form.
        h_of = ((lambda q, c=self._mono_coeffs(y): self._mono_h(c, q)[0]) if self.mono
                else (lambda q: self._h(y, q)))

        def step(bounds, _):
            lo, hi = bounds
            mid = 0.5 * (lo + hi)
            q = jnp.exp(mid)
            below = 2.0 * h_of(q) + mid < logw     # log T(q) < log w
            return (jnp.where(below, mid, lo), jnp.where(below, hi, mid)), None

        (lo, hi), _ = jax.lax.scan(
            step, (jnp.float32(-37.0) + 0.0 * logw, jnp.float32(37.0) + 0.0 * logw),
            None, length=48)
        q = jnp.exp(0.5 * (lo + hi))
        s, lad = self._stretch(y, q)
        inv = jnp.where(w > _Q_EPS, jnp.sqrt(q / jnp.maximum(w, _Q_EPS)), 1.0 / s)
        return y.at[3].set(y[3] * inv).at[4].set(y[4] * inv), -lad


def check_monotone(layer, x):
    """Fraction of rows where the stretch folds, i.e. 1 + 2 q dh/dq <= 0.

    The one thing the free parameterisation does not guarantee.  Physically
    ellipticity never folds, so this should be exactly 0; if a fit ever shows
    otherwise, add a hinge penalty on the same quantity in `bulk.train` rather
    than constraining the map.  `x` is a batch of the layer's own input
    coordinates.
    """
    def one(v):
        q = v[3] ** 2 + v[4] ** 2
        dh = jax.grad(lambda t: layer._h(v, t))(q)
        return 1.0 + 2.0 * q * dh

    return float(jnp.mean(jax.vmap(one)(x) <= 0.0))


# ---------------------------------------------------------------------------
# EquivariantAutoregressiveLayer
# ---------------------------------------------------------------------------


class EquivariantAutoregressiveLayer(AbstractBijection):
    """Composed bijection combining :class:`Spin0AutoregressiveLayer` and :class:`Spin2CouplingLayer`.

    The spin-0 layer transforms components 0–2 autoregressively and the
    spin-2 layer then transforms components 3–4 conditioned on the spin-0
    output.  Together they implement a fully equivariant normalizing-flow
    layer for galaxy moments.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key (split internally for the two sublayers).
    nn_width : int
        Hidden width for both sub-networks.
    nn_depth : int
        Number of hidden layers for both sub-networks.
    activation : callable
        Activation function for both sub-networks.
    """

    spin0: Spin0AutoregressiveLayer
    spin2: Spin2CouplingLayer

    def __init__(self, key, nn_width, nn_depth, activation, bend=False, mono=False):
        k0, k2 = jr.split(key)
        self.spin0 = Spin0AutoregressiveLayer(k0, nn_width, nn_depth, activation)
        self.spin2 = Spin2CouplingLayer(k2, nn_width, nn_depth, activation,
                                        bend=bend, mono=mono)

    @property
    def shape(self):
        return (5,)

    @property
    def cond_shape(self):
        return None

    def transform_and_log_det(self, x, condition=None):
        x, lad0 = self.spin0.transform_and_log_det(x)
        x, lad2 = self.spin2.transform_and_log_det(x)
        return x, lad0 + lad2

    def inverse_and_log_det(self, y, condition=None):
        y, lad2 = self.spin2.inverse_and_log_det(y)
        y, lad0 = self.spin0.inverse_and_log_det(y)
        return y, lad0 + lad2


# ---------------------------------------------------------------------------
# ExplicitPolyLast
# ---------------------------------------------------------------------------


class ExplicitPolyLast(AbstractBijection):
    """Conditional last-layer bijection using explicit polynomial shear features.

    Implements an affine coupling layer whose scale and shift coefficients
    are polynomials in the shear components ``(g1, g2)`` with network-
    generated coefficients conditioned on the transformed spin-0 inputs.
    Optionally includes quadratic (``|g|²``) and cross-term (``g1·g2``)
    features.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    dim : int
        Input dimensionality (should be 4 for galaxy moments).
    raw_cond_dim : int
        Conditioning dimensionality (must be ≥ 2 for ``[g1, g2]``; extra
        dimensions such as Σ_X parameters are silently ignored).
    use_quadratic : bool
        Whether to include ``|g|²`` as an even feature.
    use_cross : bool
        Whether to include the ``g1 * g2`` cross term.
    last_width : int
        Hidden width for the coefficient networks.
    last_depth : int
        Number of hidden layers.
    activation : callable
        Activation function.
    """

    dim: int = eqx.field(static=True)
    raw_cond_dim: int = eqx.field(static=True)
    nets: tuple
    n_even: int = eqx.field(static=True)
    n_odd: int = eqx.field(static=True)
    use_quadratic: bool = eqx.field(static=True)
    use_cross: bool = eqx.field(static=True)

    def __init__(
        self,
        key,
        dim,
        raw_cond_dim,
        use_quadratic,
        use_cross,
        last_width,
        last_depth,
        activation,
    ):
        self.dim = dim
        self.raw_cond_dim = raw_cond_dim
        self.use_quadratic = use_quadratic
        self.use_cross = use_cross
        self.n_even = 1 + (1 if use_quadratic else 0)
        self.n_odd = 2
        k_list = jr.split(key, 3)
        self.nets = tuple(
            [
                CoeffNet(k_list[0], 0, self.n_even, last_width, last_depth, activation),
                CoeffNet(k_list[1], 1, self.n_even, last_width, last_depth, activation),
                CoeffNet(
                    k_list[2], 2, 1 + self.n_even, last_width, last_depth, activation
                ),
            ]
        )

    def _features(self, g):
        # reads only condition[:2] — extra dims from Σ_X are silently ignored
        g1 = g[..., 0:1]
        g2 = g[..., 1:2]
        even_feats = [jnp.ones(g.shape[:-1] + (1,), dtype=g.dtype)]
        if self.use_quadratic:
            even_feats.append(g1**2 + g2**2)
        even = jnp.concatenate(even_feats, axis=-1)
        odd = jnp.concatenate([g1, g2], axis=-1)
        return even, odd

    @property
    def shape(self):
        return (self.dim,)

    @property
    def cond_shape(self):
        return (self.raw_cond_dim,)

    def transform_and_log_det(self, x, condition=None):
        even_feats, odd_feats = self._features(condition)
        y_parts = []
        log_scales_parts = []
        for i in range(2):
            ls = _bounded_log_scale(
                jnp.sum(self.nets[i](x[..., :i]) * even_feats, axis=-1)
            )
            y_parts.append(x[..., i] * jnp.exp(-ls))
            log_scales_parts.append(ls)
        x0, x1 = x[..., 0], x[..., 1]
        coeff_vec2 = self.nets[2](jnp.stack([x0 + x1, x0 * x1], axis=-1))
        ls2 = _bounded_log_scale(jnp.sum(coeff_vec2[..., 1:] * even_feats, axis=-1))
        shared_c = coeff_vec2[..., 0]
        y_parts.append((x[..., 2] - shared_c * odd_feats[..., 0]) * jnp.exp(-ls2))
        y_parts.append((x[..., 3] - shared_c * odd_feats[..., 1]) * jnp.exp(-ls2))
        log_scales_parts.extend([ls2, ls2])
        return jnp.stack(y_parts, axis=-1), -jnp.sum(
            jnp.stack(log_scales_parts, axis=-1), axis=-1
        )

    def inverse_and_log_det(self, y, condition=None):
        even_feats, odd_feats = self._features(condition)
        x = jnp.zeros_like(y)
        lad = jnp.zeros(y.shape[:-1])
        for i in range(2):
            ls = _bounded_log_scale(
                jnp.sum(self.nets[i](x[..., :i]) * even_feats, axis=-1)
            )
            x = x.at[..., i].set(y[..., i] * jnp.exp(ls))
            lad = lad + ls
        x0, x1 = x[..., 0], x[..., 1]
        coeff_vec2 = self.nets[2](jnp.stack([x0 + x1, x0 * x1], axis=-1))
        ls2 = _bounded_log_scale(jnp.sum(coeff_vec2[..., 1:] * even_feats, axis=-1))
        shared_c = coeff_vec2[..., 0]
        x = x.at[..., 2].set(y[..., 2] * jnp.exp(ls2) + shared_c * odd_feats[..., 0])
        x = x.at[..., 3].set(y[..., 3] * jnp.exp(ls2) + shared_c * odd_feats[..., 1])
        lad = lad + ls2 + ls2
        return x, lad


def sigmax_log_scale_stats(sigma_x):
    """Mean/std of `log_scale = 0.5 * log det(Sigma_X)`, for `SigmaXCouplingLayer`.

    MUST be computed from the TARGET catalog's own Sigma_X (e.g. bias.py's
    `cov_odd` column) -- never from the training templates behind
    `bulk.build_flow`, which are noiseless and so carry no Sigma_X at all. A
    guessed placeholder here is exactly the kind of stale hardcoded constant
    `POINT_SOURCE` already burned once.
    """
    log_scale = 0.5 * jnp.linalg.slogdet(jnp.asarray(sigma_x))[1]
    return float(log_scale.mean()), float(log_scale.std())


# SigmaXCouplingLayer
# ---------------------------------------------------------------------------


def _zero_last_layer(net: CoeffNet) -> CoeffNet:
    """Return ``net`` with its final Linear layer zeroed (so it outputs 0 at init)."""
    last = net.layers[-1]
    return eqx.tree_at(
        lambda n: (n.layers[-1].weight, n.layers[-1].bias),
        net,
        (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)),
    )


class SigmaXCouplingLayer(AbstractBijection):
    """Centroid-covariance (C_X) conditioned coupling bijection.

    The final, conditional layer of the prior flow.  It carries the entire
    dependence of the moment prior on the target's **centroid uncertainty** C_X
    (the integral over the unknown centroid), conditioned on
    ``[g1, g2, log_scale, e1, e2]`` with ``log_scale = ½ log det C_X`` and
    ``(e1, e2)`` the ellipticity of C_X.  ``g1, g2`` are ignored (shear is handled
    by :class:`ShearTaylorLast`).

    The transform is a *physically constrained* map — it allows only the changes
    the centroid marginalisation produces to leading order (analogous to
    :class:`ShearTaylorLast` for shear, but a different effect):

    * **Flux** ``m0`` → translation ``m0 + s0`` (the C_X-dependent flux-mean tilt).
    * **Size** ``m1`` → *locked* scaling ``κ·m1 + c1·(κ−1)``, ``κ = exp(g_s)``,
      ``c1 = μ1/σ1``.  This equals ``κ × (Mr/Mf)`` on the un-centred ratio, so the
      multiplicative knob produces the physical size *mean* shift.
    * **Ellipticity** ``(m2, m3)`` → ``(1/κ)·[(I + c·E)·(m2, m3) + D·(e1, e2)]``:
      the **same** ``κ`` (reciprocal lock — size inflation shrinks the ellipticity
      ratio), an additive **dipole** ``D·(e1, e2)`` (leading O(e) centring bias),
      and an anisotropic-broadening **quadrupole** ``c·E``,
      ``E = [[e1, e2], [e2, −e1]]`` (O(C_X²)).

    Conditioning: the locked scale ``g_s`` depends on flux + C_X only (preserving a
    closed-form inverse); the directional terms ``D, c`` additionally depend on
    size ``m1`` (where the small size-dependent corrections live).  Nets are
    zero-initialised, so the layer starts at the identity (a small perturbation).

    Analytic C_X scaling: the leading marginalisation response is known in closed
    form — the mean shifts ``s0, g_s, D`` are ``O(tr C_X)`` and the broadening ``c``
    is ``O(tr C_X²)``.  We factor ``T_n ∝ exp(log_scale)`` (and ``T_n²``) out of the
    coeff nets, so each net only learns the slowly-varying ``(flux, size)`` form
    factor.  NOTE: factoring T out spreads the (already weak, ``|e|≤e_max``) dipole
    gradient across ``log_scale`` and dropped its SNR — empirically it killed the
    dipole at 550k steps unless paired with the fixed e-ring stencil below.

    ``log|det J| = −g_s + log(1 − c²|e|²)``.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    nn_width, nn_depth : int, optional
        Coupling-network hidden width / depth.  Defaults 32, 2.
    activation : callable, optional
        Activation.  Default ``jax.nn.silu``.
    full_cond_dim : int, optional
        Conditioning dimension (5 for ``[g1, g2, log_scale, e1, e2]``).
    log_scale_mean, log_scale_std : float, optional
        Normalisation of ``log_scale`` for the network inputs.
    e_max : float, optional
        Reference ellipticity magnitude; ``|e|²`` is normalised by ``e_max²``.
        Default 0.2.
    size_loc : float, optional
        The constant ``c1 = μ1/σ1`` for the locked size transform.  Default 0.
    g_s_max : float, optional
        Bound ``|g_s| ≤ g_s_max`` keeping ``κ`` in a sane range.  Default 1.
    """

    net_flux: CoeffNet  # (log_scale_n, ehat2)          → (1,)  s0  flux shift
    net_size: CoeffNet  # (m0, log_scale_n, ehat2)      → (1,)  g_s size log-scale
    net_dipquad: (
        CoeffNet  # (m0, m1, log_scale_n, ehat2)  → (2,)  D, c  dipole + quadrupole (pre-tanh), shared trunk
    )
    _cond_dim: int = eqx.field(static=True)
    _log_scale_mean: float = eqx.field(static=True)
    _log_scale_std: float = eqx.field(static=True)
    _e_mag_sq_scale: float = eqx.field(static=True)
    _size_loc: float = eqx.field(static=True)
    _g_s_max: float = eqx.field(static=True)

    def __init__(
        self,
        key,
        nn_width=32,
        nn_depth=2,
        activation=jnn.silu,
        full_cond_dim=5,
        log_scale_mean=12.0,
        log_scale_std=3.0,
        e_max=0.2,
        size_loc=0.0,
        g_s_max=1.0,
    ):
        self._cond_dim = full_cond_dim
        self._log_scale_mean = float(log_scale_mean)
        self._log_scale_std = float(log_scale_std)
        self._e_mag_sq_scale = float(e_max**2)
        self._size_loc = float(size_loc)
        self._g_s_max = float(g_s_max)
        k0, k1, k2 = jr.split(key, 3)
        nets = [
            CoeffNet(k0, 2, 1, nn_width, nn_depth, activation),  # net_flux
            CoeffNet(k1, 3, 1, nn_width, nn_depth, activation),  # net_size
            CoeffNet(k2, 4, 2, nn_width, nn_depth, activation),  # net_dipquad: (D, c)
        ]
        # Zero each net's final layer → all outputs start at 0, so the layer is the
        # identity at init (κ=1, D=0, c=0, s0=0): training starts from a small
        # perturbation of the C_X-independent base shape.
        nets = [_zero_last_layer(n) for n in nets]
        self.net_flux, self.net_size, self.net_dipquad = nets

    @property
    def shape(self):
        return (4,)

    @property
    def cond_shape(self):
        return (self._cond_dim,)

    def _unpack(self, condition):
        log_scale = condition[2]
        e1 = condition[3]
        e2 = condition[4]
        e_mag_sq = e1**2 + e2**2
        log_scale_n = log_scale - self._log_scale_mean
        e_mag_sq_n = e_mag_sq / (self._e_mag_sq_scale + 1e-8)
        # T_n ∝ tr(C_X) = exp(log_scale)/exp(mean) (=1 at the reference log_scale_n=0).
        # Leading C_X response is analytic: mean shifts (s0, g_s, D) are O(T), the
        # anisotropic broadening (c) is O(T²).  Factoring these powers of T out of the
        # coeff nets leaves them learning only the (flux,size) form factor.
        # ponytail: dropped the 1/√(1−|e|²) factor in T (≤1.001 at e_max=0.05).
        T_n = jnp.exp(log_scale_n)
        return log_scale_n, e1, e2, e_mag_sq, e_mag_sq_n, T_n

    def _s0(self, log_scale_n, e_mag_sq_n, T_n):
        # flux shift s0 (C_X only). Analytic scaling: s0 ∝ T.
        return T_n * self.net_flux(jnp.array([log_scale_n, e_mag_sq_n]))[0]

    def _g_s(self, x0, log_scale_n, e_mag_sq_n, T_n):
        # size log-scale g_s (flux + C_X, bounded). Analytic scaling: g_s ∝ T.
        return self._g_s_max * jnn.tanh(
            T_n * self.net_size(jnp.array([x0, log_scale_n, e_mag_sq_n]))[0]
        )

    def _dip_quad(self, x0, x1, log_scale_n, e_mag_sq_n, T_n):
        # dipole D and quadrupole c (flux + size + C_X), shared-trunk net.
        # Analytic scaling: D ∝ T, c ∝ T². |c| < 1 ⇒ det(I+cE)=1-c²|e|² > 0
        dq_in = jnp.array([x0, x1, log_scale_n, e_mag_sq_n])
        D_raw, c_raw = self.net_dipquad(dq_in)
        return T_n * D_raw, jnn.tanh(T_n**2 * c_raw)

    def _coeffs(self, x0, x1, log_scale_n, e_mag_sq_n, T_n):
        # Analytic C_X scaling factored out (s0,g_s,D ∝ T; c ∝ T²); nets learn the
        # (flux,size) form factor only.
        s0 = self._s0(log_scale_n, e_mag_sq_n, T_n)
        g_s = self._g_s(x0, log_scale_n, e_mag_sq_n, T_n)
        D, c = self._dip_quad(x0, x1, log_scale_n, e_mag_sq_n, T_n)
        return s0, g_s, D, c

    def transform_and_log_det(self, x, condition=None):
        log_scale_n, e1, e2, e_mag_sq, e_mag_sq_n, T_n = self._unpack(condition)
        s0, g_s, D, c = self._coeffs(x[0], x[1], log_scale_n, e_mag_sq_n, T_n)
        kappa = jnp.exp(g_s)
        c1 = self._size_loc

        # flux: translation;  size: locked scale + loc-shift (= κ × Mr/Mf)
        y0 = x[0] + s0
        y1 = kappa * x[1] + c1 * (kappa - 1.0)
        # ellipticity: (1/κ)[(I + c·E)(x2,x3) + D·(e1,e2)],  E=[[e1,e2],[e2,-e1]]
        m2 = (1.0 + c * e1) * x[2] + c * e2 * x[3] + D * e1
        m3 = c * e2 * x[2] + (1.0 - c * e1) * x[3] + D * e2
        y2 = m2 / kappa
        y3 = m3 / kappa

        # block-triangular Jacobian: 0 (flux) + g_s (size) − 2g_s + log det(I+cE)
        log_det = -g_s + jnp.log(1.0 - c**2 * e_mag_sq)
        return jnp.stack([y0, y1, y2, y3]), log_det

    def inverse_and_log_det(self, y, condition=None):
        log_scale_n, e1, e2, e_mag_sq, e_mag_sq_n, T_n = self._unpack(condition)

        # s0, g_s depend only on the recoverable x0 (and x1 for D, c) ⇒ closed form.
        s0 = self._s0(log_scale_n, e_mag_sq_n, T_n)
        x0 = y[0] - s0
        g_s = self._g_s(x0, log_scale_n, e_mag_sq_n, T_n)
        kappa = jnp.exp(g_s)
        c1 = self._size_loc
        x1 = (y[1] - c1 * (kappa - 1.0)) / kappa

        D, c = self._dip_quad(x0, x1, log_scale_n, e_mag_sq_n, T_n)

        # invert (y2,y3) = (1/κ)[(I+cE)(x2,x3) + D·e]  ⇒
        #   (x2,x3) = (I+cE)^{-1}[κ(y2,y3) − D·e],  (I+cE)^{-1} = (I−cE)/(1−c²|e|²)
        r2 = kappa * y[2] - D * e1
        r3 = kappa * y[3] - D * e2
        det_e = 1.0 - c**2 * e_mag_sq
        x2 = ((1.0 - c * e1) * r2 - c * e2 * r3) / det_e
        x3 = (-c * e2 * r2 + (1.0 + c * e1) * r3) / det_e

        log_det = g_s - jnp.log(1.0 - c**2 * e_mag_sq)
        return jnp.stack([x0, x1, x2, x3]), log_det


# ---------------------------------------------------------------------------
# cx_to_sx_cond / _sx_cond_to_CX
# ---------------------------------------------------------------------------
#
# Ported from `models/flows.py` on the `working` branch (verbatim), where they
# convert between a 2x2 centroid noise covariance C_X and the
# [log_scale, e1, e2] condition vector SigmaXCouplingLayer/SigmaXBlockLayer
# read. `SigmaXBlockLayer._unpack` in THIS repo builds CX itself from the
# [g1, g2, C00, C01, C11] condition `bulk.build_flow` actually supplies (see
# `bias.condition`) and calls `cx_to_sx_cond` to get [log_scale, e1, e2].


def cx_to_sx_cond(CX: jax.Array) -> jax.Array:
    """Convert a 2x2 centroid noise covariance C_X to [log_scale, e1, e2].

    Inverse of :func:`_sx_cond_to_CX`.  The parameterisation is::

        C_X = (T/2) * [[1+e1, e2], [e2, 1-e1]]

    so that::

        log_scale = 0.5 * log det(C_X)
        e1 = (C_X[0,0] - C_X[1,1]) / (C_X[0,0] + C_X[1,1])
        e2 = 2 * C_X[0,1]           / (C_X[0,0] + C_X[1,1])

    Parameters
    ----------
    CX : jax.Array, shape (2, 2)
        Centroid noise covariance (positive definite, symmetric).

    Returns
    -------
    jax.Array, shape (3,)
        ``[log_scale, e1, e2]`` condition vector.
    """
    _, logdet = jnp.linalg.slogdet(CX)
    log_scale = 0.5 * logdet
    trace = CX[0, 0] + CX[1, 1]
    e1 = (CX[0, 0] - CX[1, 1]) / jnp.maximum(trace, 1e-30)
    e2 = 2.0 * CX[0, 1]        / jnp.maximum(trace, 1e-30)
    return jnp.array([log_scale, e1, e2])


def _sx_cond_to_CX(sx_cond: jax.Array) -> jax.Array:
    """Reconstruct the 2x2 noise covariance C_X from [log_scale, e1, e2].

    Inverse of :func:`cx_to_sx_cond`.  C_X is reconstructed as

        C_X = (T/2) * [[1+e1, e2], [e2, 1-e1]]

    with  ``T/2 = exp(log_scale) / sqrt(1 - |e|**2)``.

    Parameters
    ----------
    sx_cond : jax.Array, shape (3,)
        Condition vector ``[log_scale, e1, e2]``.

    Returns
    -------
    jax.Array, shape (2, 2)
        Positive-definite noise covariance matrix.
    """
    log_scale, e1, e2 = sx_cond[0], sx_cond[1], sx_cond[2]
    e_mag_sq = e1**2 + e2**2
    half_T = jnp.exp(log_scale) / jnp.sqrt(jnp.maximum(1.0 - e_mag_sq, 1e-8))
    return half_T * jnp.array([[1.0 + e1, e2], [e2, 1.0 - e1]])


# ---------------------------------------------------------------------------
# SigmaXBlockLayer's coefficient-net input clip
# ---------------------------------------------------------------------------
#
# Ported verbatim from `working` (there it lives near `ShearTaylorLast`, whose
# coefficient nets have the identical off-manifold extrapolation problem).
# `CoeffNet.__call__` in THIS repo already soft-clips its full packed input
# vector at `_COND_MAX = 20` before the MLP; `_bound_coeff_input` additionally
# hard-clips the individual (x0, x1) scalars at 8 before they are packed. The
# two are redundant in the sense that either alone stops a runaway, but not
# equivalent: the hard clip here fires first (bound=8 < 20) and is what the
# original SigmaXBlockLayer algebra was written and tested against, so it is
# kept rather than dropped as "already covered".
_SIGMAX_COEFF_INPUT_CLIP = 8.0


def _bound_coeff_input(x):
    return jnp.clip(x, -_SIGMAX_COEFF_INPUT_CLIP, _SIGMAX_COEFF_INPUT_CLIP)


#: `scale_inv` centroid layers (2026-11-05, RESULTS 5.21): the invariant nu_n = log_scale_n - nu_k x0
#: (= ln det(Sigma_X)^1/2 - 2 ln Mf + const) is clipped to [NU_LO, NU_HI] before use -- bdg2w data span
#: [-15.7, +4.3] (brightest template at Sigma_X x 1/4 .. faintest at x 2.25), so the clip only touches far
#: off-support points.  The prefactor exp(nu) is then <= e^5 (an x0 clip alone allowed e^26 there and folded
#: `_solve_x0`'s flux inverse), and every coefficient is constant beyond it (bisection bracket argument intact).
#: Nets see (nu - NU_MID) / NU_HALF, O(1) over the data.
_NU_LO, _NU_HI = -16.0, 5.0
_NU_MID, _NU_HALF = 0.5 * (_NU_LO + _NU_HI), 0.5 * (_NU_HI - _NU_LO)


def _nu_inputs(log_scale_n, x0, nu_k):
    """(net input, prefactor) of a `scale_inv` layer: ((nu_b - NU_MID)/NU_HALF, exp(nu_b)), nu_b the clipped nu_n."""
    nu = jnp.clip(log_scale_n - nu_k * x0, _NU_LO, _NU_HI)
    return (nu - _NU_MID) / _NU_HALF, jnp.exp(nu)


def _ell_gal_invariants(x3, x4, e1, e2):
    """Two `net_dipquad` invariants built from the galaxy's own ellipticity
    `(x3,x4)`: its magnitude and its alignment with the PSF's `(e1,e2)`.

    First cut at this (committed, then found to regress the ellipticity-
    response check from ~0.82 to ~0.77 across two seeds and 6k/12k steps --
    reproducible, not undertraining or noise) normalized both by
    `_e_mag_sq_scale`, i.e. the PSF's OWN `e_max^2` calibration bound. That's
    the wrong scale for a GALAXY ellipticity: real `|e_gal|` runs much larger
    than PSF `|e_psf|` ever does (median/p95/p99 of `|e_gal|^2/e_max^2` on
    the training population: 0.58 / 4.2 / 8.3 -- the far tail was sitting
    right at `_bound_coeff_input`'s clip). Worse, `check_sigmax`'s response
    ratio is an `|e_gal|^2`-weighted average, so it's dominated by exactly
    the high-|e_gal| galaxies whose input was most distorted/clipped --
    matching the regression being isolated to that one metric while the
    (unweighted) moment residuals stayed flat.

    Fixed with the same SATURATING, scale-free construction this file
    already uses for an "own final ellipticity" invariant elsewhere
    (`_s0`'s `log1p(|e_final|^2)`, mirroring `ShearTaylorLast`): `log1p` of
    the magnitude, sign-preserving `log1p` of the (already small,
    PSF-suppressed) dot product. Grows without an arbitrary scale constant,
    saturates gracefully rather than clipping hard, and -- as `log1p(|y|^2)`
    does for `_s0` -- has a gradient that vanishes as its argument grows, so
    an off-manifold `(x3,x4)` mid-Picard-iteration still can't blow up
    `net_dipquad`'s input. `_bound_coeff_input` stays on top as the same
    cheap redundant backstop the rest of this class's inputs get.
    """
    mag_sq = x3**2 + x4**2
    dot = x3 * e1 + x4 * e2
    e_gal_mag_sq_n = _bound_coeff_input(jnp.log1p(mag_sq))
    e_gal_dot_psf_n = _bound_coeff_input(jnp.sign(dot) * jnp.log1p(jnp.abs(dot)))
    return e_gal_mag_sq_n, e_gal_dot_psf_n


class SigmaXBlockLayer(AbstractBijection):
    """Centroid-covariance (C_X) conditioned bijection -- flux shift is aware
    of the galaxy's own (final) ellipticity, closed-form throughout.

    HISTORY: an earlier version let a single unconstrained net see the FULL
    moment vector for all four coefficients (s0,g_s,D,c), with the log-det via
    ``jax.jacfwd`` and the INVERSE via an unrolled Newton solve. Training loss
    exploded. ``SigmaXCouplingLayer``'s invertibility is an ALGEBRAIC GUARANTEE
    -- ``kappa=exp(g_s)`` is tanh-bounded away from 0/inf and ``|c|<1`` via
    tanh, so ``1-c^2|e|^2>0`` always, no matter how training moves the weights.
    Nothing analogous bounded the unconstrained net's CROSS-derivatives
    (``d s0/d x1``, ``d g_s/d x2``, ...), so ``det(J)`` could drift toward 0 or
    negative with nothing to stop it, breaking Newton's linear solve. Replaced
    with this fully closed-form design (project feedback: prefer analytic
    transforms/Jacobians over iterative solvers).

    Mirrors :class:`ShearTaylorLast`'s OWN fix for the identical problem
    (``net_flux_e``/``net_size_e``, "flux/size blind to own ellipticity"): the
    ellipticity sub-transform (dipole ``D``, quadrupole ``c``) is UNCHANGED
    from ``SigmaXCouplingLayer`` -- it only reads the RAW ``(x0,x1)``, always
    available immediately in both directions -- so it is computed FIRST. Its
    output ``(y3,y4)`` (the ellipticity pair in THIS chart -- see the 5-D
    EXTENSION note below for the exact slot assignment) then feeds, as the
    bounded invariant ``L=log1p(y3^2+y4^2)`` (same saturating form
    ShearTaylorLast uses -- its gradient w.r.t. ``y3,y4`` VANISHES as ``|y|``
    grows, so this input can't blow up the flux Jacobian row even for outlier
    ellipticities), a correction to the flux shift ``s0``. Safe with NO
    circularity in either direction:

    * forward: ``(y3,y4)`` come from ``x0,x1`` (given) alone, computable
      before ``y0`` needs them.
    * inverse: ``(y3,y4)`` are literally part of the given ``y`` -- no
      recovery needed at all -- so the correction is immediate; ``x0`` comes
      out via one subtraction, then ``x1``, then finally ``(x3,x4)`` via the
      SAME closed-form ellipticity inverse ``SigmaXCouplingLayer`` uses.

    ``g_s`` (size log-scale) is deliberately left UNCHANGED (depends on ``x0``
    only): letting it read the final ellipticity would need
    ``kappa=exp(g_s)`` to determine that same ellipticity's value
    (``y3,y4 = .../kappa``) -- a genuine circular dependency, unlike flux's
    case.

    The transform and inverse are both fully explicit algebra (no iterative
    solver anywhere). The log-det is obtained via ``jax.jacfwd`` + ``slogdet``
    on the resulting Jacobian -- EXACT autodiff of a CLOSED-FORM expression
    (not an approximation, and not iterative like the Newton solve it
    replaces). The flux row is no longer block-sparse (``s0`` now depends on
    all of ``x`` through the ellipticity chain), so a fully hand-derived
    analytic determinant is possible but was not attempted here, to avoid
    rushing another subtle algebra bug under the same time pressure that
    produced the Newton version -- happy to do that pass separately if
    wanted. ``s0``'s ellipticity correction is itself tanh-bounded (see
    :meth:`_s0`) so its contribution to the Jacobian stays controlled the same
    way ``kappa``/``c`` are, rather than being an unconstrained linear term.

    5-D EXTENSION -- and the slot assignment this class actually operates on.
    This layer sits behind ``RawMomentStandardize`` in ``build_flow``'s chain
    (``Chain([raw2standard, *head, *bulk])``), so ``x``/``y`` here are that
    chart's OUTPUT z-coordinates, not raw moments and NOT the naive
    ``(Mf,Mr,e1,e2,Mc)`` ordering an earlier version of this docstring wrongly
    assumed. Straight from ``RawMomentStandardize._forward_transform``:
    ``z0=log10(Mf)``, ``z1=Mr/Mf`` (logit), ``z2=Mc/Mr`` (logit), ``z3=M1/Mr``,
    ``z4=M2/Mr``. So ``x2``/``y2`` is concentration (``Mc/Mr``), and the
    ellipticity pair is ``(x3,x4)``/``(y3,y4)`` -- ONE SLOT LATER than the
    ``working``-branch 4-D chart (``e1,e2`` at 2,3) this class was originally
    written against, and Mc is at index 2, not 4. Both `_ellipticity` (dipole
    `D`, quadrupole `c`) and `_mc_shift` are wired to these corrected indices
    below; a version of this class briefly had them swapped (`_ellipticity`
    reading/writing `(x2,x3)` -- i.e. mixing concentration with one
    ellipticity component -- and `_mc_shift` writing `x4`, the OTHER
    ellipticity component, not `Mc` at all), fixed once the mismatch with the
    real chart order was found.

    Index 2 (``Mc/Mr``) gets its own additive shift, ``y[2] = x[2] +
    mc_shift``, structured exactly like the flux shift's base term ``s0`` --
    ``O(tr C_X)`` leading order (``mc_shift = T_n * net_mc(...)``), zero-init
    last layer (identity at init, same convention as every other coefficient
    here). This is deliberately NOT the Gaussian-ansatz-derived correction
    `models/centroid.py`'s `CentroidMarginalize` uses (`g(Mf,Mr,M1,M2) =
    (2*Mr^2+M1^2+M2^2)/Mf`, a closed-form identity that assumes a Gaussian
    profile) -- that formula bakes in exactly the profile-shape assumption
    this layer's whole design (a learned coefficient, no assumed profile)
    exists to avoid. `net_mc` reads ONLY the galaxy's own flux `x0` (plus the
    population-level noise trace/ellipticity, like `net_flux`) and NOT `x2`
    itself, specifically so the inverse has no circularity: `x0` is already
    recovered by the time `x2` needs to be un-shifted, so `x[2] = y[2] -
    mc_shift(x0, ...)` is a plain subtraction, not an implicit equation.
    `mc_shift` depends on `x0` (an output-independent input, already used by
    every other coefficient here) so it adds one more off-diagonal Jacobian
    entry (`d(y2)/d(x0) != 0`); no special-casing is needed because the
    log-det is already the full ``jax.jacfwd`` + ``slogdet`` of
    ``_raw_transform``, not a hand-derived block form.

    ``condition`` here is ``[g1, g2, C00, C01, C11]`` (the raw Sigma_X
    covariance components -- see ``bias.condition``), not the
    ``[g1, g2, log_scale, e1, e2]`` this class's ``working``-branch ancestor
    (and ``SigmaXCouplingLayer`` in this file) expects.  ``_unpack`` does the
    ``CX -> [log_scale, e1, e2]`` conversion via :func:`cx_to_sx_cond`
    locally, so every caller keeps passing the raw covariance.
    """

    net_flux: CoeffNet     # (x0, log_scale_n, ehat2)      -> (1,)  s0 base (now reads the galaxy's own flux, see _s0/_solve_x0)
    net_size: CoeffNet     # (x0, log_scale_n, ehat2)      -> (1,)  g_s (UNCHANGED, no owne correction)
    net_dip: CoeffNet      # (x0, x1, log_scale_n, ehat2, x2) -> (1,)  D (dipole).
                           # Deliberately BLIND to the galaxy's own ellipticity --
                           # see `[[sigma-x-response-tensor-split]]` /
                           # `dev/sigma_x_shift_probe.py`: the empirical dipole
                           # response (Sigma_X's own trace-free anisotropy times a
                           # scalar gain) is uncorrelated with the galaxy's own
                           # (e1,e2) (r~0.03) and well predicted (R^2~0.75) by
                           # (x0,x1,x2) alone -- adding e_gal invariants here was
                           # the wrong conditioning for D specifically, which is
                           # why more net_dipquad capacity never closed the leak
                           # ([[psfe-leak-is-not-an-optimization-problem]]).
    net_quad: CoeffNet     # (x0, x1, log_scale_n, ehat2, e_gal_mag_sq_n, e_gal_dot_psf_n, x2) -> (1,)  c (quadrupole).
                           # UNCHANGED from the old net_dipquad's c half -- c's
                           # bilinear coupling to the galaxy's OWN (x3,x4) is the
                           # empirically-real "isotropic Sigma_X dilutes the
                           # galaxy's own ellipticity" effect (measured corr -0.46
                           # against the galaxy's own e1), so keeping e_gal
                           # invariants here is correct, unlike for D.
    net_flux_e: CoeffNet   # (log1p(|e_final|^2),)         -> (1,)  s0 "own final ellipticity" correction (NEW)
    net_mc: CoeffNet       # (x0, log_scale_n, ehat2)      -> (1,)  Mc additive shift (NEW, 5-D extension)
    net_eown: CoeffNet     # (x0, x1, x2, log1p|x34|^2, log_scale_n, ehat2) -> (1,)  h: ISOTROPIC
                           # rescaling (1 + h) of the galaxy's OWN spin-2 slots, independent of
                           # kappa.  D e and c.proj.e both carry Sigma_X's own ellipticity, so for
                           # a round Sigma_X they vanish and, without this, the only ellipticity
                           # change left was 1/kappa(flux) -- tied to the size change and blind to
                           # size/|e| (dev/centroid_e_response.py: layer/copies 0.81 -> 0.62).
    net_K: CoeffNet        # (x0, x1, x2, |e_gal|^2) -> (9,)  real coefficients of the centroid's
                           # shear response A(g, x) -- see `_A`.  The ONLY place g enters this layer.
    _cond_dim: int = eqx.field(static=True)
    _log_scale_mean: float = eqx.field(static=True)
    _e_mag_sq_scale: float = eqx.field(static=True)
    # NOT static, unlike the other constants here: `_size_loc` is a chart
    # statistic (`chart.mean[1] / chart.std[1]`, see `bulk.build_flow`'s
    # docstring), and `RawMomentStandardize.mean/std` are TRAINABLE and move
    # substantially during `bulk.train` -- the same staleness
    # `bulk.sync_chart_constants` already fixes for `ShearResponse`'s
    # `chart_loc`/`chart_scale`.  A `static` python float can't be resynced
    # after a warm-start graft (it isn't a pytree leaf, so it never reaches
    # the serialized checkpoint at all -- reloading a checkpoint always
    # reconstructs it from whatever `size_loc=` a FRESH `build_flow` call
    # passed at construction, silently discarding any later fix). Making it
    # a genuine (non-trainable) array leaf, exactly the pattern `chart_loc`/
    # `chart_scale`/`e_scale` already use in `models/shear.py`, is what lets
    # `sync_chart_constants` fix it with a normal `eqx.tree_at` and lets the
    # fixed value actually survive a save/load round trip.
    _size_loc: jax.Array = eqx.field(default=None)
    _g_s_max: float = eqx.field(static=True)
    _s0_e_max: float = eqx.field(static=True)
    _D_max: float = eqx.field(static=True)
    _h_max: float = eqx.field(static=True)
    # Static (so old checkpoints' leaf structure is unchanged): True makes
    # this layer ignore g entirely (same "kernel is fixed" path `_cond_dim ==
    # 3` already takes -- see `_kernel_fixed`), even though the condition is
    # still the chain's 5-vector (flowjax's `Chain` needs every layer to share
    # one `cond_shape`, see `flowjax.utils.merge_cond_shapes`).  Lets
    # `bulk.build_flow(..., adapter=True)` evaluate this layer once per draw
    # outside the g-autodiff (`bias.split_centroid`) while the shear response
    # moves to `CentroidShearAdapter` instead.
    g_blind: bool = eqx.field(static=True, default=False)
    # `scale_inv` (2026-11-05, RESULTS 5.21): the exact scaling symmetry of centroid marginalisation,
    # (I, Sigma_X) -> (c I, c^2 Sigma_X) => G(c M; c^2 Sigma_X) = c G(M; Sigma_X), built in.  Every coefficient
    # then depends on the galaxy's flux and Sigma_X only through the invariant
    #   nu_n = log_scale_n - nu_k * x0  =  ln det(Sigma_X)^(1/2) - 2 ln Mf  (+ const),
    # nu_k = 2 ln10 chart.std[0] (chart slot 0 = standardised log10 Mf; resynced by `bulk.sync_chart_constants`),
    # with prefactor exp(nu_n) in place of T_n and no separate x0 input.  Static flag + None leaf when off, so old
    # checkpoints load unchanged.  `_cin` is the one place this enters.
    scale_inv: bool = eqx.field(static=True, default=False)
    _nu_k: jax.Array = eqx.field(default=None)
    # `size_offset` (2026-11-09, FINAL_VALIDATION_RESULTS.md "Structural cause"): an ADDITIVE shift of the size slot,
    # y1 = kappa x1 + size_loc (kappa - 1) + s1(x0, Sigma_X).  Without it the size map is a pure scaling about the fixed
    # pivot -size_loc, so the copy-mean shift is forced to be prop. to (x1 + size_loc); the true recentring shift is ~flat
    # in size, and the mx4 layers captured 0.60 of it for the largest galaxies, 1.05 for the smallest.  s1 reads x0 and
    # Sigma_X only (like kappa and `_mc_shift`), so the inverse stays a subtraction and the log-det is unchanged.  None
    # leaf when off: old checkpoints load unchanged.
    net_size_add: CoeffNet = eqx.field(default=None)
    # `mc_size` (2026-11-09, FINAL_VALIDATION_RESULTS.md "What is left in the corner"): the concentration slot's shift
    # gains a SIZE input, y2 = x2 + mc(x0, Sigma_X) + mc2(x0, x1, Sigma_X).  `_mc_shift` alone reads flux and Sigma_X only,
    # so it cannot follow the recentring's concentration shift across size (faint large galaxies: z2 +0.006 off).  x1 is
    # recovered before x2 in `_inverse_at`, so the inverse stays a subtraction and the log-det is unchanged.  None when off.
    net_mc_add: CoeffNet = eqx.field(default=None)
    # `spin0_tri` (2026-11-09, FINAL_VALIDATION_RESULTS.md "shared spin-0 structure"): the three spin-0 shifts share
    # one structure -- the recentring shifts flux, size and concentration by the same mechanism (the centroid offset's
    # covariance acting on each moment's curvature), so each should see flux, size, concentration, |e| and Sigma_X.  A
    # TRIANGULAR order keeps both directions cheap: forward y34 (inputs) -> y2 = ... + t2(x0, x1, |y34|) ->
    # y1 = ... + t1(x0, y2, |y34|) -> y0 = x0 + s0(x0, ...) + t0(x0, y1, y2, |y34|); inverse x0 by the existing
    # bisection (y1, y2, y34 known), then x1, x2 by subtraction, then the ellipticity Picard.  The Jacobian is a
    # product of one-slot updates, so log|det| = log|1 + ds0/dx0| (at fixed outputs) + log kappa + log|det B|, as before.
    # Each net reads [flux, two spin-0 features, log1p|y34|^2, Sigma_X scale, Sigma_X ellipticity].  None when off.
    net_t0: CoeffNet = eqx.field(default=None)
    net_t1: CoeffNet = eqx.field(default=None)
    net_t2: CoeffNet = eqx.field(default=None)
    # spin0_tri == 2 (2026-11-09): the same nets WITHOUT the output-|e| input.  With it (== 1) the shifts opened a shear
    # response channel the g = 0 copy-mean regression barely constrains (wrong implicit response at low Sigma_X, Sigma_X
    # scan failure, FINAL_VALIDATION_RESULTS.md).  Static, so == 1 checkpoints load unchanged.
    _tri_noe: bool = eqx.field(static=True, default=False)
    # `vel` (2026-11-09, FINAL_VALIDATION_RESULTS.md "analytic response cancellation"): a frozen snapshot of the chain's
    # ShearResponse (re-pointed by `bulk.sync_chart_constants`, kept out of every trainable filter).  When set the layer
    # adds w = B(x) g, B = (I - J_F(x)) v(F(x)), v the shear stage's template velocity at the layer's output.  At fixed
    # latent the copy mean then moves with its template's own velocity -- the g-blind map's implicit response J_F^-1 v
    # (an e-shrink that answered the copy-mean PLACEMENT, not the copies' shear response) cancels exactly -- and the
    # adapter carries only the physical centroid response.  Linear in g with g-blind coefficients (`cancel_B`), so
    # `bias.py` can still hoist the layer out of the g-autodiff.  None when off: old checkpoints load unchanged.
    vel: AbstractBijection = eqx.field(default=None)

    def __init__(
        self,
        key,
        nn_width=32,
        nn_depth=2,
        activation=jnn.silu,
        full_cond_dim=5,
        log_scale_mean=12.0,
        e_max=0.2,
        size_loc=0.0,
        g_s_max=1.0,
        s0_e_max=1.0,
        D_max=5.0,
        h_max=0.5,
        g_blind=False,
        scale_inv=False,
        nu_k=1.0,
        size_offset=False,
        mc_size=False,
        spin0_tri=False,
        vel=None,
    ):
        self._cond_dim = full_cond_dim
        self.g_blind = bool(g_blind)
        assert vel is None or self.g_blind, "vel (the response cancellation) needs g_blind"
        self.vel = vel
        # net_K (the non-g_blind centroid shear response) still reads x0 directly, so only g_blind layers can claim it
        assert not scale_inv or self.g_blind, "scale_inv needs g_blind (net_K is not scale-invariant)"
        self.scale_inv = bool(scale_inv)
        if self.scale_inv:
            self._nu_k = non_trainable(jnp.asarray(nu_k, dtype=jnp.float32))
        self._log_scale_mean = float(log_scale_mean)
        self._e_mag_sq_scale = float(e_max**2)
        self._size_loc = non_trainable(jnp.asarray(size_loc, dtype=jnp.float32))
        self._g_s_max = float(g_s_max)
        self._s0_e_max = float(s0_e_max)
        # Unlike `c` (already tanh-bounded via `_size_loc`... no -- via its
        # own tanh below), `D` was originally left UNBOUNDED: the one-shot
        # closed-form inverse this class used before `_solve_ell`'s Picard
        # iteration was exact algebra for ANY `D` (affine map, always
        # invertible). The Picard fixed point has no such guarantee -- an
        # unbounded `D` under off-nominal weights (e.g.
        # `test_block_survives_large_weights_and_outliers`'s scale=3.0
        # stress case) blew up the iteration even with `_ell_gal_invariants`
        # already bounding net_dipquad's INPUT, since large weights alone
        # can still produce a large OUTPUT for any bounded input. `D_max`
        # generous enough (5.0) to be far above any value trained checkpoints
        # actually produce (empirically small dipole shifts, see
        # `check_sigmax`'s "layer shift" printout) -- this should not change
        # trained behavior, only cap the untrained/adversarial-weight case.
        self._D_max = float(D_max)
        self._h_max = float(h_max)
        k0, k1, k2, k3, k4, k5, k6, k7 = jr.split(key, 8)
        nets = [
            CoeffNet(k0, 3, 1, nn_width, nn_depth, activation),  # net_flux (x0, log_scale_n, ehat2)
            CoeffNet(k1, 3, 1, nn_width, nn_depth, activation),  # net_size
            # net_dip: small on purpose -- (x0,x1,x2) alone gets R^2~0.75 on
            # the true dipole gain (see net_dip's field comment), so this is
            # a scalar-invariant-only function, not the harder galaxy-
            # orientation-dependent job net_quad still has.
            CoeffNet(k2, 5, 1, nn_width, nn_depth, activation),  # net_dip
            # net_quad keeps the old net_dipquad's extra capacity -- it's
            # the half of the old shared trunk that legitimately needs the
            # galaxy's own ellipticity ([[psfe-leak-not-a-training-density-gap]]).
            CoeffNet(k5, 7, 1, nn_width * 2, nn_depth, activation),  # net_quad
            CoeffNet(k3, 1, 1, nn_width, nn_depth, activation),  # net_flux_e
            CoeffNet(k4, 3, 1, nn_width, nn_depth, activation),  # net_mc (5-D extension)
            CoeffNet(k6, 4, 9, nn_width, nn_depth, activation),  # net_K
            CoeffNet(k7, 6, 1, nn_width, nn_depth, activation),  # net_eown
        ]
        # Zero each net's final layer -> all coefficients start at 0, so the
        # layer is the identity at init (same convention as SigmaXCouplingLayer).
        nets = [_zero_last_layer(n) for n in nets]
        (self.net_flux, self.net_size, self.net_dip, self.net_quad, self.net_flux_e,
         self.net_mc, self.net_K, self.net_eown) = nets
        # K starts at the global least-squares affine shear of X (c0 ~ 0.6,
        # dev/fit_centroid_K.py), not at 0: a fresh layer is already sane.
        self.net_K = eqx.tree_at(lambda n: n.layers[-1].bias, self.net_K,
                                 jnp.zeros(9).at[0].set(0.6))
        self.net_size_add = (_zero_last_layer(CoeffNet(jr.fold_in(key, 11), 3, 1, nn_width, nn_depth, activation))
                             if size_offset else None)
        self.net_mc_add = (_zero_last_layer(CoeffNet(jr.fold_in(key, 12), 4, 1, nn_width, nn_depth, activation))
                           if mc_size else None)
        self._tri_noe = int(spin0_tri) == 2
        n_in = 5 if self._tri_noe else 6
        tri = [(_zero_last_layer(CoeffNet(jr.fold_in(key, 13 + i), n_in, 1, nn_width, nn_depth, activation))
                if spin0_tri else None) for i in range(3)]
        self.net_t0, self.net_t1, self.net_t2 = tri

    @property
    def shape(self):
        return (5,)

    @property
    def cond_shape(self):
        return (self._cond_dim,)

    @property
    def _kernel_fixed(self):
        """True wherever `_sigma_eff` must return the raw `CX` unchanged: a
        standalone (3,)-conditioned layer (`g` not even in the condition) or
        a 5-wide `g_blind` one (`g` present but ignored).  The three places
        that used to special-case `self._cond_dim == 3` alone -- `_sigma_eff`,
        `_fwd_log_det`'s closed-form branch, and the refinement-loop skip in
        `inverse_and_log_det` -- all apply equally to `g_blind`, so they share
        this one property instead of drifting out of sync."""
        return self._cond_dim == 3 or self.g_blind

    def _raw_cx(self, condition):
        # `condition` is [g1, g2, C00, C01, C11] when chained with shear, or
        # bare [C00, C01, C11] when standalone (self._cond_dim is 5 or 3
        # respectively -- see `bulk.build_flow`). The last three are always C.
        off = self._cond_dim - 3
        return jnp.array([[condition[off], condition[off + 1]],
                          [condition[off + 1], condition[off + 2]]])

    def _unpack(self, CX):
        """Sigma_X invariants of the 2x2 kernel `CX` (raw C, or `_sigma_eff`)."""
        log_scale, e1, e2 = cx_to_sx_cond(CX)
        log_scale_n = log_scale - self._log_scale_mean
        e_mag_sq = e1**2 + e2**2
        e_mag_sq_n = e_mag_sq / (self._e_mag_sq_scale + 1e-8)
        T_n = jnp.exp(log_scale_n)  # analytic C_X scaling factored out, as in SigmaXCouplingLayer
        return log_scale_n, e1, e2, e_mag_sq, e_mag_sq_n, T_n

    def _cin(self, x0, log_scale_n, T_n):
        """(flux input, Sigma_X scale input, prefactor) for every coefficient net.  Off: (x0 clipped, log_scale_n,
        T_n), the old inputs exactly.  `scale_inv`: (0, scaled nu, exp(nu)), nu clipped to [_NU_LO, _NU_HI] (see
        `_nu_inputs`): every coefficient is a function of nu alone, so the symmetry is exact inside the clip, and
        constant outside it, so `_solve_x0`'s bracket argument holds."""
        xb = _bound_coeff_input(x0)
        if not self.scale_inv:
            return xb, log_scale_n, T_n
        nu_in, T = _nu_inputs(log_scale_n, x0, unwrap(self._nu_k))
        return 0.0 * xb, nu_in, T

    def _A(self, x, g):
        """Centroid shear response X(g) = A X, to 2nd order in g, from the
        galaxy's OWN observed moments x.  Complex X = X1+iX2 (spin 1),
        g, e = x3+ix4 (spin 2); every term below is spin 1, so A is rotation-
        equivariant by construction, and parity makes the 9 coefficients real:
          1st order:        g X*,  g* e X,  g e* X,  g* e^2 X*
          2nd order (x1/2): g^2 e*^2 X,  g^2 e* X*,  |g|^2 X,  |g|^2 e X*,  g*^2 e^2 X
        A copy's weight N(X(g); 0, C) is then N(X; 0, A^-1 C A^-T) up to
        1/|det A| -- see `_sigma_eff`."""
        x0, x1, x2, x3, x4 = x
        e = jax.lax.complex(x3, x4)
        gc = jax.lax.complex(g[0], g[1])
        c = self.net_K(jnp.array([_bound_coeff_input(x0), _bound_coeff_input(x1),
                                  _bound_coeff_input(x2), jnp.log1p(x3**2 + x4**2)]))
        ec, gcc = jnp.conj(e), jnp.conj(gc)
        on_x = (c[1] * gcc * e + c[2] * gc * ec
                + 0.5 * (c[4] * gc**2 * ec**2 + c[6] * gc * gcc + c[8] * gcc**2 * e**2))
        on_xc = (c[0] * gc + c[3] * gcc * e**2
                 + 0.5 * (c[5] * gc**2 * ec + c[7] * gc * gcc * e))
        # u X  -> [[Re u, -Im u], [Im u, Re u]];  u X* -> [[Re u, Im u], [Im u, -Re u]]
        M = (jnp.array([[on_x.real, -on_x.imag], [on_x.imag, on_x.real]])
             + jnp.array([[on_xc.real, on_xc.imag], [on_xc.imag, -on_xc.real]]))
        return jnp.eye(2) + M

    def _sigma_eff(self, x, condition):
        """A^-1 C A^-T: the kernel an UNSHEARED centroid sees when the sheared
        one is weighted by C.  Exactly C at g = 0.
        ponytail: drops the 1/|det A| weight factor, which a normalised flow
        can't carry; the template-sum --kfit check says the rest is ~85% of
        the reweight term."""
        CX = self._raw_cx(condition)
        if self._kernel_fixed:
            return CX
        Ainv = jnp.linalg.inv(self._A(x, condition[:2]))
        return Ainv @ CX @ Ainv.T

    def _h(self, x0, x1, x2, x3, x4, log_scale_n, e_mag_sq_n, T_n):
        """Isotropic own-ellipticity rescaling h (see `net_eown`): bounded like
        D, and O(T) like every other C_X response, so h -> 0 as Sigma_X -> 0."""
        xb, log_scale_n, T_n = self._cin(x0, log_scale_n, T_n)
        h_in = jnp.array([xb, _bound_coeff_input(x1), _bound_coeff_input(x2),
                          jnp.log1p(x3 * x3 + x4 * x4), log_scale_n, e_mag_sq_n])
        return self._h_max * jnn.tanh(T_n * self.net_eown(h_in)[0] / self._h_max)

    def _ellipticity(self, x0, x1, x2, x3, x4, e1, e2, log_scale_n, e_mag_sq_n, T_n):
        """The (x0,x1)->D,c map is UNCHANGED from SigmaXCouplingLayer in that
        it is still safe to compute before the flux transform in BOTH
        directions (forward: x0,x1 given; inverse: recovered first, see
        below) -- but ``net_dipquad`` itself now ALSO reads the galaxy's own
        ellipticity ``(x3,x4)`` (via two saturating invariants, see
        :func:`_ell_gal_invariants`) AND its own concentration ``x2``
        (``Mc/Mr``), closing a diagnosed leak: ``dc2 ~ e_gal.e_psf`` and a
        ``|e_gal|^2`` term the isotropic-in-e_gal-only ``D,c`` of the old
        version could not structurally reproduce, plus a chronic ~18-20%
        ellipticity-response undershoot present even at ``e_psf=0``
        (`check_sigmax`, every checkpoint back to the original un-anisotropic
        `SigmaXBlockLayer`). That undershoot survives more steps/capacity
        ([[psfe-leak-is-not-an-optimization-problem]]) because it isn't an
        optimization problem: at the POPULATION level `check_sigmax`'s
        response ratio is a covariance projection onto `e0`, and `e0` is
        already part of the 5-moment conditioning set, so a Bayes-optimal
        `D,c` would hit ratio 1.0 exactly regardless of the real per-galaxy
        ``Var[.|moments]`` floor ([[centroid-var-floor-quantified]]) -- the
        gap is `D,c`'s FUNCTIONAL FORM failing to use information already in
        the catalog, not missing information. `Mc/Mr` is directly measured
        (BFD's one measured piece of the 4th moment) but was previously
        routed only to `net_mc`'s own shift, never to `net_dipquad` -- a
        quick regression of the response residual against it, controlling
        for the invariants `net_dipquad` already saw, found 6.4 sigma.

        The bilinear composition below (``m3,m4``) is ``x + D*E + c*proj*E``,
        ``proj = e1*x3 + e2*x4 = Re[E * conj(X)]`` -- the unique rotation-
        covariant form. Two spin-2 fields (``E``, the Sigma_X ellipticity, and
        ``X=(x3,x4)``, the galaxy shape) admit no bilinear combination linear
        in each that is itself spin-2: ``E*X`` is spin+4, ``E*conj(X)`` and
        ``conj(E)*X`` are spin 0, ``conj(E)*conj(X)`` is spin-4. A term
        proportional to ``E*conj(X)`` -- i.e. adding the raw complex product
        directly to ``X``, as an earlier version of this code did -- adds a
        spin-0 quantity to a spin-2 one and is NOT covariant (confirmed
        numerically: a coordinate rotation by theta produces a residual
        ~O(c*|E||X|) that does not vanish). The fix keeps the alignment-
        dependent scalar (``proj``, real and rotation-invariant, spin 0) but
        multiplies it onto ``E`` (spin 2) rather than adding the raw complex
        product to ``X`` -- same structure as the already-correct ``D*E``
        term, differing only in which invariant scalar multiplies ``E``.
        This bug was live in production (not just this docstring's stale
        claim) and is believed to be the mechanism behind the PSFE additive
        (``c1``/``c2``) leak: old BFD's own template/PQR formalism shows
        ZERO additive bias from PSF anisotropy at any tested shear/alignment
        (see PSFE_PROVENANCE.md), so a leak that vanishes when this layer is
        removed entirely (``--no-centroid``) was always this layer's own
        defect, not real physics the flow needed to learn.

        On the FORWARD path ``x2,x3,x4`` are given directly, so this is
        still a single closed-form evaluation, no circularity. `x2` is
        SAFE to add here for the INVERSE too, unlike `x3,x4`: it comes from
        a plain subtraction against `x0` alone (`_mc_shift`), so it is
        available before `_solve_ell`'s Picard iteration ever runs --
        see :meth:`_solve_ell`.

        Operates on the ellipticity pair, which is ``(x3,x4)`` in THIS chart
        (``z3=M1/Mr``, ``z4=M2/Mr`` -- see the class docstring), not
        ``(x2,x3)``.
        """
        ls_raw, tn_raw = log_scale_n, T_n            # _h re-derives its own inputs from the raw ones
        xb, log_scale_n, T_n = self._cin(x0, log_scale_n, T_n)
        g_s = self._g_s_max * jnn.tanh(
            T_n * self.net_size(jnp.array([xb, log_scale_n, e_mag_sq_n]))[0]
        )
        kappa = jnp.exp(g_s)
        # See `_ell_gal_invariants` for what these are and why the saturating
        # log1p form replaced a first cut that reused the PSF's own
        # `_e_mag_sq_scale` -- wrong scale for a galaxy ellipticity, and it
        # regressed the response-ratio check.
        e_gal_mag_sq_n, e_gal_dot_psf_n = _ell_gal_invariants(x3, x4, e1, e2)
        d_in = jnp.array([xb, _bound_coeff_input(x1), log_scale_n, e_mag_sq_n,
                           _bound_coeff_input(x2)])
        q_in = jnp.array([xb, _bound_coeff_input(x1), log_scale_n, e_mag_sq_n,
                           e_gal_mag_sq_n, e_gal_dot_psf_n, _bound_coeff_input(x2)])
        D_raw = self.net_dip(d_in)[0]
        c_raw = self.net_quad(q_in)[0]
        D = self._D_max * jnn.tanh(T_n * D_raw / self._D_max)
        c = jnn.tanh(T_n**2 * c_raw)
        proj = e1 * x3 + e2 * x4          # Re[E * conj(X)], real, rotation-invariant
        m3 = x3 + D * e1 + c * proj * e1
        m4 = x4 + D * e2 + c * proj * e2
        s = (1.0 + self._h(x0, x1, x2, x3, x4, ls_raw, e_mag_sq_n, tn_raw)) / kappa
        return m3 * s, m4 * s, kappa, D, c

    def _s0(self, x0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1=0.0, y2=0.0):
        """Flux shift: base (C_X + the galaxy's OWN flux `x0`, unlike
        SigmaXCouplingLayer -- see the class docstring's "5-D EXTENSION"
        note and `net_flux`'s FIX ONE) + a bounded correction reading the
        galaxy's OWN final ellipticity (y3,y4) -- always available (given
        directly on inverse, computed first on forward).

        Reading `x0` here makes ``y0 = x0 + s0(x0, ...)`` IMPLICIT in `x0`,
        so `inverse_and_log_det` can no longer recover `x0` by a plain
        subtraction -- see :meth:`_solve_x0`, which this class's own inverse
        now calls instead."""
        log_scale_n_raw, T_n_raw = log_scale_n, T_n
        xb, log_scale_n, T_n = self._cin(x0, log_scale_n, T_n)
        s0_base = T_n * self.net_flux(
            jnp.array([xb, log_scale_n, e_mag_sq_n]))[0]
        L = jnp.log1p(y3 * y3 + y4 * y4)
        s0_owne = self._s0_e_max * jnn.tanh(T_n * self.net_flux_e(jnp.array([L]))[0])
        # `spin0_tri`: the flux shift also reads the OUTPUT size and concentration (known before the x0 bisection);
        # `_tri` takes the RAW (x0, log_scale_n, T_n) and applies `_cin` itself
        return s0_base + s0_owne + self._tri(self.net_t0, x0, y1, y2, L, log_scale_n_raw, e_mag_sq_n, T_n_raw)

    #: Bisection bracket for :meth:`_solve_x0`, in ABSOLUTE `x0` (z-space)
    #: units -- NOT an offset from `y0`.  `s0`'s magnitude is driven by
    #: `T_n = exp(log_scale_n)`, which is unbounded (a large-|C_X| condition
    #: or large de-zeroed weights can make it many orders of magnitude
    #: bigger than 1), so `s0(x0)` itself can be enormous even at a
    #: perfectly ordinary `x0` -- i.e. `|y0 - x0|` is NOT a bound on `x0`'s
    #: own location, and bracketing around `y0` (an earlier version of this
    #: constant did that) misses the root entirely whenever `s0` is large.
    #: `_bound_coeff_input` clips `x0` at +-8 before `net_flux` ever sees
    #: it, so `s0(x0)` is CONSTANT for `|x0| > 8` and `f(x0) = x0 + s0(x0)`
    #: has slope exactly 1 there -- i.e. `f` is monotone outside a bounded
    #: band regardless of how large `s0` gets, and a fixed bracket wide
    #: enough to contain any physically-reachable `x0` (the off-manifold
    #: stress inputs in `tests/test_sigmax_block_layer.py` reach |x0|=20)
    #: is guaranteed to bracket the root as long as `f` does not fold
    #: *inside* [-8, 8] -- the one thing this bisection does not itself
    #: certify, mirroring `Spin2CouplingLayer`'s identical caveat.
    _S0_BRACKET_LO = -100.0
    _S0_BRACKET_HI = 100.0
    #: Bisection halvings for :meth:`_solve_x0`.  48 (`Spin2CouplingLayer`'s
    #: own count) resolves a bracket half this wide to float64 eps; 60 is
    #: used here for margin since `s0` is not analytically bounded away from
    #: chatter the way `Spin2CouplingLayer`'s `log1p` guard is.
    _S0_BISECT_STEPS = 60

    def _solve_x0(self, y0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1=0.0, y2=0.0):
        """Invert ``y0 = x0 + s0(x0, y3, y4, ...)`` for `x0` by bisection.

        `s0` now reads the galaxy's own flux (FIX ONE, see the class
        docstring), so unlike every other coefficient here its forward map
        is not a plain shift of an independently-known quantity -- `x0` is
        both the argument and (via `y0`) the target.  `Spin2CouplingLayer`
        already carries an identical no-closed-form-inverse case in this
        file (its radial stretch `T(q) = q*exp(2h(q))`), solved the same way:
        forward stays a direct evaluation (this method is never called from
        `transform_and_log_det`/`_raw_transform`, only from
        `inverse_and_log_det`), and only `sample`'s inverse pays the
        bisection.  Monotone by construction outside `_bound_coeff_input`'s
        +-8 clip (see `_S0_BRACKET`'s comment); nothing here enforces it
        inside that band, mirroring `Spin2CouplingLayer`'s own
        `check_monotone`-flagged, not analytically excluded, fold risk.

        The bisection ITSELF is differentiated via `_solve_x0_ift`'s
        implicit-function-theorem `custom_jvp`, not by autodiff-through-the-
        loop: `jax.lax.scan`'s `jnp.where(below, ...)` branches on a boolean
        comparison, and JAX's `<` carries no gradient, so a plain `jacfwd`
        of the bisection above returns EXACTLY ZERO for `dx0/dy0` -- caught
        by `tests/test_psi_logdet.py` as a singular (`-inf` log-det) `Psi`
        Jacobian at `g=0`, where the true Jacobian is the identity.

        `custom_jvp` needs its differentiable argument to be a pytree of
        arrays, and `self` (an `eqx.Module`) also carries non-array leaves
        (each `CoeffNet`'s activation function) -- so it is split into
        `(params, static)` here and only `params` crosses the `custom_jvp`
        boundary, exactly as `eqx.filter_jit` does internally.
        """
        params, static = eqx.partition(self, eqx.is_inexact_array)
        return _solve_x0_ift(static, params, y0, y3, y4, log_scale_n,
                              e_mag_sq_n, T_n, y1 + 0.0 * y0, y2 + 0.0 * y0)

    def _solve_x0_bisect(self, y0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1=0.0, y2=0.0):
        """Numeric root only, no gradient guarantees -- see `_solve_x0_ift`."""
        def f(x0):
            return x0 + self._s0(x0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2)

        def step(bounds, _):
            lo, hi = bounds
            mid = 0.5 * (lo + hi)
            below = f(mid) < y0
            return (jnp.where(below, mid, lo), jnp.where(below, hi, mid)), None

        lo0 = self._S0_BRACKET_LO + 0.0 * y0
        hi0 = self._S0_BRACKET_HI + 0.0 * y0
        (lo, hi), _ = jax.lax.scan(step, (lo0, hi0), None,
                                   length=self._S0_BISECT_STEPS)
        return 0.5 * (lo + hi)

    def _tri(self, net, x0, a, b, L, log_scale_n, e_mag_sq_n, T_n):
        """One `spin0_tri` shift: T_n net([flux, a, b, L, Sigma_X scale, Sigma_X ellipticity]); 0 when off."""
        if net is None:
            return 0.0
        xb, log_scale_n, T_n = self._cin(x0, log_scale_n, T_n)
        feats = [xb, _bound_coeff_input(a), _bound_coeff_input(b)] + ([] if self._tri_noe else [L]) + [log_scale_n, e_mag_sq_n]
        return T_n * net(jnp.array(feats))[0]

    def _size_add(self, x0, log_scale_n, e_mag_sq_n, T_n):
        """The size slot's additive shift s1 (`size_offset`, see the field): flux + C_X only, like `_mc_shift`, so
        the inverse is a subtraction.  0 when the layer has no `net_size_add`."""
        if self.net_size_add is None:
            return 0.0
        xb, log_scale_n, T_n = self._cin(x0, log_scale_n, T_n)
        return T_n * self.net_size_add(jnp.array([xb, log_scale_n, e_mag_sq_n]))[0]

    def _mc_add(self, x0, x1, log_scale_n, e_mag_sq_n, T_n):
        """The concentration slot's size-dependent extra shift (`mc_size`, see the field): 0 when off."""
        if self.net_mc_add is None:
            return 0.0
        xb, log_scale_n, T_n = self._cin(x0, log_scale_n, T_n)
        return T_n * self.net_mc_add(jnp.array([xb, _bound_coeff_input(x1), log_scale_n, e_mag_sq_n]))[0]

    def _mc_shift(self, x0, log_scale_n, e_mag_sq_n, T_n):
        """Mc/Mr's own additive shift (5-D extension, see the class
        docstring): flux + C_X only, deliberately NOT `x2`/`y2` (the slot it
        shifts) -- so the inverse below is a plain subtraction, not an
        implicit equation."""
        xb, log_scale_n, T_n = self._cin(x0, log_scale_n, T_n)
        return T_n * self.net_mc(
            jnp.array([xb, log_scale_n, e_mag_sq_n]))[0]

    def _ell_step(self, x3, x4, x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n,
                  isotropic_init=False):
        """One Picard iteration for the ellipticity inverse: given a CURRENT
        guess `(x3,x4)`, recompute `D,c` (now reading the galaxy's own
        ellipticity through it -- see `_ellipticity`) and re-run the closed-
        form Sherman-Morrison inverse of `_ellipticity`'s `I + c*outer(E,E)`
        map (`r3,r4`/`denom`/`x3,x4`) to produce the NEXT guess.
        `isotropic_init` is a Python
        (not traced) flag used only to build the starting point: it forces
        the two new invariants to 0, i.e. evaluates `D,c` as if they were
        still isotropic-in-`e_gal` -- the OLD closed form -- which is exactly
        `_solve_ell_picard`'s initial guess, since the new dependence is a
        perturbation on top of it.

        Used both inside `_solve_ell_picard`'s `lax.scan` (primal, no
        gradient needed) and, unrolled a single step, inside
        `_solve_ell_ift_jvp`'s IFT (where its Jacobian/jvp AT the converged
        root is what actually gets differentiated -- see that function).
        """
        ls_raw, tn_raw = log_scale_n, T_n            # _h re-derives its own inputs from the raw ones
        xb, log_scale_n, T_n = self._cin(x0, log_scale_n, T_n)
        g_s = self._g_s_max * jnn.tanh(
            T_n * self.net_size(jnp.array([xb, log_scale_n, e_mag_sq_n]))[0]
        )
        kappa = jnp.exp(g_s)
        if isotropic_init:
            # log1p(0)=0 and sign(0)*log1p(0)=0, so this is still the same
            # "evaluate D,c as isotropic-in-e_gal" starting point.
            e_gal_mag_sq_n = 0.0 * x3
            e_gal_dot_psf_n = 0.0 * x3
        else:
            e_gal_mag_sq_n, e_gal_dot_psf_n = _ell_gal_invariants(x3, x4, e1, e2)
        d_in = jnp.array([xb, _bound_coeff_input(x1), log_scale_n, e_mag_sq_n,
                           _bound_coeff_input(x2)])
        q_in = jnp.array([xb, _bound_coeff_input(x1), log_scale_n, e_mag_sq_n,
                           e_gal_mag_sq_n, e_gal_dot_psf_n, _bound_coeff_input(x2)])
        D_raw = self.net_dip(d_in)[0]
        c_raw = self.net_quad(q_in)[0]
        D = self._D_max * jnn.tanh(T_n * D_raw / self._D_max)
        c = jnn.tanh(T_n**2 * c_raw)
        e_mag_sq = e1**2 + e2**2
        # (1 + h) read at the CURRENT guess (x3, x4): one more Picard-iterated
        # dependence, same as D, c reading the galaxy's own ellipticity.
        kh = kappa / (1.0 + self._h(x0, x1, x2, x3, x4, ls_raw, e_mag_sq_n, tn_raw))
        r3 = kh * y3 - D * e1
        r4 = kh * y4 - D * e2
        # invert (r3,r4) = (I + c*outer(E,E)) @ (x3,x4) via Sherman-Morrison:
        # (I + c*E E^T)^-1 = I - c*E E^T / (1 + c|E|^2), matching the new
        # covariant `_ellipticity` (proj*E, not the old antisymmetric form).
        denom = 1.0 + c * e_mag_sq
        proj_r = e1 * r3 + e2 * r4
        x3_new = r3 - c * e1 * proj_r / denom
        x4_new = r4 - c * e2 * proj_r / denom
        return x3_new, x4_new

    #: Fixed Picard-iteration count for :meth:`_solve_ell_picard`. There is
    #: no 1-D bracket/monotonicity argument available here (this is a 2x2
    #: fixed point, not a scalar root), so unlike `_S0_BISECT_STEPS` this
    #: is not "resolves a bracket to float eps" but "enough contraction
    #: steps" -- contraction itself relies on `D,c` staying small (`D` is
    #: `T_n` times a raw net output, `c` is tanh-bounded, and BOTH nets are
    #: zero-init, see `__init__`) rather than being analytically proven,
    #: mirroring `_solve_x0_bisect`'s own "not analytically excluded" caveat
    #: for its monotonicity assumption.
    _ELL_FIXEDPOINT_STEPS = 20

    def _solve_ell_picard(self, x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n):
        """Numeric fixed point only, no gradient guarantees -- see
        `_solve_ell_ift`. Initializes `(x3,x4)` from the OLD closed form
        (`_ell_step` with `isotropic_init=True`, i.e. `D,c` evaluated as if
        isotropic in the galaxy's own ellipticity) and Picard-iterates
        `_ell_step` `_ELL_FIXEDPOINT_STEPS` times. There is no natural
        bracket to bisect on in 2D (unlike `_solve_x0_bisect`'s scalar
        `f`), so this is fixed-point (Picard) iteration, not bisection.
        `x2` (Mc/Mr) is a FIXED input throughout -- unlike `(x3,x4)` it is
        not itself being solved for, it's just one more `net_dipquad`
        conditioning value already recovered by the caller (a plain
        subtraction, see `_ellipticity`'s docstring)."""
        x3_0, x4_0 = self._ell_step(0.0 * y3, 0.0 * y4, x0, x1, x2, y3, y4, e1, e2,
                                     log_scale_n, e_mag_sq_n, T_n, isotropic_init=True)

        def step(carry, _):
            x3, x4 = carry
            x3n, x4n = self._ell_step(x3, x4, x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n)
            return (x3n, x4n), None

        (x3, x4), _ = jax.lax.scan(step, (x3_0, x4_0), None, length=self._ELL_FIXEDPOINT_STEPS)
        return x3, x4

    def _solve_ell(self, x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n):
        """Invert `_ellipticity`'s `(x3,x4) -> (y3,y4)` map for `(x3,x4)`,
        now that `D,c` depend on `(x3,x4)` themselves (see the class
        docstring / `_ellipticity`) -- a genuine 2x2 implicit equation,
        solved the same way `_solve_x0` solves ITS implicit equation:
        `_solve_ell_picard`'s `lax.scan` fixed point is differentiated via
        `_solve_ell_ift`'s implicit-function-theorem `custom_jvp`, not by
        autodiff-through-the-loop -- the scan carries no useful gradient for
        the identical reason `_solve_x0`'s bisection doesn't (branching /
        loop-carried numerics, not a differentiable closed form).

        `self` is split into `(params, static)` for the same reason
        `_solve_x0` does -- see its docstring."""
        params, static = eqx.partition(self, eqx.is_inexact_array)
        return _solve_ell_ift(static, params, x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n)

    def _raw_transform(self, x, condition):
        # g enters ONLY through the effective kernel (`_sigma_eff`).
        log_scale_n, e1, e2, _, e_mag_sq_n, T_n = self._unpack(self._sigma_eff(x, condition))
        x0, x1, x2, x3, x4 = x
        y3, y4, kappa, _, _ = self._ellipticity(x0, x1, x2, x3, x4, e1, e2, log_scale_n, e_mag_sq_n, T_n)
        s0 = self._s0(x0, y3, y4, log_scale_n, e_mag_sq_n, T_n)
        c1 = unwrap(self._size_loc)
        L34 = jnp.log1p(y3 * y3 + y4 * y4)
        y2 = (x2 + self._mc_shift(x0, log_scale_n, e_mag_sq_n, T_n) + self._mc_add(x0, x1, log_scale_n, e_mag_sq_n, T_n)
              + self._tri(self.net_t2, x0, x1, 0.0, L34, log_scale_n, e_mag_sq_n, T_n))
        y1 = (kappa * x1 + c1 * (kappa - 1.0) + self._size_add(x0, log_scale_n, e_mag_sq_n, T_n)
              + self._tri(self.net_t1, x0, y2, 0.0, L34, log_scale_n, e_mag_sq_n, T_n))
        if self.net_t0 is not None:   # the flux shift reads the output size/concentration (spin0_tri)
            s0 = self._s0(x0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2)
        y0 = x0 + s0
        return jnp.stack([y0, y1, y2, y3, y4])

    def cancel_B(self, x, condition):
        """(5, 2) coefficient of g in the response cancellation at data point x: (I - J_F(x)) v(F(x)), with
        v = -[dS/dz]^-1 dS/dg the frozen shear snapshot's template velocity at g = 0 (see the `vel` field)."""
        c0 = condition.at[:2].set(0.0)
        f = lambda xx: self._raw_transform(xx, c0)
        y0, JF = f(x), jax.jacfwd(f)(x)
        S = jax.tree.map(lambda a: jax.lax.stop_gradient(a) if eqx.is_array(a) else a, self.vel)
        Jz = jax.jacfwd(lambda z: S.transform(z, c0))(y0)
        Jg = jax.jacfwd(lambda g: S.transform(y0, c0.at[:2].set(g)))(jnp.zeros(2, y0.dtype))
        return (jnp.eye(5, dtype=y0.dtype) - JF) @ (-jnp.linalg.solve(Jz, Jg))

    def _fwd_cancel(self, x, condition):
        return self._raw_transform(x, condition) + self.cancel_B(x, condition) @ condition[:2]

    def transform_and_log_det(self, x, condition=None):
        if self.vel is not None:   # log-det by autodiff: the cancellation's B(x) g has no closed form
            return self._fwd_cancel(x, condition), jnp.linalg.slogdet(jax.jacfwd(self._fwd_cancel)(x, condition))[1]
        y = self._raw_transform(x, condition)
        return y, self._fwd_log_det(x, condition)

    def _fwd_log_det(self, x, condition):
        """log|det d(_raw_transform)/dx| by autodiff, including the x-dependence
        of `_sigma_eff`.  Both directions go through here.

        For `_cond_dim == 3` the kernel is x-independent (`_sigma_eff` just
        returns the raw `CX`, see that method), so `_raw_transform` factors
        exactly as F2 o F1:

          F1: x -> (x0, y1, y2, y3, y4), block lower-triangular in the
              blocks x0 | x1 | x2 | (x3, x4) -- `y1 = kappa(x0)*x1 + ...`
              and `y2 = x2 + mc_shift(x0, ...)` each only add an x0-column
              entry to an otherwise-diagonal row, and `(y3, y4) =
              _ellipticity(x0..x4, ...)` is the only row reading everything
              -- so `det(J_F1) = 1 * kappa * 1 * det(B)`,
              `B = d(y3, y4)/d(x3, x4)` at fixed `x0, x1, x2`.
          F2: (x0, w1..w4) -> (x0 + s0(x0, w3, w4, ...), w1..w4), triangular
              with diagonal `1 + ds0/dx0` at FIXED `(w3, w4) = (y3, y4)` (the
              `ds0/dw3`, `ds0/dw4` entries sit in row 0 but columns 3, 4 are
              picked out verbatim by rows 3, 4, so they never enter the
              determinant) -- `det(J_F2) = 1 + ds0/dx0`.

        Hence `log|det J| = log|1 + ds0/dx0| + log(kappa) + log|det B|`
        exactly (`log(kappa) = g_s` since `kappa = exp(g_s)`).  Checked
        against this method's own `jacfwd`+`slogdet` by
        `tests/test_sigmax_block_layer.py::test_cond3_closed_form_logdet_matches_jacfwd`.
        The `_cond_dim == 5` path (g != 0, `_sigma_eff` depends on x through
        `_A`) is unchanged below -- no comparable closed form was attempted
        there.  `g_blind` takes the SAME closed-form branch as `_cond_dim ==
        3` (see `_kernel_fixed`): `_sigma_eff` returns the raw `CX` either
        way, so the factorisation argument above is unaffected by which of
        the two made it true.
        """
        if self._kernel_fixed:
            log_scale_n, e1, e2, _, e_mag_sq_n, T_n = self._unpack(self._raw_cx(condition))
            x0, x1, x2, x3, x4 = x
            y3, y4, kappa, _, _ = self._ellipticity(
                x0, x1, x2, x3, x4, e1, e2, log_scale_n, e_mag_sq_n, T_n)
            # d s0/d x0 at FIXED (y3, y4) -- y3, y4 are the values _ellipticity
            # just produced at x, treated as constants here (that is what
            # "fixed (y3, y4)" means in F2 above).
            if self.net_t0 is None:
                y1f = y2f = 0.0
            else:   # spin0_tri: at FIXED output size/concentration too (the one-slot-update factorisation)
                yf = self._raw_transform(x, condition)
                y1f, y2f = yf[1], yf[2]
            ds0_dx0 = jax.grad(
                lambda a: self._s0(a, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1f, y2f)
            )(x0)

            def _ell34(v):
                # x0, x1, x2 closed over as constants: only net_quad's and
                # net_eown's dependence on (x3, x4) gets a tangent here.
                return jnp.stack(self._ellipticity(
                    x0, x1, x2, v[0], v[1], e1, e2, log_scale_n, e_mag_sq_n, T_n)[:2])

            B = jax.jacfwd(_ell34)(jnp.stack([x3, x4]))
            return (jnp.log(jnp.abs(1.0 + ds0_dx0)) + jnp.log(kappa)
                    + jnp.linalg.slogdet(B)[1])
        jac = jax.jacfwd(self._raw_transform, argnums=0)(x, condition)
        _, log_det = jnp.linalg.slogdet(jac)
        return log_det

    #: Picard passes for the cancellation's inverse F(x) + B(x) g = y: the error after k passes is O((g |dB/dx|)^k |B g|),
    #: ~1e-6 |B g| at |g| = 0.02 after 3.
    _CANCEL_STEPS = 3

    def inverse_and_log_det(self, y, condition=None):
        x = self._inverse_x(y, condition)
        if self.vel is None:
            return x, -self._fwd_log_det(x, condition)
        g = condition[:2]
        for _ in range(self._CANCEL_STEPS):
            x = self._inverse_x(y - self.cancel_B(x, condition) @ g, condition)
        return x, -jnp.linalg.slogdet(jax.jacfwd(self._fwd_cancel)(x, condition))[1]

    def _inverse_x(self, y, condition):
        """x of the g-blind map alone (no cancellation term); `train_sigmax`'s g = 0 regression calls it directly."""
        # `_sigma_eff` depends on the unknown x, so invert at the raw kernel
        # first, then refine x a fixed number of times.  At g = 0 the kernel
        # is x-independent and the first pass is already exact.
        # ponytail: 4 unrolled passes.  MEASURED 2026-10-02 (cv5 s2, 20k sn8r):
        # round trip 3e-5 at |g| = 0.02 but 2.9e-4 at |g| = 0.05 (pass 3 still
        # off by 1.4e-2) -- NOT a tight contraction past 0.02.  Fine for the
        # +-0.02 response term; anything evaluating it further out needs more.
        x = self._inverse_at(y, self._raw_cx(condition))
        if not self._kernel_fixed:
            # `_kernel_fixed`: `_sigma_eff` returns the raw CX regardless of
            # x (see that method), so every refinement pass above would just
            # recompute the identical `_inverse_at(y, CX)` -- skip them.
            for _ in range(4):
                x = self._inverse_at(y, self._sigma_eff(x, condition))
        return x

    def _inverse_at(self, y, CX):
        """Inverse of `_raw_transform` with the kernel held fixed at `CX`.
        y3,y4 (ellipticity) are GIVEN, so s0 (and hence x0) is immediately
        computable; x1 follows from x0; x2 (Mc/Mr) is a plain subtraction.
        x3,x4 are NOT closed-form -- D,c read the galaxy's own ellipticity
        (see `_ellipticity`), so they come from `_solve_ell` (Picard + IFT)."""
        log_scale_n, e1, e2, e_mag_sq, e_mag_sq_n, T_n = self._unpack(CX)
        y0, y1, y2, y3, y4 = y
        y3_ell, y4_ell = y3, y4

        # `s0` now reads the galaxy's OWN flux `x0` (FIX ONE, see the class
        # docstring / `_s0`), so `x0` can no longer be recovered by a plain
        # subtraction -- `_solve_x0` bisects `y0 = x0 + s0(x0, ...)` instead.
        x0 = self._solve_x0(y0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2)
        L34 = jnp.log1p(y3 * y3 + y4 * y4)

        xb, ls_c, tn_c = self._cin(x0, log_scale_n, T_n)   # local names: the calls below take the RAW inputs
        g_s = self._g_s_max * jnn.tanh(
            tn_c * self.net_size(jnp.array([xb, ls_c, e_mag_sq_n]))[0]
        )
        kappa = jnp.exp(g_s)
        c1 = unwrap(self._size_loc)
        x1 = (y1 - c1 * (kappa - 1.0) - self._size_add(x0, log_scale_n, e_mag_sq_n, T_n)
              - self._tri(self.net_t1, x0, y2, 0.0, L34, log_scale_n, e_mag_sq_n, T_n)) / kappa

        # x0 is already recovered above, so this is a plain subtraction (no
        # circularity -- see `_mc_shift`'s docstring). Computed BEFORE
        # `_solve_ell` (not after, as before `net_dipquad` read `x2`) so it
        # can be passed in as one more (fixed, non-iterated) conditioning
        # value -- see `_ellipticity`'s docstring.
        x2 = (y2 - self._mc_shift(x0, log_scale_n, e_mag_sq_n, T_n) - self._mc_add(x0, x1, log_scale_n, e_mag_sq_n, T_n)
              - self._tri(self.net_t2, x0, x1, 0.0, L34, log_scale_n, e_mag_sq_n, T_n))
        x3, x4 = self._solve_ell(x0, x1, x2, y3_ell, y4_ell, e1, e2, log_scale_n, e_mag_sq_n, T_n)

        return jnp.stack([x0, x1, x2, x3, x4])


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _solve_x0_ift(static, params, y0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2):
    """`SigmaXBlockLayer._solve_x0`'s numeric root, `custom_jvp`-wrapped.

    `static` is the non-array half of an `eqx.partition` of the layer
    (`_solve_x0` does the split); `params` is the array half and the only
    argument this function differentiates. The primal is exactly
    `eqx.combine(params, static)._solve_x0_bisect(...)`; the point of this
    wrapper is the JVP rule below, which replaces "differentiate through the
    bisection's loop" (whose gradient is identically zero, see
    `_solve_x0`'s docstring) with the implicit-function-theorem derivative of
    `f(x0) = x0 + layer._s0(x0, ...) = y0`.
    """
    layer = eqx.combine(params, static)
    return layer._solve_x0_bisect(y0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2)


@_solve_x0_ift.defjvp
def _solve_x0_ift_jvp(static, primals, tangents):
    params, y0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2 = primals
    params_dot, y0_dot, y3_dot, y4_dot, ls_dot, ems_dot, tn_dot, y1_dot, y2_dot = tangents
    layer = eqx.combine(params, static)
    x0 = layer._solve_x0_bisect(y0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2)

    def f(params_, x0_, y3_, y4_, ls_, ems_, tn_, y1_, y2_):
        layer_ = eqx.combine(params_, static)
        return x0_ + layer_._s0(x0_, y3_, y4_, ls_, ems_, tn_, y1_, y2_)

    # f_x0 = d(x0 + s0)/dx0 at the root -- IFT's denominator.
    f_x0 = jax.grad(f, argnums=1)(params, x0, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2)
    # f's total derivative w.r.t. everything EXCEPT x0 (held fixed at the
    # root), i.e. the -f_theta numerator via a single jvp.
    _, f_dot_rest = jax.jvp(
        lambda p, a, b, c, d, e, h, k: f(p, x0, a, b, c, d, e, h, k),
        (params, y3, y4, log_scale_n, e_mag_sq_n, T_n, y1, y2),
        (params_dot, y3_dot, y4_dot, ls_dot, ems_dot, tn_dot, y1_dot, y2_dot))
    x0_dot = (y0_dot - f_dot_rest) / f_x0
    return x0, x0_dot


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _solve_ell_ift(static, params, x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n):
    """`SigmaXBlockLayer._solve_ell`'s numeric fixed point, `custom_jvp`-
    wrapped -- the 2x2 generalization of `_solve_x0_ift`'s scalar IFT.

    `static`/`params` split for the identical reason `_solve_x0_ift` does.
    The primal is exactly `eqx.combine(params, static)._solve_ell_picard(...)`;
    the JVP rule below replaces "differentiate through the Picard scan"
    (whose gradient would be dominated by however many steps happened to run,
    not the true fixed-point derivative -- same failure mode as
    `_solve_x0_ift`'s bisection, see its docstring) with the IFT derivative
    of the SINGLE-STEP map `Phi` (`SigmaXBlockLayer._ell_step`) evaluated AT
    the converged root `x* = (x3,x4)`. `x2` (Mc/Mr) is one more `theta`
    argument `Phi` depends on -- FIXED across Picard iterations, not part of
    the root being solved for, but still needs its own tangent through the
    IFT like `x0,x1` already get.
    """
    layer = eqx.combine(params, static)
    return layer._solve_ell_picard(x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n)


@_solve_ell_ift.defjvp
def _solve_ell_ift_jvp(static, primals, tangents):
    (params, x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n) = primals
    (params_dot, x0_dot, x1_dot, x2_dot, y3_dot, y4_dot, e1_dot, e2_dot,
     ls_dot, ems_dot, tn_dot) = tangents
    layer = eqx.combine(params, static)
    x3, x4 = layer._solve_ell_picard(x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n)

    def Phi(params_, x_vec, x0_, x1_, x2_, y3_, y4_, e1_, e2_, ls_, ems_, tn_):
        layer_ = eqx.combine(params_, static)
        x3_new, x4_new = layer_._ell_step(x_vec[0], x_vec[1], x0_, x1_, x2_, y3_, y4_, e1_, e2_,
                                           ls_, ems_, tn_)
        return jnp.stack([x3_new, x4_new])

    x_vec = jnp.array([x3, x4])
    # dPhi/dx at the root -- the 2x2 Jacobian of ONE Picard step (`_ell_step`),
    # NOT the whole scan, exactly like `_solve_x0_ift_jvp`'s scalar `f_x0`
    # but a matrix here since there are two coupled unknowns.
    dPhi_dx = jax.jacobian(Phi, argnums=1)(params, x_vec, x0, x1, x2, y3, y4, e1, e2,
                                            log_scale_n, e_mag_sq_n, T_n)
    # Phi's directional derivative w.r.t. everything EXCEPT (x3,x4), held
    # fixed at the root -- the numerator, via a single jvp (mirrors
    # `_solve_x0_ift_jvp`'s `f_dot_rest`).
    _, Phi_dot_rest = jax.jvp(
        lambda p, a, b, c, d, e, f, g, h, i, j: Phi(p, x_vec, a, b, c, d, e, f, g, h, i, j),
        (params, x0, x1, x2, y3, y4, e1, e2, log_scale_n, e_mag_sq_n, T_n),
        (params_dot, x0_dot, x1_dot, x2_dot, y3_dot, y4_dot, e1_dot, e2_dot, ls_dot, ems_dot, tn_dot))
    # IFT for a 2x2 fixed point: x* = Phi(x*, theta) => (I - dPhi/dx) dx_dot
    # = dPhi/dtheta . theta_dot -- a 2x2 linear solve, not a division.
    dx_dot = jnp.linalg.solve(jnp.eye(2) - dPhi_dx, Phi_dot_rest)
    return (x3, x4), (dx_dot[0], dx_dot[1])


# ---------------------------------------------------------------------------
# CentroidShearAdapter
# ---------------------------------------------------------------------------


class CentroidShearAdapter(AbstractBijection):
    """Cheap near-identity layer carrying the centroid stage's shear
    dependence, so `SigmaXBlockLayer` can be made `g_blind` and evaluated
    once per draw outside the g-autodiff (`bias.split_centroid` peels it).

    Acts on the chart's standardised z = (z0 flux, z1 size, z2 concentration,
    z3, z4 ellipticity pair) -- the SAME coordinates `SigmaXBlockLayer` and
    `ShearResponse` see.  The map is ``a_g(z) = z + Q_c(z; Sigma_X) . g``,
    first order in g, identity at g = 0 (one coefficient net, zero-init last
    layer -- same convention as every other coefficient net in this file).

    Condition is `[g1, g2, C00, C01, C11]`, like `SigmaXBlockLayer`'s own.

    Eighteen real coefficients, 12 spin-0 (4 each for z0, z1, z2) and 6
    spin-2 (the physical ellipticity's own velocity), built ONLY from
    rotation- and parity-invariant/-covariant combinations of the three
    spin-2 fields in play -- the galaxy's own ellipticity `e`, the shear `g`
    and Sigma_X's ellipticity `E` -- so the whole map is rotation-equivariant
    and parity-even by construction (`tests/test_centroid_adapter.py` checks
    both directly). See `_w` for the exact algebra.

    `inverse_and_log_det` solves `x + w(x) = y` by a FIXED 8-iteration Picard
    loop (`x <- y - w(x)`, unrolled) -- unlike `SigmaXBlockLayer`'s own
    fixed-point inverses, `w` here has no branching/bisection anywhere
    inside it, so plain autodiff through the unrolled loop already gives the
    correct gradient; no `custom_jvp`/IFT needed.  At g = 0 every term in `w`
    below carries an explicit factor of `g` or `conj(g)`, so `w` is
    identically zero there REGARDLESS of the net's weights -- the layer is
    exactly the identity at g = 0 even away from init.

    `order2=True` (2026-11-05, RESULTS 5.21) adds an independent SECOND-order
    velocity from its own coefficient net `net2` (zero-init last layer), so
    the chain's O(g^2) -- unsupervised before, and 30% off in R_s for
    noisy-template flows -- can be supervised (`centroid.py --g-resp2-weight`,
    first order stop-gradiented inside that term) without bending the first
    order through composition.  37 coefficients, the complete parity-even,
    rotation-equivariant quadratic-in-g set built from e, g and Sigma_X's E
    (anisotropic Sigma_X included, user decision): spin-0 per slot |g|^2,
    Re(g^2 e*^2), Re(g^2 e* E*), Re(g^2 E*^2) and Im(e E*) Im(.) of the last
    three; spin-2 {e* g^2, E* g^2, e|g|^2, E|g|^2, e^3 g*^2, e^2 E g*^2,
    e E^2 g*^2, E^3 g*^2} x {1, i Im(e E*)}.  Still identically zero at g = 0.
    """

    net: CoeffNet
    net2: CoeffNet = None
    _log_scale_mean: float = eqx.field(static=True)
    _e_mag_sq_scale: float = eqx.field(static=True)
    # Frozen, resynced by `bulk.sync_chart_constants` -- same pattern and
    # same reason as `ShearResponse.e_scale` (models/shear.py): the chart's
    # spin-2 std this layer un-standardises z3, z4 by.
    e_scale: jax.Array = eqx.field(default=None)
    # `scale_inv`: the same exact scaling symmetry as `SigmaXBlockLayer.scale_inv` (see there) -- the coefficient nets
    # read nu_n = log_scale_n - nu_k z0 in place of (z0, log_scale_n), prefactor exp(nu_n).  None leaf when off.
    scale_inv: bool = eqx.field(static=True, default=False)
    _nu_k: jax.Array = eqx.field(default=None)

    def __init__(self, key, nn_width=32, nn_depth=2, activation=jnn.silu,
                log_scale_mean=12.0, e_max=0.1, e_scale=1.0, order2=False, scale_inv=False, nu_k=1.0):
        # 8 inputs (see `_w`), 18 outputs (12 spin-0 + 6 spin-2 coefficients).
        self.net = _zero_last_layer(CoeffNet(key, 8, 18, nn_width, nn_depth, activation))
        if order2:   # 37 second-order coefficients (21 spin-0 + 16 spin-2), see the class docstring
            self.net2 = _zero_last_layer(CoeffNet(jr.fold_in(key, 2), 8, 37, nn_width, nn_depth, activation))
        self._log_scale_mean = float(log_scale_mean)
        self._e_mag_sq_scale = float(e_max**2)
        self.e_scale = non_trainable(jnp.asarray(e_scale))
        self.scale_inv = bool(scale_inv)
        if self.scale_inv:
            self._nu_k = non_trainable(jnp.asarray(nu_k, dtype=jnp.float32))

    @property
    def shape(self):
        return (5,)

    @property
    def cond_shape(self):
        return (5,)

    def _w(self, z, condition):
        """velocity `w(z, g) = Q_c(z; Sigma_X) . g`, in z-slot units (the
        spin-2 pair converted from the physical-ellipticity algebra back to
        chart units via `spin2_bound`'s own local Jacobian, exactly as
        `models.shear.project_to_physics` does for `ShearResponse`)."""
        CX = jnp.array([[condition[2], condition[3]],
                       [condition[3], condition[4]]])
        log_scale, eX1, eX2 = cx_to_sx_cond(CX)
        log_scale_n = log_scale - self._log_scale_mean
        e_mag_sq_n = (eX1**2 + eX2**2) / (self._e_mag_sq_scale + 1e-8)
        T_n = jnp.exp(log_scale_n)
        es = unwrap(self.e_scale)
        e1, e2 = spin2_unbound(z[3] * es, z[4] * es)
        e = jax.lax.complex(e1, e2)
        E = jax.lax.complex(eX1, eX2)
        g = jax.lax.complex(condition[0], condition[1])
        gc = jnp.conj(g)

        # Net inputs: all rotation- and parity-INVARIANT.  `cross = e.conj(E)`
        # is spin 0 (e and E are both spin 2); its real part is already
        # parity-even (`_ell_gal_invariants`'s `dot` is the same combination
        # in raw-centroid form), its imaginary part is parity-ODD so only its
        # SQUARE is used here -- same trick `_ellipticity`'s `proj` uses via a
        # real projection rather than a bare imaginary part.
        cross = e * jnp.conj(E)
        e_scale_x = jnp.sqrt(self._e_mag_sq_scale + 1e-8)
        re_n = cross.real / e_scale_x
        im_sq_n = (cross.imag / e_scale_x) ** 2
        zb0 = _bound_coeff_input(z[0])
        if self.scale_inv:   # flux and Sigma_X scale enter only as nu (see the field comment, `_nu_inputs`)
            log_scale_n, T_n = _nu_inputs(log_scale_n, z[0], unwrap(self._nu_k))
            zb0 = 0.0 * zb0
        u = jnp.array([zb0, _bound_coeff_input(z[1]),
                       _bound_coeff_input(z[2]), jnp.log1p(e1 * e1 + e2 * e2),
                       log_scale_n, e_mag_sq_n, re_n, im_sq_n])
        c = T_n * self.net(u)

        # Spin-0 (z0, z1, z2): four real, rotation-invariant structures each.
        re_ge, im_ge = (gc * e).real, (gc * e).imag
        re_gE, im_gE = (gc * E).real, (gc * E).imag
        im_eE = cross.imag
        w_spin0 = [
            c[4 * s] * re_ge + c[4 * s + 1] * re_gE
            + c[4 * s + 2] * im_eE * im_ge + c[4 * s + 3] * im_eE * im_gE
            for s in range(3)
        ]

        # Spin-2 (physical ellipticity velocity), complex, 6 real coefficients.
        w_e = (c[12] * g + c[13] * (e * jnp.conj(E)) * g + c[14] * (jnp.conj(e) * E) * g
              + c[15] * gc * e**2 + c[16] * gc * e * E + c[17] * gc * E**2)

        if self.net2 is not None:   # second order, its own net (class docstring)
            c2 = T_n * self.net2(u)
            g2, gb, gc2 = g * g, (g * gc).real, gc * gc
            ec, Ec = jnp.conj(e), jnp.conj(E)
            zs = (g2 * ec * ec, g2 * ec * Ec, g2 * Ec * Ec)
            s0 = [gb] + [x.real for x in zs] + [im_eE * x.imag for x in zs]          # 7 per slot
            w_spin0 = [w_spin0[k] + sum(c2[7 * k + b] * s0[b] for b in range(7)) for k in range(3)]
            s2 = (ec * g2, Ec * g2, e * gb, E * gb, e**3 * gc2, e**2 * E * gc2, e * E**2 * gc2, E**3 * gc2)
            w_e = w_e + sum((c2[21 + b] + 1j * im_eE * c2[29 + b]) * s2[b] for b in range(8))
        # physical ellipticity velocity -> chart units, same as
        # `project_to_physics`'s `to_z`.
        J_spin2 = jax.jacfwd(
            lambda ee: jnp.stack(spin2_bound(ee[0], ee[1])))(jnp.array([e1, e2]))
        dz34 = J_spin2 @ jnp.array([w_e.real, w_e.imag]) / es
        return jnp.array([w_spin0[0], w_spin0[1], w_spin0[2], dz34[0], dz34[1]])

    def _fwd(self, z, condition):
        return z + self._w(z, condition)

    def transform_and_log_det(self, x, condition=None):
        y = self._fwd(x, condition)
        jac = jax.jacfwd(self._fwd)(x, condition)
        return y, jnp.linalg.slogdet(jac)[1]

    #: Fixed Picard-iteration count -- see the class docstring for why a
    #: plain unrolled loop (no custom_jvp) is correct here.
    _FIXEDPOINT_STEPS = 8

    def inverse_and_log_det(self, y, condition=None):
        x = y
        for _ in range(self._FIXEDPOINT_STEPS):
            x = y - self._w(x, condition)
        jac = jax.jacfwd(self._fwd)(x, condition)
        return x, -jnp.linalg.slogdet(jac)[1]


# ---------------------------------------------------------------------------
# EarlyChain
# ---------------------------------------------------------------------------


class EarlyChain(AbstractBijection):
    """Bijection chain where early layers are unconditional and the last is conditional.

    Applies a sequence of unconditional bijections followed by a single
    conditional bijection.  The log-absolute-determinant is the sum of
    all constituent determinants.

    Parameters
    ----------
    early : iterable of AbstractBijection
        Sequence of unconditional bijections applied first.
    last : AbstractBijection
        Final conditional bijection.  Its ``cond_shape`` determines the
        ``cond_shape`` of the whole chain.
    """

    early: tuple
    last: AbstractBijection

    def __init__(self, early, last):
        object.__setattr__(self, "early", tuple(early))
        object.__setattr__(self, "last", last)

    @property
    def shape(self):
        return self.last.shape

    @property
    def cond_shape(self):
        return self.last.cond_shape

    def transform_and_log_det(self, x, condition=None):
        lad_total = jnp.zeros(x.shape[:-1], dtype=x.dtype)
        for b in self.early:
            x, lad = b.transform_and_log_det(x)
            lad_total = lad_total + lad
        x, lad = self.last.transform_and_log_det(x, condition)
        return x, lad_total + lad

    def inverse_and_log_det(self, y, condition=None):
        lad_total = jnp.zeros(y.shape[:-1], dtype=y.dtype)
        y, lad = self.last.inverse_and_log_det(y, condition)
        lad_total = lad_total + lad
        for b in reversed(self.early):
            y, lad = b.inverse_and_log_det(y)
            lad_total = lad_total + lad
        return y, lad_total


# ---------------------------------------------------------------------------
# Helper: add equivariant permute
# ---------------------------------------------------------------------------


def _add_equivariant_permute(
    bijection: AbstractBijection, key: jax.Array
) -> AbstractBijection:
    """Append a random spin-equivariant permutation after a bijection.

    The permutation randomly swaps components 0↔1 and/or 2↔3 so that
    the autoregressive order is shuffled between layers while preserving
    the spin-0 / spin-2 block structure.

    Parameters
    ----------
    bijection : AbstractBijection
        The bijection to wrap.
    key : jax.Array
        JAX PRNG key used to draw the random permutation.

    Returns
    -------
    AbstractBijection
        A merged :class:`~flowjax.bijections.Chain` of the input bijection
        followed by the random permutation.
    """
    k0, k1 = jr.split(key)
    perm = jnp.where(
        jr.randint(k0, (), 0, 2),
        jnp.array([1, 0, 2, 3]),
        jnp.array([0, 1, 2, 3]),
    )
    perm = jnp.where(
        jr.randint(k1, (), 0, 2),
        perm.at[2].set(perm[3]).at[3].set(perm[2]),
        perm,
    )
    return Chain([bijection, Permute(perm)]).merge_chains()


# ---------------------------------------------------------------------------
# new_masked_autoregressive_flow
# ---------------------------------------------------------------------------


def new_masked_autoregressive_flow(
    key: jax.Array,
    *,
    base_dist: AbstractDistribution,
    flow_layers: int = 8,
    nn_width: int = 50,
    nn_depth: int = 1,
    nn_activation: Callable = jnn.relu,
    invert: bool = True,
    last_layer_cond_dim: int | None = None,
    quadratic_last: bool = True,
    cross_terms_last: bool = True,
    last_layer_nn_width: int | None = None,
    last_layer_nn_depth: int | None = None,
    # Σ_X coupling layer — set sigmax_cond_dim=5 to enable
    sigmax_cond_dim: int | None = None,
    sigmax_nn_width: int = 32,
    sigmax_nn_depth: int = 2,
    # No default: guessing this is exactly the mistake POINT_SOURCE already
    # made once. Compute it from the TARGET catalog's own Sigma_X via
    # `sigmax_log_scale_stats`, never from the (noiseless) training templates.
    sigmax_log_scale_mean: float | None = None,
    sigmax_log_scale_std: float | None = None,
) -> Transformed:
    """Construct a masked autoregressive normalizing flow for BFD galaxy moments.

    Builds ``flow_layers - 1`` unconditional
    :class:`EquivariantAutoregressiveLayer` steps (each followed by a random
    equivariant permutation) and a single conditional
    :class:`ExplicitPolyLast` final layer.  If ``sigmax_cond_dim=5``, a
    :class:`SigmaXCouplingLayer` is appended after ``ExplicitPolyLast`` so
    that the prior condition becomes ``[g1, g2, log_scale, e1, e2]``.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    base_dist : AbstractDistribution
        Base distribution (typically a standard multivariate Gaussian).
    flow_layers : int, optional
        Total number of coupling/autoregressive layers.  Default is 8.
    nn_width : int, optional
        Hidden width for the early-layer networks.  Default is 50.
    nn_depth : int, optional
        Number of hidden layers in the early networks.  Default is 1.
    nn_activation : callable, optional
        Activation function.  Default is ``jax.nn.relu``.
    invert : bool, optional
        If ``True`` (default), wrap the bijection in
        :class:`~flowjax.bijections.Invert` so that ``sample`` runs in the
        forward direction.
    last_layer_cond_dim : int or None, optional
        Conditioning dimension for :class:`ExplicitPolyLast`.
    quadratic_last : bool, optional
        Whether to include ``|g|²`` features in the last layer.  Default
        is ``True``.
    cross_terms_last : bool, optional
        Whether to include ``g1·g2`` cross terms.  Default is ``True``.
    last_layer_nn_width : int or None, optional
        Hidden width for the last-layer networks.  Falls back to
        ``nn_width`` if ``None``.
    last_layer_nn_depth : int or None, optional
        Number of hidden layers for the last-layer networks.  Falls back
        to ``nn_depth`` if ``None``.
    sigmax_cond_dim : int or None, optional
        If not ``None``, appends a :class:`SigmaXCouplingLayer` conditioned
        on a ``sigmax_cond_dim``-dimensional vector.  Set to 5 to enable
        full Σ_X conditioning.
    sigmax_nn_width : int, optional
        Hidden width for the Σ_X coupling network.  Default is 32.
    sigmax_nn_depth : int, optional
        Number of hidden layers for the Σ_X coupling network.  Default is 2.
    sigmax_log_scale_mean, sigmax_log_scale_std : float
        Required when ``sigmax_cond_dim`` is set.  From
        `sigmax_log_scale_stats` applied to the TARGET catalog's Sigma_X, not
        the (noiseless) training templates.

    Returns
    -------
    Transformed
        A flowjax ``Transformed`` distribution (base dist + bijection chain).
    """
    dim = base_dist.shape[-1]
    _last_width = last_layer_nn_width if last_layer_nn_width is not None else nn_width
    _last_depth = last_layer_nn_depth if last_layer_nn_depth is not None else nn_depth
    use_sigmax = sigmax_cond_dim is not None
    if use_sigmax and (sigmax_log_scale_mean is None or sigmax_log_scale_std is None):
        raise ValueError(
            "sigmax_cond_dim is set but sigmax_log_scale_mean/std were not "
            "given -- compute them with sigmax_log_scale_stats(target_sigma_x) "
            "from the TARGET catalog, not the training templates.")

    def _make_layer_uncond(layer_key, layer_idx):
        bij_key, _ = jr.split(layer_key)
        bijection = EquivariantAutoregressiveLayer(
            bij_key, nn_width, nn_depth, nn_activation
        )
        perm = jnp.where(
            layer_idx % 2 == 1, jnp.array([1, 0, 2, 3]), jnp.array([0, 1, 2, 3])
        )
        return Chain([bijection, Permute(perm)]).merge_chains()

    # one extra key when sigmax layer is enabled
    n_keys = flow_layers + (1 if use_sigmax else 0)
    keys = jr.split(key, n_keys)
    early_layers = [
        _make_layer_uncond(k, i)
        for i, k in enumerate(keys[: -1 if not use_sigmax else -2])
    ]

    k_last = keys[-2] if use_sigmax else keys[-1]
    k_perm, k_poly = jr.split(k_last)

    explicit = ExplicitPolyLast(
        k_poly,
        dim,
        last_layer_cond_dim,
        quadratic_last,
        cross_terms_last,
        _last_width,
        _last_depth,
        nn_activation,
    )
    explicit_with_perm = (
        Chain([_add_equivariant_permute(explicit, k_perm)]).merge_chains()
        if dim > 1
        else explicit
    )

    if use_sigmax:
        sigmax = SigmaXCouplingLayer(
            keys[-1],
            nn_width=sigmax_nn_width,
            nn_depth=sigmax_nn_depth,
            activation=nn_activation,
            full_cond_dim=sigmax_cond_dim,
            log_scale_mean=sigmax_log_scale_mean,
            log_scale_std=sigmax_log_scale_std,
        )
        last = Chain([explicit_with_perm, sigmax]).merge_chains()
    else:
        last = explicit_with_perm

    bijection = EarlyChain(early_layers, last)

    if invert:
        bijection = Invert(bijection)
    return Transformed(base_dist, bijection)
