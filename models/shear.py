"""
models/shear.py
===============
The shear-conditioning layer of the BFD prior P(m | g, Sigma_X), for the five
even moments m = [Mf, Mr, M1, M2, Mc] (Bernstein et al. 2016, MNRAS 459, 4467).

Design
------
Shear does not act on the density; it acts on each *galaxy*, deterministically.
So the layer is the map that carries an unlensed moment vector to its lensed
one, and P(m|g) is the pushforward of the unlensed p(m) through it.  The layer
lives data-adjacent, in raw moment space, so its coefficients ARE dm/dg -- the
quantity `bfd.MomentCalculator.getTemplate` computes exactly (appendix C).

The paper truncates at second order in g (eq. 10, and sec. 5.5: "the lensing is
weak, so that a second-order Taylor expansion about g = 0 fully describes
P(M|g)"), so the layer is a second-order polynomial in g.  Everything else is
fixed by three symmetries of the moments, which hold exactly and are verified
against `bfd` in `tests/test_shear.py`:

**Spin.**  In complex form the moments carry definite spin under a rotation of
the frame by phi: Mf, Mr and Mc are spin 0, and e = (M1 + i M2)/Mr is spin 2, as is
g = g1 + i g2 (appendix C, eq. C6-C9).  The unlensed population is isotropic, so
the response must be spin-covariant.  That leaves, through second order, exactly

    spin-0 (each of Mf, Mr, Mc):  Re(e* g),  |g|^2,  Re(e*^2 g^2)
    spin-2 (e):                   g,  e^2 g*,  e* g^2,  e |g|^2,  e^3 g*^2

Mc, the k^4 concentration moment, is spin 0 and so takes the same three
structures as Mf and Mr -- 14 coefficients in total, no new symmetry analysis.
It is in the vector because the shear response of a non-Gaussian galaxy is not
determined by the other four: on a bulge+disc population the residual scatter of
d(M1,M2)/dg at fixed [Mr/Mf, |e|^2] is 8.1%, and adding Mc drops it to 2.0%
(paper sec. 6.4 suggests exactly this).

**Parity.**  Under y -> -y both e and g conjugate, and the population is
parity-symmetric, so every coefficient above is REAL.  (Equivalently: the
parity-odd partners Im(e*g) etc. are forbidden.)

**Flux.**  Moments are linear in the image, so scaling ONE galaxy's flux scales
both its moments and their shear derivatives by the same factor.  That is exact
and is not in question.

What used to be inferred from it -- that the coefficients must therefore be
flux-blind, and that `_Coeffs` taking three scale-free inputs was "not a
modelling choice" -- does NOT follow, and the flux input was restored on
2026-08-17.  This layer models `E[dm/dg | m]`, a conditional mean over the
population at fixed m.  Two galaxies sharing (r, k, q) at different fluxes are
not rescalings of one another; they are different galaxies that happen to share
three invariants.  Their AVERAGE response is flux-independent only if the
morphology mix at fixed (r, k, q) does not vary with flux -- a property of the
population, not a theorem, and false on real sky, where brighter galaxies are
systematically nearer and of a different type mix.  The old "verified exact to
six digits over a 1000x flux range" check passes trivially on a simulation that
draws flux independently of morphology, so it never tested the assumption it
was cited for.

The coefficients now depend on the flux coordinate z0 as well as the three
scale-free invariants -- in standardised coordinates,

    z0 (flux)   z1 (size)   z2 (concentration)   q = |e|^2 (shape)

which is what `_invariants` returns and what makes `_Coeffs` a 4-input network.
Nothing forces the network to USE z0; if the response really is flux-blind on a
given population it can learn to ignore it, which is the weaker and honest
version of the old claim.

What the layer is NOT
---------------------
It is not a fit to bfd's dm/dg.  For a real population the shear response is not
a function of m at all: two galaxies with identical moments have different
higher-order structure and respond differently, so regressing a map onto dm/dg
learns only the conditional mean and cannot generalize.  What BFD actually needs
is the *density* P(m|g), and a transport layer trained by likelihood learns
exactly that -- the transport form is what guarantees P stays normalised at every
g (it is the continuity equation), while the fit itself is free to be whatever
matches the sheared population.  `shear.py` trains it that way; `dm_dg` below is
a diagnostic that can be compared to bfd, not the training target.

Direction and invertibility
---------------------------
`transform` (data -> base, "unshear") is the closed-form direction, because it
is the one likelihood training calls.  `inverse` (sampling) is closed form too:
the map is the identity at g = 0, so its g-series inverts term by term and
`shear` evaluates that inverted series directly.  Nothing here iterates.

The price is that the two directions are exact inverses only through O(g^2) --
which is every order this layer claims to model, `response` being a second-order
shear response by construction.  Beyond that the round trip drifts; see
`tests/test_shear.py::test_bijection_round_trip` for the measured residual
versus |g|.  Log-dets are taken by autodiff of the 5x5 Jacobian.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.nn as jnn
import jax.random as jr
from flowjax.bijections import AbstractBijection

from paramax import non_trainable, unwrap

from .bijections import (CoeffNet, E_MAX, MC_CHART_PHI, POINT_SOURCE, concentration_phi,
                          spin2_bound, spin2_unbound)

# Coefficients are bounded so the map stays a diffeomorphism for any g the
# network might see.
#
# THE BOUND IS MIS-SIZED FOR THIS CHART, measured 2026-08-20 by
# `dev/flexibility_audit.py` and the tables in its docstring.  12 was sized on
# the pre-16ece5c RAW parameterisation, where the true spin-0 coefficients
# really do span [-2, 7] -- inverting bfd's dm/dg as dX/dg = X c_X Re(ebar.g)
# gives c_Mf 0.98 -> 2.11, c_Mr 0.84 -> 3.63, c_Mc 0.16 -> 4.74 across the whole
# population.  But 16ece5c moved the layer BEHIND the chart, and z1 =
# standardised logit(Mr/(r* Mf)) has a Jacobian that diverges at the
# point-source ceiling.  The identical physics, expressed in z, needs
#
#     |a_Mr| median 32, p99 253, above 12 for 76.5% of templates
#     |a_Mc| median 28, p99 257, above 12 for 70.5%
#
# so the bound forbids the true first-order response over three quarters of the
# resolution axis, and the trained network duly sits pinned at it: 61% of
# templates for a_Mr, 53% for a_Mc, 50-74% for p2_Mc, mu and nu.
#
# The claim this comment used to make -- "|a1| p99 = 6.4, comfortably inside 12,
# clipping destroys 0.94% of the response" -- came from
# `dev/physical_steepness.py`, whose weighted polynomial smoothing underfits (it
# also reports the physical steepness as 0.00, against ~15 from a binned
# estimate of the same quantity).  Ratio-of-sums conditional means, which cannot
# underfit, are what the numbers above use.
#
# Raising the bound is NOT the fix on its own: `dev/combined_test.py` paired 5
# seeds at 12 against 100 and spin-2 alpha fell 0.95 -> 0.44 with triple the
# seed spread, because a larger bound also unleashes the small-|e| direction
# where a_i = (dz_i/dg . e)/(e_scale |e|^2) is pure Var[Q|m] noise.  Size the
# bound from the SMOOTHED coefficient, never per-template.
#
# FIXED by not asking the network for a divergent function at all: its spin-0
# outputs are the RAW coefficients now and `_chart_spin0_jac` supplies the
# chart's Jacobian analytically, so 12 is back to bounding a quantity whose
# physical range is [-2, 7].  The paragraphs above are kept because the trap is
# easy to walk back into -- read them before touching this constant.
_COEFF_MAX = 12.0

# `project_to_physics` multiplies the coefficients' OUTPUT -- Q, R -- by
# `_edge_factor`'s `s`, which is not a per-coefficient rescaling but an outer
# factor applied after `_Coeffs` has already squashed to `_COEFF_MAX`.  Near
# the point-source ceiling `s` legitimately runs small (it is exact zero AT
# the ceiling, by the same physics `_edge_factor` documents), so recovering
# the correct post-multiplication Q, R there means the network's raw spin-0
# output must reach `true_coefficient / s` -- on `gauss2_v3d`, 1/s runs up to
# 273 and exceeds 12 for 21% of templates.  That is the same trap the comment
# above describes (a bound the true response cannot fit under), reintroduced
# by `s` rather than by the chart.  Spin-2 (`A, B, mu, nu, rho`) needs no such
# headroom -- its physical scale is O(1), so `_COEFF_MAX` already covers
# `true_coefficient / s` for nearly all templates -- and raising the SHARED
# bound to cover spin-0 is what broke it in `dev/combined_test.py` (spin-2
# alpha 0.95 -> 0.44 at C=100): a larger bound also frees the small-|e|
# direction spin-2's `B` is undetermined along.  So the bound is split: only
# the nine spin-0 outputs get the larger one, spin-2 keeps 12.
_COEFF_MAX_SPIN0 = 1e4

# `kinematic=True` (`--shear-kin 1`, 2026-12-16, FINAL_VALIDATION_RESULTS "Kinematic form"): bound on the resolution
# factor rho.  Templates: |rho| median 0.19, max 1.13 (bdg2w, exact dm_dg).
_RHO_MAX = 1.5

# Radius of the training shear disc, and the operating point of the bias
# measurement.  It lives here rather than in shear.py because
# models/centroid.py needs it too, to normalise its g invariants, and a
# layer must not import the training script.
G_MAX = 0.02

# This layer now acts on the STANDARDISED coordinates
#     z = [log10 Mf, logit(Mr/(r* Mf)), logit(Mc/(rc* Mr)), M1/Mr, M2/Mr]
# minus mean over std, i.e. downstream of `RawMomentStandardize` rather than on
# raw moments.  Three things get simpler and one gets harder.
#
#   * z3, z4 are no longer the bare ratios M1/Mr, M2/Mr up to the shared
#     spin-2 std -- `RawMomentStandardize` now runs them through
#     `spin2_bound` (bijections.py) first, an unbounded radial
#     reparameterisation that makes `hypot(M1/Mr, M2/Mr) < 1` a hard bound
#     on the chart's inverse.  `project_to_physics` recovers the physical
#     e = M1/Mr + i M2/Mr via `spin2_unbound` before applying the response
#     algebra below, and converts the resulting physical-e-space response
#     back to chart units via that map's own local Jacobian -- see its
#     comments for the derivation.
#   * z0, z1, z2 are unbounded, so the spin-0 response is ADDITIVE.  The raw
#     version had to exponentiate to keep Mf, Mr, Mc positive; here there is
#     nothing to keep positive and nothing to overflow.
#   * the chart's point-source ceilings live in `RawMomentStandardize`, which is
#     now applied FIRST, so no map downstream of it can push a point off-chart.
#     That removes a g-dependent seam: `bias.log_conv_is` masks draws with
#     `in_domain` before the flow runs, and under the old ordering the chart saw
#     the POST-shear moment while the mask saw the pre-shear one.
#   * what was lost and then recovered: for a while the coefficients were
#     responses of z rather than of m, so they stopped being comparable to
#     bfd's dm/dg -- and worse, z1's diverging logit Jacobian made them
#     divergent too.  The spin-0 nine are raw coefficients again, with that
#     Jacobian applied analytically by `_chart_spin0_jac`.  `dm_dg` below still
#     returns the layer's dm/dg by composing the chart on both sides.
#
# The spin structure survives the change untouched, which is what makes it
# cheap: `RawMomentStandardize` keeps the three spin-0 coordinates in slots
# 0, 1, 2 and the spin-2 pair in 3, 4, exactly as the raw vector did.

# z1 and z2 are already standardised, so they need no shift.  q = |e|^2 is a
# chi^2 with two degrees of freedom on standardised spin-2 slots, hence mean 2.
_Q_LOC, _Q_SCALE = 2.0, 2.0

N_COEFFS = 14
# The coefficients that enter only R (`project_to_physics`): s0[:, 1], s0[:, 2] (c2, c3 of each spin-0 slot) and mu, nu, rho.
# The rest -- s0[:, 0], A, B -- set Q.  `ShearResponse(split_qr=True)` draws these from their own net (`_Coeffs.net_r`).
R_COEFFS = jnp.array([False, True, True] * 3 + [False, False, True, True, True])

# The chart's spin-0 Jacobian is applied ANALYTICALLY, so the network's spin-0
# outputs are raw-moment response coefficients again.
#
# Since 16ece5c the layer acts on z.  z1 used to be logit(Mr/(r* Mf)) and
# diverge at the point-source ceiling; `RawMomentStandardize` now carries z1
# as the BARE ratio Mr/Mf, so that divergence is gone and z1's row below is
# unchanged from the bare-ratio derivation: dz1/d ln Mr = (Mr/Mf)/sd1,
# dz1/d ln Mf = -(Mr/Mf)/sd1, no dependence on Mc.
#
# z2 is not a bare ratio, though: `RawMomentStandardize._forward_transform`
# sets, with r = Mr/Mf,
#
#     z0_2 = Mc/Mr - Phi(r)/r
#
# where `Phi` is `concentration_phi` -- the exact weight-kernel prediction for
# Mc/Mf of an isotropic Gaussian at that r (see its own docstring in
# bijections.py; this file only calls it).  Writing the raw response as
# dX/dg = X c_X Re(ebar.g) for X in (Mf, Mr, Mc), let `g_r = Phi(r)/r` and
# `mc_over_mr = Mc/Mr = z0_2 + g_r` (recovered from the standardised z, same
# pattern the d0, d1 rows already use).  Differentiating z0_2 with
# `dr = r (dlnMr - dlnMf)` and the chain rule through `Phi` gives, per unit
# (dlnMf, dlnMr, dlnMc):
#
#     d(z0_2)/dlnMf =  Phi'(r) - g_r
#     d(z0_2)/dlnMr = -mc_over_mr - Phi'(r) + g_r
#     d(z0_2)/dlnMc =  mc_over_mr
#
# (`Phi'` is `jax.grad(concentration_phi)` evaluated at the scalar `r` -- no
# finite difference, no re-derivation of `Phi`'s own Newton solve.)  Dividing
# by sd2 converts each into dz2/d(ln X), same as every other row.
#
# Unlike the old bare-ratio z2, this row is NOT zero in the Mf column: Mc/Mr's
# response to a pure Mf shift is only zero once `Phi(r)/r` is subtracted off,
# and `Phi(r)/r` itself moves with r, hence with Mf.  The Jacobian below is no
# longer lower triangular -- nothing downstream relies on that, it is only
# ever used as `M @ vector`.
#
# `_LOGIT_MAX` is a fossil of the pre-16ece5c logit chart; kept as a name in
# case other code still imports it, unused by `_chart_spin0_jac` itself.
_LOGIT_MAX = 6.9

# `concentration_phi`'s Newton solve (bijections.py, `_conc_tau_of_r`) only
# floors its internal `tau` iterate from below, not above, so a `r` fed at or
# below ~1e-6 sends the initial `tau0 = 2/r` so large that `exp(-kr^2 tau/2)`
# underflows every quadrature node and the solve returns NaN -- and any `r
# <= 0` hits the same path once the unclamped residual can't be driven to
# zero above the tau floor.  A real chart's r = Mr/Mf is always in
# `(0, POINT_SOURCE)`, so this never engages there; it only guards the
# architecture-only tests in `tests/test_shear.py` (rotation/parity/round-trip
# equivariance) that exercise `_chart_spin0_jac` at a fixed, physically
# meaningless `Z` under the layer's default identity chart_loc/chart_scale.
# 1e-4 sits two orders of magnitude above the observed instability and three
# below the smallest r these tests, or a real catalog, ever probe.
_CONC_R_EPS = 1e-4


def _chart_spin0_jac(z, loc, scale):
    """dz_i/d(raw log X) for the three spin-0 slots: shape (3, 3)."""
    d0 = 1.0 / (scale[0] * jnp.log(10.0))
    zero = jnp.zeros_like(d0)

    # z1 is the bare ratio Mr/Mf, standardised.
    r = scale[1] * z[1] + loc[1]
    d1 = r / scale[1]

    c = scale[2] * z[2] + loc[2]
    if not MC_CHART_PHI:   # z0_2 = Mc Mf / Mr^2: d/dln(Mf, Mr, Mc) = c (1, -2, 1)
        row2 = jnp.stack([c, -2.0 * c, c]) / scale[2]
        return jnp.stack([jnp.stack([d0, zero, zero]), jnp.stack([-d1, d1, zero]), row2])
    # legacy z2 = (Mc/Mr - Phi(r)/r - loc2)/scale2; see the comment block above.
    r_safe = jnp.clip(r, _CONC_R_EPS, None)
    g_r = concentration_phi(r_safe) / r_safe
    mc_over_mr = c + g_r
    phi_prime = jax.grad(concentration_phi)(r_safe)
    row2 = jnp.stack([
        (phi_prime - g_r) / scale[2],
        (-mc_over_mr - phi_prime + g_r) / scale[2],
        mc_over_mr / scale[2],
    ])

    return jnp.stack([jnp.stack([d0, zero, zero]),
                      jnp.stack([-d1, d1, zero]),
                      row2])


def _invariants(z):
    """(f, a, b, q) and the complex shape e, from the STANDARDISED z.

    `a = z1` and `b = z2` are monotone functions of Mr/Mf and Mc/Mr, carrying
    the size and concentration information the raw (r, k) pair did; `q = |e|^2`
    is the same shape invariant.  `f = z0` is the FLUX, and it is now an input.

    It used to be excluded on the grounds that moments are linear in the image,
    so a rescaled galaxy has a rescaled response and the coefficients must be
    flux-blind.  That argument is exact FOR ONE GALAXY RESCALED -- but this
    layer models `E[dm/dg | m]`, a conditional mean over the population at fixed
    m, and two galaxies sharing (a, b, q) at different fluxes are not rescalings
    of one another.  Their average response is flux-independent only if the
    morphology mix at fixed (a, b, q) does not vary with flux, which is a
    property of the population, not a theorem -- and false on real sky, where
    brighter galaxies are systematically nearer and of different type.  The
    "verified exact over a 1000x flux range" check passes trivially on a sim
    that draws flux independently of morphology.
    """
    e = jax.lax.complex(z[3], z[4])
    return z[0], z[1], z[2], (e * jnp.conj(e)).real, e


class _Coeffs(eqx.Module):
    """(r, k, q) -> the fourteen real response coefficients, bounded by _COEFF_MAX.

    The bound is RATIONAL, not `tanh`, and that is the whole point.  Both squash
    to +/-_COEFF_MAX and both have unit slope at the origin, so they are
    interchangeable for any coefficient in the normal range -- they differ only
    once the pre-activation runs deep into saturation, and there `tanh` is a
    gradient trap.  Its derivative `sech^2(net/C)` decays EXPONENTIALLY, so a
    saturated coefficient receives no gradient and can never come back: training
    is a one-way ratchet that progressively kills coefficients.

    Measured on 2026-08-20 (pure-NLL training, `dev/spin0_gradient_snr.py` and
    the attenuation scan beside it): the median coefficient's gradient
    attenuation `sech^2(net/C)` fell 0.996 -> 0.837 -> 3.2e-4 -> 3.5e-9 at
    6k -> 96k -> 400k -> 768k steps, with 63% of coefficients below 0.01 by the
    end.  That is the "runaway": the surviving coefficients compensate while the
    dead ones are frozen at the bound.  It also explains the batch dependence
    (more progress per step saturates sooner) and why the SUPERVISED flow never
    dies (`frac < 1e-4` is 0.000 -- the regression term keeps pulling
    coefficients back into the live range).  The signal itself was never
    missing: the NLL pins the spin-0 scale to sigma ~0.03 with a gradient SNR of
    ~36 at the point training converged to.

    `x / sqrt(1 + (x/C)^2)` decays only as `(C/x)^3`, so at ten times into
    saturation a coefficient still gets ~1e-3 of its gradient rather than 8e-9
    and can recover.  Same form as `models/centroid.py`'s `_EXP_MAX`
    saturation, and analytic everywhere -- `C*x/(C+|x|)` would bound just as
    well but has a discontinuous second derivative at the origin.
    """

    net: CoeffNet
    u_mean: jax.Array
    u_white: jax.Array
    # The training set's per-input range, or None (no clamp, and no pytree
    # leaves -- None has no children -- so every checkpoint written before this
    # existed still deserialises).  See `inputs`.
    u_lo: jax.Array = None
    u_hi: jax.Array = None
    # `split_qr` (2026-11-04, RESULTS 5.21): a second net for the R-only coefficients (`R_COEFFS`), so the R target can be
    # fit without touching anything that sets Q -- shear.py stops Q's gradient inside the R term.  None: one shared net
    # (every earlier checkpoint).
    net_r: CoeffNet = None

    def __init__(self, key, nn_width, nn_depth, activation,
                 u_mean=None, u_white=None, u_box=None, split_qr=False):
        self.net = CoeffNet(key, 4, N_COEFFS, nn_width, nn_depth, activation)
        if split_qr:
            self.net_r = CoeffNet(jr.fold_in(key, 1), 4, N_COEFFS, nn_width, nn_depth, activation)
        # Identity default keeps this a no-op for callers that do not supply
        # statistics (tests, ad-hoc layers); `bulk.build_flow` always does.
        self.u_mean = non_trainable(
            jnp.zeros(4) if u_mean is None else jnp.asarray(u_mean, jnp.float32))
        self.u_white = non_trainable(
            jnp.eye(4) if u_white is None else jnp.asarray(u_white, jnp.float32))
        if u_box is not None:
            self.u_lo, self.u_hi = (non_trainable(jnp.asarray(v, jnp.float32)) for v in u_box)

    def inputs(self, f, a, b, q):
        """The net's whitened input.  With `u_box`, each raw input is first
        clamped to the training set's range, so the net is only ever EVALUATED
        where it was trained: beyond the templates the fourteen coefficients are
        flat, and every remaining dependence on the moments is the exact spin
        algebra of `project_to_physics` (c e, A g + B e^2 g*, ...).

        Why (2026-11-01, FINAL_VALIDATION_RESULTS.md 5.20, `spike_qrows.py`):
        the J0 flows' per-target R spikes are kernel draws at |e| 0.82-0.92,
        past every template (max 0.73-0.76).  There q = |w|^2, the atanh-
        stretched chart radius, is 2-3.3x its training maximum, and three of
        four same-recipe seeds extrapolate to spin-0 coefficients 20-40x the
        fourth's (c1 286-731 against <= 19, under a 1e4 bound) and spin-2
        |A|, |B| 5-12 against ~2.  Nothing in training constrains the net
        there, at any size.  A hard clamp rather than a smooth saturation: the
        box is the training set's own min/max, so no training point is ever
        clamped (no gradient trap, `_Coeffs`'s docstring) and there is no
        transition-width knob.  ponytail: the box is per input, so its corners
        are a superset of the support; a support-shaped bound if that ever
        matters.
        """
        u = jnp.stack([f, a, b, (q - _Q_LOC) / _Q_SCALE])
        if self.u_lo is not None:
            u = jnp.clip(u, unwrap(self.u_lo), unwrap(self.u_hi))
        return unwrap(self.u_white) @ (u - unwrap(self.u_mean))

    def __call__(self, f, a, b, q):
        # WHITENED, not merely per-slot standardised.  Measured on the bulgedisc
        # training catalog: `a` (size) and `b` (concentration) correlate at
        # 0.997, and the covariance eigenvalues span 3.0e-3 to 8.25 -- condition
        # number 2625.  `(q - 2)/2` is not standardised either: the chi^2(2)
        # argument behind `_Q_SCALE` assumes Gaussian spin-2 slots, but real
        # ellipticities are heavy-tailed, giving std 2.761, skew 8.4 and a max
        # of 85.6.  Adam's diagonal preconditioner fixes per-parameter SCALE but
        # not input CORRELATION, which lands in the weight-space Hessian, so the
        # near-degenerate direction leaves the fit poorly determined along it --
        # the suspected cause of the seed-to-seed spread in the spin-0 response
        # (sd 0.54 in Mf at fixed steps, against 7e-4 in val nll).
        # The transform is the training set's own mean and inverse Cholesky
        # factor, held non-trainable: a data-determined constant of exactly the
        # same kind as `RawMomentStandardize`'s mean/std, not a hyperparameter.
        u = self.inputs(f, a, b, q)
        x = self.net(u)
        if self.net_r is not None:   # ponytail: net_r's Q outputs and net's R outputs are computed and dropped
            x = jnp.where(R_COEFFS, self.net_r(u), x)
        # First 9 outputs are the spin-0 s0 matrix, last 5 are spin-2
        # (A, B, mu, nu, rho) -- see `_COEFF_MAX_SPIN0`'s docstring for why
        # they need different bounds.
        bound = jnp.concatenate([jnp.full(9, _COEFF_MAX_SPIN0),
                                 jnp.full(5, _COEFF_MAX)])
        return x * jax.lax.rsqrt(1.0 + (x / bound) ** 2)


def _edge_factor(z, chart_loc, chart_scale):
    """Exact zero at the Mr/Mf point-source ceiling, where a template carries
    no shape at all and so cannot respond to shear -- z1, z2 and e are all
    fixed at their pure-weight-function values there regardless of g, and the
    physical claim goes no further than that: it says nothing about the RATE
    the response vanishes at, which `_Coeffs` -- already conditioned on this
    same ratio via its `a` invariant, and bounded so it cannot blow up to
    cancel a small prefactor -- remains free to shape.  z1 is the STANDARDISED
    bare ratio (`_chart_spin0_jac`'s docstring), so this undoes that one
    affine map to recover the raw Mr/Mf ratio the ceiling is defined on.

    Plain linear taper over the WHOLE domain, `1` at ratio=0 down to `0` at
    `POINT_SOURCE` -- no transition-width knob.  An earlier version confined
    the ramp to a hand-picked margin below the ceiling on the theory that it
    would then be a no-op everywhere the estimator windows on; that margin was
    calibrated against one population's Mr/Mf distribution and silently broke
    on `gauss2_v3d`, whose ratio sits packed against the ceiling (median 3.15
    against `POINT_SOURCE` 3.69), so the "no-op" band covered ~45% of the
    population and suppressed its mean response by ~17%.  A per-population
    tuning constant that does not transfer is worse than the saturation this
    plain form costs -- see `_Coeffs`, which is conditioned on this same
    ratio and free to compensate for a taper it knows the shape of.
    """
    ratio = z[1] * chart_scale[1] + chart_loc[1]
    return jnp.clip(1.0 - ratio / POINT_SOURCE, 0.0, 1.0)


def project_to_physics(coeffs, z, g, e_scale, chart_loc, chart_scale, bound=False, edge0=False, kinematic=False):
    """
    Project 14 basis coefficients into the physical Q (5,2) and R (5,2,2) tensors,
    based on the shift defined in response().

    `bound=True` (`ShearResponse.bound`, `--shear-bound 1`) reads slot 9 as the
    RADIAL coefficient A~ and sets A = A~ (1 - |e|^2/E_MAX^2) - B |e|^2, so the
    radial part of de/dg, A + B|e|^2 = A~ (1 - |e|^2/E_MAX^2), vanishes at the
    chart's edge.  Physics: shear maps the edge of the ellipticity domain onto
    itself (a line sheared is a line), so the transport must carry the model's
    support |e| < E_MAX into itself -- the continuity-equation counterpart of
    `_edge_factor` at the point-source ceiling.  It also makes the chart-unit
    radial response exactly A~/(E_MAX e_scale): spin2_bound's radial stretch
    1/(E_MAX (1 - |e|^2/E_MAX^2)) cancels against it, where before it grew
    without bound (15-50x the physical value at the J0 spike draws).  The
    tangential part, A - B|e|^2, stays free.  Measured: the one well-behaved
    J0 seed (s7) learned radial ~2(1 - |e|^2) unprompted, the exact-ellipse
    value.  ponytail: first order only; the O(g^2) radial condition at the edge
    couples mu, nu, rho to (A - B E_MAX^2)^2 -- add it if R shows the same leak.

    `kinematic=True` (`--shear-kin 1`, 2026-12-16): the first-order spin-2 response is the EXACT shear kinematics of
    unweighted second moments (chi' = chi + 2 g (1 - |chi|^2) along chi, + 2 g across it -- true for ANY image, since
    shear acts as Q -> A Q A^T) times a learned resolution factor.  Slot 9 is rho (bounded by `_RHO_MAX`), slot 10 is
    delta, and
        radial     A + B|e|^2 = 2 rho k(|e|),       k = (1 - |e|^2)(1 - (|e|/E_MAX)^8)
        tangential A - B|e|^2 = 2 (rho + |e|^2 delta)
    so radial = tangential at e = 0 (isotropy) and the |e| shape is fixed by kinematics; morphology, weight and PSF
    enter only through rho, delta.  Templates: rho flat in |e| to ~10% (radial) / ~28% (tangential) at |e| 0.6.
    The (|e|/E_MAX)^8 factor only zeroes the radial velocity at the chart edge (<1% below |e| 0.55), cancelling
    spin2_bound's 1/(1 - |e|^2/E_MAX^2) stretch.  Excludes `bound`.  Second-order terms (mu, nu, rho_3) stay free.

    `edge0=2` (`--shear-edge0 2`, 2026-11-07, RESULTS 5.21): NO taper at all.  With --deconvolve-templates the flow is the
    NOISY-template density, whose transport is the posterior-mean velocity E[u(Y) | X] (TEMPLATE_NOISE_DOUBLE_COUNT Lemma 2),
    and that does not vanish at the ceiling: a noisy template at Mr/Mf 3.85-3.90 comes from noiseless galaxies at ~3.74 that
    respond (faint: 26% of the mid-size e1 response there, 22-24% past the ceiling, where the clip forced exactly 0).  The
    exact zero is a property of NOISELESS point sources only.

    `edge0=1` (`ShearResponse.edge0`, `--shear-edge0 1`, 2026-11-06, RESULTS 5.21): `_edge_factor`'s `s` multiplies
    only the e-INDEPENDENT terms -- the spin-2 A (its radial-bounded part when `bound`) and the spin-0 |g|^2 term c2.
    Every other term is proportional to a power of e (spin-0 c1 Re(e* g) and c3 Re(e*^2 g^2), spin-2 B e e, mu e*,
    nu e, rho e^3), and at the point-source ceiling e IS its pure-weight value 0, so those vanish there already; the
    old outer `s` only forced their coefficients to true/s.  Measured on the trained A2s / J0 layers: |B| needs ~1/s,
    sits pinned at _COEFF_MAX = 12 for 69% of templates at Mr/Mf 3.35-3.5 and 100% above 3.5, and the B e^2 part of
    de1/dg1 came out 0.80 of the true slope at 3.35-3.5 (0.66 at 3.5-3.7) while the e = 0 response was exact
    (dev/j0b_local/corner/edge_probe.py).  Default False: every existing checkpoint evaluates unchanged.
    """
    # Un-standardise z[3], z[4] to the un-standardised chart coordinate
    # (w1, w2) -- the spin-2 mean is always 0 (`RawMomentStandardize._effective`
    # forces it), so this is a pure scaling, unlike the spin-0 slots -- then
    # invert `spin2_bound` to recover the physical ellipticity e = (e1, e2)
    # this coefficient algebra is written in terms of.  Both hoisted out of
    # `shift_func`: neither depends on `g_vec`, so recomputing them inside the
    # function `jax.jacfwd`/`jax.hessian` differentiate over would be wasted
    # work at best and, since `J_spin2` below is itself an autodiff call,
    # nested-autodiff hazard at worst -- same reasoning as `_chart_spin0_jac`'s
    # call one line below.
    w1, w2 = z[3] * e_scale, z[4] * e_scale
    e1, e2 = spin2_unbound(w1, w2)
    e = jax.lax.complex(e1, e2)
    # Local Jacobian of spin2_bound at this point, d(w1,w2)/d(e1,e2), 2x2.
    # Computed by autodiff through the SAME function the chart itself uses for
    # its forward transform -- deliberately not hand-derived, so it is
    # provably impossible for this to drift from the actual chart the way
    # `_chart_spin0_jac`'s did.
    J_spin2 = jax.jacfwd(
        lambda ee: jnp.stack(spin2_bound(ee[0], ee[1])))(jnp.array([e1, e2]))

    # Q and R in CLOSED FORM.  The shift is a fixed polynomial in g, so its
    # g-derivatives at 0 are read off term by term.  This used to be
    # jacfwd/hessian of the polynomial, which sat under the log-det's
    # jacfwd(unshear) under bias.py's g-Hessian -- four nested autodiff levels
    # and ~95% of the estimator's per-draw cost (logs/profile_layers.log).
    s0, A, B, mu, nu, rho = (coeffs[:9].reshape(3, 3), coeffs[9], coeffs[10],
                             coeffs[11], coeffs[12], coeffs[13])
    s = _edge_factor(z, chart_loc, chart_scale)
    # edge0: the taper on the e-independent part of A only (see the docstring); otherwise one outer s on Q and R below.
    sA = s if edge0 == 1 else 1.0
    if kinematic:
        r2 = e1 * e1 + e2 * e2
        rk = sA * A * jax.lax.rsqrt(1.0 + (A / _RHO_MAX) ** 2)
        kf = (1.0 - r2) * (1.0 - (r2 / E_MAX ** 2) ** 4)
        A, B = rk * (kf + 1.0) + r2 * B, -rk * (1.0 + r2 ** 3 * (1.0 - r2) / E_MAX ** 8) - B
    elif bound:
        r2 = e1 * e1 + e2 * e2
        A = sA * A * (1.0 - r2 / E_MAX ** 2) - B * r2
    else:
        A = sA * A
    J0 = _chart_spin0_jac(z, chart_loc, chart_scale)
    # spin 0: p1 = Re(e* g), p2 = |g|^2, p3 = Re(e*^2 g^2)
    u, v = e1 * e1 - e2 * e2, 2.0 * e1 * e2
    c1, c2, c3 = J0 @ s0[:, 0], J0 @ s0[:, 1], J0 @ s0[:, 2]
    I2 = jnp.eye(2)
    H3 = 2.0 * jnp.array([[u, v], [v, -u]])
    Q0 = c1[:, None] * jnp.stack([e1, e2])[None, :]
    R0 = 2.0 * sA * c2[:, None, None] * I2 + c3[:, None, None] * H3
    # spin 2, complex: d/dg1, d/dg2 of c g -> (c, ic); of c g* -> (c, -ic);
    # d2 of c g^2 -> 2c[[1, i], [i, -1]]; c|g|^2 -> 2c I; c g*^2 -> 2c[[1, -i], [-i, -1]]
    lin_g, lin_gc = A, B * e * e
    Q2 = jnp.stack([lin_g + lin_gc, 1j * (lin_g - lin_gc)])            # (2,)
    q_g2, q_ab, q_gc2 = mu * jnp.conj(e), nu * e, rho * e * e * e
    R2 = 2.0 * jnp.array([[q_g2 + q_ab + q_gc2, 1j * (q_g2 - q_gc2)],
                          [1j * (q_g2 - q_gc2), -q_g2 + q_ab - q_gc2]])  # (2, 2)
    # physical ellipticity -> standardised chart units via spin2_bound's Jacobian
    to_z = lambda c: jnp.tensordot(J_spin2, jnp.stack([c.real, c.imag]), 1) / e_scale
    Q = jnp.concatenate([Q0, to_z(Q2)], axis=0)                          # (5, 2)
    R = jnp.concatenate([R0, to_z(R2)], axis=0)                          # (5, 2, 2)
    # `s` does not depend on g, so scaling the g-independent Q, R by it is
    # exactly the same as scaling `shift_func` itself before differentiating.
    if edge0:
        return Q, R
    return s * Q, s * R


def response(coeffs, z, g, e_scale, chart_loc, chart_scale, bound=False, edge0=False, kinematic=False):
    """The equivariant second-order response of `z` to `g`."""
    Q, R = project_to_physics(coeffs, z, g, e_scale, chart_loc, chart_scale, bound, edge0, kinematic)
    return z + Q @ g + 0.5 * jnp.einsum("ijk,j,k->i", R, g, g)




class ShearResponse(AbstractBijection):
    """Second-order shear response of the five even moments, conditioned on g.

    ``transform`` maps data -> base (unshear), ``inverse`` base -> data (shear),
    matching flowjax's convention that a flow wraps its bijection in ``Invert``.
    """

    shape: tuple = (5,)
    # Static: it is metadata, not a parameter.  Assigning a plain field in
    # __init__ would make its contents pytree LEAVES, which changes the
    # serialised leaf count and breaks every existing checkpoint.
    cond_shape: tuple = eqx.field(static=True, default=(2,))
    coeffs: _Coeffs
    # The standardiser's spin-2 std, FROZEN -- see `response`.
    e_scale: jax.Array = eqx.field(default=None)
    # Its mean and std for the three spin-0 slots, FROZEN for the same reason
    # and used the same way: `_chart_spin0_jac` needs them to recover u and v.
    chart_loc: jax.Array = eqx.field(default=None)
    chart_scale: jax.Array = eqx.field(default=None)
    # Physics-bounded response (`u_box` given): `_Coeffs.inputs`' clamp and
    # `project_to_physics`'s radial zero.  Static, so not a leaf.
    bound: bool = eqx.field(static=True, default=False)
    # `project_to_physics`'s edge0: 0 the outer point-source taper, 1 on the e-independent terms only, 2 none.  Static.
    edge0: int = eqx.field(static=True, default=0)
    # `project_to_physics`'s kinematic form (2026-12-16).  Static.
    kinematic: bool = eqx.field(static=True, default=False)

    def __init__(self, key, nn_width=128, nn_depth=3, activation=jnn.silu,
                 cond_dim=2, e_scale=1.0, u_mean=None, u_white=None,
                 chart_loc=None, chart_scale=None, u_box=None, split_qr=False, edge0=False, kinematic=False):
        self.coeffs = _Coeffs(key, nn_width, nn_depth, activation,
                              u_mean=u_mean, u_white=u_white, u_box=u_box, split_qr=split_qr)
        self.bound = u_box is not None
        self.edge0 = int(edge0)
        self.kinematic = bool(kinematic)
        assert not (self.kinematic and self.bound), "kinematic excludes shear-bound"
        self.e_scale = non_trainable(jnp.asarray(e_scale))
        # Defaults match `RawMomentStandardize`'s own (mean 0, std 1), so an
        # ad-hoc layer stays consistent with an ad-hoc chart.
        self.chart_loc = non_trainable(
            jnp.zeros(3) if chart_loc is None else jnp.asarray(chart_loc, jnp.float32))
        self.chart_scale = non_trainable(
            jnp.ones(3) if chart_scale is None else jnp.asarray(chart_scale, jnp.float32))
        # (2,) alone, or (5,) = [g1, g2, C00, C01, C11] when chained with the
        # centroid layer, which reads the other three.
        self.cond_shape = (cond_dim,)

    def unshear(self, x, condition):
        """Closed form; `transform`'s map, from observed moments back to base.

        Reads g as the FIRST two entries of `condition` -- see `cond_dim`.
        """
        g = condition[:2]
        f, a, b, q, _ = _invariants(x)
        return response(self.coeffs(f, a, b, q), x, g, unwrap(self.e_scale),
                        unwrap(self.chart_loc), unwrap(self.chart_scale), self.bound, self.edge0, self.kinematic)

    def response_tensors(self, x):
        """`(Q, R)` at `x`: `unshear`'s own first and second g-derivatives.

        `response` IS `z + Q @ g + 0.5 g.R.g` and `project_to_physics` builds
        `Q`, `R` at `jnp.zeros(2)` from `x` alone -- its `g` argument is dead,
        never read.  So these tensors are exactly `d unshear/dg` and
        `d2 unshear/dg2` at g = 0, available in closed form, and there is no
        reason to recover them by differentiating `unshear` with respect to g.
        """
        f, a, b, q, _ = _invariants(x)
        return project_to_physics(
            self.coeffs(f, a, b, q), x, jnp.zeros(2), unwrap(self.e_scale),
            unwrap(self.chart_loc), unwrap(self.chart_scale), self.bound, self.edge0, self.kinematic)

    def shear(self, y, condition):
        """Invert `unshear` in closed form, by inverting its g-series.

        `unshear` is the identity at g = 0, so write it as
        U(x, g) = x + A(x).g + (1/2) g.B(x).g + O(g^3) and solve
        U(X(y, g), g) = y order by order:

            X = y - A.g + (1/2) g.[ (C + C^T) - B ].g,   C_iab = d_j A_ia A_jb

        with A, B and dA/dx all evaluated at y.  No iteration, no solve, no
        convergence criterion.

        A and B are READ OFF `response_tensors`, not differentiated out of
        `unshear`.  They are `Q` and `R`, which `project_to_physics` already
        builds in closed form; recovering them with `jacfwd(unshear, argnums=1)`
        and its double meant differentiating THROUGH `project_to_physics` --
        which itself contains a `jacfwd` and a `hessian` -- so the old `a`, `b`,
        `B` stack ran three and four levels of nesting deep to reproduce
        tensors already in hand.  Only `dA/dx` is a real derivative and it stays
        one `jacfwd`.  Identical to float32 roundoff (`tests/test_shear.py`).

        The residual is O(g^3), which is the order at which `response` stops
        modelling anything: the layer IS a second-order shear response, so
        inverting it past second order would be inverting its truncation error.
        Exact at g = 0, where the map is the identity in both directions and
        where every proposal this flow samples for is drawn.  What it costs is
        exact invertibility at g != 0 -- see tests/test_shear.py for the
        measured round-trip residual, and note that a proposal drawn through
        this path is importance-weighted by a log_prob that uses the exact
        `unshear`, so the residual biases nothing, it only costs ESS.
        """
        g = condition[:2]
        a, B = self.response_tensors(y)                         # (5,2), (5,2,2)
        # The one genuine derivative: dQ/dx.  `response_tensors`' R is unused
        # inside here and XLA drops it.
        b = jax.jacfwd(lambda x: self.response_tensors(x)[0])(y)  # (5, 2, 5)
        C = jnp.einsum("iaj,jb->iab", b, a)                     # (5, 2, 2)
        quad = C + C.transpose(0, 2, 1) - B
        return y - a @ g + 0.5 * jnp.einsum("iab,a,b->i", quad, g, g)

    def transform_and_log_det(self, x, condition=None):
        return (self.unshear(x, condition),
                jnp.linalg.slogdet(jax.jacfwd(self.unshear)(x, condition))[1])

    def inverse_and_log_det(self, y, condition=None):
        x = self.shear(y, condition)
        return x, -jnp.linalg.slogdet(jax.jacfwd(self.unshear)(x, condition))[1]

    def _log_det_g2(self, x, condition):
        """Second-order Taylor of log|det d(unshear)/dx| in g about g = 0.

        `unshear` is exactly x + Q(x).g + 0.5 g.R(x).g (`response_tensors`), so
        J = I + A_a g_a + 0.5 B_ab g_a g_b with A_a = dQ_a/dx, B_ab = dR_ab/dx and
        log det J = tr(A_a) g_a + 0.5 g_a g_b [tr(B_ab) - tr(A_a A_b)] + O(g^3).
        EXACT in value and in the first two g-derivatives AT g = 0 -- which is
        all `bias.py` reads -- but NOT a substitute for `transform_and_log_det`
        at g != 0 (training, `--window-terms` draws at g != 0).  `x` must not
        depend on g (true when this layer's input is the chart/centroid output).
        Cost: two x-Jacobians, no autodiff through slogdet(jacfwd(...)) and so
        no nested g-derivatives.
        """
        g = condition[:2]
        b = jax.jacfwd(lambda z: self.response_tensors(z)[0])(x)       # (5, 2, 5) dQ_ia/dx_j
        dR = jax.jacfwd(lambda z: self.response_tensors(z)[1])(x)      # (5, 2, 2, 5) dR_iab/dx_j
        t1 = jnp.einsum("iai->a", b)
        t2 = jnp.einsum("iabi->ab", dR) - jnp.einsum("iaj,jbi->ab", b, b)
        return g @ t1 + 0.5 * g @ t2 @ g


def dm_dg(layer, m, chart):
    """The layer's generative (dm/dg, d2m/dg2) at g = 0, in bfd's column layout.

    Returns ``(2, 5)`` ordered [g1, g2] and ``(3, 5)`` ordered
    [g1g1, g1g2, g2g2] -- directly comparable to the ``dm_dg`` / ``d2m_dg2``
    columns an imsims catalog carries.

    `chart` is the `RawMomentStandardize` the layer now sits behind, and it is
    NOT optional.  The layer responds in standardised coordinates, so its raw
    g-derivative is dz/dg; what bfd tabulates is dm/dg.  Composing the chart on
    both sides -- raw in, shear in z, raw out -- converts it, and taking the
    g-derivatives of that composite gets the second order right too (a bare
    Jacobian factor would miss the chart's own curvature term).

    `shear.check` compares against it as the model's one piece of external
    ground truth -- an independent held-out test, since training is now pure
    NLL.  Feeding the layer raw moments here after the reordering would
    compare z-derivatives against raw truth, silently.
    """
    f = lambda g: chart.inverse(layer.shear(chart.transform(m), g))
    g0 = jnp.zeros(2)
    # dm/dg is the primal of the outer jacfwd (has_aux), not a second pass of its own: same arithmetic, one pass
    H, first = jax.jacfwd(lambda g: (lambda j: (j, j))(jax.jacfwd(f)(g)), has_aux=True)(g0)   # (5, 2, 2), (5, 2)
    first = first.T                                  # (2, 5)
    second = jnp.stack([H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]])
    return first, second
