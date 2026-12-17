"""
centroid.py
===========
Phase 3: fit and validate `models.centroid.CentroidMarginalize` against a
catalog of shifted template copies.  The layer is a closed-form transport (see
its module docstring) with ONE trained coefficient, the k^4 spin-2 bracket, so
`train` runs the NLL loop over that and `check` reports the shift it produces
against the catalog's own weighted copy means.  Use `--holdout` to keep a
fraction of the galaxies out of training and report `check` on those.

The validation set is not the galaxies -- it is their *copies*.
`imsims.copies` replicates every template galaxy over a grid of coordinate
origins u and records the moments m(u) and first moments X(u) of each, which is
the left-hand side of the paper's eq. (36).  The weight of a copy under a target
whose first moments have covariance Sigma_X is

    w(u) = d2u . |J(u)| . N(X(u); 0, Sigma_X)

so the marginalised prior is the w-weighted distribution of the m(u).  That is
what `check` compares `CentroidMarginalize`'s analytic transport against.

Why draw rather than weight
---------------------------
Copy weights span e^-8 across a galaxy's grid, so a flat batch of copies has an
effective sample size of ~13% of its length -- the classic reason this needed
self-normalised importance sampling before.  It does not need it here.  The
weights of ONE galaxy's copies sum to that galaxy's detection probability, and
`imsims` measures that as 1.00000 for every galaxy when sn_min = 0.  So drawing
galaxies uniformly and then one copy each in proportion to w is exact
stratification at full ESS, with no importance weights anywhere.

That equality is a property of the no-selection case, not a general one.  Turn on
a flux cut and the per-galaxy sum becomes P(s|G) < 1 and genuinely varies between
galaxies; `CopySampler` would then have to carry it as a per-galaxy weight
instead of normalising it away.  `tests/test_centroid.py::test_sampler_is_the
_weighted_distribution` and imsims' own
`test_copy_weights_sum_to_the_detection_probability` are what license it today.

Staging
-------
Sigma_X is the same for every galaxy in the current sims (fixed noise level,
circular PSF), so this stage asks only whether the layer can represent the
marginalisation at all -- the conditioning is on a constant.  `--sigma-scale`
reweights the same catalog to a different Sigma_X without regenerating it, which
is what the catalog's factor-1.4 grid margin is for, and is the cheap way to see
the layer's Sigma_X dependence before the sims grow a varying noise level and
then an elliptical PSF.

Usage:
    python centroid.py train --copies ../bfd_cnf_imsims/data/copies_bulgedisc.fits
    python centroid.py check --copies ../bfd_cnf_imsims/data/copies_bulgedisc.fits
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from pathlib import Path

import equinox as eqx
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

import train_loop

from paramax import unwrap

import bulk
import shear
from models.bijections import CentroidShearAdapter, CoeffNet, SigmaXBlockLayer, _bound_coeff_input, check_point_source
from models.centroid import dm_dsigma

# The copy-weight convention lives in imsims and must not be duplicated here: it
# is the one place the |J| choice of eq. (35) vs (36) is made, and two copies of
# that would drift.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bfd_cnf_imsims"))
try:
    from imsims.copies import log_jacobian, log_weights, log_weights_base
except ImportError as exc:                                  # pragma: no cover
    raise SystemExit("centroid.py needs ../bfd_cnf_imsims on the path: "
                     f"{exc}") from None

MOMENT_LABELS = ["Mf", "Mr", "M1", "M2", "Mc"]


def load_copies(path):
    """Read an `imsims.copies` catalog -> (copies, galaxies)."""
    check_point_source(shear.catalog_point_source(path, "COPIES"), path)
    with fitsio.FITS(path) as f:
        return f["COPIES"].read(), f["GALAXIES"].read()


class CopySampler:
    """Draw one shifted copy per galaxy, in proportion to its eq.-36 weight.

    Galaxies are drawn in proportion to the SUM of their copy weights, not
    uniformly.  That sum is the galaxy's detection probability, and it is not
    always 1: on a shallow catalog it is 1.00000 for every galaxy, but at
    noise_sigma = 2.73 the faintest ~1% fall to 0.98 and the worst to 0.69,
    because their centroid distribution reaches the `det J <= 0` boundary that
    `makeTemplates` cuts on -- the paper's positive-Jacobian assumption (sec.
    5.3) failing at low S/N, not a grid that is too small (none of them come
    near `XY_MAX`).  Those galaxies really are less likely to be detected at all,
    so normalising the sum away would over-weight exactly the objects the
    formalism represents worst.

    Within a galaxy the copies are then drawn by weight, which is exact
    stratification at full ESS -- the point of doing it this way rather than
    self-normalised importance weighting over a flat batch of copies, where the
    e^-8 spread of the weights leaves an ESS of ~13% of the batch.

    Copies must be grouped by `gal`, which `imsims.copies` writes them as.
    """

    def __init__(self, copies, sigma_x):
        w = np.exp(log_weights(copies, sigma_x))
        self.m = np.ascontiguousarray(copies["moments"], dtype=np.float64)
        # Each copy's OWN exact shear derivatives, when the catalog carries them.
        # A copy is the parent measured about a shifted origin, so the parent's
        # derivatives do NOT transfer -- these have to come from the catalog, and
        # `imsims.copies` now stores them (bfd's `makeTemplates` computed them all
        # along; only slot D0 used to be kept).  Without them the layer can only
        # be trained at g = 0.
        names = copies.dtype.names
        self.dm = (np.ascontiguousarray(copies["dm_dg"], dtype=np.float64)
                   if "dm_dg" in names else None)
        self.d2m = (np.ascontiguousarray(copies["d2m_dg2"], dtype=np.float64)
                    if "d2m_dg2" in names else None)
        # One running cumulative sum serves every galaxy: within a group the CDF
        # is just cw shifted by the group's base, so a single searchsorted over
        # the whole array does the per-galaxy draw for the entire batch at once.
        self.cw = np.cumsum(w)
        gal = copies["gal"]
        # FITS hands back big-endian ints, which JAX will not accept.
        self.ids = np.unique(gal).astype(np.int64)
        self.starts = np.searchsorted(gal, self.ids, side="left")
        self.ends = np.searchsorted(gal, self.ids, side="right")
        self.base = self.cw[self.starts] - w[self.starts]
        self.total = self.cw[self.ends - 1] - self.base
        # P(s|G) as a galaxy-selection probability -- see the class docstring.
        self._gal_cdf = np.cumsum(self.total)
        self._gal_cdf /= self._gal_cdf[-1]

    @property
    def n_galaxies(self):
        return len(self.ids)

    def ess(self):
        """Effective sample size per galaxy -- the paper's own sec.-2.5 diagnostic."""
        w = np.diff(np.concatenate([[0.0], self.cw]))
        num = np.add.reduceat(w, self.starts) ** 2
        den = np.add.reduceat(w * w, self.starts)
        return num / den

    def draw(self, rng, batch):
        """`batch` galaxies drawn by detection probability, one copy each by weight.

        Returns (copy moments, galaxy row indices, dm/dg, d2m/dg2) -- the second
        so the caller can line the batch up with per-galaxy quantities, and the
        last two so it can LENS the drawn copies.  The derivatives are None on a
        catalog rendered before `imsims.copies` began storing them.
        """
        gi = np.searchsorted(self._gal_cdf, rng.random(batch))
        gi = np.clip(gi, 0, len(self.ids) - 1)
        target = self.base[gi] + rng.random(batch) * self.total[gi]
        idx = np.searchsorted(self.cw, target, side="left")
        # Guard the group edges against float error in the cumulative sum.
        idx = np.clip(idx, self.starts[gi], self.ends[gi] - 1)
        return (self.m[idx], self.ids[gi],
                None if self.dm is None else self.dm[idx],
                None if self.d2m is None else self.d2m[idx])

    @property
    def has_derivatives(self):
        return self.dm is not None and self.d2m is not None


def _centroid_layer(flow):
    """The CentroidMarginalize inside the built flow.

    Located BY TYPE: the chart is bijections[0] now, so an index here would
    return the chart and train it instead of this layer.
    """
    from models.centroid import CentroidMarginalize
    for b in flow.bijection.bijection.bijections:
        if isinstance(b, CentroidMarginalize):
            return b
    raise ValueError("no CentroidMarginalize in this flow")


def _chart(flow):
    """The RawMomentStandardize, which `dm_dsigma` needs to convert its z-space
    shift back to the raw moments the copy catalog is measured in."""
    return flow.bijection.bijection.bijections[0]


def _trainable(flow):
    """Filter spec selecting only the centroid layer.

    Same reasoning as `shear._trainable`: the Sigma_X dependence is a small part
    of the total likelihood, so a free bulk will absorb batch noise and drown it.
    """
    spec = jax.tree.map(lambda _: False, flow)
    return eqx.tree_at(
        lambda f: _centroid_layer(f), spec,
        replace=jax.tree.map(eqx.is_inexact_array, _centroid_layer(flow)))


def condition(sigma_x, batch, g=(0.0, 0.0)):
    """The chain's condition vector [g1, g2, C00, C01, C11], tiled over a batch.

    Training used to run only at g = 0, because the copies were unlensed and
    there was nothing to lens them with.  There is now: `imsims.copies` stores
    each copy's own exact dm/dg and d2m/dg2, so `train` samples g over the shear
    disc and lenses the drawn copies by their own derivatives, exactly as
    `shear.train` does with templates.  That is what gives the layer's
    g-conditioned coefficients (`models/centroid.g_invariants`) a gradient --
    at g = 0 their inputs are identically zero and they never move.
    """
    row = jnp.concatenate([jnp.asarray(g, dtype=jnp.float32),
                           jnp.asarray(sigma_x, dtype=jnp.float32)])
    return jnp.tile(row, (batch, 1))


def channels(m0, d):
    """The two responses one k^4 spin-2 coefficient controls, scale-free.

    `d` is a raw-moment shift (N, 5).  Returns `dMr/Mr` and the spin-2 response
    projected on each galaxy's OWN ellipticity -- the same projection
    `check`'s `ellipticity response` line sums, taken per galaxy.  Projecting
    is what makes the spin-2 target usable: M1 and M2 average to ~0 over an
    isotropic population, so an unprojected residual is dominated by a
    direction that carries no population-level signal.

    Works on numpy or jax arrays.
    """
    Mr = m0[:, 1]
    e1, e2 = m0[:, 2] / Mr, m0[:, 3] / Mr
    dr = d[:, 1] / Mr
    return dr, (d[:, 2] / Mr - e1 * dr) * e1 + (d[:, 3] / Mr - e2 * dr) * e2


def relative_channels(m0, d):
    """`channels` extended with the two channels it left out: `dMf/Mf` and
    `dMc/Mc` -- so `train_sigmax`'s loss is entirely scale-free and no single
    bright galaxy's contribution to a batch outscales the rest by magnitude
    alone (the mechanism behind the near-inert `net_size`/`net_dipquad` a
    plain-NLL/absolute-moment loss produced -- see `train_sigmax`'s
    docstring). `dMc/Mc` matches `check`'s own scale convention (and
    `shear._scale`'s), not `_transport`'s ansatz-relative scale -- that one is
    internal to the OLD layer's bracket, not a convention any loss uses.

    Works on numpy or jax arrays, like `channels`.
    """
    dr, pr = channels(m0, d)
    return d[:, 0] / m0[:, 0], dr, d[:, 4] / m0[:, 4], pr


def train(flow, m0, truth, sigma_x, key, steps=3000, batch=8192, lr=1e-2):
    """Fit the k^4 spin-2 coefficient against the catalog's copy-weighted shifts.

    NOT the likelihood.  The copy NLL cannot see this coefficient at all:
    scanning a constant `c` from -1 to 3 moves the spin-2 response ratio from
    +6.6 to -5.5 and moves the NLL of 65536 copies by 0.7 nats with no
    structure -- less than the batch-to-batch noise of the loop this replaces,
    which duly wandered for 16000 steps and left the layer at a response ratio
    of -4.4 (`dev/c_scan.py`).  That is not a tuning failure: the whole
    marginalisation changes |e| by ~0.5%, so it is a tiny perturbation of a
    density and an enormous one of a shear response, and only an estimator
    aimed at the response can resolve it.

    So the target is `imsims.copies`' own weighted copy means -- the exact
    marginalisation of this population's own templates, which is ground truth
    for the map, not a proxy for it.  Least squares against a noisy per-galaxy
    target estimates its CONDITIONAL MEAN, which is precisely what a
    deterministic transport can carry (the `Var[.|m]` floor is the residual,
    not a bias).

    Both channels the coefficient touches are fitted, each normalised by its
    own catalog spread so neither's units decide the weighting.  They pull
    different ways -- see HANDOFF -- and letting one net see both is the point:
    a constant cannot satisfy both, a function of the invariants might.
    """
    tr_dr, tr_pr = channels(m0, truth)
    s_r, s_p = float(tr_dr.std()), float(tr_pr.std())
    print(f"targets: dMr/Mr rms {s_r:.3e}, spin-2 projection rms {s_p:.3e}")

    m0j = jnp.asarray(m0, dtype=jnp.float32)
    drj = jnp.asarray(tr_dr, dtype=jnp.float32)
    prj = jnp.asarray(tr_pr, dtype=jnp.float32)
    sx = jnp.asarray(sigma_x, dtype=jnp.float32)

    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adam(optax.cosine_decay_schedule(lr, steps)))
    params, static = eqx.partition(flow, _trainable(flow))
    state = opt.init(params)
    rng = np.random.default_rng(int(jr.randint(key, (), 0, 2**30)))

    @eqx.filter_jit
    def step(params, state, idx):
        def loss_fn(p):
            model = eqx.combine(p, static)
            mb = m0j[idx]
            pred = jax.vmap(dm_dsigma, in_axes=(None, 0, None, None))(
                _centroid_layer(model), mb, sx, _chart(model))
            dr, pr = channels(mb, pred)
            size = jnp.mean(((dr - drj[idx]) / s_r) ** 2)
            spin2 = jnp.mean(((pr - prj[idx]) / s_p) ** 2)
            return size + spin2, (size, spin2)

        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = opt.update(grads, state, params)
        return eqx.apply_updates(params, updates), state, aux

    for i in range(steps):
        idx = jnp.asarray(rng.integers(0, len(m0), batch))
        params, state, (size, spin2) = step(params, state, idx)
        if i % 250 == 0 or i == steps - 1:
            print(f"step {i:5d}  size {float(size):.5f}  spin2 {float(spin2):.5f}")
    flow = eqx.combine(params, static)
    L = _centroid_layer(flow)
    c = np.asarray(jax.vmap(L.bracket_coeffs, in_axes=(0, None, None))(
        m0j[:20000], *L.chart()))
    for j, lab in enumerate(("c_spin2", "c_spin4")):
        print(f"fitted {lab}: p5 {np.percentile(c[:, j], 5):.3f}  p50 "
              f"{np.median(c[:, j]):.3f}  p95 {np.percentile(c[:, j], 95):.3f}")
    return flow


# Row-chunk size for `weighted_copy_mean`'s pass over `copies`. Each call's
# transient arrays (lensed xy, chisq, w, w*moments) are O(chunk)-length
# instead of O(len(copies))-length, which is what decouples one worker's
# peak memory from catalog size -- see the call site's comment for the
# worker-count reasoning this enables.
_WEIGHTED_COPY_MEAN_CHUNK = 2_000_000


def weighted_copy_mean(copies, galaxies, sigma_x, base=None, g=None,
                        chunk_size=_WEIGHTED_COPY_MEAN_CHUNK, lens=False):
    """Per-galaxy w-weighted mean of the copy moments -- the layer's target.

    This is what the marginalisation does to each galaxy, straight from the
    catalog and with no flow involved. `base`, if given, is `log_weights_
    base(copies)` precomputed by the caller -- see that docstring.

    `g`, if given, is passed straight to `log_weights` -- it shears the
    DETECTION WEIGHT (which copies dominate the sum), not the moments in the
    numerator, which stay at their g=0 values (`copies["moments"]`). This is
    deliberate: `ShearResponse` already carries "how does the moment ITSELF
    shift with g", trained separately and elsewhere. Re-lensing the
    numerator here too would double-count that response. What this
    isolates, and what `ShearResponse` cannot see at all, is the OTHER
    effect -- WHICH copies the eq.-36 sum weights most heavily shifts with g
    (because a copy's own centroid response `dX/dg` differs from its
    neighbours'), independent of any single copy's own moment response. See
    The trained layer carries this effect through `SigmaXBlockLayer._A` /
    `_sigma_eff` (fit by `fit_K`), not through g-dependent targets.

    `chunk_size` processes `copies` in row-slices of this many rows at a
    time, accumulating `den`/`num` incrementally, so peak transient memory
    is O(chunk_size) rather than O(len(copies)) -- this is a pure memory/
    perf change: the returned `(mean, keep)` is numerically the same as the
    single-shot computation (up to floating-point summation-order noise,
    since each chunk's own partial `bincount` is now added into the running
    total instead of every row being accumulated in one pass -- see
    NEXT_SESSION.md's equivalence check). `chunk_size=None` disables
    chunking and reproduces the previous single-pass behaviour bit for bit.

    `lens=True` (needs `g`): the copy mean OF THE LENSED GALAXY -- numerator
    moments lensed by each copy's own dm/dg, d2m/dg2, and |J| re-evaluated on
    them ([[copies-g-weights-freeze-J]]: `log_weights(g=)` alone keeps J at
    g=0, an 8% spurious e1 response).  The target of `train_sigmax`'s
    `g_resp` term, which supervises the whole shear->centroid chain.
    """
    n_rows = len(copies)
    if chunk_size is None or chunk_size >= n_rows:
        starts = [0]
        chunk_size = n_rows
    else:
        starts = range(0, n_rows, chunk_size)
    n = len(galaxies)
    den = np.zeros(n, dtype=np.float64)
    num = np.zeros((n, 5), dtype=np.float64)
    sigma_x_arr = np.asarray(sigma_x, dtype=float)
    per_copy_sigma = sigma_x_arr.ndim > 1
    for start in starts:
        stop = min(start + chunk_size, n_rows)
        c = copies[start:stop]
        b = None if base is None else base[start:stop]
        sx = sigma_x_arr[start:stop] if per_copy_sigma else sigma_x_arr
        lw = log_weights(c, sx, base=b, g=g)
        mc = c["moments"]
        if lens:
            g1, g2 = float(g[0]), float(g[1])
            mc = (np.asarray(mc, np.float64) + g1 * c["dm_dg"][:, 0] + g2 * c["dm_dg"][:, 1]
                  + np.tensordot([0.5 * g1 * g1, g1 * g2, 0.5 * g2 * g2], c["d2m_dg2"], axes=(0, 1)))
            lw = lw + log_jacobian(mc) - log_jacobian(c["moments"])
        w = np.where(np.isfinite(lw), np.exp(lw), 0.0)
        den += np.bincount(c["gal"], weights=w, minlength=n)
        for j in range(5):
            num[:, j] += np.bincount(c["gal"], weights=w * mc[:, j],
                                     minlength=n)
    keep = den > 0
    return num[keep] / den[keep, None], keep


# `weighted_copy_mean_many` evaluates EVERY point in ONE pass over `copies`, on the
# GPU.  (Until 2026-10-05 it was one full numpy pass per point in forked CPU workers:
# each pass re-read the 20 GB big-endian record array several times -- ~100 TB of
# DRAM traffic for a 600-point grid, memory-bound, and 16 workers cut every other
# process's bandwidth 11x.)  Up front (`_copy_prep`), the host builds the sigma_x-independent
# pieces once in float64 -- lensed X, `log_weights_base` (+ the lensed |J| ratio),
# copy moments MINUS the galaxy's own -- and the GPU evaluates all K points' chi^2
# and weights for the block together.  Blocks end on galaxy boundaries (copies are
# grouped by `gal`), so each galaxy's sums complete inside one block: the float32
# exp is shifted by the per-(galaxy, point) max log weight (no underflow; num/den
# unchanged) and float32 only ever sees the small copy-minus-galaxy shift, never the
# ~1e4-sized moment.  The Gaussian part restates `imsims.copies.log_weights`
# (chi^2 + 0.5 log det + log 2 pi); tests/test_centroid.py pins it to
# `weighted_copy_mean`, which calls `log_weights` itself.


_COPY_MEAN_MAX_BLOCK = 1 << 18      # rows per GPU block (tests shrink it to exercise block edges)


@partial(jax.jit, static_argnames="n_seg")
def _copy_mean_block(seg, xy, lw0, dm, coef, n_seg):
    """One galaxy-aligned row block at all K points.  seg (B,) block-local galaxy
    index (n_seg on padding rows, dropped); xy (B, 2); lw0 (B,) sigma_x-free log
    weight (-inf = no weight); dm (B, 5); coef (K, 4) = [C11, -2 C01, C00] / det,
    -0.5 log det - log 2 pi.  -> max log weight (n_seg, K), sum of exp(lw - max)
    (n_seg, K), and that-weighted sum of dm (n_seg, K, 5)."""
    x, y = xy[:, :1], xy[:, 1:]
    lw = lw0[:, None] - 0.5 * (coef[:, 0] * x * x + coef[:, 1] * x * y
                               + coef[:, 2] * y * y) + coef[:, 3]
    mx = jax.ops.segment_max(lw, seg, n_seg, indices_are_sorted=True)
    d = lw - mx[jnp.minimum(seg, n_seg - 1)]
    w = jnp.where(jnp.isfinite(d), jnp.exp(d), 0.0)
    den = jax.ops.segment_sum(w, seg, n_seg, indices_are_sorted=True)
    num = jax.ops.segment_sum(w[:, :, None] * dm[:, None, :], seg, n_seg,
                              indices_are_sorted=True)
    return mx, den, num


def _copy_prep(copies, m0, gal, g, lens, rows=1 << 22):
    """The sigma_x-independent per-copy inputs of `_copy_mean_block`, float32:
    lensed X (n, 2), `log_weights_base` plus the lensed |J| ratio (n,; -inf = no
    weight), and copy moments minus the galaxy's own (n, 5).  Built in float64 in
    `rows`-row chunks, then cast -- the same values the per-block build gave."""
    n = len(copies)
    xy32, lw32, dm32 = (np.empty((n, 2), np.float32), np.empty(n, np.float32),
                        np.empty((n, 5), np.float32))
    q = np.array([0.5 * g[0] ** 2, g[0] * g[1], 0.5 * g[1] ** 2])
    for a in range(0, n, rows):
        b = min(a + rows, n)
        c = copies[a:b]
        lw0 = np.asarray(log_weights_base(c), np.float64)
        xy = np.asarray(c["xy"], np.float64)
        mc = np.asarray(c["moments"], np.float64)
        if g != (0.0, 0.0):
            xy = (xy + g[0] * np.asarray(c["dxy_dg"][:, 0], np.float64)
                  + g[1] * np.asarray(c["dxy_dg"][:, 1], np.float64)
                  + np.tensordot(q, np.asarray(c["d2xy_dg2"], np.float64), axes=(0, 1)))
        if lens:
            m_g0 = mc
            mc = (mc + g[0] * np.asarray(c["dm_dg"][:, 0], np.float64)
                  + g[1] * np.asarray(c["dm_dg"][:, 1], np.float64)
                  + np.tensordot(q, np.asarray(c["d2m_dg2"], np.float64), axes=(0, 1)))
            lw0 = lw0 + log_jacobian(mc) - log_jacobian(m_g0)
        xy32[a:b] = xy
        lw32[a:b] = np.where(np.isfinite(lw0), lw0, -np.inf)
        dm32[a:b] = mc - m0[gal[a:b]]
    return xy32, lw32, dm32


def weighted_copy_mean_many(copies, galaxies, sigma_x_list, g_list=None, lens=False,
                             prep_cache=None):
    """`weighted_copy_mean` at every point in `sigma_x_list` -> list of (mean, keep).

    `g_list`, if given, is one shear per point, passed as `weighted_copy_mean`'s
    `g`; every caller uses ONE shear for the whole list, which is what lets the
    lensed per-copy quantities be built once per block -- a list of different
    shears raises.  `lens` as in `weighted_copy_mean`.  Matches it to float32
    rounding of the copy-minus-galaxy shift (tests/test_centroid.py).

    `prep_cache`, a dict the caller owns, keeps the per-copy float32 inputs
    (`_copy_prep`) for the last (shear, lens) between calls: a caller that
    splits one long point list into chunks then converts and lenses the copies
    once instead of once per chunk (~35 s per pass over 140M copies).  It holds
    ~36 bytes per copy; drop the dict to free it.
    """
    gs = {(0.0, 0.0) if g is None else (float(g[0]), float(g[1])) for g in (g_list or [None])}
    if len(gs) != 1:
        raise ValueError(f"weighted_copy_mean_many needs one shear for the list, got {gs}")
    g = gs.pop()
    if lens and g == (0.0, 0.0):
        lens = False                                   # identity shear
    sx = np.asarray(sigma_x_list, np.float64).reshape(-1, 3)
    det = sx[:, 0] * sx[:, 2] - sx[:, 1] ** 2
    coef = jnp.asarray(np.stack([sx[:, 2] / det, -2.0 * sx[:, 1] / det, sx[:, 0] / det,
                                 -0.5 * np.log(det) - np.log(2.0 * np.pi)], 1), jnp.float32)
    K, n = len(sx), len(galaxies)
    m0 = np.asarray(galaxies["moments"], np.float64)
    gal = np.asarray(copies["gal"], np.int64)
    assert (np.diff(gal) >= 0).all(), "copies must be grouped by gal (imsims.copies writes them so)"
    starts = np.flatnonzero(np.r_[True, gal[1:] != gal[:-1]])     # first row of each galaxy
    bounds = np.r_[starts, len(gal)]
    B = max(min(4096, _COPY_MEAN_MAX_BLOCK), min(_COPY_MEAN_MAX_BLOCK, (1 << 28) // (5 * K)))  # (B, K, 5) f32 <= 1 GB
    assert np.diff(bounds).max() <= B, "a galaxy has more copies than one block"
    cuts = [0]
    while cuts[-1] < len(gal):                                    # galaxy-aligned blocks of <= B rows
        cuts.append(int(bounds[np.searchsorted(bounds, cuts[-1] + B, side="right") - 1]))
    n_seg = 1 << int(np.ceil(np.log2(max(np.searchsorted(starts, b) - np.searchsorted(starts, a)
                                         for a, b in zip(cuts[:-1], cuts[1:])))))
    mean = np.zeros((K, n, 5))
    log_den = np.full((K, n), -np.inf)

    def collect(job):
        g_lo, ng, out = job
        mx, den, num = (np.asarray(o, np.float64)[:ng] for o in out)
        mean[:, g_lo:g_lo + ng] = (m0[g_lo:g_lo + ng, None, :]
                                   + num / np.where(den > 0, den, 1.0)[..., None]).transpose(1, 0, 2)
        log_den[:, g_lo:g_lo + ng] = (mx + np.log(np.where(den > 0, den, 0.0))).T

    prep = None if prep_cache is None else prep_cache.get((g, lens))
    if prep is None:
        prep = _copy_prep(copies, m0, gal, g, lens)
        if prep_cache is not None:
            prep_cache.clear()                        # one (shear, lens) at a time: ~5 GB at 140M copies
            prep_cache[(g, lens)] = prep
    xy32, lw32, dm32 = prep

    pending = None
    for a, b in zip(cuts[:-1], cuts[1:]):
        gl = gal[a:b]
        pad = B - (b - a)
        blk = (np.r_[gl - gl[0], np.full(pad, n_seg)].astype(np.int32),
               np.pad(xy32[a:b], ((0, pad), (0, 0))),
               np.r_[lw32[a:b], np.full(pad, -np.inf, np.float32)],
               np.pad(dm32[a:b], ((0, pad), (0, 0))))
        job = (int(gl[0]), int(gl[-1] - gl[0] + 1), _copy_mean_block(*blk, coef, n_seg=n_seg))
        if pending is not None:                       # host collects block i-1 while GPU runs i
            collect(pending)
        pending = job
    collect(pending)
    keep = log_den > -745.0           # float64 exp underflows below ~-745: den > 0, as `weighted_copy_mean`
    return [(mean[k][keep[k]], keep[k]) for k in range(K)]


def check(flow, copies, galaxies, sigma_x, n=4000, skip=0):
    """Compare the layer's own shift with the catalog's weighted copy means.

    Diagnostic only, exactly as `shear.check` is: the layer is a transport that
    matches DENSITIES, so it is not obliged to reproduce any single galaxy's
    marginalisation -- only the conditional mean of it, which is what the columns
    below measure.  The scatter that no deterministic transport can carry is the
    `Var[.|m]` floor of the module docstring.
    """
    target, keep = weighted_copy_mean(copies, galaxies, sigma_x)
    m0 = galaxies["moments"][keep][skip:skip + n]
    target = target[skip:skip + n]
    layer, chart = _centroid_layer(flow), _chart(flow)
    sx = jnp.asarray(sigma_x, dtype=jnp.float32)
    pred = np.asarray(jax.vmap(dm_dsigma, in_axes=(None, 0, None, None))(
        layer, jnp.asarray(m0, dtype=jnp.float32), sx, chart))
    truth = target - m0

    # Normalise by each moment's own magnitude; the spin-2 pair by Mr, since M1
    # and M2 pass through zero (same convention as shear._scale).
    scale = np.stack([m0[:, 0], m0[:, 1], m0[:, 1], m0[:, 1], m0[:, 4]], axis=1)
    print(f"  {'':4s} {'layer shift':>13s} {'catalog shift':>14s} {'resid':>10s}")
    for j, lab in enumerate(MOMENT_LABELS):
        p, t = pred[:, j] / scale[:, j], truth[:, j] / scale[:, j]
        print(f"  {lab:4s} {p.mean():+13.3e} {t.mean():+14.3e} "
              f"{np.sqrt(np.mean((p - t) ** 2)):10.3e}")

    # The number that decides whether this was worth doing: how much of the
    # ellipticity amplification the layer reproduces.
    def e(m):
        return (m[:, 2] + 1j * m[:, 3]) / m[:, 1]

    e0 = e(m0)
    resp = lambda mm: ((e(mm) * np.conj(e0)).real.sum()
                       / (e0 * np.conj(e0)).real.sum() - 1.0)
    rc, rl = resp(target), resp(m0 + pred)
    print(f"  ellipticity response  catalog {rc:+.4e}   layer {rl:+.4e}"
          f"   ratio {rl / rc:.4f}")


# ---------------------------------------------------------------------------
# SigmaXBlockLayer training (NLL, not the CentroidMarginalize regression above)
# ---------------------------------------------------------------------------
#
# SigmaXBlockLayer has five independent coefficient nets, trained by
# `train_sigmax` -- see its docstring for what the loss is and why (a
# flux-relative regression against `weighted_copy_mean`'s own eq.-36 target,
# not NLL: an NLL/log_prob-based attempt was tried first and measured to fail
# for reasons that motivated this replacement).
REPORT = 500

# `full_loss` (inside `train_sigmax`) evaluates every (grid scale, eval
# galaxy) pair; chunking the grid axis into batches of this size caps its
# peak memory (see the comment at its definition) instead of letting it grow
# with `n_grid` (hundreds to low thousands for `--anisotropic --n-aniso`
# grids). Picked as "small enough to bound memory at the largest grids
# tried so far, large enough that `jax.lax.map`'s per-batch overhead stays
# negligible" -- not tuned further; lower it if a future grid still OOMs.
_FULL_LOSS_CHUNK = 32

# `--anisotropic`'s training grid: (|e|, position angle in radians).  Two
# DIFFERENT angles are required -- a single angle would let the nets learn a
# direction-specific shortcut (e.g. "M1 only") that happens to work there and
# nowhere else, rather than the general e1/e2-covariant dependence Sigma_X's
# own ellipticity actually needs.  Magnitudes match the class docstring's
# calibration bound (`e_max=0.1` in `bulk.build_flow`'s SigmaXBlockLayer
# construction) with margin on both sides.
ANISO_TRAIN_POINTS = ((0.05, 0.0), (0.07, np.pi / 4), (0.02, np.pi / 8))



def _aniso_sigma_x(sigma_x, e_mag, theta):
    """An anisotropic Sigma_X with the SAME trace as isotropic `sigma_x`
    (`[C00, C01, C11]`) but ellipticity `(e1, e2) = e_mag*(cos 2theta, sin
    2theta)`, in the identical `log_scale/e1/e2` parameterisation
    `SigmaXBlockLayer._unpack` -> `cx_to_sx_cond` uses internally
    (`models.bijections._sx_cond_to_CX`'s inverse convention) -- so a test
    point built here lands at exactly the `T_n`/anisotropy the layer itself
    would compute from it, not merely SOME anisotropic covariance.
    """
    C00, C01, C11 = (float(v) for v in sigma_x)
    log_scale = 0.5 * float(np.linalg.slogdet(np.array(
        [[C00, C01], [C01, C11]]))[1])
    e1, e2 = e_mag * np.cos(2.0 * theta), e_mag * np.sin(2.0 * theta)
    half_T = np.exp(log_scale) / np.sqrt(max(1.0 - e_mag**2, 1e-8))
    return np.array([half_T * (1.0 + e1), half_T * e2, half_T * (1.0 - e1)])

def _sigmax_layer(flow):
    """The SigmaXBlockLayer inside the built flow.  Located BY TYPE, same
    reasoning as `_centroid_layer`."""
    for b in flow.bijection.bijection.bijections:
        if isinstance(b, SigmaXBlockLayer):
            return b
    raise ValueError("no SigmaXBlockLayer in this flow")


def _shear_layer(flow):
    """The ShearResponse inside the built flow.  Located BY TYPE -- its index
    depends on whether `--adapter` inserted a `CentroidShearAdapter` ahead of
    it, same reasoning as `_centroid_layer`."""
    from models.shear import ShearResponse
    for b in flow.bijection.bijection.bijections:
        if isinstance(b, ShearResponse):
            return b
    raise ValueError("no ShearResponse in this flow")


def _shear_idx(flow):
    """Index of the ShearResponse in the built flow's bijection list."""
    from models.shear import ShearResponse
    bij = flow.bijection.bijection.bijections
    for i, b in enumerate(bij):
        if isinstance(b, ShearResponse):
            return i
    raise ValueError("no ShearResponse in this flow")


def _order2_split_opt(opt, params):
    """--adapter-order2: give the adapter's net2 its own copy of `opt` (so its own clip_by_global_norm).  One global-norm
    clip over everything let net2's (g_resp2) gradient rescale the first-order nets' update batch by batch -- a
    correlated reweighting of the first-order fit that the stop-gradient decoupling cannot see (RESULTS 5.21, A2s2
    transport +0.4).  Adam is per-leaf, so the first-order nets then follow exactly the optimizer they would without
    net2.  `params` = (flow, heads) as partitioned for training; `opt` unchanged when there is no net2."""
    if getattr(_adapter_layer(params[0]), "net2", None) is None:
        return opt
    lab = jax.tree.map(lambda _: "main", params)
    lab = eqx.tree_at(lambda p: _adapter_layer(p[0]).net2, lab, replace_fn=lambda t: jax.tree.map(lambda _: "o2", t))
    return optax.multi_transform({"main": opt, "o2": opt}, lab)


def _adapter_layer(flow):
    """The CentroidShearAdapter inside the built flow, or `None` if
    `--adapter` was not used -- unlike `_sigmax_layer`/`_shear_layer`, this
    one's absence is a normal, not an error, case."""
    for b in flow.bijection.bijection.bijections:
        if isinstance(b, CentroidShearAdapter):
            return b
    return None


ADAPTER_ONLY = False   # set by --adapter-only
RESP_SG_TRI = False    # set by --resp-sg-tri
IMPLICIT_PEN = 0.0     # set by --implicit-pen (2026-11-09): decouple placement from response
RESP_AT_FLOW = False   # set by --resp-at-flow (2026-11-09): response targets converted to z at the flow's copy mean


def _sg_tri(layer):
    """`layer` with its spin0_tri nets (net_t0/1/2) stop-gradiented: used in the g_resp term only, so those position
    shifts are fitted by the g = 0 copy-mean regression alone and the response is carried by the adapter (2026-11-09,
    FINAL_VALIDATION_RESULTS.md "shared spin-0 structure": with both free, the adapter learned a wrong-way mid-flux
    correction).  A no-op without spin0_tri or without --resp-sg-tri."""
    if not RESP_SG_TRI or getattr(layer, "net_t0", None) is None:
        return layer
    sg = lambda n: jax.tree.map(lambda a: jax.lax.stop_gradient(a) if eqx.is_array(a) else a, n)
    return eqx.tree_at(lambda l: (l.net_t0, l.net_t1, l.net_t2), layer, (sg(layer.net_t0), sg(layer.net_t1), sg(layer.net_t2)))


def _sigmax_trainable(flow):
    """Filter spec selecting only the SigmaXBlockLayer's coefficient nets
    except `net_K`, which `fit_K` fits separately and keeps frozen here --
    plus, when `--adapter` is in use, the whole `CentroidShearAdapter`
    (its frozen `e_scale` is wrapped `non_trainable`, same mechanism as
    `ShearResponse`'s own frozen leaves -- see `shear._trainable`, which
    marks that whole subtree the identical way).

    Same mechanism as `shear._trainable`/`_trainable` above: freezing bulk AND
    shear matters for the same reason shear's docstring gives for freezing the
    bulk -- a free earlier layer will happily absorb batch noise and drown the
    small conditional signal this layer is supposed to carry.
    """
    spec = jax.tree.map(lambda _: False, flow)
    if ADAPTER_ONLY:   # 2026-11-09 diagnostic (--adapter-only): Sigma_X layer frozen, only the adapter trains
        assert _adapter_layer(flow) is not None, "--adapter-only needs --adapter"
        return eqx.tree_at(lambda f: _adapter_layer(f), spec, replace=jax.tree.map(eqx.is_inexact_array, _adapter_layer(flow)))
    layer_spec = eqx.tree_at(lambda l: l.net_K,
                             jax.tree.map(eqx.is_inexact_array, _sigmax_layer(flow)),
                             replace_fn=lambda n: jax.tree.map(lambda _: False, n))
    if _sigmax_layer(flow).vel is not None:   # the cancellation's shear snapshot is frozen (the shear stage is)
        layer_spec = eqx.tree_at(lambda l: l.vel, layer_spec, replace_fn=lambda n: jax.tree.map(lambda _: False, n))
    spec = eqx.tree_at(lambda f: _sigmax_layer(f), spec, replace=layer_spec)
    adapter = _adapter_layer(flow)
    if adapter is not None:
        spec = eqx.tree_at(lambda f: _adapter_layer(f), spec,
                           replace=jax.tree.map(eqx.is_inexact_array, adapter))
    return spec


def fit_K(flow, copies, steps=3000, batch=65536, lr=3e-3, seed=0, converge=False,
          check_every=2000):
    """Least-squares fit of the centroid layer's `net_K` to copies' exact
    centroid shear response: predicted d(A X)/dg and d2(A X)/dg2 at g = 0
    (`SigmaXBlockLayer._A`, from the copy's own chart moments) against
    `dxy_dg` (n, g, comp) and `d2xy_dg2` (n, [11,12,22], comp).  Each block's
    MSE is normalised by its own variance.  Only `net_K` moves."""
    layer, chart = _sigmax_layer(flow), _chart(flow)
    z = jax.vmap(chart.transform)(jnp.asarray(copies["moments"], jnp.float32))
    X = jnp.asarray(copies["xy"], jnp.float32)
    d1 = jnp.asarray(copies["dxy_dg"], jnp.float32)
    d2 = jnp.asarray(copies["d2xy_dg2"], jnp.float32)
    draw = lambda k, n: jr.randint(k, (n,), 0, len(X))
    v1, v2 = jnp.var(d1), jnp.var(d2)
    iu = jnp.array([0, 0, 1]), jnp.array([0, 1, 1])

    def pred(net, zi, Xi):
        l = eqx.tree_at(lambda l: l.net_K, layer, net)
        f = lambda g: l._A(zi, g) @ Xi
        g0 = jnp.zeros(2)
        return jax.jacfwd(f)(g0).T, jax.hessian(f)(g0)[:, iu[0], iu[1]].T

    def loss(net, zb, Xb, d1b, d2b):
        p1, p2 = jax.vmap(pred, (None, 0, 0))(net, zb, Xb)
        return jnp.mean((p1 - d1b) ** 2) / v1 + jnp.mean((p2 - d2b) ** 2) / v2

    opt = optax.adam(lr if converge else optax.cosine_decay_schedule(lr, steps))

    @eqx.filter_jit
    def step(net, st, k, mult=1.0):
        i = draw(k, batch)
        l, gr = eqx.filter_value_and_grad(loss)(net, z[i], X[i], d1[i], d2[i])
        up, st = opt.update(gr, st, net)
        return eqx.apply_updates(net, jax.tree.map(lambda u: mult * u, up)), st, l

    net, key = layer.net_K, jr.key(seed)
    st = opt.init(eqx.filter(net, eqx.is_inexact_array))
    if converge:
        # Fixed evaluation draw (training samples the same rows at random;
        # 4M rows against a small net, so train/held-out makes no difference).
        ev = draw(jr.key(seed + 7), batch)

        @eqx.filter_jit
        def val_fn(net):
            p1, p2 = jax.vmap(pred, (None, 0, 0))(net, z[ev], X[ev])
            return (jnp.mean((p1 - d1[ev]) ** 2, axis=(1, 2)) / v1
                    + jnp.mean((p2 - d2[ev]) ** 2, axis=(1, 2)) / v2)

        def chunk_fn(carry, mult, n):
            net, st, key = carry
            for _ in range(n):
                key, k = jr.split(key)
                net, st, l = step(net, st, k, mult)
            return (net, st, key), l

        net, _ = train_loop.fit(
            chunk_fn, (net, st, key), lambda c: c[0], val_fn, chunk=500,
            check_every=check_every, warmup=500,
            report=lambda t, l: print(f"fit_K step {t:5d}  loss {float(l):.4f}", flush=True))
        return eqx.tree_at(lambda f: _sigmax_layer(f).net_K, flow, net)
    for t in range(steps):
        key, k = jr.split(key)
        net, st, l = step(net, st, k)
        if t % 500 == 0 or t == steps - 1:
            print(f"fit_K step {t:5d}  loss {float(l):.4f}", flush=True)
    return eqx.tree_at(lambda f: _sigmax_layer(f).net_K, flow, net)


def sigmax_dm_dsigma(layer, m, full_cond, chart):
    """`SigmaXBlockLayer`'s generative shift of `m` at this condition, in RAW
    moments -- the `SigmaXBlockLayer` analogue of `models.centroid.dm_dsigma`.

    `dm_dsigma` calls `CentroidMarginalize.marginalize` directly; this layer
    has no such method (only the `AbstractBijection` transform/inverse pair),
    and its condition is the full `[g1, g2, C00, C01, C11]` vector rather than
    a bare Sigma_X, so it needs its own version rather than reusing that one.
    `inverse_and_log_det` is the base -> data step in this chain (see
    `SigmaXBlockLayer`'s docstring: `transform_and_log_det` composes
    `_raw_transform`, which is the data -> base direction the chain runs
    top-down), i.e. the "marginalize" side -- the one `dm_dsigma` also uses.
    """
    z = chart.transform(m)
    z2 = layer.inverse_and_log_det(z, full_cond)[0]
    return chart.inverse(z2) - m


ORDER2_SUB = int(os.environ.get("BFD_ORDER2_SUB", 2048))   # rows per batch for `--adapter-order2`'s g_resp2 slots


def _sigmax_inverse_decoupled(layer, y, condition):
    """Same algebra as `SigmaXBlockLayer.inverse_and_log_det`, except `kappa`
    (net_size's output) is stop-gradiented before it multiplies into the
    ellipticity slots' r3/r4. `kappa` legitimately appears in both z1 (size)
    and z3/z4 (ellipticity) -- see `_raw_transform`/`inverse_and_log_det` --
    so any net_size fit error distorts what the z3/z4 loss term sees as
    net_dipquad (D/c) error, and vice versa. This isolates net_dipquad's own
    gradient from net_size's, for the leak-hunt in
    [[psfe-leak-not-a-training-density-gap]]. No log-det needed (training
    loss doesn't use it), so this skips the jacfwd `inverse_and_log_det` pays."""
    # Raw kernel: training targets are all at g = 0, where Sigma_eff == C.
    log_scale_n, e1, e2, e_mag_sq, e_mag_sq_n, T_n = layer._unpack(layer._raw_cx(condition))
    y0, y1, y2, y3, y4 = y
    y3_ell, y4_ell = y3, y4
    x0 = layer._solve_x0(y0, y3, y4, log_scale_n, e_mag_sq_n, T_n)
    g_s = layer._g_s_max * jax.nn.tanh(
        T_n * layer.net_size(jnp.array([_bound_coeff_input(x0), log_scale_n, e_mag_sq_n]))[0])
    kappa = jnp.exp(g_s)
    c1 = unwrap(layer._size_loc)
    x1 = (y1 - c1 * (kappa - 1.0)) / kappa
    kappa_sg = jax.lax.stop_gradient(kappa)
    x2 = y2 - layer._mc_shift(x0, log_scale_n, e_mag_sq_n, T_n)
    # ponytail: net_dipquad -> net_dip/net_quad split (see bijections.py);
    # this single-shot solve already used the isotropic-in-e_gal form (no
    # x3,x4 available yet), so e_gal invariants are 0 here same as before.
    d_in = jnp.array([_bound_coeff_input(x0), _bound_coeff_input(x1), log_scale_n, e_mag_sq_n,
                       _bound_coeff_input(x2)])
    q_in = jnp.array([_bound_coeff_input(x0), _bound_coeff_input(x1), log_scale_n, e_mag_sq_n,
                       0.0, 0.0, _bound_coeff_input(x2)])
    D_raw = layer.net_dip(d_in)[0]
    c_raw = layer.net_quad(q_in)[0]
    D = T_n * D_raw
    c = jax.nn.tanh(T_n**2 * c_raw)
    # own-e rescaling at the single-shot guess (x3, x4) ~ kappa y
    h = layer._h(x0, x1, x2, kappa_sg * y3_ell, kappa_sg * y4_ell, log_scale_n, e_mag_sq_n, T_n)
    r3 = kappa_sg * y3_ell / (1.0 + h) - D * e1
    r4 = kappa_sg * y4_ell / (1.0 + h) - D * e2
    det_e = 1.0 - c**2 * e_mag_sq
    x3 = ((1.0 - c * e1) * r3 - c * e2 * r4) / det_e
    x4 = (-c * e2 * r3 + (1.0 + c * e1) * r4) / det_e
    return jnp.stack([x0, x1, x2, x3, x4])


def mdd_dist(zb):
    """pairwise chart-z distances, zero diagonal; data only (no gradient)."""
    sq = jnp.sum(zb * zb, 1)
    A = jnp.sqrt(jnp.maximum(sq[:, None] + sq[None] - 2 * zb @ zb.T, 0.0))
    return jax.lax.stop_gradient(jnp.fill_diagonal(A, 0.0, inplace=False))


def mdd_points(r, A):
    """per point; the mean over points is MDD_U(r | z) + dbar |E r|^2_U (train_sigmax's resp_mdd).
    `A` = mdd_dist(z) of the same points."""
    B = r.shape[0]
    a = A.sum(1)
    at = a.sum()
    R = r.sum(0)
    rmr = R[None] - r                                   # sum over j != i
    # (U-centred A) @ r, row i, j != i
    atr = (A @ r - (a[:, None] * rmr + (a[:, None] * r).sum(0) - a[:, None] * r) / (B - 2)
           + at * rmr / ((B - 1) * (B - 2)))
    return -jnp.sum(r * atr, 1) / (B - 3) + at / (B * (B - 1)) * jnp.sum(r * rmr, 1) / (B - 1)


_TRIL5 = np.tril_indices(5)


class RespCov(eqx.Module):
    """TRAINING-ONLY head for `g_resp_gls`: Cholesky factor L(z, Sigma_X) of the conditional PRECISION of the g_resp
    residual (z-space d+ - d-, 5 slots) given the template's chart coordinates and the grid point's Sigma_X features --
    a smooth function, no binning.  The response term becomes the Gaussian likelihood of the label given (z, Sigma_X),
    so the adapter's response is fit by generalised least squares (the efficient estimator of the same conditional
    mean) instead of per-slot target-std normalisation (FINAL_VALIDATION_RESULTS 5.17: the shear stage's equal
    weighting was its seed scatter).  Starts at that normalisation (last layer zeroed): the loss at init is the old one
    plus a constant.  Not part of the saved flow."""
    net: CoeffNet
    d0: tuple = eqx.field(static=True)

    def __init__(self, key, scale):
        net = CoeffNet(key, 8, len(_TRIL5[0]), 64, 2, jax.nn.silu)
        self.net = eqx.tree_at(lambda n: (n.layers[-1].weight, n.layers[-1].bias), net,
                               (jnp.zeros_like(net.layers[-1].weight), jnp.zeros_like(net.layers[-1].bias)))
        self.d0 = tuple(float(x) for x in -np.log(np.asarray(scale, np.float64)))

    def __call__(self, z, sx):
        """(n, 5) chart z, (n, 3) Sigma_X features -> L (n, 5, 5) lower triangular, positive diagonal; sum log diag."""
        x = jax.vmap(self.net)(jnp.concatenate([z, sx], -1))
        L = jnp.zeros((z.shape[0], 5, 5)).at[:, _TRIL5[0], _TRIL5[1]].set(x)
        dg = jnp.exp(jnp.diagonal(L, axis1=1, axis2=2) + jnp.asarray(self.d0))
        return L.at[:, jnp.arange(5), jnp.arange(5)].set(dg), jnp.sum(jnp.log(dg), -1)


def fit_cov_head(head, z, sx, d, key, steps=4000, batch=8192, lr=3e-3, label=""):
    """Mean-free fit of a `RespCov` head to nearest-neighbour label differences d = y_i - y_nn(i) (n, 5), whose
    expected outer product is 2 Cov[y | z] plus the conditional mean's change between neighbours (Rice / Gasser
    difference estimator): the Gaussian likelihood of d / sqrt 2.  No model of the mean enters, so the covariance
    cannot absorb a mean misfit (the joint-fit pathology, FINAL_VALIDATION_RESULTS 5.17).  Last 10% held out."""
    n = len(d)
    nt = int(0.9 * n)
    z, sx, d = (jnp.asarray(a, jnp.float32) for a in (z, sx, d / np.sqrt(2.0)))
    params, static = eqx.partition(head, eqx.is_inexact_array)
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps))
    st = opt.init(params)

    def nll(p, ix):
        L, ld = eqx.combine(p, static)(z[ix], sx[ix])
        return jnp.sum(jnp.einsum("nji,nj->ni", L, d[ix]) ** 2, -1), ld

    @eqx.filter_jit
    def run(p, st, k):
        def one(c, kk):
            p, st = c
            ix = jr.randint(kk, (batch,), 0, nt)
            l, g = eqx.filter_value_and_grad(lambda pp: jnp.mean(nll(pp, ix)[0] - 2.0 * nll(pp, ix)[1]))(p)
            up, st = opt.update(g, st, p)
            return (eqx.apply_updates(p, up), st), l
        return jax.lax.scan(one, (p, st), jr.split(k, steps))
    (params, _), losses = run(params, st, key)
    q, _ = nll(params, jnp.arange(nt, n))
    print(f"  {label} covariance head: {n} neighbour pairs, held-out quadratic per slot {float(jnp.mean(q)) / 5:.3f} "
          f"(calibrated = 1), final loss {float(losses[-1]):.3f}", flush=True)
    return eqx.combine(params, static)


def train_sigmax(flow, m0, truth, sigma_x, key, steps=6000, batch=8192, lr=3e-3,
                 extra_scales=None, decouple_kappa=False, g0=(0.0, 0.0),
                 converge=False, check_every=5000, g_resp=None, g_resp_weight=1.0, resp_mdd=None,
                 ckpt=None, tail_steps=0, g_resp2_weight=0.0, mixed=False, g_resp_cv=None, g_resp_gls=False):
    """Fit `SigmaXBlockLayer`'s five (now six) coefficient nets by SUPERVISED
    regression against `imsims.copies`' own weighted copy mean, directly in
    the CHART's z-space -- not plain NLL, and not `relative_channels`'
    raw-moment ratios either (both tried first, both superseded; see below).

    `extra_scales`: optional list of `(sigma_x_i, truth_i)` or
    `(sigma_x_i, truth_i, g_i)` triples (same `m0`, a DIFFERENT Sigma_X --
    and now optionally a different `g`, see below -- and its own
    `weighted_copy_mean` target) to train across alongside the base
    `(sigma_x, truth, g0)`, one drawn uniformly per batch. Two-tuples default
    `g_i = g0`, so existing callers that never pass `g` keep training a
    g-independent layer exactly as before. Added because a layer trained at
    a single Sigma_X was measured to NOT generalise across the catalog's own
    documented valid `sigma_scale` margin ([1/1.4, 1.4], `main`'s
    `--sigma-scale` help text): the ellipticity-response ratio went 0.79
    (trained scale) -> 1.63 (0.8x) -> -0.09 (1.2x), i.e. the analytic `T_n`
    prefactor alone does not carry the nets across scales they never saw.
    Cheap to fix because `weighted_copy_mean` is exact and instant (~3s/
    scale) -- no new simulation, just a few more calls to it at different
    Sigma_X (and now `g`), done ONCE up front by the caller (`main`), not
    resampled per step.

    `g0`/each grid point's own `g_i`: passed to `weighted_copy_mean` as its
    `g` -- the target then reflects the eq.-36 detection weight L(X(g)|Sigma_X)
    at THAT g, not g=0 (see `weighted_copy_mean`'s own docstring for why this
    was missing and what it isolates). The training CONDITION vector passed
    to the layer is `[g_i, sigma_x_i]` accordingly -- previously always
    `[0, 0, sigma_x_i]`.

    First attempt was plain NLL of the frozen bulk+shear's `flow.log_prob` on
    lensed copy draws.  Measured result: NLL flat at ~80 nats for 6000 steps,
    `net_size`/`net_dipquad` near-inert, the ellipticity-response ratio -0.04
    against a target of ~1.  Root cause: the loss scored ABSOLUTE-moment
    log-density, so a rare bright galaxy in the population's own flux tail
    produced a gradient orders of magnitude larger than a typical galaxy's,
    and `optax.clip_by_global_norm` crushed everyone else's signal to match
    it, batch to batch, until the net accumulated signal averaged toward ~0.

    Second attempt regressed `relative_channels` (dMf/Mf, dMr/Mr, dMc/Mc,
    spin-2 projected on the galaxy's own e) against the raw-moment target
    shift.  That fixed the flux-outlier problem but reintroduced a SUBTLER
    one: the chart's `_inverse_transform` is MULTIPLICATIVE (`Mc = z2*Mr`,
    `M1 = z3*Mr`, `M2 = z4*Mr`, `Mr = z1*Mf`), so e.g.
    `dMc/Mc ~= (kappa-1) + mc_shift/z2` -- `net_size`'s `kappa` leaks into the
    "Mc" loss term even though `net_mc`'s own z-space correction is genuinely
    independent, coupling nets that should be free to move separately.

    Fix: skip the chart's raw-moment ratios entirely and compare the z-space
    shift the layer actually produces (`dz_pred = layer.inverse_and_log_det
    (z, cond)[0] - z`) against the chart applied to the catalog's own target
    (`dz_true = chart.transform(target) - chart.transform(m0)`), one MSE term
    per z-slot, each normalised by that slot's own std across the training
    population.  Each z-slot is already an appropriately-scaled, roughly-O(1)
    coordinate by the chart's own construction, so this needs no ratios and
    no `channels()` projection -- `relative_channels`/`check_sigmax` stay as
    reporting-only diagnostics in human-readable (raw-moment) units, but the
    training loss itself is in z-space.

    `g_resp = (H, m_plus, m_minus)` (2026-10-01): per-galaxy copy means of the
    LENSED galaxy at g1 = +/-H at the base `sigma_x` (`weighted_copy_mean(
    lens=True)`).  Adds `g_resp_weight` x an MSE on the WHOLE chain's
    shear response -- frozen shear layer at +/-H, then this layer at
    [+/-H, sigma_x] -- against chart(m_plus) - chart(m_minus), per z-slot,
    normalised by its own std.  Without it the layer's g-response is only the
    g=0 map carried along by its lensed input plus `net_K`, and that
    under-responds against the copies at faint flux (d e1/dg1 0.92 of the
    copies' at Mf 2-3k, cv4 s2, dev/centroid_g_split.py): the implicit part
    is 0.026 short, net_K's explicit part 0.005 over.

    `m_plus`/`m_minus` may instead be `(n_grid, n, 5)` arrays, aligned with
    `grid`'s own order (base first, then `extra_scales`) -- one lensed-copy-
    mean target per training Sigma_X rather than only the base one, so the
    response term supervises the whole multi-scale/anisotropic grid instead
    of leaving every OTHER grid point's g-response to net_K alone. `main`'s
    `--g-resp-grid` builds this; the plain 2-D form above is unchanged and
    numerically identical to before.

    `g_resp2_weight` (2026-10-26, needs the grid form of `g_resp`): also supervise the chain's SECOND order,
    z(+H) + z(-H) - 2 z(0) against chart(m_plus) + chart(m_minus) - 2 chart(m0 + truth_i), the same lensed copy
    means plus each grid point's own g = 0 copy mean.  Without it the O(g^2) of the spin-0 moments is free and
    moves with the first-order targets: -18% at Mf 2200-3000 after dropping --noise-g (FLOW_STRUCTURE_DERIVATION
    12.15).  Appended to the response residual as five more slots, normalised by their own std / sqrt(weight).

    `resp_mdd = (weight, w)` (2026-10-12, needs `g_resp`): adds `weight` x a
    CONDITIONAL-MEAN penalty on the same normalised response residual r_i
    the g_resp term squares per galaxy: the U-statistic martingale
    difference divergence MDD(w r | z) (Shao & Zhang 2014) plus dbar x the
    U-statistic |E[w r]|^2 (MDD is blind to a constant), both over the batch,
    distances in chart z.  Zero in expectation iff E[r | z] = 0 -- no bins,
    no bandwidth.  The per-galaxy MSE's optimum trades a coherent 1e-3
    response error against the per-template residual (template noise the
    moments cannot predict, rms ~ 2.2/SNR), so it leaves seed-dependent
    ~1e-3 coherent errors; this term sees only the coherent part.  `w` (per
    galaxy, mean 1) is an inverse residual-noise weight: any weight that is a
    function of the template leaves the target E[r|z] = 0 unchanged.

    `mixed` (2026-10-29): every galaxy in a batch draws its OWN grid point (uniform over the grid), instead of
    one grid point per step.  Same objective in expectation (the uniform mixture over the grid), without the
    between-grid-point gradient noise that walks the response along directions the loss barely constrains
    (seed-to-seed ~1e-3 coherent response errors, FINAL_VALIDATION_RESULTS.md 5.4-5.5).  The MDD distance then
    includes each galaxy's Sigma_X as (log scale, e1, e2), each standardised over the grid, so it tests
    E[r | z, Sigma_X] = 0 rather than letting errors at different Sigma_X cancel.

    `g_resp_cv = (m_plus_t, m_minus_t)` (2026-10-30, needs `g_resp`): raw (n, 5) moments of each TEMPLATE moved along
    the shear stage's own per-template target path, m0 +/- H (dm_dg + noise-G term) + H^2/2 d2m_dg2 at g1 = +/-H.  The
    response term then feeds the adapter -> centroid inverse with these instead of the frozen shear layer's lensed
    point.  ~99% of the label's scatter given z is the template's own dm_dg scatter (dev/label_noise.py: R_copy - D
    leaves 1.3% of the e1 label variance), which the shear stage has already averaged; this control variate removes it
    from the residual, so the adapter regresses only the convolution's own response.  Optimum: unchanged up to the
    shear stage's misfit to its own target (no longer compensated here).

    `g_resp_gls` (2026-10-31, needs `g_resp`, not `g_resp2_weight`): BOTH regression terms -- the g = 0 dz map and
    the g_resp response -- as Gaussian likelihoods of their labels with learned conditional covariances (one `RespCov`
    each, training-only), |L^T r|^2 - log det(L L^T) per galaxy, instead of per-slot-std MSEs: generalised least
    squares for the same conditional means, i.e. a joint maximum likelihood of both labels.  Both, not one: with the
    response term alone as a likelihood its weight rose ~100x (calibrated quadratic ~5 per galaxy vs the old normalised
    0.03) and the shared layer gave up the g = 0 map (ellipticity response 0.889, local bdg2w G4resp).  The heads are
    NOT fitted jointly with the mean (that absorbed the mean misfit: g = 0 spin-0 shifts 10% low, G4joint): they are
    fitted BEFORE training to nearest-neighbour label differences in z (`fit_cov_head`, mean-free) and frozen.  Labels:
    the dz targets, and the response target minus the template's own control-variate displacement (cv+ - cv-), the
    part the CV regression cannot predict; 16 grid points (base + 15 drawn), 60k templates each.  Needs `g_resp_cv`.
    """
    grid = [(sigma_x, truth, g0)] + [
        e if len(e) == 3 else (e[0], e[1], g0) for e in (extra_scales or [])
    ]
    chart = _chart(flow)
    tf = lambda a: np.asarray(jax.vmap(chart.transform)(jnp.asarray(a, dtype=jnp.float32)))
    z = tf(m0)
    # Filled in place and sent to the device once: a list + stack held 2x the
    # (K, N, 5) grid on host and GPU, ~4 GB each at 400 anisotropic points.
    dz_true_grid = np.empty((len(grid),) + z.shape, np.float32)
    for i, (_, t, _) in enumerate(grid):
        dz_true_grid[i] = tf(m0 + t) - z
    # One shared normalisation (mean over scales), so a step at any grid
    # scale is on the same loss footing as the base-scale run this was
    # tuned against.
    scales = np.mean([np.std(dz, axis=0) for dz in dz_true_grid], axis=0)
    print("targets (z-space dz): " +
          "  ".join(f"z{i} rms {scales[i]:.3e}" for i in range(5)) +
          (f"  ({len(grid)} (Sigma_X, g) scales)" if len(grid) > 1 else ""))

    zj = jnp.asarray(z, dtype=jnp.float32)
    dz_true_j = jnp.asarray(dz_true_grid)
    del dz_true_grid
    scales_j = jnp.asarray(scales, dtype=jnp.float32)
    cond_grid_j = jnp.stack([jnp.concatenate([jnp.asarray(gi, dtype=jnp.float32),
                                              jnp.asarray(sx, dtype=jnp.float32)])
                             for sx, _, gi in grid])
    # `_resp_cond(sx, h)` builds the [+h, -h, 0] x [g=(s,0), sigma_x=sx]
    # condition triple `resp_resid` needs -- factored out so the grid case
    # below can build one per grid point's OWN sigma_x instead of closing
    # over a single fixed one.
    # (5,) -> (7,) conditions, or per galaxy (n, 5) -> (n, 7) with `mixed`.
    _resp_cond = lambda sx_vec, h: [
        jnp.concatenate([jnp.broadcast_to(jnp.array([s_, 0.0], jnp.float32), sx_vec.shape[:-1] + (2,)), sx_vec], -1)
        for s_ in (h, -h, 0.0)]
    # Sigma_X features for the mixed-batch MDD distance: (log scale, e1, e2), standardised over the grid.
    _sx = np.asarray([np.asarray(sx, np.float64) for sx, _, _ in grid])
    _tr = _sx[:, 0] + _sx[:, 2]
    sx_feat = np.stack([0.5 * np.log(_sx[:, 0] * _sx[:, 2] - _sx[:, 1] ** 2),
                        (_sx[:, 0] - _sx[:, 2]) / _tr, 2 * _sx[:, 1] / _tr], 1)
    sx_feat = jnp.asarray((sx_feat - sx_feat.mean(0)) / np.maximum(sx_feat.std(0), 1e-12), jnp.float32)

    grid_resp = False
    dr_true = None
    dr_host = None
    if g_resp is not None:
        H, mp_, mm_ = g_resp
        mp_np = np.asarray(mp_)
        grid_resp = mp_np.ndim == 3
        if grid_resp:
            mm_np = np.asarray(mm_)
            assert mp_np.shape[0] == len(grid), (
                f"g_resp grid has {mp_np.shape[0]} points, expected {len(grid)} "
                "(base + extra_scales, same order)")
            dr_np = np.empty(mp_np.shape[:2] + (10 if g_resp2_weight else 5,), np.float32)
            assert not RESP_AT_FLOW or g_resp2_weight, "--resp-at-flow stores (m+ - mc, m- - mc): needs --g-resp2-weight"
            dr_std = []
            for i in range(len(grid)):
                zp_i, zm_i = tf(mp_np[i]), tf(mm_np[i])
                dr_np[i, :, :5] = zp_i - zm_i
                if g_resp2_weight:   # z(m0 + truth_i) = z + dz_true_j[i]: this grid point's g = 0 copy mean
                    assert not np.any(np.asarray(grid[i][2])), "g_resp2 needs every grid point at g = 0"
                    dr_np[i, :, 5:] = zp_i + zm_i - 2 * (z + np.asarray(dz_true_j[i]))
                dr_std.append(np.std(dr_np[i], axis=0))
                if RESP_AT_FLOW:   # moment-space displacements from this grid point's label copy mean; z-space per step
                    mc_i = m0 + np.asarray(grid[i][1])
                    dr_np[i, :, :5], dr_np[i, :, 5:] = mp_np[i] - mc_i, mm_np[i] - mc_i
            # Same convention as `scales` above: one shared normalisation,
            # averaged over grid points rather than computed from the pooled
            # (and therefore grid-point-conflated) stack.  On host: eager
            # per-point slicing on device copied the whole grid (GPU OOM at 403 points).
            dr_scale = np.mean(dr_std, axis=0)
            if g_resp2_weight:
                dr_scale[5:] /= np.sqrt(g_resp2_weight)
                print("g_resp2 targets (z-space d+ + d- - 2 d0): " +
                      "  ".join(f"z{i} rms {float(dr_scale[5 + i]) * np.sqrt(g_resp2_weight):.3e}" for i in range(5)) +
                      f"  (weight {g_resp2_weight})")
            dr_scale = jnp.asarray(dr_scale)
            # 2026-11-05: with --g-resp2-weight the (grid, n, 10) targets reach 5.4 GiB at 400 grid points -- past a
            # 16 GB GPU next to the training step.  Above 2 GiB (or BFD_HOST_RESP=1) they stay on the host and each
            # chunk gathers its own (n, batch, 10) slice (`run_chunk`'s `dr_b_host`); BFD_HOST_RESP=0 forces the device.
            hr = os.environ.get("BFD_HOST_RESP", "auto")
            dr_host = dr_np if (hr == "1" or (hr == "auto" and dr_np.nbytes > 2 ** 31)) else None
            dr_true = dr_np if dr_host is not None else jnp.asarray(dr_np)
            if dr_host is not None:
                print(f"g_resp targets kept on the host ({dr_np.nbytes / 2 ** 30:.2f} GiB), gathered per chunk", flush=True)
            del dr_np
            print("g_resp targets (z-space d+ - d-): " +
                  "  ".join(f"z{i} rms {float(dr_scale[i]):.3e}" for i in range(5)) +
                  f"  ({len(grid)} grid points)")
        else:
            assert not g_resp2_weight, "g_resp2_weight needs the grid form of g_resp (--g-resp-grid)"
            dr_true = jnp.asarray(tf(mp_) - tf(mm_), jnp.float32)
            dr_scale = jnp.std(dr_true, axis=0)
            c_pm = _resp_cond(jnp.asarray(sigma_x, jnp.float32), H)
            print("g_resp targets (z-space d+ - d-): " +
                  "  ".join(f"z{i} rms {float(dr_scale[i]):.3e}" for i in range(5)))

    def at_flow(model, z_f, delta):
        """--resp-at-flow: the label displacements delta = (m+ - mc, m- - mc) (moments) as z-space targets around the
        flow's own g = 0 copy mean z_f (stop-gradient) instead of the label's mc.  The label is a moment-space response;
        converting it at mc and comparing at z_f carried the copy-mean POSITION error into M+ (faint large galaxies,
        FINAL_VALIDATION_RESULTS.md "Analytic response cancellation")."""
        ch = _chart(model)
        m_f = jax.vmap(ch.inverse)(jax.lax.stop_gradient(z_f))
        t = jax.vmap(ch.transform)
        zp, zm, z0 = t(m_f + delta[:, :5]), t(m_f + delta[:, 5:]), t(m_f)
        return jnp.concatenate([zp - zm, zp + zm - 2 * z0], axis=-1)

    def resp_resid(layer, sh, inv, zb, dtrue, c_pm_, ypm=None, order2=None):
        """per galaxy (n, 5): the normalised response misfit per z-slot.
        `inv` is the GENERATIVE centroid step; with `--adapter` callers pass
        the composed `adapter.inverse -> layer.inverse` (see `_gen_inv`), not
        the bare centroid inverse `step`'s own dz-regression term uses.
        `ypm`: (y_plus, y_minus), the templates' own lensed points in z (`g_resp_cv`), replacing the shear layer's.
        `order2`: (sh, inv) of the chain with every leaf stop-gradiented except the adapter's `net2`, used for the
        symmetric (second-order) slots only, so the second-order labels cannot move the first order (`_order2_chain`)."""
        cs = [jnp.broadcast_to(c, (zb.shape[0], c.shape[-1])) for c in c_pm_]    # shared or per galaxy
        u = jax.vmap(sh.transform)(zb, cs[2])
        if ypm is None:
            zp = [jax.vmap(lambda uu, cc: inv(sh.inverse(uu, cc), cc))(u, c) for c in cs[:2]]
        else:
            zp = [jax.vmap(inv)(y, c) for y, c in zip(ypm, cs[:2])]
        d = zp[0] - zp[1]
        if g_resp2_weight:
            if order2 is not None:   # (sh2, inv2): the chain with only the adapter's net2 live (`--adapter-order2`)
                # on the first k rows only (a random subset: the batch rows are random draws), scaled by sqrt(n/k) so
                # the batch mean of the squared residual stays unbiased; 3 extra chain passes on k rows, not n
                sh2, inv2 = order2
                n_, k = zb.shape[0], min(zb.shape[0], ORDER2_SUB)
                cs2 = [c[:k] for c in cs]
                u2 = jax.vmap(sh2.transform)(zb[:k], cs2[2])
                zp2 = ([jax.vmap(lambda uu, cc: inv2(sh2.inverse(uu, cc), cc))(u2, c) for c in cs2[:2]] if ypm is None
                       else [jax.vmap(inv2)(y[:k], c) for y, c in zip(ypm, cs2[:2])])
                z02 = jax.vmap(lambda uu, cc: inv2(sh2.inverse(uu, cc), cc))(u2, cs2[2])
                r2 = (zp2[0] + zp2[1] - 2 * z02 - dtrue[:k, 5:]) / dr_scale[5:] * jnp.sqrt(n_ / k)
                r2 = jnp.zeros((n_, 5), r2.dtype).at[:k].set(r2)
                return jnp.concatenate([(d - dtrue[:, :5]) / dr_scale[:5], r2], axis=-1)
            z0 = jax.vmap(lambda uu, cc: inv(sh.inverse(uu, cc), cc))(u, cs[2])
            d = jnp.concatenate([d, zp[0] + zp[1] - 2 * z0], axis=-1)
        return (d - dtrue) / dr_scale

    assert resp_mdd is None or g_resp is not None, "resp_mdd needs g_resp"
    assert g_resp_cv is None or g_resp is not None, "g_resp_cv needs g_resp"
    cv_j = None if g_resp_cv is None else tuple(jnp.asarray(tf(y_), jnp.float32) for y_ in g_resp_cv)
    assert not mixed or g_resp is None or grid_resp, "mixed needs the grid form of g_resp (--g-resp-grid)"
    if resp_mdd is not None:
        mdd_weight, w_mdd = resp_mdd[0], jnp.asarray(resp_mdd[1], jnp.float32)


    def _gen_inv(inv, adapter):
        """`inv` (the bare `SigmaXBlockLayer` inverse) composed behind the
        adapter's own inverse: latent -> data order is shear^-1 (`resp_resid`'s
        own `sh.inverse`) -> adapter^-1 -> centroid^-1, since that is the
        order the GENERATIVE chain actually applies them in (`bulk.build_flow
        (..., adapter=True)`'s chain is `[..., SigmaXBlockLayer, Centroid
        ShearAdapter, ShearResponse, ...]` data -> base, so base -> data runs
        shear, then adapter, then centroid). `adapter is None` (no
        `--adapter`) reproduces the old bare `inv` exactly."""
        if adapter is None:
            return inv
        return lambda zz, cc: inv(adapter.inverse_and_log_det(zz, cc)[0], cc)

    def _order2_chain(model, decouple):
        """(shear layer, generative centroid step) of `model` with EVERY leaf stop-gradiented except the adapter's
        second-order net (`--adapter-order2`): the g_resp2 slots then train only `net2`, the same decoupling as
        `--shear-split` (2026-11-05, RESULTS 5.21: through a first-order-only adapter the second-order labels forced a
        coherent first-order misfit, 5.16).  None without g_resp2 or without `net2` (old behaviour)."""
        ad = _adapter_layer(model)
        if not g_resp2_weight or ad is None or getattr(ad, "net2", None) is None:
            return None
        sg = jax.tree.map(lambda v: jax.lax.stop_gradient(v) if eqx.is_array(v) else v, model)
        sg = eqx.tree_at(lambda m: _adapter_layer(m).net2, sg, ad.net2)
        lay = _sigmax_layer(sg)
        inv0 = ((lambda zz, cc: _sigmax_inverse_decoupled(lay, zz, cc)) if decouple
                else (lambda zz, cc: lay.inverse_and_log_det(zz, cc)[0]))
        return _shear_layer(sg), _gen_inv(inv0, _adapter_layer(sg))

    # Fixed budget: the same 2000-step linear warmup as train_loop.fit, then cosine to zero.
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adam(lr if converge else optax.warmup_cosine_decay_schedule(
                          0.0, lr, min(2000, steps // 10), steps, end_value=0.0)))
    heads = None
    if g_resp_gls:
        assert not RESP_AT_FLOW, "--resp-at-flow is not wired into the GLS heads"
        assert g_resp is not None and grid_resp and not g_resp2_weight and g_resp_cv is not None, \
            "g_resp_gls needs the grid form of g_resp, g_resp_cv, and no g_resp2_weight"
        from scipy.spatial import cKDTree
        rng_h = np.random.default_rng(int(jr.randint(jr.fold_in(key, 75), (), 0, 2 ** 30)))
        sub = np.sort(rng_h.choice(len(z), min(60000, len(z)), replace=False))
        _, nn = cKDTree(z).query(z[sub], k=3)                     # self, first and second neighbour in chart z
        gsel = np.concatenate([[0], rng_h.choice(np.arange(1, len(grid)), min(15, len(grid) - 1), replace=False)])
        cvd = cv_j[0] - cv_j[1]                                       # the template's own CV displacement in z
        pairs = {"dz": [], "resp": []}
        for g_ in gsel:
            ydz, yr = dz_true_j[g_], dr_true[g_] - cvd
            for nm, y in (("dz", ydz), ("resp", yr)):
                yn = np.asarray(y)
                pairs[nm].append((yn[sub] - yn[nn[:, 1]], yn[sub] - yn[nn[:, 2]],
                                  np.broadcast_to(np.asarray(sx_feat[g_]), (len(sub), 3))))
        heads = []
        for i, (nm, sc_) in enumerate((("dz", scales), ("resp", np.asarray(dr_scale)))):
            d1, d2, sxs = (np.concatenate([p_[j] for p_ in pairs[nm]]) for j in range(3))
            zz = np.tile(z[sub], (len(gsel), 1))
            print(f"  {nm} labels: neighbour-difference rms per slot, 1st / 2nd neighbour: " + "  ".join(
                f"{np.sqrt(np.mean(d1[:, k] ** 2)):.3e}/{np.sqrt(np.mean(d2[:, k] ** 2)):.3e}" for k in range(5)), flush=True)
            hd = fit_cov_head(RespCov(jr.fold_in(key, 76 + i), sc_), zz, sxs, d1, jr.fold_in(key, 80 + i), label=nm)
            L, _ = hd(jnp.asarray(zz[-20000:], jnp.float32), jnp.asarray(sxs[-20000:], jnp.float32))
            q2 = jnp.sum(jnp.einsum("nji,nj->ni", L, jnp.asarray(d2[-20000:] / np.sqrt(2.0), jnp.float32)) ** 2, -1)
            print(f"  {nm} head on 2nd-neighbour pairs: quadratic per slot {float(jnp.mean(q2)) / 5:.3f} "
                  f"(~ the 1st-neighbour value if the mean's change between neighbours is negligible)", flush=True)
            heads.append(hd)
        heads = tuple(heads)
        del pairs
    params, static = eqx.partition((flow, heads), (_sigmax_trainable(flow), False))   # heads frozen
    opt = train_loop.guard(_order2_split_opt(opt, params))
    state = opt.init(params)
    n_grid = len(grid)

    def gls(hd, r, zb, sx, logdet=True):
        """per galaxy: |L^T r|^2 - 2 sum log diag L for an un-normalised (n, 5) residual r."""
        L, ld = hd(zb, jnp.broadcast_to(sx, (zb.shape[0], 3)))
        q = jnp.sum(jnp.einsum("nji,nj->ni", L, r) ** 2, -1)
        return q - 2.0 * ld if logdet else q
    # EMA of the trained params, not just the raw final step. Each step's
    # gradient comes from ONE randomly-drawn scale out of `n_grid` (see the
    # loop below), so the raw params at any single step reflect whatever
    # that step's scale happened to need most recently, not a converged
    # optimum across all of them -- exactly why check_sigmax's response
    # ratio bounced around a wide range (0.76-0.82) run to run/step to step.
    # Averaging over the tail of training (decay tuned so the window is a
    # sizeable fraction of `steps`, so every scale gets visited many times
    # within it) is the standard fix for exactly this kind of per-step
    # snapshot noise. Zero-initialized nets make the early-training EMA
    # bias negligible in practice (no bias correction needed) as long as
    # `steps` isn't tiny.
    # A fixed ~2000-step window in both modes.  It was 1 - 5/steps without --converge, a 20k-step window at
    # 100k: averaging weights over that much of a nonlinear net's trajectory gave val 4.68 vs 4.53 (2026-10-13).
    ema_decay = 0.9995
    ema_params = params

    # `full_loss`/`per_galaxy_loss` below need `inv` evaluated at every (grid
    # scale, eval galaxy) pair, on a fixed eval subsample -- `n_full_eval` and
    # its slices are built here (rather than where they were previously used,
    # just above `per_galaxy_loss`) so they can join `data` below.
    n_full_eval = min(2000, len(m0))

    # MEMORY FIX: `zj`, `dz_true_j`, `dr_true`, `cond_grid_j` and the `*_eval`
    # slices below are multi-megabyte-to-gigabyte device arrays. `step` (via
    # `scan_body` -> `run_chunk`) and `per_galaxy_loss` are both wrapped in
    # `eqx.filter_jit`; reaching these as free variables from this closure
    # meant JAX traced them once and baked their CONCRETE values into the
    # compiled program as constants ("4.07GB of constants captured"), which
    # OOM'd the process (every one of those bytes is duplicated into the XLA
    # executable, not merely re-read). Passing them as one explicit `data`
    # pytree ARGUMENT instead makes them ordinary traced inputs, never baked
    # in, regardless of size. `chunk_fn`/`report`/the plain `while` loop below
    # that call `run_chunk`/`per_galaxy_loss` are NOT themselves jitted, so
    # their own closure over `data` (a stable python reference to this one
    # dict, built once) is harmless -- only a jitted function's closure bakes
    # concrete arrays in.
    data = dict(
        zj=zj, dz_true_j=dz_true_j, cond_grid_j=cond_grid_j, dr_true=(None if dr_host is not None else dr_true),
        zb_eval=zj[:n_full_eval], dz_true_eval=dz_true_j[:, :n_full_eval, :],
        dr_true_eval=(jnp.asarray(dr_true[:, :n_full_eval, :]) if grid_resp else None),
        w_mdd=(w_mdd if resp_mdd is not None else None), sx_feat=sx_feat, cv=cv_j,
    )
    _cv = lambda d, sl: None if d["cv"] is None else tuple(y_[sl] for y_ in d["cv"])

    def step(params, state, idx, g, dz_b, dr_b, data, mult):
        def loss_fn(p):
            model, heads_ = eqx.combine(p, static)
            layer = _sigmax_layer(model)
            zb = data["zj"][idx]
            sx_b = data["sx_feat"][g]                      # (n, 3) per galaxy with `mixed`, else (3,)
            cond = data["cond_grid_j"][g] if mixed else jnp.tile(data["cond_grid_j"][g], (zb.shape[0], 1))
            inv = ((lambda zz, cc: _sigmax_inverse_decoupled(layer, zz, cc))
                   if decouple_kappa else
                   (lambda zz, cc: layer.inverse_and_log_det(zz, cc)[0]))
            # g = 0 here, so the response cancellation (`SigmaXBlockLayer.vel`) is exactly zero: skip its cost
            inv0 = inv if decouple_kappa else (lambda zz, cc: layer._inverse_x(zz, cc))
            z_pred = jax.vmap(inv0)(zb, cond)
            dz_pred = z_pred - zb
            terms = jnp.mean(((dz_pred - dz_b) / scales_j) ** 2, axis=0)
            loss = jnp.mean(gls(heads_[0], dz_pred - dz_b, zb, sx_b, logdet=False)) if heads_ is not None else jnp.sum(terms)
            if g_resp is not None:
                sh = _shear_layer(model)
                layer_r = _sg_tri(layer)   # --resp-sg-tri: no g_resp gradient into the spin0_tri nets
                inv_r = inv if layer_r is layer else (
                    (lambda zz, cc: _sigmax_inverse_decoupled(layer_r, zz, cc)) if decouple_kappa else
                    (lambda zz, cc: layer_r.inverse_and_log_det(zz, cc)[0]))
                inv_resp = _gen_inv(inv_r, _adapter_layer(model))
                if grid_resp:
                    # This step's drawn grid point `g` also picks which
                    # grid point's g_resp target/sigma_x apply -- over many
                    # steps every grid point gets covered in proportion to
                    # how often it's drawn, same as the dz-regression term.
                    c_pm_g = _resp_cond(data["cond_grid_j"][g, 2:], H)     # (n, 7) per galaxy with `mixed`
                else:
                    c_pm_g = c_pm
                rr = resp_resid(layer_r, sh, inv_resp, zb, at_flow(model, z_pred, dr_b) if RESP_AT_FLOW else dr_b,
                                c_pm_g, _cv(data, idx), order2=_order2_chain(model, decouple_kappa))
                if IMPLICIT_PEN and data["cv"] is not None:
                    # --implicit-pen: the Sigma_X layer ALONE (no adapter) moving the template's own lensed points
                    # should leave their difference unchanged -- the copy-mean shift does not respond to shear, so
                    # the whole centroid response falls to the adapter (FINAL_VALIDATION_RESULTS.md, option 2)
                    yp_, ym_ = _cv(data, idx)
                    cs_ = [jnp.broadcast_to(c, (zb.shape[0], c.shape[-1])) for c in c_pm_g]
                    imp = (jax.vmap(inv)(yp_, cs_[0]) - jax.vmap(inv)(ym_, cs_[1])) - (yp_ - ym_)
                    loss = loss + IMPLICIT_PEN * jnp.mean(jnp.sum((imp / dr_scale[:5]) ** 2, axis=1))
                loss = loss + g_resp_weight * jnp.mean(
                    gls(heads_[1], rr * dr_scale, zb, sx_b if grid_resp else data["sx_feat"][0], logdet=False) if heads_ is not None
                    else jnp.sum(rr ** 2, axis=1))
                if resp_mdd is not None:
                    loss = loss + mdd_weight * jnp.mean(
                        mdd_points(rr * data["w_mdd"][idx][:, None],
                                   mdd_dist(jnp.concatenate([zb, data["sx_feat"][g]], 1) if mixed else zb)))
            return loss, terms

        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = opt.update(grads, state, params)
        updates = jax.tree.map(lambda u: mult * u, updates)
        return eqx.apply_updates(params, updates), state, loss, aux

    # The per-step `loss` printed below is whichever ONE of `n_grid` scales
    # was randomly drawn that step -- different scales have different
    # intrinsic difficulty/magnitude, so that trajectory isn't even
    # measuring the same quantity step to step and looking "unstable" in it
    # doesn't mean the underlying fit is. `full_loss` below is the TRUE
    # convergence diagnostic: the EMA params' loss averaged over EVERY grid
    # scale on a fixed eval subsample, so it tracks the same quantity at
    # every checkpoint and should decrease (or plateau) monotonically if
    # training is genuinely converging, unlike the noisy per-step number.
    #
    # `per_galaxy_loss` needs `inv` (a jacfwd + Picard/bisection solve per
    # element, see `SigmaXBlockLayer.inverse_and_log_det`) evaluated at every
    # (grid scale, eval galaxy) pair. A single `vmap` over BOTH axes at once
    # compiles ONE XLA program that must hold `n_grid * n_full_eval`
    # in-flight instances of that whole per-element computation
    # simultaneously -- peak memory scales with `n_grid` (900 at
    # `--n-aniso 100`, 2700 at `--n-aniso 300`), which is what pinned the
    # card at 94% and OOM'd at the larger grid, NOT `step`'s `g` handling
    # (see above). `jax.lax.map(..., batch_size=_FULL_LOSS_CHUNK)` compiles
    # the grid axis as a sequential loop of `vmap`-batches of size
    # `_FULL_LOSS_CHUNK` instead of one `vmap` of size `n_grid`, capping
    # peak memory to (roughly) `_FULL_LOSS_CHUNK / n_grid` of the original
    # while producing the exact same per-scale sums (summed then divided by
    # the total count at the end, rather than `jnp.mean` over both axes at
    # once -- same value, associativity of the sum makes the chunking
    # invisible to the result).
    def _per_galaxy_loss(params, data):
        model, heads_ = eqx.combine(params, static)
        layer = _sigmax_layer(model)
        inv = ((lambda zz, cc: _sigmax_inverse_decoupled(layer, zz, cc))
               if decouple_kappa else
               (lambda zz, cc: layer.inverse_and_log_det(zz, cc)[0]))
        if g_resp is not None:
            sh = _shear_layer(model)
            inv_resp = _gen_inv(inv, _adapter_layer(model))

        if resp_mdd is not None:
            A_eval = mdd_dist(data["zb_eval"])
            w_eval = data["w_mdd"][:n_full_eval]

        def per_scale(args):
            if grid_resp:
                cond_i, dz_true_i, dr_true_i, sx_i = args
            else:
                cond_i, dz_true_i, sx_i = args
            z_pred_i = jax.vmap(inv, in_axes=(0, None))(data["zb_eval"], cond_i)
            dz_pred_i = z_pred_i - data["zb_eval"]
            sums_i = (gls(heads_[0], dz_pred_i - dz_true_i, data["zb_eval"], sx_i, logdet=False) if heads_ is not None
                      else jnp.sum(((dz_pred_i - dz_true_i) / scales_j) ** 2, axis=1))
            if grid_resp:
                # Folded into the SAME grid-chunked `lax.map` as the dz term
                # (rather than a second one) -- this grid point's own g_resp
                # target/sigma_x, so the eventual mean over `n_grid` below
                # also averages the response term over every grid point, not
                # just the base one.
                c_pm_i = _resp_cond(cond_i[2:], H)
                if RESP_AT_FLOW:
                    dr_true_i = at_flow(model, z_pred_i, dr_true_i)
                rr = resp_resid(layer, sh, inv_resp, data["zb_eval"], dr_true_i, c_pm_i, _cv(data, slice(n_full_eval)))
                sums_i = sums_i + g_resp_weight * (gls(heads_[1], rr * dr_scale, data["zb_eval"], sx_i, logdet=False)
                                                   if heads_ is not None else jnp.sum(rr ** 2, axis=1))
                if resp_mdd is not None:
                    sums_i = sums_i + mdd_weight * mdd_points(rr * w_eval[:, None], A_eval)
            return sums_i

        # (n_grid, n_eval) -> per galaxy, averaged over the grid; its mean is
        # the old all-scale full loss exactly (`train_loop.fit` needs per point).
        map_args = ((data["cond_grid_j"], data["dz_true_eval"], data["dr_true_eval"], data["sx_feat"])
                    if grid_resp else (data["cond_grid_j"], data["dz_true_eval"], data["sx_feat"]))
        sums = jax.lax.map(per_scale, map_args,
                            batch_size=min(_FULL_LOSS_CHUNK, n_grid))
        out = jnp.mean(sums, axis=0)
        if g_resp is not None and not grid_resp:
            rr = resp_resid(layer, sh, inv_resp, data["zb_eval"], data["dr_true"][:n_full_eval], c_pm,
                            _cv(data, slice(n_full_eval)))
            out = out + g_resp_weight * (gls(heads_[1], rr * dr_scale, data["zb_eval"], data["sx_feat"][0], logdet=False)
                                         if heads_ is not None else jnp.sum(rr ** 2, axis=1))
            if resp_mdd is not None:
                out = out + mdd_weight * mdd_points(rr * w_eval[:, None], A_eval)
        return out

    _per_galaxy_loss_jit = eqx.filter_jit(_per_galaxy_loss)
    # Plain python closure over `data` (not itself jitted) -- see the MEMORY
    # FIX comment above -- keeping `per_galaxy_loss(p)`'s one-argument call
    # signature exactly what `train_loop.fit`'s `val_fn` expects.
    per_galaxy_loss = lambda p: _per_galaxy_loss_jit(p, data)
    full_loss = lambda p: jnp.mean(per_galaxy_loss(p))

    def mdd_report(p, tag, n=8192, n_perm=16):
        """base grid point, first `n` training galaxies: per-galaxy response term vs the
        weighted conditional-mean term, with a permutation z (r shuffled against z)."""
        if g_resp is None:
            return
        model = eqx.combine(p, static)[0]
        layer = _sigmax_layer(model)
        inv = lambda zz, cc: layer.inverse_and_log_det(zz, cc)[0]
        c0 = _resp_cond(data["cond_grid_j"][0, 2:], H) if grid_resp else c_pm
        drt = dr_host if dr_host is not None else data["dr_true"]
        dr0 = jnp.asarray(drt[0, :n] if grid_resp else drt[:n])
        if RESP_AT_FLOW:
            c00 = jnp.broadcast_to(data["cond_grid_j"][0], (n, data["cond_grid_j"].shape[-1]))
            dr0 = at_flow(model, eqx.filter_jit(jax.vmap(inv))(data["zj"][:n], c00), dr0)
        rr = eqx.filter_jit(resp_resid)(layer, _shear_layer(model), _gen_inv(inv, _adapter_layer(model)),
                                        data["zj"][:n], dr0, c0, _cv(data, slice(n)))
        w = data["w_mdd"][:n, None] if resp_mdd is not None else jnp.ones((n, 1))
        A = mdd_dist(data["zj"][:n])
        f = jax.jit(lambda r, A_: jnp.mean(mdd_points(r, A_)))     # A as an argument, not a baked-in constant
        m = float(f(rr * w, A))
        perm = np.array([float(f((rr * w)[np.random.default_rng(k).permutation(n)], A)) for k in range(n_perm)])
        print(f"resp MDD [{tag}]: per-galaxy term {float(jnp.mean(jnp.sum(rr ** 2, 1))):.4e}  "
              f"weighted MDD+mean {m:+.4e}  perm {perm.mean():+.2e} +/- {perm.std():.2e}  "
              f"z {(m - perm.mean()) / perm.std():+.1f}", flush=True)

    # The plain-Python `for i in range(steps)` loop this replaced dispatched
    # ONE tiny jitted `step` call per iteration, with numpy-RNG draws and a
    # host-side EMA `tree_map` interleaved in between -- each of those is a
    # host round-trip the GPU sits idle across, which is exactly the
    # "periodically spikey, not sustained" utilisation the profiling for this
    # change showed (bursts at each `step` dispatch, idle the rest of the
    # time). Folding `SCAN_CHUNK` steps into one `jax.lax.scan`, wrapped in a
    # single `eqx.filter_jit`, means the host only round-trips once per
    # chunk -- `SCAN_CHUNK` back-to-back GPU kernels get queued from ONE
    # dispatch. `SCAN_CHUNK = REPORT` keeps the printed reporting cadence
    # essentially unchanged (one print per chunk, same as the old one print
    # per `REPORT` steps) while bounding the chunk's `idx`/`g` draw arrays to
    # a few tens of MB regardless of `steps`.
    #
    # The `idx`/`g` draws move from numpy's `rng.integers` to `jax.random.
    # randint` here -- scan's per-step inputs must already be on-device
    # arrays, so drawing them host-side in numpy would reintroduce the same
    # host round-trip this is meant to remove. Both draw the same
    # DISTRIBUTIONS (uniform galaxy index, uniform grid scale), so training
    # is statistically equivalent, but the realised draw SEQUENCE is not the
    # same as the old numpy-RNG version's (different RNG source/stream) --
    # unlike this session's earlier chunking fixes, this one is NOT bit/value
    # identical to the pre-change code for a given `key`.
    def scan_body(carry, xs, data, mult=1.0):
        params, state, ema_params = carry
        idx, g, dz_b, dr_b = xs
        params, state, loss, aux = step(params, state, idx, g, dz_b, dr_b, data, mult)
        ema_params = jax.tree_util.tree_map(
            lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, ema_params, params)
        return (params, state, ema_params), (loss, aux)

    @eqx.filter_jit
    def run_chunk(params, state, ema_params, idx_chunk, g_chunk, data, mult=1.0, dr_b_host=None):
        # Gather the chunk's targets BEFORE the scan: closed over inside it, XLA
        # copied the (K, N, 5) grids into the loop (GPU OOM at 403 points).
        gi = g_chunk if mixed else g_chunk[:, None]        # (n, batch) per galaxy, or (n,) per step
        dz_b = data["dz_true_j"][gi, idx_chunk]
        dr = data["dr_true"]
        dr_b = dr_b_host if dr_b_host is not None else (
            None if dr is None else (dr[gi, idx_chunk] if grid_resp else dr[idx_chunk]))
        small = {k: v for k, v in data.items() if k not in ("dz_true_j", "dr_true")}
        return jax.lax.scan(lambda c, x: scan_body(c, x, small, mult),
                             (params, state, ema_params), (idx_chunk, g_chunk, dz_b, dr_b))

    def host_dr(idx_chunk, g_chunk):
        """this chunk's response targets gathered on the host (`dr_host`), or None (targets on the device)"""
        if dr_host is None:
            return None
        ii, gg = np.asarray(idx_chunk), np.asarray(g_chunk)
        return jnp.asarray(dr_host[gg if mixed else gg[:, None], ii] if grid_resp else dr_host[ii])

    if converge:
        def chunk_fn(carry, mult, n):
            params, state, ema_params, rng_key = carry
            rng_key, k_idx, k_g = jr.split(rng_key, 3)
            idx_chunk = jr.randint(k_idx, (n, batch), 0, len(m0))
            g_chunk = jr.randint(k_g, (n, batch) if mixed else (n,), 0, n_grid)
            (params, state, ema_params), (losses, auxs) = run_chunk(
                params, state, ema_params, idx_chunk, g_chunk, data, mult, host_dr(idx_chunk, g_chunk))
            return (params, state, ema_params, rng_key), (losses, auxs)

        def report(i, out):
            losses, auxs = out
            a = [float(x) for x in auxs[-1]]
            print(f"step {i:6d}  loss {float(losses[-1]):.5f}  " +
                  "  ".join(f"z{j} {a[j]:.5f}" for j in range(5)), flush=True)

        save = lambda p, name: eqx.tree_serialise_leaves(f"{ckpt}_{name}.eqx", eqx.combine(p, static)[0])
        mdd_report(params, "init")
        # Evaluated on the fixed `zb_eval` subsample of the TRAINING galaxies,
        # like the full loss always was: tiny nets on ~500k galaxies, so the
        # stop is an optimisation test, not an overfitting one.
        st = {}
        last, _ = train_loop.fit(chunk_fn, (params, state, ema_params, key),
                                 lambda c: c[2], per_galaxy_loss, chunk=REPORT,
                                 check_every=check_every, report=report, state_out=st,
                                 on_check=(lambda i, p: save(p, f"ck{i}")) if ckpt else None)
        mdd_report(last, "stop")
        if tail_steps:
            # Keep going past the stop at its final LR, with a uniform (Polyak) average of the raw
            # params from here on next to the EMA: does the fit still drift, and does the average settle?
            carry, mult, i0 = st["carry"], np.float32(st["lr"]), st["step"]
            avg, n_avg = jax.tree.map(jnp.zeros_like, carry[0]), 0
            for i in range(i0, i0 + tail_steps, REPORT):
                carry, out = chunk_fn(carry, mult, REPORT)
                avg, n_avg = jax.tree.map(lambda a_, p_: a_ + (p_ - a_) / (n_avg + 1), avg, carry[0]), n_avg + 1
                if (i + REPORT - i0) % check_every == 0:
                    report(i + REPORT - 1, out)
                    print(f"tail: step {i + REPORT}  val EMA {float(full_loss(carry[2])):.6f}  "
                          f"avg ({n_avg * REPORT} steps) {float(full_loss(avg)):.6f}", flush=True)
                    if ckpt:
                        save(carry[2], f"ck{i + REPORT}")
                        save(avg, f"avg{i + REPORT}")
            last = carry[2]          # the last params, tail included
        return eqx.combine(last, static)[0]

    mdd_report(params, "init")
    SCAN_CHUNK = min(REPORT, steps)
    rng_key = key
    i = 0
    while i < steps:
        n = min(SCAN_CHUNK, steps - i)
        rng_key, k_idx, k_g = jr.split(rng_key, 3)
        idx_chunk = jr.randint(k_idx, (n, batch), 0, len(m0))
        g_chunk = jr.randint(k_g, (n, batch) if mixed else (n,), 0, n_grid)
        (params, state, ema_params), (losses, auxs) = run_chunk(
            params, state, ema_params, idx_chunk, g_chunk, data, 1.0, host_dr(idx_chunk, g_chunk))
        i += n
        a = [float(x) for x in auxs[-1]]
        # the all-scale eval costs about as much as a few hundred steps: every check_every, not every chunk
        fl = f"{float(full_loss(ema_params)):.5f}" if i % check_every == 0 or i == steps else "-"
        print(f"step {i - 1:6d}  scale#{'mixed' if mixed else int(g_chunk[-1])}  loss {float(losses[-1]):.5f}  " +
              "  ".join(f"z{j} {a[j]:.5f}" for j in range(5)) +
              f"  |  EMA full-loss (all {n_grid} scales) {fl}", flush=True)
    mdd_report(ema_params, "final")
    return eqx.combine(ema_params, static)[0]


def check_sigmax(flow, copies, galaxies, sigma_x, n=4000, skip=0, cut=None):
    """`SigmaXBlockLayer` analogue of `check`: layer shift vs. catalog copy
    mean, both at g=0 -- the catalog's weighted copy means are unlensed.
    `cut`: check only the templates the layer was fit on (`--template-cut`)."""
    target, keep = weighted_copy_mean(copies, galaxies, sigma_x)
    m0 = galaxies["moments"][keep][skip:]
    target = target[skip:]
    if cut:
        sel = np.asarray(bulk.selected(m0, cut))
        m0, target = m0[sel], target[sel]
    m0, target = m0[:n], target[:n]
    layer, chart = _sigmax_layer(flow), _chart(flow)
    full_cond = jnp.tile(
        jnp.concatenate([jnp.zeros(2), jnp.asarray(sigma_x, dtype=jnp.float32)]),
        (len(m0), 1))
    pred = np.asarray(jax.vmap(sigmax_dm_dsigma, in_axes=(None, 0, 0, None))(
        layer, jnp.asarray(m0, dtype=jnp.float32), full_cond, chart))
    truth = target - m0

    scale = np.stack([m0[:, 0], m0[:, 1], m0[:, 1], m0[:, 1], m0[:, 4]], axis=1)
    print(f"  {'':4s} {'layer shift':>13s} {'catalog shift':>14s} {'resid':>10s}")
    for j, lab in enumerate(MOMENT_LABELS):
        p, t = pred[:, j] / scale[:, j], truth[:, j] / scale[:, j]
        print(f"  {lab:4s} {p.mean():+13.3e} {t.mean():+14.3e} "
              f"{np.sqrt(np.mean((p - t) ** 2)):10.3e}")

    def e(m):
        return (m[:, 2] + 1j * m[:, 3]) / m[:, 1]

    e0 = e(m0)
    resp = lambda mm: ((e(mm) * np.conj(e0)).real.sum()
                       / (e0 * np.conj(e0)).real.sum() - 1.0)
    rc, rl = resp(target), resp(m0 + pred)
    print(f"  ellipticity response  catalog {rc:+.4e}   layer {rl:+.4e}"
          f"   ratio {rl / rc:.4f}")


def net_saturation(flow, m0, sigma_x, n=20000):
    """Fraction of the tanh-bounded outputs (`g_s`, `s0`'s own-e correction)
    sitting near their bound, vs. a small/sane fraction of their range -- the
    task's own convergence check (2b).  Both bounds are `SigmaXBlockLayer`'s
    `g_s_max`/`s0_e_max`; if the layer saturates them the bound is too tight
    and is biasing the fit, not merely tracking a genuinely large response.

    `layer` operates on the CHART's z-coordinates (`x0,x1,x2,x3,x4` =
    `log10 Mf, Mr/Mf, Mc/Mr, M1/Mr, M2/Mr` -- see `SigmaXBlockLayer`'s
    docstring), not raw moments, so `m0` (raw) must go through `chart.
    transform` first -- this used to feed raw moments straight into
    `_ellipticity`/`_s0`, which was silently wrong on both counts (wrong
    coordinate space, and, before the slot fix, the wrong ellipticity
    indices too).
    """
    layer, chart = _sigmax_layer(flow), _chart(flow)
    m_raw = jnp.asarray(m0[:n], dtype=jnp.float32)
    full_cond = jnp.tile(
        jnp.concatenate([jnp.zeros(2), jnp.asarray(sigma_x, dtype=jnp.float32)]),
        (m_raw.shape[0], 1))

    def one(row, cond):
        log_scale_n, e1, e2, e_mag_sq, e_mag_sq_n, T_n = layer._unpack(layer._raw_cx(cond))
        x0, x1, x2, x3, x4 = chart.transform(row)
        y3, y4, kappa, _, _ = layer._ellipticity(
            x0, x1, x2, x3, x4, e1, e2, log_scale_n, e_mag_sq_n, T_n)
        s0 = layer._s0(x0, y3, y4, log_scale_n, e_mag_sq_n, T_n)
        s0_base = T_n * layer.net_flux(
            jnp.array([_bound_coeff_input(x0), log_scale_n, e_mag_sq_n]))[0]
        # These ARE the tanh outputs (g_s/g_s_max, (s0-s0_base)/s0_e_max), each
        # in [-1, 1] by construction -- "saturated" means sitting near +-1.
        return jnp.stack([jnp.log(kappa) / layer._g_s_max,
                          (s0 - s0_base) / layer._s0_e_max])

    out = np.asarray(jax.vmap(one)(m_raw, full_cond))
    for name, col in [("g_s (net_size)", out[:, 0]),
                      ("s0 own-e (net_flux_e)", out[:, 1])]:
        frac95 = float(np.mean(np.abs(col) > 0.95))
        print(f"  {name:24s} |tanh output| p50 {np.median(np.abs(col)):.3f}  "
              f"p99 {np.percentile(np.abs(col), 99):.3f}  "
              f"frac > 0.95 (saturated) {frac95:.3%}")


def _flux_sas(s):
    """Parse "mu,sig,a,b" for `--flux-sas`; see `models.bijections.sas`."""
    v = tuple(float(x) for x in s.split(","))
    if len(v) != 4:
        raise argparse.ArgumentTypeError("--flux-sas needs mu,sig,a,b")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "check", "train-sigmax", "check-sigmax"],
                   help="train/check fit CentroidMarginalize's k^4 bracket by "
                        "regression (see the module docstring); train-sigmax/"
                        "check-sigmax fit SigmaXBlockLayer's five coefficient "
                        "nets by a flux-relative regression instead (see "
                        "`train_sigmax`'s docstring).")
    p.add_argument("--copies", default="../bfd_cnf_imsims/data/copies_bulgedisc.fits")
    p.add_argument("--train-data", default=None,
                   help="the bulk/shear stages' training catalog; sets the chart and "
                        "shear-whitening constants (default: the copies' galaxies)")
    p.add_argument("--flow", default="flows/centroid.eqx")
    p.add_argument("--init", default="flows/shear.eqx",
                   help="shear checkpoint to warm-start bulk+shear from")
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--implicit-pen", type=float, default=0.0,
                   help="train-sigmax (2026-11-09): weight of a penalty on the Sigma_X layer's implicit shear response "
                        "(layer-only lensed-point difference minus the template's own), in g_resp units; needs --g-resp-cv")
    p.add_argument("--resp-at-flow", action="store_true",
                   help="train-sigmax (2026-11-09): convert the moment-space response labels to z around the flow's own "
                        "g = 0 copy mean (stop-gradient), not the label's; needs --g-resp-grid and --g-resp2-weight")
    p.add_argument("--resp-sg-tri", action="store_true",
                   help="train-sigmax (2026-11-09): stop the g_resp gradient into the spin0_tri nets (copy-mean term only)")
    p.add_argument("--adapter-only", action="store_true",
                   help="train-sigmax diagnostic (2026-11-09): freeze the Sigma_X layer, train only the adapter "
                        "(pair with --resume)")
    p.add_argument("--resume", default=None, metavar="CENTROID.eqx",
                   help="train-sigmax: start from a trained centroid chain (same flags) instead of "
                        "the --init graft; pair with a small --lr to anneal it")
    p.add_argument("--fit-K", action="store_true",
                   help="fit the centroid layer's shear-response net_K (fit_K) to the "
                        "copies' dxy_dg/d2xy_dg2 before training; net_K stays frozen after")
    p.add_argument("--noise-g", default=None, metavar="G.npz",
                   help="--g-resp-weight only: add G grad log p_t to the response target "
                        "(shear.noise_g_term) -- for noisy templates")
    p.add_argument("--copy-label-corr", default=None, metavar="CORR.npz",
                   help="--g-resp-weight only: subtract the copy labels' recentring template-noise term c_rec "
                        "(dev/copy_label_corr.py: lensed template ODD noise in the copy weights, per GALAXIES row, g1) "
                        "from the response target; use with --noise-g, which removes the moment part")
    p.add_argument("--g-resp-weight", type=float, default=1.0,
                   help="train-sigmax: weight of the whole-chain shear-response term "
                        "against the J-lensed copy means at g1 = +/-0.02 (0 = off)")
    p.add_argument("--g-resp-cv", default=None, metavar="G.npz|none",
                   help="--g-resp-weight only: feed the response term each template moved along the SHEAR stage's own "
                        "target path (--train-data dm_dg + the noise-G term from this G file, as shear.py --noise-g; "
                        "'none' if the shear stage had no --noise-g) instead of the frozen shear layer's lensed point: "
                        "a control variate for the template's own dm_dg scatter (train_sigmax's g_resp_cv)")
    p.add_argument("--g-resp-gls", action="store_true",
                   help="--g-resp-weight only, not --g-resp2-weight: the response term as the Gaussian likelihood of the "
                        "label with a learned smooth conditional covariance (RespCov, training-only) -- generalised least "
                        "squares for the same conditional mean (train_sigmax's g_resp_gls)")
    p.add_argument("--resp-mdd-weight", type=float, default=0.0,
                   help="train-sigmax, with --g-resp-weight: weight of the conditional-mean "
                        "(MDD) penalty on the response residual, see train_sigmax's resp_mdd; "
                        "per-galaxy weights 1/(2.18/SNR + 0.0048) from --train-data (0 = off)")
    p.add_argument("--g-resp2-weight", type=float, default=1.0,
                   help="with --g-resp-grid: also supervise the chain's second-order g response against the lensed "
                        "copy means (train_sigmax's g_resp2_weight docstring)")
    p.add_argument("--mixed-batch", action="store_true",
                   help="train-sigmax: each galaxy in a batch draws its own Sigma_X grid point (train_sigmax's `mixed`) "
                        "instead of one grid point per step")
    p.add_argument("--g-resp-grid", action=argparse.BooleanOptionalAction, default=True,
                   help="--g-resp-weight only: apply the g_resp term at EVERY "
                        "training Sigma_X grid point (base + --multi-scale/"
                        "--anisotropic extra_scales), not just the base "
                        "Sigma_X -- see train_sigmax's g_resp docstring")
    p.add_argument("--fit-K-steps", type=int, default=3000, help="fit_K Adam steps")
    p.add_argument("--converge", action="store_true",
                   help="train-sigmax (and fit_K): train until the evaluation loss stops "
                        "improving (train_loop.fit); --steps/--fit-K-steps are ignored")
    p.add_argument("--check-every", type=int, default=5000,
                   help="--converge: train-sigmax steps between evaluation checks")
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=None,
                   help="train-sigmax only; defaults to 3e-3 if unset.")
    p.add_argument("--sigma-scale", type=float, default=1.0,
                   help="rescale Sigma_X by this factor squared; the catalog "
                        "grid is valid over roughly [1/1.4, 1.4]")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-checks", action="store_true",
                   help="--converge: save the EMA params at every check as FLOW_ck<step>.eqx (and FLOW_avg<step>.eqx in the tail)")
    p.add_argument("--tail-steps", type=int, default=0,
                   help="--converge: keep training this many steps past the stop at the final LR, with a Polyak average")
    p.add_argument("--aniso-seed", type=int, default=None,
                   help="RNG seed of the --n-aniso Sigma_X cloud (default --seed + 2); fix it to train seeds on one cloud")
    p.add_argument("--flux-sas", type=_flux_sas, default=None,
                   help="fitted sinh-arcsinh warp of the flux axis as \"mu,sig,a,b\"; omit for the plain log10 this chart has always used. Gaussianises log10 Mf (skew 1.78 -> 0 on bulgedisc_v2). MUST match across bulk/shear/centroid/bias or the charts disagree.")
    p.add_argument("--template-cut", type=float, nargs=2, default=[1200.0, 1.5], metavar=("MF", "MRMF"),
                   help="train only on templates with measured Mf >= MF and Mr/Mf >= MRMF "
                        "(bulk.selected); MUST match bulk/shear's")
    p.add_argument("--holdout", type=float, default=0.0,
                   help="fraction of the galaxies to keep OUT of training and "
                        "report `check` on. The split is WITHIN one population "
                        "-- never across populations, which is the thing this "
                        "method must never do.")
    p.add_argument("--multi-scale", action=argparse.BooleanOptionalAction, default=True,
                   help="train-sigmax only: also train against Sigma_X * "
                        "(1/1.4)^2 and Sigma_X * 1.4^2 (the catalog's own "
                        "documented valid margin, see --sigma-scale's help), "
                        "not just the base --sigma-scale value. A layer "
                        "trained at one Sigma_X was measured to NOT "
                        "generalise across this margin on its own -- "
                        "ellipticity-response ratio 0.79 -> 1.63 -> -0.09 "
                        "at scale 1.0 -> 0.8 -> 1.2 -- so this is not "
                        "optional if the layer needs to see varying noise.")
    p.add_argument("--anisotropic", action=argparse.BooleanOptionalAction, default=True,
                   help="train-sigmax only: also train against ANISOTROPIC "
                        "Sigma_X points, same trace as --sigma-scale's base. "
                        "Default is ANISO_TRAIN_POINTS (3 hand-picked "
                        "|e|/angle pairs); pass --n-aniso to instead draw "
                        "that many random (|e|, theta) points up to "
                        "--aniso-max, one weighted_copy_mean call each, "
                        "for denser coverage than the fixed grid. Training "
                        "so far has always been at e1=e2=0 exactly, so the "
                        "layer never saw Sigma_X's own anisotropy; see "
                        "SigmaXBlockLayer's net_flux/net_flux_e docstring "
                        "and train_sigmax's `extra_scales` mechanism, which "
                        "this generalises the identical way --multi-scale "
                        "does for pure noise-level changes.")
    p.add_argument("--n-aniso", type=int, default=400,
                   help="--anisotropic only: draw this many random "
                        "(|e|, theta) Sigma_X points instead of using the "
                        "fixed ANISO_TRAIN_POINTS grid. 0 (default) keeps "
                        "the fixed grid.")
    p.add_argument("--aniso-max", type=float, default=0.10,
                   help="--n-aniso only: max |e| to sample, uniform in "
                        "[0, this] x theta uniform in [0, pi).")
    p.add_argument("--scale-margin", type=float, default=1.5,
                   help="--multi-scale and --anisotropic --n-aniso only: the "
                        "noise-scale margin to train across, i.e. Sigma_X * "
                        "(1/this)^2 through Sigma_X * this^2. Default 1.4 "
                        "matches the catalog's originally documented valid "
                        "margin (see --sigma-scale's help) and reproduces prior "
                        "behavior exactly. Pass a larger value to cover a wider "
                        "noise range at retrain time.")
    p.add_argument("--extra-copies", default=None,
                   help="train-sigmax only: path to a SEPARATE copies+galaxies "
                        "FITS file (same format as --copies) representing a "
                        "genuinely different noise depth of the SAME underlying "
                        "galaxy population, row-aligned with --copies' own "
                        "galaxies (verified by an assertion on galaxies[\"moments\"]"
                        "). Added as one more extra_scales training point at "
                        "its own native Sigma_X, rather than reweighting the "
                        "--copies pool via --scale-margin -- use this when the "
                        "target depth is far enough from --copies' own depth "
                        "that --scale-margin would need an infeasibly large "
                        "copies rebuild instead (grid size scales as "
                        "sigma_range^4).")
    p.add_argument("--decouple-kappa", action="store_true",
                   help="train-sigmax only: stop-gradient net_size's kappa "
                        "before it multiplies into net_dipquad's r3/r4, so "
                        "net_size fit error can't masquerade as net_dipquad "
                        "(D/c) error in the z3/z4 loss term. Experiment for "
                        "the PSF-anisotropy c-leak, see "
                        "[[psfe-leak-not-a-training-density-gap]].")
    p.add_argument("--adapter", action=argparse.BooleanOptionalAction, default=True,
                   help="train-sigmax (and check-sigmax/train/check) only: "
                        "build/load the flow with `bulk.build_flow(adapter="
                        "True)` -- SigmaXBlockLayer becomes g_blind and a "
                        "cheap CentroidShearAdapter carries its shear "
                        "response instead (see models/bijections.py). "
                        "Incompatible with --fit-K (net_K is unused on a "
                        "g_blind layer).")
    bulk.add_net_args(p)
    a = p.parse_args()
    # 2026-11-06: the settled recipe is the default (FINAL_VALIDATION_RESULTS.md 5.21); "--template-cut 0 0" turns the cut off.
    a.template_cut = a.template_cut if a.template_cut and any(a.template_cut) else None
    if a.mode == "train-sigmax" and a.g_resp_cv is None:
        p.error("--g-resp-cv G.npz is required to train (the g_resp control variate); 'none' for noiseless templates")
    if a.mode == "train-sigmax" and a.net_adapter_order2 is None and "adapter_order2" not in bulk.net_kw(a.init):
        a.net_adapter_order2 = 1   # settled: the adapter's decoupled second-order net (--adapter-order2 0: first order only)
    if a.fit_K and a.adapter:
        p.error("--fit-K is incompatible with --adapter: net_K is unused "
                "when SigmaXBlockLayer is g_blind.")
    sigmax = a.mode.endswith("-sigmax")

    copies, galaxies = load_copies(a.copies)
    sigma_x = galaxies["cov_odd"][0] * a.sigma_scale**2
    # Held-out template split, WITHIN the population -- never across
    # populations, which is the one thing this method must never do.
    n_train = int(round((1.0 - a.holdout) * len(galaxies)))
    print(f"{len(galaxies)} galaxies, {len(copies)} copies, "
          f"Sigma_X = {np.round(sigma_x, 1)}")

    # Standardise the bulk against the population the frozen bulk/shear were
    # trained on: --train-data if given, else the copies' unmarginalised galaxy
    # moments (the same sample when templates are ~noiseless).  With noisy
    # (DES-depth) templates they differ, and re-syncing the shear layer's
    # whitening to the clean galaxies broke its spin-2 response (dM1/dg 6.6% ->
    # 16%, d2M1/dg2 44% -> 96%; 2026-10-05) -- bias.py syncs to TRAIN_DATA too.
    m_train = (shear.load(a.train_data)[0] if a.train_data
               else np.asarray(galaxies["moments"], dtype=np.float64))
    net = bulk.merged_net_kw(a, a.init if a.mode in ("train", "train-sigmax") else a.flow)
    flow = bulk.build_flow(jr.key(a.seed), m_train, shear=True, centroid=True,
                           flux_sas=a.flux_sas, adapter=a.adapter, **net)

    if a.mode in ("train", "train-sigmax"):
        if a.init:
            prior = eqx.tree_deserialise_leaves(
                a.init, bulk.build_flow(jr.key(a.seed), m_train, shear=True,
                                        flux_sas=a.flux_sas, **bulk.net_kw(a.init)))
            pb = prior.bijection.bijection.bijections
            # prior is [raw2standard, shear, *bulk]; this chain inserts the
            # centroid layer (and, with --adapter, CentroidShearAdapter right
            # after it) between the chart and the shear layer, so the shear
            # layer sits at `shear_idx` = 2 (no adapter) or 3 (adapter) rather
            # than a fixed index -- located BY TYPE so this graft is the same
            # either way.  Graft the chart and the bulk wholesale, and the
            # shear layer's PARAMETERS rather than the layer itself -- the
            # prior's copy carries cond_shape (2,) and this chain needs (5,).
            shear_idx = _shear_idx(flow)
            flow = eqx.tree_at(lambda f: f.bijection.bijection.bijections[0],
                               flow, pb[0])
            flow = eqx.tree_at(lambda f: f.bijection.bijection.bijections[shear_idx + 1:],
                               flow, pb[2:])
            flow = eqx.tree_at(lambda f: _shear_layer(f).coeffs,
                               flow, pb[1].coeffs)
            # Both grafted layers' frozen chart copies must match the chart
            # they now sit behind -- `bulk.train` moves the chart's mean/std,
            # so what `build_flow` copied from the raw sample is stale.  This
            # used to fix only the centroid layer; leaving the SHEAR layer
            # stale was the whole of its dm/dg error peak at Mr/Mf ~ 3.1.
            # It also re-points the centroid layer's own frozen COPY of this
            # shear layer (`models.centroid.shear_delta_invariants`) at the
            # just-grafted one -- otherwise it would go on delensing with the
            # PRE-graft (freshly initialised) shear coefficients instead of
            # the warm-started ones the chain itself now uses.
            # NOT m_train (2026-10-31, FINAL_VALIDATION_RESULTS.md 5.15): the grafted shear coeffs already carry the
            # shear stage's own whitening for this same chart; re-whitening on all rows changed the frozen shear
            # layer's response (a common |e| tilt, 0.17% weak at |e| < 0.05, 0.2% strong at 0.2-0.3).
            flow = bulk.sync_chart_constants(flow)
            print(f"warm started bulk + shear from {a.init}")
        global ADAPTER_ONLY, RESP_SG_TRI, IMPLICIT_PEN, RESP_AT_FLOW
        RESP_AT_FLOW = a.resp_at_flow
        ADAPTER_ONLY = a.adapter_only
        RESP_SG_TRI = a.resp_sg_tri
        IMPLICIT_PEN = a.implicit_pen
        if a.resume and os.environ.get("BFD_ADAPTER_SI") == "1":
            # 2026-11-09 diagnostic: the trained (non-scale-inv) chain with a FRESH scale_inv adapter swapped in
            fresh = _adapter_layer(flow)
            os.environ["BFD_ADAPTER_SI"] = "0"
            old = bulk.load_flow(a.resume, m_train, key=jr.key(a.seed), shear=True, centroid=True,
                                 flux_sas=a.flux_sas, adapter=True)
            os.environ["BFD_ADAPTER_SI"] = "1"
            flow = bulk.sync_chart_constants(eqx.tree_at(lambda f: _adapter_layer(f), old, replace=fresh))
            print(f"resumed {a.resume} with a fresh scale_inv adapter (BFD_ADAPTER_SI)")
        elif a.resume and _sigmax_layer(flow).vel is not None and not bulk.net_kw(a.resume).get("cancel"):
            # 2026-11-09: a trained chain fine-tuned WITH the analytic response cancellation (`--sx-cancel 1`): no new
            # nets, only the frozen shear snapshot, re-pointed at the chain's own shear layer by sync_chart_constants
            old = bulk.load_flow(a.resume, m_train, key=jr.key(a.seed), shear=True, centroid=True,
                                 flux_sas=a.flux_sas, adapter=a.adapter, cancel=0)
            flow = bulk.sync_chart_constants(eqx.tree_at(lambda f: _sigmax_layer(f).vel, old, _shear_layer(old),
                                                         is_leaf=lambda x: x is None))
            print(f"resumed {a.resume} + the analytic response cancellation (--sx-cancel)")
        elif a.resume and _sigmax_layer(flow).net_t0 is not None and not bulk.net_kw(a.resume).get("spin0_tri"):
            # 2026-11-09: a trained chain fine-tuned WITH fresh (zero-init) spin0_tri nets
            # load the old leaves into THIS build with its new nets set aside (static flags such as _tri_noe stay as built)
            new = _sigmax_layer(flow)
            fresh = (new.net_t0, new.net_t1, new.net_t2)
            skel = eqx.tree_at(lambda f: (_sigmax_layer(f).net_t0, _sigmax_layer(f).net_t1, _sigmax_layer(f).net_t2),
                               flow, (None, None, None))
            old = eqx.tree_deserialise_leaves(a.resume, skel)
            flow = eqx.tree_at(lambda f: (_sigmax_layer(f).net_t0, _sigmax_layer(f).net_t1, _sigmax_layer(f).net_t2),
                               old, fresh, is_leaf=lambda x: x is None)
            print(f"resumed {a.resume} + zero-init spin0_tri nets (--sx-spin0-tri, no-|e| {new._tri_noe})")
        elif a.resume and _sigmax_layer(flow).net_mc_add is not None and not bulk.net_kw(a.resume).get("mc_size"):
            # 2026-11-09: a trained chain fine-tuned WITH the size-dependent concentration shift (`--sx-mc-size 1`, zero-init)
            old = bulk.load_flow(a.resume, m_train, key=jr.key(a.seed), shear=True, centroid=True,
                                 flux_sas=a.flux_sas, adapter=a.adapter)
            flow = eqx.tree_at(lambda f: _sigmax_layer(f).net_mc_add, old, _sigmax_layer(flow).net_mc_add,
                               is_leaf=lambda x: x is None)
            print(f"resumed {a.resume} + a zero-init size-dependent concentration shift (--sx-mc-size)")
        elif a.resume and _sigmax_layer(flow).net_size_add is not None and not bulk.net_kw(a.resume).get("size_offset"):
            # 2026-11-09: a trained chain fine-tuned WITH the new additive size shift (`--sx-size-offset 1`); the shift's
            # net is zero-initialised, so the grafted chain starts identical to the trained one
            old = bulk.load_flow(a.resume, m_train, key=jr.key(a.seed), shear=True, centroid=True,
                                 flux_sas=a.flux_sas, adapter=a.adapter)
            flow = eqx.tree_at(lambda f: _sigmax_layer(f).net_size_add, old, _sigmax_layer(flow).net_size_add,
                               is_leaf=lambda x: x is None)
            print(f"resumed {a.resume} + a zero-init additive size shift (--sx-size-offset)")
        elif a.resume:   # continue a trained centroid chain (overrides the --init graft)
            flow = eqx.tree_deserialise_leaves(a.resume, flow)
            print(f"resumed the whole chain from {a.resume}")
        target, keep = weighted_copy_mean(copies, galaxies, sigma_x)
        m0 = np.asarray(galaxies["moments"][keep], dtype=np.float64)
        print(f"fitting on galaxies [0, {n_train}) of {len(m0)}")
        # Rows actually fit.  --template-cut drops the copies of the templates bulk/shear censor
        # (bulk.selected): this stage is conditional on the template, so selecting on it is unbiased.
        fit = np.arange(len(m0)) < n_train
        if a.template_cut:
            fit &= bulk.selected(m0, a.template_cut)
            print(f"--template-cut {a.template_cut}: fitting {fit.sum()} of {n_train} templates")
        def _grid_f32(sx_list, g=(0.0, 0.0), lens=False, shift=True, chunk=100):
            """`weighted_copy_mean_many` over `sx_list` -> (K, n_train, 5) float32
            copy means (or, `shift`, minus m0), `chunk` points per copy pass.
            float32 is what train_sigmax's chart casts them to anyway; whole-list
            float64 means blew 62 GB host at 400 points (2026-10-07).
            ponytail: one copy pass per chunk; raise `chunk` if passes dominate.
            The chunks share one `prep_cache`, so the copies are converted and
            lensed once per call rather than once per chunk."""
            out = np.empty((len(sx_list), len(m0[fit]), 5), np.float32)
            prep_cache = {}
            for i in range(0, len(sx_list), chunk):
                part = sx_list[i:i + chunk]
                for j, (t_, k_) in enumerate(weighted_copy_mean_many(
                        copies, galaxies, part, g_list=[g] * len(part), lens=lens,
                        prep_cache=prep_cache)):
                    assert np.array_equal(k_, keep), \
                        f"keep mask differs at grid point {i + j} -- rows would misalign"
                    out[i + j] = (t_ - m0 if shift else t_)[fit]
            return out

        if sigmax:
            extra_scales = None
            if a.multi_scale or a.anisotropic or a.extra_copies:
                extra_scales = []

            def _add_point(sx_, label, g_=(0.0, 0.0)):
                tgt_, keep_ = weighted_copy_mean(copies, galaxies, sx_, g=g_)
                # `keep` (den > 0, i.e. detected) should be scale-invariant
                # in the no-selection sims this trains on (every galaxy's
                # copy weights sum to detection prob 1.00000, see
                # `CopySampler`'s docstring) -- assert rather than risk a
                # silent row misalignment against the base scale's `m0`.
                assert np.array_equal(keep_, keep), \
                    f"keep mask differs at {label} -- rows would misalign"
                m0_ = np.asarray(galaxies["moments"][keep_], dtype=np.float64)
                extra_scales.append((sx_, (tgt_ - m0_)[fit], g_))

            if a.multi_scale:
                for s_ in (1.0 / a.scale_margin, a.scale_margin):
                    _add_point(galaxies["cov_odd"][0] * s_**2, f"scale {s_}")
                print(f"training across {1 + len(extra_scales)} Sigma_X scales "
                      f"(base + {[round(s_, 3) for s_ in (1.0 / a.scale_margin, a.scale_margin)]})")
            if a.extra_copies:
                copies2, galaxies2 = load_copies(a.extra_copies)
                assert np.array_equal(galaxies2["moments"], galaxies["moments"]), \
                    (f"--extra-copies {a.extra_copies} is not row-aligned with "
                     f"--copies {a.copies} -- different underlying galaxy "
                     f"population, refusing to combine")
                sigma_x2 = galaxies2["cov_odd"][0]
                tgt2, keep2 = weighted_copy_mean(copies2, galaxies2, sigma_x2)
                assert np.array_equal(keep2, keep), \
                    f"keep mask differs at {a.extra_copies} -- rows would misalign"
                m0_2 = np.asarray(galaxies2["moments"][keep2], dtype=np.float64)
                extra_scales.append((sigma_x2, (tgt2 - m0_2)[fit], (0.0, 0.0)))
                print(f"training an extra native-depth Sigma_X point from {a.extra_copies}")
            if a.anisotropic:
                n_before = len(extra_scales)
                if a.n_aniso > 0:
                    # Joint (scale, |e|, theta) cloud, not just |e|/theta at
                    # one fixed trace -- the catalog's own documented valid
                    # scale margin ([1/1.4, 1.4], see --multi-scale) combined
                    # with ellipticity, so the layer sees anisotropy across
                    # the same noise-level range it must generalise over,
                    # not only at the base Sigma_X's trace.
                    rng_aniso = np.random.default_rng(a.seed + 2 if a.aniso_seed is None else a.aniso_seed)
                    scales_ = np.exp(rng_aniso.uniform(
                        np.log(1.0 / a.scale_margin), np.log(a.scale_margin), a.n_aniso))
                    e_mags = rng_aniso.uniform(0.0, a.aniso_max, a.n_aniso)
                    thetas = rng_aniso.uniform(0.0, np.pi, a.n_aniso)
                    aniso_points = list(zip(e_mags, thetas, scales_))
                    sx_list = [_aniso_sigma_x(sigma_x * s_**2, e_mag, theta)
                               for e_mag, theta, s_ in aniso_points]
                    # g = 0 only: the layer's g-dependence is net_K (fit_K), not these targets.
                    sx_full, g_full = sx_list, [(0.0, 0.0)] * len(sx_list)
                    print(f"computing {len(sx_list)} anisotropic Sigma_X points (one GPU pass)...")
                    # one GPU pass over the copies for all points (weighted_copy_mean_many)
                    shifts = _grid_f32(sx_full)
                    extra_scales += [(sx_, shifts[i]) for i, sx_ in enumerate(sx_full)]
                else:
                    aniso_points = ANISO_TRAIN_POINTS
                    for e_mag, theta in aniso_points:
                        sx_ = _aniso_sigma_x(sigma_x, e_mag, theta)
                        _add_point(sx_, f"e={e_mag}, theta={theta:.3f}")
                print(f"training across {len(extra_scales) - n_before} "
                      f"anisotropic Sigma_X points {aniso_points}")
            if a.fit_K:
                # ponytail: first 4M copy rows; the K fit is converged well before that.
                flow = fit_K(flow, copies[:4_000_000], steps=a.fit_K_steps, seed=a.seed,
                              converge=a.converge)
            g_resp = None
            if a.g_resp_weight:
                H = 0.02
                if a.g_resp_grid:
                    sx_all = [sigma_x] + [e[0] for e in (extra_scales or [])]
                    g_resp = (H, _grid_f32(sx_all, (H, 0.0), lens=True, shift=False),
                              _grid_f32(sx_all, (-H, 0.0), lens=True, shift=False))
                    print(f"g_resp applied at all {len(sx_all)} grid points")
                else:
                    tp, kp_ = weighted_copy_mean(copies, galaxies, sigma_x, g=(H, 0.0), lens=True)
                    tm, km_ = weighted_copy_mean(copies, galaxies, sigma_x, g=(-H, 0.0), lens=True)
                    assert np.array_equal(kp_, keep) and np.array_equal(km_, keep), "g_resp keep mask differs"
                    g_resp = (H, tp[fit], tm[fit])
                if a.noise_g:
                    # The response target's copies are the noisy template image re-centred, so its
                    # noise couples to the template's moment noise like dm_dg's does (G_copy-mean =
                    # G_template to 1-2%, 2026-10-09): the same shear.noise_g_term, scored by the
                    # init flow's frozen bulk -- this chain's own p_t.  m_+ - m_- gains 2H x term.
                    assert a.init and a.train_data, "--noise-g needs --init and --train-data"
                    t_ = fitsio.read(a.train_data, columns=["moments", "cov"])
                    assert np.array_equal(t_["moments"], galaxies["moments"]), \
                        "--train-data is not row-aligned with the copies' GALAXIES"
                    d_ = H * shear.noise_g_term(shear.bulk_score(prior, jnp.asarray(m0[fit])),
                                                t_["cov"][keep][fit, 0], a.noise_g)[:, 0]
                    print(f"--noise-g: H x term rms / rms (m_+ - m_-)/2, (f r 1 2 c) "
                          f"{np.round(d_.std(0) / (0.5 * (np.asarray(g_resp[1]) - g_resp[2]).reshape(-1, 5).std(0)), 4)}")
                    g_resp = (H, g_resp[1] + d_.astype(np.float32), g_resp[2] - d_.astype(np.float32))
                if a.copy_label_corr:
                    # 2026-11-07 (GAUSSIAN_TOY_DERIVATION §8.5): the recentring part of the copy labels' template
                    # noise, E[N_rec | T] = <J^-1, H J^-1 K1 - K2>, per galaxy; m_+ - m_- loses 2H c_rec.
                    assert a.noise_g, "--copy-label-corr corrects only the recentring part; give --noise-g too"
                    cr = np.load(a.copy_label_corr)["c"][keep][fit]
                    bad = ~np.isfinite(cr).all(1)
                    cr[bad] = 0.0
                    d_r = (H * cr).astype(np.float32)
                    print(f"--copy-label-corr: {int(bad.sum())} galaxies without a fit (zero); H x c_rec rms / rms "
                          f"(m_+ - m_-)/2 (f r 1 2 c) "
                          f"{np.round(d_r.std(0) / (0.5 * (np.asarray(g_resp[1]) - g_resp[2]).reshape(-1, 5).std(0)), 4)}")
                    g_resp = (H, g_resp[1] - d_r, g_resp[2] + d_r)
            g_resp_cv = None
            if a.g_resp_cv:
                assert g_resp is not None and a.init and a.train_data, "--g-resp-cv needs --g-resp-weight, --init, --train-data"
                t_ = fitsio.read(a.train_data, columns=["moments", "cov", "dm_dg", "d2m_dg2"])
                assert np.array_equal(t_["moments"], galaxies["moments"]), \
                    "--train-data is not row-aligned with the copies' GALAXIES"
                m_ = np.asarray(t_["moments"][keep][fit], np.float64)
                D_ = np.asarray(t_["dm_dg"][keep][fit][:, 0], np.float64)          # g1 column, as the lensed labels
                if a.g_resp_cv != "none":
                    D_ = D_ + shear.noise_g_term(shear.bulk_score(prior, jnp.asarray(m_)),
                                                 t_["cov"][keep][fit, 0], a.g_resp_cv)[:, 0]
                W_ = np.asarray(t_["d2m_dg2"][keep][fit][:, 0], np.float64)        # g1 g1
                g_resp_cv = (m_ + H * D_ + 0.5 * H * H * W_, m_ - H * D_ + 0.5 * H * H * W_)
                print(f"--g-resp-cv: templates on the shear stage's own target path (noise-G {a.g_resp_cv})")
            resp_mdd = None
            if a.resp_mdd_weight:
                assert a.train_data and g_resp is not None, "--resp-mdd-weight needs --train-data and --g-resp-weight"
                t_ = fitsio.read(a.train_data, columns=["moments", "cov"])
                assert np.array_equal(t_["moments"], galaxies["moments"]), \
                    "--train-data is not row-aligned with the copies' GALAXIES"
                snr = t_["moments"][keep][fit, 0] / np.sqrt(t_["cov"][keep][fit, 0])
                # residual rms ~ 2.18/SNR + 0.0048 (template noise; desv s4 chain vs copies, 2026-10-12)
                w_ = 1.0 / (2.18 / np.maximum(snr, 1.0) + 0.0048)
                resp_mdd = (a.resp_mdd_weight, w_ / w_.mean())
                print(f"--resp-mdd-weight {a.resp_mdd_weight}: w p1/50/99 "
                      f"{np.round(np.percentile(resp_mdd[1], [1, 50, 99]), 3)}")
            del copies          # 20 GB at DES depth; reloaded below for the post-training check
            flow = train_sigmax(flow, m0[fit], (target - m0)[fit],
                                sigma_x, jr.key(a.seed + 1), g_resp=g_resp,
                                g_resp_weight=a.g_resp_weight, resp_mdd=resp_mdd,
                                g_resp2_weight=a.g_resp2_weight, mixed=a.mixed_batch, g_resp_cv=g_resp_cv,
                                g_resp_gls=a.g_resp_gls,
                                steps=a.steps, batch=a.batch,
                                lr=a.lr if a.lr is not None else 3e-3,
                                extra_scales=extra_scales,
                                decouple_kappa=a.decouple_kappa,
                                converge=a.converge, check_every=a.check_every,
                                ckpt=a.flow[:-4] if a.save_checks else None, tail_steps=a.tail_steps)
            copies = load_copies(a.copies)[0]
        else:
            flow = train(flow, m0[fit], (target - m0)[fit], sigma_x,
                        jr.key(a.seed + 1), steps=a.steps, batch=a.batch)
        eqx.tree_serialise_leaves(a.flow, flow)
        bulk.save_net_kw(a.flow, net)
        print(f"wrote {a.flow}" + (f" (net sizes {net})" if net else ""))
    else:
        flow = eqx.tree_deserialise_leaves(a.flow, flow)
    if a.holdout:
        print(f"\ntrained on galaxies [0, {n_train}); "
              f"CHECK below is the HELD-OUT [{n_train}, {len(galaxies)})")
    if sigmax:
        m_check = np.asarray(galaxies["moments"], dtype=np.float64)
        net_saturation(flow, m_check[n_train if a.holdout else 0:], sigma_x)
        check_sigmax(flow, copies, galaxies, sigma_x,
                    skip=n_train if a.holdout else 0, cut=a.template_cut)
    else:
        check(flow, copies, galaxies, sigma_x, skip=n_train if a.holdout else 0)


if __name__ == "__main__":
    main()
