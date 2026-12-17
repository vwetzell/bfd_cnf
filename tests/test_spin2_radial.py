"""The spin-2 radial stretch: a scale with no shift, whose profile in |e| the
net learns.  What must hold is monotonicity -- a stretch that turns over folds
the plane and makes log|det| silently wrong -- plus the closed-form inverse,
equivariance, and the thing it exists for: under-dispersing |e|^2."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from models.bijections import Spin2CouplingLayer, check_monotone


def layer(seed=0, width=16, depth=2, bend=True):
    return Spin2CouplingLayer(jr.key(seed), width, depth, jax.nn.silu, bend=bend)


def points(n=256, seed=1, e_scale=1.2):
    k1, k2 = jr.split(jr.key(seed))
    spin0 = jr.normal(k1, (n, 3)) * 1.5
    spin2 = jr.normal(k2, (n, 2)) * e_scale
    return jnp.concatenate([spin0, spin2], axis=-1)


def test_log_det_matches_autodiff():
    """The closed-form log T'(q) is the real 5x5 log-det.

    FORWARD ONLY by autodiff.  The inverse is a bisection, whose output has
    zero gradient with respect to w (the bracket updates are comparisons), so
    `jacfwd` through it reports a collapsed Jacobian -- an artefact of the
    solver, not of the map.  Nothing differentiates through `sample`, so this
    costs nothing; the inverse's log-det is checked against the forward's
    below, which is the invariant that actually has to hold.
    """
    lay = layer()
    f = lambda v: lay.transform_and_log_det(v)[0]
    lad = jax.vmap(lambda v: lay.transform_and_log_det(v)[1])(points())
    num = jax.vmap(lambda v: jnp.linalg.slogdet(jax.jacfwd(f)(v))[1])(points())
    assert np.allclose(lad, num, atol=1e-6)


def test_inverse_log_det_is_the_forward_one_negated():
    """The invariant the bisection must satisfy: at x = inverse(y), the two
    log-dets are equal and opposite."""
    lay, y = layer(), points()
    x, lad_inv = jax.vmap(lambda v: lay.inverse_and_log_det(v))(y)
    lad_fwd = jax.vmap(lambda v: lay.transform_and_log_det(v)[1])(x)
    assert np.allclose(lad_inv, -lad_fwd, atol=1e-6)


def test_round_trip():
    lay, x = layer(), points()
    y = jax.vmap(lambda v: lay.transform_and_log_det(v)[0])(x)
    back = jax.vmap(lambda v: lay.inverse_and_log_det(v)[0])(y)
    assert np.allclose(back, x, atol=1e-6)


def test_is_a_pure_stretch():
    """No shift, and the direction of (M1, M2) never moves -- that is what
    makes the layer equivariant.  Only |e| may change."""
    lay, x = layer(), points()
    y = jax.vmap(lambda v: lay.transform_and_log_det(v)[0])(x)
    assert np.allclose(y[:, :3], x[:, :3], atol=1e-12)     # spin-0 untouched
    rx = np.linalg.norm(np.asarray(x[:, 3:]), axis=-1)
    ry = np.linalg.norm(np.asarray(y[:, 3:]), axis=-1)
    ux, uy = np.asarray(x[:, 3:]) / rx[:, None], np.asarray(y[:, 3:]) / ry[:, None]
    assert np.allclose(ux, uy, atol=1e-9)                  # direction preserved


@pytest.mark.parametrize("seed", range(6))
def test_does_not_fold_at_initialisation(seed):
    """Monotonicity is NOT enforced -- ellipticity does not physically fold, so
    the job is to keep the flow out of that region rather than contort the map.
    This checks the diagnostic that watches for it, and that a fresh net sits
    comfortably inside the valid region over a wide |e| sweep."""
    lay = layer(seed)
    x = points(2048, seed=seed + 10, e_scale=4.0)
    assert check_monotone(lay, x) == 0.0
    det = jax.vmap(lambda v: jnp.linalg.det(
        jax.jacfwd(lambda w: lay.transform_and_log_det(w)[0])(v)))(x)
    assert np.all(np.asarray(det) > 0)


def test_a_fold_is_loud_not_silent():
    """The failure mode we are choosing to tolerate must announce itself: a
    folded stretch makes log1p see an argument <= -1, so the log-det is NaN at
    the step it happens, not a quietly wrong density with two preimages."""
    lay = layer()
    # force a steeply decreasing h(q) by driving the q input's weight
    W = lay.net.layers[0].weight
    lay = eqx.tree_at(lambda l: l.net.layers[0].weight, lay,
                      W.at[:, 3].set(-60.0))
    x = points(512, e_scale=1.5)
    assert check_monotone(lay, x) > 0.0, "test did not actually induce a fold"
    lad = jax.vmap(lambda v: lay.transform_and_log_det(v)[1])(x)
    assert np.any(~np.isfinite(np.asarray(lad)))


def test_far_field_cannot_fold():
    """`_soft_clip` saturates the conditioner inputs, so h goes constant in q
    far outside the envelope, dh/dq -> 0 and T' -> s^2 > 0 on its own.  That is
    what confines folding to the region the data occupies."""
    lay = layer()
    far = jnp.array([[0.4, -0.9, 1.3, m, 0.0] for m in (1e3, 1e5, 1e9)])
    assert check_monotone(lay, far) == 0.0
    lad = jax.vmap(lambda v: lay.transform_and_log_det(v)[1])(far)
    assert np.all(np.isfinite(np.asarray(lad)))


def test_finite_and_smooth_at_zero_ellipticity():
    """q = 0 is 0/0 in T(q)/q; the continuation must keep value AND gradient."""
    lay = layer()
    x = jnp.array([0.3, -0.7, 1.1, 0.0, 0.0])
    y, lad = lay.transform_and_log_det(x)
    assert np.all(np.isfinite(y)) and np.isfinite(lad)
    assert np.allclose(y[3:], 0.0)          # a stretch fixes the origin
    assert np.all(np.isfinite(
        jax.jacfwd(lambda v: lay.transform_and_log_det(v)[0])(x)))


@pytest.mark.parametrize("mag", [1e2, 1e3, 1e5, 1e9])
def test_survives_the_flux_tail_in_float32(mag):
    """Intermediate coordinates reach ~1e5 on the flux tail and training is
    float32; one inf poisons the whole batch gradient.  Beyond the spline's
    interval the profile is the identity, so this is now structural rather
    than a numerical continuation -- an earlier expm1 form lost it by forming
    expm1(z)/z, which overflows at z ~ 88 while the product it feeds is ~1e31.
    """
    lay = jax.tree.map(
        lambda l: l.astype(jnp.float32) if eqx.is_inexact_array(l) else l, layer())
    x = jnp.concatenate([jnp.zeros((3, 3)),
                         jnp.array([[mag, 0.0], [0.0, -mag], [mag, mag]])],
                        axis=-1).astype(jnp.float32)
    for name in ("transform_and_log_det", "inverse_and_log_det"):
        v, lad = jax.vmap(lambda p, n=name: getattr(lay, n)(p))(x)
        assert np.all(np.isfinite(v)), f"{name} value at |e| = {mag}"
        assert np.all(np.isfinite(lad)), f"{name} log-det at |e| = {mag}"


def test_is_rotation_equivariant():
    lay, x = layer(), points(64)
    th = 0.7
    R = jnp.array([[jnp.cos(th), -jnp.sin(th)], [jnp.sin(th), jnp.cos(th)]])
    rot = lambda v: v.at[3:].set(R @ v[3:])
    f = jax.vmap(lambda v: lay.transform_and_log_det(v)[0])
    assert np.allclose(f(jax.vmap(rot)(x)), jax.vmap(rot)(f(x)), atol=1e-9)


def test_can_under_disperse_e_squared():
    """The whole point.  A pure scale -- what this layer was before -- gives
    var/mean^2 = 1 for |e|^2 identically and can only err on the OVER-dispersed
    side; bulgedisc_v3 wants ~0.565.  Sweep the weight on the q input (a
    stretch that shrinks with |e| compresses the tail) and require the
    reachable range to pass through the target."""
    e = jr.normal(jr.key(3), (60000, 2))
    base = jnp.concatenate([jnp.zeros((len(e), 3)), e], axis=-1)

    def driven(wq):
        lay = layer()
        W = lay.net.layers[0].weight
        lay = eqx.tree_at(
            lambda l: (l.net.layers[0].weight, l.net.layers[-1].weight),
            lay, (jnp.zeros_like(W).at[:, 3].set(wq),
                  jnp.ones_like(lay.net.layers[-1].weight) * 0.3))
        d = jax.vmap(lambda v: lay.inverse_and_log_det(v)[0])(base)
        q = np.asarray(d[:, 3] ** 2 + d[:, 4] ** 2)
        return q.var() / q.mean() ** 2

    # 0 -> ~1.01 (a pure scale, the old layer), 4 -> ~0.51; the target is
    # crossed in between, and the reachable floor is ~0.47.
    hi, lo = driven(0.0), driven(4.0)
    assert lo < 0.565 < hi, (lo, hi)


def test_only_the_first_layer_bends():
    """The bend composes multiplicatively across layers, and the spline's
    interval is a fixed range in |e|^2 that only matches the data-adjacent
    coordinate."""
    import bulk
    f = bulk.build_flow(jr.key(0), np.exp(np.random.default_rng(0).normal(
        size=(4000, 5)) * 0.1 + np.array([8.0, 7.0, 3.0, 3.0, 8.5])))
    bends = [b.spin2.bend for b in f.bijection.bijection.bijections
             if hasattr(b, "spin2")]
    assert sum(bends) == 1, bends
    assert bends[0], "the bend belongs to the first layer"


def test_unbent_layer_is_exactly_the_old_pure_scale():
    """The other seven must be numerically what they always were."""
    lay, x = layer(bend=False), points()
    y, lad = jax.vmap(lambda v: lay.transform_and_log_det(v))(x)
    s = jnp.exp(jax.vmap(lambda v: lay._h(v, 0.0))(x))
    assert np.allclose(y[:, 3:], x[:, 3:] * s[:, None], atol=1e-12)
    assert np.allclose(y[:, :3], x[:, :3], atol=1e-12)
    assert np.allclose(lad, 2.0 * jnp.log(s), atol=1e-12)
    # and it must not read q at all
    assert lay.net.layers[0].weight.shape[1] == 3


# --- `mono` bend (2026-10-29): monotone by construction -------------------------------------------------------------

def mono_layer(seed=0, scale=1.0):
    """`scale` multiplies every weight: an adversarial net, far from any trained one."""
    lay = Spin2CouplingLayer(jr.key(seed), 16, 2, jax.nn.silu, bend=True, mono=True)
    return jax.tree_util.tree_map(lambda a: a * scale if eqx.is_array(a) else a, lay)


def mono_of(lay, x):
    def one(v):
        q = v[3] ** 2 + v[4] ** 2
        return 1.0 + 2.0 * q * jax.grad(lambda t: lay._h(v, t))(q)
    return np.asarray(jax.vmap(one)(x))


@pytest.mark.parametrize("seed,scale", [(0, 1.0), (1, 30.0), (2, -30.0), (3, 300.0)])
def test_mono_bend_cannot_fold(seed, scale):
    """d log T / d log q > 0.1 for ANY weights and any |e|, including far outside the envelope -- the bound the
    free bend lacked (it folded on 6 of 8 production bulks, FINAL_VALIDATION_RESULTS.md 5.10)."""
    lay = mono_layer(seed, scale)
    x = jnp.concatenate([points(4096, seed=seed + 20, e_scale=4.0),
                         jnp.array([[0.4, -0.9, 1.3, m, 0.0] for m in (1e-6, 1e-2, 7.0, 1e3, 1e6)])])
    assert mono_of(lay, x).min() > 0.1
    lad = jax.vmap(lambda v: lay.transform_and_log_det(v)[1])(x)
    assert np.all(np.isfinite(np.asarray(lad)))
    assert check_monotone(lay, x) == 0.0


@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_mono_log_det_matches_autodiff(scale):
    lay = mono_layer(5, scale)
    f = lambda v: lay.transform_and_log_det(v)[0]
    lad = jax.vmap(lambda v: lay.transform_and_log_det(v)[1])(points())
    num = jax.vmap(lambda v: jnp.linalg.slogdet(jax.jacfwd(f)(v))[1])(points())
    assert np.allclose(lad, num, atol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_mono_round_trip_and_inverse_log_det(scale):
    lay, x = mono_layer(6, scale), points(e_scale=2.0)
    y, lad_f = jax.vmap(lambda v: lay.transform_and_log_det(v))(x)
    back, lad_i = jax.vmap(lambda v: lay.inverse_and_log_det(v))(y)
    assert np.allclose(back, x, atol=1e-6)
    assert np.allclose(lad_i, -lad_f, atol=1e-6)


def test_mono_starts_near_unbent_and_reaches_the_slope_the_data_need():
    """At initialisation the bend is ~ the old pure scale (|d log T/d log q - 1| small); driving the conditioner's
    output biases opens it to d log T / d log q > 2.5 (the data ask for ~2) and down toward the 0.1 floor."""
    lay = mono_layer(7)
    x = points(512, e_scale=2.0)
    assert np.abs(mono_of(lay, x) - 1.0).max() < 0.25
    from models.bijections import _MONO_J
    J = _MONO_J
    up = jnp.concatenate([jnp.array([0.0, -50.0]), jnp.full(J, 50.0), jnp.full(J, 50.0), jnp.zeros(J)])
    hi = eqx.tree_at(lambda l: l.net.layers[-1].bias, lay, up)
    hi = eqx.tree_at(lambda l: l.net.layers[-1].weight, hi, jnp.zeros_like(lay.net.layers[-1].weight))
    q0 = jnp.array([[0.3, -0.7, 1.1, float(np.sqrt(np.expm1(1.0986))), 0.0]])      # u = 0: every unit at its steepest
    assert mono_of(hi, q0)[0] > 2.5
    down = up.at[1].set(50.0).at[2:2 + J].set(-50.0)
    lo = eqx.tree_at(lambda l: l.net.layers[-1].bias, hi, down)
    assert 0.1 < mono_of(lo, jnp.array([[0.3, -0.7, 1.1, 30.0, 0.0]]))[0] < 0.2


def test_flow_without_mono_is_the_old_flow():
    """Old checkpoints deserialise unchanged: mono_bend=0 builds the identical pytree."""
    import bulk
    m = np.exp(np.random.default_rng(0).normal(size=(4000, 5)) * 0.1 + np.array([8.0, 7.0, 3.0, 3.0, 8.5]))
    a, b = bulk.build_flow(jr.key(0), m), bulk.build_flow(jr.key(0), m, mono_bend=0)
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    la, lb = jax.tree_util.tree_leaves(eqx.filter(a, eqx.is_array)), jax.tree_util.tree_leaves(eqx.filter(b, eqx.is_array))
    assert all(np.array_equal(u, v) for u, v in zip(la, lb))
    c = bulk.build_flow(jr.key(0), m, mono_bend=1)
    mono = [l.spin2.mono for l in c.bijection.bijection.bijections if hasattr(l, "spin2")]
    assert mono == [True] + [False] * (len(mono) - 1)


def test_jacobian_penalty_runs_on_a_mono_flow():
    """bulk.py --jac-weight's conditioner penalty must feed the mono bend's net its own (spin-0) input --
    the first fold-free chains died here (dot_general (3,) vs (4,))."""
    import bulk
    m = np.exp(np.random.default_rng(0).normal(size=(4000, 5)) * 0.1 + np.array([8.0, 7.0, 3.0, 3.0, 8.5]))
    for mb in (0, 1):
        f = bulk.build_flow(jr.key(0), m, mono_bend=mb)
        assert np.isfinite(float(bulk.bulk_jacobian_penalty(f, jnp.asarray(m[:64]))))


# --- fold barrier for the free bend (2026-12-16) -----------------------------------------------------------------

def _free_flow(scale):
    import bulk
    m = np.exp(np.random.default_rng(0).normal(size=(4000, 5)) * 0.1 + np.array([8.0, 7.0, 3.0, 3.0, 8.5]))
    m[:, 2:4] = np.random.default_rng(1).normal(size=(4000, 2)) * 0.3 * m[:, 1:2]
    f = bulk.build_flow(jr.key(0), m, mono_bend=0)
    L = next(b for b in f.bijection.bijection.bijections if hasattr(b, "spin2") and b.spin2.bend)
    f = eqx.tree_at(lambda t: next(b for b in t.bijection.bijection.bijections if hasattr(b, "spin2") and b.spin2.bend).spin2.net,
                    f, jax.tree_util.tree_map(lambda a: a * scale if eqx.is_array(a) else a, L.spin2.net))
    return f, jnp.asarray(m)


def test_fold_penalty_zero_on_a_healthy_bend():
    import bulk
    f, m = _free_flow(1.0)
    assert float(bulk.fold_penalty(f, jr.key(0), m[:512])) == 0.0


def test_fold_penalty_removes_a_fold():
    """An adversarial free bend that folds: the barrier is positive, and gradient steps on it alone clear the fold."""
    import bulk, optax
    f, m = _free_flow(8.0)
    p0 = float(bulk.fold_penalty(f, jr.key(0), m[:1024]))
    assert p0 > 0.0, "test did not induce a fold"
    params, static = eqx.partition(f, eqx.is_inexact_array)
    opt = optax.adam(1e-2); st = opt.init(params)
    g = jax.jit(jax.grad(lambda p, k: bulk.fold_penalty(eqx.combine(p, static), k, m[:1024])))
    for i in range(300):
        u, st = opt.update(g(params, jr.key(i)), st, params); params = eqx.apply_updates(params, u)
    assert float(bulk.fold_penalty(eqx.combine(params, static), jr.key(999), m[:1024])) < 1e-3 * p0


# --- fold barrier at noise-perturbed template moments (2026-12-17) -----------------------------------------------

def test_unpack_cov_matches_bfd_packing():
    import bulk
    A = np.random.default_rng(2).normal(size=(5, 5)); C = A @ A.T
    packed = jnp.asarray(C[np.triu_indices(5)])
    np.testing.assert_allclose(np.asarray(bulk.unpack_cov(packed)), C, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(bulk.unpack_cov(jnp.stack([packed, 2 * packed])))[1], 2 * C, rtol=1e-12)


def test_fold_noise_finite_grad_with_unphysical_draws():
    """Noise big enough to push many rows unphysical (Mr <= 0): the penalty and its gradient stay finite."""
    import bulk
    f, m = _free_flow(8.0)
    n = 1024
    cov = jnp.tile(jnp.asarray(np.diag([1.0, 1.0, 1.0, 1.0, 1.0])[np.triu_indices(5)]), (n, 1)) * (m[:n, 1:2] ** 2)
    params, static = eqx.partition(f, eqx.is_inexact_array)
    val, g = jax.value_and_grad(lambda p: bulk.fold_penalty(eqx.combine(p, static), jr.key(3), m[:n],
                                                            cov_batch=cov, noise=1.0))(params)
    assert np.isfinite(float(val)) and float(val) > 0.0
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(g))


def test_fold_noise_draw_has_the_template_covariance():
    """The perturbation is N(0, noise C_i): check its sample covariance through the same unpack + Cholesky."""
    import bulk
    A = np.random.default_rng(4).normal(size=(5, 5)); C = A @ A.T + 5 * np.eye(5)
    Lc = jnp.linalg.cholesky(bulk.unpack_cov(jnp.asarray(C[np.triu_indices(5)])))
    z = jr.normal(jr.key(0), (200000, 5))
    d = np.asarray(jnp.sqrt(13.94) * z @ Lc.T)
    np.testing.assert_allclose(np.cov(d.T), 13.94 * C, rtol=0.02, atol=0.02 * 13.94 * np.abs(C).max())
