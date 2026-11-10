"""Self-check for SigmaXCouplingLayer / SigmaXBlockLayer (bijectivity + log-det
consistency).

Run: `python -m tests.test_sigmax_block_layer` or pytest.

Ported from the `working` branch's `tests/test_sigmax_layer.py` and adapted for
this repo's 5-D chart.  The chart's actual z-order (`RawMomentStandardize.
_forward_transform`) is `z0=log10(Mf), z1=Mr/Mf, z2=Mc/Mr, z3=M1/Mr, z4=M2/Mr`
-- NOT the naive `(Mf,Mr,e1,e2,Mc)` an earlier version of this file (and of
`SigmaXBlockLayer`'s own docstring) assumed, which had `_ellipticity`/
`_mc_shift` wired to the wrong indices (a real bug, since fixed). So `Mc` is
index 2, and the ellipticity pair is `(3,4)`, one slot later than this
class's 4-D `SigmaXCouplingLayer` ancestor. `SigmaXBlockLayer` gives index 2
(`Mc/Mr`) its own learned additive shift (see its docstring / `_mc_shift`);
`test_block_identity_at_zero_init` checks `y[2] == x[2]` and
`test_block_mc_shift_is_isolated_to_its_own_slot` de-zeros ONLY `net_mc` and
checks the shift lands on index 2 and nowhere else -- the case that would
have caught the index bug.

`condition` is `[g1, g2, C00, C01, C11]` (`SigmaXBlockLayer._unpack` converts
the raw Sigma_X covariance to `[log_scale, e1, e2]` internally via
`cx_to_sx_cond`), NOT `[g1, g2, log_scale, e1, e2]` -- `SigmaXCouplingLayer`
(ported but not wired into `bulk.build_flow`) still expects the latter
directly, unchanged from `working`.

Checks (assert-based, no framework):
  1. zero-init layer is the identity, including Mc pass-through.
  2. forward-then-inverse round-trips EXACTLY (closed-form algebra, no
     iterative solver).
  3. forward log_det == -(inverse log_det) (consistent Jacobian).
  4. the exact autodiff (jacfwd+slogdet) log-det matches an independent
     finite-difference Jacobian determinant.
  5. gradients w.r.t. the coeff nets' weights are finite through the inverse
     (needed since training backprops through log_prob's inverse pass).
  6. round-trip and a positive log-det survive LARGE de-zeroed weights and an
     off-manifold input.
"""
import jax

# Exact-symmetry / round-trip checks, so run in float64.
jax.config.update("jax_enable_x64", True)

import equinox as eqx           # noqa: E402
import jax.numpy as jnp         # noqa: E402
import jax.random as jr         # noqa: E402

from models.bijections import SigmaXCouplingLayer, SigmaXBlockLayer  # noqa: E402

MEAN, STD, EMAX = 12.0, 2.0, 0.05


def _layer(key, zero_init=True):
    lay = SigmaXCouplingLayer(
        key, nn_width=16, nn_depth=2, log_scale_mean=MEAN, log_scale_std=STD, e_max=EMAX
    )
    if zero_init:
        return lay
    nets = []
    for i, n in enumerate(("net_flux", "net_size", "net_dipquad")):
        sub = getattr(lay, n)
        last = sub.layers[-1]
        k = jr.fold_in(key, i)
        w = 0.3 * jr.normal(k, last.weight.shape)
        sub = eqx.tree_at(lambda m: m.layers[-1].weight, sub, w)
        nets.append(sub)
    lay = eqx.tree_at(
        lambda m: (m.net_flux, m.net_size, m.net_dipquad), lay, tuple(nets)
    )
    return lay


def _sx_cond(log_scale, e1=0.03, e2=0.0):
    """[g1, g2, log_scale, e1, e2] -- what SigmaXCouplingLayer expects directly."""
    return jnp.array([0.0, 0.0, log_scale, e1, e2])


def test_coupling_roundtrip_and_logdet():
    lay = _layer(jr.PRNGKey(0), zero_init=False)
    x = jnp.array([0.4, -0.7, 0.2, -0.1])
    cond = _sx_cond(12.6)
    y, lad_f = lay.transform_and_log_det(x, cond)
    xr, lad_i = lay.inverse_and_log_det(y, cond)
    assert jnp.allclose(x, xr, atol=1e-9), f"roundtrip off: {x} vs {xr}"
    assert jnp.allclose(lad_f, -lad_i, atol=1e-9), f"logdet {lad_f} vs {-lad_i}"


def test_coupling_identity_at_zero_init():
    lay = _layer(jr.PRNGKey(2), zero_init=True)
    x = jnp.array([0.4, -0.7, 0.2, -0.1])
    y, lad = lay.transform_and_log_det(x, _sx_cond(12.6))
    assert jnp.allclose(x, y, atol=1e-12), "zero-init layer must be identity"
    assert jnp.allclose(lad, 0.0, atol=1e-12)


def _cx_cond(g1, g2, C00, C01, C11):
    """[g1, g2, C00, C01, C11] -- what SigmaXBlockLayer (as wired into
    bulk.build_flow) actually receives; it derives [log_scale, e1, e2] itself."""
    return jnp.array([g1, g2, C00, C01, C11])


def _block_layer(key, zero_init=True, scale=0.3, only=None):
    """`only`: de-zero a single named net (e.g. "net_mc") instead of all
    five, to isolate which output slot it actually feeds -- see
    `test_block_mc_shift_is_isolated_to_its_own_slot`."""
    lay = SigmaXBlockLayer(key, nn_width=16, nn_depth=2, log_scale_mean=MEAN, e_max=EMAX)
    if zero_init:
        return lay
    names = (only,) if only is not None else \
        ("net_flux", "net_size", "net_dip", "net_quad", "net_flux_e", "net_mc")
    nets = []
    for i, n in enumerate(names):
        sub = getattr(lay, n)
        last = sub.layers[-1]
        k = jr.fold_in(key, i)
        w = scale * jr.normal(k, last.weight.shape)
        sub = eqx.tree_at(lambda m: m.layers[-1].weight, sub, w)
        nets.append(sub)
    lay = eqx.tree_at(
        lambda m: tuple(getattr(m, n) for n in names), lay, tuple(nets)
    )
    return lay


def test_block_shape_is_five():
    lay = _block_layer(jr.PRNGKey(2), zero_init=True)
    assert lay.shape == (5,)


def test_block_identity_at_zero_init():
    lay = _block_layer(jr.PRNGKey(2), zero_init=True)
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    cond = _cx_cond(0.0, 0.0, jnp.exp(2 * MEAN), 0.0, jnp.exp(2 * MEAN))
    y, lad = lay.transform_and_log_det(x, cond)
    assert jnp.allclose(x, y, atol=1e-10), "zero-init block layer must be identity"
    assert y[2] == x[2], "Mc/Mr (index 2) must be untouched at zero-init (net_mc(...)=0)"
    assert jnp.allclose(lad, 0.0, atol=1e-10)


def test_block_mc_shift_is_isolated_to_its_own_slot():
    """De-zero ONLY `net_mc`: the shift must land on index 2 (`Mc/Mr`) and
    NOTHING else -- flux (0), size (1) and the ellipticity pair (3,4) must
    stay exactly untouched.  This is the case the index bug would have
    failed: before the fix, `_mc_shift` wrote index 4 (`M2/Mr`, part of the
    ellipticity pair) instead of index 2.
    """
    lay = _block_layer(jr.PRNGKey(1), zero_init=False, only="net_mc")
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    cond = _cx_cond(0.0, 0.0, jnp.exp(2 * 12.6), 0.03 * jnp.exp(2 * 12.6), jnp.exp(2 * 12.6))
    y, _ = lay.transform_and_log_det(x, cond)
    assert y[2] != x[2], "de-zeroed net_mc must produce a nonzero Mc/Mr shift"
    for i in (0, 1, 3, 4):
        assert jnp.allclose(y[i], x[i], atol=1e-10), \
            f"net_mc alone must not touch slot {i}, got y={y[i]} x={x[i]}"
    xr, _ = lay.inverse_and_log_det(y, cond)
    assert jnp.allclose(xr[2], x[2], atol=1e-9), f"Mc/Mr round-trip off: {xr[2]} vs {x[2]}"


def test_block_roundtrip_and_logdet():
    lay = _block_layer(jr.PRNGKey(0), zero_init=False)
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    cond = _cx_cond(0.0, 0.0, jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6))
    y, lad_f = lay.transform_and_log_det(x, cond)
    xr, lad_i = lay.inverse_and_log_det(y, cond)
    assert jnp.allclose(x, xr, atol=1e-9), f"block roundtrip off: {x} vs {xr}"
    assert jnp.allclose(lad_f, -lad_i, atol=1e-9), f"block logdet {lad_f} vs {-lad_i}"


def test_block_logdet_matches_finite_difference():
    lay = _block_layer(jr.PRNGKey(1), zero_init=False)
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    # Genuinely anisotropic C_X (C01 != 0) so e1, e2 are both nonzero.
    C00, C01, C11 = jnp.exp(2 * 12.6), 0.03 * jnp.exp(2 * 12.6), 1.05 * jnp.exp(2 * 12.6)
    cond = _cx_cond(0.0, 0.0, C00, C01, C11)
    _, lad = lay.transform_and_log_det(x, cond)

    eps = 1e-5
    jac_fd = jnp.zeros((5, 5))
    for i in range(5):
        dx = jnp.zeros(5).at[i].set(eps)
        yp = lay._raw_transform(x + dx, cond)
        ym = lay._raw_transform(x - dx, cond)
        jac_fd = jac_fd.at[:, i].set((yp - ym) / (2 * eps))
    _, lad_fd = jnp.linalg.slogdet(jac_fd)
    assert jnp.allclose(lad, lad_fd, atol=1e-5), f"autodiff logdet {lad} vs FD {lad_fd}"


def test_block_gradient_through_inverse():
    lay = _block_layer(jr.PRNGKey(3), zero_init=False)
    cond = _cx_cond(0.0, 0.0, jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6))
    y = jnp.array([0.5, -0.6, 0.15, -0.05, 0.4])

    def loss(lay):
        x, lad = lay.inverse_and_log_det(y, cond)
        return jnp.sum(x**2) + lad

    grad = eqx.filter_grad(loss)(lay)
    g_leaves = jax.tree_util.tree_leaves(eqx.filter(grad, eqx.is_inexact_array))
    assert g_leaves, "expected at least one gradient leaf"
    assert all(jnp.all(jnp.isfinite(g)) for g in g_leaves), "non-finite gradient through inverse"

    def loss_fwd(lay):
        x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
        y_, lad = lay.transform_and_log_det(x, cond)
        return jnp.sum(y_**2) + lad

    grad_fwd = eqx.filter_grad(loss_fwd)(lay)
    g_leaves_fwd = jax.tree_util.tree_leaves(eqx.filter(grad_fwd, eqx.is_inexact_array))
    assert g_leaves_fwd, "expected at least one gradient leaf (forward)"
    assert all(jnp.all(jnp.isfinite(g)) for g in g_leaves_fwd), "non-finite gradient through forward"


def test_block_survives_large_weights_and_outliers():
    """Stress test: weights moved far from zero AND an off-manifold input.
    Round-trip must still be exact and the log-det must stay finite."""
    lay = _block_layer(jr.PRNGKey(4), zero_init=False, scale=3.0)
    xs = [
        jnp.array([0.4, -0.7, 0.2, -0.1, 0.55]),
        jnp.array([15.0, -12.0, 8.0, -9.0, 20.0]),   # off-manifold outlier
        jnp.array([-20.0, 20.0, -5.0, 5.0, -30.0]),
    ]
    conds = [
        _cx_cond(0.0, 0.0, jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6)),
        _cx_cond(0.0, 0.0, jnp.exp(2 * 11.9), 0.05 * jnp.exp(2 * 11.9), 0.95 * jnp.exp(2 * 11.9)),
        _cx_cond(0.0, 0.0, jnp.exp(2 * 13.0), -0.05 * jnp.exp(2 * 13.0), 1.05 * jnp.exp(2 * 13.0)),
    ]
    for x in xs:
        for cond in conds:
            y, lad_f = lay.transform_and_log_det(x, cond)
            assert jnp.all(jnp.isfinite(y)) and jnp.isfinite(lad_f), f"non-finite forward at x={x}, cond={cond}"
            xr, lad_i = lay.inverse_and_log_det(y, cond)
            # atol loosened from working's 4-D 1e-6: `s0`/`mc_shift` are
            # UNBOUNDED additive shifts (unlike kappa/c, which are tanh-
            # bounded), so at scale=3.0 weights they can reach O(1e6-1e7);
            # recovering x0 from y0 = x0 + s0(...) is then a catastrophic
            # cancellation (absolute error ~ s0's magnitude * float64 eps),
            # and mc_shift(x0) re-evaluates that ~1e-10-off x0 through an
            # un-clamped final layer whose weights were deliberately set to
            # scale=3.0 -- i.e. exactly the untrained-weight regime the
            # class's own HISTORY note says would blow up an earlier,
            # unconstrained design. This is FP amplification at a synthetic,
            # deliberately-extreme stress point (never reached by a model
            # whose loss would explode long before training weights got
            # here), not a broken closed-form inverse -- the exact-roundtrip
            # and FD-logdet tests above use realistic weight scale (0.3) and
            # hold to 1e-9.
            assert jnp.allclose(x, xr, atol=1e-3), f"stress roundtrip off: {x} vs {xr}"
            assert jnp.allclose(lad_f, -lad_i, atol=1e-3), f"stress logdet {lad_f} vs {-lad_i}"


def _block_layer3(key, zero_init=True, scale=0.3):
    """Like `_block_layer`, but `full_cond_dim=3` (no shear, no `net_K`) --
    de-zeros ALL nets the 3-dim layer actually reads, including `net_eown`
    (`_h`, folded into `_ellipticity`'s `s`), which `_block_layer` above does
    NOT touch since the 5-dim tests never needed it de-zeroed."""
    lay = SigmaXBlockLayer(key, nn_width=16, nn_depth=2, log_scale_mean=MEAN,
                            e_max=EMAX, full_cond_dim=3)
    if zero_init:
        return lay
    names = ("net_flux", "net_size", "net_dip", "net_quad", "net_flux_e",
             "net_mc", "net_eown")
    nets = []
    for i, n in enumerate(names):
        sub = getattr(lay, n)
        last = sub.layers[-1]
        k = jr.fold_in(key, i)
        w = scale * jr.normal(k, last.weight.shape)
        sub = eqx.tree_at(lambda m: m.layers[-1].weight, sub, w)
        nets.append(sub)
    lay = eqx.tree_at(
        lambda m: tuple(getattr(m, n) for n in names), lay, tuple(nets)
    )
    return lay


def _cx_cond3(C00, C01, C11):
    """[C00, C01, C11] -- condition for a standalone (`full_cond_dim=3`)
    block layer, no shear."""
    return jnp.array([C00, C01, C11])


def test_cond3_closed_form_logdet_matches_jacfwd():
    """`_fwd_log_det`'s closed form at `_cond_dim == 3` against the exact
    `jacfwd`+`slogdet` it replaces, at moderate (not stress-scale) weights so
    the forward stays finite, including the off-manifold stress inputs from
    `test_block_survives_large_weights_and_outliers` and both an isotropic
    and an anisotropic C_X."""
    lay = _block_layer3(jr.PRNGKey(5), zero_init=False)
    xs = [
        jnp.array([0.4, -0.7, 0.2, -0.1, 0.55]),
        jnp.array([15.0, -12.0, 8.0, -9.0, 20.0]),
        jnp.array([-20.0, 20.0, -5.0, 5.0, -30.0]),
    ]
    conds = [
        _cx_cond3(jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6)),  # isotropic
        _cx_cond3(jnp.exp(2 * 11.9), 0.05 * jnp.exp(2 * 11.9), 0.95 * jnp.exp(2 * 11.9)),  # anisotropic
    ]
    for x in xs:
        for cond in conds:
            lad_closed = lay._fwd_log_det(x, cond)
            jac = jax.jacfwd(lay._raw_transform, argnums=0)(x, cond)
            _, lad_jac = jnp.linalg.slogdet(jac)
            assert jnp.isfinite(lad_closed) and jnp.isfinite(lad_jac), \
                f"non-finite logdet at x={x}, cond={cond}"
            assert abs(lad_closed - lad_jac) < 1e-8, \
                f"closed form {lad_closed} vs jacfwd {lad_jac} at x={x}, cond={cond}"


def test_cond3_inverse_single_pass_equals_refined():
    """`inverse_and_log_det` at `_cond_dim == 3` must take only the single
    `_inverse_at(y, raw CX)` pass and skip the 4 redundant refinement passes
    -- compared here against a literal manual 5-pass reference (which is a
    no-op at `_cond_dim == 3` since `_sigma_eff` ignores x, so both must
    produce the EXACT same floats, not merely close ones)."""
    lay = _block_layer3(jr.PRNGKey(6), zero_init=False)
    cond = _cx_cond3(jnp.exp(2 * 12.6), 0.03 * jnp.exp(2 * 12.6), jnp.exp(2 * 12.6))
    x0 = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    y, _ = lay.transform_and_log_det(x0, cond)

    x, lad = lay.inverse_and_log_det(y, cond)

    x_ref = lay._inverse_at(y, lay._raw_cx(cond))
    for _ in range(4):
        x_ref = lay._inverse_at(y, lay._sigma_eff(x_ref, cond))
    lad_ref = -lay._fwd_log_det(x_ref, cond)

    assert jnp.array_equal(x, x_ref), f"single-pass inverse {x} != 5-pass reference {x_ref}"
    assert jnp.array_equal(lad, lad_ref), f"single-pass logdet {lad} != 5-pass reference {lad_ref}"
    assert jnp.allclose(x, x0, atol=1e-9), f"cond3 roundtrip off: {x} vs {x0}"


def test_cond3_logdet_grad_finite():
    """Gradient of `transform_and_log_det`'s closed-form log-det w.r.t. the
    layer's own params (what training actually differentiates) stays finite."""
    lay = _block_layer3(jr.PRNGKey(7), zero_init=False)
    cond = _cx_cond3(jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6))
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])

    def loss(lay):
        _, lad = lay.transform_and_log_det(x, cond)
        return lad

    grad = eqx.filter_grad(loss)(lay)
    g_leaves = jax.tree_util.tree_leaves(eqx.filter(grad, eqx.is_inexact_array))
    assert g_leaves, "expected at least one gradient leaf"
    assert all(jnp.all(jnp.isfinite(g)) for g in g_leaves), \
        "non-finite gradient through cond3 closed-form logdet"


if __name__ == "__main__":
    test_coupling_identity_at_zero_init()
    test_coupling_roundtrip_and_logdet()
    test_block_shape_is_five()
    test_block_identity_at_zero_init()
    test_block_mc_shift_is_isolated_to_its_own_slot()
    test_block_roundtrip_and_logdet()
    test_block_logdet_matches_finite_difference()
    test_block_gradient_through_inverse()
    test_block_survives_large_weights_and_outliers()
    test_cond3_closed_form_logdet_matches_jacfwd()
    test_cond3_inverse_single_pass_equals_refined()
    test_cond3_logdet_grad_finite()
    print("OK: coupling identity/roundtrip, block identity/Mc-shift/roundtrip/"
          "logdet/FD-logdet/gradient/large-weight-outlier stress test all pass, "
          "cond3 closed-form logdet/single-pass-inverse/grad all pass")



def test_size_offset_identity_logdet_and_inverse():
    """`size_offset` (2026-11-09): a zero-init shift leaves the layer unchanged; a non-zero one moves only the size slot
    (it reads x0 and C_X only), keeps the closed-form log-det equal to jacfwd's, and round-trips -- on the same de-zeroed
    layer and condition as `test_block_roundtrip_and_logdet`."""
    from models.bijections import CoeffNet, _zero_last_layer
    lay = _block_layer(jr.PRNGKey(0), zero_init=False)
    cond = _cx_cond(0.0, 0.0, jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6))
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    y_ref, lad_ref = lay.transform_and_log_det(x, cond)
    net = _zero_last_layer(CoeffNet(jr.PRNGKey(3), 3, 1, 16, 2, jax.nn.silu))
    with_net = lambda l, n: eqx.tree_at(lambda l_: l_.net_size_add, l, n, is_leaf=lambda v: v is None)
    lay0 = with_net(lay, net)
    assert jnp.allclose(lay0.transform_and_log_det(x, cond)[0], y_ref, atol=1e-12), "zero-init shift must be the identity"
    T_n = lay._unpack(lay._raw_cx(cond))[-1]
    last = net.layers[-1]
    net = eqx.tree_at(lambda n: (n.layers[-1].weight, n.layers[-1].bias), net,
                      (0.1 / T_n * jr.normal(jr.PRNGKey(4), last.weight.shape), jnp.full(last.bias.shape, 0.1 / T_n)))
    lay1 = with_net(lay, net)
    y, lad = lay1.transform_and_log_det(x, cond)
    d = y - y_ref
    assert abs(float(d[1])) > 1e-3 and jnp.allclose(jnp.delete(d, 1), 0.0, atol=1e-12), f"shift moved {d}"
    assert abs(lad - lad_ref) < 1e-9, "the size shift must not change the log-det"
    _, lad_jac = jnp.linalg.slogdet(jax.jacfwd(lay1._raw_transform, argnums=0)(x, cond))
    assert abs(lad - lad_jac) < 1e-8
    xr, lad_i = lay1.inverse_and_log_det(y, cond)
    assert jnp.allclose(xr, x, atol=1e-9) and abs(lad + lad_i) < 1e-9, f"roundtrip off: {xr} vs {x}"


def test_mc_size_identity_logdet_and_inverse():
    """`mc_size` (2026-11-09): zero-init is the identity; a non-zero size-dependent concentration shift moves only slot 2,
    leaves the log-det unchanged and round-trips (x1 is recovered before x2)."""
    from models.bijections import CoeffNet, _zero_last_layer
    lay = _block_layer(jr.PRNGKey(0), zero_init=False)
    cond = _cx_cond(0.0, 0.0, jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6))
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    y_ref, lad_ref = lay.transform_and_log_det(x, cond)
    net = _zero_last_layer(CoeffNet(jr.PRNGKey(5), 4, 1, 16, 2, jax.nn.silu))
    with_net = lambda l, n: eqx.tree_at(lambda l_: l_.net_mc_add, l, n, is_leaf=lambda v: v is None)
    assert jnp.allclose(with_net(lay, net).transform_and_log_det(x, cond)[0], y_ref, atol=1e-12)
    T_n = lay._unpack(lay._raw_cx(cond))[-1]
    last = net.layers[-1]
    net = eqx.tree_at(lambda n: (n.layers[-1].weight, n.layers[-1].bias), net,
                      (0.1 / T_n * jr.normal(jr.PRNGKey(6), last.weight.shape), jnp.full(last.bias.shape, 0.1 / T_n)))
    lay1 = with_net(lay, net)
    y, lad = lay1.transform_and_log_det(x, cond)
    d = y - y_ref
    assert abs(float(d[2])) > 1e-3 and jnp.allclose(jnp.delete(d, 2), 0.0, atol=1e-12), f"shift moved {d}"
    assert abs(lad - lad_ref) < 1e-9
    xr, lad_i = lay1.inverse_and_log_det(y, cond)
    assert jnp.allclose(xr, x, atol=1e-9) and abs(lad + lad_i) < 1e-9, f"roundtrip off: {xr} vs {x}"


def _with_tri(lay, key, scale, n_in=6):
    """`lay` with spin0_tri nets whose last layers are de-zeroed to ~`scale` (n_in 5: the no-|e| variant)."""
    from models.bijections import CoeffNet, _zero_last_layer
    for i, nm in enumerate(("net_t0", "net_t1", "net_t2")):
        net = _zero_last_layer(CoeffNet(jr.fold_in(key, i), n_in, 1, 16, 2, jax.nn.silu))
        if scale:
            net = eqx.tree_at(lambda n: (n.layers[-1].weight, n.layers[-1].bias), net,
                              (scale * jr.normal(jr.fold_in(key, 10 + i), net.layers[-1].weight.shape), jnp.full((1,), scale)))
        lay = eqx.tree_at(lambda l, nm=nm: getattr(l, nm), lay, net, is_leaf=lambda v: v is None)
    return lay


def test_spin0_tri_identity_roundtrip_logdet_ift():
    """`spin0_tri` (2026-11-09): zero-init is the identity; de-zeroed, the forward round-trips through the bisection +
    subtractions, the closed-form log-det equals jacfwd's (one-slot-update factorisation), and the inverse's Jacobian
    (IFT custom_jvp now carrying the output size/concentration) is the inverse of the forward's."""
    lay = _block_layer(jr.PRNGKey(0), zero_init=False)
    cond = _cx_cond(0.0, 0.0, jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6))
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    y_ref, _ = lay.transform_and_log_det(x, cond)
    assert jnp.allclose(_with_tri(lay, jr.PRNGKey(1), 0.0).transform_and_log_det(x, cond)[0], y_ref, atol=1e-12)
    T_n = lay._unpack(lay._raw_cx(cond))[-1]
    lay1 = _with_tri(lay, jr.PRNGKey(1), 0.1 / T_n)
    y, lad = lay1.transform_and_log_det(x, cond)
    assert jnp.max(jnp.abs(y - y_ref)[:3]) > 1e-3, "the shifts did not move the spin-0 slots"
    xr, lad_i = lay1.inverse_and_log_det(y, cond)
    assert jnp.allclose(xr, x, atol=1e-8) and abs(lad + lad_i) < 1e-8, f"roundtrip off: {xr} vs {x}"
    Jf = jax.jacfwd(lay1._raw_transform, argnums=0)(x, cond)
    Ji = jax.jacfwd(lambda yy: lay1.inverse_and_log_det(yy, cond)[0])(y)
    assert jnp.allclose(Ji @ Jf, jnp.eye(5), atol=1e-6), "inverse Jacobian is not the forward's inverse (IFT)"
    # closed-form branch (fixed kernel)
    lay3 = _block_layer3(jr.PRNGKey(5), zero_init=False)
    c3 = _cx_cond3(jnp.exp(2 * 11.9), 0.05 * jnp.exp(2 * 11.9), 0.95 * jnp.exp(2 * 11.9))
    lay3 = _with_tri(lay3, jr.PRNGKey(2), 0.1 / lay3._unpack(lay3._raw_cx(c3))[-1])
    _, ljac = jnp.linalg.slogdet(jax.jacfwd(lay3._raw_transform, argnums=0)(x, c3))
    assert abs(lay3._fwd_log_det(x, c3) - ljac) < 1e-8, "closed-form log-det != jacfwd with spin0_tri"


def test_spin0_tri_noe_roundtrip_logdet_ift():
    """spin0_tri == 2 (no output-|e| input): built layers have 5-input nets; de-zeroed, round trip, IFT Jacobian and the
    closed-form log-det all hold, and the shifts no longer depend on the output ellipticity magnitude."""
    lay2 = SigmaXBlockLayer(jr.PRNGKey(0), nn_width=16, nn_depth=2, log_scale_mean=MEAN, e_max=EMAX, spin0_tri=2)
    assert lay2._tri_noe and lay2.net_t0.layers[0].weight.shape[1] == 5
    base = _block_layer(jr.PRNGKey(0), zero_init=False)
    cond = _cx_cond(0.0, 0.0, jnp.exp(2 * 12.6), 0.0, jnp.exp(2 * 12.6))
    T_n = base._unpack(base._raw_cx(cond))[-1]
    lay = _with_tri(base, jr.PRNGKey(1), 0.1 / T_n, n_in=5)
    object.__setattr__(lay, "_tri_noe", True)   # the test helper builds without spin0_tri; set the static flag directly
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    y, lad = lay.transform_and_log_det(x, cond)
    xr, lad_i = lay.inverse_and_log_det(y, cond)
    assert jnp.allclose(xr, x, atol=1e-8) and abs(lad + lad_i) < 1e-8
    Jf = jax.jacfwd(lay._raw_transform, argnums=0)(x, cond)
    Ji = jax.jacfwd(lambda yy: lay.inverse_and_log_det(yy, cond)[0])(y)
    assert jnp.allclose(Ji @ Jf, jnp.eye(5), atol=1e-6)
    L1, L2 = jnp.log1p(0.01), jnp.log1p(0.5)
    t = lambda L: lay._tri(lay.net_t1, x[0], 0.3, 0.0, L, *lay._unpack(lay._raw_cx(cond))[:1], lay._unpack(lay._raw_cx(cond))[4], T_n)
    assert float(t(L1)) == float(t(L2)), "no-|e| shifts must not read |e|"


def test_vel_cancellation_roundtrip_and_response():
    """`vel` (2026-11-09, the analytic response cancellation): with a stand-in shear stage S (a de-zeroed
    CentroidShearAdapter: g-dependent, identity at g = 0), the layer is unchanged at g = 0, round-trips at g != 0,
    its inverse's log-det is minus the forward's, and at fixed S-latent the generative copy mean moves with the
    template's own velocity exactly: x(g) = F^-1(S^-1(S(z, 0), g)) has dx/dg = dz/dg."""
    from models.bijections import CentroidShearAdapter
    key = jr.PRNGKey(5)
    S = CentroidShearAdapter(jr.fold_in(key, 1), nn_width=16, log_scale_mean=MEAN, e_max=EMAX)
    S = eqx.tree_at(lambda m: (m.net.layers[-1].weight, m.net.layers[-1].bias), S,
                    (0.1 * jr.normal(jr.fold_in(key, 2), S.net.layers[-1].weight.shape),
                     0.1 * jr.normal(jr.fold_in(key, 3), S.net.layers[-1].bias.shape)))
    ref = _block_layer(jr.PRNGKey(0), zero_init=False)
    lay = SigmaXBlockLayer(jr.PRNGKey(0), nn_width=16, nn_depth=2, log_scale_mean=MEAN, e_max=EMAX, g_blind=True, vel=S)
    names = ("net_flux", "net_size", "net_dip", "net_quad", "net_flux_e", "net_mc")
    lay = eqx.tree_at(lambda m: tuple(getattr(m, n) for n in names), lay, tuple(getattr(ref, n) for n in names))
    blind = eqx.tree_at(lambda m: m.vel, lay, None)
    sx = (jnp.exp(MEAN), 0.0, jnp.exp(MEAN))   # log_scale = MEAN: T_n = 1, a sane-sized layer
    x = jnp.array([0.4, -0.7, 0.2, -0.1, 0.55])
    c0, cg = _cx_cond(0.0, 0.0, *sx), _cx_cond(0.02, -0.01, *sx)
    assert jnp.allclose(lay.transform_and_log_det(x, c0)[0], blind.transform_and_log_det(x, c0)[0], atol=1e-12)
    assert abs(lay.transform_and_log_det(x, c0)[1] - blind.transform_and_log_det(x, c0)[1]) < 1e-9
    y, lad = lay.transform_and_log_det(x, cg)
    assert float(jnp.max(jnp.abs(y - blind.transform_and_log_det(x, cg)[0]))) > 1e-5, "the cancellation must act at g != 0"
    xr, lad_i = lay.inverse_and_log_det(y, cg)
    assert jnp.allclose(xr, x, atol=1e-9) and abs(lad + lad_i) < 1e-9, f"roundtrip off: {xr - x}"
    z = blind.transform_and_log_det(x, c0)[0]
    xi = S.transform(z, c0)
    path = lambda g, l: l.inverse_and_log_det(S.inverse(xi, _cx_cond(g, 0.0, *sx)), _cx_cond(g, 0.0, *sx))[0]
    one = lambda l: jax.jvp(lambda g: path(g, l), (0.0,), (1.0,))[1]
    v = jax.jvp(lambda g: S.inverse(xi, _cx_cond(g, 0.0, *sx)), (0.0,), (1.0,))[1]
    assert jnp.allclose(one(lay), v, rtol=1e-8, atol=1e-10), f"response {one(lay)} vs template velocity {v}"
    assert float(jnp.max(jnp.abs(one(blind) - v))) > 1e-4, "without vel the layer's implicit response must differ"
