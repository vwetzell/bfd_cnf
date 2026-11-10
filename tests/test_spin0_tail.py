"""bulk.spin0_tail_penalty: zero inside the envelope, finite gradient on a runaway, and its spin-0-only shortcut
through the stack matches the full inverse (2026-10-31: a base corner ran to |u| ~ 1e4 and overflowed the chart)."""
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")

import bulk                                              # noqa: E402
from tests.test_bounded_chart import sample_moments      # noqa: E402


def _setup():
    m = np.asarray(sample_moments(20000), np.float64)   # the envelope of a realistic sample size
    flow = bulk.build_flow(jr.key(0), m)
    u = np.abs(np.asarray(jax.vmap(bulk.chart_of(flow).transform)(jnp.asarray(m))[:, :3]))
    return flow, jnp.asarray(2.0 * u.max(0))


def _blow_up(flow, v=50.0):
    """the first-sampled spin-0 layer's slot-1 loc pushed far out"""
    return eqx.tree_at(lambda f: f.bijection.bijection.bijections[-2].spin0.net_ls1.layers[-1].bias,
                       flow, replace=jnp.array([v, 0.0]))


def test_spin0_path_matches_full_inverse():
    flow, _ = _setup()
    flow = _blow_up(flow, 3.0)
    z = flow.base_dist.sample(jr.key(1), (256,))
    layers = flow.bijection.bijection.bijections[1:]
    y_full, y_s0 = z, z
    for L in reversed(layers):
        y_full = jax.vmap(L.inverse)(y_full)
        y_s0 = jax.vmap(L.spin0.inverse if isinstance(L, bulk.EquivariantAutoregressiveLayer) else L.inverse)(y_s0)
    np.testing.assert_allclose(np.asarray(y_s0[:, :3]), np.asarray(y_full[:, :3]), rtol=1e-5, atol=1e-5)


def test_zero_inside_positive_and_finite_on_a_runaway():
    flow, u_max = _setup()
    assert float(bulk.spin0_tail_penalty(flow, jr.key(2), 1024, 100.0 * u_max)) == 0.0   # exactly 0 inside U
    bad = _blow_up(flow)
    params, static = eqx.partition(bad, eqx.is_inexact_array)
    pen, g = jax.value_and_grad(lambda p: bulk.spin0_tail_penalty(eqx.combine(p, static), jr.key(2), 1024, u_max))(params)
    assert float(pen) > 0.1
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(g))
    gb = g.bijection.bijection.bijections[-2].spin0.net_ls1.layers[-1].bias
    assert float(gb[0]) > 0.0                  # descending the penalty pulls the loc back in
