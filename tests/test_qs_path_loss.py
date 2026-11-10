"""shear.qs_path_loss on a population whose shear response is exact.

m ~ N(mu, Sigma) in 5-D, sheared by x = expm(g1 K1 + g2 K2) m, so p(x | g) = N(A mu, A Sigma A^T) in closed
form and each template's path is m + g_a K_a m + 1/2 g_a g_b sym(K_a K_b) m to second order.  A model with
perturbed generators has the SAME density at g = 0 and different Q, S -- so the loss difference must equal the
directly computed E_p[w |Q - Q*|^2] (and the S analogue), which tests the identity, the weight and the sign.
"""
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

import shear

jax.config.update("jax_enable_x64", True)
N = 100_000


def _setup():
    k = jr.split(jr.key(3), 6)
    mu = jr.normal(k[0], (5,))
    L = jr.normal(k[1], (5, 5)) * 0.3 + jnp.eye(5)
    sig = L @ L.T
    K = 0.5 * jr.normal(k[2], (2, 5, 5))
    J = 0.5 * jr.normal(k[3], (2, 5, 5))
    m = mu + jr.normal(k[4], (N, 5)) @ L.T
    D = jnp.einsum("aij,nj->nai", K, m)
    sym = lambda a, b: 0.5 * (K[a] @ K[b] + K[b] @ K[a])
    W = jnp.stack([m @ sym(0, 0).T, m @ sym(0, 1).T, m @ sym(1, 1).T], 1)
    return mu, sig, K, J, m, D, W


def _lp(mu, sig, K):
    def lp(x, g):
        A = jax.scipy.linalg.expm(jnp.einsum("a,aij->ij", g, K))
        return jax.scipy.stats.multivariate_normal.logpdf(x, A @ mu, A @ sig @ A.T)
    return lp


def test_loss_difference_is_the_weighted_squared_error():
    mu, sig, K, J, m, D, W = _setup()
    w = lambda x: jax.nn.sigmoid(x[0] - mu[0])            # a smooth weight of x alone
    true, model = _lp(mu, sig, K), _lp(mu, sig, K + 0.2 * J)
    loss = lambda lp: jax.vmap(lambda a, b, c: jnp.stack(shear.qs_path_loss(lp, a, b, c, w)))(m, D, W)
    d = np.asarray(loss(model) - loss(true))                # paired: same templates
    err = jax.vmap(lambda x: [jnp.stack([jnp.sum((qa - qb) ** 2), jnp.sum((sa - sb) ** 2)]) * w(x)
                              for (qa, sa), (qb, sb) in [(shear.qs_of(model, x), shear.qs_of(true, x))]][0])(m)
    err = np.asarray(err)
    for j, name in enumerate("QS"):
        diff = d[:, j] - err[:, j]
        se = diff.std() / np.sqrt(N)
        print(name, d[:, j].mean(), err[:, j].mean(), se)
        assert abs(diff.mean()) < 4 * se, f"{name}: loss difference {d[:, j].mean():.4g} vs E[w err^2] {err[:, j].mean():.4g}"
        assert err[:, j].mean() > 5 * se                    # the perturbation is resolved, so the test has teeth


def test_true_model_is_the_minimum_along_a_line():
    mu, sig, K, J, m, D, W = _setup()
    sub = slice(0, 20_000)
    tot = lambda e: np.asarray(jax.vmap(lambda a, b, c: jnp.stack(shear.qs_path_loss(_lp(mu, sig, K + e * J), a, b, c)))(
        m[sub], D[sub], W[sub])).mean(0)
    l0, lp_, lm = tot(0.0), tot(0.1), tot(-0.1)
    assert np.all(lp_ > l0) and np.all(lm > l0)


def test_random_direction_estimator_matches_the_full_loss():
    """qs_path_loss_uv with independent +-1 directions per template: same expectation as qs_path_loss."""
    mu, sig, K, J, m, D, W = _setup()
    w = lambda x: jax.nn.sigmoid(x[0] - mu[0])
    lp = _lp(mu, sig, K + 0.2 * J)
    u, v = jr.rademacher(jr.key(7), (2, N, 2), dtype=m.dtype)
    full = np.asarray(jax.vmap(lambda a, b, c: jnp.stack(shear.qs_path_loss(lp, a, b, c, w)))(m, D, W))
    rnd = np.asarray(jax.vmap(lambda a, b, c, uu, vv: jnp.stack(shear.qs_path_loss_uv(lp, a, b, c, uu, vv, w)))(m, D, W, u, v))
    q_only = np.asarray(jax.vmap(lambda a, b, c, uu, vv: shear.qs_path_loss_uv(lp, a, b, c, uu, vv, w, second=False)[0])(m, D, W, u, v))
    for j, name in enumerate("QS"):
        d = rnd[:, j] - full[:, j]
        se = d.std() / np.sqrt(N)
        print(name, full[:, j].mean(), rnd[:, j].mean(), se)
        assert abs(d.mean()) < 4 * se
    np.testing.assert_allclose(q_only, rnd[:, 0], rtol=1e-6, atol=1e-8)
