"""train_loop.guard (2026-12-17): a no-op on finite steps (bit-identical), a skip on non-finite ones, and counted."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import train_loop


def _opt():
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-2))


def _run(opt, grads_seq, p0):
    """Jitted, as in every trainer (op-by-op eager vs a compiled branch differ by 1 ulp from fusion alone)."""
    @jax.jit
    def step(g, st, p):
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st
    p, st = p0, opt.init(p0)
    for g in grads_seq:
        p, st = step(g, st, p)
    return p, st


def _params():
    return {"a": jnp.arange(6.0).reshape(2, 3), "b": (jnp.ones(4), None)}


def _grads(n, seed=0):
    r = np.random.default_rng(seed)
    return [{"a": jnp.asarray(r.normal(size=(2, 3)) * 10 ** r.uniform(-3, 6)), "b": (jnp.asarray(r.normal(size=4)), None)}
            for _ in range(n)]


def test_finite_steps_are_bit_identical():
    gs = _grads(200)
    p_ref, _ = _run(_opt(), gs, _params())
    p_g, st = _run(train_loop.guard(_opt()), gs, _params())
    for a, b in zip(jax.tree.leaves(p_ref), jax.tree.leaves(p_g)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert train_loop.skipped_steps((p_g, st)) == 0


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_nonfinite_step_is_skipped_and_counted(bad):
    gs = _grads(50)
    bad_g = {"a": gs[0]["a"].at[1, 2].set(bad), "b": gs[0]["b"]}
    p_ref, _ = _run(train_loop.guard(_opt()), gs, _params())
    p_g, st = _run(train_loop.guard(_opt()), gs[:20] + [bad_g] + gs[20:], _params())
    for a, b in zip(jax.tree.leaves(p_ref), jax.tree.leaves(p_g)):   # the skipped step left params AND Adam moments untouched
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert train_loop.skipped_steps(("x", [st], {"k": 1})) == 1


def test_fit_fails_past_the_budget():
    opt = train_loop.guard(_opt(), max_consecutive=10 ** 6)
    p0 = _params()
    bad = jax.tree.map(lambda x: jnp.full_like(x, jnp.nan), _grads(1)[0])

    def run_chunk(carry, mult, n):
        p, st = carry
        for _ in range(n):
            u, st = opt.update(bad, st, p); p = optax.apply_updates(p, u)
        return (p, st), None

    with pytest.raises(RuntimeError, match="guard"):
        train_loop.fit(run_chunk, (p0, opt.init(p0)), lambda c: c[0], lambda p: np.zeros(10), chunk=20, check_every=20)
