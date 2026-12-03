import numpy as np

from azgo.net import PolicyValueNet, symmetries


def _batch(n, b, rng):
    x = (rng.random((b, n, n, 4)) > 0.5).astype(np.float64)
    pi = rng.random((b, n * n + 1))
    pi /= pi.sum(1, keepdims=True)
    z = rng.choice([-1.0, 1.0], size=b)
    return x, pi, z


def test_shapes():
    net = PolicyValueNet(n=5, filters=8, blocks=2)
    x = np.zeros((3, 5, 5, 4), np.float32)
    logits, v, _ = net.forward(x)
    assert logits.shape == (3, 26) and v.shape == (3,)
    probs, _ = net.predict(x)
    assert np.allclose(probs.sum(1), 1)


def test_gradient_check():
    """Compare backprop gradients against finite differences (float64)."""
    rng = np.random.default_rng(1)
    net = PolicyValueNet(n=4, filters=4, blocks=2, value_hidden=6, dtype=np.float64, seed=3)
    x, pi, z = _batch(4, 3, rng)
    _, grads = net.loss_and_grads(x, pi, z, l2=1e-3)
    eps = 1e-6
    for name, param in net.params.items():
        flat = param.reshape(-1)
        idxs = rng.choice(flat.size, size=min(5, flat.size), replace=False)
        for i in idxs:
            old = flat[i]
            flat[i] = old + eps
            lp = net.loss_and_grads(x, pi, z, l2=1e-3)[0]["loss"]
            flat[i] = old - eps
            lm = net.loss_and_grads(x, pi, z, l2=1e-3)[0]["loss"]
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[name].reshape(-1)[i]
            assert abs(num - ana) <= 1e-5 + 1e-4 * abs(num), (name, i, num, ana)


def test_training_reduces_loss():
    rng = np.random.default_rng(0)
    net = PolicyValueNet(n=5, filters=8, blocks=1)
    x, pi, z = _batch(5, 16, rng)
    first = net.loss_and_grads(x, pi, z)[0]["loss"]
    for _ in range(200):
        _, g = net.loss_and_grads(x, pi, z)
        net.adam_step(g, lr=3e-3)
    assert net.loss_and_grads(x, pi, z)[0]["loss"] < first * 0.8


def test_save_load(tmp_path):
    net = PolicyValueNet(n=5, filters=8, blocks=1, seed=4)
    path = str(tmp_path / "m.npz")
    net.save(path)
    net2 = PolicyValueNet.load(path)
    x = np.random.default_rng(0).random((2, 5, 5, 4)).astype(np.float32)
    assert np.allclose(net.forward(x)[0], net2.forward(x)[0])


def test_symmetries_preserve_mass():
    n = 5
    planes = np.random.default_rng(0).random((n, n, 4))
    pi = np.arange(n * n + 1, dtype=float)
    outs = list(symmetries(planes, pi, n))
    assert len(outs) == 8
    for p2, pi2 in outs:
        assert np.isclose(pi2.sum(), pi.sum()) and pi2[-1] == pi[-1]
        assert np.isclose(p2.sum(), planes.sum())


def test_heads_are_alive_and_learn_value():
    """Regression test for the 'dead head' bug of the first run: after a short
    amount of training the value output must vary across positions and fit a
    simple target (value = +1 if the player to move has more stones)."""
    rng = np.random.default_rng(0)
    n = 5
    x = np.zeros((256, n, n, 4), np.float32)
    own = rng.random((256, n, n)) < rng.random((256, 1, 1)) * 0.5
    opp = (rng.random((256, n, n)) < rng.random((256, 1, 1)) * 0.5) & ~own
    x[..., 0], x[..., 1], x[..., 2] = own, opp, ~(own | opp)
    z = np.where(own.sum((1, 2)) > opp.sum((1, 2)), 1.0, -1.0)
    pi = np.full((256, n * n + 1), 1.0 / (n * n + 1))
    net = PolicyValueNet(n=n, filters=16, blocks=2, seed=0)
    for _ in range(300):
        _, g = net.loss_and_grads(x, pi, z)
        net.adam_step(g, lr=2e-3)
    _, v, _ = net.forward(x)
    assert v.std() > 0.3
    assert ((v > 0) == (z > 0)).mean() > 0.85
