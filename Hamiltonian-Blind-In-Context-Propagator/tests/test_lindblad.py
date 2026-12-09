"""Open-system generator: closed limit and comparison with the exact Lindblad superoperator."""
import numpy as np
import scipy.linalg

from data import physics
from data.generate import sample_system, simulate
from data.lindblad import simulate_open_batch
from eval.metrics import open_metrics


def test_log_uniform_rates_keep_systems_and_range():
    a = simulate_open_batch(3, 2, 0.1, "tfim", [1, 2, 3, 4], (0.1, 1.0), (0.1, 1.0), sub=1)
    b = simulate_open_batch(3, 2, 0.1, "tfim", [1, 2, 3, 4], (0.1, 1.0), (0.1, 1.0), sub=1, log=True)
    assert np.allclose(a[0][:, 0], b[0][:, 0])                                   # same initial states
    assert all(np.allclose(x[0], y[0]) for x, y in zip(a[2], b[2]))              # same couplings
    assert all(0.1 <= m[3] <= 1 and 0.1 <= m[4] <= 1 for m in b[2])
    assert any(abs(m[3] - x[3]) > 1e-3 for m, x in zip(b[2], a[2]))


def test_open_metrics_components_bands_revivals():
    rng = np.random.default_rng(0)
    N, H, n = 6, 20, 3
    tn = rng.normal(size=(N, 1, n, 3)) + np.exp(-np.arange(H) / 4)[None, :, None, None] * rng.normal(size=(N, 1, n, 3))
    g1, gp = np.linspace(0.1, 1, N), np.full(N, 0.2)
    exact = open_metrics(tn, tn, g1, gp)
    assert max(exact["rel_rmse_z"] + exact["rel_rmse_xy"]) == 0 and exact["revival_pred"] == exact["revival_true"]
    assert len(exact["band_g2"]) == 4 and all(len(c) == H for c in exact["band_rel_rmse_n"])
    pn = tn.copy()
    pn[:, 12:, :, 0] += 0.5                                     # X drifts away late: a spurious revival, Z untouched
    m = open_metrics(pn, tn, g1, gp)
    assert max(m["rel_rmse_z"]) == 0 and m["rel_rmse_xy"][-1] > 0 and m["revival_pred"] > m["revival_true"] + 0.2


def test_open_metrics_in_model_and_baseline_evaluation(tiny_cfg, tmp_path):
    import copy

    import torch

    from data.lindblad import generate_open_file
    from eval.baselines import run_baselines
    from eval.metrics import evaluate_model
    from model.propagator import Propagator
    p = str(tmp_path / "open.h5")
    generate_open_file(p, 4, 6, 40, 0.1, "tfim", 3, (0.1, 1.0), (0.1, 1.0), sub=1, verbose=False, log=True)
    cfg = copy.deepcopy(tiny_cfg)
    cfg["model"].update(use_S=True, bf16=False)
    torch.manual_seed(0)
    r = evaluate_model(Propagator(cfg).eval(), p, [8], 12, torch.device("cpu"), batch_size=4, block=6)[8]
    b = run_baselines(p, ["persistence"], [8], 12, verbose=False)["persistence"][8]
    for x in (r, b):
        assert len(x["rel_rmse_z"]) == 12 and len(x["band_rel_rmse_n"]) == 3 and np.isfinite(x["revival_pred"])
    assert "S_F_corr_g1" in r and b["revival_true"] == r["revival_true"]


def test_closed_limit_matches_pure_state_evolution():
    n, L, dt, seed = 4, 12, 0.1, 5
    node, edge, _ = simulate_open_batch(n, L, dt, "tfim", [seed], (0.0, 0.0), (0.0, 0.0), sub=2)
    tr = simulate(n, L, dt, "tfim", seed, check=False)
    assert np.allclose(node[0], tr.node, atol=1e-5) and np.allclose(edge[0], tr.edge, atol=1e-5)


def test_matches_exact_lindblad():
    """n = 3: Strang splitting (4 substeps) against expm of the 64 x 64 superoperator."""
    n, L, dt, seed, g = 3, 20, 0.1, 9, (0.05, 0.08)
    node, edge, meta = simulate_open_batch(n, L, dt, "tfim", [seed], g, g, sub=4)
    rng = np.random.default_rng(seed)
    terms = sample_system(n, "tfim", rng)[0]
    psi = physics.random_product_state(n, rng)
    g1, gp = meta[0][3], meta[0][4]
    H = physics.build_hamiltonian(n, terms).toarray()
    D, I2 = 2 ** n, np.eye(2)
    sm = np.array([[0, 1], [0, 0]])                     # |0><1|: |1> -> |0>
    op = lambda o, q: np.kron(np.kron(np.eye(2 ** q), o), np.eye(2 ** (n - q - 1)))
    Ls = [np.sqrt(g1) * op(sm, q) for q in range(n)] + [np.sqrt(gp / 2) * op(physics.SZ, q) for q in range(n)]
    Id = np.eye(D)
    sup = -1j * (np.kron(H, Id) - np.kron(Id, H.T))     # row-major vec: vec(A X B) = (A kron B^T) vec(X)
    for Lk in Ls:
        LdL = Lk.conj().T @ Lk
        sup += np.kron(Lk, Lk.conj()) - 0.5 * np.kron(LdL, Id) - 0.5 * np.kron(Id, LdL.T)
    P = scipy.linalg.expm(sup * dt)
    rho = np.outer(psi, psi.conj()).reshape(-1)
    for t in range(1, L):
        rho = P @ rho
    r = rho.reshape(D, D)
    zz = np.trace(r @ op(physics.SZ, 0) @ op(physics.SZ, 2)).real
    z1 = np.trace(r @ op(physics.SZ, 1)).real
    x0 = np.trace(r @ op(physics.SX, 0)).real
    assert abs(node[0, -1, 1, 2] - z1) < 1e-4 and abs(node[0, -1, 0, 0] - x0) < 1e-4 and abs(edge[0, -1, 0, 2, 8] - zz) < 1e-4
