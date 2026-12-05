"""Step 7 of the implementation plan: metrics and baselines."""
import numpy as np

from data.generate import simulate
from eval.baselines import estimate_tfim, flatten_obs, run_baselines, unflatten_obs
from eval.metrics import auroc, k_star


def test_oracle_is_exact(tiny_h5):
    res = run_baselines(tiny_h5, ["oracle"], [10, 20], 16, max_traj=3, verbose=False)
    for r in res["oracle"].values():
        assert max(r["rmse_n"]) < 1e-6 and max(r["rmse_e"]) < 1e-6


def test_flatten_roundtrip(tiny_h5):
    tr = simulate(5, 4, 0.1, "tfim", 0)
    n2, e2 = unflatten_obs(flatten_obs(tr.node, tr.edge), 5)
    assert np.array_equal(n2, tr.node) and np.array_equal(e2, tr.edge)
    assert flatten_obs(tr.node, tr.edge).shape[-1] == 3 * 5 + 9 * 10


def test_hl_recovers_parameters_small_dt():
    tr = simulate(5, 40, 0.01, "tfim", 2)
    J, h = estimate_tfim(tr.node, tr.edge, 0.01, l1=0.0)
    assert np.abs(J - tr.J).max() < 0.05 and np.abs(h - tr.h).max() < 0.05


def test_metric_helpers():
    assert k_star(np.array([0.01, 0.02, 0.06, 0.01])) == 2
    assert k_star(np.array([0.1])) == 0
    assert auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75


def test_parameter_sets_and_dmd_lib(tmp_path, monkeypatch):
    import h5py
    from data.generate import generate_file
    from eval.baselines import dmd_lib, fit_dmd_lib
    tr, te = str(tmp_path / "tr.h5"), str(tmp_path / "te.h5")
    generate_file(tr, n=4, ntraj=60, L=160, dt=0.1, family="tfim", seed=1, verbose=False, n_sets=3, set_seed=5)
    generate_file(te, n=4, ntraj=3, L=40, dt=0.1, family="tfim", seed=2, verbose=False, n_sets=3, set_seed=5)
    with h5py.File(tr) as f, h5py.File(te) as g:
        assert np.array_equal(f["h"][0], f["h"][3]) and not np.array_equal(f["h"][0], f["h"][1])
        assert np.array_equal(f["h"][:3], g["h"][:3])                        # same set_seed: same Hamiltonians
        assert not np.allclose(f["node"][0, 0], g["node"][0, 0])             # ...but new initial states
        node, edge = g["node"][0], g["edge"][0]
    lib = str(tmp_path / "lib.npy")
    fit_dmd_lib(tr, lib)
    monkeypatch.setenv("HBICP_DMD_LIB", lib)
    pn, _ = dmd_lib(node[:9], edge[:9], 30)
    # the 1- and 2-body observables are not closed across initial states, so even the right operator
    # drifts; only the first step is tight
    assert np.isfinite(pn).all() and np.abs(pn[0] - node[9]).max() < 0.05


def test_dlinear_recovers_shared_linear_recurrence(tmp_path, monkeypatch):
    """Series obeying one channel-shared recurrence (damped cosine, same frequency and decay, any amplitude
    and phase): the global DLinear fit forecasts them exactly; decomposition = identity when summed."""
    import torch
    from eval.dlinear import Stats, decomp_matrix, dlinear, solve
    L, H = 9, 6
    D = decomp_matrix(L)
    assert np.allclose(D[:L] + D[L:], np.eye(L))
    rng = np.random.default_rng(0)
    t = np.arange(40)
    x = lambda a, ph: a * np.exp(-0.05 * t) * np.cos(0.7 * t + ph)
    st = Stats()
    st.add(torch.tensor(np.stack([x(*rng.normal(size=2)) for _ in range(30)])), torch.tensor(D), H)
    W = solve(st.G, st.B, 1e-12).numpy()
    np.savez(tmp_path / "w.npz", W9=W)
    monkeypatch.setenv("HBICP_DLINEAR", str(tmp_path / "w.npz"))
    n = 3   # every observable of a 3-qubit frame follows its own damped cosine
    M = 3 * n + 9 * n * (n - 1) // 2
    ser = np.stack([x(*rng.normal(size=2)) for _ in range(M)], 1)            # (40, M)
    from eval.baselines import unflatten_obs
    node, edge = unflatten_obs(ser, n)
    pn, pe = dlinear(node[:L], edge[:L], H)
    assert np.allclose(pn, node[L: L + H], atol=1e-4) and np.allclose(pe, edge[L: L + H], atol=1e-4)


def test_dlinear_by_set_uses_each_hamiltonians_own_map(tmp_path, monkeypatch):
    """Two fixed 'Hamiltonians' (set_id 0, 1) with different shared recurrences: fit_by_set learns one map each,
    dlinear_set forecasts a new trajectory with its own map exactly, and not with the other one."""
    import h5py
    from eval.baselines import unflatten_obs
    from eval.dlinear import dlinear_set, fit_by_set
    n, L, H, Lt = 2, 9, 6, 40
    M = 3 * n + 9 * n * (n - 1) // 2
    rng = np.random.default_rng(1)
    t = np.arange(Lt)
    w = (0.7, 1.3)
    traj = lambda s: unflatten_obs(np.stack([a * np.exp(-0.05 * t) * np.cos(w[s] * t + ph) for a, ph in rng.normal(size=(M, 2))], 1), n)
    sid = np.arange(10) % 2
    nodes, edges = zip(*(traj(s) for s in sid))
    with h5py.File(tmp_path / "train.h5", "w") as f:
        f["node"], f["edge"], f["set_id"] = np.stack(nodes), np.stack(edges), sid.astype("i4")
    np.savez(tmp_path / "w.npz", **fit_by_set(str(tmp_path / "train.h5"), [L - 1], H, holdout=0.4, lams=(1e-12, 1e-3)))
    monkeypatch.setenv("HBICP_DLINEAR_SET", str(tmp_path / "w.npz"))
    node, edge = traj(1)
    pn, pe = dlinear_set(node[:L], edge[:L], H, set_id=1)
    assert np.allclose(pn, node[L: L + H], atol=1e-4) and np.allclose(pe, edge[L: L + H], atol=1e-4)
    assert not np.allclose(dlinear_set(node[:L], edge[:L], H, set_id=0)[0], node[L: L + H], atol=1e-2)


def test_ar_shared_recovers_shared_recurrence():
    """Every channel a damped cosine with the same frequency and decay (any amplitude and phase): the shared
    AR(p >= 2) fitted on the context alone forecasts them exactly, centred or not."""
    from eval.baselines import ar_shared, unflatten_obs
    rng = np.random.default_rng(1)
    n, T, H = 3, 16, 10
    M = 3 * n + 9 * n * (n - 1) // 2
    t = np.arange(T + 1 + H)[:, None]
    a, ph = rng.normal(size=M), rng.normal(size=M)
    node, edge = unflatten_obs(a * np.exp(-0.05 * t) * np.cos(0.7 * t + ph), n)
    for frac, center in ((0.25, False), (0.5, False), (1.0, False)):
        pn, pe = ar_shared(node[: T + 1], edge[: T + 1], H, frac=frac, center=center, lam=1e-12)
        assert np.allclose(pn, node[T + 1:], atol=1e-4) and np.allclose(pe, edge[T + 1:], atol=1e-4), frac
