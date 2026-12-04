"""Open-system generator: closed limit and comparison with the exact Lindblad superoperator."""
import numpy as np
import scipy.linalg

from data import physics
from data.generate import sample_system, simulate
from data.lindblad import simulate_open_batch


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
