"""Open-system trajectories: the Hamiltonians and initial states of data.generate (same seeds = same H and psi_0)
plus local Lindblad dissipation on every qubit, amplitude damping L = sqrt(g1) s^- (|1> -> |0>, Z|0> = +|0>) and
dephasing L = sqrt(gphi / 2) Z, with rates drawn per trajectory (unknown to the model, like H).

The 2^n x 2^n density matrix is evolved on the GPU by Strang splitting with `sub` substeps per dt:
rho <- C(d/2) U_d rho U_d^+ C(d/2), d = dt / sub, U_d = exp(-i H d) (dense, from eigh), C = exact product of the
single-qubit channels (they commute across qubits; on one qubit rho11 *= e^{-g1 t}, rho00 += (1 - e^{-g1 t}) rho11,
rho01 *= e^{-(g1/2 + gphi) t}). Every factor is CPTP, so rho stays a state.

    python -m data.lindblad --n 10 --ntraj 500 --L_traj 192 --seed 13 --out datasets/n10diss/test.h5
"""
from __future__ import annotations

import argparse
import os
import time

import h5py
import numpy as np
import torch

from data import physics
from data.generate import sample_system, traj_seed


def apply_channel(rho: torch.Tensor, n: int, p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """In place on rho (B, D, D): amplitude damping with probability p and coherence factor c, (B,) each, on every qubit."""
    B = rho.shape[0]
    p, c = p.view(B, 1, 1, 1, 1), c.view(B, 1, 1, 1, 1)
    for q in range(n):  # qubit 0 = most significant bit, as in data.physics
        x = rho.view(B, 2 ** q, 2, 2 ** (n - q - 1), 2 ** q, 2, 2 ** (n - q - 1))
        x[:, :, 0, :, :, 0] += p * x[:, :, 1, :, :, 1]
        x[:, :, 1, :, :, 1] *= 1 - p
        x[:, :, 0, :, :, 1] *= c
        x[:, :, 1, :, :, 0] *= c
    return rho


_P16 = {}


def observables_rho(rho: torch.Tensor, n: int):
    """rho (B, D, D) -> node (B, n, 3), edge (B, n, n, 9) float64 numpy, same layout as physics.observables."""
    B = rho.shape[0]
    key = (rho.device, rho.dtype)
    if key not in _P16:
        ps = (physics.SI,) + physics.PAULIS
        _P16[key] = torch.tensor(np.stack([np.kron(a, b) for a in ps for b in ps]), dtype=rho.dtype, device=rho.device)
    P16 = _P16[key]                                                       # (16, 4, 4): index 4a + b, a,b in I X Y Z
    t = rho.reshape(B, *([2] * (2 * n)))
    node, edge = np.zeros((B, n, 3)), np.zeros((B, n, n, 9))
    for i in range(n):
        for j in range(i + 1, n):
            rest = [q for q in range(n) if q not in (i, j)]
            x = t.permute(0, *[1 + q for q in rest], *[1 + n + q for q in rest], 1 + i, 1 + j, 1 + n + i, 1 + n + j)
            r = x.reshape(B, 2 ** (n - 2), 2 ** (n - 2), 4, 4).diagonal(dim1=1, dim2=2).sum(-1)   # (B, 4, 4)
            ev = torch.einsum("bpq,cqp->bc", r, P16).real.view(B, 4, 4).cpu().numpy()          # <P_a (x) P_b>
            edge[:, i, j] = ev[:, 1:, 1:].reshape(B, 9)
            edge[:, j, i] = ev[:, 1:, 1:].transpose(0, 2, 1).reshape(B, 9)
            if j == i + 1:
                node[:, i] = ev[:, 1:, 0]
                node[:, j] = ev[:, 0, 1:]
    return node, edge


def simulate_open_batch(n, L, dt, family, seeds, g1_range, gphi_range, sub=4, device="cpu", dtype=torch.complex128,
                        log=False):
    """Trajectories of the given seeds, evolved together. Returns node (B, L, n, 3), edge (B, L, n, n, 9) float32 and
    the metadata (J, h, adj, g1, gphi) per trajectory. log: rates log-uniform in their ranges (else uniform)."""
    B, D = len(seeds), 2 ** n
    Us, psis, meta = [], [], []
    draw = (lambda rng, r: float(np.exp(rng.uniform(*np.log(r))))) if log else (lambda rng, r: rng.uniform(*r))
    for s in seeds:
        rng = np.random.default_rng(int(s))          # same draws as data.generate.simulate: H, then psi_0, then rates
        terms, J, h, adj = sample_system(n, family, rng)
        psis.append(physics.random_product_state(n, rng))
        g1, gp = draw(rng, g1_range), draw(rng, gphi_range)
        H = torch.tensor(physics.build_hamiltonian(n, terms).toarray(), dtype=dtype, device=device)
        w, V = torch.linalg.eigh(H)
        Us.append((V * torch.exp(-1j * w * (dt / sub))) @ V.conj().T)
        meta.append((J, h, adj, g1, gp))
    U = torch.stack(Us)
    Ud = U.conj().transpose(-1, -2)
    psi = torch.tensor(np.stack(psis), dtype=dtype, device=device)
    rho = psi[:, :, None] * psi.conj()[:, None, :]
    g1 = torch.tensor([m[3] for m in meta], device=device, dtype=torch.float64)
    gp = torch.tensor([m[4] for m in meta], device=device, dtype=torch.float64)
    half = dt / sub / 2
    p, c = (1 - torch.exp(-g1 * half)).to(dtype), torch.exp(-(g1 / 2 + gp) * half).to(dtype)
    node, edge = np.zeros((B, L, n, 3), np.float32), np.zeros((B, L, n, n, 9), np.float32)
    for t in range(L):
        if t:
            for _ in range(sub):
                rho = apply_channel(U @ apply_channel(rho, n, p, c) @ Ud, n, p, c)
        node[:, t], edge[:, t] = observables_rho(rho, n)
    tr = torch.diagonal(rho, dim1=-2, dim2=-1).sum(-1)
    if (tr - 1).abs().max() > 1e-6 or (rho - rho.conj().transpose(-1, -2)).abs().max() > 1e-6:
        raise RuntimeError(f"seeds {seeds[0]}...: trace or hermiticity lost")
    return node, edge, meta


def generate_open_file(out, n, ntraj, L, dt, family, seed, g1_range=(0.01, 0.1), gphi_range=(0.01, 0.1), sub=4,
                       batch=8, device="cpu", verbose=True, log=False):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    seeds = [traj_seed(seed, k) for k in range(ntraj)]
    t0 = time.time()
    fam = f"{family}_lindblad"  # not a family of data.generate: the closed-system oracle baselines refuse the file
    with h5py.File(out, "w") as f:
        f.attrs.update(dict(n=n, L_traj=L, dt=dt, family=fam, base_seed=seed, ntraj=ntraj, n_sets=0, set_seed=0,
                            spec="propagator_spec v0.1 + Lindblad", init="product", families=fam,
                            dissipation="amplitude damping + dephasing", g1_range=g1_range, gphi_range=gphi_range, substeps=sub,
                            rates="log-uniform" if log else "uniform"))
        f.create_dataset("set_id", data=-np.ones(ntraj, "i4"))
        f.create_dataset("fam", data=np.array([fam] * ntraj, "S16"))
        dn = f.create_dataset("node", (ntraj, L, n, 3), "f4", chunks=(1, L, n, 3))
        de = f.create_dataset("edge", (ntraj, L, n, n, 9), "f4", chunks=(1, L, n, n, 9))
        f.create_dataset("dt", data=np.full(ntraj, dt, "f4"))
        f.create_dataset("seed", data=np.array(seeds, "i8"))
        ds = {k: f.create_dataset(k, shp, ty) for k, shp, ty in (("adj", (ntraj, n, n), "bool"), ("J", (ntraj, n, n), "f4"),
                                                                 ("h", (ntraj, n), "f4"), ("gamma1", (ntraj,), "f4"), ("gammaphi", (ntraj,), "f4"))}
        for k in range(0, ntraj, batch):
            node, edge, meta = simulate_open_batch(n, L, dt, family, seeds[k: k + batch], g1_range, gphi_range, sub, device, log=log)
            dn[k: k + len(meta)], de[k: k + len(meta)] = node, edge
            for b, (J, h, adj, g1, gp) in enumerate(meta):
                ds["adj"][k + b], ds["J"][k + b], ds["h"][k + b], ds["gamma1"][k + b], ds["gammaphi"][k + b] = adj, J, h, g1, gp
            if verbose:
                print(f"  {k + len(meta)}/{ntraj}  ({time.time() - t0:.1f}s)", flush=True)
    if verbose:
        print(f"wrote {out}  [{ntraj} traj, n={n}, L={L}, {time.time() - t0:.1f}s]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ntraj", type=int, required=True)
    ap.add_argument("--L_traj", type=int, default=161)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--family", default="tfim")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--g1", type=float, nargs=2, default=[0.01, 0.1], help="amplitude damping rate range")
    ap.add_argument("--gphi", type=float, nargs=2, default=[0.01, 0.1], help="dephasing rate range")
    ap.add_argument("--log_rates", action="store_true", help="rates log-uniform in their ranges (default uniform)")
    ap.add_argument("--sub", type=int, default=4, help="Strang substeps per dt")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    generate_open_file(a.out, a.n, a.ntraj, a.L_traj, a.dt, a.family, a.seed, tuple(a.g1), tuple(a.gphi), a.sub, a.batch, a.device,
                       log=a.log_rates)


if __name__ == "__main__":
    main()
