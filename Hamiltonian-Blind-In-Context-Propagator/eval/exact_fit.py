"""Exact simulation from the context only (torch, GPU when available).

A pure state psi (2^n amplitudes, the full uncompressed state) and a Hamiltonian are fitted to the observed
1- and 2-qubit observables of the context (frames 0..T of the window) and then evolved exactly:
  hl_ls_state  H = least-squares generic 2-local estimate from the context (model/ls_prior.py), fixed; psi fitted
  hl_ls_joint  same start, then H (435 coefficients of the generic 2-local form) and psi refined together
  free_h       uncompressed latent with a FREE generator: any Hermitian 2^n x 2^n matrix (started from the
               least-squares H) and psi fitted together; no locality or Pauli structure at all
The state starts from the product state with the Bloch vectors of frame 0 (only a starting point: it is fitted).
Nothing but the context enters: no family, no true coefficients, no true state.
"""
from __future__ import annotations

import numpy as np
import torch

from eval.hl_fair import Fitter, product_state_from_o0

_CACHE = {}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TorchPauli:
    """Index tables of the K one- and two-qubit Paulis (flatten_obs order) for n qubits."""

    def __init__(self, n: int):
        fr = Fitter(n, 0.1)  # dt is not used here
        self.n, self.K, self.D = n, fr.K, fr.D
        self.new = torch.tensor(fr.new, device=DEV)
        self.phase = torch.tensor(fr.phase, dtype=torch.complex64, device=DEV)
        self.phase2 = torch.tensor(fr.phase2, dtype=torch.complex64, device=DEV)
        self.flat = torch.tensor(fr.flat, device=DEV)

    def hamiltonian(self, theta):
        w = (theta.to(torch.complex64)[:, None] * self.phase).reshape(-1)
        return torch.zeros(self.D * self.D, dtype=torch.complex64, device=DEV).index_add(0, self.flat, w).view(self.D, self.D)

    def observables(self, Psi):
        """Psi (L, D) -> (L, K) real expectation values."""
        return torch.einsum("tr,kr,tkr->tk", Psi.conj(), self.phase2, Psi[:, self.new]).real


def _pauli(n):
    if n not in _CACHE:
        _CACHE[n] = TorchPauli(n)
    return _CACHE[n]


def _evolve(U, psi, L):
    out = [psi]
    for _ in range(L - 1):
        psi = U @ psi
        out.append(psi)
    return torch.stack(out)


def fit_and_forecast(node, edge, H, dt, mode: str, iters: int = 1500, lam: float = 1e-3, lr: float = 1e-2,
                     psi_last=None):
    """node (T+1, n, 3), edge (T+1, n, n, 9) context -> forecast node (H, n, 3), edge (H, n, n, 9) float32.
    psi_last (2^n,): start from this state at the LAST context frame (e.g. a learned estimate) instead of the product
    state of frame 0; the context is then matched by evolving it backwards. iters = 0: no fit, forecast directly."""
    from eval.baselines import flatten_obs, unflatten_obs
    from model.ls_prior import normal_equations, solve
    n, L = node.shape[1], node.shape[0]
    P = _pauli(n)
    obs = torch.tensor(flatten_obs(node, edge), dtype=torch.float32, device=DEV)
    tn, te = torch.tensor(node)[None], torch.tensor(edge)[None]
    M, r = normal_equations(tn, te, torch.tensor([dt]), torch.tensor([L - 1]))
    theta0 = solve(M, r, lam)[0].float().to(DEV)
    at_end = psi_last is not None
    psi0 = torch.tensor(psi_last if at_end else product_state_from_o0(node[0].astype(np.float64)),
                        dtype=torch.complex64, device=DEV)
    pr = torch.nn.Parameter(psi0.real.clone())
    pi = torch.nn.Parameter(psi0.imag.clone())
    params = [pr, pi]
    if mode == "hl_ls_joint":
        theta = torch.nn.Parameter(theta0.clone())
        params.append(theta)
        Hm = lambda: P.hamiltonian(theta)
    elif mode == "free_h":
        X = torch.nn.Parameter(torch.view_as_real(P.hamiltonian(theta0)).clone())
        params.append(X)
        Hm = lambda: 0.5 * (torch.view_as_complex(X) + torch.view_as_complex(X).conj().T)
    elif mode == "hl_ls_state":
        U0 = torch.linalg.matrix_exp(-1j * dt * P.hamiltonian(theta0))  # fixed H: one exponential
        Hm = None
    else:
        raise ValueError(mode)
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)

    def state():
        p = torch.complex(pr, pi)
        return p / p.norm()

    expU = lambda: U0 if Hm is None else torch.linalg.matrix_exp(-1j * dt * Hm())
    ctx = lambda U: _evolve(U.conj().T, state(), L).flip(0) if at_end else _evolve(U, state(), L)
    for _ in range(iters):
        U = expU()
        loss = ((P.observables(ctx(U)) - obs) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        U = expU()
        Psi = _evolve(U, state(), H + 1)[1:] if at_end else _evolve(U, state(), L + H)[L:]
        pred = P.observables(Psi).cpu().numpy().astype(np.float64)
    pn, pe = unflatten_obs(pred, n)
    return pn.astype(np.float32), pe.astype(np.float32)


def _baseline(mode):
    def fn(node, edge, H, attrs=None, **_):
        return fit_and_forecast(node.astype(np.float64), edge.astype(np.float64), H, float(attrs["dt"]), mode)
    return fn


hl_ls_state, hl_ls_joint, free_h = (_baseline(m) for m in ("hl_ls_state", "hl_ls_joint", "free_h"))
