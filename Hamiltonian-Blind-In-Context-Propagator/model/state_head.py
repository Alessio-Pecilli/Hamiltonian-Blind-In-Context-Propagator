"""State model: the body reads the context, an MPS head writes the quantum state at the last context frame.

psi[s_1 .. s_n] = A_1[s_1] A_2[s_2] ... A_n[s_n] (open chain in site order, bond dimension chi, complex),
with A_i[s] produced from the site feature h_i by one linear map shared by all sites. chi = 2^(n/2) can represent
any state of n qubits (chi = 32 at n = 10). The state is normalised; the global phase is irrelevant for the losses.
Trained with the true state (fidelity) and/or with the observed 1- and 2-qubit frame at that step (consistency).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model.body import Body


class MPSHead(nn.Module):
    def __init__(self, d: int, chi: int):
        super().__init__()
        self.chi = chi
        self.lin = nn.Linear(d, 2 * 2 * chi * chi)  # (s, re/im, chi, chi)
        nn.init.normal_(self.lin.weight, std=1e-3 / chi)  # learned part starts ~0: the prior (or I/sqrt2) dominates
        with torch.no_grad():  # start near A[s] = I / sqrt(2): a product state, no vanishing contraction
            b = torch.zeros(2, 2, chi, chi)
            b[:, 0] = torch.eye(chi) / 2 ** 0.5
            self.lin.bias.copy_(b.flatten())

    def forward(self, h: torch.Tensor, q: torch.Tensor | None = None) -> torch.Tensor:
        """h (N, n, d) -> psi (N, 2^n) complex64, normalised; site 0 is the most significant bit (as data/physics).
        q (N, n, 2) complex: single-qubit amplitudes of a product-state prior; then A_i[s] = q_i[s] I + learned part
        (the bias is dropped: the learned part starts near zero)."""
        N, n, _ = h.shape
        c = self.chi
        A = self.lin(h.float()) if q is None else nn.functional.linear(h.float(), self.lin.weight)
        A = A.view(N, n, 2, 2, c, c)
        A = torch.complex(A[:, :, :, 0], A[:, :, :, 1])                   # (N, n, 2, chi, chi)
        if q is not None:
            A = A + q[..., None, None] * torch.eye(c, device=h.device)
        v = A[:, 0, :, 0, :]                                                # left boundary: row 0
        for i in range(1, n):
            v = torch.einsum("npa,nsab->npsb", v, A[:, i]).reshape(N, -1, c)
        psi = v[..., 0]                                                     # right boundary: column 0
        return psi / psi.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class StateModel(nn.Module):
    def __init__(self, d=128, de=32, nh=4, L=3, chi=32, prior=True):
        super().__init__()
        self.body = Body(d, de, nh, L)
        self.head = MPSHead(d, chi)
        self.prior = prior

    def forward(self, node, edge, dt, T):
        """Context node (B, S, n, 3), edge (B, S, n, n, 9), last context position T (B,) -> psi at T (B, 2^n).
        prior: start from the product state with the Bloch vectors observed at T (learned correction on top)."""
        h, _ = self.body(node[:, : int(T.max()) + 1], edge[:, : int(T.max()) + 1], dt)
        bi = torch.arange(len(T), device=T.device)
        return self.head(h[bi, T], bloch_amplitudes(node[bi, T]) if self.prior else None)


def bloch_amplitudes(r: torch.Tensor) -> torch.Tensor:
    """Bloch vectors r (N, n, 3), any length -> amplitudes (N, n, 2) of the pure state along r."""
    r = r.float()
    rho = r.norm(dim=-1).clamp_min(1e-8)
    th = torch.arccos((r[..., 2] / rho).clamp(-1, 1))
    ph = torch.atan2(r[..., 1], r[..., 0])
    a = torch.cos(th / 2).to(torch.complex64)
    b = torch.exp(1j * ph.to(torch.complex64)) * torch.sin(th / 2)
    return torch.stack([a, b], -1)


def fidelity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """|<a|b>|^2 of normalised states, (N,)."""
    return (a.conj() * b).sum(-1).abs() ** 2
