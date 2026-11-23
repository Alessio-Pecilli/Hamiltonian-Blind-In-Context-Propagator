"""Least-squares estimate of a generic 2-local Hamiltonian from the context only (batched, torch).

Same equations as eval/hl_fair.ehrenfest_system: the Ehrenfest equations of the single-qubit observables,
d<s_i^c>/dt = sum_{a,d} 2 eps_cad h_i^a <s_i^d> + sum_{j,a,b,d} 2 eps_cad J_ij^ab <s_i^d s_j^b>, with central
differences on frames 0..T of each window. Unknowns: all 3n fields and 9 n(n-1)/2 couplings (the generic
1- and 2-body form; no family structure). Ridge regularisation relative to the trace of the normal matrix,
so the short contexts (fewer equations than unknowns) still give a stable estimate.
"""
from __future__ import annotations

import torch

_EPS = torch.zeros(3, 3, 3)
for _a, _b, _c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
    _EPS[_a, _b, _c], _EPS[_a, _c, _b] = 1.0, -1.0


def _index(n: int, device) -> torch.Tensor:
    """(n, 3 + 9n): global column of each local unknown of site i (fields, then J_ij^ab for every j);
    j = i points to a dummy last column. Pair order matches flatten_obs / hl_fair.pauli_terms."""
    iu, ju = torch.triu_indices(n, n, 1)
    pair = torch.full((n, n), -1, dtype=torch.long)
    pair[iu, ju] = torch.arange(len(iu))
    pair[ju, iu] = pair[iu, ju]
    K = 3 * n + 9 * len(iu)
    idx = torch.empty(n, 3 + 9 * n, dtype=torch.long)
    ab = torch.arange(9)
    ba = 3 * (ab % 3) + ab // 3
    for i in range(n):
        idx[i, :3] = 3 * i + torch.arange(3)
        for j in range(n):
            idx[i, 3 + 9 * j: 12 + 9 * j] = K if j == i else 3 * n + 9 * pair[i, j] + (ab if i < j else ba)
    return idx.to(device), K


def normal_equations(node, edge, dt, T):
    """node (N, S, n, 3), edge (N, S, n, n, 9), dt (N,), T (N,) last context frame ->
    M (N, K+1, K+1), r (N, K+1) of the stacked Ehrenfest equations (last column is a dummy)."""
    N, S, n = node.shape[:3]
    node, edge = node.double(), edge.double()
    eps = _EPS.to(node)
    mid_n, mid_e = node[:, 1:-1], edge[:, 1:-1].reshape(N, S - 2, n, n, 3, 3)
    d = (node[:, 2:] - node[:, :-2]) / (2 * dt.double()[:, None, None, None])          # (N, S-2, n, 3)
    t = torch.arange(1, S - 1, device=node.device)
    w = (t[None] <= (T[:, None] - 1)).to(node)                                          # midpoints 1..T-1
    Fh = 2 * torch.einsum("cad,ntid->ntica", eps, mid_n)                                # (N, S-2, n, 3, 3)
    FJ = 2 * torch.einsum("cad,ntijdb->nticjab", eps, mid_e)                            # (N, S-2, n, 3, n, 3, 3)
    F = torch.cat([Fh, FJ.flatten(-3)], -1) * w[:, :, None, None, None]                 # (N, S-2, n, 3, 3+9n)
    Gl = torch.einsum("ntick,nticl->nikl", F, F)                                        # local Gram per site
    rl = torch.einsum("ntick,ntic->nik", F, d)
    idx, K = _index(n, node.device)
    flat = (idx[:, :, None] * (K + 1) + idx[:, None, :]).reshape(-1)
    M = node.new_zeros(N, (K + 1) ** 2).index_add_(1, flat, Gl.reshape(N, -1)).view(N, K + 1, K + 1)
    r = node.new_zeros(N, K + 1).index_add_(1, idx.reshape(-1), rl.reshape(N, -1))
    return M, r


def solve(M, r, lam: float):
    """Ridge solution with penalty lam * tr(M) / K; returns theta (N, K) without the dummy column."""
    K1 = M.shape[-1]
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
    reg = (lam * tr / (K1 - 1))[:, None, None] * torch.eye(K1, device=M.device, dtype=M.dtype)
    return torch.linalg.solve(M + reg, r)[:, :-1]


def to_site_tensors(theta, n: int):
    """theta (N, K) -> fields (N, n, 3), couplings (N, n, n, 9) with J[j, i, (b, a)] = J[i, j, (a, b)], J[i, i] = 0."""
    N = theta.shape[0]
    h = theta[:, : 3 * n].view(N, n, 3)
    iu, ju = torch.triu_indices(n, n, 1, device=theta.device)
    up = theta[:, 3 * n:].view(N, -1, 9)
    ab = torch.arange(9, device=theta.device)
    J = theta.new_zeros(N, n, n, 9)
    J[:, iu, ju] = up
    J[:, ju, iu] = up[..., 3 * (ab % 3) + ab // 3]
    return h, J


def ls_estimate(node, edge, dt, T, lam: float = 1e-2, perm=None, group: int = 1):
    """Fields (N, n, 3) and couplings (N, n, n, 9) estimated from frames 0..T of every window (float32).
    group > 1: windows come in consecutive groups of `group` trajectories of one Hamiltonian (site order perm,
    perm[b, s] = original site of site s): their equations are stacked and every window gets the group estimate."""
    n = node.shape[2]
    if group > 1:
        inv = torch.argsort(perm, -1)                                       # inv[b, orig] = site
        node = node.gather(2, inv[:, None, :, None].expand(-1, node.shape[1], -1, 3))
        edge = edge.gather(2, inv[:, None, :, None, None].expand(-1, edge.shape[1], -1, n, 9))
        edge = edge.gather(3, inv[:, None, None, :, None].expand(-1, edge.shape[1], n, -1, 9))
    M, r = normal_equations(node, edge, dt, T)
    if group > 1:
        N = M.shape[0]
        M = M.view(N // group, group, *M.shape[1:]).sum(1).repeat_interleave(group, 0)
        r = r.view(N // group, group, -1).sum(1).repeat_interleave(group, 0)
    h, J = to_site_tensors(solve(M, r, lam), n)
    if group > 1:                                                           # back to each window's site order
        h = h.gather(1, perm[:, :, None].expand(-1, -1, 3))
        J = J.gather(1, perm[:, :, None, None].expand(-1, -1, n, 9)).gather(2, perm[:, None, :, None].expand(-1, n, -1, 9))
    return h.float(), J.float()
