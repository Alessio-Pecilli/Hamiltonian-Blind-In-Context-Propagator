"""Least-squares 2-local estimate from the context (model/ls_prior.py) and its use as a head input."""
import copy

import h5py
import numpy as np
import torch

from eval.hl_fair import ehrenfest_system
from model.ls_prior import ls_estimate, normal_equations, solve, to_site_tensors
from test_model import make_model, random_inputs


def _load(path, k=2):
    f = h5py.File(path)
    return torch.tensor(f["node"][:k]), torch.tensor(f["edge"][:k]), float(f["dt"][0])


def test_matches_numpy_lstsq(tiny_h5):
    node, edge, dt = _load(tiny_h5)
    T = 40
    A, b = ehrenfest_system(node[0, :T + 1].double().numpy(), edge[0, :T + 1].double().numpy(), dt)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    # longer segment, the frames after T must be ignored
    M, r = normal_equations(node[:1], edge[:1], torch.tensor([dt]), torch.tensor([T]))
    assert np.allclose(solve(M, r, 1e-12)[0].numpy(), x, atol=1e-6)


def test_site_tensors_symmetric():
    th = torch.randn(3, 3 * 5 + 9 * 10).double()
    h, J = to_site_tensors(th, 5)
    swap = [3 * b + a for a in range(3) for b in range(3)]
    assert torch.equal(J, J.transpose(1, 2)[..., swap])
    assert (J[:, range(5), range(5)] == 0).all() and h.shape == (3, 5, 3)


def test_group_estimate_follows_site_order(tiny_h5):
    node, edge, dt = _load(tiny_h5, 1)
    n = node.shape[2]
    p = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    nodes = torch.cat([node, node[:, :, p]])            # same trajectory, second copy with sites relabelled
    edges = torch.cat([edge, edge[:, :, p][:, :, :, p]])
    perm = torch.stack([torch.arange(n), p])           # perm[b, s] = original site of site s
    T, dts = torch.tensor([30, 30]), torch.full((2,), dt)
    h1, J1 = ls_estimate(node, edge, dts[:1], T[:1])
    hg, Jg = ls_estimate(nodes, edges, dts, T, perm=perm, group=2)
    assert torch.allclose(hg[0], h1[0], atol=1e-5) and torch.allclose(Jg[0], J1[0], atol=1e-5)
    assert torch.allclose(hg[1], h1[0][p], atol=1e-5) and torch.allclose(Jg[1], J1[0][p][:, p], atol=1e-5)


def _ls_model(tiny_cfg):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["model"].update(ls_prior=True, z0_pair=True)
    m = make_model(cfg)
    torch.manual_seed(2)
    for net in (m.ls_h, m.ls_e):  # zero-initialised: perturb so that the path is tested
        torch.nn.init.normal_(net[-1].weight, std=0.3)
    return m


def test_ls_model_equivariant_and_causal(tiny_cfg):
    model = _ls_model(tiny_cfg)
    B, T, n = 2, 12, 6
    node, edge, dt = (x.double() for x in random_inputs(B, T, n))
    anchors, Tl = torch.tensor([[11, 5], [11, 9]]), torch.tensor([11, 11])
    perm = torch.randperm(n)
    with torch.no_grad():
        out = model(node, edge, dt, anchors, Tl)
        outp = model(node[:, :, perm], edge[:, :, perm][:, :, :, perm], dt, anchors, Tl)
        node2, edge2 = node.clone(), edge.clone()
        node2[:, 6:] = 0.3
        edge2[:, 6:] *= -1
        a = model(node, edge, dt, torch.tensor([[5], [5]]), Tl)["node"]
        b = model(node2, edge2, dt, torch.tensor([[5], [5]]), Tl)["node"]
    assert torch.allclose(outp["node"], out["node"][..., perm, :], atol=1e-3)
    assert torch.allclose(outp["edge"], out["edge"][..., perm, :, :][..., perm, :], atol=1e-3)
    assert torch.allclose(a, b, atol=1e-10)


def test_exact_fit_forecasts_from_context(tiny_h5):
    """Generic 2-local H + full state fitted to the context only: the short forecast follows the true one."""
    from eval.exact_fit import fit_and_forecast
    f = h5py.File(tiny_h5)
    node, edge, dt = f["node"][0].astype(np.float64), f["edge"][0].astype(np.float64), float(f["dt"][0])
    T, H = 30, 8
    pn, pe = fit_and_forecast(node[:T + 1], edge[:T + 1], H, dt, "hl_ls_joint", iters=300)
    rel = np.linalg.norm(pn - node[T + 1:T + 1 + H]) / np.linalg.norm(node[T + 1:T + 1 + H])
    assert pn.shape == (H, node.shape[1], 3) and pe.shape == (H, *edge.shape[1:]) and rel < 0.2, rel


def test_ls_model_group_follows_site_order(tiny_cfg):
    """group=2 with the same trajectory twice, the second with relabelled sites: predictions are relabelled too."""
    model = _ls_model(tiny_cfg)
    node, edge, dt = (x.double() for x in random_inputs(1, 12, 6))
    p = torch.randperm(6, generator=torch.Generator().manual_seed(3))
    nodes, edges = torch.cat([node, node[:, :, p]]), torch.cat([edge, edge[:, :, p][:, :, :, p]])
    perm = torch.stack([torch.arange(6), p])
    anchors, Tl = torch.tensor([[11, 7], [11, 7]]), torch.tensor([11, 11])
    with torch.no_grad():
        out = model(nodes, edges, dt.repeat(2), anchors, Tl, group=2, perm=perm)
    assert torch.allclose(out["node"][1], out["node"][0][..., p, :], atol=1e-6)
    assert torch.allclose(out["edge"][1], out["edge"][0][..., p, :, :][..., p, :], atol=1e-6)
