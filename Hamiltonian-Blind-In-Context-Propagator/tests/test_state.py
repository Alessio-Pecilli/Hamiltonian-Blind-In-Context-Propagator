"""State model (model/state_head.py) and exact evolution from a given last-frame state (eval/exact_fit.py)."""
import h5py
import numpy as np
import torch

from data import physics
from data.generate import simulate
from model.state_head import MPSHead, StateModel, fidelity


def test_mps_head_bit_order_matches_physics():
    n = 4
    head = MPSHead(d=3, chi=1)
    with torch.no_grad():
        head.lin.weight.zero_()
        b = torch.zeros(n, 2, 2)                      # (site, s, re/im) for chi = 1
        b[:, 0, 0] = 1.0                              # |0> everywhere ...
        b[0] = torch.tensor([[0.0, 0.0], [1.0, 0.0]])  # ... but |1> on site 0
    h = torch.zeros(1, n, 3)
    # bias is shared by the sites, so drive site 0 through the weight with a one-hot feature
    with torch.no_grad():
        head.lin.bias.copy_(b[1].flatten())
        head.lin.weight[:, 0] = (b[0] - b[1]).flatten()
    h[0, 0, 0] = 1.0
    psi = head(h)[0].detach().numpy().astype(np.complex128)
    node, _ = physics.observables(psi[None], n)
    assert np.allclose(node[0, :, 2], [-1, 1, 1, 1], atol=1e-6)


def test_state_model_normalised_and_causal():
    torch.manual_seed(0)
    m = StateModel(d=16, de=8, nh=2, L=1, chi=4)
    node, edge = torch.rand(2, 10, 5, 3), torch.rand(2, 10, 5, 5, 9)
    T = torch.tensor([6, 6])
    psi = m(node, edge, torch.full((2,), 0.1), T)
    assert torch.allclose(psi.norm(dim=-1), torch.ones(2), atol=1e-5)
    node2 = node.clone(); node2[:, 7:] = 0.5
    assert torch.allclose(fidelity(psi, m(node2, edge, torch.full((2,), 0.1), T)), torch.ones(2), atol=1e-5)


def test_forecast_from_true_last_state(tiny_h5):
    from eval.exact_fit import fit_and_forecast
    f = h5py.File(tiny_h5)
    node, edge, dt = f["node"][0].astype(np.float64), f["edge"][0].astype(np.float64), float(f["dt"][0])
    tr = simulate(6, node.shape[0], dt, str(f.attrs["family"]), int(f["seed"][0]), keep_state=True, check=False)
    T, H = 40, 4
    pn, pe = fit_and_forecast(node[:T + 1], edge[:T + 1], H, dt, "hl_ls_state", iters=0, psi_last=tr.Psi[T])
    rel = np.linalg.norm(pn[0] - node[T + 1]) / np.linalg.norm(node[T + 1])
    assert rel < 0.1, rel


def test_prior_gives_product_state_at_init():
    """With the product prior and the learned part switched off, the state is the product of the observed Bloch vectors."""
    torch.manual_seed(0)
    m = StateModel(d=16, de=8, nh=2, L=1, chi=4)
    with torch.no_grad():
        m.head.lin.weight.zero_()
    tr = simulate(5, 3, 0.1, "tfim", 11, keep_state=True, check=False)  # frame 0: pure product state
    node, edge = torch.tensor(tr.node[None]), torch.tensor(tr.edge[None])
    psi = m(node, edge, torch.tensor([0.1]), torch.tensor([0]))
    assert fidelity(psi, torch.tensor(tr.Psi[0][None], dtype=torch.complex64)).item() > 0.999
