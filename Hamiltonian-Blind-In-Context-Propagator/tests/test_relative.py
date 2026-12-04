"""Relative metrics and the amplitude-normalised loss are scale-free."""
import numpy as np
import torch

from eval.metrics import RelMetrics
from losses import pred_loss


def _obs(rng, N=3, H=5, n=4, scale=1.0):
    return scale * rng.normal(size=(N, H, n, 3)), scale * rng.normal(size=(N, H, n, n, 9))


def test_rel_metrics_perfect_zero_and_scaled():
    rng = np.random.default_rng(0)
    tn, te = _obs(rng)
    for pn, pe, rel, corr in ((tn, te, 0.0, 1.0), (0 * tn, 0 * te, 1.0, None), (2 * tn, 2 * te, 1.0, 1.0)):
        m = RelMetrics(); m.add(pn, tn, pe, te)
        rn = ((pn - tn) ** 2).mean((-1, -2)) ** 0.5
        mask = ~np.eye(tn.shape[-2], dtype=bool)
        re = ((pe - te) ** 2)[..., mask, :].mean((-1, -2)) ** 0.5
        r = m.result(rn.mean(0), re.mean(0))
        if rel == 0.0:
            assert np.allclose(r["rel_rmse_n"], 0) and r["k_star_rel"] == r["k_star_rel_e"] == 5
        else:
            assert np.allclose(r["rel_rmse_n"], 1, rtol=1e-9) and r["k_star_rel"] == 0
        if corr is not None:
            assert np.allclose(r["corr_n"], corr) and np.allclose(r["corr_e"], corr)


def test_connected_and_disconnected_parts():
    """d = <s_i^a><s_j^b>, c = <s_i^a s_j^b> - d. Exact means and pairs = product of the means:
    the disconnected part is exact (eps_d = 0) and the connected one is predicted as 0 (eps_c = 1)."""
    rng = np.random.default_rng(2)
    tn, C = _obs(rng)
    prod = np.einsum("khia,khjb->khijab", tn, tn).reshape(C.shape)   # edge[..., i, j, 3a+b]
    m = RelMetrics(); m.add(tn, tn, prod, prod + C)
    r = m.result(np.zeros(5), np.zeros(5))
    mask = ~np.eye(tn.shape[-2], dtype=bool)
    assert np.allclose(r["rel_rmse_d"], 0) and np.allclose(r["rel_rmse_c"], 1) and r["k_star_rel_c"] == 0
    assert np.allclose(r["amp_c"], ((C[:, :, mask] ** 2).mean((-1, -2)) ** 0.5).mean(0))
    assert np.allclose(r["amp_d"], ((prod[:, :, mask] ** 2).mean((-1, -2)) ** 0.5).mean(0))


def test_amp_norm_loss_is_scale_free():
    rng = np.random.default_rng(1)
    tn, te = (torch.tensor(x, dtype=torch.float32) for x in _obs(rng))
    pn, pe = 0.9 * tn, 0.9 * te
    l1 = pred_loss(pn, pe, tn, te, amp_floor=1e-4)
    l2 = pred_loss(0.1 * pn, 0.1 * pe, 0.1 * tn, 0.1 * te, amp_floor=1e-4)
    assert torch.allclose(l1, l2, rtol=1e-4) and torch.allclose(l1, torch.tensor(0.01), rtol=1e-3)


def test_edge_weight():
    """w_edge multiplies the correlator term only."""
    torch.manual_seed(0)
    pn, tn = torch.randn(2, 1, 3, 4, 3), torch.randn(2, 1, 3, 4, 3)
    pe, te = torch.randn(2, 1, 3, 4, 4, 9), torch.randn(2, 1, 3, 4, 4, 9)
    node_only = pred_loss(pn, te * 0, tn, te * 0)
    l1, l4 = pred_loss(pn, pe, tn, te), pred_loss(pn, pe, tn, te, w_edge=4.0)
    assert torch.allclose(l4 - node_only, 4 * (l1 - node_only), atol=1e-6)


def test_sample_block_fixed_start(tiny_h5, tiny_cfg, tmp_path):
    """Examples with a fixed start (export --examples-start): every context ends at the same step,
    so persistence repeats that frame for every context length."""
    import h5py
    from model.propagator import Propagator
    from tools.export_dashboard import sample_block
    ck = tmp_path / "m.pt"
    torch.save(dict(config=tiny_cfg, model=Propagator(tiny_cfg).state_dict()), ck)
    s = sample_block(tiny_h5, 1, 8, 10, str(ck), ["persistence", "dmd"], sample_T=[16], start=30)
    with h5py.File(tiny_h5, "r") as f:
        node = f["node"][1]
    assert (s["t0"], s["by_T"]["16"]["t0"]) == (22, 14)
    for P in (s["preds"], s["by_T"]["16"]["preds"]):
        assert np.allclose(P["persistence"]["node"], node[30], atol=1e-4)
        assert {len(v["node"]) for v in P.values()} == {10}
