"""Global DLinear (Zeng et al. 2023, as used by Perciavalle et al. arXiv:2610.10697): one linear map from the last
L = T + 1 context frames to the next H = 64, shared by every observable (channel), applied to the DLinear split of
the input into trend (moving average, end values repeated) and seasonal part (the rest), plus a bias.
Fitted once on all the windows of all the training trajectories by ridge regression in closed form; the ridge
strength is picked on the validation file. Baseline `dlinear` in eval/baselines.py (weights from $HBICP_DLINEAR).

    python -m eval.dlinear --train datasets/n10/train.h5 --val datasets/n10/val.h5 --T 8 16 32 64 \
        --out datasets/n10/dlinear.npz
"""
from __future__ import annotations

import argparse
import os

import h5py
import numpy as np
import torch


def decomp_matrix(L: int, kernel: int = 25) -> np.ndarray:
    """(2L, L) map x -> [seasonal; trend] of DLinear's series_decomp: trend = moving average with kernel
    min(kernel, largest odd <= L), the first and last values repeated at the ends; seasonal = x - trend."""
    k = min(kernel, L if L % 2 else L - 1)
    p = (k - 1) // 2
    A = np.zeros((L, L))
    for t in range(L):
        for s in range(t - p, t + p + 1):
            A[t, min(max(s, 0), L - 1)] += 1.0 / k
    return np.vstack([np.eye(L) - A, A])


def features(x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """x (R, L) -> (R, 2L + 1): seasonal, trend, 1."""
    return torch.cat([x @ D.T, torch.ones(len(x), 1, dtype=x.dtype, device=x.device)], 1)


class Stats:
    """Normal equations of y = f W over many windows: G = sum f f^T, B = sum f y^T, sum y^2, count."""

    def __init__(self):
        self.G = self.B = None
        self.yy, self.n = 0.0, 0

    def add(self, series: torch.Tensor, D: torch.Tensor, H: int):
        """series (S, Lt): every window of L + H consecutive points."""
        L = D.shape[1]
        w = series.unfold(-1, L + H, 1).reshape(-1, L + H)
        f, y = features(w[:, :L], D), w[:, L:]
        G, B = f.T @ f, f.T @ y
        self.G, self.B = (G, B) if self.G is None else (self.G + G, self.B + B)
        self.yy += float((y ** 2).sum())
        self.n += y.numel()

    def mse(self, W: torch.Tensor) -> float:
        return (self.yy - 2 * float((W * self.B).sum()) + float((W * (self.G @ W)).sum())) / self.n


def solve(G: torch.Tensor, B: torch.Tensor, lam: float) -> torch.Tensor:
    """Ridge; lam is relative to the mean diagonal of G (the seasonal and trend features are collinear: G is singular)."""
    d = len(G)
    return torch.linalg.solve(G + lam * torch.trace(G) / d * torch.eye(d, dtype=G.dtype, device=G.device), B)


def series_chunks(path: str, chunk: int, device):
    """Every observable of every trajectory as one series: (chunk * M, L_traj) float64 tensors."""
    from eval.baselines import flatten_obs
    with h5py.File(path, "r") as f:
        N = f["node"].shape[0]
        for i in range(0, N, chunk):
            o = flatten_obs(f["node"][i: i + chunk], f["edge"][i: i + chunk])     # (c, Lt, M)
            yield torch.tensor(np.ascontiguousarray(o.transpose(0, 2, 1)).reshape(-1, o.shape[1]),
                               dtype=torch.float64, device=device)


def fit(train: str, val: str, Ts, H: int = 64, chunk: int = 50, device: str = "cpu",
        lams=tuple(10.0 ** np.arange(-10, 1))) -> dict:
    Ds = {T: torch.tensor(decomp_matrix(T + 1), device=device) for T in Ts}
    st = {T: (Stats(), Stats()) for T in Ts}
    for k, path in enumerate((train, val)):
        for s in series_chunks(path, chunk, device):
            for T in Ts:
                st[T][k].add(s, Ds[T], H)
    out = {}
    for T in Ts:
        tr, va = st[T]
        scores = [va.mse(solve(tr.G, tr.B, lam)) for lam in lams]
        best = int(np.argmin(scores))
        out[f"W{T + 1}"] = solve(tr.G, tr.B, lams[best]).cpu().numpy()
        out[f"lam{T + 1}"] = np.array(lams[best])
        out[f"val_mse{T + 1}"] = np.array(scores[best])
        print(f"  T={T:3d}  windows x channels {tr.n // H}  lam {lams[best]:.0e}  val mse {scores[best]:.3e}  "
              f"(lam grid: {' '.join(f'{x:.2e}' for x in scores)})", flush=True)
    return out


_W = {}


def dlinear(node, edge, H, **_):
    """Baseline: the fitted map for this context length, every observable independently.
    shortcut: weights path via $HBICP_DLINEAR (as dmd_lib), so evaluate.py needs no new argument."""
    from eval.baselines import flatten_obs, unflatten_obs
    path = os.environ["HBICP_DLINEAR"]
    if path not in _W:
        _W[path] = dict(np.load(path))
    o = flatten_obs(node, edge).astype(np.float64)                          # (L, M)
    L = len(o)
    W = _W[path][f"W{L}"]
    f = features(torch.tensor(o.T), torch.tensor(decomp_matrix(L))).numpy()  # (M, 2L + 1)
    p = (f @ W)[:, :H].T                                                     # (H, M)
    pn, pe = unflatten_obs(p, node.shape[1])
    return pn.astype(np.float32), pe.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--T", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    W = fit(a.train, a.val, a.T, a.H, device=a.device)
    np.savez(a.out, **W)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
