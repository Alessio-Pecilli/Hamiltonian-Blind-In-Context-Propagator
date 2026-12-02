"""Preliminary test of a model that learns the quantum STATE from the context (model/state_head.py).

    python state_train.py --train datasets/n10/train.h5 --train_states datasets/n10/states_train.h5 \
        --test datasets/n10/test.h5 --test_states datasets/n10/states_test.h5 --out runs/n10_state

Training: the body reads a window of past 1- and 2-qubit observables (random start, so mid-trajectory entangled
states too) and the MPS head writes the state at the last frame; loss = lam_state (1 - fidelity with the true state,
simulation data) + lam_obs (error of the 1- and 2-qubit observables of that state vs the observed last frame).
Test (only observables enter): fidelity of the estimated state, and 64-step forecasts obtained by evolving it
  state_trueH     estimated state, true Hamiltonian           (how good the state is, for the dynamics)
  state_lsH       estimated state, least-squares H from the context (fair, no fit)
  state_joint     estimated state as starting point, state and H refined together on the context (fair)
  true_lsH        true state, least-squares H                 (reference: what the H estimate alone allows)
  pert_joint      true state perturbed to fidelity ~0.5, refined together (is the state identifiable from the context?)
plus in-context DMD. Contexts from t = 0 (product state) and ending at --start (entangled state).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import h5py
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader, Subset

from data import physics
from data.dataset import TrajectoryDataset, collate
from data.generate import simulate
from eval.baselines import ridge_dmd
from eval.exact_fit import _pauli, fit_and_forecast
from eval.hl_fair import product_state_from_o0
from eval.metrics import RelMetrics, fidelity_pairs, k_star, rmse_per_traj
from model.state_head import StateModel, fidelity


def flat_frame(node, edge):
    """node (B, n, 3), edge (B, n, n, 9) -> (B, K) in flatten_obs order."""
    n = node.shape[1]
    iu, ju = torch.triu_indices(n, n, 1, device=node.device)
    return torch.cat([node.reshape(len(node), -1), edge[:, iu, ju].reshape(len(node), -1)], -1)


def train(a, dev):
    with h5py.File(a.train_states) as g:
        Ns = g["psi"].shape[0]
    ds = TrajectoryDataset(a.train, (a.T_min, a.T_max), 1, anchors=1, permute=False, preload=False)
    # batch <= Ns: with drop_last a batch larger than the set would give an empty loader
    loader = DataLoader(Subset(ds, range(Ns)), batch_size=min(a.batch, Ns), shuffle=True, num_workers=a.workers,
                        collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    model = StateModel(chi=a.chi, prior=not a.no_prior).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    P = _pauli(ds.n)
    states = h5py.File(a.train_states)["psi"]
    step, ck = 0, os.path.join(a.out, "state.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step = c["step"]
    log = open(os.path.join(a.out, "train.log"), "a")
    t_last = time.time()
    while step < a.steps:
        for b in loader:
            lr = a.lr * min(1, (step + 1) / max(1, min(1000, a.steps // 10))) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
            for gr in opt.param_groups:
                gr["lr"] = lr
            idx, t = b["index"].numpy(), (b["t0"] + b["T"]).numpy()
            psi_t = torch.tensor(np.stack([states[i, j] for i, j in zip(idx, t)]), device=dev)
            node, edge, T = b["node"].to(dev), b["edge"].to(dev), b["T"].to(dev)
            psi = model(node, edge, b["dt"].to(dev), T)
            F = fidelity(psi, psi_t)
            bi = torch.arange(len(T), device=dev)
            obs = flat_frame(node[bi, T], edge[bi, T])
            lobs = ((P.observables(psi) - obs) ** 2).mean()
            lstate = -torch.log(F + 1e-6).mean() if a.log_fid else (1 - F).mean()
            loss = a.lam_state * lstate + a.lam_obs * lobs
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 100 == 0 or step == 1:
                msg = (f"step {step:6d}  loss {loss.item():.4f}  fid {F.mean().item():.3f}  obs_rel "
                       f"{(lobs / (obs ** 2).mean()).sqrt().item():.3f}  lr {lr:.2e}  {time.time() - t_last:.0f}s")
                print(msg, flush=True); log.write(msg + "\n"); log.flush(); t_last = time.time()
            if step % 1000 == 0 or step == a.steps:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step), ck + ".tmp")
                os.replace(ck + ".tmp", ck)
            if step >= a.steps:
                break
    return model


def perturb(psi, F, rng):
    """State with fidelity F with psi: sqrt(F) psi + sqrt(1-F) phi, phi random and orthogonal to psi."""
    phi = rng.normal(size=psi.shape) + 1j * rng.normal(size=psi.shape)
    phi -= np.vdot(psi, phi) * psi
    phi /= np.linalg.norm(phi)
    return (np.sqrt(F) * psi + np.sqrt(1 - F) * phi).astype(np.complex64)


@torch.no_grad()
def estimate(model, node, edge, dt, dev):
    T = torch.tensor([len(node) - 1], device=dev)
    psi = model(torch.tensor(node[None], device=dev), torch.tensor(edge[None], device=dev),
                torch.tensor([dt], device=dev, dtype=torch.float32), T)
    return psi[0].cpu().numpy()


def evaluate(model, a, dev, start):
    model.eval()
    f = h5py.File(a.test)
    states = h5py.File(a.test_states)["psi"]
    N = min(a.max_traj, states.shape[0])
    n, L, dt, fam = int(f.attrs["n"]), f["node"].shape[1], float(f["dt"][0]), str(f.attrs["family"])
    rng = np.random.default_rng(0)
    res = {}
    for T in a.T:
        t0 = 0 if start is None else start - T
        Hk = min(a.horizon, L - 1 - T - t0)
        acc = {}
        fids, fprod = [], []
        for k in range(N):
            node, edge = f["node"][k].astype(np.float64), f["edge"][k].astype(np.float64)
            cn, ce = node[t0:t0 + T + 1], edge[t0:t0 + T + 1]
            tn, te = node[t0 + T + 1:t0 + T + 1 + Hk], edge[t0 + T + 1:t0 + T + 1 + Hk]
            psi_true = states[k, t0 + T].astype(np.complex128)
            psi_hat = estimate(model, cn.astype(np.float32), ce.astype(np.float32), dt, dev).astype(np.complex128)
            fids.append(abs(np.vdot(psi_hat, psi_true)) ** 2)
            fprod.append(abs(np.vdot(product_state_from_o0(cn[-1]), psi_true)) ** 2)  # product of the observed Bloch vectors
            Hs = simulate(n, L, dt, fam, int(f["seed"][k]), keep_state=True, check=False).H
            ev = lambda psi: physics.observables(physics.evolve(sp.csr_matrix(Hs), psi, dt, Hk + 1)[1:], n)
            preds = dict(
                state_trueH=ev(psi_hat),
                state_lsH=fit_and_forecast(cn, ce, Hk, dt, "hl_ls_state", iters=0, psi_last=psi_hat),
                state_joint=fit_and_forecast(cn, ce, Hk, dt, "hl_ls_joint", iters=a.iters, psi_last=psi_hat),
                true_lsH=fit_and_forecast(cn, ce, Hk, dt, "hl_ls_state", iters=0, psi_last=psi_true),
                dmd=ridge_dmd(cn.astype(np.float32), ce.astype(np.float32), Hk),
            )
            if not a.no_pert:
                preds["pert_joint"] = fit_and_forecast(cn, ce, Hk, dt, "hl_ls_joint", iters=a.iters,
                                                       psi_last=perturb(psi_true, 0.5, rng))
            for m, (pn, pe) in preds.items():
                pn, pe = np.asarray(pn, np.float32)[None], np.asarray(pe, np.float32)[None]
                d = acc.setdefault(m, dict(rn=[], re=[], fd=[], rel=RelMetrics()))
                x, y = rmse_per_traj(pn, tn[None], pe, te[None])
                d["rn"].append(x[0]); d["re"].append(y[0])
                d["fd"].append(fidelity_pairs(pn, tn[None], pe, te[None])[0])
                d["rel"].add(pn, tn[None], pe, te[None])
        for m, d in acc.items():
            cn_, ce_ = np.mean(d["rn"], 0), np.mean(d["re"], 0)
            r = dict(T=T, H=Hk, ntraj=N, rmse_n=cn_.tolist(), rmse_e=ce_.tolist(), fidelity2=np.mean(d["fd"], 0).tolist(),
                     k_star=k_star(cn_), state_fidelity=float(np.mean(fids)),
                     product_fidelity=float(np.mean(fprod)), **d["rel"].result(cn_, ce_))
            res.setdefault(m, {})[str(T)] = r
        ks = lambda c: next((i for i, e in enumerate(c) if e > 0.5), len(c))
        print(f"T={T} start={start}: fedelta stato stimato {np.mean(fids):.3f} (stato prodotto {np.mean(fprod):.3f})  " + "  ".join(
            f"{m} k*={ks(res[m][str(T)]['rel_rmse_n'])}/{ks(res[m][str(T)]['rel_rmse_e'])}" for m in acc), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--train_states", required=True)
    ap.add_argument("--test", required=True); ap.add_argument("--test_states", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--results", default=None)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--T_min", type=int, default=8); ap.add_argument("--T_max", type=int, default=96)
    ap.add_argument("--chi", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam_state", type=float, default=1.0); ap.add_argument("--lam_obs", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--log_fid", action="store_true", help="state loss -log(fidelity) instead of 1 - fidelity")
    ap.add_argument("--no_prior", action="store_true", help="no product-state prior from the last observed frame")
    ap.add_argument("--no_pert", action="store_true", help="skip the identifiability check (perturbed true state)")
    ap.add_argument("--T", type=int, nargs="+", default=[8, 16, 32, 64]); ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--start", type=int, nargs="*", default=[0, 128], help="0 = contexts from t=0")
    ap.add_argument("--max_traj", type=int, default=12); ap.add_argument("--iters", type=int, default=1500)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    model = train(a, dev)
    for s in a.start:
        out = (a.results or a.out.replace("runs/", "results/")) + ("" if s == 0 else f"_start{s}")
        os.makedirs(out, exist_ok=True)
        res = evaluate(model, a, dev, None if s == 0 else s)
        json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
        print(f"wrote {out}/results.json", flush=True)


if __name__ == "__main__":
    main()
