"""Collect everything the HBICP dashboard shows into one JSON file.

    python -m tools.export_dashboard \
        --runs runs --results results \
        --data datasets/n8/test.h5 --ckpt runs/local_A/last.pt \
        --T 32 --horizon 64 --sample 0 --out dashboard_data.json

Then open the dashboard and press "Carica dashboard_data.json", or publish it on GitHub Pages
with tools.publish_dashboard.

What is exported
  * runs/<name>/config.json + log.jsonl       -> config, parameter count, train/val curves
  * results/<name>/results.json               -> RMSE_n,e(k), k*(T), AUROC, probe, S_F, cost
  * every HDF5 file passed with --data        -> dataset attributes and shapes
  * one test trajectory (--sample)            -> context, true future, predictions of the model
                                                 and of the baselines, H / graph metadata,
                                                 gate g_ij, probe, spectrum of G_t,
                                                 energy and lambda_min(rho_ij) along the rollout
Everything is optional: missing pieces are simply left out of the JSON.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os

import h5py
import numpy as np

from config import git_commit


def _r(x, nd=5):
    """Round nested arrays to keep the JSON small."""
    return np.round(np.asarray(x, dtype=np.float64), nd).tolist()


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else round(v, 6)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, bytes):
        return o.decode()
    return o


# ----------------------------------------------------------------------------------------
# (regex on the state_dict key, group id). First match wins. Groups follow the node / pair paths of
# the body so the dashboard can show where the capacity sits.
_GROUPS = [
    (r"^body\.embed\.mlp_n", "embed_node"),
    (r"^body\.embed\.mlp_e", "embed_pair"),
    (r"^body\.blocks\.\d+\.spatial\.(w_b|w_ev)", "spatial_pair_to_node"),
    (r"^body\.blocks\.\d+\.spatial\.(ln_h2|ln_e2|w_a|w_bb|mlp_eu|tri_)", "spatial_pair_update"),
    (r"^body\.blocks\.\d+\.spatial\.", "spatial_node"),
    (r"^body\.blocks\.\d+\.temporal\.(conv|ln_e|pa_)", "temporal_pair"),
    (r"^body\.blocks\.\d+\.temporal\.", "temporal_node"),
    (r"^body\.ln_h", "final_ln_node"),
    (r"^body\.ln_e", "final_ln_pair"),
    (r"^head\.(w_g|w_A|w_u|w_C|D_u|coef)", "head_pair"),
    (r"^head\.", "head_node_and_generator"),
    (r"^probe\.", "probe"),
]


def param_groups(sd) -> dict:
    """Number of parameters of a state_dict per functional group (see _GROUPS)."""
    import re
    out: dict[str, int] = {}
    for k, v in sd.items():
        g = next((g for pat, g in _GROUPS if re.match(pat, k)), "other")
        out[g] = out.get(g, 0) + int(v.numel())
    return out


def load_runs(root: str, max_points: int = 400) -> list[dict]:
    runs = []
    for cfg_path in sorted(glob.glob(os.path.join(root, "*", "config.json"))):
        d = os.path.dirname(cfg_path)
        with open(cfg_path) as f:
            cfg = json.load(f)
        train, val = [], []
        log_path = os.path.join(d, "log.jsonl")
        if os.path.exists(log_path):
            with open(log_path) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    (val if rec.get("split") == "val" else train).append(rec)
        if len(train) > max_points:  # keep first, last and an even subsample
            idx = np.unique(np.linspace(0, len(train) - 1, max_points).astype(int))
            train = [train[i] for i in idx]
        params, groups = None, None
        ck = os.path.join(d, "last.pt")
        if os.path.exists(ck):
            try:
                import torch
                sd = torch.load(ck, map_location="cpu", weights_only=False)["model"]
                params = int(sum(v.numel() for v in sd.values()))
                groups = param_groups(sd)
            except Exception:
                pass
        runs.append(dict(name=os.path.basename(d), path=d, config=cfg, params=params, param_groups=groups,
                         train=train, val=val,
                         mtime=_dt.datetime.fromtimestamp(os.path.getmtime(cfg_path)).isoformat()))
    return runs


def load_results(root: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
        with open(p) as f:
            out.append(dict(name=os.path.basename(os.path.dirname(p)), path=p, methods=json.load(f)))
    return out


def dataset_info(path: str) -> dict:
    with h5py.File(path, "r") as f:
        return dict(path=path, attrs={k: _clean(v) for k, v in f.attrs.items()},
                    shapes={k: list(f[k].shape) for k in f.keys()},
                    mean_degree=float(np.asarray(f["adj"][:]).sum(-1).mean()),
                    J_on_edges=_r([np.asarray(f["J"][:])[np.asarray(f["adj"][:])].mean(),
                                   np.asarray(f["J"][:])[np.asarray(f["adj"][:])].std()], 4),
                    h_stats=_r([np.asarray(f["h"][:]).mean(), np.asarray(f["h"][:]).std()], 4))


# ----------------------------------------------------------------------------------------
def tfim_energy(node, edge, J, h):
    """<H> = -sum_{i<j} J_ij <Z_i Z_j> - sum_i h_i <X_i> from observables (any leading dims)."""
    iu, ju = np.triu_indices(len(h), 1)
    zz = edge[..., iu, ju, 8]
    return -(zz * J[iu, ju]).sum(-1) - (node[..., :, 0] * h).sum(-1)


def lam_min(node, edge):
    """min over pairs of lambda_min(rho_ij) for each time step: (K, n, 3), (K, n, n, 9) -> (K,)."""
    from data.physics import PAULIS, SI
    ps = (SI,) + PAULIS
    P16 = np.stack([np.stack([np.kron(a, b) for b in ps]) for a in ps])
    n = node.shape[-2]
    iu, ju = np.triu_indices(n, 1)
    K = node.shape[0]
    c = np.zeros((K, len(iu), 4, 4))
    c[..., 0, 0] = 1
    c[..., 1:, 0] = node[:, iu]
    c[..., 0, 1:] = node[:, ju]
    c[..., 1:, 1:] = edge[:, iu, ju].reshape(K, len(iu), 3, 3)
    rho = 0.25 * np.einsum("kpab,abxy->kpxy", c, P16)
    return np.linalg.eigvalsh(rho)[..., 0].min(-1)


def _pack(preds, tgt_n, tgt_e, attrs, J, h):
    from eval.metrics import fidelity_pairs, rmse_per_traj
    out_preds = {}
    for k, (pn, pe) in preds.items():
        K = pn.shape[0]
        rn, re = rmse_per_traj(pn[None], tgt_n[None, :K], pe[None], tgt_e[None, :K])
        fid = fidelity_pairs(pn[None], tgt_n[None, :K], pe[None], tgt_e[None, :K])[0]
        d = dict(node=_r(pn, 4), rmse_n=_r(rn[0], 5), rmse_e=_r(re[0], 5), fid2=_r(fid, 5),
                 lam_min=_r(lam_min(pn.astype(np.float64), pe.astype(np.float64)), 5))
        # edge predictions only for ZZ, XX and YZ channels to keep the file small
        d["edge_sel"] = {c: _r(pe[..., ci], 4) for c, ci in (("xx", 0), ("yz", 5), ("zz", 8))}
        if attrs.get("family") in ("tfim", "lr_ising", "chain", "chain_dis"):
            d["energy"] = _r(tfim_energy(pn, pe, J, h), 5)
        out_preds[k] = d
    return out_preds


def _predict(model, node, edge, dt, T, H, block=None, return_attn=False):
    """Model rollout of one trajectory from context end T: one shot, or in blocks fed back as context."""
    import torch
    from model.propagator import block_rollout
    a = (torch.tensor(node[None, : T + 1 + H]), torch.tensor(edge[None, : T + 1 + H]),
         torch.tensor([dt], dtype=torch.float32), torch.tensor([[T]]), torch.tensor([T]))
    with torch.no_grad():
        if not block:
            return model(*a, horizon=H, return_attn=return_attn)
        parts = [p for p, _ in block_rollout(model, *a, H, block, return_attn=return_attn)]
    return dict(parts[0], node=torch.cat([p["node"] for p in parts], 2), edge=torch.cat([p["edge"] for p in parts], 2))


def sample_block(data, idx, T, horizon, ckpt, baselines, device="cpu", sample_T=(), block=None, start=None):
    """One test trajectory with the predictions of the model and of the baselines; start: every context T ends at this
    step (window t0 = start - T, protocol B), else it starts at t0 = 0."""
    from eval.baselines import BASELINES
    with h5py.File(data, "r") as f:
        attrs = dict(f.attrs)
        node, edge = f["node"][idx], f["edge"][idx]
        J, h, adj, seed, dt = f["J"][idx], f["h"][idx], f["adj"][idx], f["seed"][idx], f["dt"][idx]
        if "fam" in f:  # mixed file: the family of this trajectory
            attrs["family"] = f["fam"][idx].decode()
    L, n = node.shape[:2]
    t0 = 0 if start is None else start - T
    Hk = min(horizon, L - 1 - T - t0)
    ctx_n, ctx_e = node[t0: t0 + T + 1], edge[t0: t0 + T + 1]
    tgt_n, tgt_e = node[t0 + T + 1: t0 + T + 1 + Hk], edge[t0 + T + 1: t0 + T + 1 + Hk]
    preds, extra = {}, {}
    if ckpt:
        import torch
        from data.dataset import collate, gather_targets  # noqa: F401
        from eval.evaluate import load_model
        model, ck = load_model(ckpt, torch.device(device))
        H_model = Hk if model.head_type == "A" else min(Hk, model.horizon)
        p = _predict(model, node[t0:], edge[t0:], dt, T, H_model, block, return_attn=True)
        name = f"model({model.head_type})"
        preds[name] = (p["node"][0, 0].numpy(), p["edge"][0, 0].numpy())
        if "probe" in p:
            extra["probe"] = dict(h=_r(p["probe"]["h"][0].numpy(), 4), J=_r(p["probe"]["J"][0].numpy(), 4),
                                  adj=_r(torch.sigmoid(p["probe"]["adj_logit"][0]).numpy(), 4))
        if "G" in p:  # block norms of the effective generator, for the a-posteriori read-out
            from eval.metrics import block_norms
            extra["G_norm"] = _r(block_norms(p["G"].numpy(), n)[0], 4)
        if "gate" in p:
            extra["gate"] = _r(p["gate"][0, 0].numpy(), 4)
            ev = np.linalg.eigvals(p["G"][0].double().numpy())
            extra["G_eig"] = dict(re=_r(ev.real, 5), im=_r(ev.imag, 5),
                                  max_re=float(ev.real.max()), S_F=float(p["S_F"][0, 0]))
            extra["theta"] = _r(p["theta"][0, 0].numpy(), 4)
            if "diag_norm" in p:
                extra["diag_norm"] = _r(p["diag_norm"][0, 0].numpy(), 4)
        if "attn" in p:
            a = torch.stack([x.float().mean((1, 2)) for x in p["attn"]]).mean(0)[0]
            extra["attn"] = _r((0.5 * (a + a.T)).numpy(), 4)
    for bname in baselines:
        try:
            preds[bname] = BASELINES[bname](ctx_n, ctx_e, Hk, attrs=attrs, seed=seed, t_abs=t0 + T)
        except Exception as ex:  # e.g. hl_oracle on a non-TFIM family
            print(f"  skip {bname}: {ex}")
    out_preds = _pack(preds, tgt_n, tgt_e, attrs, J, h)
    by_T = {}  # the same trajectory seen with other context lengths: predictions only, truth is shared
    for T2 in sample_T:
        t2 = 0 if start is None else start - T2
        H2 = min(horizon, L - 1 - T2 - t2)
        if T2 == T or H2 < 1 or t2 < 0:
            continue
        p2 = {}
        if ckpt:
            q = _predict(model, node[t2:], edge[t2:], dt, T2, H2 if model.head_type == "A" else min(H2, model.horizon), block)
            p2[name] = (q["node"][0, 0].numpy(), q["edge"][0, 0].numpy())
        for bname in baselines:
            try:
                p2[bname] = BASELINES[bname](node[t2: t2 + T2 + 1], edge[t2: t2 + T2 + 1], H2, attrs=attrs, seed=seed, t_abs=t2 + T2)
            except Exception as ex:
                print(f"  skip {bname} at T={T2}: {ex}")
        e2 = t2 + T2 + 1
        by_T[str(T2)] = dict(T=int(T2), t0=int(t2), H=int(H2), preds=_pack(p2, node[e2: e2 + H2], edge[e2: e2 + H2], attrs, J, h))
    end = max([t0 + T + Hk] + [v["t0"] + v["T"] + v["H"] for v in by_T.values()])
    full_n, full_e = node[: end + 1], edge[: end + 1]
    s = dict(by_T=by_T, dataset=data, index=int(idx), seed=int(seed), n=int(n), dt=float(dt), T=int(T), t0=int(t0), H=int(Hk),
             family=str(attrs.get("family")), J=_r(J, 4), h=_r(h, 4), adj=np.asarray(adj).astype(int).tolist(),
             node=_r(full_n, 4),
             edge_sel={c: _r(full_e[..., ci], 4) for c, ci in (("xx", 0), ("yz", 5), ("zz", 8))},
             lam_min_true=_r(lam_min(full_n.astype(np.float64), full_e.astype(np.float64)), 5),
             preds=out_preds, **extra)
    if attrs.get("family") in ("tfim", "lr_ising", "chain", "chain_dis"):
        s["energy_true"] = _r(tfim_energy(full_n, full_e, J, h), 5)
    return s


def add_export_args(ap: argparse.ArgumentParser) -> None:
    """Arguments selecting what goes into the export (shared with tools.publish_dashboard)."""
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", nargs="*", default=[], help="HDF5 files; the first is used for the sample")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--baselines", nargs="*", default=["persistence", "dmd", "dmd4", "oracle", "hl_oracle"])
    ap.add_argument("--sample-T", type=int, nargs="*", default=[8, 16, 32, 64, 128],
                    help="other context lengths for the example trajectory (dashboard T switch)")
    ap.add_argument("--block", type=int, default=None, help="example rollout of the model in blocks fed back as context")
    ap.add_argument("--examples", type=int, nargs="*", default=[],
                    help="indices of more example trajectories, stored in `examples` (for figures, not shown on the dashboard)")
    ap.add_argument("--examples-T", type=int, nargs="+", default=[16, 32], help="context lengths of the examples")
    ap.add_argument("--examples-start", type=int, default=None, help="examples with every context ending at this step")


def build_export(a: argparse.Namespace, notes: str = "") -> dict:
    """Runs, results, datasets and the sample rollout selected by add_export_args, as the
    JSON-ready dict of the dashboard (schema hbicp-dashboard/1)."""
    out = dict(schema="hbicp-dashboard/1", generated_at=_dt.datetime.now().isoformat(timespec="seconds"),
               git_commit=git_commit(), notes=notes,
               runs=load_runs(a.runs) if os.path.isdir(a.runs) else [],
               results=load_results(a.results) if os.path.isdir(a.results) else [],
               datasets=[dataset_info(p) for p in a.data if os.path.exists(p)])
    if a.data and os.path.exists(a.data[0]):
        out["sample"] = sample_block(a.data[0], a.sample, a.T, a.horizon, a.ckpt, a.baselines, sample_T=a.sample_T, block=a.block)
        bl = [b for b in a.baselines if b == "dmd"]  # true, model and DMD only: keeps the export small
        out["examples"] = [sample_block(a.data[0], i, a.examples_T[0], a.horizon, a.ckpt, bl, sample_T=a.examples_T[1:],
                                         block=a.block, start=a.examples_start) for i in a.examples]
    return _clean(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    add_export_args(ap)
    ap.add_argument("--notes", default="", help="free text shown on the dashboard")
    ap.add_argument("--out", default="dashboard_data.json")
    a = ap.parse_args()
    out = build_export(a, a.notes)
    with open(a.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.2f} MB): {len(out['runs'])} runs, "
          f"{len(out['results'])} result sets, {len(out['datasets'])} datasets")


if __name__ == "__main__":
    main()
