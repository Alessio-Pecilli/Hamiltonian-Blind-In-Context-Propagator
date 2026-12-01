"""True quantum states of an existing trajectory file, regenerated from the stored seeds (simulate is deterministic).

    python -m tools.make_states datasets/n10/train.h5 datasets/n10/states_train.h5 --ntraj 4000 --workers 8

Writes psi (N, L, 2^n) complex64 for the first N trajectories. Training targets only: the models never see them at
test time. Every regenerated trajectory is checked against the stored observables.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import h5py
import numpy as np

from data.generate import simulate


def _one(args):
    n, L, dt, fam, seed, node = args
    tr = simulate(n, L, dt, fam, seed, keep_state=True, check=False)
    if np.abs(tr.node - node).max() > 1e-4:
        raise RuntimeError(f"seed {seed}: regenerated trajectory differs from the stored one")
    return tr.Psi.astype(np.complex64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--ntraj", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    with h5py.File(a.src, "r") as f:
        attrs = dict(f.attrs)
        if int(attrs.get("n_sets", 0)):
            raise ValueError("files made with --n_sets are not supported (Hamiltonian from a separate seed)")
        N = f["node"].shape[0] if a.ntraj is None else min(a.ntraj, f["node"].shape[0])
        n, L = int(attrs["n"]), f["node"].shape[1]
        fams = [x.decode() for x in f["fam"][:N]] if "fam" in f else [str(attrs["family"])] * N
        jobs = [(n, L, float(f["dt"][k]), fams[k], int(f["seed"][k]), f["node"][k]) for k in range(N)]
    with h5py.File(a.out, "w") as g:
        g.attrs.update(src=a.src, n=n)
        ds = g.create_dataset("psi", (N, L, 2 ** n), "c8", chunks=(1, 1, 2 ** n))
        with Pool(a.workers) as p:
            for k, psi in enumerate(p.imap(_one, jobs, chunksize=4)):
                ds[k] = psi
                if (k + 1) % max(1, N // 10) == 0:
                    print(f"  {k + 1}/{N}", flush=True)
    print(f"wrote {a.out} [{N} traj]")


if __name__ == "__main__":
    main()
