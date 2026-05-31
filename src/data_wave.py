
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .graph_ops import build_grid_graph_numpy


def periodic_laplacian_np(u: np.ndarray, dx: float) -> np.ndarray:
    return (
        np.roll(u, 1, axis=0)
        + np.roll(u, -1, axis=0)
        + np.roll(u, 1, axis=1)
        + np.roll(u, -1, axis=1)
        - 4.0 * u
    ) / (dx * dx)


def gaussian_field(coords, center, width, amp):
    delta = coords - np.asarray(center, dtype=np.float32)[None, :]
    delta = delta - np.round(delta)
    r2 = (delta * delta).sum(axis=-1)
    return amp * np.exp(-r2 / (2.0 * width * width))


def random_smooth_field(rng, coords, n_bumps, amp_scale, width_range=(0.05, 0.18)):
    f = np.zeros(coords.shape[0], dtype=np.float32)
    for _ in range(n_bumps):
        center = rng.uniform(0.0, 1.0, size=2)
        width = rng.uniform(width_range[0], width_range[1])
        amp = rng.normal(0.0, amp_scale)
        f += gaussian_field(coords, center, width, amp).astype(np.float32)
    return f


def make_wave_speed(rng, coords, shifted=False):
    f = random_smooth_field(rng, coords, n_bumps=5, amp_scale=0.15)
    base = 1.0 if not shifted else 1.15
    c = base + f
    c = np.clip(c, 0.65, 1.75).astype(np.float32)
    return c[:, None]


def make_source(rng, coords, T, shifted=False):
    source = np.zeros((T, coords.shape[0], 1), dtype=np.float32)
    n_pulses = rng.integers(1, 4)
    amp_scale = 4.0 if not shifted else 5.5
    for _ in range(n_pulses):
        center = rng.uniform(0.0, 1.0, size=2)
        width = rng.uniform(0.035, 0.10)
        spatial = gaussian_field(coords, center, width, 1.0)[:, None]
        t0 = rng.uniform(0.10 * T, 0.85 * T)
        tw = rng.uniform(3.0, 9.0)
        amp = rng.normal(0.0, amp_scale)
        tt = np.arange(T, dtype=np.float32)
        temporal = np.exp(-((tt - t0) ** 2) / (2.0 * tw * tw))[:, None, None]
        source += amp * temporal * spatial[None, :, :]
    return source.astype(np.float32)


def simulate_one(rng, coords, n, T, dt, dx, damping=0.03, shifted=False):
    c = make_wave_speed(rng, coords, shifted=shifted)
    source = make_source(rng, coords, T, shifted=shifted)
    u = random_smooth_field(rng, coords, n_bumps=3, amp_scale=0.25, width_range=(0.06, 0.20)).reshape(n, n)
    v = random_smooth_field(rng, coords, n_bumps=2, amp_scale=0.06, width_range=(0.08, 0.25)).reshape(n, n)
    c_grid = c.reshape(n, n)
    states = np.zeros((T, n * n, 2), dtype=np.float32)
    states[0, :, 0] = u.reshape(-1)
    states[0, :, 1] = v.reshape(-1)

    for t in range(T - 1):
        f = source[t, :, 0].reshape(n, n)
        acc = (c_grid ** 2) * periodic_laplacian_np(u, dx) - damping * v + f
        v = v + dt * acc
        u = u + dt * v
        states[t + 1, :, 0] = u.reshape(-1)
        states[t + 1, :, 1] = v.reshape(-1)
    return states, source, c


def generate_dataset(
    out_path: str,
    n: int = 32,
    T: int = 80,
    dt: float = 0.004,
    n_train: int = 32,
    n_val: int = 8,
    n_test: int = 8,
    seed: int = 0,
):
    coords, edges, dx = build_grid_graph_numpy(n, periodic=True)
    rng = np.random.default_rng(seed)

    def make_split(count, shifted=False):
        states, sources, speeds = [], [], []
        for _ in range(count):
            s, q, c = simulate_one(rng, coords, n, T, dt, dx, shifted=shifted)
            states.append(s)
            sources.append(q)
            speeds.append(c)
        return np.stack(states), np.stack(sources), np.stack(speeds)

    train_states, train_sources, train_c = make_split(n_train, shifted=False)
    val_states, val_sources, val_c = make_split(n_val, shifted=False)
    test_states, test_sources, test_c = make_split(n_test, shifted=True)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        coords=coords,
        edges=edges,
        dx=np.float32(dx),
        dt=np.float32(dt),
        n=np.int64(n),
        T=np.int64(T),
        train_states=train_states,
        train_sources=train_sources,
        train_c=train_c,
        val_states=val_states,
        val_sources=val_sources,
        val_c=val_c,
        test_states=test_states,
        test_sources=test_sources,
        test_c=test_c,
    )
    print(f"Saved wave dataset to {out} | grid={n}x{n}, T={T}, train={n_train}, val={n_val}, test={n_test}")


class WaveDataset(Dataset):
    def __init__(self, path: str, split: str):
        self.z = np.load(path)
        self.split = split
        self.states = self.z[f"{split}_states"]
        self.sources = self.z[f"{split}_sources"]
        self.c = self.z[f"{split}_c"]
        self.coords = self.z["coords"].astype(np.float32)
        self.edges = self.z["edges"].astype(np.int64)
        self.n = int(self.z["n"])
        self.T = int(self.z["T"])
        self.dt = float(self.z["dt"])
        self.dx = float(self.z["dx"])

    def __len__(self):
        return self.states.shape[0]

    def __getitem__(self, idx):
        return {
            "states": torch.from_numpy(self.states[idx]).float(),
            "source_terms": torch.from_numpy(self.sources[idx]).float(),
            "c": torch.from_numpy(self.c[idx]).float(),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/wave2d.npz")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--T", type=int, default=80)
    p.add_argument("--dt", type=float, default=0.004)
    p.add_argument("--n_train", type=int, default=32)
    p.add_argument("--n_val", type=int, default=8)
    p.add_argument("--n_test", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    generate_dataset(out_path=args.out, n=args.n, T=args.T, dt=args.dt, n_train=args.n_train, n_val=args.n_val, n_test=args.n_test, seed=args.seed)


if __name__ == "__main__":
    main()
