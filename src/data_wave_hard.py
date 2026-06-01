"""
src/data_wave_hard.py — 更具挑战性的 2D 波方程数据集
======================================================

与 src/data_wave.py 里的 WaveDataset 完全兼容。

保存格式：
    coords:        (N, 2)
    edges:         (2, E)
    n:             scalar
    T:             scalar
    dx:            scalar
    dt:            scalar
    gamma:         scalar

    train_states:  (S_train, T, N, 2)
    train_sources: (S_train, T, N, 1)
    train_c:       (S_train, N, 1)

    val_states:    (S_val, T, N, 2)
    val_sources:   (S_val, T, N, 1)
    val_c:         (S_val, N, 1)

    test_states:   (S_test, T, N, 2)
    test_sources:  (S_test, T, N, 1)
    test_c:        (S_test, N, 1)

运行方式：
    python -m src.data_wave_hard \
        --out data/wave2d_hard.npz \
        --n 48 --T 100 --dt 0.003 \
        --n_train 64 --n_val 16 --n_test 16 \
        --c_low 0.3 --c_high 2.5 \
        --n_sources_min 3 --n_sources_max 5
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


# ═══════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════

def _smooth2d(x: np.ndarray, sigma: float = 0.8) -> np.ndarray:
    """
    平滑 2D 标量场。

    优先使用 scipy.ndimage.gaussian_filter；
    如果没有 scipy，则使用简单的周期卷积近似。
    """
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(x, sigma=sigma)
    except Exception:
        y = x.astype(np.float32).copy()
        n_iter = max(1, int(round(2 * sigma)))

        for _ in range(n_iter):
            y = (
                4.0 * y
                + 2.0 * np.roll(y, 1, axis=0)
                + 2.0 * np.roll(y, -1, axis=0)
                + 2.0 * np.roll(y, 1, axis=1)
                + 2.0 * np.roll(y, -1, axis=1)
                + np.roll(np.roll(y, 1, axis=0), 1, axis=1)
                + np.roll(np.roll(y, 1, axis=0), -1, axis=1)
                + np.roll(np.roll(y, -1, axis=0), 1, axis=1)
                + np.roll(np.roll(y, -1, axis=0), -1, axis=1)
            ) / 16.0

        return y.astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# Part 1 — Wave speed field generators
# ═══════════════════════════════════════════════════════════════

def make_voronoi_c(
    n: int,
    n_regions: int,
    c_range: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    生成 Voronoi 分块波速场。

    训练集 / 验证集使用：
        - 分块异质结构
        - 区域间波速跳变
        - 轻微平滑，避免界面处数值振荡
    """
    seeds = rng.uniform(0.0, 1.0, size=(n_regions, 2))

    xs = np.linspace(0.0, 1.0, n, endpoint=False)
    ys = np.linspace(0.0, 1.0, n, endpoint=False)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    xy = np.stack([xx.ravel(), yy.ravel()], axis=1)

    dist2 = np.sum((xy[:, None, :] - seeds[None, :, :]) ** 2, axis=-1)
    labels = dist2.argmin(axis=1)

    region_c = rng.uniform(c_range[0], c_range[1], size=n_regions)
    c = region_c[labels].reshape(n, n)

    c = _smooth2d(c, sigma=0.8)
    c = np.clip(c, c_range[0], c_range[1])

    return c.astype(np.float32)


def make_grf_c(
    n: int,
    length_scale: float,
    c_range: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    生成高斯随机场波速场。

    测试集使用：
        - 和训练集 Voronoi 块结构统计特性不同
        - 用于 OOD 泛化测试
    """
    k = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx ** 2 + ky ** 2

    power = np.exp(-0.5 * k2 * (length_scale * n) ** 2)
    power[0, 0] = 0.0

    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    field = np.real(np.fft.ifft2(z * np.sqrt(power)))

    field = (field - field.min()) / (field.max() - field.min() + 1e-12)
    c = c_range[0] + field * (c_range[1] - c_range[0])

    return c.astype(np.float32)


def make_checkerboard_c(
    n: int,
    block_size: int,
    c_low: float,
    c_high: float,
) -> np.ndarray:
    """
    棋盘格波速场，用于快速 debug。
    """
    c = np.full((n, n), c_low, dtype=np.float32)

    for i in range(n):
        for j in range(n):
            if (i // block_size + j // block_size) % 2 == 0:
                c[i, j] = c_high

    return c.astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# Part 2 — Source term generators
# ═══════════════════════════════════════════════════════════════

class MultiPointSource:
    """
    多点激励源。

    每个源具有：
        x0, y0: 位置
        A:      幅度
        freq:   频率
        phase:  相位
        t_on:   开启时间
        t_off:  关闭时间
    """

    def __init__(
        self,
        sources: list[dict],
        coords: np.ndarray,
        sigma: float = 0.04,
    ):
        self.sources = sources
        self.coords = coords.astype(np.float32)
        self.sigma = float(sigma)

        self.spatial: list[np.ndarray] = []

        for src in sources:
            r2 = (
                (self.coords[:, 0] - src["x0"]) ** 2
                + (self.coords[:, 1] - src["y0"]) ** 2
            )
            spatial = np.exp(-r2 / (2.0 * self.sigma ** 2))
            self.spatial.append(spatial.astype(np.float32))

    def __call__(self, t_idx: int, dt: float) -> np.ndarray:
        """
        返回时刻 t = t_idx * dt 的源项。

        输出：
            f: (N,)
        """
        t = float(t_idx) * float(dt)
        f = np.zeros(len(self.coords), dtype=np.float32)

        for i, src in enumerate(self.sources):
            if t < src.get("t_on", 0.0):
                continue

            t_off = src.get("t_off", None)
            if t_off is not None and t > t_off:
                continue

            temporal = src["A"] * np.sin(
                2.0 * np.pi * src["freq"] * t + src["phase"]
            )
            f += self.spatial[i] * np.float32(temporal)

        return f.astype(np.float32)


def random_sources(
    n_sources: int,
    rng: np.random.Generator,
    coords: np.ndarray,
    dt: float,
    T: int,
    amp_range: tuple[float, float] = (0.5, 3.0),
    freq_range: tuple[float, float] = (1.0, 6.0),
    t_on_max: float = 0.1,
    sigma: float = 0.04,
) -> MultiPointSource:
    """
    随机生成多个点源，位置避开边界。
    """
    sources: list[dict] = []
    total_time = float(T) * float(dt)

    for _ in range(n_sources):
        x0 = rng.uniform(0.1, 0.9)
        y0 = rng.uniform(0.1, 0.9)
        A = rng.uniform(*amp_range)
        freq = rng.uniform(*freq_range)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        t_on = rng.uniform(0.0, t_on_max * total_time)
        duration = rng.uniform(0.3, 0.9) * total_time
        t_off = t_on + duration

        sources.append(
            {
                "x0": float(x0),
                "y0": float(y0),
                "A": float(A),
                "freq": float(freq),
                "phase": float(phase),
                "t_on": float(t_on),
                "t_off": float(t_off),
            }
        )

    return MultiPointSource(sources, coords, sigma=sigma)


# ═══════════════════════════════════════════════════════════════
# Part 3 — Wave PDE simulator
# ═══════════════════════════════════════════════════════════════

def laplacian_periodic(u: np.ndarray, dx: float) -> np.ndarray:
    """
    2D 周期边界五点 Laplacian。
    """
    return (
        np.roll(u, 1, axis=0)
        + np.roll(u, -1, axis=0)
        + np.roll(u, 1, axis=1)
        + np.roll(u, -1, axis=1)
        - 4.0 * u
    ) / (dx ** 2)


def simulate_wave(
    c2d: np.ndarray,
    source: MultiPointSource,
    T: int,
    dt: float,
    dx: float,
    gamma: float = 0.5,
    u0: np.ndarray | None = None,
    v0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    模拟：

        u_tt + gamma * u_t = c(x)^2 * Δu + f(x, t)

    返回：
        states: (T, N, 2)，最后一维是 [u, v]
        f_seq:  (T, N)
    """
    n = int(c2d.shape[0])
    N = n * n

    c2d = c2d.astype(np.float32)
    c2 = c2d ** 2

    if u0 is None:
        u0 = np.zeros((n, n), dtype=np.float32)
    if v0 is None:
        v0 = np.zeros((n, n), dtype=np.float32)

    u = u0.astype(np.float32).copy()
    v = v0.astype(np.float32).copy()

    states = np.zeros((T, N, 2), dtype=np.float32)
    f_seq = np.zeros((T, N), dtype=np.float32)

    def accel(
        u_: np.ndarray,
        v_: np.ndarray,
        t_idx: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        f_t = source(t_idx, dt)
        Lu = laplacian_periodic(u_, dx).astype(np.float32)

        # 注意这里必须是 c^2 * Laplacian，不是 c * Laplacian。
        a = c2 * Lu - np.float32(gamma) * v_ + f_t.reshape(n, n)
        return a.astype(np.float32), f_t.astype(np.float32)

    for t in range(T):
        a_n, f_n = accel(u, v, t)

        v_half = v + np.float32(dt / 2.0) * a_n
        u_new = u + np.float32(dt) * v_half

        a_np1, _ = accel(u_new, v_half, t + 1)
        v_new = v_half + np.float32(dt / 2.0) * a_np1

        states[t, :, 0] = u.ravel()
        states[t, :, 1] = v.ravel()
        f_seq[t] = f_n

        u = u_new.astype(np.float32)
        v = v_new.astype(np.float32)

        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise FloatingPointError(
                f"Wave simulation became non-finite at step {t}. "
                f"Try smaller dt, smaller c_high, or stronger gamma."
            )

    return states, f_seq


# ═══════════════════════════════════════════════════════════════
# Part 4 — Dataset builder
# ═══════════════════════════════════════════════════════════════

def _make_grid_graph(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """
    构建 n×n 周期规则网格图。

    返回：
        coords: (N, 2)
        edges:  (2, 4N)
        dx:     1 / n
    """
    dx = 1.0 / float(n)

    xs = np.linspace(0.0, 1.0, n, endpoint=False)
    ys = np.linspace(0.0, 1.0, n, endpoint=False)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    coords = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

    idx = np.arange(n * n).reshape(n, n)
    rows: list[int] = []
    cols: list[int] = []

    for di, dj in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        src = idx
        dst = np.roll(np.roll(idx, di, axis=0), dj, axis=1)
        rows.extend(src.ravel().tolist())
        cols.extend(dst.ravel().tolist())

    edges = np.stack([rows, cols], axis=0).astype(np.int64)

    return coords, edges, dx


def _make_low_freq_u0(
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    低频随机初始位移。
    """
    xs = np.linspace(0.0, 1.0, n, endpoint=False)
    ys = np.linspace(0.0, 1.0, n, endpoint=False)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    u0 = np.zeros((n, n), dtype=np.float32)
    n_modes = int(rng.integers(1, 4))

    for _ in range(n_modes):
        kx = int(rng.integers(1, 4))
        ky = int(rng.integers(1, 4))
        A = float(rng.uniform(0.01, 0.08))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))

        u0 += (
            A
            * np.sin(2.0 * np.pi * kx * xx + phi)
            * np.cos(2.0 * np.pi * ky * yy)
        ).astype(np.float32)

    return u0.astype(np.float32)


def generate_hard_dataset(
    out_path: str = "data/wave2d_hard.npz",
    n: int = 48,
    T: int = 100,
    dt: float = 0.003,
    n_train: int = 64,
    n_val: int = 16,
    n_test: int = 16,
    seed: int = 0,
    c_low: float = 0.3,
    c_high: float = 2.5,
    n_voronoi: int = 12,
    grf_ls: float = 0.08,
    n_sources_range: tuple[int, int] = (3, 5),
    gamma: float = 0.3,
    sigma_src: float = 0.04,
    verbose: bool = True,
) -> None:
    """
    生成 hard 版 2D 波方程数据集。

    训练 / 验证：
        Voronoi 块状波速场 + 随机多点源

    测试：
        GRF 波速场 + 随机多点源

    显式二维波方程稳定条件近似：
        dt * c_max / dx < 1 / sqrt(2)
    """
    coords, edges, dx = _make_grid_graph(n)

    cfl = float(dt) * float(c_high) / float(dx)
    cfl_limit = 1.0 / np.sqrt(2.0)

    if cfl >= 0.95 * cfl_limit:
        raise ValueError(
            f"CFL 条件可能不稳定：dt*c_max/dx = {cfl:.3f}, "
            f"建议小于 {0.95 * cfl_limit:.3f}。"
            f"请减小 dt 或 c_high。"
        )

    if n_sources_range[0] <= 0:
        raise ValueError("n_sources_min must be positive.")

    if n_sources_range[1] < n_sources_range[0]:
        raise ValueError("n_sources_max must be >= n_sources_min.")

    if verbose:
        print("[data_wave_hard] generating hard 2D wave dataset")
        print(f"  grid: {n} x {n} = {n * n} nodes")
        print(f"  T={T}, dt={dt}, dx={dx:.6f}")
        print(f"  c range: [{c_low}, {c_high}], ratio={c_high / c_low:.1f}x")
        print(f"  CFL={cfl:.3f}, limit≈{cfl_limit:.3f}")
        print(f"  samples: train={n_train}, val={n_val}, test={n_test}")

    rng = np.random.default_rng(seed)

    all_states: dict[str, np.ndarray] = {}
    all_c: dict[str, np.ndarray] = {}
    all_f: dict[str, np.ndarray] = {}

    split_specs = [
        ("train", int(n_train)),
        ("val", int(n_val)),
        ("test", int(n_test)),
    ]

    for split, n_samples in split_specs:
        states_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        f_list: list[np.ndarray] = []

        t0 = time.time()

        for i in range(n_samples):
            if split in ("train", "val"):
                c2d = make_voronoi_c(
                    n=n,
                    n_regions=n_voronoi,
                    c_range=(c_low, c_high),
                    rng=rng,
                )
            else:
                c2d = make_grf_c(
                    n=n,
                    length_scale=grf_ls,
                    c_range=(c_low, c_high),
                    rng=rng,
                )

            ns = int(rng.integers(n_sources_range[0], n_sources_range[1] + 1))

            source = random_sources(
                n_sources=ns,
                rng=rng,
                coords=coords,
                dt=dt,
                T=T,
                amp_range=(0.5, 2.5),
                freq_range=(1.5, 7.0),
                sigma=sigma_src,
            )

            u0 = _make_low_freq_u0(n, rng)
            v0 = np.zeros((n, n), dtype=np.float32)

            states, f_seq = simulate_wave(
                c2d=c2d,
                source=source,
                T=T,
                dt=dt,
                dx=dx,
                gamma=gamma,
                u0=u0,
                v0=v0,
            )

            # 与 WaveDataset 完全兼容：
            # states:  (T, N, 2)
            # c:       (N, 1)
            # sources: (T, N, 1)
            states_list.append(states.astype(np.float32))
            c_list.append(c2d.ravel()[:, None].astype(np.float32))
            f_list.append(f_seq[:, :, None].astype(np.float32))

            if verbose and (
                i % max(1, n_samples // 4) == 0 or i == n_samples - 1
            ):
                umax = float(np.abs(states[:, :, 0]).max())
                vmax = float(np.abs(states[:, :, 1]).max())
                print(
                    f"  [{split}] {i + 1}/{n_samples} "
                    f"u_max={umax:.4f} "
                    f"v_max={vmax:.4f} "
                    f"c=[{c2d.min():.2f},{c2d.max():.2f}] "
                    f"sources={ns}"
                )

        all_states[split] = np.stack(states_list, axis=0).astype(np.float32)
        all_c[split] = np.stack(c_list, axis=0).astype(np.float32)
        all_f[split] = np.stack(f_list, axis=0).astype(np.float32)

        if verbose:
            elapsed = time.time() - t0
            print(
                f"  [{split}] done in {elapsed:.1f}s | "
                f"states={all_states[split].shape}, "
                f"c={all_c[split].shape}, "
                f"sources={all_f[split].shape}"
            )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        str(out),
        coords=coords.astype(np.float32),
        edges=edges.astype(np.int64),
        dx=np.float32(dx),
        dt=np.float32(dt),
        gamma=np.float32(gamma),
        n=np.int64(n),
        T=np.int64(T),

        train_states=all_states["train"],
        train_sources=all_f["train"],
        train_c=all_c["train"],

        val_states=all_states["val"],
        val_sources=all_f["val"],
        val_c=all_c["val"],

        test_states=all_states["test"],
        test_sources=all_f["test"],
        test_c=all_c["test"],
    )

    if verbose:
        size_mb = out.stat().st_size / 1e6
        print(f"\n✓ saved to {out} ({size_mb:.1f} MB)")
        print(f"  train_states:  {all_states['train'].shape}")
        print(f"  train_sources: {all_f['train'].shape}")
        print(f"  train_c:       {all_c['train'].shape}")


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description="Generate hard 2D wave dataset")

    p.add_argument("--out", default="data/wave2d_hard.npz")
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--dt", type=float, default=0.003)

    p.add_argument("--n_train", type=int, default=64)
    p.add_argument("--n_val", type=int, default=16)
    p.add_argument("--n_test", type=int, default=16)

    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--c_low", type=float, default=0.3)
    p.add_argument("--c_high", type=float, default=2.5)
    p.add_argument("--n_voronoi", type=int, default=12)
    p.add_argument("--grf_ls", type=float, default=0.08)

    p.add_argument("--gamma", type=float, default=0.3)
    p.add_argument("--sigma_src", type=float, default=0.04)

    p.add_argument("--n_sources_min", type=int, default=3)
    p.add_argument("--n_sources_max", type=int, default=5)

    args = p.parse_args()

    generate_hard_dataset(
        out_path=args.out,
        n=args.n,
        T=args.T,
        dt=args.dt,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
        c_low=args.c_low,
        c_high=args.c_high,
        n_voronoi=args.n_voronoi,
        grf_ls=args.grf_ls,
        gamma=args.gamma,
        sigma_src=args.sigma_src,
        n_sources_range=(args.n_sources_min, args.n_sources_max),
    )


if __name__ == "__main__":
    main()
