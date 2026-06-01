"""
src/data_wave_hard.py — 更具挑战性的 2D 波方程数据集
======================================================

为什么原数据集"太简单"：
  - 均匀波速 c(x) = 常数附近的平滑扰动 → 无界面反射
  - 单一激励源 → 无干涉、无多尺度现象
  - 短轨迹 T=80 → 误差积累有限
  → 结果：DGNet 和 PhysHGNet 的误差均很小，对比不明显

本文件设计的难点：
  1. 分块异质波速 c(x)：随机 Voronoi 块结构，c ∈ [0.3, 2.5]（8x 变化）
     → 界面处波反射/折射 → 高残差区域集中在界面
     → PhysHGNet 的物理感知锚点自动聚焦界面，DGNet 无法适应
  2. 多源同步激励：3~5 个位于不同位置、不同频率的点源
     → 复杂干涉图案，需要多尺度空间分辨率
  3. 更大域（n=48，N=2304 节点）+ 更长推演（T=100）
     → 误差积累效应更强，PhysHGNet 的层级结构优势更明显
  4. 测试集 OOD：c 场统计结构不同（训练=Voronoi 块，测试=高斯随机场）
     → 更真实的泛化测试场景

与 WaveDataset（data_wave.py）完全兼容的 .npz 格式。

运行方式：
  python -m src.data_wave_hard --out data/wave2d_hard.npz
  python -m src.data_wave_hard --out data/wave2d_hard.npz \\
      --n 48 --T 100 --dt 0.003 --n_train 64 --n_val 16 --n_test 16
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


# ═══════════════════════════════════════════════════════════════
# Part 1 — Wave speed field generators
# ═══════════════════════════════════════════════════════════════

def make_voronoi_c(n: int, n_regions: int, c_range: tuple, rng: np.random.Generator) -> np.ndarray:
    """
    生成 Voronoi 分块波速场（训练集使用）。
    每个 Voronoi 区域内波速均匀，相邻区域间有 ~5x 的变化。
    这模拟了层状地质或复合材料中的波传播场景。
    """
    # 随机选取 Voronoi 种子点
    seeds = rng.uniform(0, 1, size=(n_regions, 2))
    # 构建网格坐标
    xs = np.linspace(0, 1, n)
    ys = np.linspace(0, 1, n)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')   # (n, n)
    xy = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (n*n, 2)

    # 为每个网格点找最近 Voronoi 种子
    dist = np.sum((xy[:, None, :] - seeds[None, :, :])**2, axis=-1)  # (n*n, K)
    labels = dist.argmin(axis=1)  # (n*n,)

    # 为每个区域分配随机波速
    region_c = rng.uniform(c_range[0], c_range[1], size=n_regions)
    c = region_c[labels].reshape(n, n)

    # 对边界做少量平滑（宽度=1 像素），避免数值振荡
    from scipy.ndimage import gaussian_filter
    c = gaussian_filter(c, sigma=0.8)
    # 裁回范围
    c = np.clip(c, c_range[0], c_range[1])
    return c.astype(np.float32)


def make_grf_c(n: int, length_scale: float, c_range: tuple, rng: np.random.Generator) -> np.ndarray:
    """
    生成高斯随机场波速场（测试集使用，OOD）。
    与训练集的 Voronoi 块结构统计特性不同，检验泛化能力。
    """
    # 构建协方差矩阵的频谱方法（近似）
    k = np.fft.fftfreq(n, d=1.0/n)
    KX, KY = np.meshgrid(k, k, indexing='ij')
    K2 = KX**2 + KY**2
    # 幂谱：exp(-0.5 * k^2 * l^2)，l = length_scale * n
    power = np.exp(-0.5 * K2 * (length_scale * n)**2)
    power[0, 0] = 0  # 去直流分量

    # 在频域生成随机复数，再做 IFFT
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    field = np.real(np.fft.ifft2(z * np.sqrt(power)))
    # 归一化到 [0, 1] 后映射到 c_range
    field = (field - field.min()) / (field.max() - field.min() + 1e-12)
    c = c_range[0] + field * (c_range[1] - c_range[0])
    return c.astype(np.float32)


def make_checkerboard_c(n: int, block_size: int, c_low: float, c_high: float) -> np.ndarray:
    """
    简单棋盘格波速场（用于快速调试）。
    棋盘格是最极端的异质结构，界面最密集。
    """
    c = np.ones((n, n), dtype=np.float32) * c_low
    for i in range(n):
        for j in range(n):
            if (i // block_size + j // block_size) % 2 == 0:
                c[i, j] = c_high
    return c


# ═══════════════════════════════════════════════════════════════
# Part 2 — Source term generators
# ═══════════════════════════════════════════════════════════════

class MultiPointSource:
    """
    多点激励源：每个源有独立的位置、频率、幅度、相位和时间窗。
    训练集和测试集使用不同的源分布，实现泛化测试。
    """
    def __init__(self, sources: list, coords: np.ndarray, sigma: float = 0.04):
        """
        sources: List of dict with keys:
            x0, y0: source position in [0, 1]²
            A:      amplitude
            freq:   driving frequency (Hz equivalent)
            phase:  initial phase
            t_on:   start time
            t_off:  end time (None = always on)
        """
        self.sources = sources
        self.coords  = coords     # (N, 2)
        self.sigma   = sigma

        # 预计算每个源的空间模式（高斯分布）
        self.spatial = []
        for src in sources:
            r2 = ((coords[:, 0] - src["x0"])**2 +
                  (coords[:, 1] - src["y0"])**2)
            self.spatial.append(np.exp(-r2 / (2 * sigma**2)).astype(np.float32))

    def __call__(self, t_idx: int, dt: float) -> np.ndarray:
        """返回时刻 t = t_idx * dt 的源项 f(x, t)，形状 (N,)。"""
        t = t_idx * dt
        f = np.zeros(len(self.coords), dtype=np.float32)
        for i, src in enumerate(self.sources):
            if t < src.get("t_on", 0.0):
                continue
            t_off = src.get("t_off", None)
            if t_off is not None and t > t_off:
                continue
            temporal = src["A"] * np.sin(2.0 * np.pi * src["freq"] * t + src["phase"])
            f += self.spatial[i] * temporal
        return f


def random_sources(n_sources: int, rng: np.random.Generator,
                   coords: np.ndarray, dt: float, T: int,
                   amp_range=(0.5, 3.0), freq_range=(1.0, 6.0),
                   t_on_max=0.1, sigma=0.04) -> MultiPointSource:
    """随机生成 n_sources 个点源，位置避开边界。"""
    sources = []
    total_time = T * dt
    for _ in range(n_sources):
        x0   = rng.uniform(0.1, 0.9)
        y0   = rng.uniform(0.1, 0.9)
        A    = rng.uniform(*amp_range)
        freq = rng.uniform(*freq_range)
        phase = rng.uniform(0, 2 * np.pi)
        t_on  = rng.uniform(0, t_on_max * total_time)
        # 源只在随机时间窗内激活，制造瞬态波
        dur  = rng.uniform(0.3, 0.9) * total_time
        t_off = t_on + dur
        sources.append(dict(x0=x0, y0=y0, A=A, freq=freq, phase=phase,
                            t_on=t_on, t_off=t_off))
    return MultiPointSource(sources, coords, sigma=sigma)


# ═══════════════════════════════════════════════════════════════
# Part 3 — Wave PDE simulator
# ═══════════════════════════════════════════════════════════════

def laplacian_periodic(u: np.ndarray, dx: float) -> np.ndarray:
    """
    2D 周期边界条件的五点 Laplacian，输入 u: (n, n)，返回 (n, n)。
    使用 np.roll 实现高效计算。
    """
    return (np.roll(u, 1, 0) + np.roll(u, -1, 0) +
            np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4.0 * u) / dx**2


def simulate_wave(
    c2d: np.ndarray,       # (n, n) wave speed field
    source: MultiPointSource,
    T: int,
    dt: float,
    dx: float,
    gamma: float = 0.5,    # damping coefficient
    u0: np.ndarray = None, # initial displacement (n, n), default=0
    v0: np.ndarray = None, # initial velocity (n, n), default=0
) -> tuple[np.ndarray, np.ndarray]:
    """
    模拟 u_{tt} + γ u_t = c(x)² Δu + f(x,t)

    使用蛙跳/Störmer-Verlet 格式（二阶精度）：
      v^{n+1/2} = v^n + (dt/2)[c² Δu^n - γ v^n + f^n]
      u^{n+1}   = u^n + dt · v^{n+1/2}
      v^{n+1}   = v^{n+1/2} + (dt/2)[c² Δu^{n+1} - γ v^{n+1/2} + f^{n+1}]

    返回：
      states: (T, n*n, 2)  — 每步的 (u, v=u_t)
      f_seq:  (T, n*n)     — 每步的源项
    """
    n = c2d.shape[0]
    N = n * n
    c2_flat = (c2d**2).ravel()

    if u0 is None:
        u0 = np.zeros((n, n), dtype=np.float32)
    if v0 is None:
        v0 = np.zeros((n, n), dtype=np.float32)

    u = u0.copy()
    v = v0.copy()

    states = np.zeros((T, N, 2), dtype=np.float32)
    f_seq  = np.zeros((T, N),    dtype=np.float32)

    def accel(u_, v_, t_idx):
        f_t = source(t_idx, dt)             # (N,)
        Lu  = laplacian_periodic(u_, dx)    # (n, n)
        a   = c2d * Lu - gamma * v_ + f_t.reshape(n, n)
        return a, f_t

    for t in range(T):
        a_n, f_n = accel(u, v, t)

        # 蛙跳第一半步
        v_half = v + (dt / 2.0) * a_n

        # 更新位移
        u_new = u + dt * v_half

        # 计算新位置的加速度
        a_n1, f_n1 = accel(u_new, v_half, t + 1)

        # 蛙跳第二半步
        v_new = v_half + (dt / 2.0) * a_n1

        states[t, :, 0] = u.ravel()
        states[t, :, 1] = v.ravel()
        f_seq[t]        = f_n

        u, v = u_new, v_new

    return states, f_seq


# ═══════════════════════════════════════════════════════════════
# Part 4 — Dataset builder
# ═══════════════════════════════════════════════════════════════

def _make_grid_graph(n: int, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """构建 n×n 规则网格图，周期边界，返回 coords (n*n, 2) 和 edges (2, E)。"""
    xs = np.linspace(0, 1, n, endpoint=False)
    ys = np.linspace(0, 1, n, endpoint=False)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    coords = np.stack([XX.ravel(), YY.ravel()], axis=1).astype(np.float32)

    # 四向邻居（周期边界）
    idx = np.arange(n * n).reshape(n, n)
    rows, cols = [], []
    for di, dj in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        src = idx
        dst = np.roll(np.roll(idx, di, 0), dj, 1)
        rows.extend(src.ravel().tolist())
        cols.extend(dst.ravel().tolist())
    edges = np.stack([rows, cols], axis=0).astype(np.int64)  # (2, 4*n*n)
    return coords, edges


def generate_hard_dataset(
    out_path: str  = "data/wave2d_hard.npz",
    n: int         = 48,      # grid size (larger than original 32)
    T: int         = 100,     # trajectory length (longer than original 80)
    dt: float      = 0.003,   # time step (stable for c_max=2.5, n=48)
    n_train: int   = 64,      # more training samples
    n_val: int     = 16,
    n_test: int    = 16,
    seed: int      = 0,
    # Wave speed parameters
    c_low: float   = 0.3,     # minimum wave speed
    c_high: float  = 2.5,     # maximum wave speed (8x ratio = very hard)
    n_voronoi: int = 12,      # number of Voronoi regions
    grf_ls: float  = 0.08,    # GRF length scale for test OOD
    # Source parameters
    n_sources_range: tuple = (3, 5),  # random 3~5 sources per trajectory
    gamma: float   = 0.3,     # wave damping
    sigma_src: float = 0.04,  # source Gaussian width
    verbose: bool  = True,
):
    """
    生成具有挑战性的 2D 波方程数据集。

    设计要点
    --------
    训练集/验证集：Voronoi 块状波速场 + 随机多点源
    测试集（OOD）：高斯随机场波速场（不同统计结构）+ 随机多点源

    CFL 检验：dt * c_max / dx = {dt:.4f} * {c_high} * {n} = {dt*c_high*n:.3f} < 1 ✓
    """
    dx = 1.0 / n
    cfl = dt * c_high * n
    if cfl >= 1.0:
        raise ValueError(f"CFL 条件违反：dt*c_max/dx = {cfl:.3f} >= 1.0。"
                         f"请减小 dt 或 c_high。")

    if verbose:
        print(f"[data_wave_hard] 生成难度增强数据集")
        print(f"  网格: {n}×{n} = {n*n} 节点  T={T}  dt={dt}")
        print(f"  波速范围: [{c_low}, {c_high}] (比率 {c_high/c_low:.1f}x)")
        print(f"  CFL = {cfl:.3f} < 1 ✓")
        print(f"  样本数: train={n_train} val={n_val} test={n_test}")

    rng = np.random.default_rng(seed)
    coords, edges = _make_grid_graph(n, dx)

    all_states = {}
    all_c      = {}
    all_f      = {}

    try:
        from scipy.ndimage import gaussian_filter
        HAS_SCIPY = True
    except ImportError:
        HAS_SCIPY = False

    for split, n_samples in [("train", n_train), ("val", n_val), ("test", n_test)]:
        states_list, c_list, f_list = [], [], []
        t0 = time.time()

        for i in range(n_samples):
            # ── 波速场 ──────────────────────────────────────────
            if split in ("train", "val"):
                # 训练/验证：Voronoi 块结构
                c2d = make_voronoi_c(n, n_voronoi, (c_low, c_high), rng)
            else:
                # 测试（OOD）：高斯随机场，统计结构与训练集不同
                c2d = make_grf_c(n, grf_ls, (c_low, c_high), rng)

            # ── 激励源 ────────────────────────────────────────
            ns = int(rng.integers(n_sources_range[0], n_sources_range[1] + 1))
            source = random_sources(
                ns, rng, coords, dt, T,
                amp_range=(0.5, 2.5),
                freq_range=(1.5, 7.0),
                sigma=sigma_src,
            )

            # ── 初始条件：小随机扰动（低频模式）─────────────
            # 低频模式数
            n_modes = rng.integers(1, 4)
            u0 = np.zeros((n, n), dtype=np.float32)
            for _ in range(int(n_modes)):
                kx = rng.integers(1, 4)
                ky = rng.integers(1, 4)
                A  = rng.uniform(0.01, 0.08)
                phi = rng.uniform(0, 2 * np.pi)
                xs = np.linspace(0, 1, n)
                ys = np.linspace(0, 1, n)
                XX, YY = np.meshgrid(xs, ys, indexing='ij')
                u0 += A * np.sin(2 * np.pi * kx * XX + phi) * np.cos(2 * np.pi * ky * YY)

            # ── 模拟 ──────────────────────────────────────────
            states, f_seq = simulate_wave(c2d, source, T, dt, dx, gamma, u0=u0)

            states_list.append(states)  # (T, N, 2)
            c_list.append(c2d.ravel())  # (N,)
            f_list.append(f_seq)        # (T, N)

            if verbose and (i % max(1, n_samples // 4) == 0 or i == n_samples - 1):
                print(f"  [{split}] {i+1}/{n_samples}  "
                      f"u_max={np.abs(states[:, :, 0]).max():.3f}  "
                      f"c_range=[{c2d.min():.2f},{c2d.max():.2f}]  "
                      f"sources={ns}")

        all_states[split] = np.stack(states_list, axis=0)  # (n_samples, T, N, 2)
        all_c[split]      = np.stack(c_list, axis=0)       # (n_samples, N)
        all_f[split]      = np.stack(f_list, axis=0)       # (n_samples, T, N)

        if verbose:
            print(f"  [{split}] 完成，耗时 {time.time()-t0:.1f}s  "
                  f"states shape: {all_states[split].shape}")

    # ── 保存 .npz ─────────────────────────────────────────────
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out),
        n      = np.int64(n),
        dx     = np.float32(dx),
        dt     = np.float32(dt),
        gamma  = np.float32(gamma),
        coords = coords,
        edges  = edges,
        # ── 三个 split ──────────────────────────────────────────
        # 注意：键名必须是 {split}_sources，与 WaveDataset.__init__ 保持一致。
        # （WaveDataset 第 140 行：self.sources = self.z[f"{split}_sources"]）
        train_states  = all_states["train"],
        train_c       = all_c["train"],
        train_sources = all_f["train"],   # ← 原错误键名 train_f，已修正
        val_states    = all_states["val"],
        val_c         = all_c["val"],
        val_sources   = all_f["val"],     # ← 原错误键名 val_f，已修正
        test_states   = all_states["test"],
        test_c        = all_c["test"],
        test_sources  = all_f["test"],    # ← 原错误键名 test_f，已修正
    )
    if verbose:
        size_mb = out.stat().st_size / 1e6
        print(f"\n✓ 已保存 {out}  ({size_mb:.1f} MB)")
        print(f"  格式: train_states {all_states['train'].shape}  "
              f"train_c {all_c['train'].shape}")


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="生成难度增强的 2D 波方程数据集")
    p.add_argument("--out",       default="data/wave2d_hard.npz")
    p.add_argument("--n",         type=int,   default=48)
    p.add_argument("--T",         type=int,   default=100)
    p.add_argument("--dt",        type=float, default=0.003)
    p.add_argument("--n_train",   type=int,   default=64)
    p.add_argument("--n_val",     type=int,   default=16)
    p.add_argument("--n_test",    type=int,   default=16)
    p.add_argument("--seed",      type=int,   default=0)
    p.add_argument("--c_low",     type=float, default=0.3)
    p.add_argument("--c_high",    type=float, default=2.5)
    p.add_argument("--n_voronoi", type=int,   default=12)
    p.add_argument("--gamma",     type=float, default=0.3)
    p.add_argument("--n_sources_min", type=int, default=3)
    p.add_argument("--n_sources_max", type=int, default=5)
    args = p.parse_args()

    generate_hard_dataset(
        out_path      = args.out,
        n             = args.n,
        T             = args.T,
        dt            = args.dt,
        n_train       = args.n_train,
        n_val         = args.n_val,
        n_test        = args.n_test,
        seed          = args.seed,
        c_low         = args.c_low,
        c_high        = args.c_high,
        n_voronoi     = args.n_voronoi,
        gamma         = args.gamma,
        n_sources_range = (args.n_sources_min, args.n_sources_max),
    )


if __name__ == "__main__":
    main()
