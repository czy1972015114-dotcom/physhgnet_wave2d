"""
visualize_anchors_temporal.py
=============================

Temporal anchor visualization for PhysHGNetWave.

Why this version exists:
  The original visualize_anchors.py only showed anchors at a single time step.
  It could not reveal how anchors move during rollout.

This script provides:
  1. Step-by-step inference and anchor recording.
  2. Four-panel snapshot for each visualized step:
       - Wave field u + current anchors
       - PDE residual field + current anchors
       - Wave speed field c + current anchors
       - Anchor statistics / progress panel
  3. anchor_summary.png:
       all anchor positions over time, colored by time step
  4. anchor_evolution.gif:
       temporal animation

Example:
  python visualize_anchors_temporal.py \
      --data data/wave2d_hard.npz \
      --ckpt runs/wave_phys_hard/best.pt \
      --out_dir figures/anchor_temporal \
      --fps 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
import matplotlib.cm as cm

import torch


# ---------------------------------------------------------------------
# Matplotlib text settings
# ---------------------------------------------------------------------
# Use an English-capable default font. All text drawn on figures below is
# English-only to avoid missing CJK glyphs showing as boxes.
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["savefig.bbox"] = "tight"


# ---------------------------------------------------------------------
# Optional dependency
# ---------------------------------------------------------------------
try:
    import imageio.v2 as imageio
    HAS_IMAGEIO = True
except ImportError:
    try:
        import imageio
        HAS_IMAGEIO = True
    except ImportError:
        HAS_IMAGEIO = False


# ---------------------------------------------------------------------
# Project modules
# ---------------------------------------------------------------------
try:
    from src.data_wave import WaveDataset
    from src.models_wave import PhysHGNetWave
except ImportError as e:
    sys.exit(f"[ERROR] Failed to import project modules. Run this script from the repository root: {e}")


# =====================================================================
# Part 1 - Model loading
# =====================================================================

def load_model_from_ckpt(
    ckpt_path: str,
    n: int,
    dx: float,
    device: torch.device,
    graph_rebuild_freq: int = 1,
) -> PhysHGNetWave:
    """
    Load a checkpoint and force graph_rebuild_freq=1 so that anchors are
    re-selected at every visualization step.
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    args = ckpt.get("args", {})

    model = PhysHGNetWave(
        n=args.get("n", n),
        dx=args.get("dx", dx),
        hidden_dim=args.get("hidden", args.get("hidden_dim", 96)),
        m_anchors=args.get("m_anchors", 64),
        q_local=args.get("q_local", 6),
        k_coarse=args.get("k_coarse", 8),
        graph_rebuild_freq=graph_rebuild_freq,
        print_graph=False,
    ).to(device)

    model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()

    epoch = ckpt.get("epoch", "?")
    print(f"  Loaded checkpoint: {Path(ckpt_path).name}  epoch={epoch}")
    return model


def build_random_model(
    n: int,
    dx: float,
    device: torch.device,
    m_anchors: int = 64,
    hidden_dim: int = 96,
) -> PhysHGNetWave:
    """
    Build a randomly initialized model for debugging.
    """
    model = PhysHGNetWave(
        n=n,
        dx=dx,
        hidden_dim=hidden_dim,
        m_anchors=m_anchors,
        graph_rebuild_freq=1,
        print_graph=False,
    ).to(device)

    model.eval()
    print("  Warning: using randomly initialized weights.")
    return model


# =====================================================================
# Part 2 - Stepwise inference and anchor capture
# =====================================================================

def _get_source_tensor(
    batch: dict,
    batch_size: int,
    num_steps: int,
    num_nodes: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Return source tensor using either key:
      - "sources", used by WaveDataset in the hard dataset
      - "f", used by some older scripts

    Output shape:
      (B, T, N)
    """
    if "sources" in batch:
        return batch["sources"]

    if "f" in batch:
        return batch["f"]

    return torch.zeros(batch_size, num_steps, num_nodes, device=device)


def _extract_anchor_info(info: dict, num_nodes: int, u_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Robustly parse model.explain_anchors output.

    Returns:
      anchor_idx: (m,)
      residual:   (N,)
    """
    anchor_idx = info.get("anchor_idx", None)
    residual = info.get("residual", None)

    if anchor_idx is None:
        raise KeyError("explain_anchors output does not contain 'anchor_idx'.")

    if torch.is_tensor(anchor_idx):
        anchor_idx = anchor_idx.detach().cpu().numpy()
    anchor_idx = np.asarray(anchor_idx)

    if anchor_idx.ndim >= 2:
        anchor_idx = anchor_idx[0]
    anchor_idx = anchor_idx.reshape(-1).astype(np.int64)

    if residual is None:
        residual_np = np.abs(u_abs)
    else:
        if torch.is_tensor(residual):
            residual = residual.detach().cpu().numpy()
        residual_np = np.asarray(residual)

        if residual_np.ndim >= 2:
            residual_np = residual_np[0]
        residual_np = residual_np.reshape(-1)

        if residual_np.shape[0] < num_nodes:
            residual_np = np.abs(u_abs)

    return anchor_idx, residual_np[:num_nodes]


def run_stepwise_inference(
    model: PhysHGNetWave,
    batch: dict,
    coords: torch.Tensor,
    edges: torch.Tensor,
    dt: float,
    device: torch.device,
    T_vis: int,
) -> tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """
    Run rollout and record anchor positions for each visualized step.

    Strategy:
      1. Run the full T-step model rollout.
      2. For each step t, build a short two-step mini-batch from pred[:, t].
      3. Call model.explain_anchors on that state.
      4. Record the selected anchor coordinates.

    Returns:
      anchor_coords_list: List[(m, 2)]
      u_history:          (T_vis, N)
      residual_history:   (T_vis, N)
      c_field:            (N,)
    """
    N = coords.shape[0]
    B = batch["states"].shape[0]
    T_actual = min(T_vis, batch["states"].shape[1])

    with torch.no_grad():
        pred = model(batch, coords, edges, dt)  # (B, T, N, 2)

    u_history = pred[0, :T_actual, :, 0].detach().cpu().numpy()

    if "c" in batch:
        c_field = batch["c"][0].detach().cpu().numpy()
    else:
        c_field = np.ones(N, dtype=np.float32)

    source_all = _get_source_tensor(batch, B, batch["states"].shape[1], N, device)

    anchor_coords_list: List[np.ndarray] = []
    residual_history = np.zeros((T_actual, N), dtype=np.float32)

    coords_np = coords.detach().cpu().numpy()

    for t in range(T_actual):
        state_t = pred[:, t:t + 1, :, :].expand(-1, 2, -1, -1).contiguous()

        if source_all.shape[1] >= t + 2:
            source_t = source_all[:, t:t + 2, :]
        elif source_all.shape[1] >= 1:
            source_t = source_all[:, -1:, :].expand(-1, 2, -1).contiguous()
        else:
            source_t = torch.zeros(B, 2, N, device=device)

        mini_batch = {
            "states": state_t,
            "c": batch.get("c", torch.ones(B, N, device=device)),
            "sources": source_t,
            "f": source_t,
        }

        with torch.no_grad():
            try:
                info = model.explain_anchors(mini_batch, coords, edges)
                anchor_idx, residual = _extract_anchor_info(
                    info=info,
                    num_nodes=N,
                    u_abs=np.abs(u_history[t]),
                )
            except Exception as e:
                print(f"  Warning: explain_anchors failed at step {t}: {e}")
                print("  Falling back to uniformly spaced anchors.")
                m = int(getattr(model, "m_anchors", 64))
                anchor_idx = np.linspace(0, N - 1, m, dtype=np.int64)
                residual = np.abs(u_history[t])

        anchor_idx = np.clip(anchor_idx, 0, N - 1)
        anchor_coords = coords_np[anchor_idx]

        anchor_coords_list.append(anchor_coords)
        residual_history[t] = residual.astype(np.float32)

    return anchor_coords_list, u_history, residual_history, c_field


# =====================================================================
# Part 3 - Per-step frame drawing
# =====================================================================

BG = "#111111"
PANEL = "#1a1a2e"


def _add_anchor_scatter(ax, anchors: np.ndarray, t_frac: float, size: int = 90) -> None:
    """
    Overlay anchor markers. Color indicates time.
    """
    color = cm.get_cmap("cool")(t_frac)

    ax.scatter(
        anchors[:, 0],
        anchors[:, 1],
        c=[color],
        s=size,
        marker="*",
        edgecolors="white",
        linewidths=0.4,
        zorder=10,
        label=f"Anchors m={len(anchors)}",
    )


def draw_step_frame(
    n: int,
    coords_np: np.ndarray,
    u: np.ndarray,
    residual: np.ndarray,
    c_field: np.ndarray,
    anchors: np.ndarray,
    step: int,
    T_total: int,
    u_global_range: tuple[float, float],
    out_path: Path,
) -> None:
    """
    Draw one four-panel frame:
      0. Wave field u
      1. PDE residual field
      2. Wave speed field c
      3. Statistics and progress panel
    """
    _ = coords_np
    t_frac = step / max(T_total - 1, 1)

    fig = plt.figure(figsize=(14, 10), facecolor=BG)
    fig.suptitle(
        f"PhysHGNetWave - Temporal Anchor Visualization   Step {step:03d} / {T_total - 1}",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.35,
        wspace=0.28,
        left=0.06,
        right=0.96,
        top=0.92,
        bottom=0.06,
    )

    def _make_ax(row: int, col: int):
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor(PANEL)

        for spine in ax.spines.values():
            spine.set_color("#555555")

        ax.tick_params(colors="gray", labelsize=7)
        return ax

    u_grid = u.reshape(n, n)
    res_grid = np.abs(residual).reshape(n, n)
    c_grid = c_field.reshape(n, n)

    u_max = max(abs(u_global_range[0]), abs(u_global_range[1]), 0.01)
    extent = [0, 1, 0, 1]

    # ------------------------------------------------------------
    # Panel 0: wave field
    # ------------------------------------------------------------
    ax0 = _make_ax(0, 0)
    im0 = ax0.imshow(
        u_grid.T,
        origin="lower",
        extent=extent,
        cmap="seismic",
        vmin=-u_max,
        vmax=u_max,
        aspect="auto",
    )

    _add_anchor_scatter(ax0, anchors, t_frac)

    ax0.set_title("Wave field u", color="white", fontsize=9, pad=3)
    ax0.set_xlabel("x", color="gray", fontsize=8)
    ax0.set_ylabel("y", color="gray", fontsize=8)

    cb0 = fig.colorbar(im0, ax=ax0, fraction=0.04, pad=0.02)
    cb0.set_label("u", color="white", fontsize=8)
    cb0.ax.yaxis.set_tick_params(color="white", labelsize=6)
    plt.setp(cb0.ax.yaxis.get_ticklabels(), color="white")

    ax0.legend(
        loc="upper right",
        fontsize=7,
        labelcolor="white",
        facecolor=PANEL,
        edgecolor="gray",
        markerscale=0.8,
    )

    # ------------------------------------------------------------
    # Panel 1: residual field
    # ------------------------------------------------------------
    ax1 = _make_ax(0, 1)
    r_max = max(float(res_grid.max()), 1e-6)

    im1 = ax1.imshow(
        res_grid.T,
        origin="lower",
        extent=extent,
        cmap="hot",
        vmin=0,
        vmax=r_max,
        aspect="auto",
    )

    _add_anchor_scatter(ax1, anchors, t_frac)

    ax1.set_title("PDE residual |r| with current anchors", color="white", fontsize=9, pad=3)
    ax1.set_xlabel("x", color="gray", fontsize=8)
    ax1.set_ylabel("y", color="gray", fontsize=8)

    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.04, pad=0.02)
    cb1.set_label("|r|", color="white", fontsize=8)
    cb1.ax.yaxis.set_tick_params(color="white", labelsize=6)
    plt.setp(cb1.ax.yaxis.get_ticklabels(), color="white")

    # ------------------------------------------------------------
    # Panel 2: wave speed field
    # ------------------------------------------------------------
    ax2 = _make_ax(1, 0)

    im2 = ax2.imshow(
        c_grid.T,
        origin="lower",
        extent=extent,
        cmap="viridis",
        aspect="auto",
    )

    _add_anchor_scatter(ax2, anchors, t_frac)

    ax2.set_title("Wave speed field c(x) with current anchors", color="white", fontsize=9, pad=3)
    ax2.set_xlabel("x", color="gray", fontsize=8)
    ax2.set_ylabel("y", color="gray", fontsize=8)

    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.02)
    cb2.set_label("c", color="white", fontsize=8)
    cb2.ax.yaxis.set_tick_params(color="white", labelsize=6)
    plt.setp(cb2.ax.yaxis.get_ticklabels(), color="white")

    # ------------------------------------------------------------
    # Panel 3: statistics
    # ------------------------------------------------------------
    ax3 = _make_ax(1, 1)
    ax3.axis("off")

    # Progress bar
    ax3.barh(
        0.88,
        1.0,
        height=0.06,
        color="#333333",
        transform=ax3.transAxes,
    )

    ax3.barh(
        0.88,
        t_frac,
        height=0.06,
        color=cm.get_cmap("plasma")(t_frac),
        transform=ax3.transAxes,
    )

    ax3.text(
        0.5,
        0.82,
        f"Progress: {100.0 * t_frac:.1f}%   step {step}/{T_total - 1}",
        transform=ax3.transAxes,
        color="white",
        fontsize=9,
        ha="center",
    )

    # Anchor time color bar
    grad = np.linspace(0, 1, 256).reshape(1, -1)

    ax3.imshow(
        grad,
        aspect="auto",
        cmap="cool",
        extent=[0.05, 0.95, 0.60, 0.70],
        transform=ax3.transAxes,
    )

    ax3.text(0.05, 0.57, "early", transform=ax3.transAxes, color="white", fontsize=8)
    ax3.text(0.88, 0.57, "late", transform=ax3.transAxes, color="white", fontsize=8)
    ax3.text(
        0.50,
        0.73,
        "Anchor color timeline",
        transform=ax3.transAxes,
        color="lightgray",
        fontsize=9,
        ha="center",
    )

    stats = [
        f"Step: {step} / {T_total - 1}",
        f"Number of anchors: {len(anchors)}",
        f"Number of nodes: {n * n}",
        f"u range: [{u.min():.3f}, {u.max():.3f}]",
        f"Mean residual: {np.abs(residual).mean():.4f}",
        f"Max residual: {np.abs(residual).max():.4f}",
        f"c range: [{c_field.min():.2f}, {c_field.max():.2f}]",
    ]

    for i, text in enumerate(stats):
        ax3.text(
            0.08,
            0.50 - i * 0.065,
            text,
            transform=ax3.transAxes,
            color="white",
            fontsize=9,
        )

    fig.savefig(out_path, dpi=115, facecolor=fig.get_facecolor())
    plt.close(fig)


# =====================================================================
# Part 4 - Summary figure
# =====================================================================

def draw_summary(
    n: int,
    coords_np: np.ndarray,
    c_field: np.ndarray,
    anchor_coords_list: List[np.ndarray],
    u_history: np.ndarray,
    T_vis: int,
    out_path: Path,
) -> None:
    """
    Draw summary figure:
      left: all anchor positions over time
      middle: wave speed field c(x)
      right: centroid trajectory of selected anchors
    """
    _ = coords_np
    _ = u_history

    cmap_t = cm.get_cmap("plasma")
    norm_t = Normalize(vmin=0, vmax=max(T_vis - 1, 1))
    extent = [0, 1, 0, 1]
    c_grid = c_field.reshape(n, n)

    fig = plt.figure(figsize=(16, 5.5), facecolor=BG)

    fig.suptitle(
        "PhysHGNetWave - Anchor Position Evolution Summary",
        color="white",
        fontsize=12,
        fontweight="bold",
        y=0.97,
    )

    def _ax(pos):
        ax = fig.add_subplot(pos)
        ax.set_facecolor(PANEL)

        for spine in ax.spines.values():
            spine.set_color("#555555")

        ax.tick_params(colors="gray", labelsize=7)
        return ax

    # ------------------------------------------------------------
    # Subplot 0: all anchors over time
    # ------------------------------------------------------------
    ax0 = _ax(131)

    ax0.imshow(
        c_grid.T,
        origin="lower",
        extent=extent,
        cmap="Greys",
        alpha=0.3,
        aspect="auto",
    )

    for t, ac in enumerate(anchor_coords_list):
        t_frac = t / max(T_vis - 1, 1)
        alpha = 0.2 + 0.8 * t_frac
        size = 15 + 55 * t_frac

        ax0.scatter(
            ac[:, 0],
            ac[:, 1],
            c=[cmap_t(norm_t(t))],
            s=size,
            marker="*",
            alpha=alpha,
            edgecolors="none",
            zorder=5,
        )

    ax0.set_title(
        "All anchor positions over time\nGray background: c field",
        color="white",
        fontsize=9,
        pad=4,
    )

    ax0.set_xlabel("x", color="gray", fontsize=8)
    ax0.set_ylabel("y", color="gray", fontsize=8)

    sm = cm.ScalarMappable(cmap=cmap_t, norm=norm_t)
    sm.set_array([])

    cbar0 = fig.colorbar(sm, ax=ax0, fraction=0.045, pad=0.02)
    cbar0.set_label("time step", color="white", fontsize=8)
    cbar0.ax.yaxis.set_tick_params(color="white", labelsize=6)
    plt.setp(cbar0.ax.yaxis.get_ticklabels(), color="white")

    # ------------------------------------------------------------
    # Subplot 1: wave speed field
    # ------------------------------------------------------------
    ax1 = _ax(132)

    im1 = ax1.imshow(
        c_grid.T,
        origin="lower",
        extent=extent,
        cmap="viridis",
        aspect="auto",
    )

    if anchor_coords_list:
        last = anchor_coords_list[-1]
        ax1.scatter(
            last[:, 0],
            last[:, 1],
            c="yellow",
            s=60,
            marker="*",
            edgecolors="white",
            linewidths=0.4,
            zorder=10,
            label="final-step anchors",
        )

    ax1.set_title(
        "Wave speed field c(x)\nHigh-contrast interfaces attract anchors",
        color="white",
        fontsize=9,
        pad=4,
    )

    ax1.set_xlabel("x", color="gray", fontsize=8)
    ax1.set_ylabel("y", color="gray", fontsize=8)

    ax1.legend(
        fontsize=8,
        labelcolor="white",
        facecolor=PANEL,
        edgecolor="gray",
    )

    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.02)
    cb1.set_label("c", color="white", fontsize=8)
    cb1.ax.yaxis.set_tick_params(color="white", labelsize=6)
    plt.setp(cb1.ax.yaxis.get_ticklabels(), color="white")

    # ------------------------------------------------------------
    # Subplot 2: anchor centroid trajectory
    # ------------------------------------------------------------
    ax2 = _ax(133)

    if anchor_coords_list:
        centroids = np.array([ac.mean(axis=0) for ac in anchor_coords_list])
        steps = np.arange(len(centroids))

        sc = ax2.scatter(
            centroids[:, 0],
            centroids[:, 1],
            c=steps,
            cmap="plasma",
            s=30,
            zorder=5,
        )

        ax2.plot(
            centroids[:, 0],
            centroids[:, 1],
            color="gray",
            lw=0.8,
            alpha=0.5,
            zorder=4,
        )

        ax2.scatter(
            centroids[0, 0],
            centroids[0, 1],
            c="lime",
            s=100,
            marker="o",
            zorder=10,
            label="start",
        )

        ax2.scatter(
            centroids[-1, 0],
            centroids[-1, 1],
            c="red",
            s=100,
            marker="X",
            zorder=10,
            label="end",
        )

        cb2 = fig.colorbar(sc, ax=ax2, fraction=0.045, pad=0.02)
        cb2.set_label("time step", color="white", fontsize=8)
        cb2.ax.yaxis.set_tick_params(color="white", labelsize=6)
        plt.setp(cb2.ax.yaxis.get_ticklabels(), color="white")

    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)

    ax2.set_title(
        "Anchor centroid trajectory\nMovement over rollout states",
        color="white",
        fontsize=9,
        pad=4,
    )

    ax2.set_xlabel("centroid x", color="gray", fontsize=8)
    ax2.set_ylabel("centroid y", color="gray", fontsize=8)

    ax2.legend(
        fontsize=8,
        labelcolor="white",
        facecolor=PANEL,
        edgecolor="gray",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"  Summary figure saved to: {out_path}")


# =====================================================================
# Part 5 - GIF creation
# =====================================================================

def make_gif(frame_paths: List[Path], gif_path: Path, fps: int = 5) -> None:
    """
    Create GIF animation from saved frame images.
    """
    if not HAS_IMAGEIO:
        print("  Warning: imageio is not installed. GIF generation skipped.")
        print("  Install it with: pip install imageio")
        return

    if not frame_paths:
        print("  Warning: no frame images found. GIF generation skipped.")
        return

    frames = [imageio.imread(str(path)) for path in frame_paths]

    imageio.mimsave(
        str(gif_path),
        frames,
        duration=1.0 / max(fps, 1),
        loop=0,
    )

    print(f"  GIF saved to: {gif_path}  frames={len(frames)}  fps={fps}")


# =====================================================================
# Part 6 - Main program
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Temporal anchor visualization for PhysHGNetWave.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data", default="data/wave2d_hard.npz")
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "test"],
    )
    parser.add_argument(
        "--ckpt",
        default=None,
        help="Path to PhysHGNetWave checkpoint. If omitted, random weights are used.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Trajectory index in the selected dataset split.",
    )
    parser.add_argument(
        "--T_vis",
        type=int,
        default=30,
        help="Number of time steps to visualize.",
    )
    parser.add_argument("--out_dir", default="figures/anchor_temporal")
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--m_anchors", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument(
        "--no_pretrain",
        action="store_true",
        help="Do not load checkpoint. Use randomly initialized weights.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  PhysHGNetWave Temporal Anchor Visualization")
    print(f"  Data:   {args.data}")
    print(f"  Split:  {args.split}")
    print(f"  Sample: {args.sample}")
    print(f"  Output: {out_dir}")
    print("=" * 70)

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    print("\n[1/4] Loading dataset...")

    ds = WaveDataset(args.data, args.split)
    item = ds[args.sample]

    n = ds.n
    dx = ds.dx
    dt = ds.dt

    coords = torch.from_numpy(ds.coords).float().to(device)
    edges = torch.from_numpy(ds.edges).long().to(device)

    batch = {
        key: value.unsqueeze(0).to(device)
        for key, value in item.items()
    }

    T_vis = min(args.T_vis, item["states"].shape[0])

    print(f"  grid size n={n}")
    print(f"  nodes N={n * n}")
    print(f"  T_vis={T_vis}")
    print(f"  dx={dx:.6f}")
    print(f"  dt={dt:.6f}")
    print(f"  device={device}")

    # ------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------
    print("\n[2/4] Loading model...")

    if args.no_pretrain or args.ckpt is None:
        model = build_random_model(
            n=n,
            dx=dx,
            device=device,
            m_anchors=args.m_anchors,
            hidden_dim=args.hidden,
        )
    else:
        model = load_model_from_ckpt(
            ckpt_path=args.ckpt,
            n=n,
            dx=dx,
            device=device,
            graph_rebuild_freq=1,
        )

    # ------------------------------------------------------------
    # Stepwise inference
    # ------------------------------------------------------------
    print(f"\n[3/4] Running stepwise inference for {T_vis} steps...")

    anchor_list, u_hist, res_hist, c_field = run_stepwise_inference(
        model=model,
        batch=batch,
        coords=coords,
        edges=edges,
        dt=dt,
        device=device,
        T_vis=T_vis,
    )

    # Anchor drift diagnostic
    diffs = []
    for i in range(1, len(anchor_list)):
        a_prev = np.sort(anchor_list[i - 1], axis=0)
        a_curr = np.sort(anchor_list[i], axis=0)

        m = min(len(a_prev), len(a_curr))
        if m > 0:
            diffs.append(np.linalg.norm(a_curr[:m] - a_prev[:m]))

    mean_drift = float(np.mean(diffs)) if diffs else 0.0

    print(f"  Mean stepwise anchor drift, Frobenius norm: {mean_drift:.6f}")

    if mean_drift < 1e-6:
        print("  Warning: anchors are almost unchanged across time steps.")
        print("  Check whether graph_rebuild_freq=1 and explain_anchors are effective.")
    else:
        print("  Anchor positions evolve over time.")

    # ------------------------------------------------------------
    # Draw frames, summary, and GIF
    # ------------------------------------------------------------
    print("\n[4/4] Drawing frames, summary figure, and GIF...")

    u_min = float(u_hist.min())
    u_max = float(u_hist.max())
    u_abs = max(abs(u_min), abs(u_max), 0.001)

    coords_np = ds.coords
    frame_paths: List[Path] = []

    for t in range(T_vis):
        frame_path = out_dir / f"anchor_step_{t:03d}.png"

        draw_step_frame(
            n=n,
            coords_np=coords_np,
            u=u_hist[t],
            residual=res_hist[t],
            c_field=c_field,
            anchors=anchor_list[t],
            step=t,
            T_total=T_vis,
            u_global_range=(-u_abs, u_abs),
            out_path=frame_path,
        )

        frame_paths.append(frame_path)

        if t % max(1, T_vis // 6) == 0 or t == T_vis - 1:
            print(f"  Frame {t:03d}/{T_vis - 1:03d} saved to: {frame_path.name}")

    summary_path = out_dir / "anchor_summary.png"

    draw_summary(
        n=n,
        coords_np=coords_np,
        c_field=c_field,
        anchor_coords_list=anchor_list,
        u_history=u_hist,
        T_vis=T_vis,
        out_path=summary_path,
    )

    gif_path = out_dir / "anchor_evolution.gif"
    make_gif(frame_paths, gif_path, fps=args.fps)

    print("\n" + "=" * 70)
    print("  Done.")
    print(f"  Output directory: {out_dir.resolve()}")
    print(f"  Frames:  anchor_step_000.png ... anchor_step_{T_vis - 1:03d}.png")
    print("  Summary: anchor_summary.png")
    print("  GIF:     anchor_evolution.gif")
    print("=" * 70)


if __name__ == "__main__":
    main()
