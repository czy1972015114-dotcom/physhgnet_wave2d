
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.data_wave import WaveDataset
from src.models_wave import PhysHGNetWave


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/wave2d.npz")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--ckpt", default=None)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--out", default="figures/wave_anchors.png")
    p.add_argument("--m_anchors", type=int, default=64)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ds = WaveDataset(args.data, args.split)
    item = ds[args.sample]
    batch = {k: v.unsqueeze(0).to(device) for k, v in item.items()}
    coords = torch.from_numpy(ds.coords).float().to(device)
    edges = torch.from_numpy(ds.edges).long().to(device)

    model = PhysHGNetWave(n=ds.n, dx=ds.dx, hidden_dim=args.hidden, m_anchors=args.m_anchors, print_graph=True).to(device)
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()

    info = model.explain_anchors(batch, coords, edges)
    anchor_idx = info["anchor_idx"].detach().cpu().numpy()
    residual = info["residual"].detach().cpu().numpy().reshape(ds.n, ds.n)
    c = item["c"].numpy().reshape(ds.n, ds.n)
    xy = ds.coords
    edge_np = ds.edges

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    im = axes[0].imshow(residual, origin="lower", extent=[0, 1, 0, 1])
    axes[0].scatter(xy[anchor_idx, 0], xy[anchor_idx, 1], s=18, marker="x")
    axes[0].set_title("Physics-aware anchors over residual")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    im2 = axes[1].imshow(c, origin="lower", extent=[0, 1, 0, 1])
    step = max(1, edge_np.shape[1] // 500)
    for e in edge_np[:, ::step].T:
        a, b = xy[e[0]], xy[e[1]]
        if abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2:
            axes[1].plot([a[0], b[0]], [a[1], b[1]], linewidth=0.25, alpha=0.25)
    axes[1].scatter(xy[anchor_idx, 0], xy[anchor_idx, 1], s=18, marker="x")
    axes[1].set_title("Fine graph sample + anchors")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.colorbar(im2, ax=axes[1], fraction=0.046)

    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"saved anchor visualization to {out}")


if __name__ == "__main__":
    main()
