
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.data_wave import WaveDataset
from src.models_wave import PhysHGNetWave, DGNetBaselineWave
from src.graph_ops import relative_l2
from src.utils import move_batch, save_json


def build_model(ckpt, model_type):
    args = ckpt.get("args", {})
    hidden = int(args.get("hidden", 96))
    if model_type == "phys":
        return PhysHGNetWave(
            n=int(ckpt["n"]),
            dx=float(ckpt["dx"]),
            hidden_dim=hidden,
            m_anchors=int(args.get("m_anchors", 64)),
            q_local=int(args.get("q_local", 6)),
            k_coarse=int(args.get("k_coarse", 8)),
            graph_rebuild_freq=int(args.get("graph_rebuild_freq", 5)),
        )
    return DGNetBaselineWave(n=int(ckpt["n"]), dx=float(ckpt["dx"]), hidden_dim=hidden, layers=int(args.get("dgnet_layers", 4)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/wave2d.npz")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model", choices=["phys", "dgnet"], default=None)
    p.add_argument("--out_dir", default="figures/eval_wave")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    ds = WaveDataset(args.data, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    coords = torch.from_numpy(ds.coords).float().to(device)
    edges = torch.from_numpy(ds.edges).long().to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    model_type = args.model or ckpt.get("model_type", "phys")
    model = build_model(ckpt, model_type).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    rels, mses = [], []
    first_pred = first_target = None
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            pred = model(batch, coords, edges, ds.dt)
            target = batch["states"]
            rels.append(float(relative_l2(pred[:, :, :, 0:1], target[:, :, :, 0:1]).item()))
            mses.append(float(torch.mean((pred - target) ** 2).item()))
            if first_pred is None:
                first_pred = pred[0, :, :, 0].detach().cpu()
                first_target = target[0, :, :, 0].detach().cpu()

    metrics = {"split": args.split, "model": model_type, "mse": sum(mses) / len(mses), "rel_l2_u": sum(rels) / len(rels)}
    save_json(metrics, out_dir / "metrics.json")
    print(metrics)

    # Plot final displacement field for the first trajectory.
    n = ds.n
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    im0 = axes[0].imshow(first_target[-1].reshape(n, n), origin="lower", extent=[0, 1, 0, 1])
    axes[0].set_title("target u(T)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(first_pred[-1].reshape(n, n), origin="lower", extent=[0, 1, 0, 1])
    axes[1].set_title("predicted u(T)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    err = (first_pred[-1] - first_target[-1]).reshape(n, n)
    im2 = axes[2].imshow(err, origin="lower", extent=[0, 1, 0, 1])
    axes[2].set_title("error")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.savefig(out_dir / "final_field.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
