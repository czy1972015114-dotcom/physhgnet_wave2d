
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


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    args = ckpt.get("args", {})
    model_type = ckpt.get("model_type", args.get("model", "phys"))
    hidden = int(args.get("hidden", 96))
    if model_type == "phys":
        model = PhysHGNetWave(
            n=int(ckpt["n"]),
            dx=float(ckpt["dx"]),
            hidden_dim=hidden,
            m_anchors=int(args.get("m_anchors", 64)),
            q_local=int(args.get("q_local", 6)),
            k_coarse=int(args.get("k_coarse", 8)),
            graph_rebuild_freq=int(args.get("graph_rebuild_freq", 5)),
        )
    else:
        model = DGNetBaselineWave(n=int(ckpt["n"]), dx=float(ckpt["dx"]), hidden_dim=hidden, layers=int(args.get("dgnet_layers", 4)))
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), model_type


def eval_one(model, loader, coords, edges, dt, device):
    mses, rels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            pred = model(batch, coords, edges, dt)
            target = batch["states"]
            mses.append(float(torch.mean((pred - target) ** 2).item()))
            rels.append(float(relative_l2(pred[:, :, :, 0:1], target[:, :, :, 0:1]).item()))
    return {"mse": sum(mses) / len(mses), "rel_l2_u": sum(rels) / len(rels)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/wave2d.npz")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--phys_ckpt", required=True)
    p.add_argument("--dgnet_ckpt", required=True)
    p.add_argument("--out_dir", default="figures/wave_compare")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ds = WaveDataset(args.data, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    coords = torch.from_numpy(ds.coords).float().to(device)
    edges = torch.from_numpy(ds.edges).long().to(device)

    phys, _ = load_model(args.phys_ckpt, device)
    dgnet, _ = load_model(args.dgnet_ckpt, device)
    results = {
        "PhysHGNet": eval_one(phys, loader, coords, edges, ds.dt, device),
        "DGNet_baseline": eval_one(dgnet, loader, coords, edges, ds.dt, device),
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_json(results, out / "metrics.json")
    print(results)

    labels = list(results.keys())
    rels = [results[k]["rel_l2_u"] for k in labels]
    fig = plt.figure(figsize=(5, 3.2))
    plt.bar(labels, rels)
    plt.ylabel("Relative L2 on displacement u")
    plt.title(f"Wave equation comparison ({args.split})")
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(out / "relative_l2_bar.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
