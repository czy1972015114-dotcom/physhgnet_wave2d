
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data_wave import WaveDataset, generate_dataset
from src.models_wave import PhysHGNetWave, DGNetBaselineWave
from src.graph_ops import relative_l2
from src.utils import move_batch, save_json, append_history_csv, count_parameters


def make_model(args, n, dx):
    if args.model == "phys":
        return PhysHGNetWave(
            n=n,
            dx=dx,
            hidden_dim=args.hidden,
            m_anchors=args.m_anchors,
            q_local=args.q_local,
            k_coarse=args.k_coarse,
            graph_rebuild_freq=args.graph_rebuild_freq,
            print_graph=args.print_graph,
        )
    if args.model == "dgnet":
        return DGNetBaselineWave(n=n, dx=dx, hidden_dim=args.hidden, layers=args.dgnet_layers)
    raise ValueError(args.model)


def evaluate(model, loader, coords, edges, dt, device, loss_mode="all"):
    model.eval()
    loss_sum, rel_sum, n_batches = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            pred = model(batch, coords, edges, dt)
            target = batch["states"]
            if loss_mode == "first_final":
                loss = F.mse_loss(pred[:, 1], target[:, 1]) + F.mse_loss(pred[:, -1], target[:, -1])
            else:
                loss = F.mse_loss(pred[:, 1:], target[:, 1:])
            loss_sum += float(loss.item())
            rel_sum += float(relative_l2(pred[:, :, :, 0:1], target[:, :, :, 0:1]).item())
            n_batches += 1
    return {"loss": loss_sum / max(n_batches, 1), "rel_l2_u": rel_sum / max(n_batches, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/wave2d.npz")
    p.add_argument("--generate_if_missing", action="store_true")
    p.add_argument("--model", choices=["phys", "dgnet"], default="phys")
    p.add_argument("--run_dir", default="runs/wave_phys")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--m_anchors", type=int, default=64)
    p.add_argument("--q_local", type=int, default=6)
    p.add_argument("--k_coarse", type=int, default=8)
    p.add_argument("--graph_rebuild_freq", type=int, default=5)
    p.add_argument("--dgnet_layers", type=int, default=4)
    p.add_argument("--loss_mode", choices=["all", "first_final"], default="all")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--print_graph", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if not Path(args.data).exists():
        if args.generate_if_missing:
            generate_dataset(args.data)
        else:
            raise FileNotFoundError(f"{args.data} not found. Run: python -m src.data_wave --out {args.data}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_ds = WaveDataset(args.data, "train")
    val_ds = WaveDataset(args.data, "val")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device(args.device)
    coords = torch.from_numpy(train_ds.coords).float().to(device)
    edges = torch.from_numpy(train_ds.edges).long().to(device)
    dt = train_ds.dt

    model = make_model(args, train_ds.n, train_ds.dx).to(device)
    print(f"Model={args.model} parameters={count_parameters(model):,}")
    save_json(vars(args), run_dir / "args.json")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, rel_total, nb = 0.0, 0.0, 0
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in bar:
            batch = move_batch(batch, device)
            opt.zero_grad(set_to_none=True)
            pred = model(batch, coords, edges, dt)
            target = batch["states"]
            if args.loss_mode == "first_final":
                loss = F.mse_loss(pred[:, 1], target[:, 1]) + F.mse_loss(pred[:, -1], target[:, -1])
            else:
                loss = F.mse_loss(pred[:, 1:], target[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total += float(loss.item())
            rel_total += float(relative_l2(pred[:, :, :, 0:1].detach(), target[:, :, :, 0:1]).item())
            nb += 1
            bar.set_postfix(loss=total / nb, rel_u=rel_total / nb)

        val = evaluate(model, val_loader, coords, edges, dt, device, args.loss_mode)
        row = {
            "epoch": epoch,
            "train_loss": total / max(nb, 1),
            "train_rel_l2_u": rel_total / max(nb, 1),
            "val_loss": val["loss"],
            "val_rel_l2_u": val["rel_l2_u"],
        }
        append_history_csv(run_dir / "history.csv", row)
        print(row)

        ckpt = {
            "model_state": model.state_dict(),
            "model_type": args.model,
            "args": vars(args),
            "n": train_ds.n,
            "dx": train_ds.dx,
            "dt": train_ds.dt,
        }
        torch.save(ckpt, run_dir / "last.pt")
        if val["loss"] < best:
            best = val["loss"]
            torch.save(ckpt, run_dir / "best.pt")
            print(f"saved best checkpoint to {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
