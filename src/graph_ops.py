
from __future__ import annotations

import numpy as np
import torch


def build_grid_graph_numpy(n: int, periodic: bool = True):
    """Return coords (N,2) and directed 4-neighbor edges (2,E)."""
    if periodic:
        xs = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        dx = 1.0 / n
    else:
        xs = np.linspace(0.0, 1.0, n, endpoint=True, dtype=np.float32)
        dx = 1.0 / max(n - 1, 1)
    yy, xx = np.meshgrid(xs, xs, indexing="ij")
    coords = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1).astype(np.float32)

    def idx(i, j):
        return i * n + j

    edges = []
    for i in range(n):
        for j in range(n):
            src = idx(i, j)
            for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                ni, nj = i + di, j + dj
                if periodic:
                    ni %= n
                    nj %= n
                elif ni < 0 or ni >= n or nj < 0 or nj >= n:
                    continue
                edges.append((src, idx(ni, nj)))
    edge_index = np.asarray(edges, dtype=np.int64).T
    return coords, edge_index, dx


def edge_attr(coords: torch.Tensor, edge_index: torch.Tensor, periodic: bool = True) -> torch.Tensor:
    """Edge attributes [dx, dy, distance]. coords are expected in [0,1]^2."""
    src, dst = edge_index[0], edge_index[1]
    delta = coords[dst] - coords[src]
    if periodic:
        delta = delta - torch.round(delta)
    dist = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat([delta, dist], dim=-1)


def knn_graph(coords: torch.Tensor, k: int, periodic: bool = False) -> torch.Tensor:
    n = coords.shape[0]
    k = int(min(max(k, 1), max(n - 1, 1)))
    if periodic:
        diff = coords[:, None, :] - coords[None, :, :]
        diff = diff - torch.round(diff)
        d = (diff * diff).sum(-1).sqrt()
    else:
        d = torch.cdist(coords, coords)
    d.fill_diagonal_(float("inf"))
    idx = d.topk(k, largest=False, dim=1).indices
    src = torch.arange(n, device=coords.device).view(-1, 1).expand(-1, k).reshape(-1)
    dst = idx.reshape(-1)
    return torch.stack([src, dst], dim=0)


def build_restriction_prolongation(
    coords: torch.Tensor,
    anchor_idx: torch.Tensor,
    q: int = 4,
    periodic: bool = True,
    eps: float = 1e-8,
):
    """Dense R (m,N) and P (N,m) with inverse-distance weights."""
    anchor_coords = coords[anchor_idx]
    n = coords.shape[0]
    m = anchor_coords.shape[0]
    qn = int(min(q, n))
    qm = int(min(q, m))

    def dist(a, b):
        diff = a[:, None, :] - b[None, :, :]
        if periodic:
            diff = diff - torch.round(diff)
        return (diff * diff).sum(-1).sqrt()

    d_a2n = dist(anchor_coords, coords)
    val, idx = d_a2n.topk(qn, dim=1, largest=False)
    w = 1.0 / (val + eps)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(eps)
    R = torch.zeros(m, n, device=coords.device, dtype=coords.dtype)
    R.scatter_(1, idx, w)

    d_n2a = dist(coords, anchor_coords)
    valp, idxp = d_n2a.topk(qm, dim=1, largest=False)
    wp = 1.0 / (valp + eps)
    wp = wp / wp.sum(dim=1, keepdim=True).clamp_min(eps)
    P = torch.zeros(n, m, device=coords.device, dtype=coords.dtype)
    P.scatter_(1, idxp, wp)
    return R, P


def gradient_norm_from_edges(u: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Average absolute edge jump per node. u: (N,) or (N,1)."""
    if u.dim() == 2:
        u = u.squeeze(-1)
    src, dst = edge_index[0], edge_index[1]
    du = (u[dst] - u[src]).abs()
    out = torch.zeros_like(u)
    cnt = torch.zeros_like(u)
    out.index_add_(0, src, du)
    cnt.index_add_(0, src, torch.ones_like(du))
    return out / cnt.clamp_min(1.0)


def relative_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.linalg.norm((pred - target).reshape(pred.shape[0], -1), dim=1).mean() / (
        torch.linalg.norm(target.reshape(target.shape[0], -1), dim=1).mean() + eps
    )
