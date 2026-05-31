
from __future__ import annotations

import math
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_ops import (
    edge_attr,
    knn_graph,
    build_restriction_prolongation,
    gradient_norm_from_edges,
)


def make_mlp(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2, last_zero: bool = False):
    layers = []
    d = in_dim
    for _ in range(max(num_layers - 1, 1)):
        layers += [nn.Linear(d, hidden_dim), nn.GELU()]
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    net = nn.Sequential(*layers)
    if last_zero:
        nn.init.normal_(net[-1].weight, std=1e-4)
        nn.init.zeros_(net[-1].bias)
    return net


class MessageLayer(nn.Module):
    """Small dependency-free message passing layer."""

    def __init__(self, dim: int, edge_dim: int):
        super().__init__()
        self.msg_mlp = make_mlp(2 * dim + edge_dim, dim, dim, num_layers=2)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, eattr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        msg = self.msg_mlp(torch.cat([h[src], h[dst], eattr], dim=-1))
        out = torch.zeros_like(h)
        deg = torch.zeros(h.shape[0], 1, device=h.device, dtype=h.dtype)
        out.index_add_(0, dst, msg)
        deg.index_add_(0, dst, torch.ones(msg.shape[0], 1, device=h.device, dtype=h.dtype))
        out = out / deg.clamp_min(1.0)
        return self.norm(h + out)


class PhysicsAwareAnchorSelector(nn.Module):
    """
    C1: physics-aware farthest-point sampling.

    score_i = alpha * normalized_distance_to_selected
            + beta  * normalized_residual
            + gamma * normalized_gradient
    """

    def __init__(self, init_weights=(2.0, 1.0, 1.0)):
        super().__init__()
        self.raw_weights = nn.Parameter(torch.tensor(init_weights, dtype=torch.float32))

    @property
    def weights(self):
        return torch.softmax(self.raw_weights, dim=0)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x / x.max().clamp_min(1e-8)

    @torch.no_grad()
    def forward(
        self,
        coords: torch.Tensor,
        m: int,
        residual: Optional[torch.Tensor] = None,
        grad_norm: Optional[torch.Tensor] = None,
        use_physics_anchor: bool = True,
        periodic: bool = True,
    ) -> torch.Tensor:
        n = coords.shape[0]
        m = int(min(max(m, 1), n))
        device = coords.device
        if use_physics_anchor:
            alpha, beta, gamma = self.weights.detach()
            r = self._normalize(residual.abs().flatten()) if residual is not None else torch.zeros(n, device=device)
            g = self._normalize(grad_norm.abs().flatten()) if grad_norm is not None else torch.zeros(n, device=device)
        else:
            alpha = torch.tensor(1.0, device=device)
            beta = torch.tensor(0.0, device=device)
            gamma = torch.tensor(0.0, device=device)
            r = torch.zeros(n, device=device)
            g = torch.zeros(n, device=device)

        if use_physics_anchor and (residual is not None or grad_norm is not None):
            first = int((beta * r + gamma * g).argmax().item())
        else:
            first = 0

        selected = [first]

        def dist_to(p):
            diff = coords - coords[p : p + 1]
            if periodic:
                diff = diff - torch.round(diff)
            return (diff * diff).sum(-1).sqrt()

        dmin = dist_to(first)
        for _ in range(m - 1):
            d = self._normalize(dmin)
            score = alpha * d + beta * r + gamma * g
            score[selected] = -float("inf")
            j = int(score.argmax().item())
            selected.append(j)
            dmin = torch.minimum(dmin, dist_to(j))
        return torch.tensor(selected, device=device, dtype=torch.long)

    def summary(self) -> str:
        a, b, c = self.weights.detach().cpu().tolist()
        return f"alpha_geo={a:.3f}, beta_res={b:.3f}, gamma_grad={c:.3f}"


class LearnableCoarseOperator(nn.Module):
    """C2: edge-weighted coarse Laplacian on selected anchors."""

    def __init__(self, spatial_dim: int, aux_dim: int, hidden_dim: int = 64):
        super().__init__()
        in_dim = 2 * spatial_dim + 2 * hidden_dim + 1
        self.edge_mlp = make_mlp(in_dim, hidden_dim, 1, num_layers=3)
        self.anchor_feat = make_mlp(spatial_dim + aux_dim, hidden_dim, hidden_dim, num_layers=2)
        nn.init.zeros_(self.edge_mlp[-1].weight)
        nn.init.constant_(self.edge_mlp[-1].bias, -4.0)

    def encode_anchor_features(self, anchor_coords: torch.Tensor, anchor_aux: torch.Tensor):
        return self.anchor_feat(torch.cat([anchor_coords, anchor_aux], dim=-1))

    def forward(
        self,
        v: torch.Tensor,
        anchor_coords: torch.Tensor,
        anchor_feats: torch.Tensor,
        edge_index: torch.Tensor,
        use_learned: bool = True,
    ) -> torch.Tensor:
        squeeze = False
        if v.dim() == 1:
            v = v[:, None]
            squeeze = True

        src, dst = edge_index[0], edge_index[1]
        dist = (anchor_coords[dst] - anchor_coords[src]).norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if use_learned:
            feat = torch.cat([anchor_coords[src], anchor_coords[dst], anchor_feats[src], anchor_feats[dst], dist], dim=-1)
            w = F.softplus(self.edge_mlp(feat)).squeeze(-1)
        else:
            w = 1.0 / dist.squeeze(-1)

        msg = w[:, None] * (v[dst] - v[src])
        out = torch.zeros_like(v)
        out.index_add_(0, src, msg)
        return out.squeeze(-1) if squeeze else out


class LocalGNNCorrector(nn.Module):
    """DGNet-style local neural residual/correction path."""

    def __init__(self, state_dim: int, spatial_dim: int, aux_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.enc = make_mlp(state_dim + spatial_dim + aux_dim, hidden_dim, hidden_dim, num_layers=2)
        self.layers = nn.ModuleList([MessageLayer(hidden_dim, spatial_dim + 1) for _ in range(num_layers)])
        self.dec = make_mlp(hidden_dim, hidden_dim, state_dim, num_layers=2, last_zero=True)

    def forward(self, state: torch.Tensor, coords: torch.Tensor, edge_index: torch.Tensor, eattr: torch.Tensor, aux: torch.Tensor):
        outs = []
        for b in range(state.shape[0]):
            h = self.enc(torch.cat([state[b], coords, aux[b]], dim=-1))
            for layer in self.layers:
                h = layer(h, edge_index, eattr)
            outs.append(self.dec(h))
        return torch.stack(outs, dim=0)


class DualScaleGNNCorrector(nn.Module):
    """C3: fine graph correction plus anchor/coarse graph correction."""

    def __init__(
        self,
        state_dim: int,
        spatial_dim: int,
        aux_dim: int,
        hidden_dim: int = 128,
        fine_layers: int = 3,
        coarse_layers: int = 2,
    ):
        super().__init__()
        self.fine = LocalGNNCorrector(state_dim, spatial_dim, aux_dim, hidden_dim, fine_layers)
        self.coarse_enc = make_mlp(state_dim + spatial_dim + aux_dim, hidden_dim, hidden_dim, num_layers=2)
        self.coarse_layers = nn.ModuleList([MessageLayer(hidden_dim, spatial_dim + 1) for _ in range(coarse_layers)])
        self.coarse_dec = make_mlp(hidden_dim, hidden_dim, state_dim, num_layers=2, last_zero=True)
        self.raw_alpha_fine = nn.Parameter(torch.tensor(0.0))
        self.raw_alpha_coarse = nn.Parameter(torch.tensor(-0.5))

    @property
    def alpha_fine(self):
        return F.softplus(self.raw_alpha_fine)

    @property
    def alpha_coarse(self):
        return F.softplus(self.raw_alpha_coarse)

    def forward(
        self,
        state: torch.Tensor,
        coords: torch.Tensor,
        edge_index: torch.Tensor,
        eattr: torch.Tensor,
        aux: torch.Tensor,
        graph: Dict[str, torch.Tensor],
        use_dual_scale: bool = True,
    ):
        fine_out = self.fine(state, coords, edge_index, eattr, aux)
        if not use_dual_scale:
            return fine_out

        R, P = graph["R"], graph["P"]
        anchor_coords = graph["anchor_coords"]
        coarse_ei = graph["coarse_ei"]
        coarse_ea = graph["coarse_ea"]

        outs = []
        for b in range(state.shape[0]):
            state_c = R @ state[b]
            aux_c = R @ aux[b]
            h = self.coarse_enc(torch.cat([state_c, anchor_coords, aux_c], dim=-1))
            for layer in self.coarse_layers:
                h = layer(h, coarse_ei, coarse_ea)
            r_c = self.coarse_dec(h)
            outs.append(P @ r_c)
        coarse_out = torch.stack(outs, dim=0)
        return self.alpha_fine * fine_out + self.alpha_coarse * coarse_out


def build_phys_graph(
    coords: torch.Tensor,
    edge_index: torch.Tensor,
    aux_mean: torch.Tensor,
    selector: PhysicsAwareAnchorSelector,
    coarse_operator: LearnableCoarseOperator,
    m_anchors: int,
    q_local: int,
    k_coarse: int,
    residual: Optional[torch.Tensor],
    grad_norm: Optional[torch.Tensor],
    use_physics_anchor: bool,
    periodic: bool,
):
    anchor_idx = selector(
        coords,
        m=m_anchors,
        residual=residual,
        grad_norm=grad_norm,
        use_physics_anchor=use_physics_anchor,
        periodic=periodic,
    )
    anchor_coords = coords[anchor_idx]
    R, P = build_restriction_prolongation(coords, anchor_idx, q=q_local, periodic=periodic)
    coarse_ei = knn_graph(anchor_coords, k=min(k_coarse, max(anchor_coords.shape[0] - 1, 1)), periodic=False)
    coarse_ea = edge_attr(anchor_coords, coarse_ei, periodic=False)
    anchor_aux = R @ aux_mean
    anchor_feats = coarse_operator.encode_anchor_features(anchor_coords, anchor_aux)
    return {
        "anchor_idx": anchor_idx,
        "anchor_coords": anchor_coords,
        "R": R,
        "P": P,
        "coarse_ei": coarse_ei,
        "coarse_ea": coarse_ea,
        "anchor_feats": anchor_feats,
    }
