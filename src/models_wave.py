
from __future__ import annotations

from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_ops import edge_attr, gradient_norm_from_edges
from .modules import (
    PhysicsAwareAnchorSelector,
    LearnableCoarseOperator,
    DualScaleGNNCorrector,
    LocalGNNCorrector,
    build_phys_graph,
)


def periodic_laplacian_torch(u: torch.Tensor, n: int, dx: float) -> torch.Tensor:
    """u: (B,N,1) -> lap(u): (B,N,1), periodic 5-point stencil."""
    B = u.shape[0]
    g = u[..., 0].reshape(B, n, n)
    lap = (
        torch.roll(g, 1, dims=1)
        + torch.roll(g, -1, dims=1)
        + torch.roll(g, 1, dims=2)
        + torch.roll(g, -1, dims=2)
        - 4.0 * g
    ) / (dx * dx)
    return lap.reshape(B, n * n, 1)


class PhysHGNetWave(nn.Module):
    """
    PhysHGNet for the damped forced wave equation:

        u_tt + gamma u_t = c(x)^2 Δu + f(x,t)

    State is y=(u,v), v=u_t.
    """

    def __init__(
        self,
        n: int,
        dx: float,
        hidden_dim: int = 96,
        m_anchors: int = 64,
        q_local: int = 6,
        k_coarse: int = 8,
        fine_layers: int = 3,
        coarse_layers: int = 2,
        damping: float = 0.03,
        graph_rebuild_freq: int = 5,
        use_physics_anchor: bool = True,
        use_learned_coarse: bool = True,
        use_dual_scale_gnn: bool = True,
        print_graph: bool = False,
    ):
        super().__init__()
        self.n = n
        self.dx = dx
        self.hidden_dim = hidden_dim
        self.m_anchors = m_anchors
        self.q_local = q_local
        self.k_coarse = k_coarse
        self.damping = damping
        self.graph_rebuild_freq = graph_rebuild_freq
        self.use_physics_anchor = use_physics_anchor
        self.use_learned_coarse = use_learned_coarse
        self.use_dual_scale_gnn = use_dual_scale_gnn
        self.print_graph = print_graph
        self._printed_graph = False

        self.anchor_selector = PhysicsAwareAnchorSelector()
        self.coarse_operator = LearnableCoarseOperator(spatial_dim=2, aux_dim=1, hidden_dim=hidden_dim)
        self.corrector = DualScaleGNNCorrector(
            state_dim=2,
            spatial_dim=2,
            aux_dim=1,
            hidden_dim=hidden_dim,
            fine_layers=fine_layers,
            coarse_layers=coarse_layers,
        )
        self.raw_alpha_coarse_op = nn.Parameter(torch.tensor(-3.0))

    @property
    def alpha_coarse_op(self):
        return F.softplus(self.raw_alpha_coarse_op)

    def _build_graph(self, coords, edges, aux_mean, residual=None, grad_norm=None):
        graph = build_phys_graph(
            coords=coords,
            edge_index=edges,
            aux_mean=aux_mean,
            selector=self.anchor_selector,
            coarse_operator=self.coarse_operator,
            m_anchors=self.m_anchors,
            q_local=self.q_local,
            k_coarse=self.k_coarse,
            residual=residual,
            grad_norm=grad_norm,
            use_physics_anchor=self.use_physics_anchor,
            periodic=True,
        )
        if self.print_graph and not self._printed_graph:
            nnz_R = int((graph["R"] > 0).sum().item())
            nnz_P = int((graph["P"] > 0).sum().item())
            print(
                f"[PhysHGNetWave graph] N={coords.shape[0]} fine_edges={edges.shape[1]} "
                f"anchors={graph['anchor_idx'].numel()} coarse_edges={graph['coarse_ei'].shape[1]} "
                f"R_nnz={nnz_R} P_nnz={nnz_P} weights={self.anchor_selector.summary()}"
            )
            self._printed_graph = True
        return graph

    def _coarse_laplacian(self, u, graph):
        outs = []
        for b in range(u.shape[0]):
            u_c = graph["R"] @ u[b]
            c_lap = self.coarse_operator(
                u_c,
                graph["anchor_coords"],
                graph["anchor_feats"],
                graph["coarse_ei"],
                use_learned=self.use_learned_coarse,
            )
            outs.append(graph["P"] @ c_lap)
        return torch.stack(outs, dim=0)

    def forward(self, batch: Dict[str, torch.Tensor], coords: torch.Tensor, edges: torch.Tensor, dt: float):
        states = batch["states"]
        source_terms = batch["source_terms"]
        c = batch["c"]
        B, T, N, _ = states.shape
        eattr = edge_attr(coords, edges, periodic=True)

        out = torch.zeros_like(states)
        y = states[:, 0]
        out[:, 0] = y
        residual_cache = None
        grad_cache = None
        graph = None
        aux_mean = c.mean(dim=0)

        for t in range(T - 1):
            if graph is None or (t % self.graph_rebuild_freq == 0):
                graph = self._build_graph(coords, edges, aux_mean, residual_cache, grad_cache)

            u = y[..., 0:1]
            v = y[..., 1:2]
            lap = periodic_laplacian_torch(u, self.n, self.dx)
            if self.use_learned_coarse:
                lap = lap + self.alpha_coarse_op * self._coarse_laplacian(u, graph)
            acc = (c * c) * lap - self.damping * v + source_terms[:, t]
            v_phys = v + dt * acc
            u_phys = u + dt * v_phys
            y_phys = torch.cat([u_phys, v_phys], dim=-1)

            if self.use_dual_scale_gnn:
                corr = self.corrector(y, coords, edges, eattr, c, graph, use_dual_scale=True)
                y_next = y_phys + dt * corr
            else:
                y_next = y_phys

            with torch.no_grad():
                residual_cache = acc.detach().abs().mean(dim=0).squeeze(-1)
                grad_cache = gradient_norm_from_edges(u.detach().mean(dim=0), edges)

            out[:, t + 1] = y_next
            y = y_next
        return out

    @torch.no_grad()
    def explain_anchors(self, batch, coords, edges):
        y = batch["states"][:1, 0].to(coords.device)
        c = batch["c"][:1].to(coords.device)
        source = batch["source_terms"][:1, 0].to(coords.device)
        u, v = y[..., 0:1], y[..., 1:2]
        lap = periodic_laplacian_torch(u, self.n, self.dx)
        acc = (c * c) * lap - self.damping * v + source
        residual = acc.abs().mean(dim=0).squeeze(-1)
        grad = gradient_norm_from_edges(u[0], edges)
        graph = self._build_graph(coords, edges, c.mean(dim=0), residual, grad)
        return {"anchor_idx": graph["anchor_idx"], "residual": residual, "grad_norm": grad, "graph": graph}


class DGNetBaselineWave(nn.Module):
    """
    DGNet-style baseline: physics rollout plus local graph neural residual.
    It intentionally removes PhysHGNet's C1/C2/C3 hierarchical additions.
    """

    def __init__(self, n: int, dx: float, hidden_dim: int = 96, layers: int = 4, damping: float = 0.03):
        super().__init__()
        self.n = n
        self.dx = dx
        self.damping = damping
        self.local_corrector = LocalGNNCorrector(
            state_dim=2,
            spatial_dim=2,
            aux_dim=1,
            hidden_dim=hidden_dim,
            num_layers=layers,
        )

    def forward(self, batch: Dict[str, torch.Tensor], coords: torch.Tensor, edges: torch.Tensor, dt: float):
        states = batch["states"]
        source_terms = batch["source_terms"]
        c = batch["c"]
        B, T, N, _ = states.shape
        eattr = edge_attr(coords, edges, periodic=True)

        out = torch.zeros_like(states)
        y = states[:, 0]
        out[:, 0] = y
        for t in range(T - 1):
            u = y[..., 0:1]
            v = y[..., 1:2]
            lap = periodic_laplacian_torch(u, self.n, self.dx)
            acc = (c * c) * lap - self.damping * v + source_terms[:, t]
            v_phys = v + dt * acc
            u_phys = u + dt * v_phys
            y_phys = torch.cat([u_phys, v_phys], dim=-1)
            corr = self.local_corrector(y, coords, edges, eattr, c)
            y = y_phys + dt * corr
            out[:, t + 1] = y
        return out
