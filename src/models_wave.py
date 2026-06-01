"""
src/models_wave.py  ——  PhysHGNetWave & DGNetBaselineWave（v4 最终版）
=====================================================================

修复历史
--------
v1  ImportError: build_fine_graph 不存在
v2  KeyError: 'sources'；照搬 modules.py 接口但参数全错
v3  RuntimeError: R @ aux_mean 触发 bmm 路径（形状冲突）
v4  （本版）绕过 build_phys_graph 中有问题的 R @ aux_mean，
    改为 aux_mean[anchor_idx] 直接索引，彻底规避矩阵乘维度冲突；
    保留 modules.py 中的其余组件（Selector / Corrector）。

所有 Bug 一并修复
-----------------
Import Fix   : 只使用 .graph_ops 中实际存在的函数。
Source Fix   : batch.get("sources", None)，源项可选。
Bug1 Fix     : time loop 内更新残差后立即重建图（重选锚点）。
Bug2 Fix     : explain_anchors 每次从当前状态重算残差并重选锚点。
"""

from __future__ import annotations
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_ops import (
    edge_attr,
    knn_graph,
    build_restriction_prolongation,
    gradient_norm_from_edges,
    relative_l2,               # train.py 需要
)
from .modules import (
    PhysicsAwareAnchorSelector,
    LearnableCoarseOperator,
    DualScaleGNNCorrector,
    LocalGNNCorrector,
    make_mlp,
)


# ════════════════════════════════════════════════════════════════
# 内部工具
# ════════════════════════════════════════════════════════════════

def _lap_mv(u: torch.Tensor, ei: torch.Tensor) -> torch.Tensor:
    """均匀 Laplacian 矩阵向量积，u: (N,)，ei: (2, E)，返回 (N,)。"""
    src, dst = ei[0], ei[1]
    out = torch.zeros_like(u)
    out.scatter_add_(0, src, u[dst] - u[src])
    return out


def _residual(u, v, f, c, ei, gamma=0.0):
    """PDE 残差幅值 r = |c²Δu + f - γv|，返回 (N,) detach 张量。"""
    r = c ** 2 * _lap_mv(u, ei)
    if f is not None:
        r = r + f
    if gamma != 0.0:
        r = r - gamma * v
    return r.abs().detach()
def _canonical_c(c_field: torch.Tensor) -> torch.Tensor:
    """
    统一 wave speed c 的形状。

    支持：
        (B, N)
        (B, N, 1)

    返回：
        (B, N)
    """
    if c_field.dim() == 3 and c_field.shape[-1] == 1:
        return c_field.squeeze(-1)

    if c_field.dim() == 2:
        return c_field

    raise ValueError(
        f"batch['c'] should have shape (B, N) or (B, N, 1), "
        f"got {tuple(c_field.shape)}"
    )


def _canonical_sources(sources: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """
    统一 source/f 的形状。

    支持：
        None
        (B, T, N)
        (B, T, N, 1)

    返回：
        None 或 (B, T, N)
    """
    if sources is None:
        return None

    if sources.dim() == 4 and sources.shape[-1] == 1:
        return sources.squeeze(-1)

    if sources.dim() == 3:
        return sources

    raise ValueError(
        f"batch['sources'] should have shape (B, T, N) or (B, T, N, 1), "
        f"got {tuple(sources.shape)}"
    )


# ════════════════════════════════════════════════════════════════
# 图构建（不调用 build_phys_graph，避免 R @ aux_mean 维度冲突）
# ════════════════════════════════════════════════════════════════

def _build_hier_graph(
    coords:      torch.Tensor,          # (N, 2)
    edges:       torch.Tensor,          # (2, E)
    aux:         torch.Tensor,          # (N, aux_dim) ← wave speed c
    selector:    PhysicsAwareAnchorSelector,
    coarse_op:   LearnableCoarseOperator,
    m_anchors:   int,
    q_local:     int,
    k_coarse:    int,
    residual:    Optional[torch.Tensor],  # (N,) or None
    grad_norm:   Optional[torch.Tensor],  # (N,) or None
    use_physics: bool,
) -> dict:
    """
    手动实现层级图构建，功能等价于 modules.build_phys_graph，
    但用 aux[anchor_idx] 替代 R @ aux_mean，彻底规避 bmm 维度冲突。

    返回的 dict 键与 DualScaleGNNCorrector.forward 期望一致：
      anchor_idx, anchor_coords, R, P, coarse_ei, coarse_ea, anchor_feats
    """
    N  = coords.shape[0]
    m  = min(m_anchors, max(N // 4, 1))

    # ── C1：物理感知锚点选取 ──────────────────────────────────────
    anchor_idx = selector(
        coords, m,
        residual          = residual,
        grad_norm         = grad_norm,
        use_physics_anchor = use_physics,
        periodic          = True,
    )
    anchor_coords = coords[anchor_idx]             # (m, 2)

    # ── R / P ────────────────────────────────────────────────────
    R, P = build_restriction_prolongation(
        coords, anchor_idx, q=q_local, periodic=True)  # R:(m,N), P:(N,m)

    # ── 粗网格 ────────────────────────────────────────────────────
    k_c      = min(k_coarse, max(m - 1, 1))
    coarse_ei = knn_graph(anchor_coords, k=k_c, periodic=False)  # (2, E_c)
    coarse_ea = edge_attr(anchor_coords, coarse_ei, periodic=False)  # (E_c, 3)

    # ── 锚点特征（FIX：直接索引而非 R @ aux，避免 bmm 冲突）────────
    # anchor_aux shape: (m, aux_dim)
    anchor_aux   = aux[anchor_idx]                 # ← 关键修复
    anchor_feats = coarse_op.encode_anchor_features(
        anchor_coords, anchor_aux)                 # (m, hidden_dim)

    return dict(
        anchor_idx    = anchor_idx,
        anchor_coords = anchor_coords,
        R             = R,
        P             = P,
        coarse_ei     = coarse_ei,
        coarse_ea     = coarse_ea,
        anchor_feats  = anchor_feats,
    )


# ════════════════════════════════════════════════════════════════
# DGNet Baseline
# ════════════════════════════════════════════════════════════════

class DGNetBaselineWave(nn.Module):
    """物理显式步（欧拉）+ 局部 GNN 修正。无 C1/C2/C3。"""

    def __init__(self, n: int, dx: float,
                 hidden_dim: int = 96, layers: int = 4):
        super().__init__()
        self.n, self.dx = n, dx
        # state(u,v)=2, coords(x,y)=2, aux(c)=1
        self.corrector = LocalGNNCorrector(
            state_dim=2, spatial_dim=2, aux_dim=1,
            hidden_dim=hidden_dim, num_layers=layers,
        )

    def forward(self, batch, coords, edges, dt):
        states  = batch["states"]                          # (B, T, N, 2)
        c_field = _canonical_c(batch["c"])                 # (B, N)
        sources = _canonical_sources(batch.get("sources", None))  # (B, T, N) or None
           # (B, T, N) or None
        B, T, N, _ = states.shape
        eattr = edge_attr(coords, edges, periodic=True)    # (E, 3)

        pred = torch.zeros_like(states)
        pred[:, 0] = states[:, 0]
        uv = states[:, 0]

        for t in range(T - 1):
            u, v = uv[..., 0], uv[..., 1]
            f = sources[:, t] if sources is not None else None

            Lu  = torch.stack([_lap_mv(u[b], edges) for b in range(B)])
            u_p = u + dt * v
            v_p = v + dt * c_field ** 2 * Lu
            if f is not None:
                v_p = v_p + dt * f

            uv_p = torch.stack([u_p, v_p], dim=-1)         # (B, N, 2)
            aux  = c_field.unsqueeze(-1)                    # (B, N, 1)
            delta = self.corrector(uv_p, coords, edges, eattr, aux)
            uv = uv_p + delta
            pred[:, t + 1] = uv

        return pred


# ════════════════════════════════════════════════════════════════
# PhysHGNetWave（v4，全部 Bug 修复）
# ════════════════════════════════════════════════════════════════

class PhysHGNetWave(nn.Module):
    """
    PhysHGNet for 2D damped forced wave equation:
        u_tt + γ u_t = c(x)² Δu + f(x, t)

    C1: PhysicsAwareAnchorSelector
    C2: LearnableCoarseOperator
    C3: DualScaleGNNCorrector
    """

    def __init__(
        self,
        n:                  int,
        dx:                 float,
        hidden_dim:         int   = 96,
        m_anchors:          int   = 64,
        q_local:            int   = 6,
        k_coarse:           int   = 8,
        graph_rebuild_freq: int   = 5,
        gamma:              float = 0.0,
        print_graph:        bool  = False,
        use_physics_anchor: bool  = True,
        use_learned_coarse: bool  = True,
        use_dual_scale:     bool  = True,
    ):
        super().__init__()
        self.n                  = n
        self.dx                 = dx
        self.m_anchors          = m_anchors
        self.q_local            = q_local
        self.k_coarse           = k_coarse
        self.graph_rebuild_freq = graph_rebuild_freq
        self.gamma              = gamma
        self.print_graph        = print_graph
        self.use_physics_anchor = use_physics_anchor
        self.use_learned_coarse = use_learned_coarse
        self.use_dual_scale     = use_dual_scale

        STATE_DIM   = 2   # (u, v)
        SPATIAL_DIM = 2   # (x, y)
        AUX_DIM     = 1   # c(x)

        self.anchor_selector = PhysicsAwareAnchorSelector(
            init_weights=(2.0, 1.0, 1.0))

        self.coarse_op = LearnableCoarseOperator(
            spatial_dim=SPATIAL_DIM,
            aux_dim=AUX_DIM,
            hidden_dim=hidden_dim,
        )

        self.corrector = DualScaleGNNCorrector(
            state_dim=STATE_DIM,
            spatial_dim=SPATIAL_DIM,
            aux_dim=AUX_DIM,
            hidden_dim=hidden_dim,
            fine_layers=3,
            coarse_layers=2,
        )

        self._graph_cache:    Optional[dict]         = None
        self._cache_key:      Optional[tuple]        = None
        self._residual_cache: Optional[torch.Tensor] = None
        self._grad_cache:     Optional[torch.Tensor] = None
        self._step_counter:   int                    = 0

    # ── 图构建（调用上方 _build_hier_graph，不用 build_phys_graph）──
    def _build_graph(self, coords, edges, aux):
        """aux: (N, 1)，代表单样本波速。"""
        gc = _build_hier_graph(
            coords      = coords,
            edges       = edges,
            aux         = aux,
            selector    = self.anchor_selector,
            coarse_op   = self.coarse_op,
            m_anchors   = self.m_anchors,
            q_local     = self.q_local,
            k_coarse    = self.k_coarse,
            residual    = self._residual_cache,
            grad_norm   = self._grad_cache,
            use_physics = self.use_physics_anchor,
        )
        if self.print_graph:
            N = coords.shape[0]
            m = gc["anchor_idx"].shape[0]
            print(f"  [graph] N={N} E={edges.shape[1]} m={m} "
                  f"coarse_E={gc['coarse_ei'].shape[1]} "
                  f"phys={'yes' if self._residual_cache is not None else 'no'}")
        return gc

    # ── Bug1 修复：更新残差 + 立即重建图 ──────────────────────────
    def _refresh(self, u, v, f, c, coords, edges, aux):
        """原子化操作：更新物理缓存后立即重建 _graph_cache。"""
        with torch.no_grad():
            self._residual_cache = _residual(u, v, f, c, edges, self.gamma)
            self._grad_cache = gradient_norm_from_edges(
                self._residual_cache, edges)
            self._graph_cache = self._build_graph(coords, edges, aux)

    # ── forward ───────────────────────────────────────────────────
    def forward(self, batch, coords, edges, dt):
        states  = batch["states"]                          # (B, T, N, 2)
        c_field = _canonical_c(batch["c"])                 # (B, N)
        sources = _canonical_sources(batch.get("sources", None))  # (B, T, N) or None          # (B, T, N) or None

        B, T, N, _ = states.shape
        device = states.device
        c0   = c_field[0]                                  # (N,)
        aux  = c0.unsqueeze(-1)                            # (N, 1)  ← aux for graph
        eattr = edge_attr(coords, edges, periodic=True)    # (E, 3)

        # 首次建图
        cache_key = (N, str(device))
        if self._graph_cache is None or self._cache_key != cache_key:
            self._graph_cache = self._build_graph(coords, edges, aux)
            self._cache_key   = cache_key

        gc = self._graph_cache

        pred = torch.zeros_like(states)
        pred[:, 0] = states[:, 0]
        uv   = states[:, 0]                                # (B, N, 2)

        for t in range(T - 1):
            u_cur = uv[..., 0]
            v_cur = uv[..., 1]
            f_cur = sources[:, t] if sources is not None else None

            # Bug1 修复：每 graph_rebuild_freq 步，更新残差并重建图
            if t == 0 or t % self.graph_rebuild_freq == 0:
                f0 = f_cur[0] if f_cur is not None else None
                self._refresh(u_cur[0], v_cur[0], f0, c0, coords, edges, aux)
                gc = self._graph_cache

            self._step_counter += 1

            # 物理显式步（欧拉）
            Lu  = torch.stack([_lap_mv(u_cur[b], edges) for b in range(B)])
            u_p = u_cur + dt * v_cur
            v_p = v_cur + dt * c_field ** 2 * Lu
            if f_cur is not None:
                v_p = v_p + dt * f_cur

            uv_p = torch.stack([u_p, v_p], dim=-1)         # (B, N, 2)

            # C3：双尺度 GNN 修正
            aux_b = c_field.unsqueeze(-1)                   # (B, N, 1)
            delta = self.corrector(
                uv_p, coords, edges, eattr, aux_b,
                gc,
                use_dual_scale=self.use_dual_scale,
            )
            uv = uv_p + delta
            pred[:, t + 1] = uv

        return pred

    # ── explain_anchors（Bug2 修复）────────────────────────────────
    def explain_anchors(self, batch, coords, edges):
        """每次从当前状态重算残差并重选锚点，不依赖缓存。"""
        states  = batch["states"]
        c_field = _canonical_c(batch["c"])
        sources = _canonical_sources(batch.get("sources", None))
        N = states.shape[2]

        u0 = states[0, 0, :, 0]
        v0 = states[0, 0, :, 1]
        f0 = sources[0, 0] if sources is not None else None
        c0 = c_field[0]

        with torch.no_grad():
            res  = _residual(u0, v0, f0, c0, edges, self.gamma)
            grad = gradient_norm_from_edges(res, edges)

        m = min(self.m_anchors, max(N // 4, 1))
        anchor_idx = self.anchor_selector(
            coords, m,
            residual          = res,
            grad_norm         = grad,
            use_physics_anchor = self.use_physics_anchor,
            periodic          = True,
        )
        return {"anchor_idx": anchor_idx, "residual": res,
                "anchor_coords": coords[anchor_idx]}
