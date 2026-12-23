"""Readout-aware optimizers unifying forgetting (2610.09835) & LoP (2612.17786) controls.

All optimizers use ``param_group["is_readout"] = True`` to identify softmax/readout
weight (and optional bias) tensors, leaving hidden/body parameter groups identical to
standard ``torch.optim.AdamW`` or ``torch.optim.SGD``. Pass active target IDs or a
boolean mask via ``step(active_rows=y)`` (or ``set_active_rows(y)`` before ``step()``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch.optim import Optimizer


def _to_active_mask(
    active_rows: torch.Tensor | Sequence[int] | None,
    num_rows: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Convert target class/token indices or a bool mask into a 1D bool mask."""
    if active_rows is None:
        return None
    if isinstance(active_rows, torch.Tensor):
        t = active_rows.detach().to(device=device)
        if t.dtype == torch.bool:
            if t.ndim != 1 or t.numel() != num_rows:
                raise ValueError(f"bool mask shape {tuple(t.shape)} != ({num_rows},)")
            return t
        idx = t.reshape(-1).long()
    else:
        idx = torch.tensor(list(active_rows), dtype=torch.long, device=device).reshape(-1)
    mask = torch.zeros(num_rows, dtype=torch.bool, device=device)
    valid = idx[(idx >= 0) & (idx < num_rows)]
    if valid.numel() > 0:
        mask[valid] = True
    return mask


def _broadcast_mask(mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return mask.view(-1, *([1] * (ref.ndim - 1)))


def _update_row_telemetry(
    out: dict[str, float],
    sqrt_v_hat: torch.Tensor,
    eff_eps: float | torch.Tensor,
    mask: torch.Tensor,
    s_ref: float,
) -> None:
    row_v = sqrt_v_hat.reshape(mask.numel(), -1).mean(dim=1)
    ratios = row_v / (row_v + eff_eps)
    out["last_s_ref"] = float(s_ref)
    out["active_step_ratio"] = float(ratios[mask].mean().item()) if mask.any() else math.nan
    absent = ~mask
    out["absent_step_ratio"] = float(ratios[absent].mean().item()) if absent.any() else math.nan
    fp = absent & (row_v >= 0.5 * s_ref)
    out["fp_row_step_ratio"] = float(ratios[fp].mean().item()) if fp.any() else math.nan


class AutoEpsAdamW(Optimizer):
    """AdamW with self-calibrated readout denominator floor on absent target rows.

    When ``selective=True`` (default, standard form), active readout rows (``a_k = 1``)
    use the exact standard AdamW denominator ``sqrt(v_hat_k) + eps`` (zero slowdown),
    while absent rows (``a_k = 0``) use ``sqrt(v_hat_k) + eps + c * s_ref`` anchored to
    ``s_ref = max(median_{k: a_k=1}(sqrt(v_hat_k)), eps)`` (computed in ``fp32``).
    Set ``selective=False`` only to ablate uniform-head scaling. If ``active_rows`` is
    empty (no reference rows), safely falls back to standard ``eps`` with zero NaN/inf.
    Reduces identically to ``torch.optim.AdamW`` when ``c == 0.0``.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        c: float = 1.0,
        absent_wd: bool = True,
        selective: bool = True,
    ) -> None:
        if c < 0.0:
            raise ValueError(f"c must be non-negative, got {c}")
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, is_readout=False
        )
        super().__init__(params, defaults)
        self.c = float(c)
        self.absent_wd = bool(absent_wd)
        self.selective = bool(selective)
        self._active_rows: torch.Tensor | Sequence[int] | None = None
        self.telemetry: dict[str, float] = {}

    def set_active_rows(self, active_rows: torch.Tensor | Sequence[int] | None) -> None:
        self._active_rows = active_rows

    @torch.no_grad()
    def step(
        self,
        closure: Any = None,
        active_rows: torch.Tensor | Sequence[int] | None = None,
    ) -> Any:
        loss = closure() if closure is not None else None
        rows = self._active_rows if active_rows is None else active_rows
        self._active_rows = None
        for group in self.param_groups:
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            b1, b2 = group["betas"]
            is_readout = bool(group.get("is_readout", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                m, v = st["exp_avg"], st["exp_avg_sq"]
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                bc1 = 1.0 - b1 ** st["step"]
                bc2 = 1.0 - b2 ** st["step"]
                sqrt_v_hat = v.sqrt().div_(math.sqrt(bc2))
                m_hat = m / bc1

                mask = (
                    _to_active_mask(rows, p.shape[0], p.device)
                    if (is_readout and p.ndim >= 1)
                    else None
                )
                eff_eps: float | torch.Tensor = eps
                if is_readout and self.c > 0.0 and mask is not None and bool(mask.any()):
                    s_ref = max(float(torch.median(sqrt_v_hat[mask].float()).item()), eps)
                    if self.selective:
                        eff_row = torch.full(
                            (p.shape[0],), eps, dtype=torch.float32, device=p.device
                        )
                        eff_row[~mask] = eps + self.c * s_ref
                        eff_eps = _broadcast_mask(eff_row, p).to(p.dtype)
                        tel_eps: float | torch.Tensor = eff_row
                    else:
                        eff_eps = eps + self.c * s_ref
                        tel_eps = eff_eps
                    if p.ndim >= 2:
                        _update_row_telemetry(
                            self.telemetry, sqrt_v_hat.float(), tel_eps, mask, s_ref
                        )

                if wd != 0.0:
                    if is_readout and (not self.absent_wd) and mask is not None:
                        p.mul_(1.0 - lr * wd * _broadcast_mask(mask, p).to(p.dtype))
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(m_hat / (sqrt_v_hat + eff_eps), alpha=-lr)
        return loss


class ActiveGateAdamW(Optimizer):
    """AdamW that freezes gradient, ``m``, ``v``, and optional WD on absent readout rows.

    Uses per-row step counters so bias correction tracks actual active updates cleanly.
    Refuses tied embeddings by default because zeroing absent rows drops input grads.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        absent_wd: bool = False,
        tied_embeddings: bool = False,
        allow_tied_override: bool = False,
    ) -> None:
        if tied_embeddings and not allow_tied_override:
            raise ValueError(
                "ActiveGateAdamW freezes absent rows; on tied embeddings that drops input grads. "
                "Pass allow_tied_override=True only for deliberate ablations."
            )
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, is_readout=False
        )
        super().__init__(params, defaults)
        self.absent_wd = bool(absent_wd)
        self._active_rows: torch.Tensor | Sequence[int] | None = None
        self.telemetry: dict[str, float] = {}

    def set_active_rows(self, active_rows: torch.Tensor | Sequence[int] | None) -> None:
        self._active_rows = active_rows

    @torch.no_grad()
    def step(
        self,
        closure: Any = None,
        active_rows: torch.Tensor | Sequence[int] | None = None,
    ) -> Any:
        loss = closure() if closure is not None else None
        rows = self._active_rows if active_rows is None else active_rows
        self._active_rows = None
        for group in self.param_groups:
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            b1, b2 = group["betas"]
            is_readout = bool(group.get("is_readout", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    if is_readout and p.ndim >= 1:
                        st["row_steps"] = torch.zeros(p.shape[0], dtype=torch.long, device=p.device)
                m, v = st["exp_avg"], st["exp_avg_sq"]

                if is_readout and p.ndim >= 1 and rows is not None:
                    mask = _to_active_mask(rows, p.shape[0], p.device)
                    assert mask is not None
                    if not bool(mask.any()):
                        if wd != 0.0 and self.absent_wd:
                            p.mul_(1.0 - lr * wd)
                        self.telemetry["active_frac"] = 0.0
                        continue
                    idx = mask.nonzero(as_tuple=False).squeeze(1)
                    st["row_steps"][idx] += 1
                    rs = st["row_steps"][idx].float()
                    bc1 = (1.0 - torch.pow(b1, rs)).view(-1, *([1] * (p.ndim - 1)))
                    bc2 = (1.0 - torch.pow(b2, rs)).view(-1, *([1] * (p.ndim - 1)))
                    g_a = g[idx]
                    m_a = m[idx].mul(b1).add(g_a, alpha=1.0 - b1)
                    v_a = v[idx].mul(b2).addcmul(g_a, g_a, value=1.0 - b2)
                    m[idx], v[idx] = m_a, v_a
                    if wd != 0.0:
                        if self.absent_wd:
                            p.mul_(1.0 - lr * wd)
                        else:
                            p[idx] = p[idx] * (1.0 - lr * wd)
                    step_a = (m_a.float() / bc1) / (v_a.float().sqrt() / bc2.sqrt() + eps)
                    p[idx] = p[idx] - lr * step_a.to(p.dtype)
                    self.telemetry["active_frac"] = float(mask.float().mean().item())
                else:
                    st["step"] += 1
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    p.add_((m / bc1) / (v.sqrt() / math.sqrt(bc2) + eps), alpha=-lr)
        return loss


class AutoSNRSGD(Optimizer):
    """SGD+momentum twin scaling absent readout row grads by ``clip(||g_k||/(c*s_ref), 0, 1)``."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        c: float = 1.0,
        absent_wd: bool = True,
    ) -> None:
        if c < 0.0:
            raise ValueError(f"c must be non-negative, got {c}")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, is_readout=False)
        super().__init__(params, defaults)
        self.c = float(c)
        self.absent_wd = bool(absent_wd)
        self._active_rows: torch.Tensor | Sequence[int] | None = None
        self.telemetry: dict[str, float] = {}

    def set_active_rows(self, active_rows: torch.Tensor | Sequence[int] | None) -> None:
        self._active_rows = active_rows

    @torch.no_grad()
    def step(
        self,
        closure: Any = None,
        active_rows: torch.Tensor | Sequence[int] | None = None,
    ) -> Any:
        loss = closure() if closure is not None else None
        rows = self._active_rows if active_rows is None else active_rows
        self._active_rows = None
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            is_readout = bool(group.get("is_readout", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.clone()
                mask = (
                    _to_active_mask(rows, p.shape[0], p.device)
                    if (is_readout and p.ndim >= 1)
                    else None
                )
                if is_readout and self.c > 0.0 and mask is not None and bool(mask.any()):
                    # Scale absent rows strictly on the raw task gradient before weight decay.
                    norms = g.reshape(p.shape[0], -1).float().norm(dim=1)
                    s_ref = max(float(torch.median(norms[mask]).item()), 1e-12)
                    absent = ~mask
                    if bool(absent.any()):
                        scale = torch.clamp(norms[absent] / (self.c * s_ref), 0.0, 1.0)
                        g[absent] *= _broadcast_mask(scale, g[absent]).to(g.dtype)
                        self.telemetry["absent_step_ratio"] = float(scale.mean().item())
                    self.telemetry["last_s_ref"] = s_ref
                    self.telemetry["active_step_ratio"] = 1.0
                if wd != 0.0:
                    if is_readout and (not self.absent_wd) and mask is not None:
                        g.add_(p * _broadcast_mask(mask, p).to(p.dtype), alpha=wd)
                    else:
                        g.add_(p, alpha=wd)
                if mom != 0.0:
                    st = self.state[p]
                    buf = st.get("momentum_buffer")
                    if buf is None:
                        buf = g.clone()
                        st["momentum_buffer"] = buf
                    else:
                        buf.mul_(mom).add_(g)
                    p.add_(buf, alpha=-lr)
                else:
                    p.add_(g, alpha=-lr)
        return loss


class ActiveGateSGD(Optimizer):
    """SGD+momentum that freezes grad, momentum buffer, and optional WD on absent readout rows."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        absent_wd: bool = False,
        tied_embeddings: bool = False,
        allow_tied_override: bool = False,
    ) -> None:
        if tied_embeddings and not allow_tied_override:
            raise ValueError("ActiveGateSGD freezes absent rows; unsafe on tied embeddings.")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, is_readout=False)
        super().__init__(params, defaults)
        self.absent_wd = bool(absent_wd)
        self._active_rows: torch.Tensor | Sequence[int] | None = None

    def set_active_rows(self, active_rows: torch.Tensor | Sequence[int] | None) -> None:
        self._active_rows = active_rows

    @torch.no_grad()
    def step(
        self,
        closure: Any = None,
        active_rows: torch.Tensor | Sequence[int] | None = None,
    ) -> Any:
        loss = closure() if closure is not None else None
        rows = self._active_rows if active_rows is None else active_rows
        self._active_rows = None
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            is_readout = bool(group.get("is_readout", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                if is_readout and p.ndim >= 1 and rows is not None:
                    mask = _to_active_mask(rows, p.shape[0], p.device)
                    assert mask is not None
                    if not bool(mask.any()):
                        if wd != 0.0 and self.absent_wd:
                            p.add_(p, alpha=-lr * wd)
                        continue
                    idx = mask.nonzero(as_tuple=False).squeeze(1)
                    g_a = p.grad[idx].clone()
                    if wd != 0.0:
                        g_a.add_(p[idx], alpha=wd)
                    if mom != 0.0:
                        st = self.state[p]
                        if "momentum_buffer" not in st:
                            st["momentum_buffer"] = torch.zeros_like(p)
                        buf_a = st["momentum_buffer"][idx].mul(mom).add(g_a)
                        st["momentum_buffer"][idx] = buf_a
                        p[idx] = p[idx] - lr * buf_a
                    else:
                        p[idx] = p[idx] - lr * g_a
                else:
                    g = p.grad.clone()
                    if wd != 0.0:
                        g.add_(p, alpha=wd)
                    if mom != 0.0:
                        st = self.state[p]
                        buf = st.get("momentum_buffer")
                        if buf is None:
                            buf = g.clone()
                            st["momentum_buffer"] = buf
                        else:
                            buf.mul_(mom).add_(g)
                        p.add_(buf, alpha=-lr)
                    else:
                        p.add_(g, alpha=-lr)
        return loss
