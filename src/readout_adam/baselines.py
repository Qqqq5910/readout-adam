"""Baseline factories, SingularClip (arXiv:2608.18319), and HeadReset (arXiv:2612.17786)."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn

from readout_adam.optimizer import (
    ActiveGateAdamW,
    ActiveGateSGD,
    AutoEpsAdamW,
    AutoSNRSGD,
)


def split_readout_params(
    model: nn.Module,
    readout_params: Iterable[nn.Parameter] | nn.Module | None = None,
    *,
    lr: float,
    weight_decay: float = 0.01,
    eps_body: float = 1e-8,
    eps_head: float = 1e-8,
    momentum: float | None = None,
) -> list[dict[str, object]]:
    """Split ``model`` into body and ``is_readout=True`` parameter groups (deduplicated)."""
    if readout_params is None:
        head_ptrs: set[int] = set()
    elif isinstance(readout_params, nn.Module):
        head_ptrs = {p.data_ptr() for p in readout_params.parameters() if p.requires_grad}
    else:
        head_ptrs = {p.data_ptr() for p in readout_params if p.requires_grad}

    body: list[nn.Parameter] = []
    head: list[nn.Parameter] = []
    seen: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad:
            continue
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if ptr in head_ptrs:
            head.append(p)
        else:
            body.append(p)

    body_group: dict[str, object] = {
        "params": body,
        "lr": lr,
        "weight_decay": weight_decay,
        "is_readout": False,
    }
    head_group: dict[str, object] = {
        "params": head,
        "lr": lr,
        "weight_decay": weight_decay,
        "is_readout": True,
    }
    if momentum is None:
        body_group["eps"] = eps_body
        head_group["eps"] = eps_head
    else:
        body_group["momentum"] = momentum
        head_group["momentum"] = momentum

    groups = [g for g in (body_group, head_group) if g["params"]]
    return groups


def make_adamw(
    model: nn.Module,
    readout: Iterable[nn.Parameter] | nn.Module | None,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    groups = split_readout_params(
        model, readout, lr=lr, weight_decay=weight_decay, eps_body=eps, eps_head=eps
    )
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, eps=eps)


def make_output_scoped_eps_adamw(
    model: nn.Module,
    readout: Iterable[nn.Parameter] | nn.Module | None,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    eps_body: float = 1e-8,
    eps_head: float = 1e-4,
) -> torch.optim.AdamW:
    """Output-scoped epsilon AdamW baseline (Han, Song & Park, arXiv:2610.09835)."""
    groups = split_readout_params(
        model, readout, lr=lr, weight_decay=weight_decay, eps_body=eps_body, eps_head=eps_head
    )
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, eps=eps_body)


def make_sgd_m(
    model: nn.Module,
    readout: Iterable[nn.Parameter] | nn.Module | None,
    *,
    lr: float = 1e-2,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> torch.optim.SGD:
    groups = split_readout_params(
        model, readout, lr=lr, weight_decay=weight_decay, momentum=momentum
    )
    return torch.optim.SGD(groups, lr=lr, momentum=momentum, weight_decay=weight_decay)


def make_auto_eps_adamw(
    model: nn.Module,
    readout: Iterable[nn.Parameter] | nn.Module | None,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
    c: float = 1.0,
    absent_wd: bool = True,
) -> AutoEpsAdamW:
    groups = split_readout_params(
        model, readout, lr=lr, weight_decay=weight_decay, eps_body=eps, eps_head=eps
    )
    return AutoEpsAdamW(groups, lr=lr, eps=eps, weight_decay=weight_decay, c=c, absent_wd=absent_wd)


def make_active_gate_adamw(
    model: nn.Module,
    readout: Iterable[nn.Parameter] | nn.Module | None,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
    absent_wd: bool = False,
    tied_embeddings: bool = False,
    allow_tied_override: bool = False,
) -> ActiveGateAdamW:
    groups = split_readout_params(
        model, readout, lr=lr, weight_decay=weight_decay, eps_body=eps, eps_head=eps
    )
    return ActiveGateAdamW(
        groups,
        lr=lr,
        eps=eps,
        weight_decay=weight_decay,
        absent_wd=absent_wd,
        tied_embeddings=tied_embeddings,
        allow_tied_override=allow_tied_override,
    )


def make_auto_snr_sgd(
    model: nn.Module,
    readout: Iterable[nn.Parameter] | nn.Module | None,
    *,
    lr: float = 1e-2,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
    c: float = 1.0,
    absent_wd: bool = True,
) -> AutoSNRSGD:
    groups = split_readout_params(
        model, readout, lr=lr, weight_decay=weight_decay, momentum=momentum
    )
    return AutoSNRSGD(
        groups, lr=lr, momentum=momentum, weight_decay=weight_decay, c=c, absent_wd=absent_wd
    )


def make_active_gate_sgd(
    model: nn.Module,
    readout: Iterable[nn.Parameter] | nn.Module | None,
    *,
    lr: float = 1e-2,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
    absent_wd: bool = False,
    tied_embeddings: bool = False,
    allow_tied_override: bool = False,
) -> ActiveGateSGD:
    groups = split_readout_params(
        model, readout, lr=lr, weight_decay=weight_decay, momentum=momentum
    )
    return ActiveGateSGD(
        groups,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        absent_wd=absent_wd,
        tied_embeddings=tied_embeddings,
        allow_tied_override=allow_tied_override,
    )


class SingularClip:
    """Singular-value clipping projection (Kastner et al., arXiv:2608.18319, Alg. 1).

    Reshapes linear/conv weight matrices to 2D, computes SVD, clamps singular values to
    ``[1 / c, c]``, and writes the Frobenius-nearest clipped matrix back in place.
    """

    def __init__(self, c: float = 2.0, period_k: int = 1, include_head: bool = False) -> None:
        if c < 1.0:
            raise ValueError(f"c must be >= 1.0, got {c}")
        if period_k <= 0:
            raise ValueError(f"period_k must be positive, got {period_k}")
        self.c = float(c)
        self.period_k = int(period_k)
        self.include_head = bool(include_head)

    def should_step(self, step: int) -> bool:
        return (int(step) > 0) and (int(step) % self.period_k == 0)

    @torch.no_grad()
    def apply(
        self,
        model: nn.Module,
        readout_params: Iterable[nn.Parameter] | nn.Module | None = None,
    ) -> int:
        if readout_params is None:
            head_ptrs: set[int] = set()
        elif isinstance(readout_params, nn.Module):
            head_ptrs = {p.data_ptr() for p in readout_params.parameters()}
        else:
            head_ptrs = {p.data_ptr() for p in readout_params}

        lo, hi = 1.0 / self.c, self.c
        clipped = 0
        for module in model.modules():
            if not isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                continue
            w = module.weight
            if (not self.include_head) and (w.data_ptr() in head_ptrs):
                continue
            orig_dtype = w.dtype
            w2d = w.detach().float().reshape(w.shape[0], -1)
            u, s, vh = torch.linalg.svd(w2d, full_matrices=False)
            s_new = torch.clamp(s, min=lo, max=hi)
            w_new = (u * s_new.unsqueeze(0)) @ vh
            w.copy_(w_new.reshape_as(w).to(orig_dtype))
            clipped += 1
        return clipped


@torch.no_grad()
def reset_readout_head(
    readout: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    mode: str = "kaiming",
) -> None:
    """Re-initialize a readout head (oracle plasticity reference, cf. arXiv:2612.17786)."""
    if mode not in {"kaiming", "xavier"}:
        raise ValueError(f"mode must be 'kaiming' or 'xavier', got {mode!r}")
    for m in readout.modules():
        if isinstance(m, nn.Linear):
            if mode == "kaiming":
                nn.init.kaiming_uniform_(m.weight, a=5**0.5)
            else:
                nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    if optimizer is not None:
        for p in readout.parameters():
            if p in optimizer.state:
                optimizer.state[p].clear()
