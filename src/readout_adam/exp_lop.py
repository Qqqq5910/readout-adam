"""Track A: Non-reset Loss of Plasticity (A1) & Dual Retention/Plasticity (A2).

Implements the exact un-cheatable comparison matrix from #129/#130:
  - Arms: adamw_1e8, sgd_m, adamw_eps1e4, active_gate, singular_clip,
          head_reset, auto_eps, auto_snr_sgd
  - Logs collapse step, per-unit switch-off & return rates (cf. arXiv:2612.17786),
    dormant fraction, active vs. absent head row norms, logit norm, effective rank,
    and readout optimizer telemetry.
  - Supports atomic checkpointing (tmp -> rename), --resume, and <10s CPU --smoke mode.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from readout_adam.baselines import (
    SingularClip,
    make_active_gate_adamw,
    make_adamw,
    make_auto_eps_adamw,
    make_auto_snr_sgd,
    make_output_scoped_eps_adamw,
    make_sgd_m,
    reset_readout_head,
)

TRACK_A_SCHEMA = pa.schema(
    [
        ("track", pa.string()),
        ("arm", pa.string()),
        ("seed", pa.int64()),
        ("task_idx", pa.int64()),
        ("global_step", pa.int64()),
        ("num_classes", pa.int64()),
        ("new_task_acc", pa.float64()),
        ("old_task_acc", pa.float64()),
        ("mean_seen_acc", pa.float64()),
        ("train_loss", pa.float64()),
        ("collapse_flag", pa.bool_()),
        ("collapse_task", pa.int64()),
        ("dormant_frac", pa.float64()),
        ("switch_off_rate", pa.float64()),
        ("return_rate", pa.float64()),
        ("head_norm_active", pa.float64()),
        ("head_norm_absent", pa.float64()),
        ("logit_norm", pa.float64()),
        ("effective_rank", pa.float64()),
        ("last_s_ref", pa.float64()),
        ("absent_step_ratio", pa.float64()),
        ("fp_row_step_ratio", pa.float64()),
    ]
)

DEFAULT_ARMS = [
    "adamw_1e8",
    "sgd_m",
    "adamw_eps1e4",
    "active_gate",
    "singular_clip",
    "head_reset",
    "auto_eps",
    "auto_snr_sgd",
]


class MLPClassifier(nn.Module):
    """Compact 2-hidden-layer ReLU MLP exposing penultimate features and readout head."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes, bias=True)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        return F.relu(self.fc2(h))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_features(x)
        return self.head(h), h


def _effective_rank(features: torch.Tensor) -> float:
    """Roy-Vetterli (2007) entropy effective rank of penultimate activations."""
    if features.shape[0] < 2:
        return math.nan
    s = torch.linalg.svdvals(features.detach().float())
    s_sum = float(s.sum().item())
    if s_sum <= 1e-12:
        return 0.0
    p = s / s_sum
    p = p[p > 1e-12]
    ent = -float((p * torch.log(p)).sum().item())
    return float(math.exp(ent))


def _atomic_save(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    table = pa.Table.from_pylist(rows, schema=TRACK_A_SCHEMA)
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def _build_optimizer(
    arm: str,
    model: MLPClassifier,
    *,
    adam_lr: float,
    sgd_lr: float,
    sgd_momentum: float,
    weight_decay: float,
    auto_eps_c: float,
    singular_clip_c: float = 2.0,
    singular_clip_every_tasks: int = 1,
) -> tuple[torch.optim.Optimizer, SingularClip | None, bool]:
    if arm == "adamw_1e8":
        return make_adamw(model, model.head, lr=adam_lr, weight_decay=weight_decay, eps=1e-8), None, False
    if arm == "adamw_eps1e4":
        opt = make_output_scoped_eps_adamw(
            model, model.head, lr=adam_lr, weight_decay=weight_decay, eps_body=1e-8, eps_head=1e-4
        )
        return opt, None, False
    if arm == "active_gate":
        return (
            make_active_gate_adamw(
                model, model.head, lr=adam_lr, weight_decay=weight_decay, absent_wd=False
            ),
            None,
            False,
        )
    if arm == "auto_eps":
        return (
            make_auto_eps_adamw(
                model, model.head, lr=adam_lr, weight_decay=weight_decay, c=auto_eps_c
            ),
            None,
            False,
        )
    if arm == "singular_clip":
        opt = make_adamw(model, model.head, lr=adam_lr, weight_decay=weight_decay, eps=1e-8)
        return (
            opt,
            SingularClip(c=singular_clip_c, period_k=singular_clip_every_tasks, include_head=False),
            False,
        )
    if arm == "head_reset":
        return make_adamw(model, model.head, lr=adam_lr, weight_decay=weight_decay, eps=1e-8), None, True
    if arm == "sgd_m":
        return (
            make_sgd_m(model, model.head, lr=sgd_lr, momentum=sgd_momentum, weight_decay=weight_decay),
            None,
            False,
        )
    if arm == "auto_snr_sgd":
        return (
            make_auto_snr_sgd(
                model,
                model.head,
                lr=sgd_lr,
                momentum=sgd_momentum,
                weight_decay=weight_decay,
                c=auto_eps_c,
            ),
            None,
            False,
        )
    raise ValueError(f"Unknown Track A arm {arm!r}; expected one of {DEFAULT_ARMS}")


def _step_optimizer(opt: torch.optim.Optimizer, active_rows: torch.Tensor) -> None:
    if hasattr(opt, "set_active_rows"):
        opt.set_active_rows(active_rows)
    opt.step()


def _make_synthetic_dataset(
    in_dim: int, num_classes: int, samples_per_class: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate structured Gaussian prototypes (train + eval) with zero network dependency."""
    rng = torch.Generator().manual_seed(seed + 777)
    protos = torch.randn(num_classes, in_dim, generator=rng) * 1.6
    xs_tr, ys_tr, xs_ev, ys_ev = [], [], [], []
    n_ev = max(16, samples_per_class // 3)
    for k in range(num_classes):
        xs_tr.append(protos[k] + torch.randn(samples_per_class, in_dim, generator=rng) * 0.9)
        ys_tr.append(torch.full((samples_per_class,), k, dtype=torch.long))
        xs_ev.append(protos[k] + torch.randn(n_ev, in_dim, generator=rng) * 0.9)
        ys_ev.append(torch.full((n_ev,), k, dtype=torch.long))
    return torch.cat(xs_tr), torch.cat(ys_tr), torch.cat(xs_ev), torch.cat(ys_ev)


def _load_mnist_or_synthetic(
    in_dim: int,
    num_classes: int,
    *,
    synthetic: bool,
    data_dir: Path,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Load torchvision MNIST (mapped to 10 classes) if requested & available, else synthetic."""
    if not synthetic:
        try:
            from torchvision import datasets  # type: ignore[import-untyped]

            tr = datasets.MNIST(root=str(data_dir), train=True, download=True)
            ev = datasets.MNIST(root=str(data_dir), train=False, download=True)
            x_tr = tr.data.float().reshape(len(tr), -1) / 255.0
            x_tr = (x_tr - x_tr.mean()) / (x_tr.std() + 1e-6)
            y_tr = tr.targets.long()
            x_ev = ev.data.float().reshape(len(ev), -1) / 255.0
            x_ev = (x_ev - x_ev.mean()) / (x_ev.std() + 1e-6)
            y_ev = ev.targets.long()
            return x_tr, y_tr, x_ev, y_ev, x_tr.shape[1]
        except Exception as exc:
            print(f"[exp_lop] torchvision MNIST unavailable ({exc}); falling back to synthetic.")
    x_tr, y_tr, x_ev, y_ev = _make_synthetic_dataset(in_dim, num_classes, samples_per_class=48, seed=seed)
    return x_tr, y_tr, x_ev, y_ev, in_dim


@torch.no_grad()
def _eval_task(
    model: MLPClassifier,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
) -> tuple[float, torch.Tensor, float]:
    model.eval()
    logits, feats = model(x.to(device))
    preds = logits.argmax(dim=1)
    acc = float((preds == y.to(device)).float().mean().item())
    logit_norm = float(logits.float().norm(dim=1).mean().item())
    return acc, feats.cpu(), logit_norm


def run_single_track_a(
    track: str,
    arm: str,
    seed: int,
    cfg: dict[str, Any],
    *,
    out_dir: Path,
    ckpt_dir: Path,
    synthetic: bool,
    resume: bool,
    device: torch.device,
) -> Path:
    shard_path = out_dir / f"{track}__{arm}__s{seed}.parquet"
    ckpt_path = ckpt_dir / f"{track}__{arm}__s{seed}.pt"
    if resume and shard_path.exists():
        print(f"[skip] {shard_path.name} already complete.")
        return shard_path

    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    tcfg = cfg[track]
    num_tasks = int(tcfg["num_tasks"])
    steps_per_task = int(tcfg["steps_per_task"])
    batch_size = int(tcfg["batch_size"])
    hidden_dim = int(tcfg["hidden_dim"])
    num_classes = int(tcfg.get("num_classes", tcfg.get("total_classes", 100)))
    in_dim_default = 64 if synthetic else 784

    if track == "a1_lop":
        x_tr_base, y_tr_base, x_ev_base, y_ev_base, in_dim = _load_mnist_or_synthetic(
            in_dim_default,
            num_classes if synthetic else 10,
            synthetic=synthetic,
            data_dir=ckpt_dir.parent / "data_cache",
            seed=seed,
        )
        base_classes = int(y_tr_base.max().item()) + 1
        active_per_task = min(10, base_classes, num_classes)
        # Pre-index base samples by class for fast sampling
        tr_by_c = [torch.nonzero(y_tr_base == c, as_tuple=False).squeeze(1) for c in range(base_classes)]
        ev_by_c = [torch.nonzero(y_ev_base == c, as_tuple=False).squeeze(1) for c in range(base_classes)]
    else:
        in_dim = 64
        x_tr_base, y_tr_base, x_ev_base, y_ev_base = _make_synthetic_dataset(
            in_dim, num_classes, samples_per_class=64, seed=seed + 101
        )
        classes_per_task = int(tcfg.get("classes_per_task", 5))
        tr_by_c = [torch.nonzero(y_tr_base == c, as_tuple=False).squeeze(1) for c in range(num_classes)]
        ev_by_c = [torch.nonzero(y_ev_base == c, as_tuple=False).squeeze(1) for c in range(num_classes)]
        active_per_task = classes_per_task

    model = MLPClassifier(in_dim=in_dim, hidden_dim=hidden_dim, num_classes=num_classes).to(device)
    opt, sclip, do_head_reset = _build_optimizer(
        arm,
        model,
        adam_lr=float(tcfg["adam_lr"]),
        sgd_lr=float(tcfg["sgd_lr"]),
        sgd_momentum=float(tcfg["sgd_momentum"]),
        weight_decay=float(tcfg["weight_decay"]),
        auto_eps_c=float(tcfg["auto_eps_c"]),
        singular_clip_c=float(tcfg.get("singular_clip_c", 2.0)),
        singular_clip_every_tasks=int(tcfg.get("singular_clip_every_tasks", 1)),
    )

    rows: list[dict[str, Any]] = []
    start_task = 0
    global_step = 0
    prev_silent: torch.Tensor | None = None
    collapse_task = -1
    collapse_thresh = float(tcfg.get("collapse_acc_threshold", 0.05))
    collapse_win = int(tcfg.get("collapse_window", 5))
    recent_accs: list[float] = []
    task0_eval: tuple[torch.Tensor, torch.Tensor] | None = None
    seen_evals: list[tuple[torch.Tensor, torch.Tensor]] = []

    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rows = list(ck["rows"])
        start_task = int(ck["next_task"])
        global_step = int(ck["global_step"])
        prev_silent = ck["prev_silent"]
        collapse_task = int(ck["collapse_task"])
        recent_accs = list(ck["recent_accs"])
        if "np_rng_state" in ck:
            np_rng.bit_generator.state = ck["np_rng_state"]
        if "torch_rng_state" in ck:
            torch.set_rng_state(ck["torch_rng_state"])
        print(f"[resume] {ckpt_path.name} from task {start_task}/{num_tasks}")

    def _task_spec(ti: int) -> tuple[torch.Tensor, list[int], list[int]]:
        """Deterministic task permutation & class mapping derived purely from (seed, ti)."""
        t_rng = np.random.default_rng(seed * 10007 + ti * 31 + (0 if track == "a1_lop" else 5003))
        if track == "a1_lop":
            pix_perm = torch.from_numpy(t_rng.permutation(in_dim)).long()
            src_classes = t_rng.choice(len(tr_by_c), size=active_per_task, replace=False).tolist()
            dst_classes = t_rng.choice(num_classes, size=active_per_task, replace=False).tolist()
        else:
            pix_perm = torch.arange(in_dim, dtype=torch.long)
            start_c = (ti * active_per_task) % num_classes
            src_classes = [(start_c + j) % num_classes for j in range(active_per_task)]
            dst_classes = list(src_classes)
        return pix_perm, src_classes, dst_classes

    def _gather_eval(ti: int) -> tuple[torch.Tensor, torch.Tensor]:
        pix_perm, src_cs, dst_cs = _task_spec(ti)
        xs, ys = [], []
        for sc, dc in zip(src_cs, dst_cs, strict=True):
            idx = ev_by_c[sc]
            xs.append(x_ev_base[idx][:, pix_perm])
            ys.append(torch.full((idx.numel(),), dc, dtype=torch.long))
        return torch.cat(xs), torch.cat(ys)

    if start_task > 0:
        task0_eval = _gather_eval(0)
        if track == "a2_dual":
            seen_evals = [_gather_eval(k) for k in range(start_task)]

    for ti in range(start_task, num_tasks):
        if do_head_reset and ti > 0:
            reset_readout_head(model.head, optimizer=opt, mode="kaiming")

        pix_perm, src_cs, dst_cs = _task_spec(ti)
        pool_x, pool_y = [], []
        for sc, dc in zip(src_cs, dst_cs, strict=True):
            idx = tr_by_c[sc]
            pool_x.append(x_tr_base[idx][:, pix_perm])
            pool_y.append(torch.full((idx.numel(),), dc, dtype=torch.long))
        tx = torch.cat(pool_x).to(device)
        ty = torch.cat(pool_y).to(device)
        n_pool = tx.shape[0]
        active_mask_cpu = torch.zeros(num_classes, dtype=torch.bool)
        for dc in dst_cs:
            active_mask_cpu[dc] = True

        model.train()
        last_loss = math.nan
        for _ in range(steps_per_task):
            b_idx = torch.from_numpy(np_rng.integers(0, n_pool, size=batch_size)).long().to(device)
            bx, by = tx[b_idx], ty[b_idx]
            opt.zero_grad(set_to_none=True)
            logits, _ = model(bx)
            loss = F.cross_entropy(logits, by)
            loss.backward()
            _step_optimizer(opt, by)
            last_loss = float(loss.item())
            global_step += 1

        if sclip is not None and sclip.should_step(ti + 1):
            sclip.apply(model, readout_params=model.head)

        ev_x, ev_y = _gather_eval(ti)
        if task0_eval is None:
            task0_eval = (ev_x, ev_y)
        new_acc, feats, logit_norm = _eval_task(model, ev_x, ev_y, device)
        old_acc, _, _ = _eval_task(model, task0_eval[0], task0_eval[1], device)

        if track == "a2_dual":
            seen_evals.append((ev_x, ev_y))
            seen_accs = [_eval_task(model, sx, sy, device)[0] for sx, sy in seen_evals]
            mean_seen_acc = float(np.mean(seen_accs))
        else:
            mean_seen_acc = new_acc

        # Unit-level switch-off & return rates (cf. arXiv:2612.17786)
        unit_mean = feats.mean(dim=0)
        cur_silent = unit_mean <= 1e-6
        dormant_frac = float(cur_silent.float().mean().item())
        if prev_silent is None:
            switch_off_rate = 0.0
            return_rate = 0.0
        else:
            was_active = ~prev_silent
            switch_off_rate = (
                float((was_active & cur_silent).sum().item() / max(1, int(was_active.sum().item())))
                if bool(was_active.any())
                else 0.0
            )
            return_rate = (
                float((prev_silent & (~cur_silent)).sum().item() / max(1, int(prev_silent.sum().item())))
                if bool(prev_silent.any())
                else 0.0
            )
        prev_silent = cur_silent

        # Head row geometry
        row_norms = model.head.weight.detach().float().cpu().norm(dim=1)
        head_norm_active = float(row_norms[active_mask_cpu].mean().item())
        absent_mask_cpu = ~active_mask_cpu
        head_norm_absent = float(row_norms[absent_mask_cpu].mean().item()) if bool(absent_mask_cpu.any()) else math.nan
        eff_rank = _effective_rank(feats)

        recent_accs.append(new_acc)
        if (
            collapse_task < 0
            and len(recent_accs) >= collapse_win
            and float(np.mean(recent_accs[-collapse_win:])) <= collapse_thresh
        ):
            collapse_task = ti

        tel: dict[str, float] = getattr(opt, "telemetry", {})
        rows.append(
            {
                "track": track,
                "arm": arm,
                "seed": int(seed),
                "task_idx": int(ti),
                "global_step": int(global_step),
                "num_classes": int(num_classes),
                "new_task_acc": float(new_acc),
                "old_task_acc": float(old_acc),
                "mean_seen_acc": float(mean_seen_acc),
                "train_loss": float(last_loss),
                "collapse_flag": bool(collapse_task >= 0),
                "collapse_task": int(collapse_task),
                "dormant_frac": dormant_frac,
                "switch_off_rate": switch_off_rate,
                "return_rate": return_rate,
                "head_norm_active": head_norm_active,
                "head_norm_absent": head_norm_absent,
                "logit_norm": logit_norm,
                "effective_rank": eff_rank,
                "last_s_ref": float(tel.get("last_s_ref", math.nan)),
                "absent_step_ratio": float(tel.get("absent_step_ratio", math.nan)),
                "fp_row_step_ratio": float(tel.get("fp_row_step_ratio", math.nan)),
            }
        )

        # Atomic checkpoint every 10 tasks (or on final task)
        if (ti + 1) % 10 == 0 or (ti + 1) == num_tasks:
            _atomic_save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "rows": rows,
                    "next_task": ti + 1,
                    "global_step": global_step,
                    "prev_silent": prev_silent,
                    "collapse_task": collapse_task,
                    "recent_accs": recent_accs[-collapse_win:],
                    "np_rng_state": np_rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(),
                },
                ckpt_path,
            )

    _atomic_parquet(rows, shard_path)
    return shard_path


def consolidate_track_a(out_dir: Path) -> None:
    """Merge per-run Parquet shards into track-level Parquet files."""
    for track in ("a1_lop", "a2_dual"):
        shards = sorted(out_dir.glob(f"{track}__*__s*.parquet"))
        if not shards:
            continue
        tables = [pq.read_table(s) for s in shards]
        dest = out_dir / f"{track}.parquet"
        tmp = dest.with_suffix(".parquet.tmp")
        pq.write_table(pa.concat_tables(tables), tmp)
        os.replace(tmp, dest)
        print(f"Consolidated {len(shards)} shards -> {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track A LoP & dual retention experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/kill_test.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/track_a"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/track_a"))
    parser.add_argument("--tracks", type=str, default="a1,a2")
    parser.add_argument("--arms", type=str, default="")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    raw_cfg = json.loads(args.config.read_text())["track_a"]
    cfg: dict[str, Any] = {
        "a1_lop": dict(raw_cfg["a1_lop"]),
        "a2_dual": dict(raw_cfg["a2_dual"]),
    }

    if args.smoke:
        cfg["a1_lop"].update({"num_tasks": 6, "steps_per_task": 8, "batch_size": 32, "hidden_dim": 48, "num_classes": 30})
        cfg["a2_dual"].update({"num_tasks": 4, "steps_per_task": 8, "batch_size": 32, "hidden_dim": 48, "total_classes": 20, "classes_per_task": 5})
        seeds = [0]
        synthetic = True
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [int(s) for s in raw_cfg["seeds"]]
        synthetic = bool(args.synthetic)

    arms = (
        [a.strip() for a in args.arms.split(",") if a.strip()]
        if args.arms
        else [str(a) for a in raw_cfg.get("arms", DEFAULT_ARMS)]
    )
    track_keys = [t.strip() for t in args.tracks.split(",") if t.strip()]
    tracks = []
    for tk in track_keys:
        if tk in {"a1", "a1_lop"}:
            tracks.append("a1_lop")
        elif tk in {"a2", "a2_dual"}:
            tracks.append("a2_dual")
        else:
            raise ValueError(f"Unknown track {tk!r}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    for track in tracks:
        for arm in arms:
            for seed in seeds:
                run_single_track_a(
                    track,
                    arm,
                    seed,
                    cfg,
                    out_dir=args.out_dir,
                    ckpt_dir=args.ckpt_dir,
                    synthetic=synthetic,
                    resume=args.resume,
                    device=device,
                )

    consolidate_track_a(args.out_dir)
    print(f"Track A finished in {time.perf_counter() - t0:.1f}s (device={device})")


if __name__ == "__main__":
    main()
