"""Track B: Pythia-160M continual adaptation & 3e-4 body-vs-head pre-check.

Compares:
  - Pre-check (--precheck-only or default before main): adamw_1e8, body_frozen, head_frozen
    at lr=3e-4 to distinguish body collapse from readout-row collapse (arXiv:2610.09835 §4.1 iv).
  - Main Track B: adamw_1e8, adamw_eps1e4, active_gate, auto_eps across
    domains={korean, code} and lrs={3e-5, 3e-4}.

Includes a zero-network, tiny untied Transformer LM --smoke mode (<5s on CPU) so
all training, drift telemetry, checkpointing, resume, and Parquet export paths are tested locally.
"""

from __future__ import annotations

import argparse
import contextlib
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
    make_active_gate_adamw,
    make_adamw,
    make_auto_eps_adamw,
    make_output_scoped_eps_adamw,
)

TRACK_B_SCHEMA = pa.schema(
    [
        ("phase", pa.string()),
        ("arm", pa.string()),
        ("domain", pa.string()),
        ("lr", pa.float64()),
        ("seed", pa.int64()),
        ("step", pa.int64()),
        ("tokens_seen", pa.int64()),
        ("target_loss", pa.float64()),
        ("target_eval_loss", pa.float64()),
        ("target_gain", pa.float64()),
        ("target_ppl", pa.float64()),
        ("forgetting_loss", pa.float64()),
        ("forgetting_delta", pa.float64()),
        ("absent_vocab_drift", pa.float64()),
        ("active_vocab_drift", pa.float64()),
        ("body_grad_norm", pa.float64()),
        ("head_grad_norm", pa.float64()),
        ("head_row_norm_mean", pa.float64()),
        ("last_s_ref", pa.float64()),
        ("absent_step_ratio", pa.float64()),
        ("fp_row_step_ratio", pa.float64()),
    ]
)


class TinyUntiedLM(nn.Module):
    """Minimal untied causal LM for CPU --smoke testing with zero external downloads."""

    def __init__(self, vocab_size: int = 512, d_model: int = 64, n_heads: int = 4, seq_len: int = 64) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_in = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, batch_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.ln_f = nn.LayerNorm(d_model)
        self.embed_out = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, s = input_ids.shape
        pos = torch.arange(s, device=input_ids.device).unsqueeze(0)
        h = self.embed_in(input_ids) + self.pos_emb(pos)
        causal = torch.triu(torch.ones(s, s, device=input_ids.device, dtype=torch.bool), diagonal=1)
        h = self.blocks(h, mask=causal)
        return self.embed_out(self.ln_f(h))


def _atomic_save(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    table = pa.Table.from_pylist(rows, schema=TRACK_B_SCHEMA)
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def _get_readout_module(model: nn.Module) -> nn.Module:
    """Return the untied output projection module for Pythia/GPTNeoX or TinyUntiedLM."""
    if hasattr(model, "embed_out"):
        return model.embed_out  # type: ignore[return-value]
    if hasattr(model, "lm_head"):
        return model.lm_head  # type: ignore[return-value]
    raise AttributeError("Model must expose 'embed_out' or 'lm_head'.")


def _extract_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids)
    return out.logits if hasattr(out, "logits") else out


def _make_synthetic_batches(
    num_batches: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    token_range: tuple[int, int],
    seed: int,
) -> list[torch.Tensor]:
    """Generate deterministic token batches restricted to a sub-vocabulary to mirror rare/absent rows."""
    rng = torch.Generator().manual_seed(seed)
    lo, hi = token_range
    return [
        torch.randint(lo, hi, (batch_size, seq_len), generator=rng, dtype=torch.long)
        for _ in range(num_batches)
    ]


def _use_bf16_autocast(device: torch.device) -> bool:
    return device.type == "cuda" and bool(torch.cuda.is_bf16_supported())


def _load_real_model_and_streams(
    model_id: str,
    model_revision: str,
    domain: str,
    seq_len: int,
    batch_size: int,
    total_tokens: int,
    seed: int,
    device: torch.device,
    *,
    n_target_eval_batches: int = 4,
) -> tuple[nn.Module, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Load Pythia-160M (fp32 master weights for bf16 autocast) and streaming HF token chunks."""
    from datasets import load_dataset  # type: ignore[import-untyped]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    tok = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Keep fp32 master weights & optimizer states so lr=3e-5 and WD never underflow in bf16.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=model_revision, dtype=torch.float32
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=model_revision, torch_dtype=torch.float32
        ).to(device)
    if getattr(model.config, "tie_word_embeddings", False):
        raise ValueError("Track B expects untied output embeddings (e.g. EleutherAI/pythia-160m).")

    def _chunk_stream(ds_name: str, ds_cfg: str | None, text_col: str, n_tokens: int) -> list[torch.Tensor]:
        ds = load_dataset(ds_name, ds_cfg, split="train", streaming=True)
        buf: list[int] = []
        chunk = batch_size * seq_len
        out: list[torch.Tensor] = []
        for row in ds:
            text = row.get(text_col, "")
            if not text:
                continue
            buf.extend(tok.encode(text, add_special_tokens=False))
            while len(buf) >= chunk and len(out) * chunk < n_tokens:
                arr = torch.tensor(buf[:chunk], dtype=torch.long).reshape(batch_size, seq_len)
                out.append(arr)
                buf = buf[chunk:]
            if len(out) * chunk >= n_tokens:
                break
        if not out:
            raise RuntimeError(f"Empty stream from {ds_name}/{ds_cfg}")
        return out

    extra_tokens = n_target_eval_batches * batch_size * seq_len
    if domain == "korean":
        raw_train = _chunk_stream("wikimedia/wikipedia", "20231101.ko", "text", total_tokens + extra_tokens)
    elif domain == "code":
        raw_train = _chunk_stream("codeparrot/codeparrot-clean", None, "content", total_tokens + extra_tokens)
    else:
        raise ValueError(f"Unknown domain {domain!r}; expected 'korean' or 'code'.")

    if len(raw_train) <= n_target_eval_batches:
        raise RuntimeError(
            f"Stream for domain={domain!r} yielded only {len(raw_train)} batches; need > {n_target_eval_batches}."
        )
    target_eval_batches = raw_train[:n_target_eval_batches]
    train_batches = raw_train[n_target_eval_batches:]

    forget_tokens = max(8 * batch_size * seq_len, 16384)
    try:
        forget_batches = _chunk_stream("Salesforce/wikitext", "wikitext-2-raw-v1", "text", forget_tokens)
    except Exception:
        forget_batches = _chunk_stream("wikitext", "wikitext-2-raw-v1", "text", forget_tokens)

    all_toks = torch.cat([b.reshape(-1) for b in train_batches])
    seen_mask = torch.zeros(model.config.vocab_size, dtype=torch.bool)
    seen_mask[all_toks] = True
    return model, train_batches, target_eval_batches, forget_batches[:8], seen_mask


@torch.no_grad()
def _eval_lm_loss(model: nn.Module, batches: list[torch.Tensor], device: torch.device) -> float:
    model.eval()
    use_amp = _use_bf16_autocast(device)
    losses = []
    for bx in batches:
        bx = bx.to(device)
        with (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else contextlib.nullcontext()
        ):
            logits = _extract_logits(model, bx)
        shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        shift_labels = bx[:, 1:].reshape(-1)
        losses.append(float(F.cross_entropy(shift_logits.float(), shift_labels).item()))
    model.train()
    return float(np.mean(losses)) if losses else math.nan


def _configure_arm(
    arm: str,
    model: nn.Module,
    readout: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    auto_eps_c: float,
) -> torch.optim.Optimizer:
    head_ptrs = {p.data_ptr() for p in readout.parameters()}
    if arm == "body_frozen":
        for p in model.parameters():
            p.requires_grad_(p.data_ptr() in head_ptrs)
        return make_adamw(model, readout, lr=lr, weight_decay=weight_decay, eps=1e-8)
    if arm == "head_frozen":
        for p in model.parameters():
            p.requires_grad_(p.data_ptr() not in head_ptrs)
        return make_adamw(model, None, lr=lr, weight_decay=weight_decay, eps=1e-8)
    for p in model.parameters():
        p.requires_grad_(True)
    if arm == "adamw_1e8":
        return make_adamw(model, readout, lr=lr, weight_decay=weight_decay, eps=1e-8)
    if arm == "adamw_eps1e4":
        return make_output_scoped_eps_adamw(
            model, readout, lr=lr, weight_decay=weight_decay, eps_body=1e-8, eps_head=1e-4
        )
    if arm == "active_gate":
        return make_active_gate_adamw(
            model, readout, lr=lr, weight_decay=weight_decay, absent_wd=False, tied_embeddings=False
        )
    if arm == "auto_eps":
        return make_auto_eps_adamw(
            model, readout, lr=lr, weight_decay=weight_decay, c=auto_eps_c
        )
    raise ValueError(f"Unknown Track B arm {arm!r}")


def run_single_track_b(
    phase: str,
    arm: str,
    domain: str,
    lr: float,
    seed: int,
    cfg: dict[str, Any],
    *,
    out_dir: Path,
    ckpt_dir: Path,
    resume: bool,
    smoke: bool,
    device: torch.device,
) -> Path:
    lr_tag = f"{lr:.0e}".replace("-", "m").replace("+", "p")
    shard_path = out_dir / f"{phase}__{domain}__{lr_tag}__{arm}__s{seed}.parquet"
    ckpt_path = ckpt_dir / f"{phase}__{domain}__{lr_tag}__{arm}__s{seed}.pt"
    if resume and shard_path.exists():
        print(f"[skip] {shard_path.name} already complete.")
        return shard_path

    torch.manual_seed(seed)
    seq_len = int(cfg["seq_len"])
    micro_bs = int(cfg["micro_batch_size"])
    grad_accum = int(cfg["grad_accum_steps"])
    total_tokens = int(cfg["precheck_tokens"] if phase == "precheck" else cfg["total_tokens"])
    eval_every = int(cfg["eval_every_steps"])
    ckpt_every = int(cfg["checkpoint_every_steps"])
    wd = float(cfg["weight_decay"])
    auto_c = float(cfg["auto_eps_c"])

    if smoke:
        vocab_size = 512
        seq_len = 32
        micro_bs = 4
        grad_accum = 2
        n_steps = 6
        eval_every = 2
        ckpt_every = 3
        model: nn.Module = TinyUntiedLM(vocab_size=vocab_size, d_model=48, n_heads=4, seq_len=seq_len).to(device)
        tok_range = (0, 96) if domain == "korean" else (64, 256)
        train_batches = _make_synthetic_batches(n_steps * grad_accum, micro_bs, seq_len, vocab_size, tok_range, seed + 11)
        target_eval_batches = _make_synthetic_batches(2, micro_bs, seq_len, vocab_size, tok_range, seed + 55)
        forget_batches = _make_synthetic_batches(4, micro_bs, seq_len, vocab_size, (300, 480), seed + 99)
        seen_mask = torch.zeros(vocab_size, dtype=torch.bool)
        seen_mask[tok_range[0] : tok_range[1]] = True
    else:
        model, train_batches, target_eval_batches, forget_batches, seen_mask = _load_real_model_and_streams(
            str(cfg["model_id"]),
            str(cfg["model_revision"]),
            domain=domain,
            seq_len=seq_len,
            batch_size=micro_bs,
            total_tokens=total_tokens,
            seed=seed,
            device=device,
        )
        n_steps = max(1, len(train_batches) // grad_accum)

    use_amp = _use_bf16_autocast(device)
    readout = _get_readout_module(model)
    w_init = readout.weight.detach().float().cpu().clone()
    seen_mask_cpu = seen_mask.cpu()
    absent_mask_cpu = ~seen_mask_cpu
    base_forget_loss = _eval_lm_loss(model, forget_batches, device)
    base_target_loss = _eval_lm_loss(model, target_eval_batches, device)
    opt = _configure_arm(arm, model, readout, lr=lr, weight_decay=wd, auto_eps_c=auto_c)

    rows: list[dict[str, Any]] = []
    start_step = 0
    tokens_seen = 0

    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        w_init = ck["w_init"]
        base_forget_loss = float(ck["base_forget_loss"])
        base_target_loss = float(ck.get("base_target_loss", base_target_loss))
        rows = list(ck["rows"])
        start_step = int(ck["next_step"])
        tokens_seen = int(ck["tokens_seen"])
        print(f"[resume] {ckpt_path.name} from step {start_step}/{n_steps}")

    model.train()
    for step in range(start_step, n_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        active_tokens: list[torch.Tensor] = []

        for ai in range(grad_accum):
            bx = train_batches[step * grad_accum + ai].to(device)
            active_tokens.append(bx[:, 1:].reshape(-1))
            with (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_amp
                else contextlib.nullcontext()
            ):
                logits = _extract_logits(model, bx)
            shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            shift_labels = bx[:, 1:].reshape(-1)
            loss = F.cross_entropy(shift_logits.float(), shift_labels) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())
            tokens_seen += int(shift_labels.numel())

        head_ptrs = {p.data_ptr() for p in readout.parameters()}
        body_sq = 0.0
        head_sq = 0.0
        for p in model.parameters():
            if p.grad is None:
                continue
            gn2 = float(p.grad.detach().float().pow(2).sum().item())
            if p.data_ptr() in head_ptrs:
                head_sq += gn2
            else:
                body_sq += gn2

        active_ids = torch.cat(active_tokens).unique()
        if hasattr(opt, "set_active_rows"):
            opt.set_active_rows(active_ids)
        opt.step()

        is_eval = ((step + 1) % eval_every == 0) or ((step + 1) == n_steps) or (step == 0)
        if is_eval:
            f_loss = _eval_lm_loss(model, forget_batches, device)
            t_eval_loss = _eval_lm_loss(model, target_eval_batches, device)
            w_cur = readout.weight.detach().float().cpu()
            drift = (w_cur - w_init).norm(dim=1)
            abs_drift = float(drift[absent_mask_cpu].mean().item()) if bool(absent_mask_cpu.any()) else math.nan
            act_drift = float(drift[seen_mask_cpu].mean().item()) if bool(seen_mask_cpu.any()) else math.nan
            tel: dict[str, float] = getattr(opt, "telemetry", {})
            rows.append(
                {
                    "phase": phase,
                    "arm": arm,
                    "domain": domain,
                    "lr": float(lr),
                    "seed": int(seed),
                    "step": int(step + 1),
                    "tokens_seen": int(tokens_seen),
                    "target_loss": float(step_loss),
                    "target_eval_loss": float(t_eval_loss),
                    "target_gain": float(base_target_loss - t_eval_loss),
                    "target_ppl": float(math.exp(min(20.0, t_eval_loss))),
                    "forgetting_loss": float(f_loss),
                    "forgetting_delta": float(f_loss - base_forget_loss),
                    "absent_vocab_drift": abs_drift,
                    "active_vocab_drift": act_drift,
                    "body_grad_norm": float(math.sqrt(body_sq)),
                    "head_grad_norm": float(math.sqrt(head_sq)),
                    "head_row_norm_mean": float(w_cur.norm(dim=1).mean().item()),
                    "last_s_ref": float(tel.get("last_s_ref", math.nan)),
                    "absent_step_ratio": float(tel.get("absent_step_ratio", math.nan)),
                    "fp_row_step_ratio": float(tel.get("fp_row_step_ratio", math.nan)),
                }
            )

        if (step + 1) % ckpt_every == 0 or (step + 1) == n_steps:
            _atomic_save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "w_init": w_init,
                    "base_forget_loss": base_forget_loss,
                    "base_target_loss": base_target_loss,
                    "rows": rows,
                    "next_step": step + 1,
                    "tokens_seen": tokens_seen,
                },
                ckpt_path,
            )

    _atomic_parquet(rows, shard_path)
    return shard_path


def consolidate_track_b(out_dir: Path) -> None:
    for phase, dest_name in (("precheck", "precheck.parquet"), ("main", "llm_runs.parquet")):
        shards = sorted(out_dir.glob(f"{phase}__*__s*.parquet"))
        if not shards:
            continue
        tables = [pq.read_table(s) for s in shards]
        dest = out_dir / dest_name
        tmp = dest.with_suffix(".parquet.tmp")
        pq.write_table(pa.concat_tables(tables), tmp)
        os.replace(tmp, dest)
        print(f"Consolidated {len(shards)} shards -> {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track B Pythia-160M continual adaptation.")
    parser.add_argument("--config", type=Path, default=Path("configs/kill_test.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/track_b"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/track_b"))
    parser.add_argument("--precheck-only", action="store_true")
    parser.add_argument("--skip-precheck", action="store_true")
    parser.add_argument("--arms", type=str, default="")
    parser.add_argument("--domains", type=str, default="")
    parser.add_argument("--lrs", type=str, default="")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = json.loads(args.config.read_text())["track_b"]
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    if args.smoke:
        pre_arms = list(cfg["precheck_arms"])
        main_arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(cfg["arms"])
        domains = [d.strip() for d in args.domains.split(",") if d.strip()] if args.domains else ["korean"]
        lrs = [float(x) for x in args.lrs.split(",") if x.strip()] if args.lrs else [3e-5, 3e-4]
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [0]
    else:
        pre_arms = list(cfg["precheck_arms"])
        main_arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(cfg["arms"])
        domains = [d.strip() for d in args.domains.split(",") if d.strip()] if args.domains else list(cfg["domains"])
        lrs = [float(x) for x in args.lrs.split(",") if x.strip()] if args.lrs else [float(x) for x in cfg["lrs"]]
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [int(s) for s in cfg["seeds"]]

    if not args.skip_precheck:
        for arm in pre_arms:
            for seed in seeds[:1] if args.smoke else seeds:
                run_single_track_b(
                    "precheck",
                    arm,
                    "korean",
                    3e-4,
                    seed,
                    cfg,
                    out_dir=args.out_dir,
                    ckpt_dir=args.ckpt_dir,
                    resume=args.resume,
                    smoke=args.smoke,
                    device=device,
                )

    if not args.precheck_only:
        for domain in domains:
            for lr in lrs:
                for arm in main_arms:
                    for seed in seeds:
                        run_single_track_b(
                            "main",
                            arm,
                            domain,
                            lr,
                            seed,
                            cfg,
                            out_dir=args.out_dir,
                            ckpt_dir=args.ckpt_dir,
                            resume=args.resume,
                            smoke=args.smoke,
                            device=device,
                        )

    consolidate_track_b(args.out_dir)
    print(f"Track B finished in {time.perf_counter() - t0:.1f}s (device={device})")


if __name__ == "__main__":
    main()
