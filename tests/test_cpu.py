"""Fast CPU test suite for readout-adam (optimizers, baselines, resume, smoke, plots, notebook)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from readout_adam.analyze import analyze_all
from readout_adam.baselines import (
    SingularClip,
    make_active_gate_adamw,
    make_active_gate_sgd,
    make_adamw,
    make_auto_eps_adamw,
    make_auto_snr_sgd,
    make_output_scoped_eps_adamw,
    make_sgd_m,
    reset_readout_head,
)
from readout_adam.optimizer import ActiveGateAdamW, ActiveGateSGD

REPO_ROOT = Path(__file__).resolve().parents[1]


class _TinyNet(nn.Module):
    def __init__(self, in_dim: int = 8, hid_dim: int = 12, num_classes: int = 6) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU())
        self.head = nn.Linear(hid_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def test_auto_eps_adamw_c0_exact_parity_with_torch_adamw() -> None:
    torch.manual_seed(0)
    m_ref = _TinyNet()
    m_tst = _TinyNet()
    m_tst.load_state_dict(m_ref.state_dict())

    opt_ref = make_adamw(m_ref, m_ref.head, lr=1e-3, weight_decay=0.01, eps=1e-8)
    opt_tst = make_auto_eps_adamw(m_tst, m_tst.head, lr=1e-3, weight_decay=0.01, eps=1e-8, c=0.0)

    x = torch.randn(16, 8)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    for _ in range(5):
        loss_r = nn.functional.cross_entropy(m_ref(x), y)
        opt_ref.zero_grad()
        loss_r.backward()
        opt_ref.step()

        loss_t = nn.functional.cross_entropy(m_tst(x), y)
        opt_tst.zero_grad()
        loss_t.backward()
        opt_tst.step(active_rows=y)

    for pr, pt in zip(m_ref.parameters(), m_tst.parameters(), strict=True):
        assert torch.allclose(pr, pt, atol=1e-6, rtol=1e-5)


def test_auto_eps_damps_tiny_absent_leak_preserves_confident_fp() -> None:
    # Synthesize readout weight gradient:
    # rows 0,1 active (~1.0), row 2 absent confident FP (~0.9), row 3 absent background leak (~1e-5)
    from readout_adam.optimizer import AutoEpsAdamW

    def _run(selective: bool) -> tuple[torch.Tensor, dict[str, float], float, torch.Tensor]:
        w = nn.Parameter(torch.zeros(4, 16))
        opt = AutoEpsAdamW(
            [{"params": [w], "lr": 1e-2, "weight_decay": 0.0, "eps": 1e-8, "is_readout": True}],
            lr=1e-2,
            weight_decay=0.0,
            eps=1e-8,
            c=1.0,
            selective=selective,
        )
        for _ in range(20):
            g = torch.zeros_like(w)
            g[0] = 1.0
            g[1] = -1.0
            g[2] = 0.9  # confident false-positive absent row
            g[3] = 1e-5  # tiny silent background leak
            w.grad = g
            opt.step(active_rows=torch.tensor([0, 1]))
        tel = dict(opt.telemetry)
        v3 = opt.state[w]["exp_avg_sq"][3].mean().sqrt()
        leak_ratio = float((v3 / (v3 + 1e-8 + tel["last_s_ref"])).item())
        return w.detach().clone(), tel, leak_ratio, opt.state[w]["exp_avg_sq"].detach().clone()

    # Reference standard AdamW on the exact same gradients
    w_ref = nn.Parameter(torch.zeros(4, 16))
    opt_ref = torch.optim.AdamW([w_ref], lr=1e-2, weight_decay=0.0, eps=1e-8)
    for _ in range(20):
        g = torch.zeros_like(w_ref)
        g[0] = 1.0
        g[1] = -1.0
        g[2] = 0.9
        g[3] = 1e-5
        w_ref.grad = g
        opt_ref.step()

    w_sel, tel_sel, leak_sel, _ = _run(selective=True)
    # Exact 1.000x standard AdamW parity on active rows (0, 1)
    assert torch.allclose(w_sel[:2], w_ref.detach()[:2], atol=1e-6, rtol=1e-5)
    assert tel_sel["last_s_ref"] > 0.5
    assert tel_sel["active_step_ratio"] > 0.9999
    assert abs(tel_sel["fp_row_step_ratio"] - (0.9 / 1.9)) < 1e-3
    assert leak_sel < 1e-3
    assert tel_sel["fp_row_step_ratio"] / leak_sel > 1000.0

    # selective=False ablation damps active rows uniformly (~0.5x-0.67x)
    w_uni, tel_uni, leak_uni, _ = _run(selective=False)
    assert tel_uni["active_step_ratio"] < 0.75
    assert w_uni[0].abs().mean().item() < 0.85 * w_ref.detach()[0].abs().mean().item()
    assert leak_uni < 1e-3

    # Empty active_rows safely falls back to standard eps (zero NaN/inf)
    w_e = nn.Parameter(torch.zeros(4, 8))
    opt_e = AutoEpsAdamW(
        [{"params": [w_e], "lr": 1e-2, "weight_decay": 0.0, "eps": 1e-8, "is_readout": True}],
        c=1.0,
        selective=True,
    )
    w_e.grad = torch.ones_like(w_e) * 0.1
    opt_e.step(active_rows=torch.tensor([], dtype=torch.long))
    assert torch.all(torch.isfinite(w_e))
    w_e_ref = nn.Parameter(torch.zeros(4, 8))
    opt_e_ref = torch.optim.AdamW([w_e_ref], lr=1e-2, weight_decay=0.0, eps=1e-8)
    w_e_ref.grad = torch.ones_like(w_e_ref) * 0.1
    opt_e_ref.step()
    assert torch.allclose(w_e.detach(), w_e_ref.detach(), atol=1e-6)


def test_active_gate_adamw_exact_freeze_empty_mask_and_tied_guard() -> None:
    m = _TinyNet(num_classes=5)
    opt = make_active_gate_adamw(m, m.head, lr=1e-2, weight_decay=0.1, absent_wd=False)
    w0 = m.head.weight.detach().clone()
    b0 = m.head.bias.detach().clone()

    x = torch.randn(8, 8)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    for _ in range(3):
        loss = nn.functional.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step(active_rows=y)

    # Absent rows 2, 3, 4 must remain bit-for-bit frozen (w, b, m, v)
    assert torch.equal(m.head.weight[2:], w0[2:])
    assert torch.equal(m.head.bias[2:], b0[2:])
    assert torch.all(opt.state[m.head.weight]["exp_avg"][2:] == 0.0)
    assert torch.all(opt.state[m.head.weight]["exp_avg_sq"][2:] == 0.0)
    assert not torch.equal(m.head.weight[:2], w0[:2])

    # Empty active_rows (e.g. all ignore_index=-100) must leave head unchanged
    w_before = m.head.weight.detach().clone()
    loss = nn.functional.cross_entropy(m(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step(active_rows=torch.full((8,), -100, dtype=torch.long))
    assert torch.equal(m.head.weight, w_before)
    assert opt.telemetry["active_frac"] == 0.0

    # Tied-embedding safety guard must refuse by default
    with pytest.raises(ValueError, match="tied embeddings"):
        ActiveGateAdamW(m.parameters(), tied_embeddings=True)
    with pytest.raises(ValueError, match="tied embeddings"):
        ActiveGateSGD(m.parameters(), tied_embeddings=True)


def test_auto_snr_sgd_parity_and_damping() -> None:
    torch.manual_seed(1)
    m_ref = _TinyNet()
    m_tst = _TinyNet()
    m_tst.load_state_dict(m_ref.state_dict())

    opt_ref = make_sgd_m(m_ref, m_ref.head, lr=1e-2, momentum=0.9, weight_decay=0.0)
    opt_tst = make_auto_snr_sgd(
        m_tst, m_tst.head, lr=1e-2, momentum=0.9, weight_decay=0.0, c=0.0
    )
    x = torch.randn(10, 8)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    for _ in range(4):
        nn.functional.cross_entropy(m_ref(x), y).backward()
        opt_ref.step()
        opt_ref.zero_grad()
        nn.functional.cross_entropy(m_tst(x), y).backward()
        opt_tst.step(active_rows=y)
        opt_tst.zero_grad()
    for pr, pt in zip(m_ref.parameters(), m_tst.parameters(), strict=True):
        assert torch.allclose(pr, pt, atol=1e-6)

    # Raw-grad-before-WD check: active row matches exact SGD+m; absent tiny leak still gets full WD
    w_snr = nn.Parameter(torch.full((3, 3), 2.0))
    w_ref = nn.Parameter(torch.full((3, 3), 2.0))
    net_s = nn.Module()
    net_s.head = nn.ParameterList([w_snr])
    net_r = nn.Module()
    net_r.head = nn.ParameterList([w_ref])
    opt_d = make_auto_snr_sgd(net_s, [w_snr], lr=0.1, momentum=0.0, weight_decay=0.5, c=1.0)
    opt_r = make_sgd_m(net_r, [w_ref], lr=0.1, momentum=0.0, weight_decay=0.5)
    g = torch.zeros_like(w_snr)
    g[0] = 1.0  # active row, ||g_0|| = sqrt(3)
    g[1] = 1.0  # large absent FP row
    g[2] = 1e-4  # tiny absent leak row
    w_snr.grad = g.clone()
    w_ref.grad = g.clone()
    opt_d.step(active_rows=torch.tensor([0]))
    opt_r.step()
    # Active row exact parity with standard SGD+m (even with WD > 0)
    assert torch.allclose(w_snr[0], w_ref[0], atol=1e-6)
    # Absent tiny leak raw grad is damped, while WD term (-lr * wd * p = -0.1 * 0.5 * 2.0 = -0.1) is un-distorted -> 1.9
    assert torch.allclose(w_snr[2], torch.full((3,), 1.9), atol=1e-5)

    # ActiveGateSGD freezes absent rows exactly
    m_ag = _TinyNet(num_classes=4)
    opt_ag = make_active_gate_sgd(m_ag, m_ag.head, lr=0.05, momentum=0.9, weight_decay=0.1)
    w_init = m_ag.head.weight.detach().clone()
    nn.functional.cross_entropy(m_ag(torch.randn(6, 8)), torch.tensor([0, 1, 0, 1, 0, 1])).backward()
    opt_ag.step(active_rows=torch.tensor([0, 1]))
    assert torch.equal(m_ag.head.weight[2:], w_init[2:])


def test_output_scoped_eps_and_singular_clip_and_head_reset() -> None:
    m = _TinyNet()
    opt = make_output_scoped_eps_adamw(m, m.head, lr=1e-3, eps_body=1e-8, eps_head=1e-4)
    eps_vals = {bool(g["is_readout"]): g["eps"] for g in opt.param_groups}
    assert eps_vals[False] == 1e-8
    assert eps_vals[True] == 1e-4

    # Inflate body and head singular values deliberately
    with torch.no_grad():
        m.body[0].weight.mul_(10.0)
        m.head.weight.mul_(10.0)
    head_sv_before = torch.linalg.svdvals(m.head.weight.detach())

    clip = SingularClip(c=2.0, period_k=1, include_head=False)
    n_clipped = clip.apply(m, m.head)
    assert n_clipped == 1
    body_sv = torch.linalg.svdvals(m.body[0].weight.detach())
    assert float(body_sv.max()) <= 2.0 + 1e-5
    assert float(body_sv.min()) >= 0.5 - 1e-5
    # Head must remain untouched when include_head=False
    assert torch.allclose(torch.linalg.svdvals(m.head.weight.detach()), head_sv_before, atol=1e-5)

    # HeadReset clears optimizer state on readout head
    opt.zero_grad()
    nn.functional.cross_entropy(m(torch.randn(4, 8)), torch.tensor([0, 1, 2, 3])).backward()
    opt.step()
    assert len(opt.state[m.head.weight]) > 0
    reset_readout_head(m.head, optimizer=opt)
    assert len(opt.state[m.head.weight]) == 0
    assert torch.all(m.head.bias == 0.0)


def test_bfloat16_ignore_index_and_checkpoint_resume_sanity() -> None:
    torch.manual_seed(42)
    m = _TinyNet().to(torch.bfloat16)
    opt = make_auto_eps_adamw(m, m.head, lr=1e-3, c=1.0)
    x = torch.randn(6, 8, dtype=torch.bfloat16)
    y = torch.tensor([0, -100, 2, -100, 0, 2])
    loss = nn.functional.cross_entropy(m(x).float(), y, ignore_index=-100)
    loss.backward()
    opt.step(active_rows=y)
    for p in m.parameters():
        assert torch.all(torch.isfinite(p))

    # Optimizer state_dict save/load determinism (deepcopy avoids shared live tensor refs)
    import copy

    sd_m = {k: v.clone() for k, v in m.state_dict().items()}
    sd_o = copy.deepcopy(opt.state_dict())
    loss2 = nn.functional.cross_entropy(m(x).float(), y, ignore_index=-100)
    opt.zero_grad()
    loss2.backward()
    opt.step(active_rows=y)
    after_1 = m.head.weight.detach().clone()

    m.load_state_dict(sd_m)
    opt.load_state_dict(sd_o)
    loss3 = nn.functional.cross_entropy(m(x).float(), y, ignore_index=-100)
    opt.zero_grad()
    loss3.backward()
    opt.step(active_rows=y)
    assert torch.equal(m.head.weight, after_1)


def test_end_to_end_smoke_runners_resume_and_analyze(tmp_path: Path) -> None:
    res_a = tmp_path / "results" / "track_a"
    ckpt_a = tmp_path / "ckpt" / "track_a"
    res_b = tmp_path / "results" / "track_b"
    ckpt_b = tmp_path / "ckpt" / "track_b"
    fig_dir = tmp_path / "figures"

    # Track A smoke + resume idempotence
    for _ in range(2):
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "readout_adam.exp_lop",
                "--smoke",
                "--synthetic",
                "--resume",
                "--out-dir",
                str(res_a),
                "--ckpt-dir",
                str(ckpt_a),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert r.returncode == 0
    assert (res_a / "a1_lop.parquet").exists()
    assert (res_a / "a2_dual.parquet").exists()

    # Track B smoke + resume idempotence (zero network download)
    for _ in range(2):
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "readout_adam.exp_llm",
                "--smoke",
                "--resume",
                "--out-dir",
                str(res_b),
                "--ckpt-dir",
                str(ckpt_b),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert r.returncode == 0
    assert (res_b / "precheck.parquet").exists()
    assert (res_b / "llm_runs.parquet").exists()

    # Analyze & render all 4 smoke figure pairs
    outputs = analyze_all(tmp_path / "results", fig_dir, REPO_ROOT / "configs" / "kill_test.json")
    assert len(outputs) >= 8
    for p in outputs:
        assert p.exists() and p.stat().st_size > 1000


def test_colab_notebook_is_valid_nbformat4() -> None:
    nb_path = REPO_ROOT / "notebooks" / "kill_test_colab.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert isinstance(data["cells"], list) and len(data["cells"]) >= 5
    code_cells = [c for c in data["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3
    for cell in code_cells:
        src = "".join(cell["source"])
        assert len(src.strip()) > 0


def test_analyze_avoids_double_reading_shards_and_consolidated(tmp_path: Path) -> None:
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    from readout_adam.analyze import _register_parquet_dir

    tdir = tmp_path / "track_a"
    tdir.mkdir()
    tbl = pa.table({"arm": ["auto_eps", "auto_eps"], "seed": [0, 0], "task_idx": [0, 1], "new_task_acc": [0.8, 0.7]})
    pq.write_table(tbl, tdir / "a1_lop__auto_eps__s0.parquet")
    pq.write_table(tbl, tdir / "a1_lop.parquet")

    con = duckdb.connect(":memory:")
    try:
        assert _register_parquet_dir(con, "track_a", tdir)
        assert con.execute("SELECT COUNT(*) FROM track_a").fetchone()[0] == 2
        # Fallback to consolidated-only directory when shards are absent
        (tdir / "a1_lop__auto_eps__s0.parquet").unlink()
        assert _register_parquet_dir(con, "track_a_cons", tdir)
        assert con.execute("SELECT COUNT(*) FROM track_a_cons").fetchone()[0] == 2
    finally:
        con.close()


def test_fp32_master_updates_at_3e5_where_pure_bf16_stalls() -> None:
    from readout_adam.optimizer import AutoEpsAdamW

    w_fp32 = nn.Parameter(torch.full((4, 8), 0.05, dtype=torch.float32))
    w_bf16 = nn.Parameter(torch.full((4, 8), 0.05, dtype=torch.bfloat16))
    w0_fp32 = w_fp32.detach().clone()
    w0_bf16 = w_bf16.detach().clone()

    opt_fp32 = AutoEpsAdamW(
        [{"params": [w_fp32], "lr": 3e-5, "weight_decay": 0.1, "eps": 1e-8, "is_readout": True}],
        c=1.0,
    )
    opt_bf16 = AutoEpsAdamW(
        [{"params": [w_bf16], "lr": 3e-5, "weight_decay": 0.1, "eps": 1e-8, "is_readout": True}],
        c=1.0,
    )
    for _ in range(5):
        w_fp32.grad = torch.ones_like(w_fp32) * 0.5
        w_bf16.grad = torch.ones_like(w_bf16) * 0.5
        opt_fp32.step(active_rows=torch.tensor([0, 1]))
        opt_bf16.step(active_rows=torch.tensor([0, 1]))

    assert float((w_fp32.detach() - w0_fp32).abs().max().item()) > 1e-4
    # Pure bf16 master weights silently swallow lr=3e-5 steps at |w|=0.05
    assert torch.equal(w_bf16.detach(), w0_bf16)


def test_config_arms_match_exp_lop_and_smoke_schemas_include_new_fields(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    from readout_adam.exp_lop import DEFAULT_ARMS

    cfg = json.loads((REPO_ROOT / "configs" / "kill_test.json").read_text(encoding="utf-8"))
    assert cfg["track_a"]["arms"] == DEFAULT_ARMS
    assert "auto_snr_sgd" in cfg["track_a"]["arms"]

    res_a = tmp_path / "ra"
    res_b = tmp_path / "rb"
    subprocess.run(
        [sys.executable, "-m", "readout_adam.exp_lop", "--smoke", "--synthetic", "--arms", "auto_eps", "--tracks", "a1", "--out-dir", str(res_a), "--ckpt-dir", str(tmp_path / "ca")],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [sys.executable, "-m", "readout_adam.exp_llm", "--smoke", "--skip-precheck", "--arms", "auto_eps", "--lrs", "3e-5", "--out-dir", str(res_b), "--ckpt-dir", str(tmp_path / "cb")],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
    )
    assert "num_classes" in pq.read_table(res_a / "a1_lop.parquet").column_names
    b_cols = pq.read_table(res_b / "llm_runs.parquet").column_names
    assert "target_eval_loss" in b_cols
    assert "target_gain" in b_cols

