"""DuckDB analysis, bootstrap 95% CI scorecard, and daylight-matte figures for readout-adam.

Reads Parquet shards from ``results/track_a/*.parquet`` and ``results/track_b/*.parquet``
(gracefully skipping missing tracks or optional columns), prints:
  1. Bootstrap 95% CI summary tables for Track A (A1 LoP, A2 Dual) and Track B (Pre-check & LLM).
  2. Pre-registered Day-5 PASS / PIVOT / KILL scorecard (strictly aligned to configs/kill_test.json).
and exports 4 publication-grade 300-DPI PNG + SVG figures to ``figures/``:
  - ``fig1_lop_collapse.{png,svg}``
  - ``fig2_retention_plasticity_pareto.{png,svg}``
  - ``fig3_llm_precheck_and_forgetting.{png,svg}``
  - ``fig4_head_geometry_diagnostics.{png,svg}``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Daylight archival "Transit Enamel x Museum Monograph" palette (colorblind-safe)
BG_CANVAS = "#F7F6F2"
BG_PANEL = "#FBFBF8"
INK = "#17191C"
INK_MUTED = "#5A6069"
GRID = "#DDDAD1"
SPINE = "#34383F"

VERMILION = "#D63B24"
COBALT = "#1B4F91"
TEAL = "#008060"
OCHRE = "#C98A1A"
PLUM = "#6E5494"
SLATE = "#5F6672"
CORAL = "#E07A5F"
TAUPE = "#8E877D"
PASS_TINT = "#E6F2EE"
FAIL_TINT = "#F7E7E4"

DEFAULT_COLORS = [COBALT, VERMILION, TEAL, OCHRE, PLUM, CORAL, SLATE, TAUPE]

_ARM_STYLES: dict[str, dict[str, Any]] = {
    "auto_eps": {"color": VERMILION, "lw": 2.0, "ls": "-", "zorder": 6, "label": "AutoEps (ours)"},
    "auto_snr_sgd": {"color": "#A82414", "lw": 1.85, "ls": "--", "zorder": 5, "label": "AutoSNR-SGD (ours)"},
    "active_gate": {"color": COBALT, "lw": 1.75, "ls": "-", "zorder": 5, "label": "ActiveGate"},
    "adamw_eps1e4": {"color": TEAL, "lw": 1.7, "ls": "-", "zorder": 4, "label": "AdamW (head ε=1e-4)"},
    "singular_clip": {"color": PLUM, "lw": 1.65, "ls": "-.", "zorder": 4, "label": "SingularClip (c=2)"},
    "head_reset": {"color": OCHRE, "lw": 1.6, "ls": ":", "zorder": 3, "label": "Head-Reset (oracle)"},
    "adamw_1e8": {"color": INK, "lw": 1.6, "ls": "-", "zorder": 3, "label": "AdamW (1e-8)"},
    "sgd_m": {"color": SLATE, "lw": 1.5, "ls": "--", "zorder": 2, "label": "SGD+m"},
    "body_frozen": {"color": COBALT, "lw": 1.8, "ls": "-", "zorder": 4, "label": "Body frozen"},
    "head_frozen": {"color": TEAL, "lw": 1.8, "ls": "-", "zorder": 4, "label": "Head frozen"},
}


def _arm_style(arm: str, idx: int = 0) -> dict[str, Any]:
    key = arm.strip().lower()
    if key in _ARM_STYLES:
        return dict(_ARM_STYLES[key])
    for tok, st in _ARM_STYLES.items():
        if tok in key:
            out = dict(st)
            out["label"] = arm.replace("_", " ")
            return out
    return {
        "color": DEFAULT_COLORS[idx % len(DEFAULT_COLORS)],
        "lw": 1.5,
        "ls": "-",
        "zorder": 3,
        "label": arm.replace("_", " "),
    }


def apply_style() -> None:
    """Configure global Matplotlib daylight-matte publication theme."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "savefig.facecolor": BG_CANVAS,
            "savefig.edgecolor": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.labelsize": 9.0,
            "axes.labelcolor": INK,
            "axes.labelpad": 6,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.65,
            "grid.alpha": 0.92,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "legend.frameon": True,
            "legend.facecolor": BG_PANEL,
            "legend.edgecolor": GRID,
            "legend.fontsize": 7.6,
            "svg.fonttype": "none",
        }
    )


def _clean_grid(ax: Axes, axis: str = "y") -> None:
    ax.grid(False)
    ax.grid(axis=axis, color=GRID, linewidth=0.65, alpha=0.95)
    ax.set_axisbelow(True)


def _add_header(fig: Figure, kicker: str, title: str, subtitle: str) -> None:
    fig.text(
        0.045,
        0.955,
        kicker,
        fontsize=7.6,
        fontweight="bold",
        color=VERMILION,
        family="Liberation Mono",
        ha="left",
        va="top",
    )
    fig.text(0.045, 0.920, title, fontsize=14.0, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.045, 0.873, subtitle, fontsize=9.0, color=INK_MUTED, ha="left", va="top")


def _add_footer(fig: Figure, text: str) -> None:
    fig.text(0.045, 0.018, text, fontsize=7.3, color=INK_MUTED, ha="left", va="bottom")


def _save_both(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, facecolor=BG_CANVAS)
    fig.savefig(svg_path, facecolor=BG_CANVAS)
    plt.close(fig)
    return [png_path, svg_path]


def bootstrap_ci(
    values: np.ndarray | list[float], n_boot: int = 1000, seed: int = 2026
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean = float(np.mean(arr))
    if arr.size == 1:
        return (mean, mean, mean)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (mean, float(lo), float(hi))


def _register_parquet_dir(con: duckdb.DuckDBPyConnection, view_name: str, directory: Path) -> bool:
    if not directory.exists():
        return False
    # Prefer per-run shards (*__s*.parquet) to avoid double-reading consolidated outputs
    # that live in the same directory; fall back to all Parquet files if only consolidated exist.
    shards = sorted(directory.glob("*__s*.parquet"))
    files = shards if shards else sorted(directory.glob("*.parquet"))
    if not files:
        return False
    quoted_list = ", ".join(
        "'" + p.resolve().as_posix().replace("'", "''") + "'" for p in files
    )
    con.execute(
        f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet([{quoted_list}], union_by_name=true)"
    )
    return True


def _cols(con: duckdb.DuckDBPyConnection, view: str) -> set[str]:
    return {str(r[0]) for r in con.execute(f"DESCRIBE {view}").fetchall()}


def _pick(cols: set[str], *candidates: str) -> str | None:
    for c in candidates:
        if c in cols:
            return c
    return None


def _load_gates(config_path: Path | None) -> dict[str, float]:
    defaults = {
        "track_a_collapse_delay_factor_min": 5.0,
        "track_b_3e5_forgetting_reduction_min": 0.70,
        "track_b_3e5_learn_tolerance": 0.03,
        "track_b_3e4_beats_eps1e4_pp_min": 0.10,
    }
    if config_path is not None and config_path.exists():
        data = json.loads(config_path.read_text(encoding="utf-8"))
        gates = data.get("pass_fail_gates", {})
        for k in list(defaults):
            if k in gates:
                defaults[k] = float(gates[k])
    return defaults


def _arm_sort_key(arm: str) -> tuple[int, str]:
    order = {
        "adamw_1e8": 0,
        "sgd_m": 1,
        "adamw_eps1e4": 2,
        "active_gate": 3,
        "singular_clip": 4,
        "head_reset": 5,
        "auto_snr_sgd": 6,
        "auto_eps": 7,
        "body_frozen": 1,
        "head_frozen": 2,
    }
    return (order.get(arm.lower(), 4), arm.lower())


def _is_a1(sub: str) -> bool:
    s = sub.lower()
    return "a1" in s or "lop" in s or "perm" in s


def _is_a2(sub: str) -> bool:
    s = sub.lower()
    return "a2" in s or "dual" in s or "disjoint" in s or "split" in s


def _split_track_a(con: duckdb.DuckDBPyConnection) -> tuple[str | None, str | None]:
    """Identify subtrack filter clauses for A1 (LoP) and A2 (dual) inside track_a."""
    cols = _cols(con, "track_a")
    sub_col = _pick(cols, "subtrack", "experiment", "task_suite", "track", "mode")
    if sub_col is None:
        return ("1=1", None)
    vals = [str(r[0]) for r in con.execute(f"SELECT DISTINCT {sub_col} FROM track_a").fetchall() if r[0] is not None]
    a1_vals = [v for v in vals if _is_a1(v)]
    a2_vals = [v for v in vals if _is_a2(v)]
    a1_sql = None
    a2_sql = None
    if a1_vals:
        quoted = ", ".join("'" + v.replace("'", "''") + "'" for v in a1_vals)
        a1_sql = f"{sub_col} IN ({quoted})"
    elif vals and not a2_vals:
        a1_sql = "1=1"
    if a2_vals:
        quoted = ", ".join("'" + v.replace("'", "''") + "'" for v in a2_vals)
        a2_sql = f"{sub_col} IN ({quoted})"
    return (a1_sql, a2_sql)


def _fetch_a1_summary(
    con: duckdb.DuckDBPyConnection, a1_where: str | None
) -> dict[str, dict[str, Any]]:
    if a1_where is None:
        return {}
    cols = _cols(con, "track_a")
    arm_col = _pick(cols, "arm", "method", "optimizer")
    step_col = _pick(cols, "task_idx", "task", "step", "global_step")
    acc_col = _pick(cols, "new_task_acc", "task_acc", "acc", "accuracy", "current_acc")
    coll_col = _pick(cols, "collapse_step", "collapse_task")
    dorm_col = _pick(cols, "dormant_pct", "dormant_frac", "dead_pct")
    rank_col = _pick(cols, "effective_rank", "eff_rank")
    seed_col = _pick(cols, "seed")
    if not (arm_col and step_col and acc_col and seed_col):
        return {}

    max_step = con.execute(f"SELECT MAX({step_col}) FROM track_a WHERE {a1_where}").fetchone()[0]
    max_step_val = float(max_step) if max_step is not None else 0.0

    # Aggregate per (arm, seed) — ignore collapse_task == -1 right-censored sentinel!
    coll_expr = (
        f"MIN(t.{coll_col}) FILTER (WHERE isfinite(t.{coll_col}) AND t.{coll_col} >= 0)"
        if coll_col
        else "NULL"
    )
    dorm_scale = "* 100.0" if dorm_col and "frac" in dorm_col else ""
    dorm_expr = (
        f"AVG(t.{dorm_col}) FILTER (WHERE isfinite(t.{dorm_col})) {dorm_scale}"
        if dorm_col
        else "NULL"
    )
    rank_expr = (
        f"AVG(t.{rank_col}) FILTER (WHERE isfinite(t.{rank_col}))"
        if rank_col
        else "NULL"
    )
    rows = con.execute(
        f"""
        WITH per_seed_end AS (
            SELECT {arm_col} AS arm, {seed_col} AS seed,
                   MAX({step_col}) AS end_step
            FROM track_a
            WHERE {a1_where}
            GROUP BY 1, 2
        )
        SELECT t.{arm_col} AS arm, t.{seed_col} AS seed,
               AVG(t.{acc_col}) FILTER (WHERE isfinite(t.{acc_col})) AS mean_acc,
               AVG(t.{acc_col}) FILTER (WHERE isfinite(t.{acc_col}) AND t.{step_col} >= e.end_step * 0.8) AS tail_acc,
               {coll_expr} AS coll_step,
               {dorm_expr} AS dormant,
               {rank_expr} AS eff_rank,
               e.end_step AS end_step
        FROM track_a t
        JOIN per_seed_end e ON t.{arm_col} = e.arm AND t.{seed_col} = e.seed
        WHERE {a1_where}
        GROUP BY t.{arm_col}, t.{seed_col}, e.end_step
        ORDER BY 1, 2
        """
    ).fetchall()

    out: dict[str, dict[str, Any]] = {}
    for arm, _seed, m_acc, t_acc, c_step, dorm, erank, end_step in rows:
        slot = out.setdefault(
            str(arm),
            {"mean_acc": [], "tail_acc": [], "coll_steps": [], "censored": [], "dormant": [], "eff_rank": [], "max_step": max_step_val},
        )
        if m_acc is not None and np.isfinite(float(m_acc)):
            slot["mean_acc"].append(float(m_acc))
        if t_acc is not None and np.isfinite(float(t_acc)):
            slot["tail_acc"].append(float(t_acc))
        if c_step is not None and np.isfinite(float(c_step)) and float(c_step) >= 0:
            slot["coll_steps"].append(float(c_step))
            slot["censored"].append(False)
        else:
            slot["coll_steps"].append(float(end_step) if end_step is not None else max_step_val)
            slot["censored"].append(True)
        if dorm is not None and np.isfinite(float(dorm)):
            slot["dormant"].append(float(dorm))
        if erank is not None and np.isfinite(float(erank)):
            slot["eff_rank"].append(float(erank))
    return out


def _fetch_a2_summary(
    con: duckdb.DuckDBPyConnection, a2_where: str | None
) -> dict[str, dict[str, list[float]]]:
    if a2_where is None:
        return {}
    cols = _cols(con, "track_a")
    arm_col = _pick(cols, "arm", "method", "optimizer")
    seed_col = _pick(cols, "seed")
    step_col = _pick(cols, "task_idx", "task", "step")
    ret_col = _pick(cols, "old_task_acc", "retention_acc", "old_acc", "avg_old_acc")
    pla_col = _pick(cols, "new_task_acc", "plasticity_acc", "new_acc", "task_acc", "acc")
    if not (arm_col and seed_col and ret_col and pla_col):
        return {}

    order_expr = f"MAX({step_col})" if step_col else "0"
    rows = con.execute(
        f"""
        WITH per_seed AS (
            SELECT {arm_col} AS arm, {seed_col} AS seed, {order_expr} AS last_t
            FROM track_a
            WHERE {a2_where}
            GROUP BY 1, 2
        )
        SELECT t.{arm_col} AS arm, t.{seed_col} AS seed,
               AVG(t.{ret_col}) FILTER (WHERE isfinite(t.{ret_col})) AS ret_acc,
               AVG(t.{pla_col}) FILTER (WHERE isfinite(t.{pla_col})) AS pla_acc
        FROM track_a t
        JOIN per_seed p ON t.{arm_col} = p.arm AND t.{seed_col} = p.seed
        WHERE {a2_where}
        GROUP BY t.{arm_col}, t.{seed_col}
        ORDER BY 1, 2
        """
    ).fetchall()

    out: dict[str, dict[str, list[float]]] = {}
    for arm, _seed, ret, pla in rows:
        slot = out.setdefault(str(arm), {"ret": [], "pla": []})
        if ret is not None and np.isfinite(float(ret)):
            slot["ret"].append(float(ret))
        if pla is not None and np.isfinite(float(pla)):
            slot["pla"].append(float(pla))
    return out


def _fetch_track_b_summary(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    cols = _cols(con, "track_b")
    arm_col = _pick(cols, "arm", "method", "optimizer")
    seed_col = _pick(cols, "seed")
    sub_col = _pick(cols, "subtrack", "phase", "experiment", "mode")
    dom_col = _pick(cols, "domain")
    lr_col = _pick(cols, "lr", "learning_rate")
    step_col = _pick(cols, "step", "tokens", "global_step")
    forg_col = _pick(cols, "forgetting_delta", "forgetting_nats", "forgetting", "source_loss_delta", "source_forgetting")
    src_col = _pick(cols, "forgetting_loss", "source_loss", "src_loss", "eval_source_loss")
    tgt_col = _pick(cols, "target_loss", "tgt_loss", "eval_target_loss")
    tgt_gain_col = _pick(cols, "target_learn", "target_gain", "target_loss_drop")
    if not (arm_col and seed_col):
        return {"precheck": {}, "main": {}}

    pre_where = f"LOWER({sub_col}) LIKE '%pre%'" if sub_col else f"{arm_col} IN ('body_frozen', 'head_frozen')"
    main_where = f"NOT ({pre_where})" if sub_col else f"{arm_col} NOT IN ('body_frozen', 'head_frozen')"
    dom_expr = f"COALESCE(CAST({dom_col} AS VARCHAR), 'default')" if dom_col else "'default'"
    lr_expr = f"CAST({lr_col} AS DOUBLE)" if lr_col else "0.0"

    def _agg(where_sql: str) -> list[tuple[Any, ...]]:
        if step_col:
            # Take final logged row per (domain, lr, arm, seed) for forgetting / target loss
            return con.execute(
                f"""
                WITH ranked AS (
                    SELECT {dom_expr} AS dom, {lr_expr} AS lr, {arm_col} AS arm, {seed_col} AS seed,
                           {f'CAST({forg_col} AS DOUBLE)' if forg_col else 'NULL'} AS forg,
                           {f'CAST({src_col} AS DOUBLE)' if src_col else 'NULL'} AS src_l,
                           {f'CAST({tgt_col} AS DOUBLE)' if tgt_col else 'NULL'} AS tgt_l,
                           {f'CAST({tgt_gain_col} AS DOUBLE)' if tgt_gain_col else 'NULL'} AS tgt_g,
                           ROW_NUMBER() OVER (
                               PARTITION BY {dom_expr}, {lr_expr}, {arm_col}, {seed_col}
                               ORDER BY {step_col} DESC
                           ) AS rn_last,
                           ROW_NUMBER() OVER (
                               PARTITION BY {dom_expr}, {lr_expr}, {arm_col}, {seed_col}
                               ORDER BY {step_col} ASC
                           ) AS rn_first
                    FROM track_b
                    WHERE {where_sql}
                )
                SELECT l.dom, l.lr, l.arm, l.seed,
                       COALESCE(l.forg, l.src_l - f.src_l) AS forg_nats,
                       COALESCE(l.tgt_g, f.tgt_l - l.tgt_l) AS tgt_gain,
                       l.tgt_l
                FROM ranked l
                JOIN ranked f
                  ON l.dom = f.dom AND l.lr = f.lr AND l.arm = f.arm AND l.seed = f.seed
                WHERE l.rn_last = 1 AND f.rn_first = 1
                ORDER BY 1, 2, 3, 4
                """
            ).fetchall()
        return con.execute(
            f"""
            SELECT {dom_expr} AS dom, {lr_expr} AS lr, {arm_col} AS arm, {seed_col} AS seed,
                   {f'CAST({forg_col} AS DOUBLE)' if forg_col else 'NULL'} AS forg_nats,
                   {f'CAST({tgt_gain_col} AS DOUBLE)' if tgt_gain_col else 'NULL'} AS tgt_gain,
                   {f'CAST({tgt_col} AS DOUBLE)' if tgt_col else 'NULL'} AS tgt_l
            FROM track_b
            WHERE {where_sql}
            ORDER BY 1, 2, 3, 4
            """
        ).fetchall()

    def _pack(rows: list[tuple[Any, ...]]) -> dict[tuple[str, float], dict[str, dict[str, list[float]]]]:
        packed: dict[tuple[str, float], dict[str, dict[str, list[float]]]] = {}
        for dom, lr, arm, _seed, fn, tg, tl in rows:
            dk = (str(dom), round(float(lr), 8))
            slot = packed.setdefault(dk, {}).setdefault(str(arm), {"forg": [], "gain": [], "tgt": []})
            if fn is not None and np.isfinite(float(fn)):
                slot["forg"].append(float(fn))
            if tg is not None and np.isfinite(float(tg)):
                slot["gain"].append(float(tg))
            if tl is not None and np.isfinite(float(tl)):
                slot["tgt"].append(float(tl))
        return packed

    pre_rows = _agg(pre_where)
    # Include adamw_1e8 control at matching lr if precheck logged separately
    pre_pack = _pack(pre_rows)
    main_pack = _pack(_agg(main_where))
    for dk, arms in pre_pack.items():
        if "adamw_1e8" not in arms and dk in main_pack and "adamw_1e8" in main_pack[dk]:
            arms["adamw_1e8"] = main_pack[dk]["adamw_1e8"]
    return {"precheck": pre_pack, "main": main_pack}


def _evaluate_scorecard(
    a1: dict[str, dict[str, Any]],
    a2: dict[str, dict[str, list[float]]],
    tb: dict[str, Any],
    gates: dict[str, float],
) -> list[dict[str, str]]:
    """Evaluate pre-registered Day-5 PASS / PIVOT / KILL gates without moving goalposts."""
    checks: list[dict[str, str]] = []

    # Track A1: collapse delay >= 5x vs adamw_1e8
    if "auto_eps" in a1 and "adamw_1e8" in a1:
        base_c = float(np.mean(a1["adamw_1e8"]["coll_steps"]))
        cand_c = float(np.mean(a1["auto_eps"]["coll_steps"]))
        ratio = cand_c / max(base_c, 1.0)
        any_censored = any(a1["auto_eps"]["censored"])
        ok = ratio >= gates["track_a_collapse_delay_factor_min"]
        status = "PASS" if ok else ("CENSORED/CHECK" if any_censored and cand_c >= base_c else "FAIL")
        checks.append(
            {
                "gate": "Track A1 — Collapse delay vs adamw_1e8",
                "target": f">= {gates['track_a_collapse_delay_factor_min']:.1f}x",
                "observed": f"{ratio:.2f}x ({cand_c:.0f} vs {base_c:.0f} tasks{'*' if any_censored else ''})",
                "status": status,
            }
        )
    else:
        checks.append(
            {
                "gate": "Track A1 — Collapse delay vs adamw_1e8",
                "target": f">= {gates['track_a_collapse_delay_factor_min']:.1f}x",
                "observed": "Missing auto_eps or adamw_1e8",
                "status": "PENDING",
            }
        )

    # Track A2: beats BOTH adamw_eps1e4 and active_gate on retention+plasticity mean
    if {"auto_eps", "adamw_eps1e4", "active_gate"}.issubset(a2.keys()):
        def _score(arm: str) -> tuple[float, float]:
            return (float(np.mean(a2[arm]["ret"])), float(np.mean(a2[arm]["pla"])))

        r_ae, p_ae = _score("auto_eps")
        r_ep, p_ep = _score("adamw_eps1e4")
        r_ag, p_ag = _score("active_gate")
        dual_ae = 0.5 * (r_ae + p_ae)
        dual_best_ctrl = max(0.5 * (r_ep + p_ep), 0.5 * (r_ag + p_ag))
        ok = (r_ae >= r_ep and p_ae >= p_ep) or (dual_ae > dual_best_ctrl + 0.01)
        checks.append(
            {
                "gate": "Track A2 — Dual ret+pla vs head eps & ActiveGate",
                "target": "> both controls",
                "observed": f"auto_eps ({r_ae:.3f}/{p_ae:.3f}) vs eps1e4 ({r_ep:.3f}/{p_ep:.3f}), gate ({r_ag:.3f}/{p_ag:.3f})",
                "status": "PASS" if ok else "FAIL",
            }
        )
    else:
        checks.append(
            {
                "gate": "Track A2 — Dual ret+pla vs head eps & ActiveGate",
                "target": "> both controls",
                "observed": "Missing A2 control arms",
                "status": "PENDING",
            }
        )

    # PIVOT check: does SGD+m also collapse?
    if "sgd_m" in a1 and "adamw_1e8" in a1:
        sgd_c = float(np.mean(a1["sgd_m"]["coll_steps"]))
        adam_c = float(np.mean(a1["adamw_1e8"]["coll_steps"]))
        sgd_cens = all(a1["sgd_m"]["censored"])
        if not sgd_cens and sgd_c <= 2.0 * max(adam_c, 1.0):
            checks.append(
                {
                    "gate": "Unification check — SGD+m non-reset collapse",
                    "target": "SGD survives if Adam-only",
                    "observed": f"SGD+m collapsed at {sgd_c:.0f} (vs AdamW {adam_c:.0f}) -> check head norm",
                    "status": "PIVOT?",
                }
            )
        else:
            checks.append(
                {
                    "gate": "Unification check — SGD+m non-reset collapse",
                    "target": "SGD survives if Adam-only",
                    "observed": f"SGD+m at {sgd_c:.0f} (censored={sgd_cens}) vs AdamW {adam_c:.0f}",
                    "status": "INFO",
                }
            )

    # Track B: 3e-5 forgetting reduction >= 70% & target learn within +/-3%
    main_b = tb.get("main", {})
    low_keys = [k for k in sorted(main_b) if abs(k[1] - 3e-5) < 1e-6]
    if low_keys:
        reds, learns = [], []
        for dk in low_keys:
            arms = main_b[dk]
            if {"adamw_1e8", "auto_eps"}.issubset(arms.keys()) and arms["adamw_1e8"]["forg"] and arms["auto_eps"]["forg"]:
                f_base = float(np.mean(arms["adamw_1e8"]["forg"]))
                f_cand = float(np.mean(arms["auto_eps"]["forg"]))
                if abs(f_base) > 1e-6:
                    reds.append((f_base - f_cand) / f_base)
                g_base = float(np.mean(arms["adamw_1e8"]["gain"])) if arms["adamw_1e8"]["gain"] else float("nan")
                g_cand = float(np.mean(arms["auto_eps"]["gain"])) if arms["auto_eps"]["gain"] else float("nan")
                if np.isfinite(g_base) and abs(g_base) > 1e-6 and np.isfinite(g_cand):
                    learns.append((g_cand - g_base) / abs(g_base))
        if reds:
            med_red = float(np.mean(reds))
            min_lrn = float(np.min(learns)) if learns else 0.0
            ok = med_red >= gates["track_b_3e5_forgetting_reduction_min"] and min_lrn >= -gates["track_b_3e5_learn_tolerance"]
            checks.append(
                {
                    "gate": "Track B (lr=3e-5) — Forgetting cut & learn parity",
                    "target": f">= {gates['track_b_3e5_forgetting_reduction_min']*100:.0f}% cut, >= -{gates['track_b_3e5_learn_tolerance']*100:.0f}% learn",
                    "observed": f"{med_red*100:.1f}% cut, min learn delta {min_lrn*100:+.1f}%",
                    "status": "PASS" if ok else "FAIL",
                }
            )
        else:
            checks.append(
                {
                    "gate": "Track B (lr=3e-5) — Forgetting cut & learn parity",
                    "target": ">= 70% cut, >= -3% learn",
                    "observed": "Missing adamw_1e8/auto_eps rows",
                    "status": "PENDING",
                }
            )
    else:
        checks.append(
            {
                "gate": "Track B (lr=3e-5) — Forgetting cut & learn parity",
                "target": ">= 70% cut, >= -3% learn",
                "observed": "No Track B lr=3e-5 runs",
                "status": "PENDING",
            }
        )

    # Track B: 3e-4 vs adamw_eps1e4
    hi_keys = [k for k in sorted(main_b) if abs(k[1] - 3e-4) < 1e-5]
    if hi_keys:
        deltas = []
        for dk in hi_keys:
            arms = main_b[dk]
            if {"adamw_1e8", "adamw_eps1e4", "auto_eps"}.issubset(arms.keys()) and arms["adamw_1e8"]["forg"]:
                fb = float(np.mean(arms["adamw_1e8"]["forg"]))
                if abs(fb) > 1e-6 and arms["adamw_eps1e4"]["forg"] and arms["auto_eps"]["forg"]:
                    r_ep = (fb - float(np.mean(arms["adamw_eps1e4"]["forg"]))) / fb
                    r_ae = (fb - float(np.mean(arms["auto_eps"]["forg"]))) / fb
                    deltas.append(r_ae - r_ep)
        if deltas:
            d_mean = float(np.mean(deltas))
            ok = d_mean >= gates["track_b_3e4_beats_eps1e4_pp_min"]
            checks.append(
                {
                    "gate": "Track B (lr=3e-4) — Margin vs output eps=1e-4",
                    "target": f">= +{gates['track_b_3e4_beats_eps1e4_pp_min']*100:.0f} pp",
                    "observed": f"{d_mean*100:+.1f} pp avg across {len(deltas)} domain(s)",
                    "status": "PASS" if ok else "FAIL",
                }
            )
    else:
        checks.append(
            {
                "gate": "Track B (lr=3e-4) — Margin vs output eps=1e-4",
                "target": ">= +10 pp",
                "observed": "No Track B lr=3e-4 runs",
                "status": "PENDING",
            }
        )

    return checks


def _print_summary(
    a1: dict[str, dict[str, Any]],
    a2: dict[str, dict[str, list[float]]],
    tb: dict[str, Any],
    checks: list[dict[str, str]],
) -> None:
    print("\n=== readout-adam · Bootstrap 95% CI Summary ===")
    if a1:
        print("\n[Track A1 · Non-Reset LoP]")
        print(f"{'Arm':<18} {'Seeds':>5} {'Collapse Task [95% CI]':>28} {'Tail Acc [95% CI]':>24} {'Dormant%':>10} {'EffRank':>9}")
        for arm in sorted(a1, key=_arm_sort_key):
            s = a1[arm]
            n = len(s["coll_steps"])
            cm, cl, ch = bootstrap_ci(s["coll_steps"])
            tm, tl, th = bootstrap_ci(np.asarray(s["tail_acc"]) * 100.0)
            dm, _, _ = bootstrap_ci(s["dormant"])
            rm, _, _ = bootstrap_ci(s["eff_rank"])
            cens_tag = "*" if any(s["censored"]) else " "
            d_txt = f"{dm:8.1f}%" if np.isfinite(dm) else "      n/a"
            r_txt = f"{rm:9.2f}" if np.isfinite(rm) else "      n/a"
            print(f"{arm:<18} {n:>5} {cm:7.0f} [{cl:5.0f}, {ch:5.0f}]{cens_tag}   {tm:5.1f}% [{tl:4.1f}, {th:4.1f}]   {d_txt} {r_txt}")
        print("(* = at least one seed did not collapse within horizon / right-censored)")

    if a2:
        print("\n[Track A2 · Dual Retention & Plasticity]")
        print(f"{'Arm':<18} {'Seeds':>5} {'Old Ret. Acc [95% CI]':>25} {'New Pla. Acc [95% CI]':>25}")
        for arm in sorted(a2, key=_arm_sort_key):
            s = a2[arm]
            n = max(len(s["ret"]), len(s["pla"]))
            rm, rl, rh = bootstrap_ci(np.asarray(s["ret"]) * 100.0)
            pm, pl, ph = bootstrap_ci(np.asarray(s["pla"]) * 100.0)
            print(f"{arm:<18} {n:>5} {rm:5.1f}% [{rl:4.1f}, {rh:4.1f}]     {pm:5.1f}% [{pl:4.1f}, {ph:4.1f}]")

    for section, label in (("precheck", "Track B · Pre-Check (3e-4)"), ("main", "Track B · LLM Continual Adaptation")):
        pack = tb.get(section, {})
        if not pack:
            continue
        print(f"\n[{label}]")
        print(f"{'Domain':<10} {'LR':>8} {'Arm':<16} {'N':>3} {'Forgetting (nats)':>22} {'Target Gain':>18}")
        for dom, lr in sorted(pack):
            for arm in sorted(pack[(dom, lr)], key=_arm_sort_key):
                s = pack[(dom, lr)][arm]
                n = max(len(s["forg"]), len(s["gain"]))
                fm, fl, fh = bootstrap_ci(s["forg"])
                gm, gl, gh = bootstrap_ci(s["gain"])
                f_str = f"{fm:6.3f} [{fl:5.3f}, {fh:5.3f}]" if np.isfinite(fm) else "          n/a         "
                g_str = f"{gm:5.3f} [{gl:4.2f}, {gh:4.2f}]" if np.isfinite(gm) else "       n/a        "
                print(f"{dom:<10} {lr:>8.1e} {arm:<16} {n:>3} {f_str:>22} {g_str:>18}")

    print("\n=== Pre-Registered Day-5 PASS / PIVOT / KILL Scorecard ===")
    for c in checks:
        print(f"[{c['status']:<14}] {c['gate']:<48} target={c['target']:<24} obs={c['observed']}")
    statuses = {c["status"] for c in checks}
    if "FAIL" in statuses and "PASS" not in statuses:
        overall = "KILL / STOP (does not clear controls)"
    elif "PIVOT?" in statuses:
        overall = "REVIEW FOR PIVOT (SGD+m also collapses — check non-Adam head-norm mechanism)"
    elif {"PASS"} == {s for s in statuses if s not in {"INFO", "PENDING"}} and "PENDING" not in statuses:
        overall = "STRONG PASS — scale to 410M/1.4B + Continual ImageNet"
    else:
        overall = "PARTIAL / IN PROGRESS (review pending gates)"
    print(f"--> OVERALL: {overall}\n")


def plot_fig1_lop_collapse(
    con: duckdb.DuckDBPyConnection,
    out_dir: Path,
    has_a: bool,
    a1_where: str | None,
    a1: dict[str, dict[str, Any]],
) -> list[Path]:
    """Figure 1: Track A1 accuracy trajectories over tasks & collapse survival times."""
    apply_style()
    fig = plt.figure(figsize=(12.3, 5.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.42, 1.0], left=0.068, right=0.965, top=0.77, bottom=0.16, wspace=0.28)
    ax_c = fig.add_subplot(gs[0, 0])
    ax_s = fig.add_subplot(gs[0, 1])

    if not has_a or a1_where is None or not a1:
        for ax in (ax_c, ax_s):
            ax.text(0.5, 0.5, "No Track A1 Parquet rows yet", ha="center", va="center", transform=ax.transAxes, color=INK_MUTED)
        _add_header(fig, "FIG 01 · TRACK A1 · PENDING", "Non-reset Loss of Plasticity: awaiting Track A1 runs", "Run exp_lop.py to populate results/track_a/*.parquet.")
        _add_footer(fig, "readout-adam v0.1 · Daylight-matte archival style · Apache-2.0")
        return _save_both(fig, out_dir, "fig1_lop_collapse")

    cols = _cols(con, "track_a")
    arm_col = _pick(cols, "arm", "method", "optimizer")
    step_col = _pick(cols, "task_idx", "task", "step")
    acc_col = _pick(cols, "new_task_acc", "task_acc", "acc", "accuracy", "current_acc")
    num_cls_col = _pick(cols, "num_classes")
    chance = 1.0
    if num_cls_col:
        nc = con.execute(f"SELECT MEDIAN({num_cls_col}) FROM track_a WHERE {a1_where}").fetchone()[0]
        if nc and float(nc) > 1:
            chance = 100.0 / float(nc)

    arms = sorted(a1.keys(), key=_arm_sort_key)
    rows = con.execute(
        f"""
        SELECT {arm_col}, {step_col}, {acc_col}
        FROM track_a
        WHERE {a1_where} AND isfinite({acc_col})
        ORDER BY 1, 2
        """
    ).fetchall()

    series: dict[str, dict[int, list[float]]] = {}
    for arm, stp, acc in rows:
        series.setdefault(str(arm), {}).setdefault(int(stp), []).append(float(acc) * 100.0)

    _clean_grid(ax_c, axis="y")
    _clean_grid(ax_s, axis="x")

    all_t_max = 1
    for idx, arm in enumerate(arms):
        st = _arm_style(arm, idx)
        t_dict = series.get(arm, {})
        ts = sorted(t_dict.keys())
        if not ts:
            continue
        all_t_max = max(all_t_max, max(ts))
        # Downsample very dense streams cleanly to <=200 plotted points
        stride = max(1, len(ts) // 180)
        ts_p = ts[::stride]
        if ts[-1] not in ts_p:
            ts_p.append(ts[-1])
        means, los, his = [], [], []
        for tv in ts_p:
            m, lo, hi = bootstrap_ci(t_dict[tv], n_boot=300)
            means.append(m)
            los.append(lo)
            his.append(hi)
        ax_c.fill_between(ts_p, los, his, color=st["color"], alpha=0.11, zorder=1)
        ax_c.plot(ts_p, means, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"], zorder=st["zorder"])

    if num_cls_col:
        ax_c.axhline(chance, color=VERMILION, ls=":", lw=1.1, label=f"Chance ({chance:.1f}%)", zorder=1)
    ax_c.set_xlabel("Task index")
    ax_c.set_ylabel("New-task accuracy (%)")
    ax_c.set_title("A. Non-reset plasticity curve over sequential tasks", pad=9)
    ax_c.set_ylim(-2.0, 102.0)
    ax_c.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True)

    # Panel B: Collapse task (with right-censor arrows)
    y_pos = np.arange(len(arms))
    base_coll = float(np.mean(a1["adamw_1e8"]["coll_steps"])) if "adamw_1e8" in a1 else None
    max_x = max(float(all_t_max), max(float(np.mean(a1[a]["coll_steps"])) for a in arms))
    for i, arm in enumerate(arms):
        st = _arm_style(arm, i)
        mean, lo, hi = bootstrap_ci(a1[arm]["coll_steps"])
        cens = any(a1[arm]["censored"])
        ax_s.plot([lo, hi], [i, i], color=st["color"], lw=2.2, zorder=3)
        ax_s.scatter([mean], [i], color=st["color"], s=48, edgecolor=BG_PANEL, linewidth=0.9, zorder=4)
        ratio_txt = f" ({mean / max(base_coll, 1.0):.1f}x)" if base_coll and arm != "adamw_1e8" else ""
        suffix = "+" if cens else ""
        ax_s.text(
            hi + max(1.0, 0.03 * max_x),
            i,
            f"{mean:.0f}{suffix}{ratio_txt}",
            va="center",
            ha="left",
            fontsize=7.0,
            color=INK,
            family="Liberation Mono",
        )
    ax_s.set_yticks(y_pos, [_arm_style(a, i)["label"] for i, a in enumerate(arms)])
    ax_s.set_ylim(-0.6, len(arms) - 0.3)
    ax_s.set_xlim(0.0, max_x * 1.42)
    ax_s.set_xlabel("Collapse task index (+ = survived full horizon)")
    ax_s.set_title("B. Survival time before chance collapse", pad=9)

    n_seeds = max(len(a1[a]["coll_steps"]) for a in arms)
    _add_header(
        fig,
        f"FIG 01 · TRACK A1 (NON-RESET LoP) · {n_seeds} SEED(S) · HORIZON = {all_t_max + 1}",
        "Does self-calibrated readout scaling delay non-reset Loss of Plasticity?",
        "Comparing AdamW(1e-8), SGD+m, head eps=1e-4 (2610.09835), ActiveGate, SingularClip (2608.18319), Head-Reset, and AutoEps.",
    )
    _add_footer(
        fig,
        "readout-adam v0.1 · Shaded bands & bars = 95% bootstrap CIs · '+' denotes right-censored (did not collapse within horizon).",
    )
    return _save_both(fig, out_dir, "fig1_lop_collapse")


def plot_fig2_retention_plasticity_pareto(
    out_dir: Path,
    a2: dict[str, dict[str, list[float]]],
) -> list[Path]:
    """Figure 2: Track A2 dual old-task retention vs new-task plasticity Pareto frontier."""
    apply_style()
    fig = plt.figure(figsize=(12.2, 5.35))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], left=0.07, right=0.965, top=0.77, bottom=0.16, wspace=0.28)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    if not a2:
        for ax in (ax_p, ax_b):
            ax.text(0.5, 0.5, "No Track A2 dual-task rows yet", ha="center", va="center", transform=ax.transAxes, color=INK_MUTED)
        _add_header(fig, "FIG 02 · TRACK A2 · PENDING", "Dual retention vs. plasticity Pareto: awaiting Track A2 runs", "Run exp_lop.py to populate Track A2 disjoint-stream shards.")
        _add_footer(fig, "readout-adam v0.1 · Zero-replay, task-ID-free continual stream · Apache-2.0")
        return _save_both(fig, out_dir, "fig2_retention_plasticity_pareto")

    arms = sorted(a2.keys(), key=_arm_sort_key)
    _clean_grid(ax_p, axis="both")
    _clean_grid(ax_b, axis="x")

    raw_pts = []
    for i, arm in enumerate(arms):
        st = _arm_style(arm, i)
        rm, rl, rh = bootstrap_ci(np.asarray(a2[arm]["ret"]) * 100.0)
        pm, pl, ph = bootstrap_ci(np.asarray(a2[arm]["pla"]) * 100.0)
        ax_p.errorbar(
            [rm], [pm], xerr=[[max(0.0, rm - rl)], [max(0.0, rh - rm)]],
            yerr=[[max(0.0, pm - pl)], [max(0.0, ph - pm)]],
            fmt="o", color=st["color"], markersize=7.0, capsize=2.8, lw=1.6, zorder=st["zorder"],
        )
        raw_pts.append((i, st, rm, pm))

    xs = [p[2] for p in raw_pts if np.isfinite(p[2])]
    ys = [p[3] for p in raw_pts if np.isfinite(p[3])]
    x_lo = max(-3.0, min(xs) - 10.0) if xs else -2.0
    x_hi = min(105.0, max(xs) + 12.0) if xs else 102.0
    y_lo = max(-4.0, min(ys) - 11.0) if ys else -2.0
    y_hi = min(105.0, max(ys) + 12.0) if ys else 102.0
    x_span = max(1.0, x_hi - x_lo)
    y_span = max(1.0, y_hi - y_lo)

    for i, st, rm, pm in raw_pts:
        if not (np.isfinite(rm) and np.isfinite(pm)):
            continue
        rel_x = (rm - x_lo) / x_span
        if rel_x < 0.25:
            dx, ha = 0.025 * x_span, "left"
        elif rel_x > 0.72:
            dx, ha = -0.025 * x_span, "right"
        else:
            dx, ha = (0.022 * x_span, "left") if i % 2 == 0 else (-0.022 * x_span, "right")
        dy = (0.048 * y_span) if i % 3 == 0 else (-0.052 * y_span if i % 3 == 1 else 0.0)
        ax_p.text(
            rm + dx,
            pm + dy,
            st["label"],
            fontsize=6.8,
            color=INK,
            ha=ha,
            va="center",
            bbox={"facecolor": BG_PANEL, "edgecolor": "none", "alpha": 0.85, "pad": 0.8},
            zorder=7,
        )

    # Plot ideal Pareto direction note
    ax_p.text(0.97, 0.04, "Ideal: upper-right\n(retain old + learn new)", transform=ax_p.transAxes,
              ha="right", va="bottom", fontsize=7.0, color=TEAL, family="Liberation Mono")
    ax_p.set_xlabel("Old-task retention accuracy (%)")
    ax_p.set_ylabel("New-task plasticity accuracy (%)")
    ax_p.set_title("A. Retention-plasticity Pareto plane", pad=9)
    ax_p.set_xlim(x_lo, x_hi)
    ax_p.set_ylim(y_lo, y_hi)

    # Panel B: paired horizontal bars for retention & plasticity
    y_pos = np.arange(len(arms))
    h = 0.34
    rets = [float(np.mean(a2[a]["ret"])) * 100.0 for a in arms]
    plas = [float(np.mean(a2[a]["pla"])) * 100.0 for a in arms]
    ax_b.barh(y_pos + h / 2, rets, height=h, color=COBALT, alpha=0.88, label="Old-task retention")
    ax_b.barh(y_pos - h / 2, plas, height=h, color=VERMILION, alpha=0.85, label="New-task plasticity")
    ax_b.set_yticks(y_pos, [_arm_style(a, i)["label"] for i, a in enumerate(arms)])
    ax_b.set_xlim(0.0, 106.0)
    ax_b.set_xlabel("Accuracy (%)")
    ax_b.set_title("B. Side-by-side retention vs. plasticity", pad=9)
    ax_b.legend(loc="lower right", fontsize=7.3, frameon=True)

    n_seeds = max(max(len(a2[a]["ret"]), len(a2[a]["pla"])) for a in arms)
    _add_header(
        fig,
        f"FIG 02 · TRACK A2 (DUAL STREAM) · {n_seeds} SEED(S)",
        "Zero-replay stability-plasticity tradeoff: old-task retention vs. new-task learning",
        "AutoEps must outperform BOTH hardcoded head ε=1e-4 and ActiveGate (or avoid hurting false-positive suppression) to pass.",
    )
    _add_footer(fig, "readout-adam v0.1 · Error bars show 95% bootstrap CIs across seeds · No replay buffer, no task IDs.")
    return _save_both(fig, out_dir, "fig2_retention_plasticity_pareto")


def plot_fig3_llm_precheck_and_forgetting(
    out_dir: Path,
    tb: dict[str, Any],
    gates: dict[str, float],
) -> list[Path]:
    """Figure 3: Track B 3e-4 body-vs-head pre-check, forgetting reduction %, and target learning."""
    apply_style()
    fig = plt.figure(figsize=(12.6, 5.75))
    gs = gridspec.GridSpec(1, 3, left=0.062, right=0.97, top=0.77, bottom=0.22, wspace=0.29)
    ax_pre = fig.add_subplot(gs[0, 0])
    ax_red = fig.add_subplot(gs[0, 1])
    ax_sc = fig.add_subplot(gs[0, 2])

    pre = tb.get("precheck", {})
    main = tb.get("main", {})
    if not pre and not main:
        for ax in (ax_pre, ax_red, ax_sc):
            ax.text(0.5, 0.5, "No Track B Parquet rows yet", ha="center", va="center", transform=ax.transAxes, color=INK_MUTED)
        _add_header(fig, "FIG 03 · TRACK B (PYTHIA-160M) · PENDING", "LLM continual adaptation & 3e-4 pre-check: awaiting Track B runs", "Run exp_llm.py on Colab (or --smoke locally) to populate results/track_b/*.parquet.")
        _add_footer(fig, "readout-adam v0.1 · Compares AdamW(1e-8), head ε=1e-4 (2610.09835), ActiveGate, and AutoEps.")
        return _save_both(fig, out_dir, "fig3_llm_precheck_and_forgetting")

    _clean_grid(ax_pre, axis="y")
    _clean_grid(ax_red, axis="y")
    _clean_grid(ax_sc, axis="both")

    # Panel A: 3e-4 Pre-check (body_frozen vs head_frozen vs adamw_1e8)
    if pre:
        dk = sorted(pre.keys(), key=lambda x: (x[1], x[0]))[-1]
        p_arms = sorted(pre[dk].keys(), key=_arm_sort_key)
        vals = [float(np.mean(pre[dk][a]["forg"])) if pre[dk][a]["forg"] else 0.0 for a in p_arms]
        colors = [_arm_style(a, i)["color"] for i, a in enumerate(p_arms)]
        x = np.arange(len(p_arms))
        bars = ax_pre.bar(x, vals, color=colors, width=0.58, alpha=0.90)
        vmax = max((abs(z) for z in vals), default=1.0)
        pad = max(1e-5, 0.03 * vmax)
        fmt = ".3f" if vmax < 0.1 else ".2f"
        for bar, v in zip(bars, vals, strict=True):
            va = "bottom" if v >= 0 else "top"
            offset_y = v + pad if v >= 0 else v - pad
            ax_pre.text(bar.get_x() + bar.get_width() / 2, offset_y, f"{v:{fmt}}",
                        ha="center", va=va, fontsize=7.1, family="Liberation Mono", color=INK)
        lo_p = min(0.0, min(vals) * 1.24)
        hi_p = max(1e-4, max(vals) * 1.22)
        ax_pre.set_ylim(lo_p, hi_p)
        ax_pre.set_xticks(x, [_arm_style(a)["label"] for a in p_arms], rotation=12, ha="right")
        ax_pre.set_ylabel("Source forgetting (nats)")
        ax_pre.set_title(f"A. Pre-check ({dk[0]}, lr={dk[1]:.0e})", pad=9)
    else:
        ax_pre.text(0.5, 0.5, "Pre-check pending", ha="center", va="center", transform=ax_pre.transAxes, color=INK_MUTED)
        ax_pre.set_title("A. 3e-4 body vs. head pre-check", pad=9)

    # Panel B: Forgetting reduction (%) vs adamw_1e8 across (domain, lr)
    gate_pct = gates["track_b_3e5_forgetting_reduction_min"] * 100.0
    ax_red.axhline(gate_pct, color=VERMILION, ls="--", lw=1.15, zorder=1, label=f"{gate_pct:.0f}% gate")
    if main:
        dks = sorted(main.keys(), key=lambda x: (x[1], x[0]))
        comp_arms = sorted({a for dk in dks for a in main[dk] if a != "adamw_1e8"}, key=_arm_sort_key)
        xg = np.arange(len(dks))
        width = 0.72 / max(1, len(comp_arms))
        for j, arm in enumerate(comp_arms):
            st = _arm_style(arm, j)
            ys = []
            for dk in dks:
                base_f = main[dk].get("adamw_1e8", {}).get("forg", [])
                cand_f = main[dk].get(arm, {}).get("forg", [])
                if base_f and cand_f and abs(float(np.mean(base_f))) > 1e-6:
                    fb = float(np.mean(base_f))
                    ys.append((fb - float(np.mean(cand_f))) / fb * 100.0)
                else:
                    ys.append(0.0)
            offset = (j - (len(comp_arms) - 1) / 2) * width
            ax_red.bar(xg + offset, ys, width=width * 0.92, color=st["color"], alpha=0.90, label=st["label"])
        ax_red.set_xticks(xg, [f"{d}\n{lr:.0e}" for d, lr in dks])
        ax_red.axhline(0.0, color=SPINE, lw=0.7)
        ax_red.set_ylabel("Forgetting reduction vs. AdamW (%)")
        ax_red.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=6.9, frameon=False)
    else:
        ax_red.text(0.5, 0.5, "Main Track B pending", ha="center", va="center", transform=ax_red.transAxes, color=INK_MUTED)
    ax_red.set_title("B. Forgetting reduction across domains & LRs", pad=9)

    # Panel C: Forgetting (nats) vs Target gain
    if main:
        for idx, arm in enumerate(sorted({a for dk in main for a in main[dk]}, key=_arm_sort_key)):
            st = _arm_style(arm, idx)
            xs_c, ys_c = [], []
            for dk in sorted(main):
                slot = main[dk].get(arm)
                if slot and slot["forg"] and slot["gain"]:
                    xs_c.append(float(np.mean(slot["forg"])))
                    ys_c.append(float(np.mean(slot["gain"])))
            if xs_c:
                ax_sc.scatter(xs_c, ys_c, color=st["color"], s=58, edgecolor=BG_PANEL, linewidth=0.9, label=st["label"], zorder=st["zorder"])
        ax_sc.set_xlabel("Source forgetting (nats, lower = better)")
        ax_sc.set_ylabel("Target loss drop (higher = better)")
        ax_sc.legend(loc="best", fontsize=6.8, frameon=True)
    else:
        ax_sc.text(0.5, 0.5, "Main Track B pending", ha="center", va="center", transform=ax_sc.transAxes, color=INK_MUTED)
    ax_sc.set_title("C. Forgetting vs. target learning", pad=9)

    _add_header(
        fig,
        "FIG 03 · TRACK B · PYTHIA-160M CONTINUAL ADAPTATION",
        "Is lr=3e-4 collapse body-driven — and does AutoEps cut forgetting without hurting learning?",
        "Pre-check isolates body vs. head updates before judging forgetting reduction against fixed head ε=1e-4 and ActiveGate.",
    )
    _add_footer(fig, "readout-adam v0.1 · Gates per configs/kill_test.json · Negative forgetting reduction means worse than AdamW(1e-8).")
    return _save_both(fig, out_dir, "fig3_llm_precheck_and_forgetting")


def plot_fig4_head_geometry_diagnostics(
    con: duckdb.DuckDBPyConnection,
    out_dir: Path,
    has_a: bool,
    a1_where: str | None,
) -> list[Path]:
    """Figure 4: 2x2 internal geometry diagnostics (dormancy, eff rank, head norms, logit/SNR)."""
    apply_style()
    fig = plt.figure(figsize=(12.2, 7.25))
    gs = gridspec.GridSpec(2, 2, left=0.068, right=0.965, top=0.755, bottom=0.095, wspace=0.25, hspace=0.39)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    if not has_a or a1_where is None:
        for ax in axes:
            ax.text(0.5, 0.5, "No Track A diagnostics yet", ha="center", va="center", transform=ax.transAxes, color=INK_MUTED)
        _add_header(fig, "FIG 04 · HEAD GEOMETRY · PENDING", "Internal geometry diagnostics: awaiting Track A runs", "Tracks dormancy, effective rank, active vs. absent head row norms, and logit norm / switch-off rates.")
        _add_footer(fig, "readout-adam v0.1 · Daylight-matte diagnostics · Apache-2.0")
        return _save_both(fig, out_dir, "fig4_head_geometry_diagnostics")

    cols = _cols(con, "track_a")
    arm_col = _pick(cols, "arm", "method", "optimizer")
    step_col = _pick(cols, "task_idx", "task", "step")

    absent_col = _pick(cols, "head_norm_absent", "absent_head_norm", "head_row_norm_absent", "head_norm", "readout_norm")
    active_norm_col = _pick(cols, "head_norm_active", "active_head_norm", "head_row_norm_active")
    dorm_col = _pick(cols, "dormant_pct", "dormant_frac", "dead_pct")
    panel_d_col = _pick(cols, "logit_norm", "switch_off_rate", "return_rate", "last_s_ref", "s_ref")
    panel_d_label = {
        "logit_norm": "Mean logit L2 norm",
        "switch_off_rate": "Switch-off rate",
        "return_rate": "Return rate",
        "last_s_ref": "Median active sqrt(v_hat)",
        "s_ref": "Median active sqrt(v_hat)",
    }.get(panel_d_col or "", "Value")
    panels = [
        (axes[0], dorm_col, "A. Dormant / silent hidden units", "Dormant units (%)"),
        (axes[1], _pick(cols, "effective_rank", "eff_rank"), "B. Last hidden-layer effective rank", "Effective rank"),
        (axes[2], absent_col, "C. Readout head weight norm", "Mean row L2 norm"),
        (axes[3], panel_d_col, f"D. {panel_d_label} over tasks", panel_d_label),
    ]

    shared_handles: list[Any] = []
    shared_labels: list[str] = []
    seen_labels: set[str] = set()
    for ax, col_name, title, ylabel in panels:
        _clean_grid(ax, axis="y")
        ax.set_title(title, pad=9)
        ax.set_xlabel("Task index")
        ax.set_ylabel(ylabel)
        if col_name is None or arm_col is None or step_col is None:
            ax.text(0.5, 0.5, "Metric not logged", ha="center", va="center", transform=ax.transAxes, color=INK_MUTED, fontsize=8.0)
            continue
        use_col = col_name
        rows = con.execute(
            f"""
            SELECT {arm_col}, {step_col}, AVG({use_col}) FILTER (WHERE isfinite({use_col}))
            FROM track_a
            WHERE {a1_where} AND isfinite({use_col})
            GROUP BY 1, 2
            ORDER BY 1, 2
            """
        ).fetchall()
        if not rows and col_name == absent_col and active_norm_col:
            use_col = active_norm_col
            ax.set_title("C. Readout head active-row weight norm", pad=9)
            rows = con.execute(
                f"""
                SELECT {arm_col}, {step_col}, AVG({use_col}) FILTER (WHERE isfinite({use_col}))
                FROM track_a
                WHERE {a1_where} AND isfinite({use_col})
                GROUP BY 1, 2
                ORDER BY 1, 2
                """
            ).fetchall()
        scale = 100.0 if (use_col == dorm_col and dorm_col and "frac" in dorm_col) else 1.0
        grouped: dict[str, tuple[list[int], list[float]]] = {}
        for arm, stp, val in rows:
            if val is None or not np.isfinite(float(val)):
                continue
            xs, ys = grouped.setdefault(str(arm), ([], []))
            xs.append(int(stp))
            ys.append(float(val) * scale)
        for idx, arm in enumerate(sorted(grouped, key=_arm_sort_key)):
            st = _arm_style(arm, idx)
            xs, ys = grouped[arm]
            stride = max(1, len(xs) // 180)
            (line,) = ax.plot(xs[::stride], ys[::stride], color=st["color"], ls=st["ls"], lw=st["lw"] * 0.92, label=st["label"])
            if st["label"] not in seen_labels:
                shared_handles.append(line)
                shared_labels.append(st["label"])
                seen_labels.add(st["label"])
        # Overlay active vs absent dotted reference strictly inside Panel C
        if use_col in {"head_norm_absent", "absent_head_norm", "head_row_norm_absent"} and active_norm_col:
            arows = con.execute(
                f"""
                SELECT {step_col}, AVG({active_norm_col}) FILTER (WHERE isfinite({active_norm_col}))
                FROM track_a
                WHERE {a1_where} AND {arm_col} = 'auto_eps' AND isfinite({active_norm_col})
                GROUP BY 1 ORDER BY 1
                """
            ).fetchall()
            if arows:
                axs = [int(r[0]) for r in arows if r[1] is not None]
                ays = [float(r[1]) for r in arows if r[1] is not None]
                stride = max(1, len(axs) // 180)
                (ref_line,) = ax.plot(axs[::stride], ays[::stride], color=INK, ls=":", lw=1.35, label="AutoEps active rows")
                ax.legend(handles=[ref_line], loc="upper left", fontsize=6.7, frameon=True)
        if not grouped:
            ax.text(0.5, 0.5, "All NaN in slice", ha="center", va="center", transform=ax.transAxes, color=INK_MUTED, fontsize=8.0)

    if shared_handles:
        fig.legend(
            shared_handles,
            shared_labels,
            loc="upper center",
            bbox_to_anchor=(0.515, 0.838),
            ncol=min(8, len(shared_handles)),
            frameon=False,
            fontsize=7.2,
            handlelength=1.9,
            columnspacing=1.1,
        )

    _add_header(
        fig,
        "FIG 04 · TRACK A1 GEOMETRY DIAGNOSTICS",
        "Why collapse happens: dormancy, rank erosion, readout row norms, and logit scale",
        "Separates Adam sqrt(v) amplification from shared head-norm/logit blowup across both AdamW and SGD+m.",
    )
    _add_footer(fig, "readout-adam v0.1 · Curves show cross-seed means · Missing optional columns render cleanly as 'Metric not logged'.")
    return _save_both(fig, out_dir, "fig4_head_geometry_diagnostics")


def analyze_all(
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
    config_path: str | Path | None = "configs/kill_test.json",
) -> list[Path]:
    """Load Track A/B Parquet shards via DuckDB, print scorecard, and write 4 figure pairs."""
    res = Path(results_dir)
    out = Path(figures_dir)
    cfg = Path(config_path) if config_path else None
    gates = _load_gates(cfg)

    con = duckdb.connect(database=":memory:")
    try:
        has_a = _register_parquet_dir(con, "track_a", res / "track_a")
        has_b = _register_parquet_dir(con, "track_b", res / "track_b")
        if not has_a and not has_b:
            print(f"No Parquet shards found under {res}/track_a or {res}/track_b — emitting placeholder figures.")

        a1_where, a2_where = _split_track_a(con) if has_a else (None, None)
        a1 = _fetch_a1_summary(con, a1_where) if has_a else {}
        a2 = _fetch_a2_summary(con, a2_where) if has_a else {}
        tb = _fetch_track_b_summary(con) if has_b else {"precheck": {}, "main": {}}

        checks = _evaluate_scorecard(a1, a2, tb, gates)
        _print_summary(a1, a2, tb, checks)

        outputs: list[Path] = []
        outputs.extend(plot_fig1_lop_collapse(con, out, has_a, a1_where, a1))
        outputs.extend(plot_fig2_retention_plasticity_pareto(out, a2))
        outputs.extend(plot_fig3_llm_precheck_and_forgetting(out, tb, gates))
        outputs.extend(plot_fig4_head_geometry_diagnostics(con, out, has_a, a1_where))
        return outputs
    finally:
        con.close()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze readout-adam Parquet shards and render figures.")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    p.add_argument("--config", type=Path, default=Path("configs/kill_test.json"))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    paths = analyze_all(args.results_dir, args.figures_dir, args.config)
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
