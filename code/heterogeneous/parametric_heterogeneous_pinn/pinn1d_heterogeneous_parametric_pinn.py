# -*- coding: utf-8 -*-
"""
Physics-informed heterogeneous parametric PINN: train + COMSOL validation.

Single MLP on (x*, t*, CFL_1..CFL_4); PDE residual uses local piecewise CFL(x*).
PDE: dC*/dt* + CFL(x*; u1..u4) dC*/dx* - Pe d2C*/dx*^2 = 0 on four zones (20+20+20+40 m).

Edit the configuration block below, then run this file.

Optimizer: L-BFGS (default, the June 2026 runs) or SOAP (--optimizer soap), with the
same SOAP settings and stopping rule as the PINO script.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm, trange

_HETERO_ROOT = Path(__file__).resolve().parent.parent
_PINN_DIR = Path(__file__).resolve().parent
for _p in (_HETERO_ROOT, _PINN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from parametric_pinn import (  # noqa: E402
    DEFAULT_ARCHITECTURE,
    ParametricPINN,
    build_parametric_pinn,
)
from utils.comsol_4zones import list_parameter_combos, load_case  # noqa: E402
from utils.soap import SOAP  # noqa: E402
from utils.lhc_sampling import (  # noqa: E402
    TrainDesign,
    comsol_validation_u_grid,
    load_or_generate_train_u_cases as load_train_u_cases_for_design,
    load_u_cases_csv,
)
from utils.zone_velocity import (  # noqa: E402
    L_DEFAULT,
    PE_DEFAULT,
    T_MAX_DEFAULT,
    XSTAR_TICKS,
    ZONE_INTERFACE_XSTAR,
    cfl_from_u_np,
    piecewise_cfl_from_branch,
    zone_index_xstar_np,
)

# =============================================================================
# Configuration
# =============================================================================
seed = 1234567
torch_dtype = torch.float64

L = L_DEFAULT
T_MAX = T_MAX_DEFAULT
PE = PE_DEFAULT

U_LO = 0.01
U_HI = 0.05
N_LHC_TRAIN = 500
LHC_EXCLUDE_COMSOL_GRID = True
LHC_EXCLUDE_ATOL = 1e-9

pinn_architecture = list(DEFAULT_ARCHITECTURE)
activation_cls = nn.Tanh

num_epochs_lbfgs = 1000
lr_lbfgs = 0.1
lbfgs_max_iter = 20
lbfgs_history_size = 50
early_stop_patience = 150

# "lbfgs" (June 2026 runs) or "soap" (same settings as the PINO script)
optimizer_mode = "lbfgs"
num_epochs_soap = 25000
soap_lr = 3e-3
soap_betas = (0.95, 0.95)
soap_weight_decay = 0.01
soap_precond_freq = 100

mesh_nx_pde = 50
mesh_nt_pde = 50
mesh_ic_nx = mesh_nx_pde
mesh_bc_nt = mesh_nt_pde

interface_band_half_width = 0.025
mesh_nx_interface_per_band = 12

weight_pde = 1.0
weight_ic = 1.0
weight_inlet_bc = 1.0
weight_outlet_bc = 1.0

save_model = True
collocation_scatter_ms = 3
collocation_xstar_axis_pad = 0.05
n_cycle_colors = 4

ARTIFACT_PREFIX = "parametric_heterogeneous_pinn"

times_tstar = [0.05, 0.2, 0.4, 0.6, 0.8, 1.0]
num_spatial_points = 500
x_plot_max_star = 1.0

PLOT_U_CASES: list[tuple[float, float, float, float]] = [
    (0.01, 0.01, 0.01, 0.01),
    (0.05, 0.05, 0.05, 0.05),
    (0.01, 0.03, 0.05, 0.01),
    (0.05, 0.01, 0.01, 0.01),
    (0.01, 0.01, 0.01, 0.05),
]

run_training = True
run_comsol_validation = True
validate_only = False
reload_lhc_train_cases = False

COMSOL_DATA_PATH = (_HETERO_ROOT / "data" / "comsol_4zones.txt").resolve()
COMSOL_TIMES_DAYS = np.array([100.0, 300.0, 600.0, 900.0, 1200.0], dtype=float)
COMSOL_C_REF = 1.0

RESULTS_DIR = _PINN_DIR / "results"
COMSOL_VALIDATION_DIR = RESULTS_DIR / "comsol_validation"
MODEL_PATH = RESULTS_DIR / f"{ARTIFACT_PREFIX}_model.pt"
U_TRAIN_CASES_PATH = RESULTS_DIR / f"lhc_train_u{N_LHC_TRAIN}.csv"

train_design: TrainDesign = "maximin"
n_train_requested = N_LHC_TRAIN
n_corner_anchors = 16
skip_validation_plots = False
batch_mode = False

# =============================================================================
# Plot style
# =============================================================================
mpl.rcParams["figure.dpi"] = 800
mpl.rcParams["axes.prop_cycle"] = mpl.cycler(
    color=[
        "#FF5F05",
        "#13294B",
        "#009FD4",
        "#FCB316",
        "#006230",
        "#007E8E",
        "#5C0E41",
        "#7D3E13",
    ]
)
plt.rcParams["font.family"] = "Times New Roman"

XSTAR_TICKS_NP = np.array(XSTAR_TICKS, dtype=np.float64)


def _grid_x_only(ax: plt.Axes, *, alpha: float = 0.3) -> None:
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, alpha=alpha)
    ax.yaxis.grid(False)


def _apply_xstar_ticks_x(ax: plt.Axes, *, pad: float = 0.0) -> None:
    ax.set_xlim(-pad, 1.0 + pad)
    ax.set_xticks(XSTAR_TICKS_NP)


def _apply_xstar_ticks_y(ax: plt.Axes, *, pad: float = 0.0) -> None:
    ax.set_ylim(-pad, 1.0 + pad)
    ax.set_yticks(XSTAR_TICKS_NP)


def gradients(outputs, inputs):
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]


def branch_cfl_from_u(u: np.ndarray) -> np.ndarray:
    """Zone CFL features (N, 4) from physical u (N, 4) in m/d."""
    return cfl_from_u_np(u, l_m=L, t_max_d=T_MAX)


def load_or_generate_train_u_cases() -> np.ndarray:
    """Training media for the active design, shape (N, 4)."""
    if train_design == "capacity":
        exclude_comsol = False
    elif batch_mode:
        exclude_comsol = True
    else:
        exclude_comsol = LHC_EXCLUDE_COMSOL_GRID
    return load_train_u_cases_for_design(
        train_design,
        n_train_requested,
        U_TRAIN_CASES_PATH,
        u_lo=U_LO,
        u_hi=U_HI,
        seed=seed,
        exclude_comsol_grid=exclude_comsol,
        exclude_atol=LHC_EXCLUDE_ATOL,
        reload=reload_lhc_train_cases,
        n_corner_anchors=n_corner_anchors,
    )


def _pde_collocation_from_u_cases(
    x_1d: np.ndarray,
    t_1d: np.ndarray,
    u_cases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_u = u_cases.shape[0]
    gx, gt, gu = np.meshgrid(x_1d, t_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    idx = gu.reshape(-1)
    branch = u_cases[idx]
    return (
        gx.reshape(-1),
        gt.reshape(-1),
        branch,
        branch[:, 0],
        branch[:, 1],
        branch[:, 2],
    )


def _interface_band_x_1d() -> np.ndarray:
    bands: list[np.ndarray] = []
    for xi in ZONE_INTERFACE_XSTAR:
        lo = max(0.0, float(xi) - interface_band_half_width)
        hi = min(1.0, float(xi) + interface_band_half_width)
        bands.append(np.linspace(lo, hi, mesh_nx_interface_per_band, dtype=np.float64))
    return np.concatenate(bands)


def pde_collocation_x_star_1d() -> np.ndarray:
    x_bulk = np.linspace(0.0, 1.0, mesh_nx_pde, dtype=np.float64)
    return np.unique(np.concatenate([x_bulk, _interface_band_x_1d()]))


def comsol_c_star_on_x_star(
    x_star: np.ndarray,
    x_m_comsol: np.ndarray,
    c_comsol: np.ndarray,
) -> np.ndarray:
    x_star_comsol = x_m_comsol / L
    c_star = c_comsol / COMSOL_C_REF
    return np.interp(x_star, x_star_comsol, c_star)


def branch_tensor_from_u_case(
    u_case: tuple[float, float, float, float],
    n: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    physical = np.array([list(u_case)], dtype=np.float64).reshape(1, 4)
    cfl_branch = branch_cfl_from_u(physical)
    return torch.tensor(
        np.repeat(cfl_branch, n, axis=0), dtype=dtype, device=device
    )


def u_case_tag(u_case: tuple[float, float, float, float]) -> str:
    return "_".join(f"{v:g}".replace(".", "p") for v in u_case)


def _match_comsol_times(
    series: dict[float, np.ndarray], requested: np.ndarray
) -> list[tuple[float, np.ndarray]]:
    out: list[tuple[float, np.ndarray]] = []
    for target in requested:
        hit = None
        for t_key, values in series.items():
            if np.isclose(float(t_key), float(target), rtol=0.0, atol=1e-10):
                hit = (float(t_key), values)
                break
        if hit is None:
            raise KeyError(f"No COMSOL slice at t={target} d.")
        out.append(hit)
    return out


def _l2_rel(pred: np.ndarray, ref: np.ndarray) -> float:
    num = np.linalg.norm(pred - ref)
    den = np.linalg.norm(ref)
    return float(num / den) if den > 0 else float(num)


def _pde_residual_1d(
    model: ParametricPINN,
    x_star: np.ndarray,
    t_star: float,
    u_case: tuple[float, float, float, float],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    n_x = x_star.size
    x_t = torch.tensor(
        x_star.reshape(-1, 1), dtype=dtype, device=device, requires_grad=True
    )
    t_t = torch.full((n_x, 1), t_star, dtype=dtype, device=device, requires_grad=True)
    branch = branch_tensor_from_u_case(u_case, n_x, device=device, dtype=dtype)
    u_phys = torch.tensor(
        np.tile(np.array(u_case, dtype=np.float64), (n_x, 1)),
        dtype=dtype,
        device=device,
    )
    c = model(x_t, t_t, branch)
    dC_dt = gradients(c, t_t)
    dC_dx = gradients(c, x_t)
    d2C_dx2 = gradients(dC_dx, x_t)
    cfl_local = piecewise_cfl_from_branch(x_t, u_phys, l_m=L, t_max_d=T_MAX)
    residual = dC_dt + cfl_local * dC_dx - PE * d2C_dx2
    return residual.detach().cpu().numpy().flatten()


def comsol_case_mean_l2(
    *,
    model: ParametricPINN,
    device: torch.device,
    dtype: torch.dtype,
    x_m: np.ndarray,
    comsol_by_time: dict[float, np.ndarray],
    u_case: tuple[float, float, float, float],
    x_star: np.ndarray | None = None,
) -> float:
    if x_star is None:
        x_star = pde_collocation_x_star_1d()
    n_x = x_star.size
    x_t = torch.tensor(x_star.reshape(-1, 1), dtype=dtype, device=device)
    branch = branch_tensor_from_u_case(u_case, n_x, device=device, dtype=dtype)

    l2_sum = 0.0
    matched = _match_comsol_times(comsol_by_time, COMSOL_TIMES_DAYS)
    model.eval()
    for t_days, c_comsol in matched:
        t_star = t_days / T_MAX
        t_t = torch.full((n_x, 1), t_star, dtype=dtype, device=device)
        with torch.no_grad():
            c_pred = model(x_t, t_t, branch).cpu().numpy().flatten()
        c_ref = comsol_c_star_on_x_star(x_star, x_m, c_comsol)
        l2_sum += _l2_rel(c_pred, c_ref)
    return l2_sum / len(matched)


def plot_comsol_case(
    *,
    model: ParametricPINN,
    device: torch.device,
    dtype: torch.dtype,
    x_m: np.ndarray,
    comsol_by_time: dict[float, np.ndarray],
    u_case: tuple[float, float, float, float],
    out_png: Path,
    x_star: np.ndarray | None = None,
) -> float:
    if x_star is None:
        x_star = pde_collocation_x_star_1d()
    n_x = x_star.size
    x_t = torch.tensor(x_star.reshape(-1, 1), dtype=dtype, device=device)
    branch = branch_tensor_from_u_case(u_case, n_x, device=device, dtype=dtype)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    pde_lw = 1.0
    pde_alpha = 1.0
    pde_ylim = (-0.5, 0.5)
    fig, (ax, ax_pde) = plt.subplots(
        2,
        1,
        figsize=(8, 4),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06},
        constrained_layout=True,
    )
    fig.patch.set_facecolor("none")
    for a in (ax, ax_pde):
        a.set_facecolor("none")
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    ax.plot([], [], linewidth=2, linestyle="-", color="black", label="PINN")
    ax.plot([], [], linewidth=2, linestyle="--", color="black", label="COMSOL")
    ax_pde.plot(
        [],
        [],
        linewidth=pde_lw,
        linestyle="-",
        color="gray",
        alpha=pde_alpha,
        label=r"PDE residual",
    )

    matched = _match_comsol_times(comsol_by_time, COMSOL_TIMES_DAYS)
    model.eval()
    l2_sum = 0.0
    for idx, (t_days, c_comsol) in enumerate(matched):
        t_star = t_days / T_MAX
        t_t = torch.full((n_x, 1), t_star, dtype=dtype, device=device)
        with torch.no_grad():
            c_pred = model(x_t, t_t, branch).cpu().numpy().flatten()
        c_ref = comsol_c_star_on_x_star(x_star, x_m, c_comsol)
        l2_sum += _l2_rel(c_pred, c_ref)
        color = colors[idx % len(colors)]
        ax.plot(x_star, c_pred, linewidth=2, linestyle="-", color=color)
        ax.plot(x_star, c_ref, linewidth=2, linestyle="--", color=color, alpha=0.7)
        ax.plot(
            [],
            [],
            marker="s",
            markersize=7,
            linestyle="None",
            color=color,
            label=rf"$t$={t_days:.0f} d",
        )
        with torch.enable_grad():
            r_pde = _pde_residual_1d(
                model,
                x_star,
                t_star,
                u_case,
                device=device,
                dtype=dtype,
            )
        ax_pde.plot(
            x_star,
            r_pde,
            linewidth=pde_lw,
            linestyle="-",
            color=color,
            alpha=pde_alpha,
        )

    mean_l2 = l2_sum / len(matched)
    u1, u2, u3, u4 = u_case
    ax.set_title(rf"$u=({u1:g},{u2:g},{u3:g},{u4:g})$ m/d, mean rel. $L_2$={mean_l2:.3e}")
    ax.set_ylabel(r"$C^*$")
    ax_pde.set_xlabel(r"$x^*$")
    ax_pde.set_ylabel(r"PDE residual")
    ax_pde.set_ylim(*pde_ylim)
    _apply_xstar_ticks_x(ax_pde)
    _grid_x_only(ax)
    _grid_x_only(ax_pde)
    ax.tick_params(labelbottom=False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_pde.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return mean_l2


def validate_against_comsol(
    model: ParametricPINN,
    device: torch.device,
    dtype: torch.dtype,
    *,
    data_file: Path | None = None,
    out_dir: Path | None = None,
    save_plots: bool = True,
) -> list[dict[str, object]]:
    if data_file is None:
        data_file = COMSOL_DATA_PATH
    if out_dir is None:
        out_dir = COMSOL_VALIDATION_DIR
    if not data_file.is_file():
        raise FileNotFoundError(f"COMSOL data not found: {data_file}")

    u_cases = list_parameter_combos(data_file)
    x_star_val = pde_collocation_x_star_1d()
    print(
        f"COMSOL validation: {len(u_cases)} media -> {out_dir}  "
        f"(x* collocation n={x_star_val.size})"
    )

    rows: list[dict[str, object]] = []
    for u_case in tqdm(u_cases, desc="COMSOL vs PINN"):
        x_m, comsol_by_time = load_case(data_file, u_case)
        out_png = out_dir / f"compare_comsol_pinn_{u_case_tag(u_case)}.png"
        if save_plots:
            mean_l2 = plot_comsol_case(
                model=model,
                device=device,
                dtype=dtype,
                x_m=x_m,
                comsol_by_time=comsol_by_time,
                u_case=u_case,
                out_png=out_png,
                x_star=x_star_val,
            )
            plot_path = str(out_png)
        else:
            mean_l2 = comsol_case_mean_l2(
                model=model,
                device=device,
                dtype=dtype,
                x_m=x_m,
                comsol_by_time=comsol_by_time,
                u_case=u_case,
                x_star=x_star_val,
            )
            plot_path = ""
        rows.append(
            {
                "u1": u_case[0],
                "u2": u_case[1],
                "u3": u_case[2],
                "u4": u_case[3],
                "mean_rel_l2": mean_l2,
                "plot": plot_path,
            }
        )

    summary_path = out_dir / "comsol_validation_summary.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["u1", "u2", "u3", "u4", "mean_rel_l2", "plot"]
        )
        writer.writeheader()
        writer.writerows(rows)

    l2_vals = np.array([float(r["mean_rel_l2"]) for r in rows], dtype=np.float64)
    print(
        f"COMSOL validation summary: n={len(l2_vals)}  "
        f"mean={l2_vals.mean():.6e}  max={l2_vals.max():.6e}  min={l2_vals.min():.6e}"
    )
    print(f"Wrote {summary_path}")
    return rows


def build_collocation_tensors(
    device: torch.device,
    dtype: torch.dtype,
    u_cases: np.ndarray,
):
    tf = float(T_MAX / T_MAX)

    x_1d = np.linspace(0.0, 1.0, mesh_nx_pde)
    t_1d = np.linspace(0.0, tf, mesh_nt_pde)
    (
        x_bulk_np,
        t_bulk_np,
        u_bulk_np,
        u1_bulk_np,
        u2_bulk_np,
        u3_bulk_np,
    ) = _pde_collocation_from_u_cases(x_1d, t_1d, u_cases)

    x_if_1d = _interface_band_x_1d()
    (
        x_if_np,
        t_if_np,
        u_if_np,
        u1_if_np,
        _u2_if_np,
        _u3_if_np,
    ) = _pde_collocation_from_u_cases(x_if_1d, t_1d, u_cases)

    x_star_pde_np = np.concatenate([x_bulk_np, x_if_np])
    t_star_pde_np = np.concatenate([t_bulk_np, t_if_np])
    branch_pde_np = np.concatenate([u_bulk_np, u_if_np])
    u1_pde_np = np.concatenate([u1_bulk_np, u1_if_np])
    u2_pde_np = np.concatenate([u2_bulk_np, _u2_if_np])
    u3_pde_np = np.concatenate([u3_bulk_np, _u3_if_np])

    n_bulk = x_bulk_np.size
    n_interface = x_if_np.size

    zone_pde_np = zone_index_xstar_np(x_star_pde_np, l_m=L)
    pde_colors = [f"C{int(i) % n_cycle_colors}" for i in zone_pde_np]

    n_u = u_cases.shape[0]
    x_ic_1d = np.linspace(0.0, 1.0, mesh_ic_nx)
    gxi, gui = np.meshgrid(x_ic_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    x_star_ic_np = gxi.reshape(-1)
    t_star_ic_np = np.zeros_like(x_star_ic_np)
    branch_ic_np = u_cases[gui.reshape(-1)]

    t_bc_1d = np.linspace(0.0, tf, mesh_bc_nt)
    gtb, gub = np.meshgrid(t_bc_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    t_star_inlet_np = gtb.reshape(-1)
    branch_in_np = u_cases[gub.reshape(-1)]
    x_star_inlet_np = np.zeros_like(t_star_inlet_np)
    x_star_outlet_np = np.ones_like(t_star_inlet_np)
    t_star_outlet_np = t_star_inlet_np.copy()
    branch_out_np = branch_in_np.copy()

    target_tail = np.array([0.03, 0.03, 0.03], dtype=np.float64)
    i_ref = int(np.argmin(np.linalg.norm(u_cases[:, 1:] - target_tail, axis=1)))
    u_ref = u_cases[i_ref]
    slice_mask = np.all(
        np.isclose(branch_pde_np, u_ref, rtol=0.0, atol=1e-12), axis=1
    )
    if not np.any(slice_mask):
        slice_mask = np.ones_like(x_star_pde_np, dtype=bool)

    tensors: dict[str, torch.Tensor] = {
        "x_pde": torch.tensor(
            x_star_pde_np.reshape(-1, 1), dtype=dtype, device=device, requires_grad=True
        ),
        "t_pde": torch.tensor(
            t_star_pde_np.reshape(-1, 1), dtype=dtype, device=device, requires_grad=True
        ),
        "branch_pde": torch.tensor(
            branch_cfl_from_u(branch_pde_np), dtype=dtype, device=device
        ),
        "u_pde": torch.tensor(branch_pde_np, dtype=dtype, device=device),
        "x_ic": torch.tensor(x_star_ic_np.reshape(-1, 1), dtype=dtype, device=device),
        "t_ic": torch.tensor(t_star_ic_np.reshape(-1, 1), dtype=dtype, device=device),
        "branch_ic": torch.tensor(
            branch_cfl_from_u(branch_ic_np), dtype=dtype, device=device
        ),
        "x_in": torch.tensor(x_star_inlet_np.reshape(-1, 1), dtype=dtype, device=device),
        "t_in": torch.tensor(t_star_inlet_np.reshape(-1, 1), dtype=dtype, device=device),
        "branch_in": torch.tensor(
            branch_cfl_from_u(branch_in_np), dtype=dtype, device=device
        ),
        "x_out": torch.tensor(x_star_outlet_np.reshape(-1, 1), dtype=dtype, device=device),
        "t_out": torch.tensor(t_star_outlet_np.reshape(-1, 1), dtype=dtype, device=device),
        "branch_out": torch.tensor(
            branch_cfl_from_u(branch_out_np), dtype=dtype, device=device
        ),
    }

    plot_data = {
        "x_star_pde_np": x_star_pde_np,
        "t_star_pde_np": t_star_pde_np,
        "u1_pde_np": u1_pde_np,
        "pde_colors": pde_colors,
        "slice_mask": slice_mask,
        "u_ref_case": u_ref,
        "n_pde_bulk": n_bulk,
        "n_pde_interface": n_interface,
        "n_pde": x_star_pde_np.size,
    }
    return tensors, plot_data


def compute_physics_loss(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, tuple[float, ...]]:
    c_pde = model(tensors["x_pde"], tensors["t_pde"], tensors["branch_pde"])
    dC_dt = gradients(c_pde, tensors["t_pde"])
    dC_dx = gradients(c_pde, tensors["x_pde"])
    d2C_dx2 = gradients(dC_dx, tensors["x_pde"])
    cfl_local = piecewise_cfl_from_branch(
        tensors["x_pde"], tensors["u_pde"], l_m=L, t_max_d=T_MAX
    )
    residual = dC_dt + cfl_local * dC_dx - PE * d2C_dx2
    pde_loss = torch.mean(residual**2)
    ic_loss = torch.mean(
        (model(tensors["x_ic"], tensors["t_ic"], tensors["branch_ic"]) - 0.0) ** 2
    )
    inlet_loss = torch.mean(
        (model(tensors["x_in"], tensors["t_in"], tensors["branch_in"]) - 1.0) ** 2
    )
    outlet_loss = torch.mean(
        (model(tensors["x_out"], tensors["t_out"], tensors["branch_out"]) - 0.0) ** 2
    )

    total_loss = (
        weight_pde * pde_loss
        + weight_ic * ic_loss
        + weight_inlet_bc * inlet_loss
        + weight_outlet_bc * outlet_loss
    )
    metrics = (
        total_loss.item(),
        pde_loss.item(),
        ic_loss.item(),
        inlet_loss.item(),
        outlet_loss.item(),
    )
    return total_loss, metrics


def _loss_improved(current: float, best: float, *, rtol: float, atol: float) -> bool:
    if not np.isfinite(best):
        return True
    margin = atol + rtol * max(abs(best), 1.0)
    return current < best - margin


def _train_lbfgs(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
) -> tuple[list[list[float]], dict[str, object]]:
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=lr_lbfgs,
        max_iter=lbfgs_max_iter,
        history_size=lbfgs_history_size,
        line_search_fn="strong_wolfe",
    )
    print(optimizer)
    if early_stop_patience > 0:
        stop_rtol = 1e-12 if torch_dtype == torch.float64 else 1e-8
        print(
            f"Early stopping: patience={early_stop_patience} L-BFGS steps "
            f"(no total-loss improvement, rtol={stop_rtol:g})"
        )
    else:
        stop_rtol = 0.0

    history: list[list[float]] = []
    best_loss = float("inf")
    stale_epochs = 0
    early_stopped = False

    grad_evals = 0

    def closure():
        nonlocal grad_evals
        grad_evals += 1
        optimizer.zero_grad(set_to_none=True)
        total_loss, metrics = compute_physics_loss(model, tensors)
        total_loss.backward()
        closure.latest = metrics
        return total_loss

    t_bar = trange(
        num_epochs_lbfgs,
        desc="L-BFGS",
        bar_format=(
            "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
            "[{remaining} > {elapsed}]"
        ),
    )
    for epoch in t_bar:
        model.train()
        optimizer.step(closure)
        history.append(list(closure.latest))
        total_loss = float(closure.latest[0])
        if _loss_improved(total_loss, best_loss, rtol=stop_rtol, atol=0.0):
            best_loss = total_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
            if early_stop_patience > 0 and stale_epochs >= early_stop_patience:
                early_stopped = True
                t_bar.set_postfix_str("early stop", refresh=False)
                print(
                    f"\nEarly stopping at L-BFGS step {epoch + 1}/{num_epochs_lbfgs}: "
                    f"total loss unchanged for {early_stop_patience} steps "
                    f"(best={best_loss:.6e})."
                )
                break
    t_bar.close()

    summary: dict[str, object] = {
        "num_epochs_lbfgs_requested": num_epochs_lbfgs,
        "num_epochs_lbfgs_actual": len(history),
        "lbfgs_max_iter": lbfgs_max_iter,
        "lbfgs_history_size": lbfgs_history_size,
        "early_stop_patience": early_stop_patience,
        "early_stopped": early_stopped,
        "lbfgs_gradient_evals": grad_evals,
        "best_total_loss": best_loss,
    }
    return history, summary


def _train_soap(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
) -> tuple[list[list[float]], dict[str, object]]:
    """SOAP on the full collocation batch (same loop and stopping rule as the PINO script)."""
    optimizer = SOAP(
        model.parameters(),
        lr=soap_lr,
        betas=soap_betas,
        weight_decay=soap_weight_decay,
        precondition_frequency=soap_precond_freq,
    )
    print(
        f"SOAP(lr={soap_lr:g}, betas={soap_betas}, weight_decay={soap_weight_decay:g}, "
        f"precond_freq={soap_precond_freq})  epoch_budget={num_epochs_soap}"
    )
    if early_stop_patience > 0:
        stop_rtol = 1e-12 if torch_dtype == torch.float64 else 1e-8
        print(
            f"SOAP early stopping: patience={early_stop_patience} steps "
            f"(no total-loss improvement, rtol={stop_rtol:g})"
        )
    else:
        stop_rtol = 0.0

    history: list[list[float]] = []
    best_loss = float("inf")
    stale_epochs = 0
    early_stopped = False

    t_bar = trange(
        num_epochs_soap,
        desc="SOAP",
        bar_format=(
            "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
            "[{remaining} > {elapsed}]"
        ),
    )
    for epoch in t_bar:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, metrics = compute_physics_loss(model, tensors)
        total_loss.backward()
        optimizer.step()
        history.append(list(metrics))
        total_loss_val = float(metrics[0])
        if _loss_improved(total_loss_val, best_loss, rtol=stop_rtol, atol=0.0):
            best_loss = total_loss_val
            stale_epochs = 0
        else:
            stale_epochs += 1
            if early_stop_patience > 0 and stale_epochs >= early_stop_patience:
                early_stopped = True
                t_bar.set_postfix_str("early stop", refresh=False)
                print(
                    f"\nSOAP early stopping at step {epoch + 1}/{num_epochs_soap}: "
                    f"total loss unchanged for {early_stop_patience} steps "
                    f"(best={best_loss:.6e})."
                )
                break
    t_bar.close()

    summary: dict[str, object] = {
        "num_epochs_soap_requested": num_epochs_soap,
        "num_epochs_soap_actual": len(history),
        "soap_lr": soap_lr,
        "soap_betas": list(soap_betas),
        "soap_weight_decay": soap_weight_decay,
        "soap_precond_freq": soap_precond_freq,
        "soap_gradient_evals": len(history),
        "early_stop_patience": early_stop_patience,
        "soap_early_stopped": early_stopped,
        "early_stopped": early_stopped,
        "best_total_loss_soap": best_loss,
        "best_total_loss": best_loss,
    }
    return history, summary


def train_model(
    model: nn.Module,
    device: torch.device,
    tensors: dict[str, torch.Tensor],
) -> tuple[list[list[float]], dict[str, object]]:
    """Train with the configured optimizer on the full collocation batch."""
    del device
    if optimizer_mode == "soap":
        history, summary = _train_soap(model, tensors)
    else:
        history, summary = _train_lbfgs(model, tensors)
    summary["optimizer"] = optimizer_mode
    return history, summary


def write_loss_history(history: list[list[float]]) -> Path:
    """One row per optimizer step: total, PDE, initial, inlet and outlet losses."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "loss_history.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("step,total,pde,ic,inlet,outlet\n")
        for step, row in enumerate(history, start=1):
            f.write(f"{step}," + ",".join(f"{v:.6e}" for v in row) + "\n")
    return path


def plot_collocation_points(plot_data: dict, *, n_train_media: int) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ms = collocation_scatter_ms

    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    sm = plot_data["slice_mask"]
    axes2[0].scatter(
        plot_data["x_star_pde_np"][sm],
        plot_data["t_star_pde_np"][sm],
        c=[plot_data["pde_colors"][i] for i in np.where(sm)[0]],
        s=ms,
        alpha=0.6,
    )
    u_ref = plot_data["u_ref_case"]
    axes2[0].set_title(
        rf"PDE: $x^*$ vs $t^*$ (one medium), "
        rf"$u=({u_ref[0]:g},{u_ref[1]:g},{u_ref[2]:g},{u_ref[3]:g})$ m/d"
    )
    axes2[0].set_xlabel(r"$x^*$")
    axes2[0].set_ylabel(r"$t^* = t/T_{\max}$")
    _apply_xstar_ticks_x(axes2[0], pad=collocation_xstar_axis_pad)
    _grid_x_only(axes2[0])
    axes2[1].scatter(
        plot_data["u1_pde_np"][sm],
        plot_data["x_star_pde_np"][sm],
        c=[plot_data["pde_colors"][i] for i in np.where(sm)[0]],
        s=ms,
        alpha=0.6,
    )
    axes2[1].set_xlabel(r"$u_1$ (m/d)")
    axes2[1].set_ylabel(r"$x^*$")
    axes2[1].set_title(r"Parameter slice: $u_1$ vs $x^*$ (color by zone)")
    _apply_xstar_ticks_y(axes2[1], pad=collocation_xstar_axis_pad)
    _grid_x_only(axes2[1])
    fig2.suptitle(
        f"Training collocation ({n_train_media} media, one slice shown)",
        fontsize=14,
    )
    coll_path = RESULTS_DIR / f"{ARTIFACT_PREFIX}_collocation_points.png"
    plt.savefig(coll_path, bbox_inches="tight")
    plt.close(fig2)
    return coll_path


def plot_training_figures(
    model: ParametricPINN,
    device: torch.device,
    dtype: torch.dtype,
    history: list[list[float]],
) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    x_plot = np.linspace(0.0, x_plot_max_star, num_spatial_points, dtype=np.float64)
    x_plot_t = torch.tensor(x_plot.reshape(-1, 1), dtype=dtype, device=device)
    n_panels = len(PLOT_U_CASES)
    nrows = int(np.ceil(n_panels / 2))
    ncols = 2 if n_panels > 1 else 1
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(12, 4 * nrows), constrained_layout=True
    )
    axes_arr = np.array(axes).reshape(-1)
    colors_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    model.eval()
    for idx, u_case in enumerate(PLOT_U_CASES):
        ax = axes_arr[idx]
        u1, u2, u3, u4 = u_case
        branch_eval = branch_tensor_from_u_case(
            (u1, u2, u3, u4), len(x_plot), device=device, dtype=dtype
        )
        for j, t_star in enumerate(times_tstar):
            color = colors_cycle[j % len(colors_cycle)]
            t_t = torch.full((len(x_plot), 1), float(t_star), dtype=dtype, device=device)
            with torch.no_grad():
                c_pred = model(x_plot_t, t_t, branch_eval).cpu().numpy().flatten()
            ax.plot(x_plot, c_pred, linewidth=2, linestyle="-", color=color)
        ax.set_title(rf"$u=({u1:g},{u2:g},{u3:g},{u4:g})$ m/d")
        ax.set_xlim(0.0, x_plot_max_star)
        ax.set_xlabel(r"$x^*$")
        ax.set_ylabel(r"$C^*$")
        ax.grid(True, alpha=0.3)
        for j, t_star in enumerate(times_tstar):
            color = colors_cycle[j % len(colors_cycle)]
            ax.plot(
                [],
                [],
                marker="s",
                markersize=7,
                linestyle="None",
                color=color,
                label=rf"$t^*$={t_star:g}",
            )
        ax.plot([], [], linewidth=2, linestyle="-", color="black", label="PINN")
        legend = ax.legend(loc="upper right", fontsize=8, frameon=False)
        for text in legend.get_texts():
            text.set_color("black")
            text.set_alpha(1.0)

    for k in range(len(PLOT_U_CASES), len(axes_arr)):
        axes_arr[k].axis("off")
    fig.suptitle("Heterogeneous parametric PINN: concentration profiles", fontsize=14)
    conc_path = RESULTS_DIR / f"{ARTIFACT_PREFIX}_concentration.png"
    plt.savefig(conc_path, bbox_inches="tight")
    plt.close(fig)

    fig3, ax3 = plt.subplots(figsize=(8, 6), constrained_layout=True)
    epochs = np.arange(1, len(history) + 1)
    h = np.array(history, dtype=np.float64)
    ax3.plot(epochs, h[:, 0], color="black", linewidth=1.6, label="Total")
    ax3.plot(epochs, h[:, 1], color="goldenrod", linewidth=1.0, alpha=0.85, label="PDE")
    ax3.plot(epochs, h[:, 2], color="gray", linewidth=1.0, alpha=0.6, label="IC")
    ax3.plot(epochs, h[:, 3], color="purple", linewidth=1.0, alpha=0.75, label="Inlet")
    ax3.plot(epochs, h[:, 4], color="crimson", linewidth=1.0, alpha=0.75, label="Outlet")
    ax3.set_yscale("log")
    ax3.set_xlabel("SOAP step" if optimizer_mode == "soap" else "L-BFGS step")
    ax3.set_ylabel("Loss")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="best", fontsize=9, frameon=False)
    loss_path = RESULTS_DIR / f"{ARTIFACT_PREFIX}_loss.png"
    plt.savefig(loss_path, bbox_inches="tight")
    plt.close(fig3)
    return conc_path, loss_path


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Physics-informed heterogeneous parametric PINN: train and COMSOL validation."
    )
    parser.add_argument(
        "--design",
        choices=["capacity", "lhc", "maximin", "anchored"],
        default=None,
        help="Training-parameter design (batch mode).",
    )
    parser.add_argument(
        "--n-train",
        type=int,
        default=None,
        help="Number of LHC training tuples for lhc/maximin/anchored (default 500 in batch mode).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Results subfolder relative to this script, e.g. results/exp_J_..._pinn.",
    )
    parser.add_argument(
        "--skip-validation-plots",
        action="store_true",
        help="Write comsol_validation_summary.csv only; skip per-case PNGs.",
    )
    parser.add_argument(
        "--reload-train-cases",
        action="store_true",
        help="Regenerate train_u_cases.csv even if it already exists.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Load checkpoint and run COMSOL validation (with plots unless --skip-validation-plots).",
    )
    parser.add_argument(
        "--n-corner-anchors",
        type=int,
        default=None,
        help="Boundary anchor count for anchored design (default 16 cube corners).",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default=None,
        help="Torch floating-point dtype (default float64).",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Stop L-BFGS after N steps with no total-loss improvement (0 = run all "
            "num_epochs_lbfgs steps)."
        ),
    )
    parser.add_argument(
        "--lr-lbfgs",
        type=float,
        default=None,
        help="L-BFGS learning rate (default 0.1).",
    )
    parser.add_argument(
        "--lbfgs-max-iter",
        type=int,
        default=None,
        metavar="N",
        help="PyTorch LBFGS max_iter per outer step (default 20).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        metavar="N",
        help="L-BFGS outer steps (num_epochs_lbfgs, default 1000).",
    )
    parser.add_argument(
        "--lbfgs-history-size",
        type=int,
        default=None,
        metavar="N",
        help="PyTorch LBFGS history_size (default 50).",
    )
    parser.add_argument(
        "--optimizer",
        choices=["lbfgs", "soap"],
        default=None,
        help="Training optimizer (default lbfgs).",
    )
    parser.add_argument(
        "--soap-epochs",
        type=int,
        default=None,
        metavar="N",
        help="Maximum SOAP steps (default 25000; early stopping still applies).",
    )
    parser.add_argument(
        "--soap-lr",
        type=float,
        default=None,
        help="SOAP learning rate (default 3e-3).",
    )
    parser.add_argument(
        "--soap-betas",
        type=str,
        default=None,
        metavar="B1,B2",
        help="SOAP Adam betas (default 0.95,0.95).",
    )
    parser.add_argument(
        "--soap-weight-decay",
        type=float,
        default=None,
        help="SOAP weight decay (default 0.01).",
    )
    parser.add_argument(
        "--soap-precond-freq",
        type=int,
        default=None,
        metavar="N",
        help="SOAP preconditioner update frequency (default 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for the training media and torch/numpy (default 1234567).",
    )
    return parser.parse_args()


def _parse_float_pair(text: str) -> tuple[float, float]:
    parts = [s.strip() for s in text.split(",") if s.strip()]
    if len(parts) != 2:
        raise ValueError("betas must be two comma-separated floats")
    return float(parts[0]), float(parts[1])


def _load_run_meta_for_validate() -> bool:
    meta_path = RESULTS_DIR / "run_meta.json"
    if not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    arch = meta.get("pinn_architecture")
    if not arch:
        return False
    global pinn_architecture, torch_dtype, lr_lbfgs, lbfgs_max_iter, early_stop_patience
    pinn_architecture = list(arch)
    dtype_name = str(meta.get("dtype", "float64"))
    torch_dtype = torch.float64 if dtype_name == "float64" else torch.float32
    if "lr_lbfgs" in meta:
        lr_lbfgs = float(meta["lr_lbfgs"])
    if "lbfgs_max_iter" in meta:
        lbfgs_max_iter = int(meta["lbfgs_max_iter"])
    if "early_stop_patience" in meta:
        early_stop_patience = int(meta["early_stop_patience"])
    return True


def apply_cli(args: argparse.Namespace) -> None:
    global RESULTS_DIR, COMSOL_VALIDATION_DIR, MODEL_PATH, U_TRAIN_CASES_PATH
    global train_design, n_train_requested, n_corner_anchors, skip_validation_plots
    global batch_mode, reload_lhc_train_cases, run_training, validate_only
    global torch_dtype, early_stop_patience, lr_lbfgs, lbfgs_max_iter, num_epochs_lbfgs
    global lbfgs_history_size, optimizer_mode, num_epochs_soap, soap_lr, soap_betas
    global soap_weight_decay, soap_precond_freq, seed

    if args.reload_train_cases:
        reload_lhc_train_cases = True

    if args.skip_validation_plots:
        skip_validation_plots = True

    if args.validate_only:
        validate_only = True
        run_training = False
        if not args.skip_validation_plots:
            skip_validation_plots = False

    if args.design is not None:
        train_design = args.design  # type: ignore[assignment]
        if train_design == "capacity":
            n_train_requested = 81
        elif args.n_train is not None:
            n_train_requested = args.n_train
        else:
            n_train_requested = 500
    elif args.n_train is not None:
        n_train_requested = args.n_train

    if args.n_corner_anchors is not None:
        n_corner_anchors = args.n_corner_anchors

    if args.design is not None or args.out_dir is not None:
        batch_mode = True

    if args.out_dir is not None:
        RESULTS_DIR = _PINN_DIR / args.out_dir
    else:
        RESULTS_DIR = _PINN_DIR / "results"

    MODEL_PATH = RESULTS_DIR / f"{ARTIFACT_PREFIX}_model.pt"

    if args.validate_only:
        _load_run_meta_for_validate()

    if args.dtype is not None:
        torch_dtype = torch.float64 if args.dtype == "float64" else torch.float32

    if args.early_stop_patience is not None:
        early_stop_patience = args.early_stop_patience

    if args.lr_lbfgs is not None:
        lr_lbfgs = args.lr_lbfgs

    if args.lbfgs_max_iter is not None:
        lbfgs_max_iter = args.lbfgs_max_iter

    if args.epochs is not None:
        num_epochs_lbfgs = args.epochs

    if args.lbfgs_history_size is not None:
        lbfgs_history_size = args.lbfgs_history_size

    if args.optimizer is not None:
        optimizer_mode = args.optimizer

    if args.soap_epochs is not None:
        num_epochs_soap = args.soap_epochs

    if args.soap_lr is not None:
        soap_lr = args.soap_lr

    if args.soap_betas is not None:
        soap_betas = _parse_float_pair(args.soap_betas)

    if args.soap_weight_decay is not None:
        soap_weight_decay = args.soap_weight_decay

    if args.soap_precond_freq is not None:
        soap_precond_freq = args.soap_precond_freq

    if args.seed is not None:
        seed = args.seed

    if optimizer_mode == "soap":
        num_epochs_lbfgs = 0

    if batch_mode:
        U_TRAIN_CASES_PATH = RESULTS_DIR / "train_u_cases.csv"
        if skip_validation_plots:
            COMSOL_VALIDATION_DIR = RESULTS_DIR
        else:
            COMSOL_VALIDATION_DIR = RESULTS_DIR / "comsol_validation"
    else:
        COMSOL_VALIDATION_DIR = RESULTS_DIR / "comsol_validation"
        U_TRAIN_CASES_PATH = RESULTS_DIR / f"lhc_train_u{N_LHC_TRAIN}.csv"


def _rel_out_dir() -> str:
    try:
        return str(RESULTS_DIR.relative_to(_PINN_DIR))
    except ValueError:
        return str(RESULTS_DIR)


def _validation_summary(
    validation_rows: list[dict[str, object]] | None,
) -> dict[str, float]:
    if not validation_rows:
        return {}
    l2_vals = np.array(
        [float(r["mean_rel_l2"]) for r in validation_rows], dtype=np.float64
    )
    return {
        "mean_rel_l2": float(l2_vals.mean()),
        "max_rel_l2": float(l2_vals.max()),
        "min_rel_l2": float(l2_vals.min()),
    }


def write_run_meta(
    *,
    wall_clock_s: float,
    n_train_actual: int,
    validation_rows: list[dict[str, object]] | None,
    training_summary: dict[str, object] | None = None,
    train_wall_clock_s: float | None = None,
    validation_wall_clock_s: float | None = None,
    device_type: str | None = None,
    device_name: str | None = None,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = RESULTS_DIR / "run_meta.json"
    if validate_only and meta_path.is_file():
        # Re-scoring an existing run: keep its training record, update only the scores.
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.update(_validation_summary(validation_rows))
        if validation_wall_clock_s is not None:
            meta["validation_wall_clock_s"] = round(validation_wall_clock_s, 3)
        meta["last_validate_only_wall_clock_s"] = round(wall_clock_s, 3)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta_path

    meta: dict[str, object] = {
        "model_type": "parametric_pinn",
        "pinn_architecture": pinn_architecture,
        "design": train_design,
        "n_train": n_train_requested,
        "n_train_actual": n_train_actual,
        "n_corner_anchors": n_corner_anchors if train_design == "anchored" else None,
        "seed": seed,
        "dtype": str(torch_dtype).replace("torch.", ""),
        "num_epochs_lbfgs_requested": num_epochs_lbfgs,
        "early_stop_patience": early_stop_patience,
        "lr_lbfgs": lr_lbfgs,
        "lbfgs_max_iter": lbfgs_max_iter,
        "lbfgs_history_size": lbfgs_history_size,
        "optimizer": optimizer_mode,
        "wall_clock_s": round(wall_clock_s, 3),
        "out_dir": _rel_out_dir(),
    }
    if optimizer_mode == "soap":
        meta["num_epochs_soap_requested"] = num_epochs_soap
        meta["soap_lr"] = soap_lr
        meta["soap_betas"] = list(soap_betas)
        meta["soap_weight_decay"] = soap_weight_decay
        meta["soap_precond_freq"] = soap_precond_freq
    if device_type is not None:
        meta["device_type"] = device_type
    if device_name is not None:
        meta["device_name"] = device_name
    if train_wall_clock_s is not None:
        meta["train_wall_clock_s"] = round(train_wall_clock_s, 3)
    if validation_wall_clock_s is not None:
        meta["validation_wall_clock_s"] = round(validation_wall_clock_s, 3)
    if training_summary:
        meta.update(training_summary)
    if validation_rows:
        l2_vals = np.array(
            [float(r["mean_rel_l2"]) for r in validation_rows], dtype=np.float64
        )
        meta["mean_rel_l2"] = float(l2_vals.mean())
        meta["max_rel_l2"] = float(l2_vals.max())
        meta["min_rel_l2"] = float(l2_vals.min())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = RESULTS_DIR / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta_path


def main() -> None:
    global reload_lhc_train_cases

    args = parse_cli()
    apply_cli(args)

    t_start = time.perf_counter()
    validation_rows: list[dict[str, object]] | None = None
    training_summary: dict[str, object] | None = None
    train_wall_clock_s: float | None = None
    validation_wall_clock_s: float | None = None

    torch.set_default_dtype(torch_dtype)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch_dtype
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
        print(f"Using GPU: {device_name} ({device}, dtype={dtype})")
    else:
        device_name = "cpu"
        print(f"Using CPU (CUDA not available, dtype={dtype})")

    print(f"PE (computed) = {PE:.12g}")
    print(
        f"design={train_design}  n_train_requested={n_train_requested}  "
        f"n_corner_anchors={n_corner_anchors}  batch_mode={batch_mode}"
    )
    print(f"pinn_architecture={pinn_architecture}")
    print(f"results_dir={RESULTS_DIR}")
    n_u = 0
    if validate_only:
        print(f"validate_only: loading checkpoint from {MODEL_PATH}")
    else:
        u_train = load_or_generate_train_u_cases()
        cfl_train = branch_cfl_from_u(u_train)
        n_u = u_train.shape[0]
        if train_design == "capacity":
            train_desc = f"{n_u} COMSOL grid tuples (capacity / in-sample)"
        elif train_design == "anchored":
            train_desc = (
                f"{n_train_requested} LHC + {n_corner_anchors} boundary anchors "
                f"-> {n_u} unique tuples (anchored)"
            )
        else:
            train_desc = f"{n_u} {train_design} samples in [{U_LO:g}, {U_HI:g}] m/d"
        print(f"Training: {train_desc}")
        print(f"  saved/loaded: {U_TRAIN_CASES_PATH}")
        print(f"  branch CFL range [{cfl_train.min():g}, {cfl_train.max():g}]")
        n_if_per = mesh_nx_interface_per_band * len(ZONE_INTERFACE_XSTAR)
        print(
            f"PDE mesh: bulk {mesh_nx_pde}x{mesh_nt_pde}x{n_u} + interface bands "
            f"({n_if_per} x* / band, +/-{interface_band_half_width:g} around "
            f"{ZONE_INTERFACE_XSTAR})"
        )
    print(
        f"COMSOL validation: {len(comsol_validation_u_grid())} fixed grid cases "
        f"from {COMSOL_DATA_PATH.name} -> {COMSOL_VALIDATION_DIR}"
    )
    print(
        f"run_training={run_training}  run_comsol_validation={run_comsol_validation}  "
        f"validate_only={validate_only}  skip_validation_plots={skip_validation_plots}"
    )
    if run_training and optimizer_mode == "soap":
        print(
            f"SOAP: lr={soap_lr:g}  betas={soap_betas}  "
            f"weight_decay={soap_weight_decay:g}  precond_freq={soap_precond_freq}  "
            f"max_steps={num_epochs_soap}  early_stop_patience={early_stop_patience}  "
            f"seed={seed}"
        )
    elif run_training:
        if early_stop_patience > 0:
            print(
                f"L-BFGS early stopping: patience={early_stop_patience} "
                f"(max steps={num_epochs_lbfgs})"
            )
        print(
            f"L-BFGS: lr={lr_lbfgs:g}  max_iter={lbfgs_max_iter}  "
            f"history_size={lbfgs_history_size}  outer_steps={num_epochs_lbfgs}"
        )

    model = build_parametric_pinn(pinn_architecture, activation_cls).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_params:,}")

    if run_training:
        tensors, plot_data = build_collocation_tensors(device, dtype, u_train)
        print(
            f"PDE collocation points: {plot_data['n_pde']:,} "
            f"(bulk {plot_data['n_pde_bulk']:,}, interface {plot_data['n_pde_interface']:,})"
        )
        coll_path = plot_collocation_points(plot_data, n_train_media=n_u)
        print(f"Collocation mesh plot (pre-train): {coll_path}")
        t_train0 = time.perf_counter()
        history, training_summary = train_model(model, device, tensors)
        train_wall_clock_s = time.perf_counter() - t_train0
        training_summary["train_wall_clock_s"] = round(train_wall_clock_s, 3)
        print(f"Wall-clock train: {train_wall_clock_s:.1f} s")
        print(f"Loss history: {write_loss_history(history)}")
        conc_path, loss_path = plot_training_figures(model, device, dtype, history)
        if save_model:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)
        print("Training saved:", conc_path, loss_path, MODEL_PATH)
    else:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"run_training=False but no checkpoint at {MODEL_PATH}"
            )
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
        model.eval()
        print(f"Loaded checkpoint: {MODEL_PATH}")

    if run_comsol_validation:
        t_val0 = time.perf_counter()
        validation_rows = validate_against_comsol(
            model,
            device,
            dtype,
            save_plots=not skip_validation_plots,
        )
        validation_wall_clock_s = time.perf_counter() - t_val0

    if validate_only and n_u == 0 and U_TRAIN_CASES_PATH.is_file():
        n_u = int(load_u_cases_csv(U_TRAIN_CASES_PATH).shape[0])

    if validation_rows is not None or not validate_only:
        meta_path = write_run_meta(
            wall_clock_s=time.perf_counter() - t_start,
            n_train_actual=n_u,
            validation_rows=validation_rows,
            training_summary=training_summary,
            train_wall_clock_s=train_wall_clock_s,
            validation_wall_clock_s=validation_wall_clock_s,
            device_type=device.type,
            device_name=device_name,
        )
        print(f"Run metadata: {meta_path}")


if __name__ == "__main__":
    main()
