# -*- coding: utf-8 -*-
"""
Physics-informed heterogeneous neural operator (DeepONet-style): train + COMSOL validation.

Branch encodes dimensionless zone CFL (CFL1..CFL4) with CFL_i = u_i T_max / L;
trunk maps (x*, t*). PDE residual uses physical u for piecewise CFL(x*).
PDE: dC*/dt* + CFL(x*; u1..u4) dC*/dx* - Pe d2C*/dx*^2 = 0 on four zones (20+20+20+40 m).

Edit the configuration block below, then run this file.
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
_PINO_DIR = Path(__file__).resolve().parent
for _p in (_HETERO_ROOT, _PINO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deeponet import DeepONetParametric, build_deeponet  # noqa: E402
from utils.comsol_4zones import list_parameter_combos, load_case  # noqa: E402
from utils.grf_sampling import (  # noqa: E402
    GRFTrainingBatch,
    GRF_CORR_LENGTHS_DEFAULT,
    MixedTrainConfig,
    PIECEWISE_ZONE_COUNTS_DEFAULT,
    ZONE9_BRANCH_DIM,
    branch_cfl_from_grf_sensor_u,
    branch_cfl_from_zone_case,
    comsol_4zone_branch_vector,
    default_sensor_xstar,
    interpolate_u_xstar,
    load_or_generate_grf_train_cases,
    load_grf_cases_npz,
    piecewise_u_at_xstar,
    zone_u_at_xstar,
)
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
    cfl_from_u,
    cfl_from_u_np,
    piecewise_cfl_from_branch,
    zone_index_xstar_np,
)

# =============================================================================
# Configuration
# =============================================================================
seed = 1234567
torch_dtype = torch.float32

L = L_DEFAULT
T_MAX = T_MAX_DEFAULT
PE = PE_DEFAULT

U_LO = 0.01
U_HI = 0.05
N_LHC_TRAIN = 2500
LHC_EXCLUDE_COMSOL_GRID = True
LHC_EXCLUDE_ATOL = 1e-9

sensor_count = 4
ARCH_PRESETS: dict[str, tuple[list[int], list[int]]] = {
    "default": ([sensor_count, 16, 16, 32], [2, 32, 32, 32, 32]),
    "w16": ([sensor_count, 16, 16, 16], [2, 16, 16, 16, 16]),
    "w32": ([sensor_count, 32, 32, 32], [2, 32, 32, 32, 32]),
    "dense": ([sensor_count, 64, 64, 128], [2, 64, 64, 64, 64, 128]),
    "w64": ([sensor_count, 64, 64, 64], [2, 64, 64, 64, 64]),
}
branch_architecture = ARCH_PRESETS["default"][0]
trunk_architecture = ARCH_PRESETS["default"][1]
activation_cls = nn.Tanh

num_epochs_lbfgs = 1000
lr_lbfgs = 1
lbfgs_max_iter = 1  # PyTorch LBFGS max_iter per outer step
lbfgs_history_size = 50  # PyTorch LBFGS history_size (L-BFGS memory)
num_epochs_adam = 0  # 0 = skip Adam; run L-BFGS only
lr_adam = 0.25
early_stop_patience = 0  # 0 = disabled; stop after N steps with no total-loss improvement

mesh_nx_pde = 50
mesh_nt_pde = 50
mesh_ic_nx = mesh_nx_pde
mesh_bc_nt = mesh_nt_pde

# Extra PDE points in narrow bands around zone interfaces (20, 40, 60 m -> x* 0.2, 0.4, 0.6).
interface_band_half_width = 0.025
mesh_nx_interface_per_band = 12

weight_pde = 1.0
weight_ic = 1.0
weight_inlet_bc = 1.0
weight_outlet_bc = 1.0

# IC at inlet corner x*=0, t*=0 only (None = full-domain C*(x*,0)=0).
ic_x0_t0_value: float | None = None
# With --ic-x0-t0: also enforce C*(x*,0)=0 on the domain (corner overridden to C0).
ic_zero_domain_at_t0: bool = False

save_model = True
collocation_scatter_ms = 3
collocation_xstar_axis_pad = 0.05
n_cycle_colors = 4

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

RESULTS_DIR = _PINO_DIR / "results"
COMSOL_VALIDATION_DIR = RESULTS_DIR / "comsol_validation"
MODEL_PATH = RESULTS_DIR / "pino_heterogeneous_model.pt"
U_TRAIN_CASES_PATH = RESULTS_DIR / f"lhc_train_u{N_LHC_TRAIN}.csv"

# Set by parse_cli() when the script is invoked with batch flags.
train_design: TrainDesign = "lhc"
n_train_requested = N_LHC_TRAIN
n_corner_anchors = 16
arch_preset = "default"
skip_validation_plots = False
batch_mode = False

# GRF (PINO_2) mode — set by --design grf
media_mode: str = "zone"
n_sensors_requested = 100
n_grf_requested = 300
n_piecewise_per_zones = 50
piecewise_zone_counts = PIECEWISE_ZONE_COUNTS_DEFAULT
grf_corr_lengths = GRF_CORR_LENGTHS_DEFAULT
grf_grid_n = 201
min_zone_frac: float | None = None
sensor_xstar: np.ndarray | None = None
branch_mode: str = "sensor"
n_piecewise_per_zone_list: tuple[int, ...] | None = None

optimizer_mode: str = "lbfgs"
num_epochs_soap = 4000
soap_lr = 3e-3
soap_betas = (0.95, 0.95)
soap_weight_decay = 0.01
soap_precond_freq = 100
soap_iso_compute_twin_dir: str | None = None
soap_probe_epochs = 200

# PDE points per gradient evaluation. The PDE loss is a mean over all collocation points; when the
# GPU runs out of memory, the points are split into chunks whose gradients are added up (same loss
# and gradient, only the order of the floating-point sums differs). 1 = all points at once; the
# number doubles after each out-of-memory error. --pde-chunks sets the starting value.
pde_chunks = 1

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
    """Zone CFL branch features (N, 4) from physical u (N, 4) in m/d."""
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build PDE collocation from 1D x*, t* grids and (N, 4) training velocities."""
    n_u = u_cases.shape[0]
    gx, gt, gu = np.meshgrid(x_1d, t_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    idx = gu.reshape(-1)
    branch = u_cases[idx]
    return (
        gx.reshape(-1),
        gt.reshape(-1),
        idx,
        branch,
        branch[:, 0],
        branch[:, 1],
        branch[:, 2],
    )


def _interface_band_x_1d() -> np.ndarray:
    """x* samples in bands [xi - w, xi + w] for each zone interface."""
    bands: list[np.ndarray] = []
    for xi in ZONE_INTERFACE_XSTAR:
        lo = max(0.0, float(xi) - interface_band_half_width)
        hi = min(1.0, float(xi) + interface_band_half_width)
        bands.append(np.linspace(lo, hi, mesh_nx_interface_per_band, dtype=np.float64))
    return np.concatenate(bands)


def pde_collocation_x_star_1d() -> np.ndarray:
    """Unique x* used in PDE training: bulk linspace plus interface-band points."""
    x_bulk = np.linspace(0.0, 1.0, mesh_nx_pde, dtype=np.float64)
    return np.unique(np.concatenate([x_bulk, _interface_band_x_1d()]))


def comsol_c_star_on_x_star(
    x_star: np.ndarray,
    x_m_comsol: np.ndarray,
    c_comsol: np.ndarray,
) -> np.ndarray:
    """Interpolate COMSOL C onto a target x* grid (dimensionless)."""
    x_star_comsol = x_m_comsol / L
    c_star = c_comsol / COMSOL_C_REF
    return np.interp(x_star, x_star_comsol, c_star)


def branch_cfl_vector_for_validation(
    u_case: tuple[float, float, float, float],
) -> np.ndarray:
    """Branch features for COMSOL validation (sensor CFL or zone9 encoding)."""
    if branch_mode == "zone9":
        return comsol_4zone_branch_vector(u_case, l_m=L)
    if media_mode == "grf":
        if sensor_xstar is None:
            raise RuntimeError("sensor_xstar not set for GRF validation")
        return branch_cfl_from_zone_case(u_case, sensor_xstar, l_m=L, t_max_d=T_MAX)
    physical = np.array([list(u_case)], dtype=np.float64).reshape(1, 4)
    return branch_cfl_from_u(physical).flatten()


def model_call(
    model: nn.Module,
    x_star: torch.Tensor,
    t_star: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    *,
    case_key: str,
) -> torch.Tensor:
    """Forward with amortized branch (unique rows + case index gather)."""
    return model(
        x_star,
        t_star,
        tensors["branch_unique"],
        tensors[case_key],
    )


def predict_at(
    model: nn.Module,
    x_star: torch.Tensor,
    t_star: torch.Tensor,
    u_case: tuple[float, float, float, float],
) -> torch.Tensor:
    cfl_branch = branch_cfl_vector_for_validation(u_case).reshape(1, -1)
    branch_unique = torch.tensor(
        cfl_branch, dtype=x_star.dtype, device=x_star.device
    )
    case_idx = torch.zeros(x_star.shape[0], dtype=torch.long, device=x_star.device)
    return model(x_star, t_star, branch_unique, case_idx)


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
    model: DeepONetParametric,
    x_star: np.ndarray,
    t_star: float,
    u_case: tuple[float, float, float, float],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    """PDE residual r = C_t + CFL(x*) C_x - Pe C_xx at fixed t* (same as training)."""
    n_x = x_star.size
    x_t = torch.tensor(
        x_star.reshape(-1, 1), dtype=dtype, device=device, requires_grad=True
    )
    t_t = torch.full((n_x, 1), t_star, dtype=dtype, device=device, requires_grad=True)
    c = predict_at(model, x_t, t_t, u_case)
    dC_dt = gradients(c, t_t)
    dC_dx = gradients(c, x_t)
    d2C_dx2 = gradients(dC_dx, x_t)
    if media_mode == "grf":
        u_np = zone_u_at_xstar(x_star, u_case, l_m=L)
        u_phys = torch.tensor(u_np.reshape(-1, 1), dtype=dtype, device=device)
        cfl_local = cfl_from_u(u_phys, l_m=L, t_max_d=T_MAX)
    else:
        u_phys = torch.tensor(
            np.tile(np.array(u_case, dtype=np.float64), (n_x, 1)),
            dtype=dtype,
            device=device,
        )
        cfl_local = piecewise_cfl_from_branch(x_t, u_phys, l_m=L, t_max_d=T_MAX)
    residual = dC_dt + cfl_local * dC_dx - PE * d2C_dx2
    return residual.detach().cpu().numpy().flatten()


def comsol_case_mean_l2(
    *,
    model: DeepONetParametric,
    device: torch.device,
    dtype: torch.dtype,
    x_m: np.ndarray,
    comsol_by_time: dict[float, np.ndarray],
    u_case: tuple[float, float, float, float],
    x_star: np.ndarray | None = None,
) -> float:
    """Mean relative L2 of C* vs COMSOL over the five reference times."""
    if x_star is None:
        x_star = pde_collocation_x_star_1d()
    n_x = x_star.size
    x_t = torch.tensor(x_star.reshape(-1, 1), dtype=dtype, device=device)

    l2_sum = 0.0
    matched = _match_comsol_times(comsol_by_time, COMSOL_TIMES_DAYS)
    model.eval()
    for t_days, c_comsol in matched:
        t_star = t_days / T_MAX
        t_t = torch.full((n_x, 1), t_star, dtype=dtype, device=device)
        with torch.no_grad():
            c_pred = predict_at(model, x_t, t_t, u_case).cpu().numpy().flatten()
        c_ref = comsol_c_star_on_x_star(x_star, x_m, c_comsol)
        l2_sum += _l2_rel(c_pred, c_ref)
    return l2_sum / len(matched)


def plot_comsol_case(
    *,
    model: DeepONetParametric,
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
    ax.plot([], [], linewidth=2, linestyle="-", color="black", label="PINO")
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
            c_pred = predict_at(model, x_t, t_t, u_case).cpu().numpy().flatten()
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
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        frameon=False,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return mean_l2


def validate_against_comsol(
    model: DeepONetParametric,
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
    for u_case in tqdm(u_cases, desc="COMSOL vs PINO"):
        x_m, comsol_by_time = load_case(data_file, u_case)
        out_png = out_dir / f"compare_comsol_pino_{u_case_tag(u_case)}.png"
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
        case_idx_bulk_np,
        u_bulk_np,
        u1_bulk_np,
        u2_bulk_np,
        u3_bulk_np,
    ) = _pde_collocation_from_u_cases(x_1d, t_1d, u_cases)

    x_if_1d = _interface_band_x_1d()
    (
        x_if_np,
        t_if_np,
        case_idx_if_np,
        u_if_np,
        u1_if_np,
        _u2_if_np,
        _u3_if_np,
    ) = _pde_collocation_from_u_cases(x_if_1d, t_1d, u_cases)

    x_star_pde_np = np.concatenate([x_bulk_np, x_if_np])
    t_star_pde_np = np.concatenate([t_bulk_np, t_if_np])
    case_idx_pde_np = np.concatenate([case_idx_bulk_np, case_idx_if_np])
    branch_pde_np = np.concatenate([u_bulk_np, u_if_np])
    u1_pde_np = np.concatenate([u1_bulk_np, u1_if_np])
    u2_pde_np = np.concatenate([u2_bulk_np, _u2_if_np])
    u3_pde_np = np.concatenate([u3_bulk_np, _u3_if_np])

    n_bulk = x_bulk_np.size
    n_interface = x_if_np.size
    is_interface_pde_np = np.concatenate(
        [
            np.zeros(n_bulk, dtype=bool),
            np.ones(n_interface, dtype=bool),
        ]
    )

    zone_pde_np = zone_index_xstar_np(x_star_pde_np, l_m=L)
    pde_colors = [f"C{int(i) % n_cycle_colors}" for i in zone_pde_np]

    n_u = u_cases.shape[0]
    branch_unique_np = branch_cfl_from_u(u_cases)
    x_ic_1d = np.linspace(0.0, 1.0, mesh_ic_nx)
    gxi, gui = np.meshgrid(x_ic_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    x_star_ic_np = gxi.reshape(-1)
    t_star_ic_np = np.zeros_like(x_star_ic_np)
    case_ic_np = gui.reshape(-1)
    branch_ic_np = u_cases[case_ic_np]

    t_bc_1d = np.linspace(0.0, tf, mesh_bc_nt)
    gtb, gub = np.meshgrid(t_bc_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    t_star_inlet_np = gtb.reshape(-1)
    case_bc_np = gub.reshape(-1)
    branch_in_np = u_cases[case_bc_np]
    x_star_inlet_np = np.zeros_like(t_star_inlet_np)
    x_star_outlet_np = np.ones_like(t_star_inlet_np)
    t_star_outlet_np = t_star_inlet_np.copy()
    branch_out_np = branch_in_np.copy()

    target_tail = np.array([0.03, 0.03, 0.03], dtype=np.float64)
    i_ref = int(np.argmin(np.linalg.norm(u_cases[:, 1:] - target_tail, axis=1)))
    u_ref = u_cases[i_ref]
    slice_mask = case_idx_pde_np == i_ref
    if not np.any(slice_mask):
        slice_mask = np.ones_like(x_star_pde_np, dtype=bool)

    tensors: dict[str, torch.Tensor] = {
        "branch_unique": torch.tensor(branch_unique_np, dtype=dtype, device=device),
        "case_pde": torch.tensor(case_idx_pde_np, dtype=torch.long, device=device),
        "case_ic": torch.tensor(case_ic_np, dtype=torch.long, device=device),
        "case_bc": torch.tensor(case_bc_np, dtype=torch.long, device=device),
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
        "is_interface_pde_np": is_interface_pde_np,
        "n_pde_bulk": n_bulk,
        "n_pde_interface": n_interface,
        "n_pde": x_star_pde_np.size,
    }
    return tensors, plot_data


def _pde_u_from_zone9_batch(
    x_flat: np.ndarray,
    case_idx: np.ndarray,
    batch: GRFTrainingBatch,
) -> np.ndarray:
    """Physical u at each PDE collocation point from padded zone metadata."""
    if batch.piecewise_interfaces is None or batch.piecewise_zone_u is None:
        raise RuntimeError("zone9 PDE requires piecewise_interfaces and piecewise_zone_u")
    if batch.case_n_zones is None:
        raise RuntimeError("zone9 PDE requires case_n_zones")
    u_out = np.empty(x_flat.size, dtype=np.float64)
    for i, (xi, ci) in enumerate(zip(x_flat, case_idx, strict=True)):
        k = int(batch.case_n_zones[ci])
        ifaces = batch.piecewise_interfaces[ci, : max(k - 1, 0)]
        zu = batch.piecewise_zone_u[ci, :k]
        u_out[i] = piecewise_u_at_xstar(np.array([xi]), ifaces, zu)[0]
    return u_out.reshape(-1, 1)


def _pde_collocation_from_grf_cases(
    x_1d: np.ndarray,
    t_1d: np.ndarray,
    batch: GRFTrainingBatch,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build PDE collocation from 1D x*, t* grids and GRF training batch."""
    n_u = batch.sensor_u.shape[0]
    gx, gt, gu = np.meshgrid(x_1d, t_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    case_idx = gu.reshape(-1)
    x_flat = gx.reshape(-1)
    t_flat = gt.reshape(-1)
    if branch_mode == "zone9":
        u_interp = _pde_u_from_zone9_batch(x_flat, case_idx, batch)
    else:
        grid_rows = batch.grid_u[case_idx]
        u_interp = np.empty(x_flat.size, dtype=np.float64)
        for i, (xi, row) in enumerate(zip(x_flat, grid_rows, strict=True)):
            u_interp[i] = interpolate_u_xstar(xi, batch.grid_x, row)
        u_interp = u_interp.reshape(-1, 1)
    return x_flat, t_flat, case_idx, u_interp


def build_grf_collocation_tensors(
    device: torch.device,
    dtype: torch.dtype,
    batch: GRFTrainingBatch,
):
    """Collocation tensors for GRF training (bulk PDE mesh only, no interface bands)."""
    tf = float(T_MAX / T_MAX)
    x_1d = np.linspace(0.0, 1.0, mesh_nx_pde)
    t_1d = np.linspace(0.0, tf, mesh_nt_pde)

    x_star_pde_np, t_star_pde_np, case_idx_pde, u_pde_np = _pde_collocation_from_grf_cases(
        x_1d, t_1d, batch
    )
    sensor_pde_np = batch.sensor_u[case_idx_pde]

    zone_pde_np = zone_index_xstar_np(x_star_pde_np, l_m=L)
    pde_colors = [f"C{int(i) % n_cycle_colors}" for i in zone_pde_np]

    n_u = batch.sensor_u.shape[0]
    x_ic_1d = np.linspace(0.0, 1.0, mesh_ic_nx)
    gxi, gui = np.meshgrid(x_ic_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    x_star_ic_np = gxi.reshape(-1)
    t_star_ic_np = np.zeros_like(x_star_ic_np)
    case_ic_np = gui.reshape(-1)
    sensor_ic_np = batch.sensor_u[case_ic_np]

    t_bc_1d = np.linspace(0.0, tf, mesh_bc_nt)
    gtb, gub = np.meshgrid(t_bc_1d, np.arange(n_u, dtype=np.int64), indexing="ij")
    t_star_inlet_np = gtb.reshape(-1)
    case_bc_np = gub.reshape(-1)
    sensor_bc_np = batch.sensor_u[case_bc_np]
    x_star_inlet_np = np.zeros_like(t_star_inlet_np)
    x_star_outlet_np = np.ones_like(t_star_inlet_np)
    t_star_outlet_np = t_star_inlet_np.copy()

    i_ref = 0
    slice_mask = case_idx_pde == i_ref
    if not np.any(slice_mask):
        slice_mask = np.ones_like(x_star_pde_np, dtype=bool)
    u_ref_sensors = batch.sensor_u[i_ref]
    k_show = min(4, u_ref_sensors.size)
    u_ref_display = tuple(float(v) for v in u_ref_sensors[:k_show])
    if branch_mode == "zone9":
        if batch.zone9_branch is None:
            raise RuntimeError("zone9 training batch missing zone9_branch")
        branch_unique_np = batch.zone9_branch
    else:
        branch_unique_np = branch_cfl_from_grf_sensor_u(batch.sensor_u)

    tensors: dict[str, torch.Tensor] = {
        "branch_unique": torch.tensor(branch_unique_np, dtype=dtype, device=device),
        "case_pde": torch.tensor(case_idx_pde, dtype=torch.long, device=device),
        "case_ic": torch.tensor(case_ic_np, dtype=torch.long, device=device),
        "case_bc": torch.tensor(case_bc_np, dtype=torch.long, device=device),
        "x_pde": torch.tensor(
            x_star_pde_np.reshape(-1, 1), dtype=dtype, device=device, requires_grad=True
        ),
        "t_pde": torch.tensor(
            t_star_pde_np.reshape(-1, 1), dtype=dtype, device=device, requires_grad=True
        ),
        "u_pde": torch.tensor(u_pde_np, dtype=dtype, device=device),
        "x_ic": torch.tensor(x_star_ic_np.reshape(-1, 1), dtype=dtype, device=device),
        "t_ic": torch.tensor(t_star_ic_np.reshape(-1, 1), dtype=dtype, device=device),
        "branch_ic": torch.tensor(
            branch_cfl_from_grf_sensor_u(sensor_ic_np), dtype=dtype, device=device
        ),
        "x_in": torch.tensor(x_star_inlet_np.reshape(-1, 1), dtype=dtype, device=device),
        "t_in": torch.tensor(t_star_inlet_np.reshape(-1, 1), dtype=dtype, device=device),
        "branch_in": torch.tensor(
            branch_cfl_from_grf_sensor_u(sensor_bc_np), dtype=dtype, device=device
        ),
        "x_out": torch.tensor(x_star_outlet_np.reshape(-1, 1), dtype=dtype, device=device),
        "t_out": torch.tensor(t_star_outlet_np.reshape(-1, 1), dtype=dtype, device=device),
        "branch_out": torch.tensor(
            branch_cfl_from_grf_sensor_u(sensor_bc_np), dtype=dtype, device=device
        ),
    }

    plot_data = {
        "x_star_pde_np": x_star_pde_np,
        "t_star_pde_np": t_star_pde_np,
        "u1_pde_np": sensor_pde_np[:, 0],
        "pde_colors": pde_colors,
        "slice_mask": slice_mask,
        "u_ref_case": u_ref_display,
        "is_interface_pde_np": np.zeros(x_star_pde_np.size, dtype=bool),
        "n_pde_bulk": x_star_pde_np.size,
        "n_pde_interface": 0,
        "n_pde": x_star_pde_np.size,
        "grf_mode": True,
    }
    return tensors, plot_data


def compute_physics_loss(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    use_grf_pde: bool = False,
) -> tuple[torch.Tensor, tuple[float, ...]]:
    c_pde = model_call(
        model,
        tensors["x_pde"],
        tensors["t_pde"],
        tensors,
        case_key="case_pde",
    )
    dC_dt = gradients(c_pde, tensors["t_pde"])
    dC_dx = gradients(c_pde, tensors["x_pde"])
    d2C_dx2 = gradients(dC_dx, tensors["x_pde"])
    if use_grf_pde:
        cfl_local = cfl_from_u(tensors["u_pde"], l_m=L, t_max_d=T_MAX)
    else:
        cfl_local = piecewise_cfl_from_branch(
            tensors["x_pde"], tensors["u_pde"], l_m=L, t_max_d=T_MAX
        )
    residual = dC_dt + cfl_local * dC_dx - PE * d2C_dx2
    pde_loss = torch.mean(residual**2)

    c_ic = model_call(
        model, tensors["x_ic"], tensors["t_ic"], tensors, case_key="case_ic"
    )
    c_in = model_call(
        model, tensors["x_in"], tensors["t_in"], tensors, case_key="case_bc"
    )
    c_out = model_call(
        model, tensors["x_out"], tensors["t_out"], tensors, case_key="case_bc"
    )
    if ic_x0_t0_value is not None:
        if ic_zero_domain_at_t0:
            ic_target = torch.zeros_like(c_ic)
            at_inlet_t0 = tensors["x_ic"].squeeze(-1) <= 1e-9
            ic_target = torch.where(
                at_inlet_t0.unsqueeze(-1),
                torch.full_like(c_ic, ic_x0_t0_value),
                ic_target,
            )
            ic_loss = torch.mean((c_ic - ic_target) ** 2)
        else:
            at_inlet_t0 = tensors["x_ic"].squeeze(-1) <= 1e-9
            c_ic_inlet = c_ic[at_inlet_t0]
            ic_loss = torch.mean((c_ic_inlet - ic_x0_t0_value) ** 2)
    else:
        ic_loss = torch.mean((c_ic - 0.0) ** 2)
    inlet_loss = torch.mean((c_in - 1.0) ** 2)
    outlet_loss = torch.mean((c_out - 0.0) ** 2)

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


def _boundary_losses(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Initial, inlet and outlet losses, computed as in compute_physics_loss."""
    c_ic = model_call(
        model, tensors["x_ic"], tensors["t_ic"], tensors, case_key="case_ic"
    )
    c_in = model_call(
        model, tensors["x_in"], tensors["t_in"], tensors, case_key="case_bc"
    )
    c_out = model_call(
        model, tensors["x_out"], tensors["t_out"], tensors, case_key="case_bc"
    )
    if ic_x0_t0_value is not None:
        if ic_zero_domain_at_t0:
            ic_target = torch.zeros_like(c_ic)
            at_inlet_t0 = tensors["x_ic"].squeeze(-1) <= 1e-9
            ic_target = torch.where(
                at_inlet_t0.unsqueeze(-1),
                torch.full_like(c_ic, ic_x0_t0_value),
                ic_target,
            )
            ic_loss = torch.mean((c_ic - ic_target) ** 2)
        else:
            at_inlet_t0 = tensors["x_ic"].squeeze(-1) <= 1e-9
            c_ic_inlet = c_ic[at_inlet_t0]
            ic_loss = torch.mean((c_ic_inlet - ic_x0_t0_value) ** 2)
    else:
        ic_loss = torch.mean((c_ic - 0.0) ** 2)
    inlet_loss = torch.mean((c_in - 1.0) ** 2)
    outlet_loss = torch.mean((c_out - 0.0) ** 2)
    return ic_loss, inlet_loss, outlet_loss


def _physics_loss_backward_chunked(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    use_grf_pde: bool,
    chunks: int,
) -> tuple[torch.Tensor, tuple[float, ...]]:
    """Same loss and gradient as compute_physics_loss(...) followed by .backward(), with the
    PDE points split into `chunks` contiguous parts. The PDE loss is a mean over all N points,
    so each part adds sum(residual**2) / N; its gradient is accumulated by its own backward
    pass and its graph is freed before the next part. Returns (total loss without graph, metrics)."""
    x_all = tensors["x_pde"]
    n_pts = int(x_all.shape[0])
    bounds = np.linspace(0, n_pts, chunks + 1).round().astype(np.int64)
    pde_sq_sum = torch.zeros((), dtype=x_all.dtype, device=x_all.device)
    for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        if b <= a:
            continue
        x_c = x_all[a:b].detach().requires_grad_(True)
        t_c = tensors["t_pde"][a:b].detach().requires_grad_(True)
        c_pde = model(x_c, t_c, tensors["branch_unique"], tensors["case_pde"][a:b])
        dC_dt = gradients(c_pde, t_c)
        dC_dx = gradients(c_pde, x_c)
        d2C_dx2 = gradients(dC_dx, x_c)
        if use_grf_pde:
            cfl_local = cfl_from_u(tensors["u_pde"][a:b], l_m=L, t_max_d=T_MAX)
        else:
            cfl_local = piecewise_cfl_from_branch(
                x_c, tensors["u_pde"][a:b], l_m=L, t_max_d=T_MAX
            )
        residual = dC_dt + cfl_local * dC_dx - PE * d2C_dx2
        sq_sum = torch.sum(residual**2)
        (weight_pde * (sq_sum / n_pts)).backward()
        pde_sq_sum += sq_sum.detach()
        del c_pde, dC_dt, dC_dx, d2C_dx2, cfl_local, residual, sq_sum
    pde_loss = pde_sq_sum / n_pts
    ic_loss, inlet_loss, outlet_loss = _boundary_losses(model, tensors)
    (
        weight_ic * ic_loss
        + weight_inlet_bc * inlet_loss
        + weight_outlet_bc * outlet_loss
    ).backward()
    total_loss = (
        weight_pde * pde_loss
        + weight_ic * ic_loss.detach()
        + weight_inlet_bc * inlet_loss.detach()
        + weight_outlet_bc * outlet_loss.detach()
    )
    metrics = (
        total_loss.item(),
        pde_loss.item(),
        ic_loss.item(),
        inlet_loss.item(),
        outlet_loss.item(),
    )
    return total_loss, metrics


def _loss_and_grad_once(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    use_grf_pde: bool,
    chunks: int,
) -> tuple[torch.Tensor, tuple[float, ...]]:
    if chunks <= 1:
        total_loss, metrics = compute_physics_loss(model, tensors, use_grf_pde=use_grf_pde)
        total_loss.backward()
        return total_loss, metrics
    return _physics_loss_backward_chunked(
        model, tensors, use_grf_pde=use_grf_pde, chunks=chunks
    )


def _is_out_of_memory(err: BaseException) -> bool:
    msg = str(err).lower()
    return "out of memory" in msg or "alloc_failed" in msg


def loss_and_grad(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    use_grf_pde: bool,
) -> tuple[torch.Tensor, tuple[float, ...]]:
    """Total loss and metrics, with the gradient accumulated in the parameters' .grad.

    With pde_chunks == 1 this is exactly compute_physics_loss(...) followed by .backward().
    If the GPU runs out of memory, the partial gradient is dropped, the number of chunks is
    doubled and the same loss and gradient are computed again at the same parameters, so the
    optimizer never sees the failed attempt."""
    global pde_chunks
    n_pts = int(tensors["x_pde"].shape[0])
    while True:
        try:
            return _loss_and_grad_once(
                model, tensors, use_grf_pde=use_grf_pde, chunks=pde_chunks
            )
        except RuntimeError as err:
            if not (tensors["x_pde"].is_cuda and _is_out_of_memory(err)) or pde_chunks >= n_pts:
                raise
        # Outside the except block, so the failed attempt's tensors are released.
        for prm in model.parameters():
            prm.grad = None
        tensors["x_pde"].grad = None
        tensors["t_pde"].grad = None
        torch.cuda.empty_cache()
        pde_chunks = min(pde_chunks * 2, n_pts)
        print(
            f"\nGPU out of memory: PDE points now in {pde_chunks} chunks "
            f"(about {n_pts // pde_chunks} points each); same loss and gradient.",
            flush=True,
        )


def _loss_improved(current: float, best: float, *, rtol: float, atol: float) -> bool:
    if not np.isfinite(best):
        return True
    margin = atol + rtol * max(abs(best), 1.0)
    return current < best - margin


def _read_twin_train_wall_clock_s(twin_dir: str) -> float:
    """Load train_wall_clock_s from an L-BFGS twin run_meta.json (iso-compute anchor)."""
    meta_path = (_PINO_DIR / twin_dir / "run_meta.json").resolve()
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"SOAP iso-compute twin missing run_meta.json: {meta_path}"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "train_wall_clock_s" in meta:
        return float(meta["train_wall_clock_s"])
    if "wall_clock_s" in meta:
        return float(meta["wall_clock_s"])
    raise KeyError(f"Twin run_meta has no train_wall_clock_s: {meta_path}")


def _train_soap(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    use_grf_pde: bool,
) -> tuple[list[list[float]], dict[str, object]]:
    iso_meta: dict[str, object] = {}
    target_wall_s: float | None = None
    if soap_iso_compute_twin_dir is not None:
        target_wall_s = _read_twin_train_wall_clock_s(soap_iso_compute_twin_dir)
        iso_meta["soap_iso_compute_twin_dir"] = soap_iso_compute_twin_dir
        iso_meta["soap_iso_compute_target_train_wall_s"] = round(target_wall_s, 3)
        iso_meta["soap_probe_epochs"] = soap_probe_epochs

    epoch_limit = num_epochs_soap
    if target_wall_s is not None:
        epoch_limit = max(soap_probe_epochs, 1)

    optimizer = SOAP(
        model.parameters(),
        lr=soap_lr,
        betas=soap_betas,
        weight_decay=soap_weight_decay,
        precondition_frequency=soap_precond_freq,
    )
    if target_wall_s is not None:
        print(
            f"SOAP iso-compute: twin={soap_iso_compute_twin_dir}  "
            f"target_train_wall={target_wall_s:.1f}s  probe_epochs={soap_probe_epochs}"
        )
    print(
        f"SOAP(lr={soap_lr:g}, betas={soap_betas}, weight_decay={soap_weight_decay:g}, "
        f"precond_freq={soap_precond_freq})  epoch_budget={epoch_limit}"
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
    grad_evals = 0
    probe_done = target_wall_s is None
    train_t0 = time.time()

    t_bar = tqdm(
        total=epoch_limit,
        desc="SOAP",
        bar_format=(
            "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
            "[{remaining} > {elapsed}]"
        ),
    )
    epoch = 0
    while epoch < epoch_limit:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, metrics = loss_and_grad(
            model,
            tensors,
            use_grf_pde=use_grf_pde,
        )
        optimizer.step()
        grad_evals += 1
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
                    f"\nSOAP early stopping at step {epoch + 1}/{epoch_limit}: "
                    f"total loss unchanged for {early_stop_patience} steps "
                    f"(best={best_loss:.6e})."
                )
                break

        epoch += 1
        if (
            target_wall_s is not None
            and not probe_done
            and epoch >= soap_probe_epochs
        ):
            elapsed = time.time() - train_t0
            sec_per_epoch = elapsed / epoch
            epoch_limit = max(epoch, int(target_wall_s / sec_per_epoch + 0.999))
            iso_meta["soap_probe_sec_per_epoch"] = round(sec_per_epoch, 4)
            iso_meta["soap_iso_compute_epochs_set"] = epoch_limit
            probe_done = True
            t_bar.total = epoch_limit
            t_bar.refresh()
            print(
                f"\nSOAP iso-compute calibration: {epoch} probe epochs in "
                f"{elapsed:.1f}s ({sec_per_epoch:.3f}s/epoch) -> "
                f"budget {epoch_limit} epochs (~{target_wall_s:.0f}s twin train wall)"
            )
        t_bar.update(1)
    t_bar.close()

    summary: dict[str, object] = {
        "num_epochs_soap_requested": epoch_limit,
        "num_epochs_soap_actual": len(history),
        "soap_lr": soap_lr,
        "soap_betas": list(soap_betas),
        "soap_weight_decay": soap_weight_decay,
        "soap_precond_freq": soap_precond_freq,
        "soap_gradient_evals": grad_evals,
        "early_stop_patience": early_stop_patience,
        "soap_early_stopped": early_stopped,
        "best_total_loss_soap": best_loss,
    }
    summary.update(iso_meta)
    return history, summary


def _train_lbfgs(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    use_grf_pde: bool,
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
        total_loss, metrics = loss_and_grad(
            model,
            tensors,
            use_grf_pde=use_grf_pde,
        )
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
        "best_total_loss_lbfgs": best_loss,
    }
    return history, summary


def _train_adam(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    use_grf_pde: bool,
) -> tuple[list[list[float]], dict[str, object]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_adam)
    print(f"Adam(lr={lr_adam:g})  epochs={num_epochs_adam}")
    history: list[list[float]] = []
    best_loss = float("inf")
    t_bar = trange(
        num_epochs_adam,
        desc="Adam",
        bar_format=(
            "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
            "[{remaining} > {elapsed}]"
        ),
    )
    for _epoch in t_bar:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, metrics = loss_and_grad(
            model,
            tensors,
            use_grf_pde=use_grf_pde,
        )
        optimizer.step()
        history.append(list(metrics))
        best_loss = min(best_loss, float(metrics[0]))
    t_bar.close()
    summary: dict[str, object] = {
        "num_epochs_adam_requested": num_epochs_adam,
        "num_epochs_adam_actual": len(history),
        "lr_adam": lr_adam,
        "best_total_loss_adam": best_loss,
    }
    return history, summary


def train_model(
    model: nn.Module,
    device: torch.device,
    tensors: dict[str, torch.Tensor],
    *,
    use_grf_pde: bool = False,
) -> tuple[list[list[float]], dict[str, object]]:
    history: list[list[float]] = []
    summary: dict[str, object] = {"optimizer": optimizer_mode}

    if num_epochs_adam > 0:
        adam_history, adam_summary = _train_adam(
            model, tensors, use_grf_pde=use_grf_pde
        )
        history.extend(adam_history)
        summary.update(adam_summary)

    if optimizer_mode in ("soap", "soap_lbfgs") and num_epochs_soap > 0:
        soap_history, soap_summary = _train_soap(
            model, tensors, use_grf_pde=use_grf_pde
        )
        history.extend(soap_history)
        summary.update(soap_summary)

    if optimizer_mode == "lbfgs" or (
        optimizer_mode == "soap_lbfgs" and num_epochs_lbfgs > 0
    ):
        if num_epochs_lbfgs > 0:
            lbfgs_history, lbfgs_summary = _train_lbfgs(
                model, tensors, use_grf_pde=use_grf_pde
            )
            history.extend(lbfgs_history)
            summary.update(lbfgs_summary)
            summary["best_total_loss"] = lbfgs_summary["best_total_loss_lbfgs"]
    elif optimizer_mode == "soap" and history:
        summary["best_total_loss"] = summary.get("best_total_loss_soap", float("inf"))
    elif history:
        summary["best_total_loss"] = summary.get("best_total_loss_adam", float("inf"))

    summary["pde_chunks"] = pde_chunks
    return history, summary


def plot_collocation_points(plot_data: dict, *, n_train_media: int) -> Path:
    """Write collocation mesh figure (no model / training required)."""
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
    if plot_data.get("grf_mode"):
        ref_title = (
            rf"PDE: $x^*$ vs $t^*$ (GRF case 0), "
            rf"sensor $u_1..u_{len(u_ref)}$=({', '.join(f'{v:g}' for v in u_ref)}) m/d"
        )
    else:
        ref_title = (
            rf"PDE: $x^*$ vs $t^*$ (one LHC medium), "
            rf"$u=({u_ref[0]:g},{u_ref[1]:g},{u_ref[2]:g},{u_ref[3]:g})$ m/d"
        )
    axes2[0].set_title(ref_title)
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
    coll_path = RESULTS_DIR / "pino_heterogeneous_collocation_points.png"
    plt.savefig(coll_path, bbox_inches="tight")
    plt.close(fig2)
    return coll_path


def plot_training_figures(
    model: DeepONetParametric,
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
        for j, t_star in enumerate(times_tstar):
            color = colors_cycle[j % len(colors_cycle)]
            t_t = torch.full((len(x_plot), 1), float(t_star), dtype=dtype, device=device)
            with torch.no_grad():
                c_op = predict_at(model, x_plot_t, t_t, (u1, u2, u3, u4)).cpu().numpy().flatten()
            ax.plot(x_plot, c_op, linewidth=2, linestyle="-", color=color)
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
        ax.plot([], [], linewidth=2, linestyle="-", color="black", label="Operator")
        legend = ax.legend(loc="upper right", fontsize=8, frameon=False)
        for text in legend.get_texts():
            text.set_color("black")
            text.set_alpha(1.0)

    for k in range(len(PLOT_U_CASES), len(axes_arr)):
        axes_arr[k].axis("off")
    fig.suptitle("Heterogeneous PINO: concentration profiles", fontsize=14)
    conc_path = RESULTS_DIR / "pino_heterogeneous_concentration.png"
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
    ax3.set_xlabel("Training step" if num_epochs_adam > 0 else "L-BFGS step")
    ax3.set_ylabel("Loss")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="best", fontsize=9, frameon=False)
    loss_path = RESULTS_DIR / "pino_heterogeneous_loss.png"
    plt.savefig(loss_path, bbox_inches="tight")
    plt.close(fig3)
    return conc_path, loss_path


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Physics-informed heterogeneous PINO: train and COMSOL validation."
    )
    parser.add_argument(
        "--design",
        choices=["capacity", "lhc", "maximin", "anchored", "grf"],
        default=None,
        help="Training-parameter design (Report 5 batch mode); grf = PINO_2 GRF fields.",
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
        help="Results subfolder relative to this script, e.g. results/exp_B_lhc_N500.",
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
        "--arch",
        choices=["default", "w16", "w32", "dense", "w64"],
        default=None,
        help=(
            "Network width preset (default: [K,16,16,32]/[2,32,32,32,32]; "
            "w16: [K,16,16,16]/[2,16,16,16,16]; "
            "w32: [K,32,32,32]/[2,32,32,32,32]; "
            "dense: [K,64,64,128]/[2,64,64,64,64,128]; "
            "w64: [K,64,64,64]/[2,64,64,64,64])."
        ),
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
        help="Torch floating-point dtype (default float32).",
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
        help="L-BFGS learning rate (default 1).",
    )
    parser.add_argument(
        "--lbfgs-max-iter",
        type=int,
        default=None,
        metavar="N",
        help="PyTorch LBFGS max_iter per outer step (default 1).",
    )
    parser.add_argument(
        "--lbfgs-history-size",
        type=int,
        default=None,
        metavar="N",
        help="PyTorch LBFGS history_size / L-BFGS memory (default 50).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        metavar="N",
        help="L-BFGS outer steps (num_epochs_lbfgs, default 1000).",
    )
    parser.add_argument(
        "--adam-epochs",
        type=int,
        default=None,
        metavar="N",
        help="Adam pretraining steps before L-BFGS (default 0 = L-BFGS only).",
    )
    parser.add_argument(
        "--lr-adam",
        type=float,
        default=None,
        help="Adam learning rate when --adam-epochs > 0 (default 0.25).",
    )
    parser.add_argument(
        "--n-sensors",
        type=int,
        default=None,
        metavar="K",
        help="GRF branch sensor count on uniform x* grid [0,1] (default 100).",
    )
    parser.add_argument(
        "--n-grf",
        type=int,
        default=None,
        metavar="N",
        help="GRF smooth-field training cases (default 300; piecewise fills remainder).",
    )
    parser.add_argument(
        "--n-piecewise-per-zones",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Piecewise cases per zone count in --piecewise-zone-counts "
            "(default 50 -> 200 piecewise + 300 GRF = 500 total)."
        ),
    )
    parser.add_argument(
        "--piecewise-zone-counts",
        type=str,
        default=None,
        metavar="Z_LIST",
        help=(
            "Comma-separated piecewise zone counts, e.g. 1,2,3,4,5 "
            f"(default {','.join(str(v) for v in PIECEWISE_ZONE_COUNTS_DEFAULT)})."
        ),
    )
    parser.add_argument(
        "--min-zone-frac",
        type=float,
        default=None,
        metavar="F",
        help=(
            "Minimum zone width as fraction of domain length in x* "
            "(e.g. 0.1 = 10%% of domain / 10 of K=100 sensors). "
            "Enables 1-zone uniform fields; omit for legacy iface-margin sampling."
        ),
    )
    parser.add_argument(
        "--grf-corr-length",
        type=float,
        default=None,
        help="Single GRF correlation length in x* (overrides --grf-corr-lengths).",
    )
    parser.add_argument(
        "--grf-corr-lengths",
        type=str,
        default=None,
        metavar="ELL_LIST",
        help=(
            "Comma-separated GRF correlation lengths in x*; n_grf is split evenly "
            f"(default {','.join(str(v) for v in GRF_CORR_LENGTHS_DEFAULT)})."
        ),
    )
    parser.add_argument(
        "--grf-grid-n",
        type=int,
        default=None,
        help="GRF velocity field grid points on [0,1] (default 201).",
    )
    parser.add_argument(
        "--ic-x0-t0",
        type=float,
        default=None,
        metavar="C0",
        help=(
            "C*(0,0)=C0 at the inlet corner. Default: corner only (no domain t*=0 IC). "
            "Add --ic-zero-domain-at-t0 for C*(x*,0)=0 with C*(0,0)=C0."
        ),
    )
    parser.add_argument(
        "--ic-zero-domain-at-t0",
        action="store_true",
        help="With --ic-x0-t0: enforce C*(x*,0)=0 and override C*(0,0) to C0.",
    )
    parser.add_argument(
        "--branch-mode",
        choices=["sensor", "zone9"],
        default=None,
        help="GRF branch encoding: uniform sensor CFL (default) or 10-dim zone9 vector.",
    )
    parser.add_argument(
        "--n-piecewise-per-zone-list",
        type=str,
        default=None,
        metavar="N_LIST",
        help=(
            "Explicit per-zone-count sample counts, e.g. 17,33,50,67,83 "
            "(overrides --n-piecewise-per-zones; length must match zone counts)."
        ),
    )
    parser.add_argument(
        "--optimizer",
        choices=["lbfgs", "soap", "soap_lbfgs"],
        default=None,
        help="Training optimizer (default lbfgs). soap_lbfgs = SOAP warm-up then L-BFGS.",
    )
    parser.add_argument(
        "--soap-epochs",
        type=int,
        default=None,
        metavar="N",
        help="SOAP outer steps (default 4000).",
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
        "--soap-iso-compute-twin",
        type=str,
        default=None,
        metavar="OUT_DIR",
        help=(
            "SOAP iso-compute: match train wall-clock of this L-BFGS twin's "
            "run_meta.json (results/exp_* under pino_heterogeneous). Probes "
            "--soap-probe-epochs then sets the SOAP epoch budget."
        ),
    )
    parser.add_argument(
        "--soap-probe-epochs",
        type=int,
        default=None,
        metavar="N",
        help="SOAP timing-probe length for iso-compute (default 200).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for training media and torch/numpy (default 1234567).",
    )
    parser.add_argument(
        "--pde-chunks",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Start with the PDE points in N chunks per gradient (default 1 = all at once). "
            "Doubles by itself when the GPU runs out of memory; the loss and gradient are "
            "the same for any N."
        ),
    )
    return parser.parse_args()


def _parse_grf_corr_lengths(text: str) -> tuple[float, ...]:
    values = tuple(float(s.strip()) for s in text.split(",") if s.strip())
    if not values:
        raise ValueError("grf-corr-lengths must list at least one positive value")
    if any(v <= 0 for v in values):
        raise ValueError("each grf correlation length must be positive")
    return values


def _parse_piecewise_zone_counts(text: str) -> tuple[int, ...]:
    values = tuple(int(s.strip()) for s in text.split(",") if s.strip())
    if not values:
        raise ValueError("piecewise-zone-counts must list at least one positive integer")
    if any(v < 1 for v in values):
        raise ValueError("each piecewise zone count must be >= 1")
    return values


def _apply_arch_preset(name: str) -> None:
    global branch_architecture, trunk_architecture, arch_preset
    if name not in ARCH_PRESETS:
        raise ValueError(f"Unknown arch preset: {name!r}")
    arch_preset = name
    preset_branch, trunk_architecture = ARCH_PRESETS[name]
    if media_mode == "grf":
        branch_architecture = [sensor_count, *preset_branch[1:]]
    else:
        branch_architecture = list(preset_branch)


def _parse_int_list(text: str) -> tuple[int, ...]:
    values = tuple(int(s.strip()) for s in text.split(",") if s.strip())
    if not values:
        raise ValueError("list must contain at least one integer")
    if any(v < 0 for v in values):
        raise ValueError("each list entry must be >= 0")
    return values


def _parse_float_pair(text: str) -> tuple[float, float]:
    parts = [s.strip() for s in text.split(",") if s.strip()]
    if len(parts) != 2:
        raise ValueError("betas must be two comma-separated floats")
    return float(parts[0]), float(parts[1])


def _apply_grf_branch_arch(k: int, *, arch: str = "default") -> None:
    """Set branch input width to K sensor CFL features; keep trunk latent dim in sync."""
    global sensor_count
    if branch_mode == "zone9":
        k = ZONE9_BRANCH_DIM
    sensor_count = k
    _apply_arch_preset(arch)


def _load_run_meta_for_validate() -> bool:
    """If run_meta.json exists, restore arch/dtype and training flags for validate-only."""
    meta_path = RESULTS_DIR / "run_meta.json"
    if not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    branch = meta.get("branch_architecture")
    trunk = meta.get("trunk_architecture")
    if not branch or not trunk:
        return False
    global branch_architecture, trunk_architecture, arch_preset, torch_dtype
    global lr_lbfgs, lbfgs_max_iter, lbfgs_history_size, early_stop_patience, num_epochs_adam, lr_adam, num_epochs_lbfgs
    global media_mode, sensor_count, sensor_xstar, grf_corr_lengths, grf_grid_n
    global n_sensors_requested, n_grf_requested, n_piecewise_per_zones, piecewise_zone_counts
    global min_zone_frac, ic_x0_t0_value, ic_zero_domain_at_t0
    global branch_mode, n_piecewise_per_zone_list
    global optimizer_mode, num_epochs_soap, soap_lr, soap_betas, soap_weight_decay
    global soap_precond_freq
    branch_architecture = list(branch)
    trunk_architecture = list(trunk)
    arch_preset = str(meta.get("arch_preset", "custom"))
    dtype_name = str(meta.get("dtype", "float32"))
    if dtype_name == "float64":
        torch_dtype = torch.float64
    else:
        torch_dtype = torch.float32
    if "lr_lbfgs" in meta:
        lr_lbfgs = float(meta["lr_lbfgs"])
    if "lbfgs_max_iter" in meta:
        lbfgs_max_iter = int(meta["lbfgs_max_iter"])
    if "lbfgs_history_size" in meta:
        lbfgs_history_size = int(meta["lbfgs_history_size"])
    if "early_stop_patience" in meta:
        early_stop_patience = int(meta["early_stop_patience"])
    if "num_epochs_adam" in meta:
        num_epochs_adam = int(meta["num_epochs_adam"])
    elif "num_epochs_adam_requested" in meta:
        num_epochs_adam = int(meta["num_epochs_adam_requested"])
    if "lr_adam" in meta:
        lr_adam = float(meta["lr_adam"])
    if "num_epochs_lbfgs" in meta:
        num_epochs_lbfgs = int(meta["num_epochs_lbfgs"])
    elif "num_epochs_lbfgs_requested" in meta:
        num_epochs_lbfgs = int(meta["num_epochs_lbfgs_requested"])
    media_mode = str(meta.get("media_mode", "zone"))
    if media_mode == "grf":
        sensor_xstar = np.asarray(meta["sensor_xstar"], dtype=np.float64)
        sensor_count = int(meta.get("n_sensors", sensor_xstar.size))
        if isinstance(meta.get("grf_corr_lengths"), list):
            grf_corr_lengths = tuple(float(v) for v in meta["grf_corr_lengths"])
        elif "grf_corr_length" in meta:
            grf_corr_lengths = (float(meta["grf_corr_length"]),)
        else:
            grf_corr_lengths = GRF_CORR_LENGTHS_DEFAULT
        grf_grid_n = int(meta.get("grf_grid_n", 201))
        n_sensors_requested = int(meta.get("n_sensors_requested", sensor_count))
        if "n_grf" in meta:
            n_grf_requested = int(meta["n_grf"])
            n_piecewise_per_zones = int(meta.get("n_piecewise_per_zones", 50))
        if isinstance(meta.get("piecewise_zone_counts"), list):
            piecewise_zone_counts = tuple(int(v) for v in meta["piecewise_zone_counts"])
        if "min_zone_frac" in meta:
            min_zone_frac = float(meta["min_zone_frac"])
        if "branch_mode" in meta:
            branch_mode = str(meta["branch_mode"])
        if isinstance(meta.get("n_piecewise_per_zone_list"), list):
            n_piecewise_per_zone_list = tuple(
                int(v) for v in meta["n_piecewise_per_zone_list"]
            )
    if "optimizer" in meta:
        optimizer_mode = str(meta["optimizer"])
    if "num_epochs_soap_requested" in meta:
        num_epochs_soap = int(meta["num_epochs_soap_requested"])
    if "soap_lr" in meta:
        soap_lr = float(meta["soap_lr"])
    if isinstance(meta.get("soap_betas"), list):
        soap_betas = (float(meta["soap_betas"][0]), float(meta["soap_betas"][1]))
    if "soap_weight_decay" in meta:
        soap_weight_decay = float(meta["soap_weight_decay"])
    if "soap_precond_freq" in meta:
        soap_precond_freq = int(meta["soap_precond_freq"])
    if "ic_x0_t0_value" in meta and meta["ic_x0_t0_value"] is not None:
        ic_x0_t0_value = float(meta["ic_x0_t0_value"])
    ic_zero_domain_at_t0 = bool(meta.get("ic_zero_domain_at_t0", False))
    return True


def apply_cli(args: argparse.Namespace) -> None:
    global RESULTS_DIR, COMSOL_VALIDATION_DIR, MODEL_PATH, U_TRAIN_CASES_PATH
    global train_design, n_train_requested, n_corner_anchors, skip_validation_plots
    global batch_mode, reload_lhc_train_cases, run_training, validate_only
    global torch_dtype, early_stop_patience, lr_lbfgs, lbfgs_max_iter, lbfgs_history_size
    global num_epochs_lbfgs, media_mode, n_sensors_requested, grf_corr_lengths
    global grf_grid_n, sensor_xstar, sensor_count, branch_architecture
    global n_grf_requested, n_piecewise_per_zones, n_train_requested, piecewise_zone_counts
    global min_zone_frac, num_epochs_adam, lr_adam, ic_x0_t0_value, ic_zero_domain_at_t0
    global branch_mode, n_piecewise_per_zone_list
    global optimizer_mode, num_epochs_soap, soap_lr, soap_betas, soap_weight_decay
    global soap_precond_freq, num_epochs_lbfgs, seed
    global soap_iso_compute_twin_dir, soap_probe_epochs, pde_chunks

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
        elif train_design == "grf":
            media_mode = "grf"
            if args.n_sensors is not None:
                n_sensors_requested = args.n_sensors
            if args.n_grf is not None:
                n_grf_requested = args.n_grf
            if args.n_piecewise_per_zones is not None:
                n_piecewise_per_zones = args.n_piecewise_per_zones
            if args.piecewise_zone_counts is not None:
                piecewise_zone_counts = _parse_piecewise_zone_counts(
                    args.piecewise_zone_counts
                )
            if args.n_piecewise_per_zone_list is not None:
                n_piecewise_per_zone_list = _parse_int_list(
                    args.n_piecewise_per_zone_list
                )
            if args.branch_mode is not None:
                branch_mode = args.branch_mode
            if args.min_zone_frac is not None:
                min_zone_frac = args.min_zone_frac
            if args.n_train is not None:
                n_train_requested = args.n_train
            elif n_piecewise_per_zone_list is not None:
                n_train_requested = n_grf_requested + sum(n_piecewise_per_zone_list)
            else:
                n_train_requested = (
                    n_grf_requested
                    + len(piecewise_zone_counts) * n_piecewise_per_zones
                )
            if args.grf_corr_length is not None:
                grf_corr_lengths = (args.grf_corr_length,)
            elif args.grf_corr_lengths is not None:
                grf_corr_lengths = _parse_grf_corr_lengths(args.grf_corr_lengths)
            if args.grf_grid_n is not None:
                grf_grid_n = args.grf_grid_n
            if branch_mode == "zone9" and n_sensors_requested == 0:
                sensor_k = 2
            elif n_sensors_requested >= 2:
                sensor_k = n_sensors_requested
            else:
                sensor_k = 2
            sensor_xstar = default_sensor_xstar(sensor_k, include_interfaces=False)
            _apply_grf_branch_arch(
                ZONE9_BRANCH_DIM if branch_mode == "zone9" else sensor_xstar.size,
                arch=args.arch if args.arch is not None else "default",
            )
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
        RESULTS_DIR = _PINO_DIR / args.out_dir
    else:
        RESULTS_DIR = _PINO_DIR / "results"

    MODEL_PATH = RESULTS_DIR / "pino_heterogeneous_model.pt"

    if args.validate_only:
        _load_run_meta_for_validate()

    if args.arch is not None:
        if media_mode == "grf" and args.design != "grf":
            # validate-only restore may have set GRF arch from meta
            _apply_grf_branch_arch(sensor_count, arch=args.arch)
        elif media_mode != "grf":
            _apply_arch_preset(args.arch)

    if args.dtype is not None:
        torch_dtype = torch.float64 if args.dtype == "float64" else torch.float32

    if args.early_stop_patience is not None:
        early_stop_patience = args.early_stop_patience

    if args.lr_lbfgs is not None:
        lr_lbfgs = args.lr_lbfgs

    if args.lbfgs_max_iter is not None:
        lbfgs_max_iter = args.lbfgs_max_iter

    if args.lbfgs_history_size is not None:
        lbfgs_history_size = args.lbfgs_history_size

    if args.epochs is not None:
        num_epochs_lbfgs = args.epochs

    if args.adam_epochs is not None:
        num_epochs_adam = args.adam_epochs

    if args.lr_adam is not None:
        lr_adam = args.lr_adam

    if args.ic_x0_t0 is not None:
        ic_x0_t0_value = args.ic_x0_t0

    if args.ic_zero_domain_at_t0:
        ic_zero_domain_at_t0 = True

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

    if args.soap_iso_compute_twin is not None:
        soap_iso_compute_twin_dir = args.soap_iso_compute_twin
        if args.soap_epochs is None:
            num_epochs_soap = soap_probe_epochs

    if args.soap_probe_epochs is not None:
        soap_probe_epochs = args.soap_probe_epochs

    if args.seed is not None:
        seed = args.seed

    if args.pde_chunks is not None:
        pde_chunks = max(1, args.pde_chunks)

    if args.optimizer is not None:
        optimizer_mode = args.optimizer

    if optimizer_mode == "soap":
        num_epochs_lbfgs = 0

    if batch_mode:
        if media_mode == "grf":
            U_TRAIN_CASES_PATH = RESULTS_DIR / "train_grf_cases.npz"
        else:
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
        return str(RESULTS_DIR.relative_to(_PINO_DIR))
    except ValueError:
        return str(RESULTS_DIR)


def write_loss_history(history: list[list[float]]) -> Path:
    """One row per optimizer step: total, PDE, initial, inlet and outlet losses."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "loss_history.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("step,total,pde,ic,inlet,outlet\n")
        for step, row in enumerate(history, start=1):
            f.write(f"{step}," + ",".join(f"{v:.6e}" for v in row) + "\n")
    return path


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
        if validation_rows:
            l2_vals = np.array(
                [float(r["mean_rel_l2"]) for r in validation_rows], dtype=np.float64
            )
            meta["mean_rel_l2"] = float(l2_vals.mean())
            meta["max_rel_l2"] = float(l2_vals.max())
            meta["min_rel_l2"] = float(l2_vals.min())
        if validation_wall_clock_s is not None:
            meta["validation_wall_clock_s"] = round(validation_wall_clock_s, 3)
        meta["last_validate_only_wall_clock_s"] = round(wall_clock_s, 3)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta_path

    meta: dict[str, object] = {
        "design": train_design,
        "media_mode": media_mode,
        "n_train": n_train_requested,
        "n_train_actual": n_train_actual,
        "n_corner_anchors": n_corner_anchors if train_design == "anchored" else None,
        "arch_preset": arch_preset,
        "branch_architecture": branch_architecture,
        "trunk_architecture": trunk_architecture,
        "seed": seed,
        "dtype": str(torch_dtype).replace("torch.", ""),
        "num_epochs_lbfgs_requested": num_epochs_lbfgs,
        "num_epochs_adam": num_epochs_adam,
        "lr_adam": lr_adam,
        "early_stop_patience": early_stop_patience,
        "lr_lbfgs": lr_lbfgs,
        "lbfgs_max_iter": lbfgs_max_iter,
        "lbfgs_history_size": lbfgs_history_size,
        "optimizer": optimizer_mode,
        "branch_mode": branch_mode,
        "wall_clock_s": round(wall_clock_s, 3),
        "out_dir": _rel_out_dir(),
    }
    if ic_x0_t0_value is not None:
        meta["ic_x0_t0_value"] = ic_x0_t0_value
        meta["ic_zero_domain_at_t0"] = ic_zero_domain_at_t0
    if device_type is not None:
        meta["device_type"] = device_type
    if device_name is not None:
        meta["device_name"] = device_name
    if train_wall_clock_s is not None:
        meta["train_wall_clock_s"] = round(train_wall_clock_s, 3)
    if validation_wall_clock_s is not None:
        meta["validation_wall_clock_s"] = round(validation_wall_clock_s, 3)
    if media_mode == "grf" and sensor_xstar is not None:
        meta["n_sensors"] = int(sensor_xstar.size)
        meta["n_sensors_requested"] = n_sensors_requested
        meta["sensor_xstar"] = sensor_xstar.tolist()
        meta["grf_corr_lengths"] = list(grf_corr_lengths)
        meta["grf_grid_n"] = grf_grid_n
        meta["n_grf"] = n_grf_requested
        meta["n_piecewise_per_zones"] = n_piecewise_per_zones
        meta["piecewise_zone_counts"] = list(piecewise_zone_counts)
        if n_piecewise_per_zone_list is not None:
            meta["n_piecewise_per_zone_list"] = list(n_piecewise_per_zone_list)
        if min_zone_frac is not None:
            meta["min_zone_frac"] = min_zone_frac
    if optimizer_mode in ("soap", "soap_lbfgs"):
        meta["num_epochs_soap_requested"] = num_epochs_soap
        meta["soap_lr"] = soap_lr
        meta["soap_betas"] = list(soap_betas)
        meta["soap_weight_decay"] = soap_weight_decay
        meta["soap_precond_freq"] = soap_precond_freq
        if soap_iso_compute_twin_dir is not None:
            meta["soap_iso_compute_twin_dir"] = soap_iso_compute_twin_dir
            meta["soap_probe_epochs"] = soap_probe_epochs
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

    t_start = time.time()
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
        print(f"Using GPU: {torch.cuda.get_device_name(device)} ({device}, dtype={dtype})")
        device_name = torch.cuda.get_device_name(device)
    else:
        print(f"Using CPU (CUDA not available, dtype={dtype})")
        device_name = "cpu"

    print(f"PE (computed) = {PE:.12g}")
    print(
        f"design={train_design}  media_mode={media_mode}  branch_mode={branch_mode}  "
        f"optimizer={optimizer_mode}  "
        f"n_train_requested={n_train_requested}  "
        f"n_corner_anchors={n_corner_anchors}  arch={arch_preset}  "
        f"batch_mode={batch_mode}"
    )
    print(f"branch={branch_architecture}  trunk={trunk_architecture}")
    print(f"results_dir={RESULTS_DIR}")
    n_u = 0
    grf_batch: GRFTrainingBatch | None = None
    if validate_only:
        print(f"validate_only: loading checkpoint from {MODEL_PATH}")
    elif media_mode == "grf":
        if sensor_xstar is None:
            raise RuntimeError("GRF mode requires sensor_xstar")
        mixed_config = MixedTrainConfig(
            n_grf=n_grf_requested,
            n_piecewise_per_zone_count=n_piecewise_per_zones,
            piecewise_zone_counts=piecewise_zone_counts,
            n_piecewise_per_zone_list=n_piecewise_per_zone_list,
            grf_corr_lengths=grf_corr_lengths,
            min_zone_frac=min_zone_frac,
        )
        if n_train_requested != mixed_config.n_total:
            raise ValueError(
                f"n_train_requested={n_train_requested} does not match mixed batch "
                f"size {mixed_config.n_total} "
                f"(n_grf={n_grf_requested}, "
                f"n_piecewise={mixed_config.n_piecewise})"
            )
        grf_batch = load_or_generate_grf_train_cases(
            U_TRAIN_CASES_PATH,
            sensor_xstar,
            mixed_config=mixed_config,
            u_lo=U_LO,
            u_hi=U_HI,
            grid_n=grf_grid_n,
            seed=seed,
            reload=reload_lhc_train_cases,
            l_m=L,
            t_max_d=T_MAX,
            branch_mode=branch_mode,
        )
        n_u = grf_batch.sensor_u.shape[0]
        cfl_train = branch_cfl_from_grf_sensor_u(grf_batch.sensor_u)
        if mixed_config.n_grf > 0:
            grf_counts = mixed_config.grf_counts_per_length()
            ell_desc = ", ".join(
                f"{n}@{ell:g}" for ell, n in zip(grf_corr_lengths, grf_counts, strict=True)
            )
            train_desc = (
                f"{mixed_config.n_grf} GRF ({ell_desc}) + {mixed_config.n_piecewise} piecewise "
                f"({n_piecewise_per_zones} each for zones "
                f"{list(piecewise_zone_counts)}) = {n_u} total; "
                f"K={sensor_xstar.size} uniform sensors, grid_n={grf_grid_n}"
            )
        else:
            pw_counts = (
                list(n_piecewise_per_zone_list)
                if n_piecewise_per_zone_list is not None
                else [n_piecewise_per_zones] * len(piecewise_zone_counts)
            )
            zone_desc = (
                f"{mixed_config.n_piecewise} piecewise "
                f"({', '.join(str(c) for c in pw_counts)} for zones "
                f"{list(piecewise_zone_counts)})"
            )
            if min_zone_frac is not None:
                zone_desc += f", min_zone_frac={min_zone_frac:g}"
            train_desc = (
                f"{zone_desc} = {n_u} total; "
                f"branch_mode={branch_mode}, "
                f"K={sensor_xstar.size if sensor_xstar is not None else 0} sensors, "
                f"grid_n={grf_grid_n}"
            )
        print(f"Training: {train_desc}")
        print(f"  saved/loaded: {U_TRAIN_CASES_PATH}")
        print(f"  branch CFL range [{cfl_train.min():g}, {cfl_train.max():g}]")
        print(
            f"PDE mesh: bulk {mesh_nx_pde}x{mesh_nt_pde}x{n_u} "
            f"(no interface bands in GRF mode)"
        )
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
    if run_training:
        if num_epochs_adam > 0:
            print(f"Adam: lr={lr_adam:g}  epochs={num_epochs_adam}")
        if ic_x0_t0_value is not None:
            if ic_zero_domain_at_t0:
                print(
                    f"IC: C*(x*,0)=0 with C*(0,0)={ic_x0_t0_value:g}"
                )
            else:
                print(f"IC: C*(0,0)={ic_x0_t0_value:g} only (no domain-wide t*=0 IC)")
        if num_epochs_lbfgs > 0:
            if early_stop_patience > 0:
                print(
                    f"L-BFGS early stopping: patience={early_stop_patience} "
                    f"(max steps={num_epochs_lbfgs})"
                )
            print(
                f"L-BFGS: lr={lr_lbfgs:g}  max_iter={lbfgs_max_iter}  "
                f"history_size={lbfgs_history_size}  "
                f"outer_steps={num_epochs_lbfgs}"
            )
        if optimizer_mode in ("soap", "soap_lbfgs") and num_epochs_soap > 0:
            if soap_iso_compute_twin_dir is not None:
                print(
                    f"SOAP iso-compute: twin={soap_iso_compute_twin_dir}  "
                    f"probe_epochs={soap_probe_epochs}  "
                    f"(epoch budget set after probe)"
                )
            else:
                print(
                    f"SOAP: lr={soap_lr:g}  betas={soap_betas}  "
                    f"weight_decay={soap_weight_decay:g}  "
                    f"precond_freq={soap_precond_freq}  steps={num_epochs_soap}"
                )

    model = build_deeponet(
        branch_architecture, trunk_architecture, activation_cls
    ).to(device)

    if run_training:
        if media_mode == "grf":
            if grf_batch is None:
                raise RuntimeError("GRF batch missing for training")
            tensors, plot_data = build_grf_collocation_tensors(device, dtype, grf_batch)
            use_grf_pde = True
        else:
            tensors, plot_data = build_collocation_tensors(device, dtype, u_train)
            use_grf_pde = False
        print(
            f"PDE collocation points: {plot_data['n_pde']:,} "
            f"(bulk {plot_data['n_pde_bulk']:,}, interface {plot_data['n_pde_interface']:,})"
        )
        coll_path = plot_collocation_points(plot_data, n_train_media=n_u)
        print(f"Collocation mesh plot (pre-train): {coll_path}")
        t_train0 = time.time()
        history, training_summary = train_model(
            model,
            device,
            tensors,
            use_grf_pde=use_grf_pde,
        )
        train_wall_clock_s = time.time() - t_train0
        training_summary["train_wall_clock_s"] = round(train_wall_clock_s, 3)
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
        t_val0 = time.time()
        validation_rows = validate_against_comsol(
            model,
            device,
            dtype,
            save_plots=not skip_validation_plots,
        )
        validation_wall_clock_s = time.time() - t_val0

    if validate_only and n_u == 0:
        if media_mode == "grf" and U_TRAIN_CASES_PATH.is_file():
            n_u = int(load_grf_cases_npz(U_TRAIN_CASES_PATH).sensor_u.shape[0])
        elif U_TRAIN_CASES_PATH.is_file() and U_TRAIN_CASES_PATH.suffix == ".csv":
            n_u = int(load_u_cases_csv(U_TRAIN_CASES_PATH).shape[0])

    if validation_rows is not None or not validate_only:
        meta_path = write_run_meta(
            wall_clock_s=time.time() - t_start,
            n_train_actual=n_u,
            validation_rows=validation_rows,
            training_summary=training_summary,
            train_wall_clock_s=train_wall_clock_s,
            validation_wall_clock_s=validation_wall_clock_s,
            device_type=device.type,
            device_name=device_name,
        )
        print(f"Run metadata: {meta_path}")
        if train_wall_clock_s is not None:
            print(f"Wall-clock train: {train_wall_clock_s:.1f} s")
        if validation_wall_clock_s is not None:
            print(f"Wall-clock validation: {validation_wall_clock_s:.1f} s")
        print(f"Wall-clock total: {time.time() - t_start:.1f} s  device={device.type}")


if __name__ == "__main__":
    main()
