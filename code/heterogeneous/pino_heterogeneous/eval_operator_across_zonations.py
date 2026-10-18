# -*- coding: utf-8 -*-
"""
eval_operator_across_zonations.py
=================================

Score trained models against the reference solutions, with the error of the paper
(Eq. 19): relative L2 at the reference positions, one value per output time, then the
mean over the five output times (100, 300, 600, 900, 1200 d).

  * zones 2-6  -> Dr. Fahs's COMSOL solutions (all combos in each file, COMSOL grid)
  * zone 1     -> Ogata-Banks analytical solution on the same 101-node grid

Three kinds of model are recognised from run_meta.json:
  * sensor              DeepONet, branch = CFL at K fixed sensors -> any zonation
  * four_zone_operator  DeepONet, branch = the four zone CFL values
  * four_zone_pinn      PARA-PINN, inputs (x*, t*, four zone CFL values)
The two four-zone kinds can only take media whose interfaces are among
x* = 0.2, 0.4, 0.6 (homogeneous, 2-zone at 0.2 or 0.4, 3-zone 20/20/60, 4-zone);
other media are skipped for them, never extrapolated.

Run (from this folder):
    python eval_operator_across_zonations.py                       # G01 and X3
    python eval_operator_across_zonations.py --exp-dir results/exp_G01_...
    python eval_operator_across_zonations.py --models-file paper_models.txt \
        --out-dir results/eval_paper

Outputs (under --out-dir, default results/zonation_eval):
    zonation_error_by_case.csv     one row per (model, zonation, geometry, combo),
                                   mean error and the error at each output time
    zonation_error_summary.csv     mean/median/max/min per (model, zonation)
    eval_meta.json                 device, error definition, models scored/skipped
    zonation_error.png             error vs zone count (only for <= 8 models)
"""
from __future__ import annotations

import argparse
import datetime
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_THIS = Path(__file__).resolve().parent            # pino_heterogeneous/
_HETERO = _THIS.parent                             # code/heterogeneous/
_PINN_DIR = _HETERO / "parametric_heterogeneous_pinn"
_SHARED = _HETERO.parent / "shared" / "analytical_solution"
for _p in (_THIS, _HETERO, _PINN_DIR, str(_SHARED)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deeponet import build_deeponet                                    # noqa: E402
from parametric_pinn import build_parametric_pinn                      # noqa: E402
from utils.grf_sampling import (                                       # noqa: E402
    piecewise_u_at_xstar,
    branch_cfl_from_grf_sensor_u,
    default_sensor_xstar,
)
from utils.zone_velocity import L_DEFAULT as L, T_MAX_DEFAULT as T_MAX  # noqa: E402
from utils.zone_velocity import ZONE_INTERFACE_XSTAR, cfl_from_u_np  # noqa: E402
from analytical_solution import analytical_solution                    # noqa: E402

# physical dispersion matching the PE default (D = 1e-6 m^2/s):
D_M2_PER_DAY = 1e-6 * 86400.0          # = 0.0864 m^2/day
COMSOL_TIMES = np.array([100.0, 300.0, 600.0, 900.0, 1200.0])

# best models (dir relative to this file) — both sensor-based, generalise to any n
DEFAULT_MODELS = {
    "GRF (G01, l=0.05/K=50)": "results/exp_G01_grf_ell005_K50_N500_default_float64_soap",
    "Interface (X3, 5-zone/K=100)": "results/exp_X3_soap_K100_N500_5zoneonly_default_float64",
}

# zonation -> list of (label, comsol_file | None, interfaces in x*)
# (velocities read from each file; zone-1 has no file -> Ogata-Banks)
ZONATIONS = {
    1: [("homogeneous", None, [])],
    2: [("2z_20m", "data/comsol/2zones/data_2zones_20m.txt", [0.20]),
        ("2z_30m", "data/comsol/2zones/data_2zones_30m.txt", [0.30]),
        ("2z_40m", "data/comsol/2zones/data_2zones_40m.txt", [0.40]),
        ("2z_50m", "data/comsol/2zones/data_2zones_50m.txt", [0.50])],
    3: [("3z_15_15_70", "data/comsol/3zones/data_3zones_15_15_70.txt", [0.15, 0.30]),
        ("3z_20_20_60", "data/comsol/3zones/data_3zones_20_20_60.txt", [0.20, 0.40])],
    4: [("4z", "data/comsol_4zones.txt", [0.20, 0.40, 0.60])],
    5: [("5z", "data/comsol/5zones/data_5_zones.txt", [0.12, 0.24, 0.36, 0.48])],
    6: [("6z", "data/comsol/6zones/data_6_zones.txt", [0.11, 0.22, 0.33, 0.44, 0.55])],
}
# zone-1 homogeneous velocities to test against Ogata-Banks
ZONE1_VELOCITIES = [0.01, 0.03, 0.05]


# --------------------------------------------------------------------------- #
# COMSOL reader (general n-zone)
# --------------------------------------------------------------------------- #
_HDR = re.compile(r"@\s*t\s*=\s*([0-9.]+)\s*,\s*(.*)$")
_UXX = re.compile(r"u\d+\s*=\s*([0-9.]+)")


def parse_comsol(path: Path):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    grid = None
    data: dict[tuple, dict[float, np.ndarray]] = {}
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("% Grid"):
            grid = np.array([float(p) for p in lines[i + 1].split()], dtype=np.float64)
            i += 2
            continue
        m = _HDR.search(ln)
        if m and grid is not None:
            t = float(m.group(1))
            combo = tuple(float(x) for x in _UXX.findall(m.group(2)))
            vals = np.array([float(p) for p in lines[i + 1].split()], dtype=np.float64)
            if vals.size == grid.size + 1:
                vals = vals[1:]
            data.setdefault(combo, {})[t] = vals[-grid.size:]
            i += 2
            continue
        i += 1
    return grid, data


# --------------------------------------------------------------------------- #
# model loading + prediction
# --------------------------------------------------------------------------- #
PINO_MODEL_FILE = "pino_heterogeneous_model.pt"
PINN_MODEL_FILE = "parametric_heterogeneous_pinn_model.pt"

# Fixed geometry of the four-zone models (the PARA-PINN, and the operator whose
# branch takes the four zone CFL values): interfaces at x* = 0.2, 0.4, 0.6.
FIXED_INTERFACES = np.array(ZONE_INTERFACE_XSTAR, dtype=np.float64)
_FIXED_EDGES = np.concatenate([[0.0], FIXED_INTERFACES, [1.0]])
FIXED_ZONE_MIDPOINTS = 0.5 * (_FIXED_EDGES[:-1] + _FIXED_EDGES[1:])


def _arch_from_state(state: dict, prefix: str) -> list[int]:
    """Layer widths of an nn.Sequential of Linear layers saved under ``prefix``."""
    idx = sorted(
        int(k.split(".")[1])
        for k in state
        if k.startswith(prefix + ".") and k.endswith(".weight")
    )
    if not idx:
        raise KeyError(f"no '{prefix}.<i>.weight' tensors in the state dict")
    weights = [state[f"{prefix}.{i}.weight"] for i in idx]
    return [int(weights[0].shape[1])] + [int(w.shape[0]) for w in weights]


class LoadedModel:
    """A trained model and the way a medium is presented to it.

    kind = "sensor"              DeepONet, branch = CFL at K fixed sensors (any zonation)
           "four_zone_operator"  DeepONet, branch = the four zone CFL values
           "four_zone_pinn"      PARA-PINN, inputs (x*, t*, four zone CFL values)
    """

    def __init__(self, label: str, kind: str, model: nn.Module, exp_dir: Path,
                 sensor_xstar: np.ndarray | None = None):
        self.label = label
        self.kind = kind
        self.model = model
        self.exp_dir = exp_dir
        self.sensor_xstar = sensor_xstar


def load_model(label: str, exp_dir: Path, device, dtype) -> LoadedModel:
    """Rebuild a trained model from its folder; layer widths come from the weights."""
    meta = json.loads((exp_dir / "run_meta.json").read_text(encoding="utf-8"))
    if meta.get("model_type") == "parametric_pinn":
        state = torch.load(exp_dir / PINN_MODEL_FILE, map_location=device, weights_only=True)
        model = build_parametric_pinn(_arch_from_state(state, "net"), nn.Tanh)
        model = model.to(device=device, dtype=dtype)
        model.load_state_dict(state)
        model.eval()
        return LoadedModel(label, "four_zone_pinn", model, exp_dir)

    if meta.get("trunk_mode") not in (None, "single"):
        raise ValueError(f"{exp_dir.name}: trunk_mode={meta.get('trunk_mode')!r} is not supported")
    if meta.get("branch_mode") not in (None, "sensor"):
        raise ValueError(f"{exp_dir.name}: branch_mode={meta.get('branch_mode')!r} is not supported")
    state = torch.load(exp_dir / PINO_MODEL_FILE, map_location=device, weights_only=True)
    branch_arch = _arch_from_state(state, "branch")
    trunk_arch = _arch_from_state(state, "trunk")
    model = build_deeponet(branch_arch, trunk_arch, nn.Tanh).to(device=device, dtype=dtype)
    model.load_state_dict(state)
    model.eval()
    if meta.get("sensor_xstar") is not None:
        sensor_xstar = np.array(meta["sensor_xstar"], dtype=np.float64)
        if sensor_xstar.size != branch_arch[0]:
            raise ValueError(f"{exp_dir.name}: {sensor_xstar.size} sensors but branch input {branch_arch[0]}")
        return LoadedModel(label, "sensor", model, exp_dir, sensor_xstar)
    if meta.get("media_mode") == "grf" or branch_arch[0] != 4:
        return LoadedModel(label, "sensor", model, exp_dir, default_sensor_xstar(branch_arch[0]))
    return LoadedModel(label, "four_zone_operator", model, exp_dir)


def rel_l2(pred, ref):
    den = np.linalg.norm(ref)
    return float(np.linalg.norm(pred - ref) / den) if den > 0 else float(np.linalg.norm(pred))


def branch_for_medium(sensor_xstar, interfaces, zone_u):
    sensor_u = piecewise_u_at_xstar(sensor_xstar, np.array(interfaces, dtype=np.float64),
                                    np.array(zone_u, dtype=np.float64))
    return branch_cfl_from_grf_sensor_u(sensor_u, l_m=L, t_max_d=T_MAX)


def medium_branch(lm: LoadedModel, interfaces, zone_u) -> np.ndarray | None:
    """Branch features of one medium for this model, or None if it cannot take the medium."""
    if lm.kind == "sensor":
        return branch_for_medium(lm.sensor_xstar, interfaces, zone_u)
    interfaces = np.asarray(interfaces, dtype=np.float64)
    for xi in interfaces:
        if not np.any(np.isclose(xi, FIXED_INTERFACES, rtol=0.0, atol=1e-9)):
            return None
    zone_u = np.asarray(zone_u, dtype=np.float64)
    u4 = zone_u[np.searchsorted(interfaces, FIXED_ZONE_MIDPOINTS, side="right")]
    return cfl_from_u_np(u4.reshape(1, 4), l_m=L, t_max_d=T_MAX).reshape(-1)


def predict_field(lm: LoadedModel, x_star, t_star_val, branch_vec, device, dtype):
    """C*(x*) at one time for one medium."""
    n = x_star.size
    x_t = torch.tensor(x_star.reshape(-1, 1), dtype=dtype, device=device)
    t_t = torch.full((n, 1), float(t_star_val), dtype=dtype, device=device)
    branch = torch.tensor(np.asarray(branch_vec, dtype=np.float64).reshape(1, -1),
                          dtype=dtype, device=device)
    with torch.no_grad():
        if lm.kind == "four_zone_pinn":
            c = lm.model(x_t, t_t, branch.expand(n, -1))
        else:
            case_idx = torch.zeros(n, dtype=torch.long, device=device)
            c = lm.model(x_t, t_t, branch, case_idx)
    return c.cpu().numpy().flatten()


# --------------------------------------------------------------------------- #
# reference media (read once, shared by every model)
# --------------------------------------------------------------------------- #
def load_reference_media() -> dict[int, list[dict]]:
    media: dict[int, list[dict]] = {}
    for nz in sorted(ZONATIONS):
        media[nz] = []
        for label, cfile, interfaces in ZONATIONS[nz]:
            if cfile is None:
                # zone 1: homogeneous vs Ogata-Banks on the 101-node grid
                x_m = np.linspace(0.0, 100.0, 101)
                for u in ZONE1_VELOCITIES:
                    ref = {float(t_d): analytical_solution(x_m, float(t_d), U_param=u,
                                                           D_param=D_M2_PER_DAY, C_0_param=1.0)
                           for t_d in COMSOL_TIMES}
                    media[nz].append(dict(geometry=label, interfaces=[], zone_u=[u],
                                          combo=f"{u:g}", x_star=x_m / L, ref=ref))
            else:
                grid, data = parse_comsol(_HETERO / cfile)
                for combo, by_t in data.items():
                    ref = {}
                    for t_d in COMSOL_TIMES:
                        hit = next((v for tk, v in by_t.items()
                                    if np.isclose(tk, t_d, atol=1e-9)), None)
                        if hit is not None:
                            ref[float(t_d)] = hit / 1.0
                    media[nz].append(dict(geometry=label, interfaces=list(interfaces),
                                          zone_u=list(combo),
                                          combo=";".join(f"{v:g}" for v in combo),
                                          x_star=grid / L, ref=ref))
    return media


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (_THIS / path).resolve()


def _read_models_file(path: Path) -> list[str]:
    out: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Score trained models against the reference solutions "
                    "(Eq. 19 at the reference positions, mean over the five output times)."
    )
    ap.add_argument("--exp-dir", default=None,
                    help="Evaluate a single model dir (default: both G01 and X3).")
    ap.add_argument("--exp-dirs", nargs="+", default=None,
                    help="Several model dirs, relative to this folder or absolute.")
    ap.add_argument("--models-file", default=None,
                    help="Text file listing model dirs, one per line (# starts a comment).")
    ap.add_argument("--skip-missing", action="store_true",
                    help="Skip dirs without run_meta.json or weights instead of stopping.")
    ap.add_argument("--out-dir", default="results/zonation_eval")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    torch.set_default_dtype(dtype)

    rels: list[str] = []
    if args.exp_dir:
        rels.append(args.exp_dir)
    if args.exp_dirs:
        rels.extend(args.exp_dirs)
    if args.models_file:
        rels.extend(_read_models_file(_resolve(args.models_file)))
    if rels:
        models: dict[str, str] = {}
        for rel in rels:
            label = Path(rel).name
            if label in models and models[label] != rel:
                raise SystemExit(f"two model dirs share the name {label!r}: "
                                 f"{models[label]} and {rel}")
            models[label] = rel
    else:
        models = dict(DEFAULT_MODELS)
    out_dir = _resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded: list[LoadedModel] = []
    skipped: list[str] = []
    for label, rel in models.items():
        try:
            loaded.append(load_model(label, _resolve(rel), device, dtype))
        except FileNotFoundError as exc:
            if not args.skip_missing:
                raise
            print(f"SKIP {label}: {exc}")
            skipped.append(label)
    if not loaded:
        raise SystemExit("no model could be loaded")

    media = load_reference_media()
    time_cols = [f"e_t{int(t)}" for t in COMSOL_TIMES]
    case_rows: list[dict] = []
    summary_rows: list[dict] = []

    for lm in loaded:
        print(f"\n=== {lm.label}  ({lm.kind}, dir={lm.exp_dir.name}) ===")
        for nz in sorted(media):
            errs_zone = []
            for med in media[nz]:
                branch = medium_branch(lm, med["interfaces"], med["zone_u"])
                if branch is None:
                    continue  # a four-zone model cannot take this geometry
                per_t: dict[float, float] = {}
                for t_d in COMSOL_TIMES:
                    ref = med["ref"].get(float(t_d))
                    if ref is None:
                        continue
                    pred = predict_field(lm, med["x_star"], t_d / T_MAX, branch, device, dtype)
                    per_t[float(t_d)] = rel_l2(pred, ref)
                e = float(np.mean(list(per_t.values())))
                errs_zone.append(e)
                row = dict(model=lm.label, kind=lm.kind, zones=nz, geometry=med["geometry"],
                           combo=med["combo"], mean_rel_l2=e)
                for t_d, col in zip(COMSOL_TIMES, time_cols):
                    row[col] = per_t.get(float(t_d), "")
                case_rows.append(row)
            if not errs_zone:
                print(f"  {nz}-zone: not applicable")
                continue
            a = np.array(errs_zone)
            summary_rows.append(dict(model=lm.label, kind=lm.kind, zones=nz, n_cases=a.size,
                                     mean_pct=round(a.mean() * 100, 3),
                                     median_pct=round(float(np.median(a)) * 100, 3),
                                     max_pct=round(a.max() * 100, 3),
                                     min_pct=round(a.min() * 100, 3)))
            print(f"  {nz}-zone: n={a.size:4d}  mean={a.mean()*100:6.3f}%  "
                  f"median={np.median(a)*100:6.3f}%  max={a.max()*100:6.3f}%  "
                  f"min={a.min()*100:6.3f}%")

    # write CSVs
    with open(out_dir / "zonation_error_by_case.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(case_rows[0].keys())); w.writeheader(); w.writerows(case_rows)
    with open(out_dir / "zonation_error_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys())); w.writeheader(); w.writerows(summary_rows)
    eval_meta = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "error": "relative L2 (Eq. 19) at the reference positions, mean over the output times",
        "times_d": [float(t) for t in COMSOL_TIMES],
        "models": {lm.label: str(lm.exp_dir) for lm in loaded},
        "kinds": {lm.label: lm.kind for lm in loaded},
        "skipped": skipped,
    }
    (out_dir / "eval_meta.json").write_text(json.dumps(eval_meta, indent=2) + "\n", encoding="utf-8")

    # figure: error vs zone count (skipped for long model lists)
    if len(loaded) > 8:
        print(f"\nWrote CSVs to {out_dir} ({len(loaded)} models; figure skipped)")
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        for lm in loaded:
            rows = sorted((r for r in summary_rows if r["model"] == lm.label),
                          key=lambda r: r["zones"])
            zs = [r["zones"] for r in rows]
            line, = ax.plot(zs, [r["mean_pct"] for r in rows], "-o", lw=2,
                            label=f"{lm.label} (mean)")
            ax.plot(zs, [r["max_pct"] for r in rows], ":", color=line.get_color(), lw=1.2,
                    alpha=0.7, label=f"{lm.label} (max)")
        if not rels:
            ax.axvline(5, color="gray", ls="--", lw=0.8, alpha=0.5)
            ax.text(4.98, ax.get_ylim()[1] * 0.96, "X3 trained on 5-zone", fontsize=8,
                    color="gray", ha="right")
        ax.set_xlabel("number of zones"); ax.set_ylabel("relative-L2 vs reference (%)")
        ax.set_title("Error across zonations (1 = Ogata-Banks, 2-6 = COMSOL)")
        ax.set_xticks([1, 2, 3, 4, 5, 6]); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out_dir / "zonation_error.png", dpi=150)
        print(f"\nWrote CSVs + zonation_error.png to {out_dir}")
    except Exception as exc:
        print(f"\nWrote CSVs to {out_dir} (figure skipped: {exc})")


if __name__ == "__main__":
    main()
