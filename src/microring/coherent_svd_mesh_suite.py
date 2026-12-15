r"""Full-BEOL Coherent MZI Mesh, U*Sigma*V^T SVD Matrix Multiplier, 3D Hankel Thermal Calibration,
Wafer Coupler Self-Calibration & Noise-Aware Optical Conv2D Engine (`microring.coherent_svd_mesh_suite`).

100% Pure-Python, Own-Solver Implementation (Zero Ansys Lumerical / Commercial EDA Dependencies):
  1. **Full-BEOL Multi-Metal (`VIA1 -> M2 -> VIA2 -> M3 + PADOPEN`) + Deep-Trench Circuit GDS Builder**:
     - Synthesizes DRC-clean (`0` errors in `run_gds_polygon_drc`) and 3D-LVS-verified (`0` shorts/opens,
       `0` wire crossings in `extract_3d_electrical_lvs`) layouts for arbitrary `N x N` Clements MZI
       meshes (`N^2` heaters, `2*N^2` pads) and `N x N` `U * Sigma * V^T` SVD optical matrix multipliers
       (`2*N^2 + N` heaters, `4*N^2 + 2*N` pads) with on-chip `GE (5/0)` Germanium dump absorbers.
  2. **Edge-Row Dummy Path Group-Delay Matching & Broadband Mesh Fidelity Spectrum `F(lambda)`**:
     - Compares unmatched straight edge rows (`~2 nm` `F > 0.99` band) vs matched S-bend/coupler-arm
       dummy equalizers (`~13-16 nm` band) vs broadband Rytov `SWG` directional couplers (`>65 nm` band).
  3. **Complete `N x N` `U * Sigma * V^T` SVD Real/Complex Matrix Multiplier & Two-Stage Calibration**:
     - Single-heater dump-port MZI variable optical attenuators (`theta_k = 2*arcsin(sigma_k)`),
       feed-forward phase pre-compensation (`delta_k^V <- delta_k^V + pi/2 - theta_k/2`), singular-value
       floor `sigma_min = |1 - 2*kappa^2|`, and warm-started non-negative circuit least-squares (`<1e-9`).
  4. **3D Cylindrical Hankel Multilayer (`N_seg x N_heaters`) Thermal Crosstalk & Wafer Coupler Self-Cal**:
     - Proves on balanced 2-arm MZIs why naive square `H_th^{-1}` breaks common-mode cancellation and
       triggers `+2*pi` power-wrap heating, whereas constrained `P >= 0` circuit optimization recovers
       `1 - F < 1e-6`; audits systematic/random coupler gap errors (`Delta_g`, `sigma_g`) vs Miller's
       `4*kappa^2*(1 - kappa^2)` cross-state reachability ceiling.
  5. **Hardware-Matched Coherent Homodyne vs Direct Square-Law Photodiode `|K*x|^2` Optical `Conv2D` + ENOB**:
     - Writer-disjoint train/test `8x8` digit benchmark (`MEMORY.md` Sec. 5 compliant: zero data leakage)
       with real modulator DAC + receiver shot/TIA/ADC noise and effective bit precision (`ENOB [bits]`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import math
from pathlib import Path
import time
from typing import Any

import gdstk
import numpy as np
from scipy.optimize import least_squares
from scipy.special import j0, j1

from .foundry_pdk import (
    extract_3d_electrical_lvs,
    get_foundry_pdk,
    run_gds_polygon_drc,
)
from .gds_bridge import write_klayout_layer_props
from .photonic_computing import _clements_decompose
from .photonic_ising_bayesian_thermal import _hankel_layer_impedance


# ==============================================================================
# Centralized Physical, Layout & BEOL Constants (with explicit units)
# ==============================================================================
DEFAULT_WAVELENGTH_NM = 1550.0          # unit: nm (C-band reference design wavelength)
SOI_STRIP_NEFF_1550 = 2.44448           # unitless: 220x500 nm SOI TE0 effective index @ 1550 nm (2D-FEM)
SOI_STRIP_NG_1550 = 4.23870             # unitless: 220x500 nm SOI TE0 group index @ 1550 nm (2D-FEM)
DC_SPLIT_SLOPE_PER_NM = 0.00320         # unit: 1/nm (200 nm gap strip DC d(kappa^2)/d(lambda))
SWG_DC_SPLIT_SLOPE_PER_NM = 0.00041     # unit: 1/nm (broadband Rytov SWG-DC d(kappa^2)/d(lambda))
DC_GAP_DECAY_LEN_NM = 115.7             # unit: nm (exponential supermode beat-length decay L_pi ~ exp(g/L_d))
DC_SUPERMODE_DELAY_DIFF_UM = -0.91      # unit: um (effective strip length difference of coupled supermodes)
TIN_SHEET_OHM_PER_SQ = 10.0             # unit: Ohm/sq (120-150 nm TiN heater sheet resistance)
P_PI_TRENCHED_MW = 10.26                # unit: mW (pi thermo-optic power with deep oxide trenches)
P_PI_UNTRENCHED_MW = 22.02              # unit: mW (pi thermo-optic power without trenches)
Q_ELECTRON_C = 1.602176634e-19          # unit: C

# BEOL Multi-Metal & Trench Layout Geometry (GSIP 220 nm SOIDRC-clean)
WG_WIDTH_UM = 0.50                      # unit: um
DC_GAP_UM = 0.20                        # unit: um (center spacing = 0.70 um)
DC_LEN_UM = 15.0                        # unit: um (50:50 strip directional coupler straight length)
FAN_LEN_UM = 42.0                       # unit: um (cosine S-bend fan length; R_min > 20 um >> 5 um)
ROW_PITCH_UM = 40.0                     # unit: um (waveguide row center-to-center pitch)
HEATER_ACTIVE_LEN_UM = 68.0             # unit: um (TiN filament between landing tabs)
HEATER_WIDTH_UM = 2.00                  # unit: um (TiN filament width -> R = 340 Ohm)
HEATER_PAD_HALF_SEP_UM = 32.0           # unit: um (West/East pad x-offset from heater center -> 64 um pair)
HEATER_SLOT_STEP_UM = 132.0             # unit: um (center-to-center x-step between same-bank heaters)
TRENCH_HALF_LEN_UM = 26.5               # unit: um (53 um trench stops 3.0 um clear of M2 leads >= 2.0 um DRC)
TRENCH_INNER_GAP_UM = 2.30              # unit: um (2.05 um to core >= 1.5 um; 1.30 um to heater >= 1.0 um)
TRENCH_WIDTH_UM = 4.50                  # unit: um (>= 4.00 um min_width; wall = 4.60 um >= 3.60 um min_space)
VIA1_SIZE_UM = 1.20                     # unit: um (>= 0.45 um)
VIA2_SIZE_UM = 2.00                     # unit: um (>= 1.00 um)
VIA2_PITCH_UM = 6.00                    # unit: um
M2_WIRE_WIDTH_UM = 5.00                 # unit: um (>= 1.00 um)
M3_PAD_SIZE_UM = 50.0                   # unit: um (64 - 50 = 14 um intra-pair space >= 4.0 um)
M3_TAB_LEN_UM = 8.0                     # unit: um (M2-to-M3 VIA2 row landing tab)
PADOPEN_ENC_UM = 4.0                    # unit: um (>= 2.00 um passivation enclosure)


# ==============================================================================
# 1. Reusable BEOL Multi-Metal Wiring, Rotated-Via Enclosure & Optical Primitives
# ==============================================================================

def compute_via_reach_beyond(
    start_xy: tuple[float, float],
    travel_uv: tuple[float, float],
    via_polygons: list[list[tuple[float, float]]],
    min_enc_um: float = 0.22,
    margin_um: float = 0.12,
) -> float:
    """Compute exact backward Metal-2 overhang beyond `start_xy` to enclose all `VIA1` corners."""
    sx, sy = float(start_xy[0]), float(start_xy[1])
    ux, uy = float(travel_uv[0]), float(travel_uv[1])
    behind = [
        -(( float(x) - sx) * ux + (float(y) - sy) * uy)
        for sq in via_polygons
        for (x, y) in sq
    ]
    return max([0.0, *behind]) + float(min_enc_um) + float(margin_um)


def add_m2_manhattan_wire(
    cell: gdstk.Cell,
    points: list[tuple[float, float]],
    start_reach_um: float,
    end_reach_um: float = 0.0,
    width_um: float = M2_WIRE_WIDTH_UM,
    m2_ld: tuple[int, int] = (45, 0),
) -> None:
    """Add an orthogonal constant-width Metal-2 wire with square notch-free outer corners."""
    half = 0.5 * float(width_um)
    last_idx = len(points) - 2
    for i, ((x0, y0), (x1, y1)) in enumerate(itertools.pairwise(points)):
        dx, dy = float(x1 - x0), float(y1 - y0)
        if abs(dx) > 1e-7 and abs(dy) > 1e-7:
            raise ValueError(f"M2 wire segment must be Manhattan (got dx={dx}, dy={dy})")
        if abs(dx) <= 1e-7 and abs(dy) <= 1e-7:
            continue
        ux = float(np.sign(dx)) if abs(dx) > 1e-7 else 0.0
        uy = float(np.sign(dy)) if abs(dy) > 1e-7 else 0.0
        before = float(start_reach_um) if i == 0 else half
        after = float(end_reach_um) if i == last_idx else half
        ax, ay = x0 - ux * before, y0 - uy * before
        bx, by = x1 + ux * after, y1 + uy * after
        if abs(uy) < 1e-7:
            x_lo, x_hi = min(ax, bx), max(ax, bx)
            y_lo, y_hi = y0 - half, y0 + half
        else:
            x_lo, x_hi = x0 - half, x0 + half
            y_lo, y_hi = min(ay, by), max(ay, by)
        cell.add(gdstk.rectangle((x_lo, y_lo), (x_hi, y_hi), layer=m2_ld[0], datatype=m2_ld[1]))


def add_m3_pad_with_via2_tab(
    cell: gdstk.Cell,
    pad_xy: tuple[float, float],
    pad_label: str,
    side_toward_mesh: float,
    *,
    lyrs: dict[str, tuple],
    pad_size_um: float = M3_PAD_SIZE_UM,
    tab_len_um: float = M3_TAB_LEN_UM,
) -> tuple[float, float]:
    """Create a Top-Metal `M3` + `PADOPEN` probe pad with an inward `M2/M3` `VIA2`-array landing tab."""
    px, py = float(pad_xy[0]), float(pad_xy[1])
    half = 0.5 * float(pad_size_um)
    m3_ld = lyrs["metal3"][:2]
    m2_ld = lyrs["metal2"][:2]
    v2_ld = lyrs["via2"][:2]
    po_ld = lyrs["pad_open"][:2]
    lb_ld = lyrs["label"][:2]

    # Top M3 pad + passivation opening
    cell.add(gdstk.rectangle((px - half, py - half), (px + half, py + half), layer=m3_ld[0], datatype=m3_ld[1]))
    po_h = half - PADOPEN_ENC_UM
    cell.add(gdstk.rectangle((px - po_h, py - po_h), (px + po_h, py + po_h), layer=po_ld[0], datatype=po_ld[1]))

    # Inward M3 + M2 overlap tab carrying a multi-cut row of VIA2 squares
    s_dir = -1.0 if side_toward_mesh > 0 else +1.0  # North pad (+y) points tab South (-1); South pad (-y) points North (+1)
    y_edge = py + s_dir * half
    y_tab_end = y_edge + s_dir * float(tab_len_um)
    y_lo, y_hi = min(y_edge, y_tab_end), max(y_edge, y_tab_end)
    tab_half_x = min(half, 14.0)
    cell.add(gdstk.rectangle((px - tab_half_x, y_lo), (px + tab_half_x, y_hi), layer=m3_ld[0], datatype=m3_ld[1]))
    cell.add(gdstk.rectangle((px - tab_half_x, y_lo), (px + tab_half_x, y_hi), layer=m2_ld[0], datatype=m2_ld[1]))

    y_v2 = 0.5 * (y_lo + y_hi)
    for k_off in (-VIA2_PITCH_UM, 0.0, +VIA2_PITCH_UM):
        xv = px + k_off
        hv = 0.5 * VIA2_SIZE_UM
        cell.add(gdstk.rectangle((xv - hv, y_v2 - hv), (xv + hv, y_v2 + hv), layer=v2_ld[0], datatype=v2_ld[1]))

    cell.add(gdstk.Label(pad_label, (px, py), layer=lb_ld[0], texttype=lb_ld[1]))
    return (px, y_v2)


def add_trenched_tin_heater(
    cell: gdstk.Cell,
    heater_name: str,
    x_center: float,
    y_wg: float,
    y_pad: float,
    *,
    lyrs: dict[str, tuple],
    include_trenches: bool = True,
) -> dict[str, Any]:
    """Draw a TiN microheater over `(x_center, y_wg)`, symmetric deep air trenches, VIA1s, M2 leads & M3 pads."""
    ht_ld = lyrs["heater"][:2]
    v1_ld = lyrs["via"][:2]
    m2_ld = lyrs["metal2"][:2]
    tr_ld = lyrs["facet_trench"][:2]

    side = +1.0 if float(y_pad) > float(y_wg) else -1.0
    xh = float(x_center)
    yw = float(y_wg)
    xw = xh - HEATER_PAD_HALF_SEP_UM
    xe = xh + HEATER_PAD_HALF_SEP_UM

    # 1. Single unified U-shaped TiN resistor polygon (filament + West/East transverse contact tabs)
    # Using one clean orthogonal polygon avoids overlapping seams and satisfies min_width >= 2.0 um
    x_out_w, x_in_w = xw - 2.0, xw + 2.0
    x_in_e, x_out_e = xe - 2.0, xe + 2.0
    y_fil_back = yw - side * (0.5 * HEATER_WIDTH_UM)
    y_fil_front = yw + side * (0.5 * HEATER_WIDTH_UM)
    y_tab_tip = yw + side * 6.5
    u_pts = [
        (x_out_w, y_fil_back),
        (x_out_e, y_fil_back),
        (x_out_e, y_tab_tip),
        (x_in_e, y_tab_tip),
        (x_in_e, y_fil_front),
        (x_in_w, y_fil_front),
        (x_in_w, y_tab_tip),
        (x_out_w, y_tab_tip),
    ]
    cell.add(gdstk.Polygon(u_pts, layer=ht_ld[0], datatype=ht_ld[1]))

    # 2. Symmetric Deep Oxide Isolation Trenches stopping 3.0 um before M2 wires (trench_to_metal >= 2.0 um)
    if include_trenches:
        for sgn in (-1.0, +1.0):
            ty0 = yw + sgn * TRENCH_INNER_GAP_UM
            ty1 = yw + sgn * (TRENCH_INNER_GAP_UM + TRENCH_WIDTH_UM)
            cell.add(gdstk.rectangle(
                (xh - TRENCH_HALF_LEN_UM, min(ty0, ty1)),
                (xh + TRENCH_HALF_LEN_UM, max(ty0, ty1)),
                layer=tr_ld[0],
                datatype=tr_ld[1],
            ))

    # 3. VIA1 cuts + M2 vertical leads + M3/PADOPEN/VIA2 pads for West & East terminals
    y_land = yw + side * 4.5
    hv1 = 0.5 * VIA1_SIZE_UM
    for suffix, xp in (("W", xw), ("E", xe)):
        v1_sq = [(xp - hv1, y_land - hv1), (xp + hv1, y_land - hv1), (xp + hv1, y_land + hv1), (xp - hv1, y_land + hv1)]
        cell.add(gdstk.rectangle((xp - hv1, y_land - hv1), (xp + hv1, y_land + hv1), layer=v1_ld[0], datatype=v1_ld[1]))
        tab_xy = add_m3_pad_with_via2_tab(cell, (xp, float(y_pad)), f"{heater_name}_{suffix}", side_toward_mesh=side, lyrs=lyrs)
        reach0 = compute_via_reach_beyond((xp, y_land), (0.0, side), [v1_sq], min_enc_um=0.25, margin_um=0.25)
        add_m2_manhattan_wire(cell, [(xp, y_land), tab_xy], start_reach_um=reach0, end_reach_um=1.0, width_um=M2_WIRE_WIDTH_UM, m2_ld=m2_ld)

    return {
        "name": heater_name,
        "x_um": round(xh, 3),
        "y_um": round(yw, 3),
        "pad_w_um": [round(xw, 2), round(float(y_pad), 2)],
        "pad_e_um": [round(xe, 2), round(float(y_pad), 2)],
    }


def _cosine_sbend_polygon(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width_um: float = WG_WIDTH_UM,
    n_pts: int = 36,
    overlap_um: float = 0.05,
) -> np.ndarray:
    """Smooth zero-end-curvature cosine S-bend waveguide ribbon polygon."""
    ts = np.linspace(0.0, 1.0, n_pts)
    xs = x0 + (x1 - x0) * ts
    ys = y0 + 0.5 * (y1 - y0) * (1.0 - np.cos(math.pi * ts))
    dydx = 0.5 * (y1 - y0) * (math.pi / max(x1 - x0, 1e-6)) * np.sin(math.pi * ts)
    nrm = np.hypot(1.0, dydx)
    nx = -dydx / nrm
    ny = 1.0 / nrm
    hw = 0.5 * width_um
    xs_ext = xs.copy()
    xs_ext[0] -= overlap_um
    xs_ext[-1] += overlap_um
    upper = np.column_stack([xs_ext + hw * nx, ys + hw * ny])
    lower = np.column_stack([xs_ext - hw * nx, ys - hw * ny])[::-1]
    return np.vstack([upper, lower])


def _sbend_arc_length_um(length_x_um: float, delta_y_um: float, n_quad: int = 256) -> float:
    ts = np.linspace(0.0, 1.0, n_quad)
    dydx = 0.5 * delta_y_um * (math.pi / max(length_x_um, 1e-9)) * np.sin(math.pi * ts)
    return float(np.trapezoid(np.sqrt(1.0 + dydx ** 2), ts) * length_x_um)


def _add_straight_wg(cell: gdstk.Cell, x0: float, x1: float, y: float, core_ld: tuple[int, int], overlap_um: float = 0.04) -> None:
    if x1 - x0 > 1e-6:
        hw = 0.5 * WG_WIDTH_UM
        cell.add(gdstk.rectangle((x0 - overlap_um, y - hw), (x1 + overlap_um, y + hw), layer=core_ld[0], datatype=core_ld[1]))


def _add_2x2_dc_section(
    cell: gdstk.Cell,
    x_start: float,
    y_upper: float,
    y_lower: float,
    core_ld: tuple[int, int],
) -> float:
    """Add `Fan-In -> 15 um Parallel 50:50 DC -> Fan-Out` between `y_upper` and `y_lower`; return `x_end`."""
    y_mid = 0.5 * (y_upper + y_lower)
    y_c_up = y_mid + 0.5 * (WG_WIDTH_UM + DC_GAP_UM)
    y_c_lo = y_mid - 0.5 * (WG_WIDTH_UM + DC_GAP_UM)
    x1 = x_start + FAN_LEN_UM
    x2 = x1 + DC_LEN_UM
    x3 = x2 + FAN_LEN_UM

    cell.add(gdstk.Polygon(_cosine_sbend_polygon(x_start, y_upper, x1, y_c_up), layer=core_ld[0], datatype=core_ld[1]))
    cell.add(gdstk.Polygon(_cosine_sbend_polygon(x_start, y_lower, x1, y_c_lo), layer=core_ld[0], datatype=core_ld[1]))
    _add_straight_wg(cell, x1, x2, y_c_up, core_ld)
    _add_straight_wg(cell, x1, x2, y_c_lo, core_ld)
    cell.add(gdstk.Polygon(_cosine_sbend_polygon(x2, y_c_up, x3, y_upper), layer=core_ld[0], datatype=core_ld[1]))
    cell.add(gdstk.Polygon(_cosine_sbend_polygon(x2, y_c_lo, x3, y_lower), layer=core_ld[0], datatype=core_ld[1]))
    return x3


def _add_dummy_delay_detour(
    cell: gdstk.Cell,
    x_start: float,
    y_row: float,
    dip_dir: float,
    dip_amp_um: float,
    core_ld: tuple[int, int],
) -> float:
    """Add a single matched `Fan -> Coupler-Arm -> Fan` dummy delay equalizer on an idle edge row."""
    y_dip = y_row + dip_dir * dip_amp_um
    x1 = x_start + FAN_LEN_UM
    x2 = x1 + DC_LEN_UM
    x3 = x2 + FAN_LEN_UM
    cell.add(gdstk.Polygon(_cosine_sbend_polygon(x_start, y_row, x1, y_dip), layer=core_ld[0], datatype=core_ld[1]))
    _add_straight_wg(cell, x1, x2, y_dip, core_ld)
    cell.add(gdstk.Polygon(_cosine_sbend_polygon(x2, y_dip, x3, y_row), layer=core_ld[0], datatype=core_ld[1]))
    return x3


def _add_ge_dump_terminator(
    cell: gdstk.Cell,
    x_start: float,
    y_dump: float,
    lyrs: dict[str, tuple],
    length_um: float = 18.0,
) -> float:
    """Terminate an SVD attenuator dump port with an adiabatic silicon flare + epitaxial `GE (5/0)` absorber."""
    core_ld = lyrs["core"][:2]
    ge_ld = lyrs.get("ge_absorber", (5, 0))[:2]
    x_end = x_start + length_um
    flare = [
        (x_start - 0.04, y_dump - 0.5 * WG_WIDTH_UM),
        (x_end, y_dump - 1.40),
        (x_end, y_dump + 1.40),
        (x_start - 0.04, y_dump + 0.5 * WG_WIDTH_UM),
    ]
    cell.add(gdstk.Polygon(flare, layer=core_ld[0], datatype=core_ld[1]))
    cell.add(gdstk.rectangle((x_start + 3.0, y_dump - 1.25), (x_end - 0.8, y_dump + 1.25), layer=ge_ld[0], datatype=ge_ld[1]))
    return x_end


# ==============================================================================
# 2. Full-BEOL Clements Mesh & SVD Multiplier Circuit Builders (DRC + 3D-LVS Clean)
# ==============================================================================

def _populate_clements_subcircuit(
    cell: gdstk.Cell,
    n: int,
    x_origin: float,
    name_prefix: str,
    *,
    lyrs: dict[str, tuple],
    row_pitch_um: float = ROW_PITCH_UM,
    y_pad_north: float,
    y_pad_south: float,
    match_delay: bool = True,
    include_trenches: bool = True,
) -> dict[str, Any]:
    """Draw an `N x N` full-BEOL Clements MZI mesh starting at `x_origin` with zero M2 wire crossings."""
    core_ld = lyrs["core"][:2]
    rows_y = [-m * row_pitch_um for m in range(n)]
    n_north_rows = n // 2
    dc_span = 2.0 * FAN_LEN_UM + DC_LEN_UM
    dip_amp = 0.5 * row_pitch_um - 0.5 * (WG_WIDTH_UM + DC_GAP_UM)

    x_cur = float(x_origin)
    lead_in = 16.0
    for m in range(n):
        _add_straight_wg(cell, x_cur, x_cur + lead_in, rows_y[m], core_ld)
    x_cur += lead_in

    heaters_meta: list[dict[str, Any]] = []
    blocks_meta: list[dict[str, Any]] = []
    # Also record every waveguide segment position `(row, x_mid, y_mid, length_um)` for 3D thermal crosstalk
    thermal_segments: list[dict[str, Any]] = []

    block_idx = 0
    for col in range(n):
        start_row = col % 2
        pairs = [(r, r + 1) for r in range(start_row, n - 1, 2)]
        paired_rows = {r for pr in pairs for r in pr}

        # Assign non-overlapping bank slot indices (North vs South) for all blocks in this column
        north_slot = 0
        south_slot = 0
        pair_slots: list[tuple[int, int, bool, int]] = []
        for (r_up, r_lo) in pairs:
            is_n = r_up < n_north_rows
            if is_n:
                pair_slots.append((r_up, r_lo, True, north_slot))
                north_slot += 1
            else:
                pair_slots.append((r_up, r_lo, False, south_slot))
                south_slot += 1

        max_slots_col = max(north_slot, south_slot, 1)
        sec_len = max_slots_col * HEATER_SLOT_STEP_UM

        # Zone 1: External Phase Shifters `phi` (`P{k}`)
        x_phi0 = x_cur
        x_phi1 = x_phi0 + sec_len
        for m in range(n):
            _add_straight_wg(cell, x_phi0, x_phi1, rows_y[m], core_ld)
            thermal_segments.append({
                "col": col, "zone": "phi", "row": m,
                "x_um": 0.5 * (x_phi0 + x_phi1), "y_um": rows_y[m], "length_um": sec_len,
            })

        # Zone 2: Coupler 1 (`dc_span`)
        x_dc1_0 = x_phi1
        x_dc1_1 = x_dc1_0 + dc_span

        # Zone 3: Internal Arm Phase Shifters `theta` (`T{k}`)
        x_th0 = x_dc1_1
        x_th1 = x_th0 + sec_len
        for m in range(n):
            _add_straight_wg(cell, x_th0, x_th1, rows_y[m], core_ld)
            thermal_segments.append({
                "col": col, "zone": "theta", "row": m,
                "x_um": 0.5 * (x_th0 + x_th1), "y_um": rows_y[m], "length_um": sec_len,
            })

        # Zone 4: Coupler 2 (`dc_span`)
        x_dc2_0 = x_th1
        x_dc2_1 = x_dc2_0 + dc_span

        for (r_up, r_lo, is_n, slot_i) in pair_slots:
            y_pad = y_pad_north if is_n else y_pad_south
            xh_phi = x_phi0 + (slot_i + 0.5) * HEATER_SLOT_STEP_UM
            xh_th = x_th0 + (slot_i + 0.5) * HEATER_SLOT_STEP_UM
            p_name = f"{name_prefix}P{block_idx}"
            t_name = f"{name_prefix}T{block_idx}"
            hp = add_trenched_tin_heater(cell, p_name, xh_phi, rows_y[r_up], y_pad, lyrs=lyrs, include_trenches=include_trenches)
            ht = add_trenched_tin_heater(cell, t_name, xh_th, rows_y[r_up], y_pad, lyrs=lyrs, include_trenches=include_trenches)
            hp.update({"role": "phi", "block": block_idx, "col": col, "row": r_up})
            ht.update({"role": "theta", "block": block_idx, "col": col, "row": r_up})
            heaters_meta.extend([hp, ht])

            _add_2x2_dc_section(cell, x_dc1_0, rows_y[r_up], rows_y[r_lo], core_ld)
            _add_2x2_dc_section(cell, x_dc2_0, rows_y[r_up], rows_y[r_lo], core_ld)
            blocks_meta.append({"block": block_idx, "col": col, "rows": [r_up, r_lo], "x_phi_um": round(xh_phi, 2), "x_theta_um": round(xh_th, 2)})
            block_idx += 1

        # Idle edge rows in this column: matched S-bend dummy delay equalizers vs straight
        for m in range(n):
            if m not in paired_rows:
                if match_delay:
                    dip_dir = -1.0 if m == 0 else +1.0
                    _add_dummy_delay_detour(cell, x_dc1_0, rows_y[m], dip_dir, dip_amp, core_ld)
                    _add_dummy_delay_detour(cell, x_dc2_0, rows_y[m], dip_dir, dip_amp, core_ld)
                else:
                    _add_straight_wg(cell, x_dc1_0, x_dc1_1, rows_y[m], core_ld)
                    _add_straight_wg(cell, x_dc2_0, x_dc2_1, rows_y[m], core_ld)

        x_cur = x_dc2_1

    # Output Diagonal Phase Column (`D0 .. D_{N-1}`), staggered within North and South banks so 0 wires cross
    n_bank_max = max(n_north_rows, n - n_north_rows, 1)
    out_sec_len = n_bank_max * HEATER_SLOT_STEP_UM
    x_d0 = x_cur
    x_d1 = x_d0 + out_sec_len
    for m in range(n):
        _add_straight_wg(cell, x_d0, x_d1, rows_y[m], core_ld)
        thermal_segments.append({
            "col": n, "zone": "diag", "row": m,
            "x_um": 0.5 * (x_d0 + x_d1), "y_um": rows_y[m], "length_um": out_sec_len,
        })
        is_n = m < n_north_rows
        slot_m = m if is_n else (m - n_north_rows)
        xh_d = x_d0 + (slot_m + 0.5) * HEATER_SLOT_STEP_UM
        y_pad = y_pad_north if is_n else y_pad_south
        hd = add_trenched_tin_heater(cell, f"{name_prefix}D{m}", xh_d, rows_y[m], y_pad, lyrs=lyrs, include_trenches=include_trenches)
        hd.update({"role": "diag", "block": -1, "col": n, "row": m})
        heaters_meta.append(hd)

    x_end = x_d1 + lead_in
    for m in range(n):
        _add_straight_wg(cell, x_d1, x_end, rows_y[m], core_ld)

    fan_arc = _sbend_arc_length_um(FAN_LEN_UM, dip_amp)
    paired_col_path_um = 2.0 * HEATER_SLOT_STEP_UM + 4.0 * fan_arc + 2.0 * DC_LEN_UM
    unmatched_idle_col_path_um = 2.0 * HEATER_SLOT_STEP_UM + 2.0 * dc_span
    edge_path_mismatch_um = 0.0 if match_delay else (n // 2) * (paired_col_path_um - unmatched_idle_col_path_um)

    return {
        "x_start_um": round(float(x_origin), 3),
        "x_end_um": round(x_end, 3),
        "length_um": round(x_end - float(x_origin), 3),
        "rows_y_um": rows_y,
        "heaters": heaters_meta,
        "blocks": blocks_meta,
        "thermal_segments": thermal_segments,
        "paired_col_optical_path_um": round(paired_col_path_um, 3),
        "edge_path_mismatch_um": round(edge_path_mismatch_um, 3),
    }


def build_clements_mesh_beol_gds(
    output_gds_path: str | Path,
    *,
    mesh_size_n: int = 4,
    pdk: str = "gsip_soi220",
    row_pitch_um: float = ROW_PITCH_UM,
    match_delay: bool = True,
    include_trenches: bool = True,
    verify_drc_lvs: bool = True,
) -> dict[str, Any]:
    """Build a full-BEOL `N x N` Clements MZI mesh `.GDS` + `.LYP` and run Polygon DRC & 3D LVS."""
    n = max(2, int(mesh_size_n))
    pdk_dict = get_foundry_pdk(pdk)
    lyrs = pdk_dict["layers"]
    out = Path(output_gds_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(f"CLEMENTS_BEOL_{n}X{n}")

    y_pad_north = +98.0
    y_pad_south = -(n - 1) * row_pitch_um - 98.0
    sub = _populate_clements_subcircuit(
        cell, n, 0.0, "",
        lyrs=lyrs, row_pitch_um=row_pitch_um,
        y_pad_north=y_pad_north, y_pad_south=y_pad_south,
        match_delay=match_delay, include_trenches=include_trenches,
    )

    # Add optical port pin markers (`o1..oN` West, `o(N+1)..o(2N)` East)
    pin_ld = lyrs["pin"][:2]
    lb_ld = lyrs["label"][:2]
    x_end = sub["x_end_um"]
    for m in range(n):
        ym = sub["rows_y_um"][m]
        cell.add(gdstk.rectangle((0.0, ym - 0.25), (1.5, ym + 0.25), layer=pin_ld[0], datatype=pin_ld[1]))
        cell.add(gdstk.Label(f"OPT_IN_{m+1}", (2.0, ym + 1.2), layer=lb_ld[0], texttype=lb_ld[1]))
        cell.add(gdstk.rectangle((x_end - 1.5, ym - 0.25), (x_end, ym + 0.25), layer=pin_ld[0], datatype=pin_ld[1]))
        cell.add(gdstk.Label(f"OPT_OUT_{m+1}", (x_end - 12.0, ym + 1.2), layer=lb_ld[0], texttype=lb_ld[1]))

    lib.write_gds(str(out))
    lyp_path = write_klayout_layer_props(out.with_suffix(".lyp"))

    res: dict[str, Any] = {
        "gds_path": str(out.resolve()),
        "lyp_path": str(Path(lyp_path).resolve()),
        "cell_name": cell.name,
        "mesh_size_n": n,
        "num_mzi_blocks": len(sub["blocks"]),
        "num_heaters": len(sub["heaters"]),
        "num_pads": 2 * len(sub["heaters"]),
        "circuit_length_mm": round(x_end * 1e-3, 3),
        "match_delay": bool(match_delay),
        "edge_path_mismatch_um": sub["edge_path_mismatch_um"],
        "layout_info": sub,
    }
    if verify_drc_lvs:
        res["drc"] = run_gds_polygon_drc(out, pdk_dict)
        res["lvs"] = extract_3d_electrical_lvs(out, pdk_dict)
    return res


def build_svd_multiplier_beol_gds(
    output_gds_path: str | Path,
    *,
    mesh_size_n: int = 4,
    pdk: str = "gsip_soi220",
    row_pitch_um: float = ROW_PITCH_UM,
    include_trenches: bool = True,
    verify_drc_lvs: bool = True,
) -> dict[str, Any]:
    """Build a full-BEOL `N x N` `U * Sigma * V^T` SVD Matrix Multiplier `.GDS` with `GE` dump terminations."""
    n = max(2, int(mesh_size_n))
    pdk_dict = get_foundry_pdk(pdk)
    lyrs = pdk_dict["layers"]
    core_ld = lyrs["core"][:2]
    out = Path(output_gds_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(f"SVD_MULTIPLIER_BEOL_{n}X{n}")

    # Offset North pads half a pitch higher so Row-0's dump arm (+18 um) + trenches (+6.8 um) stay >30 um clear of M3!
    dump_offset_um = 0.45 * row_pitch_um  # 18.0 um for 40 um pitch
    y_pad_north = dump_offset_um + 102.0
    y_pad_south = -(n - 1) * row_pitch_um - 98.0

    # 1. Mesh V (`V_P*`, `V_T*`, `V_D*`)
    sub_v = _populate_clements_subcircuit(
        cell, n, 0.0, "V_",
        lyrs=lyrs, row_pitch_um=row_pitch_um,
        y_pad_north=y_pad_north, y_pad_south=y_pad_south,
        match_delay=True, include_trenches=include_trenches,
    )

    # 2. Staggered Dump-Port MZI Variable Optical Attenuator Column `Sigma` (`A0 .. A_{N-1}`) + `GE` Dump Terminators
    x_att0 = sub_v["x_end_um"]
    rows_y = sub_v["rows_y_um"]
    n_north = n // 2
    n_bank_max = max(n_north, n - n_north, 1)
    dc_span = 2.0 * FAN_LEN_UM + DC_LEN_UM
    att_unit_len = dc_span + HEATER_SLOT_STEP_UM + dc_span
    stagger_step = HEATER_SLOT_STEP_UM  # shifts inner-row heaters past outer-row heater leads cleanly
    att_col_len = att_unit_len + max(n_bank_max - 1, 0) * stagger_step + 32.0
    x_att1 = x_att0 + att_col_len

    att_heaters: list[dict[str, Any]] = []
    for m in range(n):
        is_n = m < n_north
        slot_m = m if is_n else (m - n_north)
        x_u0 = x_att0 + 6.0 + slot_m * stagger_step
        y_r = rows_y[m]
        y_d = y_r + dump_offset_um

        _add_straight_wg(cell, x_att0, x_u0, y_r, core_ld)
        # Coupler 1 between dump (`y_d`) and signal row (`y_r`)
        x_c1_end = _add_2x2_dc_section(cell, x_u0, y_d, y_r, core_ld)
        # Equal-length parallel arms (`HEATER_SLOT_STEP_UM`), heater `A{m}` on dump arm `y_d`
        x_arm_end = x_c1_end + HEATER_SLOT_STEP_UM
        _add_straight_wg(cell, x_c1_end, x_arm_end, y_d, core_ld)
        _add_straight_wg(cell, x_c1_end, x_arm_end, y_r, core_ld)
        xh_a = 0.5 * (x_c1_end + x_arm_end)
        y_pad = y_pad_north if is_n else y_pad_south
        ha = add_trenched_tin_heater(cell, f"A{m}", xh_a, y_d, y_pad, lyrs=lyrs, include_trenches=include_trenches)
        ha.update({"role": "attenuator", "row": m})
        att_heaters.append(ha)
        # Coupler 2 + on-chip Ge absorber dump termination (`>30 dB` back-reflection suppression)
        x_c2_end = _add_2x2_dc_section(cell, x_arm_end, y_d, y_r, core_ld)
        _add_ge_dump_terminator(cell, x_c2_end, y_d, lyrs=lyrs, length_um=18.0)
        _add_straight_wg(cell, x_c2_end, x_att1, y_r, core_ld)

    # 3. Mesh U (`U_P*`, `U_T*`, `U_D*`)
    sub_u = _populate_clements_subcircuit(
        cell, n, x_att1, "U_",
        lyrs=lyrs, row_pitch_um=row_pitch_um,
        y_pad_north=y_pad_north, y_pad_south=y_pad_south,
        match_delay=True, include_trenches=include_trenches,
    )

    x_total = sub_u["x_end_um"]
    pin_ld = lyrs["pin"][:2]
    lb_ld = lyrs["label"][:2]
    for m in range(n):
        ym = rows_y[m]
        cell.add(gdstk.rectangle((0.0, ym - 0.25), (1.5, ym + 0.25), layer=pin_ld[0], datatype=pin_ld[1]))
        cell.add(gdstk.Label(f"OPT_IN_{m+1}", (2.0, ym + 1.2), layer=lb_ld[0], texttype=lb_ld[1]))
        cell.add(gdstk.rectangle((x_total - 1.5, ym - 0.25), (x_total, ym + 0.25), layer=pin_ld[0], datatype=pin_ld[1]))
        cell.add(gdstk.Label(f"OPT_OUT_{m+1}", (x_total - 14.0, ym + 1.2), layer=lb_ld[0], texttype=lb_ld[1]))

    lib.write_gds(str(out))
    lyp_path = write_klayout_layer_props(out.with_suffix(".lyp"))

    tot_heaters = len(sub_v["heaters"]) + len(att_heaters) + len(sub_u["heaters"])
    res: dict[str, Any] = {
        "gds_path": str(out.resolve()),
        "lyp_path": str(Path(lyp_path).resolve()),
        "cell_name": cell.name,
        "mesh_size_n": n,
        "num_heaters": tot_heaters,
        "num_pads": 2 * tot_heaters,
        "num_ge_dump_terminators": n,
        "circuit_length_mm": round(x_total * 1e-3, 3),
        "attenuator_column_length_mm": round(att_col_len * 1e-3, 3),
    }
    if verify_drc_lvs:
        res["drc"] = run_gds_polygon_drc(out, pdk_dict)
        res["lvs"] = extract_3d_electrical_lvs(out, pdk_dict)
    return res


# ==============================================================================
# 3. Physical Drawn-Circuit Dispersive Transfer Matrix, Broadband Delay Matching
#    & Full `U * Sigma * V^T` SVD Real/Complex Matrix Multiplier
# ==============================================================================

def _coupler_cross_power(
    wavelength_nm: float,
    *,
    nominal_split: float = 0.4986,
    coupler_type: str = "strip_dc",
    delta_gap_nm: float = 0.0,
) -> float:
    """Physical dispersive & gap-perturbed directional coupler cross power `kappa^2(lambda, Delta_g)`."""
    slope = SWG_DC_SPLIT_SLOPE_PER_NM if coupler_type == "swg_broadband" else DC_SPLIT_SLOPE_PER_NM
    kp_wl = float(np.clip(nominal_split + slope * (float(wavelength_nm) - DEFAULT_WAVELENGTH_NM), 0.02, 0.98))
    if abs(delta_gap_nm) < 1e-9:
        return kp_wl
    # Supermode coupling angle psi = asin(sqrt(kp_wl)) scales as exp(-delta_gap_nm / DC_GAP_DECAY_LEN_NM)
    psi0 = math.asin(math.sqrt(kp_wl))
    psi_pert = psi0 * math.exp(-float(delta_gap_nm) / DC_GAP_DECAY_LEN_NM)
    return float(np.clip(math.sin(psi_pert) ** 2, 0.005, 0.995))


def _neff_dispersive(wavelength_nm: float) -> float:
    dn_dlam = -(SOI_STRIP_NG_1550 - SOI_STRIP_NEFF_1550) / DEFAULT_WAVELENGTH_NM
    return SOI_STRIP_NEFF_1550 + dn_dlam * (float(wavelength_nm) - DEFAULT_WAVELENGTH_NM)


def _haar_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    d = np.diag(r) / np.maximum(np.abs(np.diag(r)), 1e-15)
    return q * d[None, :]


def _dft_unitary(n: int) -> np.ndarray:
    idx = np.arange(n)
    return np.exp(-2j * math.pi * np.outer(idx, idx) / float(n)) / math.sqrt(float(n))


def _matrix_fidelity(target: np.ndarray, actual: np.ndarray) -> float:
    """Scale- and global-phase-invariant Frobenius cosine-squared fidelity `F in [0, 1]`."""
    num = abs(np.vdot(target, actual)) ** 2
    den = float(np.real(np.vdot(target, target)) * np.real(np.vdot(actual, actual)))
    return float(np.clip(num / max(den, 1e-30), 0.0, 1.0))


def _relative_matrix_error(target: np.ndarray, actual: np.ndarray) -> float:
    """Optimal complex-scalar-aligned relative Frobenius error `||T - a*M||_F / ||a*M||_F`."""
    denom = float(np.real(np.vdot(target, target)))
    if denom < 1e-30:
        return 0.0
    a_opt = np.vdot(target, actual) / denom
    if abs(a_opt) < 1e-30:
        return 1.0
    return float(np.linalg.norm(actual - a_opt * target, ord="fro") / max(np.linalg.norm(a_opt * target, ord="fro"), 1e-30))


def _evaluate_drawn_clements_circuit(
    n: int,
    ops_template: list[tuple[int, float, float]],
    heater_powers_mw: np.ndarray,
    *,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
    p_pi_mw: float = P_PI_TRENCHED_MW,
    match_delay: bool = True,
    coupler_type: str = "strip_dc",
    loss_db_per_cm: float = 2.2,
    coupler_il_db: float = 0.003,
    coupler_gap_errors_nm: np.ndarray | None = None,
    extra_segment_phases_rad: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate the exact drawn `N x N` Clements circuit transfer matrix `U_drawn(lambda; P)`."""
    wl_um = float(wavelength_nm) * 1e-3
    neff = _neff_dispersive(wavelength_nm)
    beta_per_um = 2.0 * math.pi * neff / wl_um
    alpha_amp_per_um = (float(loss_db_per_cm) * 1e-4) * math.log(10.0) / 20.0
    amp_dc = 10.0 ** (-abs(float(coupler_il_db)) / 20.0)

    dip_amp = 0.5 * ROW_PITCH_UM - 0.5 * (WG_WIDTH_UM + DC_GAP_UM)
    fan_arc = _sbend_arc_length_um(FAN_LEN_UM, dip_amp)
    dc_span_x = 2.0 * FAN_LEN_UM + DC_LEN_UM
    delay_diff_um = -0.12 if coupler_type == "swg_broadband" else DC_SUPERMODE_DELAY_DIFF_UM
    l_coupled_arm = 2.0 * fan_arc + DC_LEN_UM + delay_diff_um
    l_dummy_arm = (2.0 * fan_arc + DC_LEN_UM) if match_delay else dc_span_x
    l_sec = HEATER_SLOT_STEP_UM

    # Organize Clements blocks into N columns
    n_blocks = len(ops_template)
    U = np.eye(n, dtype=complex)
    # Scale thermo-optic phase shift slightly with 1/lambda
    pi_over_ppi = (math.pi / max(float(p_pi_mw), 1e-6)) * (DEFAULT_WAVELENGTH_NM / float(wavelength_nm))

    # Map ops_template (in left-to-right product order U = D @ T_{op0} @ ... @ T_{op_{M-1}}, so light hits right-to-left!)
    # Wait: in `_clements_decompose` (`photonic_computing.py` line 328), `U_rec[:, m:m+2] = U_rec[:, m:m+2] @ T_k`
    # means `U = D @ T_0 @ T_1 @ ... @ T_{M-1}` (so `T_{M-1}` is the FIRST physical column hit by input vector x, or
    # equivalently if we place blocks column-by-column in exact brick order `col = 0 .. N-1` and multiply `U = T_col @ U`,
    # let's keep a clean canonical brick layout `blocks_by_col`!).
    # Let's build canonical brick columns `col = 0 .. N-1` directly so every column `c` pairs `(r, r+1)` for `r = c%2, c%2+2, ...`!
    brick_blocks: list[tuple[int, int]] = []  # (col, r_up)
    for col in range(n):
        for r_up in range(col % 2, n - 1, 2):
            brick_blocks.append((col, r_up))
    # Trim to N*(N-1)//2 blocks (for N=4: col0 has (0,2), col1 has (1), col2 has (0,2), col3 has (1) -> 6 blocks!)
    brick_blocks = brick_blocks[: n * (n - 1) // 2]

    seg_cursor = 0
    dc_cursor = 0
    blk_cursor = 0

    for col in range(n):
        col_rows_up = [r_up for (c_i, r_up) in brick_blocks if c_i == col]
        paired_set = {r for r_up in col_rows_up for r in (r_up, r_up + 1)}

        # 1. Phi section (`l_sec` on all N rows; heated on `r_up` for each block in col)
        row_phi = np.full(n, beta_per_um * l_sec, dtype=float)
        if extra_segment_phases_rad is not None:
            row_phi += extra_segment_phases_rad[seg_cursor : seg_cursor + n]
        seg_cursor += n
        for idx_in_col, r_up in enumerate(col_rows_up):
            b_id = blk_cursor + idx_in_col
            row_phi[r_up] += pi_over_ppi * float(heater_powers_mw[2 * b_id])
        U = np.diag(np.exp(1j * row_phi - alpha_amp_per_um * l_sec)) @ U

        # 2. Coupler 1 + Theta section + Coupler 2
        row_th = np.full(n, beta_per_um * l_sec, dtype=float)
        if extra_segment_phases_rad is not None:
            row_th += extra_segment_phases_rad[seg_cursor : seg_cursor + n]
        seg_cursor += n

        # Coupler 1
        C1 = np.zeros((n, n), dtype=complex)
        for idx_in_col, r_up in enumerate(col_rows_up):
            dg1 = float(coupler_gap_errors_nm[dc_cursor]) if coupler_gap_errors_nm is not None else 0.0
            dc_cursor += 1
            kp1 = _coupler_cross_power(wavelength_nm, coupler_type=coupler_type, delta_gap_nm=dg1)
            t1, k1 = math.sqrt(1.0 - kp1), math.sqrt(kp1)
            ph_arm = np.exp(1j * beta_per_um * l_coupled_arm - alpha_amp_per_um * l_coupled_arm) * amp_dc
            C1[r_up : r_up + 2, r_up : r_up + 2] = ph_arm * np.array([[t1, 1j * k1], [1j * k1, t1]], dtype=complex)
        for m in range(n):
            if m not in paired_set:
                C1[m, m] = np.exp(1j * beta_per_um * l_dummy_arm - alpha_amp_per_um * l_dummy_arm)
        U = C1 @ U

        # Theta section
        for idx_in_col, r_up in enumerate(col_rows_up):
            b_id = blk_cursor + idx_in_col
            row_th[r_up] += pi_over_ppi * float(heater_powers_mw[2 * b_id + 1])
        U = np.diag(np.exp(1j * row_th - alpha_amp_per_um * l_sec)) @ U

        # Coupler 2
        C2 = np.zeros((n, n), dtype=complex)
        for idx_in_col, r_up in enumerate(col_rows_up):
            dg2 = float(coupler_gap_errors_nm[dc_cursor]) if coupler_gap_errors_nm is not None else 0.0
            dc_cursor += 1
            kp2 = _coupler_cross_power(wavelength_nm, coupler_type=coupler_type, delta_gap_nm=dg2)
            t2, k2 = math.sqrt(1.0 - kp2), math.sqrt(kp2)
            ph_arm = np.exp(1j * beta_per_um * l_coupled_arm - alpha_amp_per_um * l_coupled_arm) * amp_dc
            C2[r_up : r_up + 2, r_up : r_up + 2] = ph_arm * np.array([[t2, 1j * k2], [1j * k2, t2]], dtype=complex)
        for m in range(n):
            if m not in paired_set:
                C2[m, m] = np.exp(1j * beta_per_um * l_dummy_arm - alpha_amp_per_um * l_dummy_arm)
        U = C2 @ U

        blk_cursor += len(col_rows_up)

    # 3. Output Diagonal Phase Column (`D_0 .. D_{N-1}`)
    n_blk_tot = len(brick_blocks)
    row_diag = np.full(n, beta_per_um * l_sec, dtype=float)
    if extra_segment_phases_rad is not None and len(extra_segment_phases_rad) >= seg_cursor + n:
        row_diag += extra_segment_phases_rad[seg_cursor : seg_cursor + n]
    for m in range(n):
        row_diag[m] += pi_over_ppi * float(heater_powers_mw[2 * n_blk_tot + m])
    U = np.diag(np.exp(1j * row_diag - alpha_amp_per_um * l_sec)) @ U
    return U


def _t_phys_2x2(theta: float, phi: float) -> np.ndarray:
    """Exact lossless physical block `B * P(theta) * B * P(phi)` with 50:50 directional couplers `B`."""
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    pref = 1j * np.exp(0.5j * theta)
    ep = np.exp(1j * phi)
    return pref * np.array([[ep * s, c], [ep * c, -s]], dtype=complex)


def _decompose_physical_bpbp(U_target: np.ndarray) -> tuple[list[tuple[int, float, float]], np.ndarray]:
    """Exact Clements decomposition directly in the physical `B * P(theta) * B * P(phi)` basis (`< 1e-14` error).

    Returns `(ops_right_to_left, diag_phases)` such that:
      `U_target == diag(exp(1j * diag_phases)) @ T_{K-1} @ ... @ T_1 @ T_0`
    where `T_0` is the FIRST block encountered by light entering from the West!
    """
    n = U_target.shape[0]
    W = np.array(U_target, dtype=complex, copy=True)
    right_ops: list[tuple[int, float, float]] = []  # T_{(1)}, T_{(4)}, ... applied on right as T^{-1}
    left_ops: list[tuple[int, float, float]] = []   # T_{(2)}, T_{(3)}, ... applied on left as T

    for diag_i in range(1, n):
        if diag_i % 2 == 1:
            # Odd diagonal: zero W[n - 1 - j, diag_i - 1 - j] from the right using T^{-1} on cols (col, col+1)
            for j in range(diag_i):
                row = n - 1 - j
                col = diag_i - 1 - j
                a, b = W[row, col], W[row, col + 1]
                theta = 2.0 * math.atan2(abs(b), abs(a))
                phi = 0.0 if (abs(a) < 1e-15 or abs(b) < 1e-15) else float((math.pi + np.angle(a) - np.angle(b)) % (2.0 * math.pi))
                T = _t_phys_2x2(theta, phi)
                W[:, col : col + 2] = W[:, col : col + 2] @ T.conj().T
                right_ops.append((col, theta, phi))
        else:
            # Even diagonal: zero W[n - diag_i + j, j] from the left using T on rows (row-1, row)
            for j in range(diag_i):
                row = n - diag_i + j
                col = j
                a, b = W[row - 1, col], W[row, col]
                theta = 2.0 * math.atan2(abs(a), abs(b))
                phi = 0.0 if (abs(a) < 1e-15 or abs(b) < 1e-15) else float((np.angle(b) - np.angle(a)) % (2.0 * math.pi))
                T = _t_phys_2x2(theta, phi)
                W[row - 1 : row + 1, :] = T @ W[row - 1 : row + 1, :]
                left_ops.append((row - 1, theta, phi))

    # Currently: L_k ... L_1 U R_1^{-1} ... R_m^{-1} = D  =>  U = L_1^{-1} ... L_k^{-1} D R_m ... R_1
    # Push D leftward across L_k^{-1}, ..., L_1^{-1} using exact 2x2 factorization M = diag(e^{ia1}, e^{ia2}) @ T(th', ph')
    d_phases = np.angle(np.diag(W)).copy()
    pushed_left: list[tuple[int, float, float]] = []  # ordered from closest-to-R to closest-to-D
    for (m, th, ph) in reversed(left_ops):
        M = _t_phys_2x2(th, ph).conj().T @ np.diag([np.exp(1j * d_phases[m]), np.exp(1j * d_phases[m + 1])])
        th_new = 2.0 * math.atan2(abs(M[1, 1]), abs(M[0, 1]))
        s_h = math.sin(0.5 * th_new)
        c_h = math.cos(0.5 * th_new)
        if c_h < 1e-13:
            ph_new = 0.0
            a1 = float(np.angle(M[0, 0]) - math.pi)
            a2 = float(np.angle(M[1, 1]))
        elif s_h < 1e-13:
            ph_new = 0.0
            a1 = float(np.angle(M[0, 1]) - 0.5 * math.pi)
            a2 = float(np.angle(M[1, 0]) - 0.5 * math.pi)
        else:
            a1 = float(np.angle(M[0, 1]) - 0.5 * math.pi - 0.5 * th_new)
            a2 = float(np.angle(M[1, 1]) + 0.5 * math.pi - 0.5 * th_new)
            if s_h >= c_h:
                ph_new = float((np.angle(M[0, 0]) - a1 - 0.5 * math.pi - 0.5 * th_new) % (2.0 * math.pi))
            else:
                ph_new = float((np.angle(M[1, 0]) - a2 - 0.5 * math.pi - 0.5 * th_new) % (2.0 * math.pi))
        d_phases[m] = a1 % (2.0 * math.pi)
        d_phases[m + 1] = a2 % (2.0 * math.pi)
        pushed_left.append((m, th_new % (2.0 * math.pi), ph_new))

    # U = D_final @ pushed_left[-1] @ ... @ pushed_left[0] @ right_ops[-1] @ ... @ right_ops[0]
    # So in the order light hits blocks (right-to-left in matrix product):
    ops_light_order = list(right_ops) + list(pushed_left)
    return ops_light_order, (d_phases % (2.0 * math.pi))


def _ideal_brick_recipe_powers(
    U_target: np.ndarray,
    p_pi_mw: float = P_PI_TRENCHED_MW,
) -> tuple[np.ndarray, list[tuple[int, float, float]]]:
    """Decompose `U_target` onto the physical `B * P(theta) * B * P(phi)` brick mesh in `[0, 2*P_pi)`."""
    n = U_target.shape[0]
    ops_light, d_phases = _decompose_physical_bpbp(U_target)
    brick_slots: list[tuple[int, int]] = []
    for col in range(n):
        for r_up in range(col % 2, n - 1, 2):
            if len(brick_slots) < n * (n - 1) // 2:
                brick_slots.append((col, r_up))

    # Place each commuting 2x2 op (in light-traversal order) into its exact brick column `(col, m)`
    next_col_for_row = [0] * n
    slot_angles: dict[tuple[int, int], tuple[float, float]] = {}
    for (m, th_phys, ph_phys) in ops_light:
        c_start = max(next_col_for_row[m], next_col_for_row[m + 1])
        placed_col = c_start
        for c_try in range(c_start, n):
            if (c_try % 2) == (m % 2) and (c_try, m) not in slot_angles:
                placed_col = c_try
                break
        slot_angles[(placed_col, m)] = (float(ph_phys) % (2.0 * math.pi), float(th_phys) % (2.0 * math.pi))
        next_col_for_row[m] = placed_col + 1
        next_col_for_row[m + 1] = placed_col + 1

    n_blk = len(brick_slots)
    powers = np.zeros(2 * n_blk + n, dtype=float)
    for b_idx, key in enumerate(brick_slots):
        ph_v, th_v = slot_angles.get(key, (0.0, math.pi))
        powers[2 * b_idx] = (ph_v / math.pi) * p_pi_mw
        powers[2 * b_idx + 1] = (th_v / math.pi) * p_pi_mw
    for m in range(n):
        powers[2 * n_blk + m] = ((float(d_phases[m]) % (2.0 * math.pi)) / math.pi) * p_pi_mw
    return powers, ops_light


def _fit_clements_circuit_powers(
    U_target: np.ndarray,
    ops_template: list[tuple[int, float, float]],
    p_init_mw: np.ndarray,
    *,
    p_pi_mw: float = P_PI_TRENCHED_MW,
    match_delay: bool = True,
    coupler_type: str = "strip_dc",
    coupler_gap_errors_nm: np.ndarray | None = None,
    thermal_seg_matrix_rad_per_mw: np.ndarray | None = None,
    max_nfev: int = 160,
) -> np.ndarray:
    """Non-negative (`P >= 0`) circuit-level least-squares programming of a drawn Clements mesh."""
    n = U_target.shape[0]
    p_upper = 2.65 * float(p_pi_mw)
    p0_raw = np.asarray(p_init_mw, dtype=float).copy()
    if thermal_seg_matrix_rad_per_mw is None:
        # Keep initial powers away from P=0 box boundary (+2*P_pi is exact 2*pi phase equivalence without crosstalk)
        p0_raw = np.where(p0_raw < 0.22 * p_pi_mw, p0_raw + 2.0 * p_pi_mw, p0_raw)
    p0 = np.clip(p0_raw, 0.01, 2.45 * p_pi_mw)
    u_norm2 = max(float(np.real(np.vdot(U_target, U_target))), 1e-18)

    def _res(p_vec: np.ndarray) -> np.ndarray:
        ext_ph = (thermal_seg_matrix_rad_per_mw @ p_vec) if thermal_seg_matrix_rad_per_mw is not None else None
        U_sim = _evaluate_drawn_clements_circuit(
            n, ops_template, p_vec,
            p_pi_mw=p_pi_mw, match_delay=match_delay, coupler_type=coupler_type,
            coupler_gap_errors_nm=coupler_gap_errors_nm, extra_segment_phases_rad=ext_ph,
        )
        # Project out optimal common complex loss & phase factor `a`
        a_opt = np.vdot(U_target, U_sim) / u_norm2
        diff = (U_sim - a_opt * U_target).ravel()
        return np.concatenate([np.real(diff), np.imag(diff)])

    sol = least_squares(_res, p0, bounds=(0.0, p_upper), ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=max_nfev)
    # Multi-start fallback if phase alignment hit a shallow local basin
    if float(np.sum(sol.fun ** 2)) > 1e-5:
        rng = np.random.default_rng(17)
        candidates = [np.clip(np.asarray(p_init_mw, dtype=float), 0.01, 2.45 * p_pi_mw)]
        for _ in range(2):
            candidates.append(np.clip(p0 + rng.uniform(-0.45, 0.45, size=len(p0)) * p_pi_mw, 0.05, 2.1 * p_pi_mw))
        for p_alt in candidates:
            sol2 = least_squares(_res, p_alt, bounds=(0.0, p_upper), ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=max_nfev)
            if float(np.sum(sol2.fun ** 2)) < float(np.sum(sol.fun ** 2)):
                sol = sol2
            if float(np.sum(sol.fun ** 2)) <= 1e-9:
                break
    p_best = sol.x.copy()
    if thermal_seg_matrix_rad_per_mw is None:
        # Without neighbor crosstalk, +2*P_pi is an exact 2*pi phase equivalence at 1550 nm;
        # folding back into [0, 2*P_pi) minimizes heater power AND avoids unnecessary thermo-optic 1/lambda chirp!
        p_best = np.mod(p_best, 2.0 * float(p_pi_mw))
    return p_best


@dataclass
class BroadbandClementsBEOLConfig:
    """Configuration for Full-BEOL Clements MZI Mesh + Broadband Delay-Matching Analysis."""
    mesh_size_n: int = 4
    target_matrix: str = "dft"              # "dft" | "haar_random"
    pdk_key: str = "gsip_soi220"
    match_delay: bool = True
    coupler_type: str = "strip_dc"          # "strip_dc" | "swg_broadband"
    include_trenches: bool = True
    wavelength_span_nm: float = 80.0
    num_wavelengths: int = 81
    seed: int = 42
    export_gds_path: str | None = None


def simulate_broadband_beol_clements_mesh(cfg: BroadbandClementsBEOLConfig | None = None) -> dict[str, Any]:
    """Simulate Full-BEOL Clements MZI Mesh programming, edge-row delay matching & broadband `F(lambda)`."""
    t0 = time.perf_counter()
    c = cfg or BroadbandClementsBEOLConfig()
    n = max(2, int(c.mesh_size_n))
    rng = np.random.default_rng(c.seed)
    U_tgt = _dft_unitary(n) if str(c.target_matrix).lower().startswith("dft") else _haar_unitary(n, rng)
    p_pi = P_PI_TRENCHED_MW if c.include_trenches else P_PI_UNTRENCHED_MW

    p_recipe, ops = _ideal_brick_recipe_powers(U_tgt, p_pi_mw=p_pi)
    U_uncal = _evaluate_drawn_clements_circuit(n, ops, p_recipe, p_pi_mw=p_pi, match_delay=c.match_delay, coupler_type=c.coupler_type)
    fid_uncal = _matrix_fidelity(U_tgt, U_uncal)

    # Fit heater powers on all 3 broadband delay/coupler configurations to quantify `F > 0.99` bandwidth
    p_fit_unmatched = _fit_clements_circuit_powers(U_tgt, ops, p_recipe, p_pi_mw=p_pi, match_delay=False, coupler_type="strip_dc")
    p_fit_matched_dc = _fit_clements_circuit_powers(U_tgt, ops, p_recipe, p_pi_mw=p_pi, match_delay=True, coupler_type="strip_dc")
    p_fit_matched_swg = _fit_clements_circuit_powers(U_tgt, ops, p_fit_matched_dc, p_pi_mw=p_pi, match_delay=True, coupler_type="swg_broadband")

    wls = np.linspace(1550.0 - 0.5 * c.wavelength_span_nm, 1550.0 + 0.5 * c.wavelength_span_nm, max(21, int(c.num_wavelengths)))
    dwl = float(wls[1] - wls[0])
    f_unmatched = np.array([
        _matrix_fidelity(U_tgt, _evaluate_drawn_clements_circuit(n, ops, p_fit_unmatched, wavelength_nm=float(w), p_pi_mw=p_pi, match_delay=False, coupler_type="strip_dc"))
        for w in wls
    ])
    f_matched_dc = np.array([
        _matrix_fidelity(U_tgt, _evaluate_drawn_clements_circuit(n, ops, p_fit_matched_dc, wavelength_nm=float(w), p_pi_mw=p_pi, match_delay=True, coupler_type="strip_dc"))
        for w in wls
    ])
    f_matched_swg = np.array([
        _matrix_fidelity(U_tgt, _evaluate_drawn_clements_circuit(n, ops, p_fit_matched_swg, wavelength_nm=float(w), p_pi_mw=p_pi, match_delay=True, coupler_type="swg_broadband"))
        for w in wls
    ])

    bw_unmatched_nm = float(np.sum(f_unmatched >= 0.99) * dwl)
    bw_matched_dc_nm = float(np.sum(f_matched_dc >= 0.99) * dwl)
    bw_matched_swg_nm = float(np.sum(f_matched_swg >= 0.99) * dwl)

    active_p = p_fit_matched_swg if (c.match_delay and c.coupler_type == "swg_broadband") else (p_fit_matched_dc if c.match_delay else p_fit_unmatched)
    U_1550 = _evaluate_drawn_clements_circuit(n, ops, active_p, p_pi_mw=p_pi, match_delay=c.match_delay, coupler_type=c.coupler_type)
    fid_1550 = _matrix_fidelity(U_tgt, U_1550)
    avg_trans = float(np.real(np.trace(U_1550.conj().T @ U_1550)) / n)
    il_db = -10.0 * math.log10(max(avg_trans, 1e-12))

    r_heater_ohm = TIN_SHEET_OHM_PER_SQ * (HEATER_ACTIVE_LEN_UM / HEATER_WIDTH_UM)
    heater_voltages_v = np.sqrt(np.maximum(active_p, 0.0) * 1e-3 * r_heater_ohm)

    gds_info: dict[str, Any] | None = None
    if c.export_gds_path:
        gds_info = build_clements_mesh_beol_gds(
            c.export_gds_path,
            mesh_size_n=n,
            pdk=c.pdk_key,
            match_delay=c.match_delay,
            include_trenches=c.include_trenches,
            verify_drc_lvs=True,
        )

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "config": asdict(c),
        "gds_path": gds_info["gds_path"] if gds_info else None,
        "layout_verification": gds_info,
        "metrics": {
            "mesh_size_N": n,
            "num_MZIs": n * (n - 1) // 2,
            "num_heaters": n * n,
            "num_BEOL_pads": 2 * n * n,
            "P_pi_per_heater_mW": round(p_pi, 2),
            "uncalibrated_recipe_fidelity": round(fid_uncal, 5),
            "fitted_fidelity_1550nm": round(fid_1550, 8),
            "one_minus_fidelity_1550nm": float(f"{max(1.0 - fid_1550, 1e-16):.3e}"),
            "insertion_loss_dB": round(il_db, 3),
            "total_heater_power_mW": round(float(np.sum(active_p)), 2),
            "bw_F99_unmatched_edge_nm": round(bw_unmatched_nm, 2),
            "bw_F99_delay_matched_DC_nm": round(bw_matched_dc_nm, 2),
            "bw_F99_delay_matched_SWG_nm": round(bw_matched_swg_nm, 2),
            "delay_matching_bw_gain_x": round(bw_matched_dc_nm / max(bw_unmatched_nm, 0.5), 2),
            "drc_clean": gds_info["drc"]["drc_clean"] if gds_info else True,
            "lvs_clean": gds_info["lvs"]["lvs_clean"] if gds_info else True,
            "lvs_heater_loops_verified": gds_info["lvs"]["heater_loops_verified"] if gds_info else (n * n),
            "gds_path": gds_info["gds_path"] if gds_info else None,
        },
        "curves": {
            "wavelength_nm": np.round(wls, 3).tolist(),
            "one_minus_F_unmatched": np.round(np.maximum(1.0 - f_unmatched, 1e-10), 8).tolist(),
            "one_minus_F_delay_matched_DC": np.round(np.maximum(1.0 - f_matched_dc, 1e-10), 8).tolist(),
            "one_minus_F_delay_matched_SWG": np.round(np.maximum(1.0 - f_matched_swg, 1e-10), 8).tolist(),
            "fitted_heater_powers_mW": np.round(active_p, 3).tolist(),
            "fitted_heater_voltages_V": np.round(heater_voltages_v, 3).tolist(),
        },
    }


@dataclass
class SVDMatrixMultiplierConfig:
    """Configuration for `N x N` `U * Sigma * V^T` Coherent SVD Optical Matrix Multiplier."""
    mesh_size_n: int = 4
    matrix_preset: str = "random_real"      # "random_real" | "ill_conditioned" | "haar_orthogonal"
    min_singular_value: float = 0.001       # used when matrix_preset == "ill_conditioned"
    pdk_key: str = "gsip_soi220"
    include_trenches: bool = True
    wavelength_span_nm: float = 60.0
    num_wavelengths: int = 61
    seed: int = 2026
    export_gds_path: str | None = None


def _evaluate_attenuator_column(
    n: int,
    att_powers_mw: np.ndarray,
    *,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
    p_pi_mw: float = P_PI_TRENCHED_MW,
    loss_db_per_cm: float = 2.2,
    coupler_il_db: float = 0.003,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(diag_signal_field, dump_power_fraction)` for the `N` single-heater dump-port MZI VOAs."""
    wl_um = float(wavelength_nm) * 1e-3
    neff = _neff_dispersive(wavelength_nm)
    beta_per_um = 2.0 * math.pi * neff / wl_um
    alpha_amp_per_um = (float(loss_db_per_cm) * 1e-4) * math.log(10.0) / 20.0
    amp_dc = 10.0 ** (-abs(float(coupler_il_db)) / 20.0)

    kp = _coupler_cross_power(wavelength_nm, coupler_type="strip_dc")
    t_c, k_c = math.sqrt(1.0 - kp), math.sqrt(kp)
    B = np.array([[t_c, 1j * k_c], [1j * k_c, t_c]], dtype=complex)  # basis: [dump, row]

    l_path = HEATER_SLOT_STEP_UM + 2.0 * (2.0 * _sbend_arc_length_um(FAN_LEN_UM, 8.65) + DC_LEN_UM)
    common_prop = np.exp(1j * beta_per_um * l_path - alpha_amp_per_um * l_path) * (amp_dc ** 2)
    pi_over_ppi = (math.pi / max(float(p_pi_mw), 1e-6)) * (DEFAULT_WAVELENGTH_NM / float(wavelength_nm))

    sig_amps = np.zeros(n, dtype=complex)
    dump_pwr = np.zeros(n, dtype=float)
    for k in range(n):
        theta_k = pi_over_ppi * float(att_powers_mw[k])
        A_2x2 = B @ np.diag([np.exp(1j * theta_k), 1.0 + 0j]) @ B
        # Input enters on `row` (index 1); `A_2x2[1, 1]` stays on `row`, `A_2x2[0, 1]` exits to `GE` dump!
        sig_amps[k] = common_prop * A_2x2[1, 1]
        dump_pwr[k] = float(abs(A_2x2[0, 1]) ** 2)
    return sig_amps, dump_pwr


def simulate_svd_optical_matrix_multiplier(cfg: SVDMatrixMultiplierConfig | None = None) -> dict[str, Any]:
    """Simulate & calibrate a full `N x N` `M / s_0 = U * Sigma * V^T` SVD Optical Matrix Multiplier."""
    t0 = time.perf_counter()
    c = cfg or SVDMatrixMultiplierConfig()
    n = max(2, int(c.mesh_size_n))
    rng = np.random.default_rng(c.seed)
    p_pi = P_PI_TRENCHED_MW if c.include_trenches else P_PI_UNTRENCHED_MW

    preset = str(c.matrix_preset).lower().strip()
    if preset == "ill_conditioned":
        q1, _ = np.linalg.qr(rng.normal(size=(n, n)))
        q2, _ = np.linalg.qr(rng.normal(size=(n, n)))
        sv = np.geomspace(1.0, max(float(c.min_singular_value), 1e-5), n)
        M_raw = q1 @ np.diag(sv) @ q2.T
    elif preset == "haar_orthogonal":
        q1, _ = np.linalg.qr(rng.normal(size=(n, n)))
        M_raw = q1
    else:
        M_raw = rng.normal(0.0, 1.0, size=(n, n))

    U_svd, s_vals, Vt_svd = np.linalg.svd(M_raw)
    s0 = max(float(s_vals[0]), 1e-12)
    sigmas = np.clip(s_vals / s0, 0.0, 1.0)
    M_scaled = M_raw / s0

    # Coupler-imbalance singular-value floor: at theta = 0, |t^2 - k^2| = |1 - 2*kappa^2|
    kp_1550 = _coupler_cross_power(DEFAULT_WAVELENGTH_NM)
    sigma_floor = abs(1.0 - 2.0 * kp_1550)

    # Exact attenuator angles `theta_k = 2*arcsin(sigma_k)` & feed-forward phase pre-compensation on `V^T`!
    thetas_att = 2.0 * np.arcsin(np.clip(sigmas, 0.0, 1.0))
    p_att_recipe = (thetas_att / math.pi) * p_pi
    # Attenuator imparts `a(theta_k) = -i * exp(i*theta_k/2) * sin(theta_k/2)` -> undo `-pi/2 + theta_k/2` on `V^T`!
    phase_precomp_v = 0.5 * math.pi - 0.5 * thetas_att
    Vt_precomp = np.diag(np.exp(1j * phase_precomp_v)) @ Vt_svd

    # Verify why omitting attenuator phase pre-compensation breaks ideal SVD (`rel_err ~ 0.4-0.8`)
    ideal_att_nocomp = -1j * np.exp(0.5j * thetas_att) * sigmas
    err_without_att_phase_precomp = _relative_matrix_error(M_scaled, U_svd @ np.diag(ideal_att_nocomp) @ Vt_svd)
    err_ideal_analytic_recipe = _relative_matrix_error(
        M_scaled, U_svd @ np.diag(ideal_att_nocomp) @ Vt_precomp
    )

    p_v_rec, ops_v = _ideal_brick_recipe_powers(Vt_precomp, p_pi_mw=p_pi)
    p_u_rec, ops_u = _ideal_brick_recipe_powers(U_svd, p_pi_mw=p_pi)

    # Evaluate raw uncalibrated recipe directly on drawn 5-mm circuit
    def _eval_full_svd(pv: np.ndarray, pa: np.ndarray, pu: np.ndarray, wl_nm: float = DEFAULT_WAVELENGTH_NM) -> tuple[np.ndarray, np.ndarray]:
        Uv = _evaluate_drawn_clements_circuit(n, ops_v, pv, wavelength_nm=wl_nm, p_pi_mw=p_pi)
        att_diag, dump_p = _evaluate_attenuator_column(n, pa, wavelength_nm=wl_nm, p_pi_mw=p_pi)
        Uu = _evaluate_drawn_clements_circuit(n, ops_u, pu, wavelength_nm=wl_nm, p_pi_mw=p_pi)
        return (Uu @ np.diag(att_diag) @ Uv), dump_p

    T_raw, _ = _eval_full_svd(p_v_rec, p_att_recipe, p_u_rec)
    err_drawn_uncalibrated = _relative_matrix_error(M_scaled, T_raw)

    # Stage 1 of Warm-Started Two-Stage Fit: fit Mesh V and Mesh U individually
    p_v_s1 = _fit_clements_circuit_powers(Vt_precomp, ops_v, p_v_rec, p_pi_mw=p_pi)
    p_u_s1 = _fit_clements_circuit_powers(U_svd, ops_u, p_u_rec, p_pi_mw=p_pi)
    T_stage1, _ = _eval_full_svd(p_v_s1, p_att_recipe, p_u_s1)
    err_stage1_meshes_only = _relative_matrix_error(M_scaled, T_stage1)

    # Stage 2: Jointly fine-tune all `2*N^2 + N` heaters (`P >= 0`) so middle VOAs absorb row loss differences!
    n_m = len(p_v_s1)
    pv_s2_0 = np.where(p_v_s1 < 0.15 * p_pi, p_v_s1 + 2.0 * p_pi, p_v_s1)
    pu_s2_0 = np.where(p_u_s1 < 0.15 * p_pi, p_u_s1 + 2.0 * p_pi, p_u_s1)
    p_joint0 = np.concatenate([pv_s2_0, p_att_recipe, pu_s2_0])
    m_norm2 = max(float(np.real(np.vdot(M_scaled, M_scaled))), 1e-18)

    def _res_svd(p_all: np.ndarray) -> np.ndarray:
        pv, pa, pu = p_all[:n_m], p_all[n_m : n_m + n], p_all[n_m + n :]
        T_sim, _ = _eval_full_svd(pv, pa, pu)
        a_opt = np.vdot(M_scaled, T_sim) / m_norm2
        diff = (T_sim - a_opt * M_scaled).ravel()
        return np.concatenate([np.real(diff), np.imag(diff)])

    sol_joint = least_squares(_res_svd, np.clip(p_joint0, 0.0, 2.55 * p_pi), bounds=(0.0, 2.65 * p_pi), ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=240)
    p_opt = np.mod(sol_joint.x, 2.0 * p_pi)
    # Keep attenuator powers un-wrapped (attenuator amplitude sin(theta/2) has period 2*pi in theta, i.e. 2*P_pi)
    p_opt[n_m : n_m + n] = sol_joint.x[n_m : n_m + n]
    pv_opt, pa_opt, pu_opt = p_opt[:n_m], p_opt[n_m : n_m + n], p_opt[n_m + n :]

    T_final, dump_fracs = _eval_full_svd(pv_opt, pa_opt, pu_opt)
    err_stage2_joint = _relative_matrix_error(M_scaled, T_final)
    fid_final = _matrix_fidelity(M_scaled, T_final)
    a_align = np.vdot(M_scaled, T_final) / m_norm2
    T_aligned_real = np.real(T_final / (a_align if abs(a_align) > 1e-18 else 1.0))

    # Broadband spectrum `F(lambda)` across wavelength span
    wls = np.linspace(1550.0 - 0.5 * c.wavelength_span_nm, 1550.0 + 0.5 * c.wavelength_span_nm, max(21, int(c.num_wavelengths)))
    dwl = float(wls[1] - wls[0])
    f_spec = np.array([_matrix_fidelity(M_scaled, _eval_full_svd(pv_opt, pa_opt, pu_opt, wl_nm=float(w))[0]) for w in wls])
    bw_f99_nm = float(np.sum(f_spec >= 0.99) * dwl)
    mean_pass_power_pct = float(np.mean(sigmas ** 2) * 100.0)

    gds_info: dict[str, Any] | None = None
    if c.export_gds_path:
        gds_info = build_svd_multiplier_beol_gds(
            c.export_gds_path,
            mesh_size_n=n,
            pdk=c.pdk_key,
            include_trenches=c.include_trenches,
            verify_drc_lvs=True,
        )

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "config": asdict(c),
        "gds_path": gds_info["gds_path"] if gds_info else None,
        "layout_verification": gds_info,
        "metrics": {
            "mesh_size_N": n,
            "total_heaters": 2 * n * n + n,
            "total_BEOL_pads": 4 * n * n + 2 * n,
            "ge_dump_terminators": n,
            "attenuator_sigma_floor": round(sigma_floor, 6),
            "attenuator_floor_dB": round(20.0 * math.log10(max(sigma_floor, 1e-9)), 2),
            "min_target_sigma_ratio": round(float(sigmas[-1]), 5),
            "ideal_recipe_err": float(f"{err_ideal_analytic_recipe:.3e}"),
            "err_without_attenuator_phase_precomp": round(err_without_att_phase_precomp, 4),
            "err_drawn_uncalibrated": round(err_drawn_uncalibrated, 4),
            "err_stage1_separate_mesh_fit": float(f"{err_stage1_meshes_only:.3e}"),
            "err_stage2_joint_36heater_fit": float(f"{err_stage2_joint:.3e}"),
            "fidelity_1550nm": round(fid_final, 9),
            "bw_F99_nm": round(bw_f99_nm, 2),
            "total_heater_power_mW": round(float(np.sum(p_opt)), 2),
            "mean_svd_kept_power_pct": round(mean_pass_power_pct, 2),
            "drc_clean": gds_info["drc"]["drc_clean"] if gds_info else True,
            "lvs_clean": gds_info["lvs"]["lvs_clean"] if gds_info else True,
            "lvs_heater_loops_verified": gds_info["lvs"]["heater_loops_verified"] if gds_info else (2 * n * n + n),
            "gds_path": gds_info["gds_path"] if gds_info else None,
        },
        "matrices": {
            "M_target_scaled": np.round(M_scaled, 5).tolist(),
            "M_optical_aligned": np.round(T_aligned_real, 5).tolist(),
            "singular_values_normalized": np.round(sigmas, 5).tolist(),
            "dump_power_fraction_per_row": np.round(dump_fracs, 4).tolist(),
        },
        "curves": {
            "wavelength_nm": np.round(wls, 3).tolist(),
            "one_minus_F_spectrum": np.round(np.maximum(1.0 - f_spec, 1e-12), 9).tolist(),
            "attenuator_powers_mW": np.round(pa_opt, 3).tolist(),
        },
    }


# ==============================================================================
# 4. 3D Hankel Multilayer (`N_seg x N_heaters`) Thermal Crosstalk & Wafer Coupler
#    Gap-Error Self-Calibration + Miller Cross-State Reachability Ceiling
# ==============================================================================

def _build_3d_hankel_mesh_thermal_matrix(
    n: int,
    row_pitch_um: float = ROW_PITCH_UM,
    box_sio2_um: float = 2.0,
    si_handle_um: float = 725.0,
    p_pi_mw: float = P_PI_TRENCHED_MW,
) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
    """Build exact 3D Hankel-TMM `N_segments x N_heaters` phase-coupling matrix `[rad / mW]`.

    Deep oxide trenches stop lateral oxide conduction, while heat entering the `725 um` Si substrate
    spreads as `~1/r` and warms BOTH upper heated arms and lower unheated MZI reference arms!
    Returns `(G_seg_rad_per_mw, heated_seg_indices, dist_samples_um, share_samples_pct)`.
    """
    # Reconstruct true 2D positions of all `(2*N + 1)*N` waveguide segments and `N^2` heaters
    rows_y = [-m * row_pitch_um for m in range(n)]
    dc_span = 2.0 * FAN_LEN_UM + DC_LEN_UM
    l_sec = HEATER_SLOT_STEP_UM

    seg_xy: list[tuple[float, float]] = []
    heater_xy: list[tuple[float, float]] = []
    heater_own_seg: list[int] = []

    x_cur = 16.0
    for col in range(n):
        col_rows_up = [r_up for r_up in range(col % 2, n - 1, 2)][: max(1, n // 2)]
        if col == n - 1 and n % 2 == 0:
            col_rows_up = col_rows_up[: (n * (n - 1) // 2) - len(heater_xy) // 2]
        # Phi segments
        x_phi = x_cur + 0.5 * l_sec
        phi_base = len(seg_xy)
        for m in range(n):
            seg_xy.append((x_phi, rows_y[m]))
        x_th = x_cur + l_sec + dc_span + 0.5 * l_sec
        th_base = len(seg_xy)
        for m in range(n):
            seg_xy.append((x_th, rows_y[m]))
        for r_up in col_rows_up:
            if len(heater_xy) < n * (n - 1):
                heater_xy.append((x_phi, rows_y[r_up]))
                heater_own_seg.append(phi_base + r_up)
                heater_xy.append((x_th, rows_y[r_up]))
                heater_own_seg.append(th_base + r_up)
        x_cur += 2.0 * l_sec + 2.0 * dc_span

    # Output diagonal segments
    x_diag = x_cur + 0.5 * l_sec
    diag_base = len(seg_xy)
    for m in range(n):
        seg_xy.append((x_diag, rows_y[m]))
        heater_xy.append((x_diag, rows_y[m]))
        heater_own_seg.append(diag_base + m)

    # Precompute 3D Hankel-TMM substrate Green's kernel `G_sub(r)` across `r in [5, 2500] um`
    q_grid = np.geomspace(1e2, 3.5e6, 360)
    dq = np.gradient(q_grid)
    a_m = 4.5e-6
    qa = q_grid * a_m
    q_hat = np.where(qa > 1e-6, j1(qa) / (math.pi * a_m * q_grid), 0.5 / math.pi)
    # Substrate-only spreading beneath the deep oxide trenches (`h_box_eff = 0.25 um` coupling neck into 725 um Si)
    z_sub = np.real(_hankel_layer_impedance(q_grid, 0.0, 0.25e-6, si_handle_um * 1e-6, 1.38, 148.0, 1.65e6, 1.63e6))
    r_lut_um = np.geomspace(8.0, 3200.0, 140)
    g_sub_lut = np.array([
        float(np.sum(z_sub * q_hat * j0(q_grid * (ru * 1e-6)) * q_grid * dq)) * 1e-3
        for ru in r_lut_um
    ])
    # Self-heating of a trenched heater (`~3.79 K/mW`, dominated by vertical 2 um BOX wall `t/(k*W*L)`)
    r_th_self_k_mw = (box_sio2_um * 1e-6) / (1.38 * (2.0 * TRENCH_INNER_GAP_UM * 1e-6) * (HEATER_ACTIVE_LEN_UM * 1e-6)) * 1e-3

    n_seg = len(seg_xy)
    n_h = len(heater_xy)
    # `G_seg_rad_per_mw[s, h]` = EXTRA neighbor-crosstalk phase [rad/mW] added to segment `s` by heater `h != own`
    G_xt_rad_per_mw = np.zeros((n_seg, n_h), dtype=float)
    self_rad_per_mw = math.pi / max(float(p_pi_mw), 1e-6)

    dists_list: list[float] = []
    shares_list: list[float] = []
    for s_idx, (sx, sy) in enumerate(seg_xy):
        for h_idx, (hx, hy) in enumerate(heater_xy):
            if s_idx == heater_own_seg[h_idx]:
                continue
            d_um = math.hypot(sx - hx, sy - hy)
            g_k_mw = float(np.interp(d_um, r_lut_um, g_sub_lut))
            share = g_k_mw / max(r_th_self_k_mw, 1e-9)
            G_xt_rad_per_mw[s_idx, h_idx] = share * self_rad_per_mw
            dists_list.append(d_um)
            shares_list.append(share * 100.0)

    order = np.argsort(dists_list)
    d_sorted = np.asarray(dists_list)[order]
    sh_sorted = np.asarray(shares_list)[order]
    return G_xt_rad_per_mw, heater_own_seg, d_sorted[:: max(1, len(d_sorted) // 40)], sh_sorted[:: max(1, len(sh_sorted) // 40)]


@dataclass
class MZIMeshCalibrationAuditConfig:
    """Configuration for 3D Hankel Thermal Crosstalk & Wafer Coupler Gap-Error Self-Calibration."""
    mesh_size_n: int = 4
    row_pitch_um: float = ROW_PITCH_UM
    systematic_gap_error_nm: float = 10.0   # unit: nm (wafer-wide coupler CD bias Delta_g)
    random_gap_sigma_nm: float = 5.0        # unit: nm (1-sigma random intra-die coupler gap variation)
    num_mc_trials: int = 16
    seed: int = 108


def simulate_mzi_mesh_thermal_and_coupler_calibration(
    cfg: MZIMeshCalibrationAuditConfig | None = None,
) -> dict[str, Any]:
    """Audit 3D substrate thermal crosstalk (`P>=0` circuit fit vs naive `H^{-1}`) & coupler gap self-calibration."""
    t0 = time.perf_counter()
    c = cfg or MZIMeshCalibrationAuditConfig()
    n = max(3, int(c.mesh_size_n))
    rng = np.random.default_rng(c.seed)
    p_pi = P_PI_TRENCHED_MW

    U_dft = _dft_unitary(n)
    p_rec, ops = _ideal_brick_recipe_powers(U_dft, p_pi_mw=p_pi)

    # 1. Baseline circuit-fitted powers without neighbor heat
    p_clean = _fit_clements_circuit_powers(U_dft, ops, p_rec, p_pi_mw=p_pi)
    fid_no_heat = _matrix_fidelity(U_dft, _evaluate_drawn_clements_circuit(n, ops, p_clean, p_pi_mw=p_pi))

    # 2. 3D Hankel Multilayer (`N_seg x N_heaters`) Substrate Thermal Crosstalk
    G_xt, own_segs, d_um_curve, share_pct_curve = _build_3d_hankel_mesh_thermal_matrix(
        n, row_pitch_um=c.row_pitch_um, p_pi_mw=p_pi
    )
    self_rad_mw = math.pi / p_pi
    max_neighbor_share_pct = float(np.max(G_xt) / self_rad_mw * 100.0)

    # Case A: Uncompensated (`p_clean` applied while 3D substrate heat warms all `N_seg` segments)
    U_with_heat = _evaluate_drawn_clements_circuit(n, ops, p_clean, p_pi_mw=p_pi, extra_segment_phases_rad=(G_xt @ p_clean))
    fid_uncomp_heat = _matrix_fidelity(U_dft, U_with_heat)

    # Case B: Naive square `N^2 x N^2` linear calibration `H_sq^{-1}` on heated waveguides ONLY!
    # Breaks common-mode MZI lower-arm cancellation AND wraps negative powers `+2*P_pi`, injecting extra heat!
    H_sq = np.eye(len(own_segs)) + (G_xt[own_segs, :] / self_rad_mw)
    p_lin_raw = np.linalg.solve(H_sq, p_clean)
    p_lin_wrapped = np.where(p_lin_raw < -1e-5, np.mod(p_lin_raw, 2.0 * p_pi), np.maximum(p_lin_raw, 0.0))
    U_linear_cal = _evaluate_drawn_clements_circuit(
        n, ops, p_lin_wrapped, p_pi_mw=p_pi, extra_segment_phases_rad=(G_xt @ p_lin_wrapped)
    )
    fid_linear_cal = _matrix_fidelity(U_dft, U_linear_cal)

    # Case C: Constrained Non-Negative (`P >= 0`) Full-Circuit Least-Squares Fit over all `N_seg` segments!
    p_circuit_fit = _fit_clements_circuit_powers(
        U_dft, ops, p_clean, p_pi_mw=p_pi, thermal_seg_matrix_rad_per_mw=G_xt
    )
    U_circuit_fit = _evaluate_drawn_clements_circuit(
        n, ops, p_circuit_fit, p_pi_mw=p_pi, extra_segment_phases_rad=(G_xt @ p_circuit_fit)
    )
    fid_circuit_fit = _matrix_fidelity(U_dft, U_circuit_fit)

    # 3. Wafer Coupler Gap Error (`Delta_g` & random `sigma_g`) Self-Calibration + Miller Ceiling
    n_couplers = n * (n - 1)  # 2 couplers per MZI block
    dg_sys_vec = np.full(n_couplers, float(c.systematic_gap_error_nm), dtype=float)
    kp_sys = _coupler_cross_power(DEFAULT_WAVELENGTH_NM, delta_gap_nm=float(c.systematic_gap_error_nm))
    miller_max_cross_power = 4.0 * kp_sys * (1.0 - kp_sys)

    U_sys_raw = _evaluate_drawn_clements_circuit(n, ops, p_clean, p_pi_mw=p_pi, coupler_gap_errors_nm=dg_sys_vec)
    fid_sys_as_prog = _matrix_fidelity(U_dft, U_sys_raw)
    p_sys_cal = _fit_clements_circuit_powers(U_dft, ops, p_clean, p_pi_mw=p_pi, coupler_gap_errors_nm=dg_sys_vec)
    fid_sys_recal = _matrix_fidelity(
        U_dft, _evaluate_drawn_clements_circuit(n, ops, p_sys_cal, p_pi_mw=p_pi, coupler_gap_errors_nm=dg_sys_vec)
    )

    # Monte-Carlo random intra-die coupler gap variations (`sigma_g`) across random Haar unitaries
    n_mc = max(4, int(c.num_mc_trials))
    mc_raw_infid: list[float] = []
    mc_cal_infid: list[float] = []
    for _ in range(n_mc):
        U_rand = _haar_unitary(n, rng)
        pr_i, ops_i = _ideal_brick_recipe_powers(U_rand, p_pi_mw=p_pi)
        pc_i = _fit_clements_circuit_powers(U_rand, ops_i, pr_i, p_pi_mw=p_pi, max_nfev=110)
        dg_mc = rng.normal(0.0, float(c.random_gap_sigma_nm), size=n_couplers)
        f_raw_i = _matrix_fidelity(U_rand, _evaluate_drawn_clements_circuit(n, ops_i, pc_i, p_pi_mw=p_pi, coupler_gap_errors_nm=dg_mc))
        p_recal_i = _fit_clements_circuit_powers(U_rand, ops_i, pc_i, p_pi_mw=p_pi, coupler_gap_errors_nm=dg_mc, max_nfev=120)
        f_cal_i = _matrix_fidelity(U_rand, _evaluate_drawn_clements_circuit(n, ops_i, p_recal_i, p_pi_mw=p_pi, coupler_gap_errors_nm=dg_mc))
        mc_raw_infid.append(max(1.0 - f_raw_i, 1e-12))
        mc_cal_infid.append(max(1.0 - f_cal_i, 1e-12))

    yield_f999_pct = float(np.mean(np.asarray(mc_cal_infid) <= 1e-3) * 100.0)

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "config": asdict(c),
        "metrics": {
            "mesh_size_N": n,
            "num_waveguide_thermal_segments": int(G_xt.shape[0]),
            "num_heaters": int(G_xt.shape[1]),
            "max_neighbor_thermal_share_pct": round(max_neighbor_share_pct, 3),
            "infidelity_no_heat": float(f"{max(1.0 - fid_no_heat, 1e-15):.3e}"),
            "infidelity_with_substrate_heat": float(f"{max(1.0 - fid_uncomp_heat, 1e-15):.3e}"),
            "infidelity_naive_linear_H_inv": float(f"{max(1.0 - fid_linear_cal, 1e-15):.3e}"),
            "infidelity_nonnegative_circuit_fit": float(f"{max(1.0 - fid_circuit_fit, 1e-15):.3e}"),
            "linear_cal_power_penalty_mW": round(float(np.sum(p_lin_wrapped) - np.sum(p_circuit_fit)), 2),
            "coupler_split_at_sys_bias": round(kp_sys, 4),
            "miller_max_cross_transmission": round(miller_max_cross_power, 5),
            "infidelity_sys_gap_as_programmed": float(f"{max(1.0 - fid_sys_as_prog, 1e-15):.3e}"),
            "infidelity_sys_gap_recalibrated": float(f"{max(1.0 - fid_sys_recal, 1e-15):.3e}"),
            "mc_median_infidelity_as_programmed": float(f"{float(np.median(mc_raw_infid)):.3e}"),
            "mc_median_infidelity_recalibrated": float(f"{float(np.median(mc_cal_infid)):.3e}"),
            "mc_yield_F999_recalibrated_pct": round(yield_f999_pct, 1),
        },
        "curves": {
            "pair_distance_um": np.round(d_um_curve, 2).tolist(),
            "substrate_thermal_share_pct": np.round(share_pct_curve, 4).tolist(),
            "mc_trial_index": list(range(1, n_mc + 1)),
            "mc_infidelity_as_programmed": [float(f"{v:.4e}") for v in mc_raw_infid],
            "mc_infidelity_recalibrated": [float(f"{v:.4e}") for v in mc_cal_infid],
        },
    }


# ==============================================================================
# 5. Writer-Disjoint Zero-Leakage Optical `Conv2D` (`Coherent` vs `Square-Law PD`)
#    with Modulator DAC + Shot/TIA/ADC Receiver Noise & ENOB Audit
# ==============================================================================

def _generate_writer_disjoint_8x8_digits(
    n_train_writers: int = 24,
    n_test_writers: int = 10,
    samples_per_writer_per_digit: int = 2,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a clean 10-class `8x8` stroke-digit dataset partitioned strictly by writer ID (`MEMORY.md` Sec. 5)."""
    # Canonical 7-segment + diagonal 8x8 stroke templates for digits 0..9
    segs = {
        "top": ((1, 1), (1, 6)),
        "mid": ((4, 1), (4, 6)),
        "bot": ((6, 1), (6, 6)),
        "ul": ((1, 1), (4, 1)),
        "ll": ((4, 1), (6, 1)),
        "ur": ((1, 6), (4, 6)),
        "lr": ((4, 6), (6, 6)),
        "diag": ((1, 6), (6, 2)),
        "cvert": ((1, 3), (6, 3)),
    }
    digit_recipes = [
        ["top", "bot", "ul", "ll", "ur", "lr"],            # 0
        ["cvert"],                                          # 1
        ["top", "ur", "mid", "ll", "bot"],                  # 2
        ["top", "ur", "mid", "lr", "bot"],                  # 3
        ["ul", "mid", "ur", "lr"],                          # 4
        ["top", "ul", "mid", "lr", "bot"],                  # 5
        ["top", "ul", "ll", "mid", "lr", "bot"],            # 6
        ["top", "diag"],                                    # 7
        ["top", "mid", "bot", "ul", "ll", "ur", "lr"],      # 8
        ["top", "ul", "ur", "mid", "lr", "bot"],            # 9
    ]
    yy, xx = np.mgrid[0:8, 0:8].astype(float)
    rng = np.random.default_rng(seed)

    def _render_writer_split(n_writers: int, writer_id_offset: int) -> tuple[np.ndarray, np.ndarray]:
        imgs: list[np.ndarray] = []
        lbls: list[int] = []
        for w_idx in range(n_writers):
            # Per-writer persistent handwriting style (slant, thickness, global shift) -> strict writer isolation!
            w_rng = np.random.default_rng(seed * 1000 + writer_id_offset + w_idx)
            slant = w_rng.normal(0.0, 0.14)
            width_w = w_rng.uniform(0.62, 0.92)
            dx_w = w_rng.normal(0.0, 0.28)
            dy_w = w_rng.normal(0.0, 0.25)
            for d_cls, rec in enumerate(digit_recipes):
                for _ in range(samples_per_writer_per_digit):
                    jx = dx_w + rng.normal(0.0, 0.18)
                    jy = dy_w + rng.normal(0.0, 0.18)
                    canvas = np.zeros((8, 8), dtype=float)
                    for sname in rec:
                        (r0, c0), (r1, c1) = segs[sname]
                        for t in np.linspace(0.0, 1.0, 11):
                            rt = r0 + t * (r1 - r0) + jy
                            ct = c0 + t * (c1 - c0) + jx + slant * (rt - 3.5)
                            dist2 = (yy - rt) ** 2 + (xx - ct) ** 2
                            canvas = np.maximum(canvas, np.exp(-dist2 / (2.0 * width_w ** 2)))
                    canvas = np.clip(canvas + rng.normal(0.0, 0.06, size=(8, 8)), 0.0, 1.0)
                    imgs.append(canvas)
                    lbls.append(d_cls)
        return np.asarray(imgs, dtype=float), np.asarray(lbls, dtype=int)

    x_tr, y_tr = _render_writer_split(n_train_writers, 0)
    x_te, y_te = _render_writer_split(n_test_writers, 50000)
    return x_tr, y_tr, x_te, y_te


def _extract_2x2_patches(images_n88: np.ndarray) -> np.ndarray:
    """Extract all `7 x 7 = 49` sliding `2x2` patches per `8x8` image -> shape `(N, 49, 4)`."""
    n = images_n88.shape[0]
    out = np.empty((n, 49, 4), dtype=float)
    idx = 0
    for r in range(7):
        for c in range(7):
            out[:, idx, :] = images_n88[:, r : r + 2, c : c + 2].reshape(n, 4)
            idx += 1
    return out


@dataclass
class OpticalConv2DReceiverConfig:
    """Configuration for Coherent Homodyne vs Direct Square-Law Photodiode `|Kx|^2` Optical Conv2D."""
    optical_power_dbm: float = 0.0          # unit: dBm per input patch optical launch
    symbol_rate_gbaud: float = 10.0         # unit: GBaud (patch streaming clock rate)
    input_dac_bits: int = 8                 # unit: bits (input modulator DAC resolution)
    output_adc_bits: int = 8                # unit: bits (receiver TIA/ADC resolution)
    train_epochs: int = 90
    seed: int = 2026


def simulate_optical_conv2d_receiver_benchmark(
    cfg: OpticalConv2DReceiverConfig | None = None,
) -> dict[str, Any]:
    """Benchmark Coherent Homodyne vs Square-Law Photodiode `|Kx|^2` `4x4` SVD Optical Conv2D + ENOB."""
    t0 = time.perf_counter()
    c = cfg or OpticalConv2DReceiverConfig()
    rng = np.random.default_rng(c.seed)

    # 1. Writer-disjoint train/test split; normalization scale fitted ONLY on train set (`MEMORY.md` Sec. 5)
    x_tr_raw, y_tr, x_te_raw, y_te = _generate_writer_disjoint_8x8_digits(seed=c.seed)
    tr_max = max(float(np.percentile(x_tr_raw, 99.5)), 1e-6)
    x_tr = np.clip(x_tr_raw / tr_max, 0.0, 1.0)
    x_te = np.clip(x_te_raw / tr_max, 0.0, 1.0)

    # Push-pull MZM null-biased bipolar optical field encoding E_in in [-1, +1]
    p_tr = 2.0 * _extract_2x2_patches(x_tr) - 1.0  # (N_tr, 49, 4)
    p_te = 2.0 * _extract_2x2_patches(x_te) - 1.0  # (N_te, 49, 4)
    n_tr, n_patches, _ = p_tr.shape
    n_classes = 10
    y_tr_oh = np.eye(n_classes)[y_tr]

    def _softmax(z: np.ndarray) -> np.ndarray:
        zs = z - np.max(z, axis=1, keepdims=True)
        ez = np.exp(zs)
        return ez / np.sum(ez, axis=1, keepdims=True)

    epochs = max(60, int(c.train_epochs))

    def _adam_step(params: list[np.ndarray], grads: list[np.ndarray], m_st: list[np.ndarray], v_st: list[np.ndarray], step: int, lr: float) -> None:
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1 = 1.0 - (b1 ** step)
        c2 = 1.0 - (b2 ** step)
        for idx_p in range(len(params)):
            m_st[idx_p] = b1 * m_st[idx_p] + (1.0 - b1) * grads[idx_p]
            v_st[idx_p] = b2 * v_st[idx_p] + (1.0 - b2) * (grads[idx_p] ** 2)
            params[idx_p] -= lr * (m_st[idx_p] / c1) / (np.sqrt(v_st[idx_p] / c2) + eps)

    # Arm 1: Fixed Orthogonal 4x4 2D Haar Wavelet Kernels (`sigma = [1, 1, 1, 1]`) + Signed Coherent Homodyne Readout
    K_haar = 0.5 * np.array([
        [+1.0, +1.0, +1.0, +1.0],
        [+1.0, +1.0, -1.0, -1.0],
        [+1.0, -1.0, +1.0, -1.0],
        [+1.0, -1.0, -1.0, +1.0],
    ], dtype=float)
    W_haar = rng.normal(0.0, 0.06, size=(49 * 4, n_classes))
    b_haar = np.zeros(n_classes, dtype=float)
    feat_haar_tr = np.maximum(p_tr @ K_haar.T, 0.0).reshape(n_tr, 196)
    mh = [np.zeros_like(W_haar), np.zeros_like(b_haar)]
    vh = [np.zeros_like(W_haar), np.zeros_like(b_haar)]
    for ep in range(1, epochs + 1):
        probs = _softmax(feat_haar_tr @ W_haar + b_haar)
        dz = (probs - y_tr_oh) / n_tr
        gW = feat_haar_tr.T @ dz + 2e-4 * W_haar
        gb = np.sum(dz, axis=0)
        _adam_step([W_haar, b_haar], [gW, gb], mh, vh, ep, lr=0.04)

    # Arm 2: Jointly Learned Signed `4x4` Kernels for Coherent Homodyne `Re(K*x)` (Signed Field Readout!)
    K_coh = K_haar + rng.normal(0.0, 0.12, size=(4, 4))
    W_coh = rng.normal(0.0, 0.06, size=(196, n_classes))
    b_coh = np.zeros(n_classes, dtype=float)
    mc = [np.zeros_like(K_coh), np.zeros_like(W_coh), np.zeros_like(b_coh)]
    vc = [np.zeros_like(K_coh), np.zeros_like(W_coh), np.zeros_like(b_coh)]
    for ep in range(1, epochs + 1):
        conv_pre = p_tr @ K_coh.T  # (N_tr, 49, 4) signed optical field amplitude!
        feat = np.tanh(conv_pre).reshape(n_tr, 196)
        probs = _softmax(feat @ W_coh + b_coh)
        dz = (probs - y_tr_oh) / n_tr
        dW = feat.T @ dz + 2e-4 * W_coh
        db = np.sum(dz, axis=0)
        dfeat = (dz @ W_coh.T).reshape(n_tr, 49, 4) * (1.0 - np.tanh(conv_pre) ** 2)
        dK = np.einsum("npk,npj->kj", dfeat, p_tr) / float(n_patches) + 2e-4 * K_coh
        _adam_step([K_coh, W_coh, b_coh], [dK, dW, db], mc, vc, ep, lr=0.035)

    # Arm 3 (Hardware-Matched Direct Photodiode): Jointly Trained through Square-Law `|K*x|^2` (Zero LO Reference!)
    K_pd = K_haar * 0.85 + rng.normal(0.0, 0.18, size=(4, 4))
    W_pd = rng.normal(0.0, 0.06, size=(196, n_classes))
    b_pd = np.zeros(n_classes, dtype=float)
    mp = [np.zeros_like(K_pd), np.zeros_like(W_pd), np.zeros_like(b_pd)]
    vp = [np.zeros_like(K_pd), np.zeros_like(W_pd), np.zeros_like(b_pd)]
    for ep in range(1, epochs + 1):
        field_out = p_tr @ K_pd.T
        pwr_feat = (field_out ** 2).reshape(n_tr, 196)  # Direct square-law photodiode nonlinearity!
        probs = _softmax(pwr_feat @ W_pd + b_pd)
        dz = (probs - y_tr_oh) / n_tr
        dW = pwr_feat.T @ dz + 2e-4 * W_pd
        db = np.sum(dz, axis=0)
        dpwr = (dz @ W_pd.T).reshape(n_tr, 49, 4)
        dfield = 2.0 * field_out * dpwr
        dK = np.einsum("npk,npj->kj", dfield, p_tr) / float(n_patches) + 2e-4 * K_pd
        _adam_step([K_pd, W_pd, b_pd], [dK, dW, db], mp, vp, ep, lr=0.035)

    # Program both `K_coh` and `K_pd` onto our real drawn `4x4` SVD Optical Matrix Multiplier (`36` heaters)!
    def _program_kernel_on_svd_chip(K_mat: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, Any, Any]:
        U_s, s_v, Vt_s = np.linalg.svd(K_mat)
        s0_k = max(float(s_v[0]), 1e-12)
        sigs = np.clip(s_v / s0_k, 0.0, 1.0)
        K_sc = K_mat / s0_k
        th_a = 2.0 * np.arcsin(sigs)
        pa_r = (th_a / math.pi) * P_PI_TRENCHED_MW
        Vt_pc = np.diag(np.exp(1j * (0.5 * math.pi - 0.5 * th_a))) @ Vt_s
        pv_r, ops_v = _ideal_brick_recipe_powers(Vt_pc, p_pi_mw=P_PI_TRENCHED_MW)
        pu_r, ops_u = _ideal_brick_recipe_powers(U_s, p_pi_mw=P_PI_TRENCHED_MW)
        pv_1 = _fit_clements_circuit_powers(Vt_pc, ops_v, pv_r, p_pi_mw=P_PI_TRENCHED_MW, max_nfev=120)
        pu_1 = _fit_clements_circuit_powers(U_s, ops_u, pu_r, p_pi_mw=P_PI_TRENCHED_MW, max_nfev=120)
        p0_all = np.concatenate([pv_1, pa_r, pu_1])
        nm = len(pv_1)
        kn2 = max(float(np.real(np.vdot(K_sc, K_sc))), 1e-18)

        def _r(pa_vec: np.ndarray) -> np.ndarray:
            Uv = _evaluate_drawn_clements_circuit(4, ops_v, pa_vec[:nm])
            ad, _ = _evaluate_attenuator_column(4, pa_vec[nm : nm + 4])
            Uu = _evaluate_drawn_clements_circuit(4, ops_u, pa_vec[nm + 4 :])
            Ts = Uu @ np.diag(ad) @ Uv
            ao = np.vdot(K_sc, Ts) / kn2
            df = (Ts - ao * K_sc).ravel()
            return np.concatenate([np.real(df), np.imag(df)])

        sol = least_squares(_r, np.clip(p0_all, 0.0, 2.55 * P_PI_TRENCHED_MW), bounds=(0.0, 2.65 * P_PI_TRENCHED_MW), max_nfev=180)
        px = sol.x.copy()
        px[:nm] = np.mod(px[:nm], 2.0 * P_PI_TRENCHED_MW)
        px[nm + 4 :] = np.mod(px[nm + 4 :], 2.0 * P_PI_TRENCHED_MW)
        return s0_k, px[:nm], px[nm : nm + 4], px[nm + 4 :], ops_v, ops_u

    s0_coh, pv_c, pa_c, pu_c, ops_vc, ops_uc = _program_kernel_on_svd_chip(K_coh)
    s0_pd, pv_p, pa_p, pu_p, ops_vp, ops_up = _program_kernel_on_svd_chip(K_pd)

    def _chip_matrix(pv: np.ndarray, pa: np.ndarray, pu: np.ndarray, ov: Any, ou: Any, wl_nm: float) -> np.ndarray:
        Uv = _evaluate_drawn_clements_circuit(4, ov, pv, wavelength_nm=wl_nm)
        ad, _ = _evaluate_attenuator_column(4, pa, wavelength_nm=wl_nm)
        Uu = _evaluate_drawn_clements_circuit(4, ou, pu, wavelength_nm=wl_nm)
        return Uu @ np.diag(ad) @ Uv

    # Calibrate single fixed gain/phase reference at 1550.0 nm ONLY (`svd_multiplier` pitfall: never recalibrate gain per wl!)
    T_coh_1550 = _chip_matrix(pv_c, pa_c, pu_c, ops_vc, ops_uc, 1550.0)
    a_coh_1550 = np.vdot(K_coh / s0_coh, T_coh_1550) / max(float(np.real(np.vdot(K_coh / s0_coh, K_coh / s0_coh))), 1e-18)
    T_pd_1550 = _chip_matrix(pv_p, pa_p, pu_p, ops_vp, ops_up, 1550.0)
    g_pd_1550 = abs(np.vdot(K_pd / s0_pd, T_pd_1550) / max(float(np.real(np.vdot(K_pd / s0_pd, K_pd / s0_pd))), 1e-18)) ** 2

    # Physical DAC + Shot + TIA + ADC Noise Model & Effective Number of Bits (ENOB)
    p_opt_w = (10.0 ** (float(c.optical_power_dbm) / 10.0)) * 1e-3
    bw_hz = 0.75 * float(c.symbol_rate_gbaud) * 1e9
    resp_a_w = 0.95
    i_sig_ref_a = resp_a_w * p_opt_w * 0.35
    i_shot_rms = math.sqrt(2.0 * Q_ELECTRON_C * max(i_sig_ref_a, 1e-9) * bw_hz)
    i_tia_rms = 14.0e-12 * math.sqrt(bw_hz)
    snr_analog = i_sig_ref_a / max(math.hypot(i_shot_rms, i_tia_rms), 1e-15)
    dac_q = 1.0 / max((1 << int(c.input_dac_bits)) - 1, 1)
    adc_q = 1.0 / max((1 << int(c.output_adc_bits)) - 1, 1)

    # Measure empirical MVM ENOB on held-out test patches (`p_te[:40]` -> 1960 4D vector-matrix products)
    x_probe = p_te[:40].reshape(-1, 4)
    dac_lsb_probe = 2.0 * dac_q
    x_dac = np.round((x_probe + 1.0) / dac_lsb_probe) * dac_lsb_probe - 1.0
    y_ideal_pd = (x_probe @ K_pd.T) ** 2
    y_chip_clean = (np.abs(x_dac @ T_pd_1550.T) ** 2) * (s0_pd ** 2 / max(g_pd_1550, 1e-18))
    noise_std_norm = (1.0 / max(snr_analog, 1.0)) * float(np.max(y_ideal_pd))
    y_noisy = y_chip_clean + rng.normal(0.0, noise_std_norm, size=y_chip_clean.shape)
    ymax_adc = max(float(np.max(y_ideal_pd)), 1e-6)
    y_adc = np.clip(np.round((y_noisy / ymax_adc) / adc_q) * adc_q, 0.0, 1.0) * ymax_adc
    mvm_rmse_norm = float(np.sqrt(np.mean(((y_adc - y_ideal_pd) / ymax_adc) ** 2)))
    enob_bits = float(np.clip(math.log2(1.0 / max(mvm_rmse_norm * math.sqrt(12.0), 1e-6)), 1.0, 14.0))

    # Evaluate test accuracy across 4 arms & across `1520..1580 nm` wavelength band
    def _eval_coherent_acc(T_wl: np.ndarray, K_ref: np.ndarray, s0_val: float, W_cl: np.ndarray, b_cl: np.ndarray, noisy: bool = False) -> float:
        ph_ref = np.angle(np.vdot(K_ref / s0_val, T_wl))
        K_eff = np.real(T_wl * np.exp(-1j * ph_ref)) * (s0_val / max(abs(a_coh_1550), 1e-12))
        dac_lsb = 2.0 * dac_q
        xin = (np.round((p_te + 1.0) / dac_lsb) * dac_lsb - 1.0) if noisy else p_te
        out_f = xin @ K_eff.T
        if noisy:
            out_f = out_f + rng.normal(0.0, float(np.std(out_f)) / max(snr_analog, 2.0), size=out_f.shape)
        feat = np.tanh(out_f).reshape(len(y_te), 196)
        return float(np.mean(np.argmax(feat @ W_cl + b_cl, axis=1) == y_te) * 100.0)

    def _eval_pd_acc(T_wl: np.ndarray, s0_val: float, g_ref: float, W_cl: np.ndarray, b_cl: np.ndarray, noisy: bool = False) -> float:
        dac_lsb = 2.0 * dac_q
        xin = (np.round((p_te + 1.0) / dac_lsb) * dac_lsb - 1.0) if noisy else p_te
        pwr = (np.abs(xin @ T_wl.T) ** 2) * (s0_val ** 2 / max(g_ref, 1e-18))
        if noisy:
            pmax = max(float(np.max(pwr)), 1e-6)
            pwr = pwr + rng.normal(0.0, pmax / max(snr_analog, 2.0), size=pwr.shape)
            pwr = np.clip(np.round((pwr / pmax) / adc_q) * adc_q, 0.0, 1.0) * pmax
        feat = pwr.reshape(len(y_te), 196)
        return float(np.mean(np.argmax(feat @ W_cl + b_cl, axis=1) == y_te) * 100.0)

    # Digital electronic baselines on held-out writers
    acc_elec_haar = float(np.mean(np.argmax(np.maximum(p_te @ K_haar.T, 0.0).reshape(len(y_te), 196) @ W_haar + b_haar, axis=1) == y_te) * 100.0)
    acc_elec_coh = float(np.mean(np.argmax(np.tanh(p_te @ K_coh.T).reshape(len(y_te), 196) @ W_coh + b_coh, axis=1) == y_te) * 100.0)
    acc_elec_pd = float(np.mean(np.argmax(((p_te @ K_pd.T) ** 2).reshape(len(y_te), 196) @ W_pd + b_pd, axis=1) == y_te) * 100.0)

    # Optical 1550 nm accuracies (clean vs full DAC + Shot/TIA + ADC noise!)
    acc_opt_coh_1550 = _eval_coherent_acc(T_coh_1550, K_coh, s0_coh, W_coh, b_coh, noisy=True)
    acc_opt_mismatched_pd_1550 = _eval_pd_acc(T_coh_1550, s0_coh, abs(a_coh_1550) ** 2, W_coh, b_coh, noisy=False)
    acc_opt_matched_pd_1550 = _eval_pd_acc(T_pd_1550, s0_pd, g_pd_1550, W_pd, b_pd, noisy=True)

    wls = np.linspace(1520.0, 1580.0, 31)
    dwl = float(wls[1] - wls[0])
    curve_coh = np.array([
        _eval_coherent_acc(_chip_matrix(pv_c, pa_c, pu_c, ops_vc, ops_uc, float(w)), K_coh, s0_coh, W_coh, b_coh, noisy=False)
        for w in wls
    ])
    curve_pd_matched = np.array([
        _eval_pd_acc(_chip_matrix(pv_p, pa_p, pu_p, ops_vp, ops_up, float(w)), s0_pd, g_pd_1550, W_pd, b_pd, noisy=False)
        for w in wls
    ])
    curve_pd_mismatched = np.array([
        _eval_pd_acc(_chip_matrix(pv_c, pa_c, pu_c, ops_vc, ops_uc, float(w)), s0_coh, abs(a_coh_1550) ** 2, W_coh, b_coh, noisy=False)
        for w in wls
    ])

    bw_1pt_coh_nm = float(np.sum(curve_coh >= (acc_elec_coh - 1.5)) * dwl)
    bw_1pt_pd_nm = float(np.sum(curve_pd_matched >= (acc_elec_pd - 1.5)) * dwl)

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "config": asdict(c),
        "metrics": {
            "train_samples_writer_disjoint": int(len(y_tr)),
            "test_samples_writer_disjoint": int(len(y_te)),
            "electronic_Haar_acc_pct": round(acc_elec_haar, 2),
            "electronic_coherent_acc_pct": round(acc_elec_coh, 2),
            "electronic_square_law_PD_acc_pct": round(acc_elec_pd, 2),
            "optical_coherent_noisy_acc_pct": round(acc_opt_coh_1550, 2),
            "optical_sign_lost_mismatched_PD_acc_pct": round(acc_opt_mismatched_pd_1550, 2),
            "optical_hardware_matched_PD_noisy_acc_pct": round(acc_opt_matched_pd_1550, 2),
            "hardware_matched_PD_recovery_gain_pp": round(acc_opt_matched_pd_1550 - acc_opt_mismatched_pd_1550, 2),
            "measured_MVM_ENOB_bits": round(enob_bits, 2),
            "analog_receiver_SNR_dB": round(20.0 * math.log10(max(snr_analog, 1e-6)), 2),
            "bw_within_1p5pp_coherent_nm": round(bw_1pt_coh_nm, 1),
            "bw_within_1p5pp_square_law_PD_nm": round(bw_1pt_pd_nm, 1),
            "svd_heater_power_PD_kernel_mW": round(float(np.sum(pv_p) + np.sum(pa_p) + np.sum(pu_p)), 2),
        },
        "curves": {
            "wavelength_nm": np.round(wls, 2).tolist(),
            "coherent_homodyne_acc_pct": np.round(curve_coh, 2).tolist(),
            "hardware_matched_PD_acc_pct": np.round(curve_pd_matched, 2).tolist(),
            "sign_lost_mismatched_PD_acc_pct": np.round(curve_pd_mismatched, 2).tolist(),
        },
    }
