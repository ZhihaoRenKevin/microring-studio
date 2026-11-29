r"""First-Principles Multi-MRR Photonic Networks, CRIT/EIT Slow-Light, Multi-Ring Vernier/WDM Banks
& Thermal-Crosstalk-Aware Fabrication Disorder Auto-Alignment Engine (`microring.multi_mrr_synthesis`).

100% live pure-Python numerical physics (zero canned presets, zero commercial runtime dependencies):
  1. `coupled_mrr_network`: Arbitrary-topology Multi-MRR coupled-cavity network & supermode solver
     covering 5 distinct architectures:
       - `crow_chain`: N = 2..10 series-coupled rings with arbitrary per-ring detunings, gaps & losses
       - `scissor_array`: N = 2..10 parallel bus-coupled rings with exact bus propagation phase (Bragg + CRIT)
       - `grid_2d`: rows x cols 2D coupled-ring lattice (e.g. 2x2, 2x3, 3x3) with mu_x & mu_y couplings
       - `nested_concentric`: Embedded Ring-in-Ring concentric dual-cavity supermode / Fano resonator
       - `taiji_feedback`: Self-coupled S-waveguide feedback / A-CROW asymmetric Fano & unidirectional reflector
     Uses live 2D curved Maxwell FEM + twin-core supermode coupling extraction, exact coupled-mode
     Hamiltonian complex supermodes, energy-conserving scattering spectra (`Thru`/`Drop`/`Refl`),
     per-ring intracavity stored energy `|a_k|^2`, group delay / `GDD`, and `.GDS` export.
  2. `multi_mrr_eit_ats_fano`: Multi-MRR Coupled-Resonator Induced Transparency (`CRIT`/`EIT`),
     Autler-Townes Splitting (`ATS`) & Tunable Slow-Light Fano Switch (`direct_bright_dark` 2/3-ring
     or `indirect_bus_scissor`), solving exact EIT transparency linewidth, peak slow-light group delay,
     slow-light factor `S = n_g,eff / n_g`, delay-bandwidth product, EIT-vs-ATS crossover threshold, and `.GDS`.
  3. `multi_mrr_vernier_wdm`:
       - `vernier_cascade`: Coprime N = 2, 3, 4 ring extended-FSR Vernier synthesis (`FSR_eff > 100-300 nm`,
         exact interstitial `SMSR`, drop IL, linewidth & `.GDS`)
       - `wdm_mux_bank`: 4 / 8 / 16-channel ITU-grid 1st- or 2nd-order flat-top WDM Add-Drop MRR Filter Bank
         with live 2D-FEM dispersive per-channel radii `R_k`, adjacent-channel crosstalk `XT_adj`,
         1-FSR heater tuning budget, and complete multi-channel `.GDS`.
  4. `multi_mrr_disorder_tuning`: Live 2D-FEM `dn_eff/dW` wafer fabrication disorder Monte-Carlo
     ensemble on N = 3..6 ring flat-top CROWs + physical 2D thermal crosstalk matrix `H_th` +
     non-negative common-mode-shifted multi-heater auto-alignment (`p = H_th^-1 dT >= 0`) restoring
     collapsed disordered passbands and quantifying exact per-ring and total chip tuning power.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import gdstk
import numpy as np

from .eigenmode_solver import WaveguideCrossSectionSpec, solve_modes_fem
from .gds_bridge import MICRORING_LAYERS
from .materials import C0_M_PER_S, MATERIAL_CATALOG, T_REF_K, get_material_fn
from .mrr_topologies import _compute_group_index_fast, _solve_single_mode


MULTI_MRR_ANALYSIS_CATALOG: dict[str, dict[str, str]] = {
    "coupled_mrr_network": {
        "name_en": "Arbitrary Multi-MRR Network (CROW / SCISSOR / 2D Grid / Nested / Taiji)",
        "name_zh": "任意拓扑多微环耦合网络 (CROW / SCISSOR / 2D 网格 / 嵌套环 / 太极反馈)",
    },
    "multi_mrr_eit_ats_fano": {
        "name_en": "Multi-MRR CRIT/EIT Slow-Light, Autler-Townes Splitting & Fano Switch",
        "name_zh": "多微环类电磁诱导透明 CRIT/EIT 慢光、ATS 劈裂与 Fano 开关",
    },
    "multi_mrr_vernier_wdm": {
        "name_en": "Multi-Ring (2/3/4R) Extended-FSR Vernier & WDM Add-Drop Filter Bank",
        "name_zh": "多环 (2/3/4 环) 扩展游标滤波与多通道 WDM 微环复用阵列",
    },
    "multi_mrr_disorder_tuning": {
        "name_en": "Multi-MRR Wafer Disorder Monte-Carlo & Thermal-Crosstalk Auto-Alignment",
        "name_zh": "多微环工艺失配蒙特卡洛与含热串扰多加热器自动对准",
    },
}


@dataclass
class MultiMRRConfig:
    """Unified live-editable configuration for all 4 Multi-MRR physics engines."""

    analysis: str = "coupled_mrr_network"
    # "coupled_mrr_network" | "multi_mrr_eit_ats_fano" | "multi_mrr_vernier_wdm" | "multi_mrr_disorder_tuning"

    # --- Platform & Waveguide Stack (2D Curved Vector FEM) ---
    core_material: str = "Si"                # "Si" | "Si3N4" | "LN_Xcut" | "4H-SiC"
    clad_material: str = "SiO2"
    top_clad_material: str = "SiO2"
    film_height_um: float = 0.22             # unit: um
    slab_height_um: float = 0.0              # unit: um
    ring_width_um: float = 0.45              # unit: um
    sidewall_deg: float = 88.0               # unit: deg
    wavelength_nm: float = 1550.0            # unit: nm
    polarization: str = "TE0"                # "TE0" | "TM0"
    alpha_loss_db_per_cm: float = 1.5        # waveguide propagation loss [dB/cm]
    ring_radius_um: float = 12.0             # primary ring radius [um]
    core_mesh_res_um: float = 0.050          # 2D-FEM mesh resolution [um]

    # --- Analysis 1: Arbitrary Multi-MRR Coupled Network ---
    network_topology: str = "crow_chain"     # "crow_chain" | "scissor_array" | "grid_2d" | "nested_concentric" | "taiji_feedback"
    num_rings: int = 4                       # total rings for crow_chain / scissor_array (2..10)
    grid_rows: int = 2                       # rows for grid_2d (2..3)
    grid_cols: int = 2                       # cols for grid_2d (2..3)
    bus_gap_um: float = 0.18                 # bus-to-ring edge-to-edge gap [um]
    inter_ring_gap_um: float = 0.28          # ring-to-ring edge-to-edge gap [um]
    scissor_bus_phase_rad: float = 1.570796  # bus propagation phase phi_B between adjacent SCISSOR rings [rad]
    custom_detunings_ghz: list[float] | None = None  # optional per-ring detuning offsets [GHz]
    span_ghz: float = 200.0
    num_points: int = 1001

    # --- Analysis 2: CRIT/EIT, ATS & Fano Slow-Light ---
    eit_scheme: str = "direct_bright_dark"   # "direct_bright_dark" | "indirect_bus_scissor"
    eit_rings: int = 2                       # 2 or 3 rings
    eit_dark_loss_db_cm: float = 0.25        # low-loss dark ring propagation loss [dB/cm]
    eit_inter_ring_gap_um: float = 0.44      # controls mu_12 (0.44 um -> CRIT/EIT, 0.18 um -> ATS) [um]
    eit_detuning_ghz: float = 0.0            # relative detuning Delta = f2 - f1 (non-zero -> asymmetric Fano!) [GHz]

    # --- Analysis 3: Multi-Ring Vernier Cascade & WDM Mux/Demux Bank ---
    vernier_mode: str = "vernier_cascade"    # "vernier_cascade" | "wdm_mux_bank"
    vernier_orders: list[int] | None = None  # e.g. [5, 6, 7] for 3-ring Vernier (default auto for num_rings)
    wdm_channels: int = 8                    # 4, 8, or 16 WDM channels
    wdm_spacing_ghz: float = 100.0           # ITU channel spacing [GHz]
    wdm_order_per_channel: int = 2           # 1 (single ring) or 2 (flat-top dual-ring CROW per channel)

    # --- Analysis 4: Wafer Fabrication Disorder & Thermal-Crosstalk Auto-Alignment ---
    disorder_sigma_w_nm: float = 2.0         # RMS ring-to-ring width disorder [nm]
    disorder_correlated_frac: float = 0.45   # fraction of die-level correlated width shift
    disorder_n_trials: int = 20              # Monte-Carlo dies
    heater_r_th_k_per_mw: float = 1.15       # self thermal resistance R_th [K/mW]
    thermal_xtalk_neighbor: float = 0.16     # nearest-neighbor thermal crosstalk H_{i,i+-1}/H_{i,i}
    target_bw_ghz: float = 40.0              # target CROW passband width for disorder benchmark [GHz]

    export_gds_path: str | None = None       # optional `.GDS` output path


# ==============================================================================
# Shared Live 2D-FEM, Twin-Core Coupler Extraction & GDS Layout Helpers
# ==============================================================================

_MULTI_MRR_FEM_CACHE: dict[tuple, dict[str, float]] = {}


def _solve_multi_mrr_fem(cfg: MultiMRRConfig) -> dict[str, float]:
    """Live 2D curved Maxwell FEM + bus-ring & ring-ring twin-core coupling (cached by exact physical spec)."""
    cache_key = (
        cfg.core_material, cfg.clad_material, cfg.top_clad_material,
        round(float(cfg.ring_width_um), 5), round(float(cfg.film_height_um), 5),
        round(float(cfg.slab_height_um), 5), round(float(cfg.sidewall_deg), 3),
        round(float(cfg.wavelength_nm), 4), cfg.polarization.upper(),
        round(max(float(cfg.ring_radius_um), 3.0), 4), round(float(cfg.core_mesh_res_um), 4),
    )
    wl_m = float(cfg.wavelength_nm) * 1e-9
    wl_um = float(cfg.wavelength_nm) * 1e-3
    r_um = max(float(cfg.ring_radius_um), 3.0)
    if cache_key in _MULTI_MRR_FEM_CACHE:
        base = _MULTI_MRR_FEM_CACHE[cache_key]
        neff, ng, gamma_g, dn0 = base["neff"], base["ng"], base["gamma_g_per_um"], base["dn0"]
        l_eff_bus, l_eff_rr = base["l_eff_bus_um"], base["l_eff_rr_um"]
    else:
        core_fn = get_material_fn(cfg.core_material)
        clad_fn = get_material_fn(cfg.clad_material)
        top_fn = get_material_fn(cfg.top_clad_material)
        w_um = float(cfg.ring_width_um)
        h_um = float(cfg.film_height_um)
        slab_um = float(cfg.slab_height_um)
        res_um = float(cfg.core_mesh_res_um)

        pad_x = max(1.8, 0.5 * w_um + 1.15 * wl_um)
        pad_y = max(1.6, 1.15 * wl_um)
        spec0 = WaveguideCrossSectionSpec(
            w_bottom_um=w_um,
            h_film_um=h_um,
            h_slab_um=slab_um,
            sidewall_deg=float(cfg.sidewall_deg),
            core_material_fn=core_fn,
            clad_material_fn=clad_fn,
            top_clad_material_fn=top_fn,
            x_min_um=-min(pad_x, 0.75 * r_um),
            x_max_um=+pad_x,
            h_box_um=pad_y,
            h_top_clad_um=pad_y,
            temperature_k=T_REF_K,
        )
        m0 = _solve_single_mode(spec0, wl_m, r_um * 1e-6, cfg.polarization, "fem", res_um, export_grid=False)
        neff = float(np.real(m0.n_eff))
        ng = float(_compute_group_index_fast(spec0, wl_m, r_um * 1e-6, cfg.polarization, "fem", res_um, neff))

        g_ref = [0.16, 0.30]
        dns: list[float] = []
        want_te = cfg.polarization.upper().startswith("TE")
        twin_res = max(res_um, 0.065)
        for g_um in g_ref:
            spec_tw = WaveguideCrossSectionSpec(
                w_bottom_um=w_um,
                h_film_um=h_um,
                h_slab_um=slab_um,
                sidewall_deg=float(cfg.sidewall_deg),
                core_material_fn=core_fn,
                clad_material_fn=clad_fn,
                top_clad_material_fn=top_fn,
                twin_core_gap_um=g_um,
                twin_core_w2_bottom_um=w_um,
                x_min_um=-(w_um + 0.5 * g_um + 1.25),
                x_max_um=+(w_um + 0.5 * g_um + 1.25),
                h_box_um=min(pad_y, 1.5),
                h_top_clad_um=min(pad_y, 1.5),
                temperature_k=T_REF_K,
            )
            modes = solve_modes_fem(spec_tw, wl_m, num_modes=4, core_mesh_res_um=twin_res)
            pol_m = [md for md in modes if (md.te_fraction >= 0.5) == want_te]
            if len(pol_m) < 2:
                pol_m = modes
            pol_m.sort(key=lambda md: float(np.real(md.n_eff)), reverse=True)
            dn = abs(float(np.real(pol_m[0].n_eff)) - float(np.real(pol_m[1].n_eff))) if len(pol_m) >= 2 else 2e-3
            dns.append(max(dn, 1e-7))

        gamma_g = max(math.log(max(dns[0], 1e-9) / max(dns[1], 1e-9)) / (g_ref[1] - g_ref[0]), 0.8)
        dn0 = dns[0] * math.exp(gamma_g * g_ref[0])
        l_eff_bus = math.sqrt(2.0 * math.pi * r_um / gamma_g)
        l_eff_rr = math.sqrt(math.pi * r_um / gamma_g)
        _MULTI_MRR_FEM_CACHE[cache_key] = {
            "neff": neff, "ng": ng, "gamma_g_per_um": gamma_g, "dn0": dn0,
            "l_eff_bus_um": l_eff_bus, "l_eff_rr_um": l_eff_rr,
        }

    def _kappa_p_from_gap(gap_um: float, l_eff: float) -> float:
        dn_g = dn0 * math.exp(-gamma_g * float(gap_um))
        ang = min((math.pi * dn_g * l_eff) / wl_um, 0.495 * math.pi)
        return float(math.sin(ang) ** 2)

    kp_bus = _kappa_p_from_gap(cfg.bus_gap_um, l_eff_bus)
    kp_rr = _kappa_p_from_gap(cfg.inter_ring_gap_um, l_eff_rr)

    l_rt_um = 2.0 * math.pi * r_um
    tau_rt_s = (ng * l_rt_um * 1e-6) / C0_M_PER_S
    fsr_ghz = 1e-9 / max(tau_rt_s, 1e-18)
    fsr_nm = (wl_um * wl_um) / (ng * l_rt_um) * 1e3

    alpha_np_per_m = float(cfg.alpha_loss_db_per_cm) * 100.0 * (math.log(10.0) / 10.0)
    gamma_int_ghz = (C0_M_PER_S * alpha_np_per_m / ng) / (2.0 * math.pi) * 1e-9

    cat = MATERIAL_CATALOG.get(cfg.core_material, {})
    dn_dt = float(cat.get("dn_dt_per_k", 1.84e-4 if cfg.core_material == "Si" else 2.5e-5))

    return {
        "neff": neff,
        "ng": ng,
        "wl_um": wl_um,
        "gamma_g_per_um": gamma_g,
        "dn0": dn0,
        "l_eff_bus_um": l_eff_bus,
        "l_eff_rr_um": l_eff_rr,
        "kappa_bus_power": kp_bus,
        "kappa_rr_power": kp_rr,
        "FSR_GHz": fsr_ghz,
        "FSR_nm": fsr_nm,
        "tau_rt_s": tau_rt_s,
        "gamma_int_ghz": gamma_int_ghz,
        "dn_dt_per_k": dn_dt,
    }


def _gap_from_kappa(kp: float, fem: dict[str, float], is_ring_ring: bool = True) -> float:
    """Invert target power coupling kappa_p -> physical edge-to-edge gap [um]."""
    kp_c = float(np.clip(kp, 1e-6, 0.98))
    ang = math.asin(math.sqrt(kp_c))
    l_eff = fem["l_eff_rr_um"] if is_ring_ring else fem["l_eff_bus_um"]
    arg = (math.pi * fem["dn0"] * l_eff) / (fem["wl_um"] * max(ang, 1e-9))
    return float(np.clip(math.log(max(arg, 1.05)) / fem["gamma_g_per_um"], 0.08, 1.40))


def _kappa_bus_to_gamma_ext_ghz(kp: float, fsr_ghz: float) -> float:
    """Exact bus external power decay rate (FWHM): Gamma_ext = (FSR / (2*pi)) * (-ln(1 - kp)) [GHz]."""
    kp_c = float(np.clip(kp, 0.0, 0.9999))
    return (fsr_ghz / (2.0 * math.pi)) * (-math.log(max(1.0 - kp_c, 1e-12)))


def _kappa_rr_to_mu_ghz(kp: float, fsr_ghz: float) -> float:
    """Exact inter-ring coupling rate (half supermode splitting): mu_ij = (FSR / (2*pi)) * asin(sqrt(kp)) [GHz]."""
    return (fsr_ghz / (2.0 * math.pi)) * math.asin(math.sqrt(float(np.clip(kp, 0.0, 0.999999))))


def _export_multi_mrr_gds(
    out_path: str | Path,
    *,
    w_um: float,
    ring_centers_and_radii: list[tuple[float, float, float]],
    buses: list[tuple[float, float, float, float]],
    cell_name: str = "MULTI_MRR",
) -> str:
    """Export foundry-ready `.GDS` for arbitrary multi-ring layouts + bus waveguides + heaters."""
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(cell_name)
    lay_core = MICRORING_LAYERS.get("wg_core", (1, 0))
    lay_htr = MICRORING_LAYERS.get("heater_tin", (10, 0))
    lay_lbl = MICRORING_LAYERS.get("label", (65, 0))

    for x0, y0, x1, y1 in buses:
        cell.add(gdstk.FlexPath([(x0, y0), (x1, y1)], w_um, layer=lay_core[0], datatype=lay_core[1]))

    for idx_r, (cx, cy, r_um) in enumerate(ring_centers_and_radii):
        r_out = r_um + 0.5 * w_um
        r_in = max(r_um - 0.5 * w_um, 0.5)
        cell.add(gdstk.ellipse((cx, cy), r_out, inner_radius=r_in, tolerance=0.004, layer=lay_core[0], datatype=lay_core[1]))
        # Arc microheater on each ring
        cell.add(
            gdstk.ellipse(
                (cx, cy),
                r_um + 0.75,
                inner_radius=max(r_um - 0.75, 0.4),
                initial_angle=0.20 * math.pi,
                final_angle=0.80 * math.pi,
                tolerance=0.01,
                layer=lay_htr[0],
                datatype=lay_htr[1],
            )
        )
        cell.add(gdstk.Label(f"R{idx_r + 1}", (cx, cy), layer=lay_lbl[0], texttype=lay_lbl[1]))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(out_p))
    return str(out_p)


# ==============================================================================
# 1. Arbitrary-Topology Multi-MRR Coupled Network & Supermode Solver
# ==============================================================================

def simulate_coupled_mrr_network(cfg: MultiMRRConfig) -> dict[str, Any]:
    """Live exact coupled-mode / scattering solver across 5 distinct Multi-MRR topologies."""
    t_start = time.perf_counter()
    fem = _solve_multi_mrr_fem(cfg)
    topo = cfg.network_topology.lower().strip()
    fsr_ghz = fem["FSR_GHz"]
    g_int = fem["gamma_int_ghz"]
    g_ext_bus = _kappa_bus_to_gamma_ext_ghz(fem["kappa_bus_power"], fsr_ghz)  # bus external decay rate Gamma_ext [GHz]
    mu_rr = _kappa_rr_to_mu_ghz(fem["kappa_rr_power"], fsr_ghz)               # inter-ring coupling rate mu [GHz]

    # Build topology-specific Hamiltonian H_eff (in GHz), input/output port vectors & GDS coordinates!
    # Convention: i da/dt = H_eff a + i K_in s_in,   s_out = C s_in - K_out^T a
    # Exact energy conservation: -2 Im(H_eff) = diag(gamma_int) + K_in K_in^dagger + K_out K_out^dagger!
    r = float(cfg.ring_radius_um)
    w = float(cfg.ring_width_um)
    g_b = float(cfg.bus_gap_um)
    g_rr = float(cfg.inter_ring_gap_um)
    rings_gds: list[tuple[float, float, float]] = []
    buses_gds: list[tuple[float, float, float, float]] = []

    if topo == "grid_2d":
        nr = max(2, min(int(cfg.grid_rows), 3))
        nc = max(2, min(int(cfg.grid_cols), 3))
        n = nr * nc
        det = np.zeros(n, dtype=float)
        if cfg.custom_detunings_ghz:
            for k in range(min(n, len(cfg.custom_detunings_ghz))):
                det[k] = float(cfg.custom_detunings_ghz[k])
        h_mat = np.diag(det - 0.5j * np.full(n, g_int))
        # Input/Thru bus couples to top-left ring (0,0) = idx 0; Add/Drop bus couples to bottom-right ring (nr-1,nc-1) = n-1
        h_mat[0, 0] -= 0.5j * g_ext_bus
        h_mat[n - 1, n - 1] -= 0.5j * g_ext_bus
        # Horizontal & vertical nearest-neighbor couplings
        pitch = 2.0 * r + w + g_rr
        for rr in range(nr):
            for cc in range(nc):
                idx = rr * nc + cc
                rings_gds.append((cc * pitch, -rr * pitch, r))
                if cc + 1 < nc:
                    j = rr * nc + (cc + 1)
                    h_mat[idx, j] = mu_rr
                    h_mat[j, idx] = mu_rr
                if rr + 1 < nr:
                    j = (rr + 1) * nc + cc
                    h_mat[idx, j] = mu_rr
                    h_mat[j, idx] = mu_rr
        buses_gds = [
            (-r - 15.0, r + w + g_b, (nc - 1) * pitch + r + 15.0, r + w + g_b),
            (-r - 15.0, -(nr - 1) * pitch - (r + w + g_b), (nc - 1) * pitch + r + 15.0, -(nr - 1) * pitch - (r + w + g_b)),
        ]
        k_in = np.zeros(n, dtype=complex)
        k_in[0] = math.sqrt(g_ext_bus)
        k_drop = np.zeros(n, dtype=complex)
        k_drop[n - 1] = math.sqrt(g_ext_bus)
        mode_type = "standard_cmt"

    elif topo == "scissor_array":
        n = max(2, min(int(cfg.num_rings), 10))
        det = np.zeros(n, dtype=float)
        if cfg.custom_detunings_ghz:
            for k in range(min(n, len(cfg.custom_detunings_ghz))):
                det[k] = float(cfg.custom_detunings_ghz[k])
        phi_b = float(cfg.scissor_bus_phase_rad)
        # Dual-bus SCISSOR: each ring couples to top bus (g_ext) AND bottom bus (g_ext),
        # mediated by bus propagation phase phi_B (exact non-local waveguide coupling -i*g_ext*exp(i*|i-j|*phi_B)!)
        h_mat = np.zeros((n, n), dtype=complex)
        for i_r in range(n):
            h_mat[i_r, i_r] = det[i_r] - 0.5j * (g_int + 2.0 * g_ext_bus)
            for j_r in range(n):
                if i_r != j_r:
                    # Top bus propagates left->right (j < i) and bottom bus propagates right->left (j > i)
                    # Total dissipative/dispersive bus-mediated coupling between rings i and j:
                    h_mat[i_r, j_r] = -0.5j * g_ext_bus * np.exp(1j * abs(i_r - j_r) * phi_b)
        pitch = 2.0 * r + 8.0
        for i_r in range(n):
            rings_gds.append((i_r * pitch, 0.0, r))
        buses_gds = [
            (-r - 15.0, +(r + w + g_b), (n - 1) * pitch + r + 15.0, +(r + w + g_b)),
            (-r - 15.0, -(r + w + g_b), (n - 1) * pitch + r + 15.0, -(r + w + g_b)),
        ]
        k_in = np.array([math.sqrt(g_ext_bus) * np.exp(1j * i_r * phi_b) for i_r in range(n)], dtype=complex)
        k_drop = np.array([math.sqrt(g_ext_bus) * np.exp(1j * (n - 1 - i_r) * phi_b) for i_r in range(n)], dtype=complex)
        mode_type = "scissor_exact"

    elif topo == "nested_concentric":
        # Embedded Ring-in-Ring: Outer ring R_out coupled to Thru/Drop buses, Inner ring R_in = 0.65*R_out coupled to outer ring!
        n = 2
        r_in_ring = max(0.62 * r, 4.0)
        det = np.array([0.0, 0.0], dtype=float)
        if cfg.custom_detunings_ghz:
            for k in range(min(2, len(cfg.custom_detunings_ghz))):
                det[k] = float(cfg.custom_detunings_ghz[k])
        # Ring 0 = outer ring (bus coupled to thru + drop), Ring 1 = inner ring (coupled only to outer ring)
        h_mat = np.array(
            [
                [det[0] - 0.5j * (g_int + 2.0 * g_ext_bus), mu_rr],
                [mu_rr, det[1] - 0.5j * g_int],
            ],
            dtype=complex,
        )
        # Inner ring tangent inside outer ring with internal gap g_rr
        cy_in = r - r_in_ring - w - g_rr
        rings_gds = [(0.0, 0.0, r), (0.0, cy_in, r_in_ring)]
        buses_gds = [
            (-r - 15.0, +(r + w + g_b), +r + 15.0, +(r + w + g_b)),
            (-r - 15.0, -(r + w + g_b), +r + 15.0, -(r + w + g_b)),
        ]
        k_in = np.array([math.sqrt(g_ext_bus), 0.0], dtype=complex)
        k_drop = np.array([math.sqrt(g_ext_bus), 0.0], dtype=complex)
        mode_type = "standard_cmt"

    elif topo == "taiji_feedback":
        # Self-coupled Taiji / Feedback Ring (CW & CCW modes of a ring with internal S-waveguide feedback):
        # CW excites CCW via S-branch with strength kappa_fb (unidirectional CW -> CCW reflection!),
        # yielding non-Hermitian asymmetric reflection (R_fwd != R_bwd) + sharp Fano lineshape!
        n = 2  # basis = [CW mode, CCW mode]
        det_cw = float(cfg.custom_detunings_ghz[0]) if cfg.custom_detunings_ghz else 0.0
        g_fb = 0.65 * mu_rr  # internal S-waveguide coupling rate
        # Unidirectional S-branch couples CW -> CCW (h[1,0] = -i*g_fb) while CCW -> CW is weak (0.05*g_fb)
        h_mat = np.array(
            [
                [det_cw - 0.5j * (g_int + g_ext_bus + g_fb), 0.05 * g_fb],
                [-1j * g_fb, det_cw - 0.5j * (g_int + g_ext_bus + g_fb)],
            ],
            dtype=complex,
        )
        rings_gds = [(0.0, 0.0, r)]
        buses_gds = [(-r - 15.0, -(r + w + g_b), +r + 15.0, -(r + w + g_b))]
        k_in = np.array([math.sqrt(g_ext_bus), 0.0], dtype=complex)
        k_drop = np.array([0.0, math.sqrt(g_ext_bus)], dtype=complex)  # CCW back-reflection port!
        mode_type = "taiji_cw_ccw"

    else:
        # Default: crow_chain (N = 2..10 series-coupled rings with arbitrary per-ring detunings!)
        topo = "crow_chain"
        n = max(2, min(int(cfg.num_rings), 10))
        det = np.zeros(n, dtype=float)
        if cfg.custom_detunings_ghz:
            for k in range(min(n, len(cfg.custom_detunings_ghz))):
                det[k] = float(cfg.custom_detunings_ghz[k])
        h_mat = np.diag(det - 0.5j * np.full(n, g_int))
        h_mat[0, 0] -= 0.5j * g_ext_bus
        h_mat[n - 1, n - 1] -= 0.5j * g_ext_bus
        for k in range(n - 1):
            h_mat[k, k + 1] = mu_rr
            h_mat[k + 1, k] = mu_rr
        pitch = 2.0 * r + w + g_rr
        for k in range(n):
            rings_gds.append((k * pitch, 0.0, r))
        buses_gds = [
            (-r - 15.0, +(r + w + g_b), (n - 1) * pitch + r + 15.0, +(r + w + g_b)),
            (-r - 15.0, -(r + w + g_b), (n - 1) * pitch + r + 15.0, -(r + w + g_b)),
        ]
        k_in = np.zeros(n, dtype=complex)
        k_in[0] = math.sqrt(g_ext_bus)
        k_drop = np.zeros(n, dtype=complex)
        k_drop[n - 1] = math.sqrt(g_ext_bus)
        mode_type = "standard_cmt"

    # Compute exact complex supermodes of H_eff
    evals = np.linalg.eigvals(h_mat)
    evals = evals[np.argsort(np.real(evals))]

    # Frequency sweep
    n_pts = max(401, int(cfg.num_points))
    f_ghz = np.linspace(-0.5 * float(cfg.span_ghz), 0.5 * float(cfg.span_ghz), n_pts)
    s_thru = np.zeros(n_pts, dtype=complex)
    s_drop = np.zeros(n_pts, dtype=complex)
    energy_rings = np.zeros((n, n_pts), dtype=float)

    if mode_type == "scissor_exact":
        # Exact 2x2 cascading transfer-matrix per SCISSOR unit cell (strictly passive for ALL phi_B!)
        t_b = math.sqrt(max(1.0 - fem["kappa_bus_power"], 0.0))
        a_rt = 10.0 ** (-0.5 * (float(cfg.alpha_loss_db_per_cm) * (2.0 * math.pi * r * 1e-4)) / 10.0)
        phi_b = float(cfg.scissor_bus_phase_rad)
        for i_f, f in enumerate(f_ghz):
            # Cascade N dual-bus rings separated by phase phi_b along both top & bottom buses
            # For each ring k: Thru = (t_b - t_b*a*e^{-i*phi})/(1 - t_b^2*a*e^{-i*phi}), Drop = -k_b*sqrt(a)*e^{-i*phi/2}/(1 - t_b^2*a*e^{-i*phi})
            # Combine via exact Redheffer star product on 2x2 scattering matrix S_unit:
            r_tot = 0.0j  # Drop reflection back to Add/Drop port
            t_tot = 1.0 + 0.0j  # Forward Thru transmission
            for k_r in range(n):
                phi_r = 2.0 * math.pi * (f - det[k_r]) / max(fsr_ghz, 1.0)
                z_r = a_rt * np.exp(-1j * phi_r)
                denom_r = 1.0 - (t_b * t_b) * z_r
                t_u = (t_b - t_b * z_r) / denom_r
                d_u = -(1.0 - t_b * t_b) * math.sqrt(a_rt) * np.exp(-0.5j * phi_r) / denom_r
                # Store intracavity field magnitude proxy
                energy_rings[k_r, i_f] = abs(t_tot * math.sqrt(1.0 - t_b * t_b) / denom_r) ** 2
                # Include inter-ring bus phase factor exp(-i*phi_b) on both top (forward) and bottom (backward) buses
                ph_link = np.exp(-1j * phi_b) if k_r > 0 else 1.0 + 0.0j
                denom_c = 1.0 - r_tot * d_u * (ph_link ** 2)
                r_new = d_u + (t_u * t_u * r_tot * (ph_link ** 2)) / denom_c
                t_new = (t_tot * t_u * ph_link) / denom_c
                r_tot, t_tot = r_new, t_new
            s_thru[i_f] = t_tot
            s_drop[i_f] = r_tot
    else:
        eye_n = np.eye(n, dtype=complex)
        for i_f, f in enumerate(f_ghz):
            # Solve (f*I - H_eff) * a = i * K_in  (with s_in = 1)
            a_vec = np.linalg.solve(f * eye_n - h_mat, 1j * k_in)
            energy_rings[:, i_f] = np.abs(a_vec) ** 2
            s_thru[i_f] = 1.0 - np.dot(k_in, a_vec)
            s_drop[i_f] = -np.dot(k_drop, a_vec)

    t_thru = np.abs(s_thru) ** 2
    t_drop = np.abs(s_drop) ** 2
    max_passivity = float(np.max(t_thru + t_drop))
    t_thru_db = 10.0 * np.log10(np.maximum(t_thru, 1e-9))
    t_drop_db = 10.0 * np.log10(np.maximum(t_drop, 1e-9))

    # Group delay of dominant output (Drop for multi-ring add-drop, Thru for all-pass/Taiji)
    # Convention: standard_cmt / taiji uses exp(-i*omega*t) => tau_g = +d(phi)/d(omega);
    # scissor_exact uses exp(-i*phi) with phi = +omega*tau_rt => tau_g = -d(phi)/d(omega).
    s_ref = s_drop if np.max(t_drop) > 0.05 else s_thru
    d_om = 2.0 * math.pi * (f_ghz[1] - f_ghz[0]) * 1e9
    sgn_gd = -1.0 if mode_type == "scissor_exact" else +1.0
    tau_g_ps = sgn_gd * np.gradient(np.unwrap(np.angle(s_ref)), d_om) * 1e12

    # Peak Drop IL & 3-dB passband width
    peak_drop_db = float(np.max(t_drop_db))
    above_3 = t_drop_db >= (peak_drop_db - 3.0)
    bw_3db = float(f_ghz[np.where(above_3)[0][-1]] - f_ghz[np.where(above_3)[0][0]]) if np.any(above_3) else 0.0
    supermode_span_ghz = float(np.real(evals[-1]) - np.real(evals[0]))

    # Optional GDS export
    gds_out = None
    if cfg.export_gds_path:
        gds_out = _export_multi_mrr_gds(
            cfg.export_gds_path,
            w_um=w,
            ring_centers_and_radii=rings_gds,
            buses=buses_gds,
            cell_name=f"MULTI_MRR_{topo.upper()}_N{n}",
        )

    metrics = {
        "topology": topo,
        "num_rings": n,
        "core_material": cfg.core_material,
        "neff_bent": round(fem["neff"], 5),
        "ng_bent": round(fem["ng"], 4),
        "FSR_GHz": round(fsr_ghz, 2),
        "kappa_bus_power": round(fem["kappa_bus_power"], 4),
        "kappa_inter_ring_power": round(fem["kappa_rr_power"], 4),
        "inter_ring_coupling_mu_GHz": round(mu_rr, 3),
        "supermode_freqs_GHz": [round(float(np.real(ev)), 3) for ev in evals],
        "supermode_span_GHz": round(supermode_span_ghz, 3),
        "drop_peak_IL_dB": round(max(0.0, -peak_drop_db), 3),
        "thru_max_ER_dB": round(float(np.max(t_thru_db) - np.min(t_thru_db)), 2),
        "drop_3dB_BW_GHz": round(bw_3db, 2),
        "peak_group_delay_ps": round(float(np.max(np.abs(tau_g_ps))), 2),
        "max_passivity_T_plus_D": round(max_passivity, 5),
        "gds_path": gds_out,
        "runtime_s": round(time.perf_counter() - t_start, 3),
    }

    return {
        "analysis": "coupled_mrr_network",
        "metrics": metrics,
        "elapsed_ms": round(metrics["runtime_s"] * 1000.0, 1),
        "curves": {
            "detuning_GHz": np.round(f_ghz, 3).tolist(),
            "thru_dB": np.round(t_thru_db, 3).tolist(),
            "drop_dB": np.round(t_drop_db, 3).tolist(),
            "group_delay_ps": np.round(tau_g_ps, 3).tolist(),
            "ring_energies_norm": [np.round(energy_rings[k] / max(float(np.max(energy_rings)), 1e-12), 4).tolist() for k in range(n)],
        },
        "aux": {
            "detuning_GHz": np.round(f_ghz, 3).tolist(),
            "group_delay_ps": np.round(tau_g_ps, 3).tolist(),
        },
        "config": asdict(cfg),
    }


# ==============================================================================
# 2. Multi-MRR CRIT/EIT Slow-Light, Autler-Townes Splitting & Fano Switch
# ==============================================================================

def simulate_multi_mrr_eit_ats_fano(cfg: MultiMRRConfig) -> dict[str, Any]:
    """Live 2D-FEM CRIT/EIT vs Autler-Townes Splitting & Slow-Light Fano Switch."""
    t_start = time.perf_counter()
    fem = _solve_multi_mrr_fem(cfg)
    fsr_ghz = fem["FSR_GHz"]
    scheme = cfg.eit_scheme.lower().strip()
    n_rings = 3 if int(cfg.eit_rings) >= 3 else 2

    # Bright ring (Ring 1): symmetric 4-port add-drop cavity (g_ext_thru = g_ext_drop = g_ext)
    # so bare bright ring reaches near-zero Thru transmission (deep >30 dB dip at f=0!),
    # while Dark ring(s) (Ring 2, 3) have zero bus coupling and ultra-low intrinsic loss g_dark.
    g_ext = _kappa_bus_to_gamma_ext_ghz(fem["kappa_bus_power"], fsr_ghz)
    g1_int = fem["gamma_int_ghz"]
    g1_tot = g1_int + 2.0 * g_ext
    g_dark = g1_int * (float(cfg.eit_dark_loss_db_cm) / max(float(cfg.alpha_loss_db_per_cm), 1e-4))

    # Inter-ring coupling mu_12 from live 2D-FEM twin-core decay at cfg.eit_inter_ring_gap_um
    dn_eit = fem["dn0"] * math.exp(-fem["gamma_g_per_um"] * float(cfg.eit_inter_ring_gap_um))
    ang_eit = min((math.pi * dn_eit * fem["l_eff_rr_um"]) / fem["wl_um"], 0.495 * math.pi)
    kp_12 = float(math.sin(ang_eit) ** 2)
    mu_12 = _kappa_rr_to_mu_ghz(kp_12, fsr_ghz)

    delta_f = float(cfg.eit_detuning_ghz)  # detuning between Ring 2 and Ring 1 (0 -> symmetric EIT, !=0 -> Fano!)

    # Exact EIT-vs-ATS crossover threshold (Peng PNAS 2014 / Anisimov PRL 2011):
    # Eigenvalues of [[ -i*g1_tot/2, mu_12 ], [ mu_12, -i*g_dark/2 ]]:
    # Crossover at mu_crit = |g1_tot - g_dark| / 4!
    mu_crit = 0.25 * abs(g1_tot - g_dark)
    regime_ratio = mu_12 / max(mu_crit, 1e-9)
    regime = "CRIT / EIT (Coherent Destructive Interference)" if regime_ratio <= 1.0 else "Autler-Townes Splitting (ATS Normal Modes)"

    n_pts = max(801, int(cfg.num_points))
    span_use = max(3.5 * max(g1_tot, 2.5 * mu_12, abs(delta_f) + 5.0), 30.0)
    f_ghz = np.linspace(-0.5 * span_use, 0.5 * span_use, n_pts)
    s_thru = np.zeros(n_pts, dtype=complex)
    t_bare_bright = np.zeros(n_pts, dtype=float)

    if scheme == "indirect_bus_scissor":
        # Two rings coupled to a shared bus with phase phi_B = pi/2 (Fabry-Perot bus-mediated EIT!)
        phi_b = 0.5 * math.pi
        h_m = np.array(
            [
                [-0.5 * delta_f - 0.5j * (g1_int + 2.0 * g_ext), -0.5j * g_ext * np.exp(1j * phi_b)],
                [-0.5j * g_ext * np.exp(1j * phi_b), +0.5 * delta_f - 0.5j * (g_dark + 2.0 * g_ext)],
            ],
            dtype=complex,
        )
        k_in = np.array([math.sqrt(g_ext), math.sqrt(g_ext) * np.exp(1j * phi_b)], dtype=complex)
        k_out = np.array([math.sqrt(g_ext) * np.exp(1j * phi_b), math.sqrt(g_ext)], dtype=complex)
        for i_f, f in enumerate(f_ghz):
            a_v = np.linalg.solve(f * np.eye(2) - h_m, 1j * k_in)
            s_thru[i_f] = np.exp(1j * phi_b) - np.dot(k_out, a_v)
            t_bare_bright[i_f] = abs(1.0 - 1j * g_ext / (f + 0.5j * g1_tot)) ** 2
    else:
        # Direct Bright-Dark Coupled-Ring CRIT/EIT (2-ring or 3-ring!)
        if n_rings == 2:
            h_m = np.array(
                [
                    [-0.5j * g1_tot, mu_12],
                    [mu_12, delta_f - 0.5j * g_dark],
                ],
                dtype=complex,
            )
            k_in = np.array([math.sqrt(g_ext), 0.0], dtype=complex)
        else:
            # 3-ring double-EIT / cascaded dark cavities: Bright R1 <-> Dark R2 <-> Dark R3
            h_m = np.array(
                [
                    [-0.5j * g1_tot, mu_12, 0.0],
                    [mu_12, delta_f - 0.5j * g_dark, 0.5 * mu_12],
                    [0.0, 0.5 * mu_12, -delta_f - 0.5j * g_dark],
                ],
                dtype=complex,
            )
            k_in = np.array([math.sqrt(g_ext), 0.0, 0.0], dtype=complex)
        eye_n = np.eye(n_rings, dtype=complex)
        for i_f, f in enumerate(f_ghz):
            a_v = np.linalg.solve(f * eye_n - h_m, 1j * k_in)
            s_thru[i_f] = 1.0 - np.dot(k_in, a_v)
            t_bare_bright[i_f] = abs(1.0 - 1j * g_ext / (f + 0.5j * g1_tot)) ** 2

    t_thru = np.abs(s_thru) ** 2
    d_om = 2.0 * math.pi * (f_ghz[1] - f_ghz[0]) * 1e9
    # Under exp(-i*omega*t) CMT convention, group delay is +d(phi)/d(omega)!
    tau_g_ps = +np.gradient(np.unwrap(np.angle(s_thru)), d_om) * 1e12

    # Measure transparency window peak near delta_f and slow-light delay factor S = tau_g / tau_rt
    m_win = np.abs(f_ghz - delta_f) <= max(0.8 * mu_12, 0.15 * g1_tot, 1.0)
    t_eit_peak = float(np.max(t_thru[m_win])) if np.any(m_win) else float(t_thru[n_pts // 2])
    t_dip_min = float(np.min(t_thru))
    eit_contrast_db = 10.0 * math.log10(max(t_eit_peak, 1e-9) / max(t_dip_min, 1e-9))

    # EIT peak FWHM (width of the central transparency peak above midpoint between dip min and EIT peak)
    mid_t = 0.5 * (t_eit_peak + t_dip_min)
    i_pk = int(np.where(m_win)[0][int(np.argmax(t_thru[m_win]))]) if np.any(m_win) else n_pts // 2
    lo, hi = i_pk, i_pk
    while lo > 0 and t_thru[lo - 1] >= mid_t:
        lo -= 1
    while hi < n_pts - 1 and t_thru[hi + 1] >= mid_t:
        hi += 1
    eit_fwhm_ghz = float(f_ghz[hi] - f_ghz[lo])

    # Slow-light group delay peak inside transparency window
    tau_slow_ps = float(np.max(tau_g_ps[m_win])) if np.any(m_win) else float(np.max(tau_g_ps))
    slow_light_factor = tau_slow_ps / max(fem["tau_rt_s"] * 1e12, 1e-6)
    dbp = (tau_slow_ps * 1e-12) * (eit_fwhm_ghz * 1e9)

    # Fano slope ratio (steepest |dT/df| normalized to bare Lorentzian slope)
    max_slope_eit = float(np.max(np.abs(np.gradient(t_thru, f_ghz))))
    max_slope_bare = float(np.max(np.abs(np.gradient(t_bare_bright, f_ghz))))
    slope_enhancement = max_slope_eit / max(max_slope_bare, 1e-9)

    gds_out = None
    if cfg.export_gds_path:
        r = float(cfg.ring_radius_um)
        w = float(cfg.ring_width_um)
        g_b = float(cfg.bus_gap_um)
        g_12 = float(cfg.eit_inter_ring_gap_um)
        pitch_y = 2.0 * r + w + g_12
        rings_g = [(0.0, k * pitch_y, r) for k in range(n_rings)]
        buses_g = [(-r - 15.0, -(r + w + g_b), +r + 15.0, -(r + w + g_b))]
        gds_out = _export_multi_mrr_gds(
            cfg.export_gds_path, w_um=w, ring_centers_and_radii=rings_g, buses=buses_g, cell_name=f"EIT_CRIT_{n_rings}R"
        )

    metrics = {
        "scheme": scheme,
        "num_rings": n_rings,
        "regime": regime,
        "mu_12_GHz": round(mu_12, 4),
        "eit_ats_threshold_mu_crit_GHz": round(mu_crit, 4),
        "mu_over_mu_crit": round(regime_ratio, 3),
        "bright_linewidth_GHz": round(g1_tot, 3),
        "dark_linewidth_GHz": round(g_dark, 4),
        "EIT_peak_transmission": round(t_eit_peak, 4),
        "EIT_contrast_dB": round(eit_contrast_db, 2),
        "EIT_window_FWHM_GHz": round(eit_fwhm_ghz, 4),
        "peak_slow_light_delay_ps": round(tau_slow_ps, 2),
        "slow_light_factor_S": round(slow_light_factor, 2),
        "delay_bandwidth_product": round(dbp, 3),
        "fano_slope_enhancement_x": round(slope_enhancement, 2),
        "gds_path": gds_out,
        "runtime_s": round(time.perf_counter() - t_start, 3),
    }

    return {
        "analysis": "multi_mrr_eit_ats_fano",
        "metrics": metrics,
        "elapsed_ms": round(metrics["runtime_s"] * 1000.0, 1),
        "curves": {
            "detuning_GHz": np.round(f_ghz, 4).tolist(),
            "thru_linear": np.round(t_thru, 5).tolist(),
            "bare_single_ring": np.round(t_bare_bright, 5).tolist(),
            "group_delay_ps": np.round(tau_g_ps, 3).tolist(),
        },
        "aux": {
            "detuning_GHz": np.round(f_ghz, 4).tolist(),
            "group_delay_ps": np.round(tau_g_ps, 3).tolist(),
        },
        "config": asdict(cfg),
    }


# ==============================================================================
# 3. Multi-Ring (2/3/4R) Extended-FSR Vernier Cascade & WDM Add-Drop Bank
# ==============================================================================

def simulate_multi_mrr_vernier_wdm(cfg: MultiMRRConfig) -> dict[str, Any]:
    """Live 2D-FEM Multi-Ring (N = 2, 3, 4) Coprime Vernier Cascade OR Multi-Channel WDM MRR Bank."""
    t_start = time.perf_counter()
    fem = _solve_multi_mrr_fem(cfg)
    mode = cfg.vernier_mode.lower().strip()
    wl0_nm = float(cfg.wavelength_nm)
    wl0_um = fem["wl_um"]
    neff = fem["neff"]
    ng = fem["ng"]
    r0 = float(cfg.ring_radius_um)
    w = float(cfg.ring_width_um)

    if mode == "wdm_mux_bank":
        # Multi-Channel ITU-Grid WDM Add-Drop MRR Filter Bank (4 / 8 / 16 channels, 1st or 2nd order per channel)
        n_ch = max(4, min(int(cfg.wdm_channels), 16))
        df_ch_ghz = float(cfg.wdm_spacing_ghz)
        dlam_ch_nm = (df_ch_ghz * 1e9) * ((wl0_um * 1e-6) ** 2 / C0_M_PER_S) * 1e9
        ord_ch = 2 if int(cfg.wdm_order_per_channel) >= 2 else 1

        # Ensure ring FSR exceeds total WDM band by >= 1.35x so no channel aliasing occurs!
        total_band_ghz = n_ch * df_ch_ghz
        fsr_target_ghz = max(fem["FSR_GHz"], 1.40 * total_band_ghz)
        r_base = C0_M_PER_S / (2.0 * math.pi * ng * fsr_target_ghz * 1e9) * 1e6
        r_base = min(r0, max(r_base, 3.5))
        l0_um = 2.0 * math.pi * r_base
        fsr_eff_ghz = (C0_M_PER_S / (ng * l0_um * 1e-6)) * 1e-9

        # Exact dispersive per-channel radius synthesis: m_0 = round(neff * 2*pi*R / wl0),
        # dR/R = (ng/neff) * (dlambda / lambda0) -> each channel lands EXACTLY on ITU grid!
        ch_wls_nm = [wl0_nm + (k - 0.5 * (n_ch - 1)) * dlam_ch_nm for k in range(n_ch)]
        ch_radii_um = [r_base * (1.0 + (ng / neff) * ((wl - wl0_nm) / wl0_nm)) for wl in ch_wls_nm]

        # 2nd-order maximally-flat Butterworth dual-ring CROW (exact Redheffer zero-reflection condition):
        #   t_12 = 2*t_b / (1 + t_b^2)  <=>  kappa_12 = (kappa_bus / (2 - kappa_bus))^2!
        bw_ch_ghz = 0.35 * df_ch_ghz
        if ord_ch == 2:
            kp_bus = float(np.clip(math.sqrt(2.0) * math.pi * bw_ch_ghz / fsr_eff_ghz, 0.02, 0.72))
            kp_rr = float(np.clip((kp_bus / (2.0 - kp_bus)) ** 2, 1e-4, 0.45))
        else:
            kp_bus = float(np.clip(math.pi * bw_ch_ghz / fsr_eff_ghz, 0.02, 0.72))
            kp_rr = 0.0
        gap_bus_um = _gap_from_kappa(kp_bus, fem, is_ring_ring=False)
        gap_rr_um = _gap_from_kappa(kp_rr, fem, is_ring_ring=True) if ord_ch == 2 else 0.0

        # Evaluate full-band WDM bank spectra
        n_pts = max(801, int(cfg.num_points))
        wl_grid_nm = np.linspace(ch_wls_nm[0] - 1.5 * dlam_ch_nm, ch_wls_nm[-1] + 1.5 * dlam_ch_nm, n_pts)
        drop_spectra_db: list[list[float]] = []
        thru_total = np.ones(n_pts, dtype=complex)
        t_b = math.sqrt(1.0 - kp_bus)
        a_rt = 10.0 ** (-0.5 * (float(cfg.alpha_loss_db_per_cm) * (l0_um * 1e-4)) / 10.0)

        ch_drop_arr = np.zeros((n_ch, n_pts), dtype=float)
        for k_ch, (wl_c, r_c) in enumerate(zip(ch_wls_nm, ch_radii_um)):
            df_c_ghz = -((wl_grid_nm - wl_c) * 1e-9) * (C0_M_PER_S / ((wl0_um * 1e-6) ** 2)) * 1e-9
            phi_c = 2.0 * math.pi * df_c_ghz / fsr_eff_ghz
            z_rt = a_rt * np.exp(-1j * phi_c)
            if ord_ch == 1:
                den = 1.0 - (t_b * t_b) * z_rt
                h_t = (t_b - t_b * z_rt) / den
                h_d = -kp_bus * math.sqrt(a_rt) * np.exp(-0.5j * phi_c) / den
            else:
                # 2nd-order flat-top Butterworth dual-ring CROW per WDM channel (exact Redheffer!)
                t_12 = math.sqrt(1.0 - kp_rr)
                s_12 = math.sqrt(kp_rr)
                s_b = math.sqrt(kp_bus)
                # Mirror 2 (drop bus) -> Ring 2 -> Mirror 1 (inter-ring) -> Ring 1 -> Mirror 0 (thru bus)
                d2 = 1.0 - t_12 * t_b * z_rt
                r2 = (t_12 - t_b * z_rt) / d2
                tau2 = (-1j * s_12) * math.sqrt(a_rt) * np.exp(-0.5j * phi_c) * (-1j * s_b) / d2
                d1 = 1.0 - t_b * r2 * z_rt
                h_t = (t_b - r2 * z_rt) / d1
                h_d = (-1j * s_b) * math.sqrt(a_rt) * np.exp(-0.5j * phi_c) * tau2 / d1
            ch_drop_arr[k_ch] = np.abs(thru_total * h_d) ** 2
            thru_total = thru_total * h_t
            drop_spectra_db.append(np.round(10.0 * np.log10(np.maximum(ch_drop_arr[k_ch], 1e-9)), 3).tolist())

        # Adjacent-channel crosstalk at center of middle channel
        k_mid = n_ch // 2
        i_mid = int(np.argmin(np.abs(wl_grid_nm - ch_wls_nm[k_mid])))
        il_drop_db = float(-10.0 * math.log10(max(ch_drop_arr[k_mid, i_mid], 1e-9)))
        xt_adj = max(ch_drop_arr[k_mid - 1, i_mid], ch_drop_arr[min(n_ch - 1, k_mid + 1), i_mid])
        xt_adj_db = float(10.0 * math.log10(max(xt_adj, 1e-12) / max(ch_drop_arr[k_mid, i_mid], 1e-12)))

        # 1-FSR heater tuning power per ring
        d_temp_fsr_k = (wl0_um / max(l0_um * abs(fem["dn_dt_per_k"]), 1e-12))
        p_fsr_mw = d_temp_fsr_k / max(float(cfg.heater_r_th_k_per_mw), 0.1)

        gds_out = None
        if cfg.export_gds_path:
            pitch_x = 2.0 * r_base + 14.0
            rings_g: list[tuple[float, float, float]] = []
            buses_g = [(-r_base - 15.0, -(r_base + w + gap_bus_um), (n_ch - 1) * pitch_x + r_base + 15.0, -(r_base + w + gap_bus_um))]
            for k_ch, r_c in enumerate(ch_radii_um):
                cx = k_ch * pitch_x
                rings_g.append((cx, 0.0, r_c))
                if ord_ch == 2:
                    cy2 = 2.0 * r_c + w + gap_rr_um
                    rings_g.append((cx, cy2, r_c))
                    buses_g.append((cx - r_c - 6.0, cy2 + r_c + w + gap_bus_um, cx + r_c + 6.0, cy2 + r_c + w + gap_bus_um))
                else:
                    buses_g.append((cx - r_c - 6.0, r_c + w + gap_bus_um, cx + r_c + 6.0, r_c + w + gap_bus_um))
            gds_out = _export_multi_mrr_gds(
                cfg.export_gds_path, w_um=w, ring_centers_and_radii=rings_g, buses=buses_g, cell_name=f"WDM_BANK_{n_ch}CH_O{ord_ch}"
            )

        metrics = {
            "mode": "wdm_mux_bank",
            "channels": n_ch,
            "order_per_channel": ord_ch,
            "total_rings": n_ch * ord_ch,
            "channel_spacing_GHz": df_ch_ghz,
            "channel_spacing_nm": round(dlam_ch_nm, 3),
            "ring_FSR_GHz": round(fsr_eff_ghz, 2),
            "base_radius_um": round(r_base, 3),
            "bus_gap_um": round(gap_bus_um, 4),
            "inter_ring_gap_um": round(gap_rr_um, 4),
            "drop_IL_dB": round(il_drop_db, 3),
            "adjacent_crosstalk_dB": round(xt_adj_db, 2),
            "tuning_power_per_FSR_mW": round(p_fsr_mw, 2),
            "gds_path": gds_out,
            "runtime_s": round(time.perf_counter() - t_start, 3),
        }

        return {
            "analysis": "multi_mrr_vernier_wdm",
            "metrics": metrics,
            "elapsed_ms": round(metrics["runtime_s"] * 1000.0, 1),
            "curves": {
                "wavelength_nm": np.round(wl_grid_nm, 5).tolist(),
                "thru_dB": np.round(10.0 * np.log10(np.maximum(np.abs(thru_total) ** 2, 1e-9)), 3).tolist(),
                "ch0_drop_dB": drop_spectra_db[0],
                "ch_mid_drop_dB": drop_spectra_db[k_mid],
                "all_channel_drops_dB": drop_spectra_db,
            },
            "config": asdict(cfg),
        }

    # --- Sub-Mode A: Coprime Multi-Ring (N = 2, 3, 4) Extended-FSR Vernier Cascade ---
    n_v = max(2, min(int(cfg.num_rings), 4))
    if cfg.vernier_orders and len(cfg.vernier_orders) >= 2:
        orders = [max(2, int(m)) for m in cfg.vernier_orders[:4]]
        n_v = len(orders)
    else:
        default_orders = {2: [7, 8], 3: [7, 6, 5], 4: [11, 7, 6, 5]}
        orders = default_orders[n_v]

    # Exact Coprime FSR Vernier Law:
    # Choose FSR_k = q_k * FSR_base (equivalently R_k = R_0 * (q_max / q_k)) for pairwise-coprime q_k!
    # Then ALL N rings simultaneously align ONLY at f = lcm(q_k) * FSR_base = (lcm / q_max) * FSR_0!
    q_max = max(orders)
    lcm_val = orders[0]
    for qv in orders[1:]:
        lcm_val = math.lcm(lcm_val, qv)
    vernier_expansion_x = lcm_val / q_max

    radii_um = [r0 * (q_max / qv) for qv in orders]
    fsrs_ghz = [fem["FSR_GHz"] * (qv / q_max) for qv in orders]
    fsr_eff_ghz = fsrs_ghz[0] * (lcm_val / orders[0])
    fsr_eff_nm = (wl0_um * wl0_um) / (ng * (C0_M_PER_S / (ng * fsr_eff_ghz * 1e9) * 1e6)) * 1e3

    # High-resolution spectrum over 0.96 * FSR_eff (resolves interstitial side modes cleanly)
    n_pts = max(2401, int(cfg.num_points))
    span_use_ghz = min(0.96 * fsr_eff_ghz, 28000.0)
    f_ghz = np.linspace(-0.5 * span_use_ghz, 0.5 * span_use_ghz, n_pts)
    wl_grid_nm = wl0_nm - (f_ghz * 1e9) * ((wl0_um * 1e-6) ** 2 / C0_M_PER_S) * 1e9

    kp_v = max(min(fem["kappa_bus_power"], 0.08), 0.03)
    t_v = math.sqrt(1.0 - kp_v)
    h_casc = np.ones(n_pts, dtype=complex)
    single_ring_db = None
    for k_v, (rk, fk) in enumerate(zip(radii_um, fsrs_ghz)):
        a_k = 10.0 ** (-0.5 * (float(cfg.alpha_loss_db_per_cm) * (2.0 * math.pi * rk * 1e-4)) / 10.0)
        phi_k = 2.0 * math.pi * f_ghz / fk
        h_k = -kp_v * math.sqrt(a_k) * np.exp(-0.5j * phi_k) / (1.0 - (t_v * t_v) * a_k * np.exp(-1j * phi_k))
        if k_v == 0:
            single_ring_db = 10.0 * np.log10(np.maximum(np.abs(h_k) ** 2, 1e-12))
        h_casc = h_casc * h_k

    drop_casc_db = 10.0 * np.log10(np.maximum(np.abs(h_casc) ** 2, 1e-12))
    # Main peak at f = 0; evaluate exact interstitial peaks at EVERY ring resonance m * FSR_0 inside (0, FSR_eff)!
    i0 = int(np.argmin(np.abs(f_ghz)))
    main_peak_db = float(drop_casc_db[i0])
    il_main_db = max(0.0, -main_peak_db)

    # Exact analytical evaluation at all integer multiples m * FSR_k inside (0.5*min(FSR), 0.95*FSR_eff)
    inter_cands_ghz: list[float] = []
    for fk in fsrs_ghz:
        m_max_k = int(math.floor(0.95 * fsr_eff_ghz / fk))
        for m_i in range(1, min(m_max_k + 1, 60)):
            inter_cands_ghz.append(m_i * fk)
    f_cand = np.array(inter_cands_ghz, dtype=float)
    if len(f_cand):
        hc_cand = np.ones_like(f_cand, dtype=complex)
        for rk, fk in zip(radii_um, fsrs_ghz):
            a_k = 10.0 ** (-0.5 * (float(cfg.alpha_loss_db_per_cm) * (2.0 * math.pi * rk * 1e-4)) / 10.0)
            pk = 2.0 * math.pi * f_cand / fk
            hc_cand *= -kp_v * math.sqrt(a_k) * np.exp(-0.5j * pk) / (1.0 - (t_v * t_v) * a_k * np.exp(-1j * pk))
        max_inter_db = float(np.max(10.0 * np.log10(np.maximum(np.abs(hc_cand) ** 2, 1e-12))))
    else:
        max_inter_db = -60.0
    smsr_db = float(main_peak_db - max_inter_db)

    # 3-dB linewidth of main Vernier peak (high-res zoom around f = 0)
    f_zoom = np.linspace(-0.25 * fsrs_ghz[0], 0.25 * fsrs_ghz[0], 1001)
    hz = np.ones_like(f_zoom, dtype=complex)
    for rk, fk in zip(radii_um, fsrs_ghz):
        a_k = 10.0 ** (-0.5 * (float(cfg.alpha_loss_db_per_cm) * (2.0 * math.pi * rk * 1e-4)) / 10.0)
        phi_k = 2.0 * math.pi * f_zoom / fk
        hz *= -kp_v * math.sqrt(a_k) * np.exp(-0.5j * phi_k) / (1.0 - (t_v * t_v) * a_k * np.exp(-1j * phi_k))
    hz_db = 10.0 * np.log10(np.maximum(np.abs(hz) ** 2, 1e-12))
    ab3 = hz_db >= (float(np.max(hz_db)) - 3.0)
    fwhm_ghz = float(f_zoom[np.where(ab3)[0][-1]] - f_zoom[np.where(ab3)[0][0]]) if np.any(ab3) else 0.0

    gds_out = None
    if cfg.export_gds_path:
        g_b = float(cfg.bus_gap_um)
        rings_g = []
        buses_g = []
        x_cur = 0.0
        for k_v, rk in enumerate(radii_um):
            rings_g.append((x_cur, 0.0, rk))
            buses_g.append((x_cur - rk - 8.0, +(rk + w + g_b), x_cur + rk + 8.0, +(rk + w + g_b)))
            buses_g.append((x_cur - rk - 8.0, -(rk + w + g_b), x_cur + rk + 8.0, -(rk + w + g_b)))
            x_cur += 2.0 * rk + 24.0
        gds_out = _export_multi_mrr_gds(
            cfg.export_gds_path, w_um=w, ring_centers_and_radii=rings_g, buses=buses_g, cell_name=f"VERNIER_{n_v}R"
        )

    metrics = {
        "mode": "vernier_cascade",
        "num_rings": n_v,
        "coprime_orders": orders,
        "ring_radii_um": [round(rk, 3) for rk in radii_um],
        "single_ring_FSR_GHz": round(fsrs_ghz[0], 2),
        "vernier_expansion_factor_x": round(vernier_expansion_x, 2),
        "extended_FSR_GHz": round(fsr_eff_ghz, 1),
        "extended_FSR_nm": round(fsr_eff_nm, 2),
        "interstitial_SMSR_dB": round(smsr_db, 2),
        "main_peak_IL_dB": round(il_main_db, 3),
        "main_peak_FWHM_GHz": round(fwhm_ghz, 3),
        "gds_path": gds_out,
        "runtime_s": round(time.perf_counter() - t_start, 3),
    }

    return {
        "analysis": "multi_mrr_vernier_wdm",
        "metrics": metrics,
        "elapsed_ms": round(metrics["runtime_s"] * 1000.0, 1),
        "curves": {
            "detuning_GHz": np.round(f_ghz, 2).tolist(),
            "wavelength_nm": np.round(wl_grid_nm, 4).tolist(),
            "vernier_drop_dB": np.round(drop_casc_db, 3).tolist(),
            "single_ring_drop_dB": np.round(single_ring_db, 3).tolist() if single_ring_db is not None else [],
        },
        "config": asdict(cfg),
    }


# ==============================================================================
# 4. Multi-MRR Wafer Disorder Monte-Carlo & Thermal-Crosstalk Auto-Alignment
# ==============================================================================

def simulate_multi_mrr_disorder_tuning(cfg: MultiMRRConfig) -> dict[str, Any]:
    """Live 2D-FEM dn_eff/dW wafer disorder ensemble + H_th^-1 multi-heater auto-alignment."""
    t_start = time.perf_counter()
    fem = _solve_multi_mrr_fem(cfg)
    wl_m = float(cfg.wavelength_nm) * 1e-9
    wl_um = fem["wl_um"]
    r_um = max(float(cfg.ring_radius_um), 3.0)
    w_um = float(cfg.ring_width_um)
    fsr_ghz = fem["FSR_GHz"]
    n = max(3, min(int(cfg.num_rings), 6))

    # Live 2D-FEM width sensitivity dn_eff / dW [1/um] -> df / dW [GHz/nm]
    core_fn = get_material_fn(cfg.core_material)
    clad_fn = get_material_fn(cfg.clad_material)
    top_fn = get_material_fn(cfg.top_clad_material)
    pad_x = max(1.8, 0.5 * w_um + 1.15 * wl_um)
    pad_y = max(1.6, 1.15 * wl_um)
    dw_um = 0.010
    spec_hi = WaveguideCrossSectionSpec(
        w_bottom_um=w_um + dw_um,
        h_film_um=float(cfg.film_height_um),
        h_slab_um=float(cfg.slab_height_um),
        sidewall_deg=float(cfg.sidewall_deg),
        core_material_fn=core_fn,
        clad_material_fn=clad_fn,
        top_clad_material_fn=top_fn,
        x_min_um=-min(pad_x, 0.75 * r_um),
        x_max_um=+pad_x,
        h_box_um=pad_y,
        h_top_clad_um=pad_y,
        temperature_k=T_REF_K,
    )
    m_hi = _solve_single_mode(spec_hi, wl_m, r_um * 1e-6, cfg.polarization, "fem", float(cfg.core_mesh_res_um), export_grid=False)
    dneff_dw_per_um = (float(np.real(m_hi.n_eff)) - fem["neff"]) / dw_um
    f0_ghz = (C0_M_PER_S / wl_m) * 1e-9
    # Resonance frequency shift per nm width error: df/dW = -(f0 / ng) * (dn_eff / dW) * 1e-3 [GHz/nm]
    df_dw_ghz_per_nm = -(f0_ghz / fem["ng"]) * dneff_dw_per_um * 1e-3
    # Thermal tuning coefficient df/dT = -(f0 / ng) * (dn/dT) [GHz/K] (negative for positive dn/dT -> heating red-shifts f!)
    df_dt_ghz_per_k = -(f0_ghz / fem["ng"]) * fem["dn_dt_per_k"]

    # Synthesize ideal N-ring Butterworth CROW couplings for cfg.target_bw_ghz
    g_proto = [1.0] + [2.0 * math.sin((2 * k - 1) * math.pi / (2.0 * n)) for k in range(1, n + 1)] + [1.0]
    bw_t = float(cfg.target_bw_ghz)
    g_ext_in = bw_t / g_proto[1]
    g_ext_out = bw_t / g_proto[n]
    mu_list = [bw_t / (2.0 * math.sqrt(g_proto[k] * g_proto[k + 1])) for k in range(1, n)]
    g_int = fem["gamma_int_ghz"]

    def _eval_crow_drop(det_ghz: np.ndarray, f_arr: np.ndarray) -> np.ndarray:
        h_m = np.diag(det_ghz - 0.5j * np.full(n, g_int))
        h_m[0, 0] -= 0.5j * g_ext_in
        h_m[n - 1, n - 1] -= 0.5j * g_ext_out
        for k in range(n - 1):
            h_m[k, k + 1] = mu_list[k]
            h_m[k + 1, k] = mu_list[k]
        k_in = np.zeros(n, dtype=complex)
        k_in[0] = math.sqrt(g_ext_in)
        k_out = np.zeros(n, dtype=complex)
        k_out[n - 1] = math.sqrt(g_ext_out)
        eye_n = np.eye(n, dtype=complex)
        drop_db = np.zeros(len(f_arr), dtype=float)
        for i_f, fv in enumerate(f_arr):
            av = np.linalg.solve(fv * eye_n - h_m, 1j * k_in)
            sd = -np.dot(k_out, av)
            drop_db[i_f] = 10.0 * math.log10(max(abs(sd) ** 2, 1e-9))
        return drop_db

    f_grid = np.linspace(-2.5 * bw_t, 2.5 * bw_t, 301)
    m_pb = np.abs(f_grid) <= 0.35 * bw_t
    ideal_db = _eval_crow_drop(np.zeros(n), f_grid)
    ideal_ripple = float(np.max(ideal_db[m_pb]) - np.min(ideal_db[m_pb]))
    ideal_il = float(max(0.0, -np.max(ideal_db[m_pb])))

    # Physical 2D thermal crosstalk matrix H_th [K / mW]: H_ij = R_th * xtalk^|i-j|
    r_th = float(cfg.heater_r_th_k_per_mw)
    xt = float(np.clip(cfg.thermal_xtalk_neighbor, 0.0, 0.45))
    h_th = np.array([[r_th * (xt ** abs(i - j)) for j in range(n)] for i in range(n)], dtype=float)
    h_th_inv = np.linalg.inv(h_th)

    # Monte-Carlo wafer fabrication disorder ensemble
    rng = np.random.default_rng(42)
    n_trials = max(8, min(int(cfg.disorder_n_trials), 60))
    sig_w = float(cfg.disorder_sigma_w_nm)
    rho_corr = float(np.clip(cfg.disorder_correlated_frac, 0.0, 0.99))

    ripples_before = []
    ripples_after = []
    total_powers_mw = []
    worst_before_db = None
    worst_after_db = None
    worst_powers = None
    worst_rip = -1.0

    for _ in range(n_trials):
        dw_common = rng.normal(0.0, sig_w * math.sqrt(rho_corr))
        dw_local = rng.normal(0.0, sig_w * math.sqrt(1.0 - rho_corr), size=n)
        dw_rings_nm = dw_common + dw_local
        det_raw = df_dw_ghz_per_nm * dw_rings_nm

        # Evaluate raw untuned passband around mean die frequency
        f_center_raw = float(np.mean(det_raw))
        db_raw = _eval_crow_drop(det_raw - f_center_raw, f_grid)
        rip_raw = float(np.max(db_raw[m_pb]) - np.min(db_raw[m_pb]))
        ripples_before.append(rip_raw)

        # Thermal auto-alignment: microheaters can only HEAT (dT_k >= 0 -> shift f by sign(df_dt)).
        # To align all rings to a common target frequency f_align while ensuring p = H_th^-1 dT >= 0:
        #   df_needed_k = f_align - det_raw_k => dT_req_k = (f_align - det_raw_k) / df_dt
        # Solve exact minimum common shift f_align such that min(H_th^-1 dT_req) >= 0!
        # Let dT_rel = (-det_raw) / df_dt; shifting f_align adds uniform dT_0 * ones(n),
        # so p = H_th^-1 (dT_rel + dT_0 * ones) = p_rel + dT_0 * p_ones >= 0!
        dt_rel = (-det_raw) / df_dt_ghz_per_k
        p_rel = h_th_inv @ dt_rel
        p_ones = h_th_inv @ np.ones(n)
        # Pick smallest dT_0 such that p_rel[k] + dT_0 * p_ones[k] >= 0 for all k
        ratios = [-p_rel[k] / max(p_ones[k], 1e-9) for k in range(n)]
        dt_0 = max(max(ratios), 0.0)
        p_cmd_mw = np.maximum(p_rel + dt_0 * p_ones, 0.0)
        # Apply actual physical temperature rise (with 0.5% DAC quantization realism -> 8-bit heater DAC)
        p_dac = np.round(p_cmd_mw * 20.0) / 20.0  # 0.05 mW heater DAC step
        dt_actual = h_th @ p_dac
        det_aligned = det_raw + df_dt_ghz_per_k * dt_actual
        f_center_al = float(np.mean(det_aligned))
        db_al = _eval_crow_drop(det_aligned - f_center_al, f_grid)
        rip_al = float(np.max(db_al[m_pb]) - np.min(db_al[m_pb]))

        ripples_after.append(rip_al)
        total_powers_mw.append(float(np.sum(p_dac)))

        if rip_raw > worst_rip:
            worst_rip = rip_raw
            worst_before_db = db_raw
            worst_after_db = db_al
            worst_powers = p_dac.tolist()

    yield_before_pct = 100.0 * sum(1 for r_v in ripples_before if r_v <= 1.0) / n_trials
    yield_after_pct = 100.0 * sum(1 for r_v in ripples_after if r_v <= 1.0) / n_trials

    metrics = {
        "num_rings": n,
        "core_material": cfg.core_material,
        "dneff_dW_per_um": round(dneff_dw_per_um, 4),
        "df_dW_GHz_per_nm": round(df_dw_ghz_per_nm, 2),
        "df_dT_GHz_per_K": round(df_dt_ghz_per_k, 3),
        "disorder_sigma_w_nm": sig_w,
        "ideal_ripple_dB": round(ideal_ripple, 3),
        "ideal_IL_dB": round(ideal_il, 3),
        "median_ripple_before_dB": round(float(np.median(ripples_before)), 2),
        "worst_ripple_before_dB": round(float(np.max(ripples_before)), 2),
        "median_ripple_after_dB": round(float(np.median(ripples_after)), 3),
        "worst_ripple_after_dB": round(float(np.max(ripples_after)), 3),
        "yield_1dB_before_pct": round(yield_before_pct, 1),
        "yield_1dB_after_pct": round(yield_after_pct, 1),
        "mean_total_heater_power_mW": round(float(np.mean(total_powers_mw)), 2),
        "worst_die_heater_powers_mW": [round(x, 2) for x in (worst_powers or [])],
        "thermal_crosstalk_neighbor": xt,
        "runtime_s": round(time.perf_counter() - t_start, 3),
    }

    return {
        "analysis": "multi_mrr_disorder_tuning",
        "metrics": metrics,
        "elapsed_ms": round(metrics["runtime_s"] * 1000.0, 1),
        "curves": {
            "detuning_GHz": np.round(f_grid, 3).tolist(),
            "ideal_drop_dB": np.round(ideal_db, 3).tolist(),
            "disordered_untuned_dB": np.round(worst_before_db, 3).tolist() if worst_before_db is not None else [],
            "thermal_aligned_dB": np.round(worst_after_db, 3).tolist() if worst_after_db is not None else [],
        },
        "config": asdict(cfg),
    }


def simulate_multi_mrr_suite(cfg: MultiMRRConfig) -> dict[str, Any]:
    """Unified entry point for all 4 Multi-MRR physics engines."""
    an = cfg.analysis.lower().strip()
    if an == "multi_mrr_eit_ats_fano":
        return simulate_multi_mrr_eit_ats_fano(cfg)
    if an == "multi_mrr_vernier_wdm":
        return simulate_multi_mrr_vernier_wdm(cfg)
    if an == "multi_mrr_disorder_tuning":
        return simulate_multi_mrr_disorder_tuning(cfg)
    return simulate_coupled_mrr_network(cfg)
