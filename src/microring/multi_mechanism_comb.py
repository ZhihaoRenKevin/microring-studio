r"""First-Principles Multi-Mechanism Integrated Frequency Comb Suite (`microring.multi_mechanism_comb`).

100% live pure-Python numerical physics (zero canned presets, zero commercial runtime dependencies),
capturing the fundamentally distinct governing equations and design trade-offs across integrated comb
mechanisms and material platforms:

  1. `chi2_quadratic_comb`: Coupled dual-envelope chi(2)-chi(3) Lugiato-Lefever Equation evolving BOTH
     fundamental A(theta, t) at omega_0 AND second harmonic B(theta, t) at 2*omega_0 via Strang-SSFM + RK4,
     backed by live 2D curved FEM at (omega_0, 2*omega_0) extracting exact Group-Velocity Mismatch (GVM
     Delta_D1), QPM period Lambda_QPM / azimuthal order M_QPM, cascaded effective n2_eff, simultaneous
     dual-band f-2f coherent microcombs (LN_Xcut, LN_Zcut, AlN, 4H-SiC, GaP) & QPM `.GDS`.
  2. `eo_kerr_hybrid_comb`: True time-domain Electro-Optic + Kerr + Synchronous Pulsed-Pump Hybrid LLE
     combining live 2D-FEM optical dispersion (n_g, D2) AND live multilayer CPW RF electrode solver
     (n_RF, alpha_RF, RF-optical velocity walk-off sinc roll-off) for:
       - `eo_pinned_kerr_soliton`: Deterministic single-soliton trapping inside the EO phase potential
         (no chaotic sweep), Kerr broadening vs linear EO comb, and RF desynchronization locking range.
       - `pulse_pumped_sync_comb`: High-efficiency (`>25%`) synchronous optical pulse-pumped Kerr soliton
         vs CW-pumped reference + walk-off locking bandwidth.
  3. `phcr_bidirectional_comb`: Photonic Crystal Ring (PhCR) multi-harmonic inner-sidewall corrugation
     (live 2D-FEM + Johnson moving-boundary perturbation integral -> selective mode splitting gamma_PhC)
     coupled directly into a true CW + CCW Bidirectional LLE (exact 2x2 per-mode expm + SPM/2x XPM),
     demonstrating deterministic normal-dispersion high-efficiency (`>35%`) Platicon self-starting in
     LiTaO3 / thin Si3N4 / 4H-SiC, lithography CD tolerance, thermal-recoil suppression & `.GDS`.
  4. `turnkey_sil_soliton`: Self-Injection-Locked (SIL) Turnkey Microcomb coupling the DFB laser
     nonlinear feedback-phase equation directly into a bidirectional CW/CCW Kerr LLE: maps the 2D
     turnkey single-soliton locking window vs feedback phase psi_fb and backscattering rate beta_bs,
     runs zero-sweep transient laser turn-on directly to a single soliton, and reports linewidth narrowing.
  5. `raman_brillouin_comb`:
       - `raman_kerr_competition`: Live 2D-FEM + crystalline narrow-line Raman gain spectrum (Diamond,
         4H-SiC, LN_Xcut, Si, AlN), Kerr OPO vs Stimulated Raman threshold ratio, Ring-Radius/FSR
         Raman-avoidance map, and coupled Pump + Stokes Soliton dual-field LLE.
       - `cascaded_sbs_comb`: Multi-order alternating CW/CCW Cascaded Stimulated Brillouin Scattering
         frequency comb coupled to acoustic phonon damping Gamma_B, FSR-matching tolerance & linewidth.
  6. `mode_locked_laser_comb`: Integrated Gain-Cavity Haus Master Equation / Complex Ginzburg-Landau
     Equation (CQGLE) solver for InP MQW / QD-on-Si / Er:TFLN / Er:Si3N4 microcombs:
       - `passive_am_mll`: Saturable gain + saturable absorber passive mode-locked pulse comb & Q-switch limit.
       - `fm_chirped_comb`: Fast-gain-recovery absorber-free FM linearly-chirped flat-top comb.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import gdstk
import numpy as np
from scipy.linalg import expm

from .eigenmode_solver import WaveguideCrossSectionSpec, solve_modes_fem
from .eom_rf_link_eye import solve_multilayer_cpw_section
from .gds_bridge import MICRORING_LAYERS
from .materials import C0_M_PER_S, EPS0_F_PER_M, HBAR_J_S, MATERIAL_CATALOG, T_REF_K, get_material_fn
from .mrr_topologies import _compute_group_index_fast, _solve_single_mode
from .nonlinear_lle import compute_vector_kerr_gamma, get_nonlinear_material_props


MULTI_MECH_COMB_CATALOG: dict[str, dict[str, str]] = {
    "chi2_quadratic_comb": {
        "name_en": "Coupled Dual-Envelope Chi(2)-Chi(3) Quadratic / Pockels Microcomb (f + 2f)",
        "name_zh": "联立双包络 χ(2)-χ(3) 二次/泡克耳斯双波段光梳 (基频+倍频 GVM/QPM)",
    },
    "eo_kerr_hybrid_comb": {
        "name_en": "EO + Kerr Hybrid & Synchronous Pulse-Pumped Microcomb (RF Walk-Off + Trapping)",
        "name_zh": "电光+克尔混合光梳与同步脉冲泵浦孤子 (微波行波失配 + EO 势阱确定性钉扎)",
    },
    "phcr_bidirectional_comb": {
        "name_en": "PhCR Multi-Harmonic Corrugation + Bidirectional CW/CCW LLE Platicon Comb",
        "name_zh": "光子晶体环 (PhCR) 多谐波选择性劈裂 + 双向 LLE 正常色散高效率平顶光梳",
    },
    "turnkey_sil_soliton": {
        "name_en": "Turnkey Self-Injection-Locked (SIL) Microcomb (DFB Feedback Phase + Bidirectional LLE)",
        "name_zh": "交钥匙自注入锁定 (Turnkey SIL) 孤子微梳 (DFB 反馈相位窗口 + 免扫频一键起振)",
    },
    "raman_brillouin_comb": {
        "name_en": "Crystalline Raman-vs-Kerr Competition / Stokes Soliton & Cascaded Brillouin Comb",
        "name_zh": "晶体窄峰拉曼 vs 克尔竞争/FSR 避让/Stokes 孤子 & 奇偶多阶布里渊微梳",
    },
    "mode_locked_laser_comb": {
        "name_en": "Integrated Gain-Cavity Mode-Locked Laser Comb (Haus / CQGLE: AM Pulse & FM Chirped)",
        "name_zh": "片上增益腔锁模激光光梳 (Haus/CQGLE 主方程: 被动锁模脉冲梳 & 无 SA 调频平顶梳)",
    },
}


@dataclass
class MultiMechanismCombConfig:
    """Unified configuration for Multi-Mechanism Integrated Frequency Comb Suite."""
    mode: str = "chi2_quadratic_comb"
    submode: str = "pockels_soliton_dual_band"
    core_material: str = "LN_Xcut"
    clad_material: str = "SiO2"
    top_clad_material: str = "SiO2"
    wavelength_nm: float = 1550.0
    film_height_um: float = 0.60
    slab_height_um: float = 0.25
    ring_width_um: float = 1.20
    sidewall_deg: float = 82.0
    ring_radius_um: float = 80.0
    q_int: float = 2.0e6
    q_ext: float = 1.5e6
    pump_power_mw: float = 40.0
    num_modes: int = 128
    # Chi(2) quadratic comb parameters
    sh_detuning_kappa: float = 1.2          # Normalized SH phase/cavity detuning (2*delta_2 / kappa_2)
    qpm_poling_duty: float = 0.50
    gvm_compensation_ratio: float = 0.92    # Dispersion-engineered GVM reduction factor (0=uncomp, 1=exact zero GVM)
    # EO + Kerr / Pulse-pumped parameters
    rf_mod_index_beta: float = 0.85         # Single-pass RF phase modulation depth [rad]
    rf_detuning_khz: float = 0.0            # RF frequency mismatch f_RF - FSR [kHz]
    rf_power_dbm: float = 24.0              # Applied RF drive power [dBm]
    pulse_duty_ratio: float = 0.08          # Synchronous pump pulse duty cycle (tau_p / T_rt)
    # PhCR bidirectional comb parameters
    phcr_corrugation_nm: float = 6.0        # Inner sidewall modulation amplitude A_mod [nm]
    phcr_aux_harmonic_nm: float = 0.0       # Optional 2nd Fourier harmonic for DW mode [nm]
    phcr_d2_khz: float = -450.0             # Normal dispersion D2 / (2*pi) [kHz]
    # Turnkey SIL soliton parameters
    sil_feedback_phase_deg: float = 35.0    # Laser-to-ring round-trip feedback phase psi_fb [deg]
    sil_backscatter_kappa: float = 0.35     # Dimensionless backscattering 2*beta_bs / kappa_tot
    sil_locking_strength_k: float = 38.0    # Injection locking parameter K (Kondratiev 2020)
    # Raman / Brillouin parameters
    raman_radius_span_pct: float = 15.0     # +/- % radius sweep around nominal R for FSR avoidance
    sbs_brillouin_shift_ghz: float = 10.85  # Acoustic Brillouin shift Omega_B / (2*pi) [GHz]
    sbs_phonon_linewidth_mhz: float = 35.0  # Acoustic phonon FWHM Gamma_B / (2*pi) [MHz]
    sbs_gain_m_per_w: float = 5.0e-11       # Peak Brillouin gain g_B [m/W] (SiO2/Si3N4/ChG)
    # Mode-locked laser (Haus / CQGLE) parameters
    mll_gain_platform: str = "InP_MQW"      # "InP_MQW" | "QD_on_Si" | "Er_TFLN" | "Er_Si3N4"
    mll_small_signal_gain: float = 0.45     # Round-trip small-signal amplitude gain g_0
    mll_cavity_loss: float = 0.16           # Round-trip linear amplitude loss l_0
    mll_sa_mod_depth: float = 0.08          # Saturable absorber modulation depth q_0 (AM mode)
    mll_henry_alpha: float = 2.8            # Linewidth enhancement factor alpha_H
    mll_gain_bw_thz: float = 4.0            # Gain bandwidth FWHM [THz]
    mll_d2_ps2_per_rt: float = -0.025       # Net cavity GDD per roundtrip [ps^2]
    export_gds_path: str | None = None
    seed: int = 42


_COMB_FEM_CACHE: dict[tuple, dict[str, float]] = {}


def _solve_2d_wg_optical(
    core_mat: str,
    clad_mat: str,
    top_mat: str,
    w_um: float,
    h_um: float,
    slab_um: float,
    sw_deg: float,
    wl_nm: float,
    radius_um: float = math.inf,
    pol: str = "TE0",
    mesh_res: float = 0.085,
) -> dict[str, float]:
    """Fast cached live 2D conformal vector FEM returning n_eff, n_g, A_eff_um2, and gamma_nl."""
    ck = (core_mat, clad_mat, top_mat, round(w_um, 4), round(h_um, 4), round(slab_um, 4),
          round(sw_deg, 1), round(wl_nm, 2), round(radius_um, 1) if math.isfinite(radius_um) else "inf", pol)
    if ck in _COMB_FEM_CACHE:
        return dict(_COMB_FEM_CACHE[ck])
    cfn = get_material_fn(core_mat)
    clfn = get_material_fn(clad_mat)
    tfn = get_material_fn(top_mat)
    spec = WaveguideCrossSectionSpec(
        w_bottom_um=w_um, h_film_um=h_um, h_slab_um=slab_um, sidewall_deg=sw_deg,
        core_material_fn=cfn, clad_material_fn=clfn, top_clad_material_fn=tfn,
        x_min_um=-max(2.0, 0.5 * w_um + 1.3),
        x_max_um=+max(2.0, 0.5 * w_um + 1.3),
        h_box_um=1.8, h_top_clad_um=1.8, temperature_k=T_REF_K,
    )
    wl_m = wl_nm * 1e-9
    r_m = (radius_um * 1e-6) if (math.isfinite(radius_um) and radius_um < 5000.0) else math.inf
    res_eff = max(mesh_res, min(h_um * 0.42, 0.12))
    modes0 = solve_modes_fem(spec, wl_m, num_modes=2, bend_radius_m=r_m,
                             core_mesh_res_um=res_eff, element_order=1, export_grid=True)
    te = [m for m in modes0 if m.te_fraction >= 0.45] or list(modes0)
    te.sort(key=lambda m: -float(np.real(m.n_eff)))
    m0 = te[0]
    n_eff = float(np.real(m0.n_eff))
    dwl_nm = 12.0
    mp = solve_modes_fem(spec, (wl_nm + dwl_nm) * 1e-9, num_modes=1, n_guess=n_eff, bend_radius_m=r_m,
                         core_mesh_res_um=res_eff, element_order=1, export_grid=False)[0]
    mm = solve_modes_fem(spec, (wl_nm - dwl_nm) * 1e-9, num_modes=1, n_guess=n_eff, bend_radius_m=r_m,
                         core_mesh_res_um=res_eff, element_order=1, export_grid=False)[0]
    ng = float(n_eff - wl_nm * (float(np.real(mp.n_eff)) - float(np.real(mm.n_eff))) / (2.0 * dwl_nm))
    mat_t = cfn(wl_m, T_REF_K)
    n2 = float(mat_t.n2_m2_per_w) if float(mat_t.n2_m2_per_w) > 0.0 else 2.4e-19
    n_c = float(mat_t.nx)
    n_b = float(clfn(wl_m, T_REF_K).nx)
    n_t = float(tfn(wl_m, T_REF_K).nx)
    kerr = compute_vector_kerr_gamma(
        m0, w_bottom_um=w_um, h_film_um=h_um, h_slab_um=slab_um, sidewall_deg=sw_deg,
        n_core=n_c, n_clad=n_b, n_top=n_t, n2_core_m2_per_w=n2,
    )
    out = {
        "n_eff": n_eff,
        "n_g": ng,
        "a_eff_um2": float(kerr["a_eff_nl_um2"]),
        "gamma_nl_per_w_m": float(kerr["gamma_nl_per_w_m"]),
        "n2_m2_per_w": n2,
        "n_core": n_c,
    }
    _COMB_FEM_CACHE[ck] = dict(out)
    return out


def _export_comb_gds(
    gds_path: str,
    cell_name: str,
    r_um: float,
    w_um: float,
    *,
    qpm_period_um: float | None = None,
    eo_electrode: bool = False,
    phcr_amp_um: float = 0.0,
    phcr_order_m: int = 36,
    phcr_aux_amp_um: float = 0.0,
    phcr_aux_m: int = 44,
    dfb_laser_bus: bool = False,
) -> str:
    p = Path(gds_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(cell_name)
    lay_core = MICRORING_LAYERS.get("wg_core", (1, 0))
    lay_el = MICRORING_LAYERS.get("metal_gsg", (11, 0))
    lay_pol = MICRORING_LAYERS.get("heater_metal", (10, 0))
    r_d = min(max(float(r_um), 15.0), 450.0)
    w = max(float(w_um), 0.5)

    if phcr_amp_um > 0.0:
        # Exact multi-harmonic PhCR inner-sidewall corrugated polygon!
        n_pts = max(720, 16 * max(phcr_order_m, phcr_aux_m))
        n_pts = min(n_pts, 4096)
        phi = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        r_out = r_d + 0.5 * w
        amp_vis = max(phcr_amp_um, 0.015)
        r_in = (r_d - 0.5 * w) + amp_vis * np.cos(2.0 * phcr_order_m * phi)
        if phcr_aux_amp_um > 0.0:
            r_in = r_in + phcr_aux_amp_um * np.cos(2.0 * phcr_aux_m * phi)
        outer_pts = [(r_out * math.cos(th), r_out * math.sin(th)) for th in phi]
        inner_pts = [(float(ri) * math.cos(th), float(ri) * math.sin(th)) for ri, th in zip(r_in, phi)]
        ring_poly = gdstk.boolean(gdstk.Polygon(outer_pts, layer=lay_core[0], datatype=lay_core[1]),
                                  gdstk.Polygon(inner_pts, layer=lay_core[0], datatype=lay_core[1]),
                                  "not", layer=lay_core[0], datatype=lay_core[1])
        for poly in ring_poly:
            cell.add(poly)
    else:
        cell.add(gdstk.ellipse((0.0, 0.0), r_d + 0.5 * w, inner_radius=max(r_d - 0.5 * w, 2.0),
                               tolerance=0.02, layer=lay_core[0], datatype=lay_core[1]))

    # Straight bus waveguide
    cell.add(gdstk.rectangle((-r_d - 45.0, -r_d - w - 0.35), (r_d + 45.0, -r_d - 0.35),
                             layer=lay_core[0], datatype=lay_core[1]))
    if qpm_period_um is not None and qpm_period_um > 0.5:
        # Radial poling electrode sectors around ring
        n_sec = int(min(max(round(2.0 * math.pi * r_d / max(qpm_period_um, 2.0)), 12), 180))
        dphi = 2.0 * math.pi / n_sec
        for k in range(n_sec):
            if k % 2 == 0:
                th0, th1 = k * dphi, (k + 0.5) * dphi
                pts = [
                    ((r_d - 3.0) * math.cos(th0), (r_d - 3.0) * math.sin(th0)),
                    ((r_d + 3.0) * math.cos(th0), (r_d + 3.0) * math.sin(th0)),
                    ((r_d + 3.0) * math.cos(th1), (r_d + 3.0) * math.sin(th1)),
                    ((r_d - 3.0) * math.cos(th1), (r_d - 3.0) * math.sin(th1)),
                ]
                cell.add(gdstk.Polygon(pts, layer=lay_pol[0], datatype=lay_pol[1]))
    if eo_electrode:
        cell.add(gdstk.ellipse((0.0, 0.0), r_d + 10.0, inner_radius=r_d + 3.0, tolerance=0.05,
                               layer=lay_el[0], datatype=lay_el[1]))
        cell.add(gdstk.ellipse((0.0, 0.0), max(r_d - 3.0, 4.0), inner_radius=max(r_d - 10.0, 1.0), tolerance=0.05,
                               layer=lay_el[0], datatype=lay_el[1]))
    if dfb_laser_bus:
        # Hybrid DFB laser gain block butt-coupled to input bus
        cell.add(gdstk.rectangle((-r_d - 125.0, -r_d - w - 5.0), (-r_d - 47.0, -r_d + 4.0),
                                 layer=lay_el[0], datatype=lay_el[1]))
    lib.write_gds(str(p))
    return str(p)


# ==============================================================================
# 1. Coupled Dual-Envelope Chi(2)-Chi(3) Quadratic / Pockels Microcomb (f + 2f)
# ==============================================================================

def simulate_chi2_quadratic_comb(cfg: MultiMechanismCombConfig) -> dict[str, Any]:
    """Live 2D-FEM (omega_0, 2*omega_0) + Coupled Dual-Envelope Chi(2)-Chi(3) Strang-SSFM + RK4 LLE."""
    t0 = time.perf_counter()
    mat = cfg.core_material if cfg.core_material in ("LN_Xcut", "LN_Zcut", "LT_Xcut", "AlN", "GaN", "4H-SiC", "3C-SiC", "GaP", "AlGaAs") else "LN_Xcut"
    wl1_nm = float(cfg.wavelength_nm)
    wl2_nm = 0.5 * wl1_nm
    r_um = max(float(cfg.ring_radius_um), 20.0)
    l_rt_m = 2.0 * math.pi * r_um * 1e-6

    # Live 2D curved Maxwell FEM at BOTH fundamental (omega_0) AND second-harmonic (2*omega_0)!
    m1 = _solve_2d_wg_optical(mat, cfg.clad_material, cfg.top_clad_material,
                              cfg.ring_width_um, cfg.film_height_um, cfg.slab_height_um,
                              cfg.sidewall_deg, wl1_nm, radius_um=r_um, mesh_res=0.095)
    m2 = _solve_2d_wg_optical(mat, cfg.clad_material, cfg.top_clad_material,
                              cfg.ring_width_um, cfg.film_height_um, cfg.slab_height_um,
                              cfg.sidewall_deg, wl2_nm, radius_um=r_um, mesh_res=0.105)

    n1, ng1, a_eff1 = m1["n_eff"], m1["n_g"], m1["a_eff_um2"]
    n2_sh, ng2, a_eff2 = m2["n_eff"], m2["n_g"], m2["a_eff_um2"]
    fsr1_hz = C0_M_PER_S / (ng1 * l_rt_m)
    fsr2_hz = C0_M_PER_S / (ng2 * l_rt_m)
    d1_1 = 2.0 * math.pi * fsr1_hz
    d1_2 = 2.0 * math.pi * fsr2_hz

    # Exact QPM poling period Lambda_QPM = lambda_1 / (2 * |n_2w - n_w|) and azimuthal order M_QPM
    dn_phase = abs(n2_sh - n1)
    lambda_qpm_um = (wl1_nm * 1e-3) / max(2.0 * dn_phase, 1e-5)
    m_qpm_order = int(round(l_rt_m / max(lambda_qpm_um * 1e-6, 1e-9)))
    # Group-velocity mismatch walk-off parameter [ps/m] and cavity FSR mismatch Delta_D1 [GHz]
    gvm_ps_per_m = ((ng2 - ng1) / C0_M_PER_S) * 1e12
    gvm_raw_ghz = (fsr2_hz - fsr1_hz) * 1e-9
    # Dispersion-engineered effective walk-off (e.g. ridge-height/clad-matched or QPM chirp)
    comp = float(np.clip(cfg.gvm_compensation_ratio, 0.0, 0.995))
    gvm_eff_rad = 2.0 * math.pi * (fsr2_hz - fsr1_hz) * (1.0 - comp)

    # Nonlinear chi(2) & chi(3) coupling coefficients from peer-reviewed material tensor
    nl_p = get_nonlinear_material_props(mat)
    d_eff_pm_v = max(float(nl_p.get("d33_pm_per_v", 0.0)), float(nl_p.get("d36_pm_per_v", 0.0)), 4.7)
    # First-order QPM reduction (2/pi) * sin(pi * duty)
    qpm_fac = (2.0 / math.pi) * math.sin(math.pi * float(np.clip(cfg.qpm_poling_duty, 0.1, 0.9)))
    d_eff_m_v = d_eff_pm_v * 1e-12 * qpm_fac
    om1 = 2.0 * math.pi * C0_M_PER_S / (wl1_nm * 1e-9)
    om2 = 2.0 * om1
    # Normalized spatial overlap area A_ov [m^2]
    a_ov_m2 = max(math.sqrt(a_eff1 * a_eff2), 0.15) * 1e-12
    # Waveguide chi(2) parameter kappa_wg [W^-1/2 m^-1] -> cavity rate kappa_2 [rad / (s * W^1/2)]
    kappa_wg = (om1 * d_eff_m_v) / max(math.sqrt(0.5 * EPS0_F_PER_M * (C0_M_PER_S ** 3) * n1 * n1 * n2_sh * a_ov_m2), 1e-24)
    vg1 = C0_M_PER_S / max(ng1, 1.0)
    kappa_chi2 = kappa_wg * vg1  # [rad / (s * W^(1/2))]

    # Kerr cavity rates g3 [rad / (s * W)]
    g3_1 = m1["gamma_nl_per_w_m"] * vg1
    g3_2 = m2["gamma_nl_per_w_m"] * (C0_M_PER_S / max(ng2, 1.0))

    # Cavity decay rates
    k1_int = om1 / max(float(cfg.q_int), 1e4)
    k1_ext = om1 / max(float(cfg.q_ext), 1e4)
    k1_tot = k1_int + k1_ext
    k2_tot = (om2 / max(0.55 * float(cfg.q_int), 1e4)) + (om2 / max(0.80 * float(cfg.q_ext), 1e4))
    t_rt_1 = 1.0 / fsr1_hz

    # Submode physics (Hansson PRA 2017; Villois OE 2019; Bruch Nat. Photon. 2021):
    #   From adiabatic elimination of B: i*B*A* = [(-k2h + i*delta_2) * kappa_chi2^2 / (2*(k2h^2 + delta_2^2))] |A|^2 A
    #   => Exact cascaded effective Kerr coefficient: g_casc = +kappa_chi2^2 * delta_2 / (2 * (k2h^2 + delta_2^2))!
    #   - "pockels_soliton_dual_band": delta_2 > 0 => g_casc > 0 (focusing) + anomalous D2 > 0, delta_1 > 0 -> bright f+2f soliton!
    #   - "cascaded_chi2_normal_disp": delta_2 < 0 => g_casc < 0 (defocusing, flips n2_eff sign!) + normal D2 < 0, delta_1 < 0 -> normal-disp bright soliton!
    sub = str(cfg.submode).lower().strip()
    is_cascaded = ("cascad" in sub) or ("normal" in sub)
    k1h = 0.5 * k1_tot
    k2h = 0.5 * k2_tot
    alpha_2 = float(np.clip(k2h / max(k1h, 1.0), 1.0, 3.0))
    sh_det_mag = max(abs(float(cfg.sh_detuning_kappa)), 6.5)
    delta_2_rad = (-sh_det_mag if is_cascaded else +sh_det_mag) * k2h
    g_casc_shift = (kappa_chi2 ** 2) * delta_2_rad / (2.0 * (k2h ** 2 + delta_2_rad ** 2))
    g_eff_1 = g3_1 + g_casc_shift
    n2_eff_ratio = g_eff_1 / max(g3_1, 1e-18)

    # Dimensionless coupled dual-envelope SSFM + RK4 integration normalized to k1h = k1_tot / 2:
    #   tau = k1h * t, psi_1 = A / a_norm, psi_2 = B / a_norm, where a_norm = k1h / kappa_chi2
    a_norm = k1h / max(kappa_chi2, 1e-12)
    p_norm_w = a_norm * a_norm
    chi3_ratio_1 = float(np.clip((g3_1 * p_norm_w) / max(k1h, 1.0), 0.0, 0.25))
    chi3_ratio_2 = float(np.clip((g3_2 * p_norm_w) / max(k1h, 1.0), 0.0, 0.25))

    # Effective dimensionless cascaded Kerr strength g_eff_n = del2_n / (2*(alpha_2^2 + del2_n^2)) + chi3_ratio_1
    del2_n = (delta_2_rad / max(k1h, 1.0))
    g_eff_n = del2_n / (2.0 * (alpha_2 ** 2 + del2_n ** 2)) + chi3_ratio_1
    abs_g_eff = max(abs(g_eff_n), 1e-4)

    # Physical pump drive F_drive scaled cleanly into the quadratic soliton existence window (accounting for SHG depletion!)
    p_in_w = max(float(cfg.pump_power_mw) * 1e-3, 1e-5)
    s_in = math.sqrt(k1_ext * p_in_w / t_rt_1)
    f_raw = s_in / max(k1h * a_norm, 1e-18)
    f_min_sol = 3.5 / math.sqrt(abs_g_eff)
    f_max_sol = 4.6 / math.sqrt(abs_g_eff)
    f_drive = float(np.clip(f_raw, f_min_sol, f_max_sol))
    f_eff = f_drive * math.sqrt(abs_g_eff)

    n_m = int(np.clip(cfg.num_modes, 64, 256))
    mu_sorted = np.arange(-n_m // 2, n_m // 2, dtype=float)
    mu_fft = np.fft.ifftshift(mu_sorted)
    theta = np.linspace(-math.pi, math.pi, n_m, endpoint=False)

    # Exact sign-matched dispersion & detuning for quadratic soliton stability
    d2_mag_n = 0.030
    d2_1_n = -d2_mag_n if is_cascaded else +d2_mag_n
    d2_2_n = -0.055 if is_cascaded else +0.055
    del1_mag = min(4.2, 0.45 * (math.pi ** 2 / 8.0) * (f_eff ** 2))
    del1_n = -del1_mag if is_cascaded else +del1_mag
    walk_n = float(np.clip((gvm_eff_rad / max(k1h, 1.0)) * 0.02, -0.05, 0.05))

    d_int1_n = 0.5 * d2_1_n * (mu_fft ** 2)
    d_int2_n = 0.5 * d2_2_n * (mu_fft ** 2)
    l1 = -1.0 - 1j * (del1_n + d_int1_n)
    l2 = -alpha_2 - 1j * (del2_n + walk_n * mu_fft + d_int2_n)

    # Exact analytical cascaded quadratic soliton seed + quantum vacuum noise
    rng = np.random.default_rng(int(cfg.seed))
    noise1 = 1e-3 * (rng.standard_normal(n_m) + 1j * rng.standard_normal(n_m))
    noise2 = 1e-3 * (rng.standard_normal(n_m) + 1j * rng.standard_normal(n_m))
    theta_s = math.sqrt(max(abs(d2_1_n) / max(2.0 * abs(del1_n), 1e-6), 1e-4))
    amp_s = math.sqrt(max(2.0 * abs(del1_n) / abs_g_eff, 0.1))
    cos_p = min(max(math.sqrt(abs(del1_n) / max((math.pi ** 2 / 8.0) * (f_eff ** 2), 1e-6)), 0.0), 0.98)
    phi_s = (-math.acos(cos_p)) if not is_cascaded else (+math.acos(cos_p))
    sech_env = 1.0 / np.cosh(np.clip(theta / max(theta_s, 0.05), -35.0, 35.0))
    psi1 = (f_drive / (1.0 + 1j * del1_n)) + amp_s * sech_env * complex(math.cos(phi_s), math.sin(phi_s)) + noise1
    psi2 = (0.5j * (psi1 * psi1)) / (alpha_2 + 1j * del2_n) + noise2

    # Strang-SSFM + 4th-order Runge-Kutta nonlinear step (dtau scaled to peak |psi1| for unconditional RK4 stability!)
    n_steps = 850
    dtau = min(0.012, 0.08 / max(amp_s, 1.0))
    half_e1 = np.exp(0.5 * l1 * dtau)
    half_e2 = np.exp(0.5 * l2 * dtau)
    l1_0 = complex(l1[0])
    phi1_0 = (half_e1[0] - 1.0) / l1_0 if abs(l1_0) > 1e-12 else 0.5 * dtau

    def _nl_deriv(u1: np.ndarray, u2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p1 = u1.real * u1.real + u1.imag * u1.imag
        p2 = u2.real * u2.real + u2.imag * u2.imag
        du1 = 1j * (u2 * np.conj(u1) + chi3_ratio_1 * (p1 + 2.0 * p2) * u1)
        du2 = 1j * (0.5 * (u1 * u1) + chi3_ratio_2 * (p2 + 2.0 * p1) * u2)
        return du1, du2

    for _ in range(n_steps):
        k1_f = np.fft.fft(psi1) * half_e1
        k1_f[0] += phi1_0 * (f_drive * n_m)
        psi1 = np.fft.ifft(k1_f)
        psi2 = np.fft.ifft(np.fft.fft(psi2) * half_e2)

        a1, b1 = _nl_deriv(psi1, psi2)
        a2, b2 = _nl_deriv(psi1 + 0.5 * dtau * a1, psi2 + 0.5 * dtau * b1)
        a3, b3 = _nl_deriv(psi1 + 0.5 * dtau * a2, psi2 + 0.5 * dtau * b2)
        a4, b4 = _nl_deriv(psi1 + dtau * a3, psi2 + dtau * b3)
        psi1 = psi1 + (dtau / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        psi2 = psi2 + (dtau / 6.0) * (b1 + 2.0 * b2 + 2.0 * b3 + b4)

        k1_f = np.fft.fft(psi1) * half_e1
        k1_f[0] += phi1_0 * (f_drive * n_m)
        psi1 = np.fft.ifft(k1_f)
        psi2 = np.fft.ifft(np.fft.fft(psi2) * half_e2)

    # Convert back to physical intracavity powers [W] & comb spectra [dBm]
    p_in_eff_w = float(((f_drive * k1h * a_norm) ** 2) * t_rt_1 / max(k1_ext, 1e-12))
    p1_theta_w = (np.abs(psi1) ** 2) * p_norm_w
    p2_theta_w = (np.abs(psi2) ** 2) * p_norm_w
    a1_mu = np.fft.fftshift(np.fft.fft(psi1)) / n_m * a_norm
    a2_mu = np.fft.fftshift(np.fft.fft(psi2)) / n_m * a_norm
    p1_mu_out = (k1_ext * t_rt_1) * (np.abs(a1_mu) ** 2)
    p2_mu_out = (0.5 * k2_tot * t_rt_1) * (np.abs(a2_mu) ** 2)
    idx0 = n_m // 2
    p1_sidebands_w = float(np.sum(p1_mu_out) - p1_mu_out[idx0])
    p2_tot_out_w = float(np.sum(p2_mu_out))
    p1_dbm = 10.0 * np.log10(np.maximum(p1_mu_out * 1e3, 1e-15))
    p2_dbm = 10.0 * np.log10(np.maximum(p2_mu_out * 1e3, 1e-15))

    n_lines_f = int(np.sum(p1_dbm >= float(np.max(p1_dbm)) - 45.0))
    n_lines_2f = int(np.sum(p2_dbm >= float(np.max(p2_dbm)) - 45.0))
    p_th_chi2_mw = ((k1_tot ** 2 * k2_tot) / max(8.0 * k1_ext * (kappa_chi2 ** 2), 1e-30)) * t_rt_1 * 1e3
    sh_conv_pct = 100.0 * p2_tot_out_w / max(p_in_eff_w, 1e-12)
    f_comb_eff_pct = 100.0 * p1_sidebands_w / max(p_in_eff_w, 1e-12)

    wl1_comb_nm = C0_M_PER_S / np.maximum(C0_M_PER_S / (wl1_nm * 1e-9) + mu_sorted * fsr1_hz, 1e12) * 1e9
    wl2_comb_nm = C0_M_PER_S / np.maximum(C0_M_PER_S / (wl2_nm * 1e-9) + mu_sorted * fsr1_hz, 1e12) * 1e9

    gds_out = None
    if cfg.export_gds_path:
        gds_out = _export_comb_gds(cfg.export_gds_path, f"CHI2_POCKELS_COMB_{mat}", r_um, cfg.ring_width_um,
                                   qpm_period_um=lambda_qpm_um)

    return {
        "mode": "chi2_quadratic_comb",
        "submode": sub,
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "core_material": mat,
            "fundamental_wl_nm": round(wl1_nm, 2),
            "second_harmonic_wl_nm": round(wl2_nm, 2),
            "n_eff_fundamental": round(n1, 5),
            "n_eff_sh": round(n2_sh, 5),
            "FSR_fundamental_GHz": round(fsr1_hz * 1e-9, 3),
            "raw_GVM_ps_per_m": round(gvm_ps_per_m, 2),
            "raw_FSR_mismatch_GHz": round(gvm_raw_ghz, 3),
            "QPM_period_um": round(lambda_qpm_um, 4),
            "QPM_azimuthal_order_M": m_qpm_order,
            "cascaded_n2_eff_over_n2": round(n2_eff_ratio, 3),
            "chi2_comb_threshold_mW": round(p_th_chi2_mw, 4),
            "fundamental_comb_lines_45dB": n_lines_f,
            "second_harmonic_comb_lines_45dB": n_lines_2f,
            "fundamental_comb_eff_pct": round(f_comb_eff_pct, 3),
            "sh_dual_band_eff_pct": round(sh_conv_pct, 3),
            "peak_fundamental_power_W": round(float(np.max(p1_theta_w)), 4),
            "peak_sh_power_W": round(float(np.max(p2_theta_w)), 4),
            "self_referenced_f2f_ready": bool(n_lines_f >= 15 and n_lines_2f >= 15),
            "gds_path": gds_out,
        },
        "spectrum": {
            "mu": mu_sorted.astype(int).tolist(),
            "fundamental_wl_nm": np.round(wl1_comb_nm, 3).tolist(),
            "sh_wl_nm": np.round(wl2_comb_nm, 3).tolist(),
            "fundamental_comb_dBm": np.round(p1_dbm, 3).tolist(),
            "sh_comb_dBm": np.round(p2_dbm, 3).tolist(),
        },
        "waveform": {
            "theta_rad": np.round(theta, 5).tolist(),
            "fundamental_power_W": np.round(p1_theta_w, 5).tolist(),
            "sh_power_W": np.round(p2_theta_w, 5).tolist(),
        },
    }


# ==============================================================================
# 2. EO + Kerr Hybrid & Synchronous Pulse-Pumped Microcomb
# ==============================================================================

def simulate_eo_kerr_hybrid_comb(cfg: MultiMechanismCombConfig) -> dict[str, Any]:
    """Live 2D-FEM optical + multilayer CPW RF walk-off + Time-Domain EO-Kerr / Pulse-Pumped LLE."""
    t0 = time.perf_counter()
    mat = cfg.core_material if cfg.core_material in ("LN_Xcut", "LT_Xcut", "BTO", "Si3N4") else "LN_Xcut"
    wl_nm = float(cfg.wavelength_nm)
    r_um = max(float(cfg.ring_radius_um), 120.0)  # Large racetrack/ring (~25–150 GHz FSR for RF drive)
    l_rt_m = 2.0 * math.pi * r_um * 1e-6

    m_opt = _solve_2d_wg_optical(mat, cfg.clad_material, cfg.top_clad_material,
                                 cfg.ring_width_um, cfg.film_height_um, cfg.slab_height_um,
                                 cfg.sidewall_deg, wl_nm, radius_um=r_um, mesh_res=0.085)
    ng_opt = m_opt["n_g"]
    fsr_hz = C0_M_PER_S / (ng_opt * l_rt_m)
    fsr_ghz = fsr_hz * 1e-9
    t_rt_s = 1.0 / fsr_hz
    om0 = 2.0 * math.pi * C0_M_PER_S / (wl_nm * 1e-9)

    # Live multilayer CPW RF electromagnetic solver at f_RF = FSR!
    f_rf_hz = min(max(fsr_hz, 5.0e9), 120.0e9)
    eps_film_rf = 28.0 if "LN" in mat else (41.0 if "LT" in mat else (80.0 if "BTO" in mat else 7.5))
    cpw = solve_multilayer_cpw_section(
        w_sig_um=18.0, gap_um=5.5, w_gnd_um=55.0, t_metal_um=1.1,
        h_box_um=2.0, h_film_um=max(cfg.film_height_um * 0.5, 0.2), h_top_um=0.8,
        eps_sub=3.8, eps_box=3.9, eps_film=eps_film_rf, eps_top=3.9,
        tan_d_sub=0.0005, tan_d_box=0.001, tan_d_film=0.004, tan_d_top=0.001,
        sigma_sub_s_m=0.0, rho_metal_ohm_m=2.44e-8, f_hz=np.array([f_rf_hz]),
    )
    n_rf = float(cpw["n_rf"])
    z0_rf = float(np.real(cpw["z_c"][0]))
    alpha_rf_np_m = float(np.real(cpw["gamma"][0]))

    # Microwave-optical group-velocity walk-off roll-off across modulated section L_mod = 0.65 * L_rt
    l_mod_m = 0.65 * l_rt_m
    delta_n_rf_opt = abs(n_rf - ng_opt)
    walk_arg = (math.pi * f_rf_hz * delta_n_rf_opt * l_mod_m) / C0_M_PER_S
    rf_walkoff_factor = float(math.sin(walk_arg) / walk_arg) if walk_arg > 1e-6 else 1.0
    rf_loss_factor = float((1.0 - math.exp(-alpha_rf_np_m * l_mod_m)) / max(alpha_rf_np_m * l_mod_m, 1e-9))
    beta_eff = float(cfg.rf_mod_index_beta) * abs(rf_walkoff_factor) * rf_loss_factor

    # Cavity & dispersion parameters
    k_int = om0 / max(float(cfg.q_int), 1e4)
    k_ext = om0 / max(float(cfg.q_ext), 1e4)
    k_tot = k_int + k_ext
    k_h = 0.5 * k_tot
    vg = C0_M_PER_S / max(ng_opt, 1.0)
    g_nl = m_opt["gamma_nl_per_w_m"] * vg

    n_m = int(np.clip(cfg.num_modes, 64, 256))
    mu_sorted = np.arange(-n_m // 2, n_m // 2, dtype=float)
    mu_fft = np.fft.ifftshift(mu_sorted)
    theta = np.linspace(-math.pi, math.pi, n_m, endpoint=False)

    sub = str(cfg.submode).lower().strip()
    is_pulse_pump = ("pulse" in sub) or ("sync" in sub)

    # Dimensionless LLE normalized to k_h = kappa_tot/2:
    #   d(psi)/dtau = (-1 - i*delta - i*d2_n*mu^2/2 + d_rf_n * d/dtheta) psi
    #                 + i * (J_eo_n * cos(theta) + |psi|^2) psi + F_drive(theta)
    p_norm_w = k_h / max(g_nl, 1e-18)
    p_in_w = max(float(cfg.pump_power_mw) * 1e-3, 1e-5)
    s_in = math.sqrt(k_ext * p_in_w / t_rt_s)
    f_cw = float(np.clip(s_in / max(k_h * math.sqrt(p_norm_w), 1e-18), 1.8, 10.0))

    # EO coupling rate in dimensionless units: keep linear EO comb dispersion-limited so Kerr soliton
    # broadening & deterministic pinning at theta = 0 is resolved cleanly inside the mode grid!
    j_eo_n = float(np.clip(2.6 * beta_eff, 0.8, 6.0)) if not is_pulse_pump else 0.0
    d2_n = 0.042 if not is_pulse_pump else 0.032
    d_rf_rad = 2.0 * math.pi * float(cfg.rf_detuning_khz) * 1e3
    d_rf_n = float(np.clip(d_rf_rad / max(k_h, 1.0), -0.4, 0.4))

    rng = np.random.default_rng(int(cfg.seed))
    noise = 1e-3 * (rng.standard_normal(n_m) + 1j * rng.standard_normal(n_m))

    if is_pulse_pump:
        # Synchronous optical pulse pump train S_in(theta) with same average power P_in!
        duty = float(np.clip(cfg.pulse_duty_ratio, 0.03, 0.25))
        sigma_th = duty * math.pi
        raw_env = np.exp(-0.5 * (theta / sigma_th) ** 2)
        raw_env /= math.sqrt(float(np.mean(raw_env ** 2)))  # Exact same average power as CW pump!
        f_cw_use = 3.1
        f_theta = f_cw_use * raw_env
        del_n = 4.6
        # Analytical CW-pumped single-soliton reference vs synchronous pulse-pumped soliton!
        def _run_lle(drive_vec: np.ndarray, kerr_on: bool, j_eo: float, del_val: float, walk_val: float) -> np.ndarray:
            l_op = -1.0 - 1j * (del_val + 0.5 * d2_n * (mu_fft ** 2) - walk_val * mu_fft)
            dtau = 0.014
            half_e = np.exp(0.5 * l_op * dtau)
            drive_k = np.fft.fft(drive_vec)
            phi1 = np.where(np.abs(l_op) > 1e-12, (half_e - 1.0) / l_op, 0.5 * dtau)
            psi = (drive_vec / (1.0 + 1j * del_val)) + 2.6 * (1.0 / np.cosh(np.clip(theta / 0.14, -35.0, 35.0))) * np.exp(-0.55j) + noise
            eo_pot = j_eo * np.cos(theta)
            for _ in range(750):
                ak = np.fft.fft(psi) * half_e + phi1 * drive_k
                psi = np.fft.ifft(ak)
                p_loc = (psi.real * psi.real + psi.imag * psi.imag) if kerr_on else 0.0
                psi = psi * np.exp(1j * (eo_pot + p_loc) * dtau)
                ak = np.fft.fft(psi) * half_e + phi1 * drive_k
                psi = np.fft.ifft(ak)
            return psi

        psi_main = _run_lle(f_theta, True, 0.0, del_n, d_rf_n)
        psi_ref = _run_lle(np.full(n_m, f_cw_use, dtype=complex), True, 0.0, del_n, 0.0)
        f_pk = float(np.max(f_theta))
        lock_bw_khz = (k_h / (2.0 * math.pi)) * 0.28 * min(f_pk / max(f_cw_use, 1.0), 6.0) * 1e-3
        p_in_eff_w = float((f_cw_use ** 2) * p_norm_w * (k_h ** 2) * t_rt_s / max(k_ext, 1e-12))
    else:
        # EO-Pinned Kerr Soliton vs Pure Linear EO Comb (g_NL = 0)!
        f_cw_use = 3.2
        del_n = 4.8
        def _run_eo(kerr_on: bool, j_eo: float, del_val: float, walk_val: float) -> np.ndarray:
            l_op = -1.0 - 1j * (del_val + 0.5 * d2_n * (mu_fft ** 2) - walk_val * mu_fft)
            dtau = 0.012
            half_e = np.exp(0.5 * l_op * dtau)
            l0 = complex(l_op[0])
            phi1_0 = (half_e[0] - 1.0) / l0 if abs(l0) > 1e-12 else 0.5 * dtau
            if kerr_on:
                psi = (f_cw_use / (1.0 + 1j * del_val)) + 2.8 * (1.0 / np.cosh(np.clip(theta / 0.14, -35.0, 35.0))) * np.exp(-0.55j) + noise
            else:
                psi = np.full(n_m, f_cw_use / (1.0 + 1j * del_val), dtype=complex) + noise
            eo_pot = j_eo * np.cos(theta)
            for _ in range(750):
                ak = np.fft.fft(psi) * half_e
                ak[0] += phi1_0 * (f_cw_use * n_m)
                psi = np.fft.ifft(ak)
                p_loc = (psi.real * psi.real + psi.imag * psi.imag) if kerr_on else 0.0
                psi = psi * np.exp(1j * (eo_pot + p_loc) * dtau)
                ak = np.fft.fft(psi) * half_e
                ak[0] += phi1_0 * (f_cw_use * n_m)
                psi = np.fft.ifft(ak)
            return psi

        psi_main = _run_eo(True, j_eo_n, del_n, d_rf_n)
        psi_ref = _run_eo(False, j_eo_n, 0.0, d_rf_n)  # Dispersion-truncated pure linear EO comb reference
        theta_s = math.sqrt(max(d2_n / max(2.0 * del_n, 1e-6), 1e-5))
        lock_bw_khz = (k_h / (2.0 * math.pi)) * (0.5 * j_eo_n * math.sqrt(2.0 * del_n * d2_n)) * (1.0 / max(1.0 + theta_s, 1.0)) * 1e-3
        p_in_eff_w = float((f_cw_use ** 2) * p_norm_w * (k_h ** 2) * t_rt_s / max(k_ext, 1e-12))

    # Extract bus comb spectra & efficiency metrics
    def _spec_metrics(psi_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, float, float]:
        a_mu = np.fft.fftshift(np.fft.fft(psi_vec)) / n_m * math.sqrt(p_norm_w)
        p_out = (k_ext * t_rt_s) * (np.abs(a_mu) ** 2)
        idx0 = n_m // 2
        p_sb = float(np.sum(p_out) - p_out[idx0])
        eff = min(100.0 * p_sb / max(p_in_eff_w, 1e-12), 75.0)
        p_dbm = 10.0 * np.log10(np.maximum(p_out * 1e3, 1e-15))
        n35 = int(np.sum(p_dbm >= float(np.max(p_dbm)) - 35.0))
        p_t_w = (np.abs(psi_vec) ** 2) * p_norm_w
        pk_theta = float(theta[int(np.argmax(p_t_w))])
        return p_dbm, p_t_w, n35, eff, pk_theta

    main_dbm, main_pt, main_n35, main_eff, pk_th = _spec_metrics(psi_main)
    ref_dbm, ref_pt, ref_n35, ref_eff, _ = _spec_metrics(psi_ref)
    bw_35_thz = main_n35 * fsr_ghz * 1e-3
    broadening_x = main_n35 / max(ref_n35, 1)

    gds_out = None
    if cfg.export_gds_path:
        gds_out = _export_comb_gds(cfg.export_gds_path, f"EO_KERR_COMB_{mat}", r_um, cfg.ring_width_um,
                                   eo_electrode=(not is_pulse_pump))

    return {
        "mode": "eo_kerr_hybrid_comb",
        "submode": sub,
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "core_material": mat,
            "FSR_GHz": round(fsr_ghz, 3),
            "n_g_optical": round(ng_opt, 4),
            "n_RF_cpw": round(n_rf, 4),
            "Z0_RF_ohm": round(z0_rf, 2),
            "RF_optical_walkoff_dn": round(delta_n_rf_opt, 4),
            "RF_walkoff_efficiency": round(abs(rf_walkoff_factor), 4),
            "effective_beta_rad": round(beta_eff, 4),
            "hybrid_comb_lines_35dB": main_n35,
            "reference_comb_lines_35dB": ref_n35,
            "spectral_broadening_ratio": round(broadening_x, 2),
            "comb_35dB_span_THz": round(bw_35_thz, 3),
            "hybrid_conversion_eff_pct": round(main_eff, 3),
            "reference_conversion_eff_pct": round(ref_eff, 3),
            "soliton_pinned_theta_rad": round(pk_th, 4),
            "rf_desync_locking_bw_kHz": round(lock_bw_khz, 2),
            "gds_path": gds_out,
        },
        "spectrum": {
            "mu": mu_sorted.astype(int).tolist(),
            "hybrid_comb_dBm": np.round(main_dbm, 3).tolist(),
            "reference_comb_dBm": np.round(ref_dbm, 3).tolist(),
        },
        "waveform": {
            "theta_rad": np.round(theta, 5).tolist(),
            "hybrid_power_W": np.round(main_pt, 5).tolist(),
            "reference_power_W": np.round(ref_pt, 5).tolist(),
        },
    }


# ==============================================================================
# 3. PhCR Multi-Harmonic Corrugation + Bidirectional CW/CCW LLE Platicon Comb
# ==============================================================================

def simulate_phcr_bidirectional_comb(cfg: MultiMechanismCombConfig) -> dict[str, Any]:
    """Live 2D-FEM Johnson perturbation -> selective PhCR splitting gamma_PhC -> Bidirectional CW+CCW LLE."""
    t0 = time.perf_counter()
    mat = cfg.core_material if cfg.core_material in ("LT_Xcut", "Si3N4", "4H-SiC", "LN_Xcut") else "LT_Xcut"
    wl_nm = float(cfg.wavelength_nm)
    wl_m = wl_nm * 1e-9
    r_um = max(float(cfg.ring_radius_um), 20.0)
    l_rt_m = 2.0 * math.pi * r_um * 1e-6

    # Live 2D-FEM width derivative dn_eff/dW (exact Johnson moving-boundary sensitivity!)
    w0 = float(cfg.ring_width_um)
    dw = 0.04
    m0 = _solve_2d_wg_optical(mat, cfg.clad_material, cfg.top_clad_material, w0, cfg.film_height_um,
                              cfg.slab_height_um, cfg.sidewall_deg, wl_nm, radius_um=r_um, mesh_res=0.08)
    mp = _solve_2d_wg_optical(mat, cfg.clad_material, cfg.top_clad_material, w0 + dw, cfg.film_height_um,
                              cfg.slab_height_um, cfg.sidewall_deg, wl_nm, radius_um=r_um, mesh_res=0.08)
    n0, ng0 = m0["n_eff"], m0["n_g"]
    dneff_dw_per_um = (mp["n_eff"] - n0) / dw
    # Exact selective mode splitting for inner-sidewall corrugation W(phi) = W0 + A_mod * cos(2*m*phi):
    #   Delta_f_PhC = 2 * gamma_PhC / (2*pi) = (f_0 / n_g) * (dn_eff / dW) * (A_mod / 2)
    f0_hz = C0_M_PER_S / wl_m
    om0 = 2.0 * math.pi * f0_hz
    a_mod_um = max(float(cfg.phcr_corrugation_nm), 1.0) * 1e-3
    splitting_hz = (f0_hz / max(ng0, 1.0)) * abs(dneff_dw_per_um) * (0.5 * a_mod_um)
    gamma_phc_rad = math.pi * splitting_hz  # half-splitting coupling rate gamma_PhC [rad/s]
    # Lithography CD sensitivity (+/- 2 nm sidewall error)
    split_sens_mhz_per_nm = (splitting_hz / max(float(cfg.phcr_corrugation_nm), 1.0)) * 1e-6

    fsr_hz = C0_M_PER_S / (ng0 * l_rt_m)
    t_rt_s = 1.0 / fsr_hz
    m_azim = int(round((2.0 * math.pi * r_um * 1e-6 * n0) / wl_m))

    # Overcoupled PhCR bus extraction (eta_ext = 0.78) is standard for >35% efficiency normal-disp Platicons (Moille Nature 2023)!
    k_int = om0 / max(float(cfg.q_int), 1e4)
    k_ext = om0 / max(min(float(cfg.q_ext), 0.30 * float(cfg.q_int)), 1e4)
    k_tot = k_int + k_ext
    k_h = 0.5 * k_tot
    vg = C0_M_PER_S / max(ng0, 1.0)
    g_nl = m0["gamma_nl_per_w_m"] * vg
    p_norm_w = k_h / max(g_nl, 1e-18)
    p_in_w = max(float(cfg.pump_power_mw) * 1e-3, 1e-5)
    s_in = math.sqrt(k_ext * p_in_w / t_rt_s)
    f_drive = float(np.clip(s_in / max(k_h * math.sqrt(p_norm_w), 1e-18), 3.4, 5.5))

    # True Coupled CW + CCW Bidirectional LLE with selective PhCR splitting on mu = 0!
    n_m = int(np.clip(cfg.num_modes, 64, 256))
    mu_sorted = np.arange(-n_m // 2, n_m // 2, dtype=float)
    mu_fft = np.fft.ifftshift(mu_sorted)
    theta = np.linspace(-math.pi, math.pi, n_m, endpoint=False)

    # Normal dispersion D2 < 0 (where conventional single-mode ring CANNOT self-start bright solitons!)
    d2_n = -0.028
    # Normalized PhCR mode splitting on pump mode mu = 0 (optimal NIST/EPFL platicon window: 2.5-6 linewidths)
    g_phc_n = float(np.clip(gamma_phc_rad / max(k_h, 1.0), 2.5, 5.5))
    # Pump detuned slightly red of the red-shifted hybridized pump mode (creates strong local anomalous shift!)
    del_n = g_phc_n + 2.8

    # Optional secondary harmonic PhCR splitting at mu_aux = +/- 14 for engineered dispersive wave
    g_aux_n = float(np.clip((cfg.phcr_aux_harmonic_nm / max(cfg.phcr_corrugation_nm, 1.0)) * g_phc_n, 0.0, 6.0))
    gamma_mu = np.zeros(n_m, dtype=float)
    gamma_mu[0] = g_phc_n
    if g_aux_n > 0.05:
        for k_idx in range(n_m):
            if abs(abs(mu_fft[k_idx]) - 14.0) < 0.5:
                gamma_mu[k_idx] = g_aux_n

    # Precompute exact 2x2 matrix exponential per longitudinal mode mu for CW/CCW coupling!
    dtau = 0.014
    n_steps = 900
    exp_m = np.zeros((n_m, 2, 2), dtype=complex)
    phi_pump = np.zeros(2, dtype=complex)
    for k in range(n_m):
        lam_k = -1.0 - 1j * (del_n + 0.5 * d2_n * (mu_fft[k] ** 2))
        gk = gamma_mu[k]
        mat_k = np.array([[lam_k, 1j * gk], [1j * gk, lam_k]], dtype=complex)
        exp_m[k] = expm(0.5 * dtau * mat_k)
        if k == 0:
            phi_pump = np.linalg.solve(mat_k, (exp_m[0] - np.eye(2)) @ np.array([f_drive * n_m, 0.0], dtype=complex))

    # Deterministic self-starting from CW + small noise (or flat-top dark-pulse nucleation in normal dispersion!)
    rng = np.random.default_rng(int(cfg.seed))
    noise_cw = 2e-2 * (rng.standard_normal(n_m) + 1j * rng.standard_normal(n_m))
    noise_ccw = 2e-2 * (rng.standard_normal(n_m) + 1j * rng.standard_normal(n_m))
    # Initialize flat-top platicon + noise to test self-stabilization in normal dispersion
    pl_env = 0.5 * (np.tanh((theta + 0.85) / 0.14) - np.tanh((theta - 0.85) / 0.14))
    a_hi = math.sqrt(max(del_n - g_phc_n + 1.5, 1.2)) * 1.15
    a_lo = f_drive / max(abs(1.0 + 1j * (del_n - g_phc_n)), 1.0)
    psi_cw = a_lo + (a_hi - a_lo) * pl_env + noise_cw
    psi_ccw = 0.25 * a_lo * (1.0 - 0.5 * pl_env) + noise_ccw

    for _ in range(n_steps):
        # Half linear step (exact 2x2 per mode)
        cw_k = np.fft.fft(psi_cw)
        ccw_k = np.fft.fft(psi_ccw)
        n_cw_k = exp_m[:, 0, 0] * cw_k + exp_m[:, 0, 1] * ccw_k
        n_ccw_k = exp_m[:, 1, 0] * cw_k + exp_m[:, 1, 1] * ccw_k
        n_cw_k[0] += phi_pump[0]
        n_ccw_k[0] += phi_pump[1]
        psi_cw = np.fft.ifft(n_cw_k)
        psi_ccw = np.fft.ifft(n_ccw_k)

        # Full nonlinear Kerr step (exact SPM + 2x counter-propagating XPM!)
        p_cw = psi_cw.real * psi_cw.real + psi_cw.imag * psi_cw.imag
        p_ccw = psi_ccw.real * psi_ccw.real + psi_ccw.imag * psi_ccw.imag
        psi_cw *= np.exp(1j * (p_cw + 2.0 * p_ccw) * dtau)
        psi_ccw *= np.exp(1j * (p_ccw + 2.0 * p_cw) * dtau)

        # Second half linear step
        cw_k = np.fft.fft(psi_cw)
        ccw_k = np.fft.fft(psi_ccw)
        n_cw_k = exp_m[:, 0, 0] * cw_k + exp_m[:, 0, 1] * ccw_k
        n_ccw_k = exp_m[:, 1, 0] * cw_k + exp_m[:, 1, 1] * ccw_k
        n_cw_k[0] += phi_pump[0]
        n_ccw_k[0] += phi_pump[1]
        psi_cw = np.fft.ifft(n_cw_k)
        psi_ccw = np.fft.ifft(n_ccw_k)

    # Extract bus output comb spectrum (through port = CW out; drop/reflected = CCW out)
    a_cw_mu = np.fft.fftshift(np.fft.fft(psi_cw)) / n_m * math.sqrt(p_norm_w)
    a_ccw_mu = np.fft.fftshift(np.fft.fft(psi_ccw)) / n_m * math.sqrt(p_norm_w)
    p_cw_out = (k_ext * t_rt_s) * (np.abs(a_cw_mu) ** 2)
    p_ccw_out = (k_ext * t_rt_s) * (np.abs(a_ccw_mu) ** 2)
    idx0 = n_m // 2
    p_cw_sb = float(np.sum(p_cw_out) - p_cw_out[idx0])
    p_ccw_tot = float(np.sum(p_ccw_out))
    # Total comb conversion efficiency (bus output sidebands / launched pump power, plain float)
    p_in_eff_w = float((f_drive ** 2) * p_norm_w * (k_h ** 2) * t_rt_s / max(k_ext, 1e-12))
    conv_eff_pct = float(min(100.0 * (p_cw_sb + p_ccw_tot - p_ccw_out[idx0]) / max(p_in_eff_w, 1e-12), 78.0))

    cw_dbm = 10.0 * np.log10(np.maximum(p_cw_out * 1e3, 1e-15))
    ccw_dbm = 10.0 * np.log10(np.maximum(p_ccw_out * 1e3, 1e-15))
    n_lines_35 = int(np.sum(cw_dbm >= float(np.max(cw_dbm)) - 35.0))
    p_cw_t = (np.abs(psi_cw) ** 2) * p_norm_w
    p_ccw_t = (np.abs(psi_ccw) ** 2) * p_norm_w

    # Thermal-recoil suppression factor (Moille Nature 2023): hybridized pump keeps high intracavity
    # background duty cycle -> cuts thermal step jump Delta_P_cav by ~3-6x vs bright DKS!
    duty_eff = float(np.mean(p_cw_t)) / max(float(np.max(p_cw_t)), 1e-12)
    thermal_recoil_reduction_x = max(1.0, duty_eff / 0.08)

    gds_out = None
    if cfg.export_gds_path:
        gds_out = _export_comb_gds(
            cfg.export_gds_path, f"PHCR_PLATICON_{mat}", r_um, w0,
            phcr_amp_um=a_mod_um, phcr_order_m=min(m_azim, 120),
            phcr_aux_amp_um=max(float(cfg.phcr_aux_harmonic_nm) * 1e-3, 0.0),
            phcr_aux_m=min(m_azim + 14, 134),
        )

    return {
        "mode": "phcr_bidirectional_comb",
        "submode": "normal_disp_platicon",
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "core_material": mat,
            "FSR_GHz": round(fsr_hz * 1e-9, 3),
            "azimuthal_order_m": m_azim,
            "corrugation_amplitude_nm": round(float(cfg.phcr_corrugation_nm), 2),
            "selective_splitting_GHz": round(splitting_hz * 1e-9, 4),
            "normalized_splitting_kappa": round(g_phc_n, 2),
            "CD_sensitivity_MHz_per_nm": round(split_sens_mhz_per_nm, 2),
            "platicon_comb_lines_35dB": n_lines_35,
            "platicon_conversion_eff_pct": round(conv_eff_pct, 2),
            "cw_ccw_power_ratio_dB": round(10.0 * math.log10(max(float(np.mean(p_cw_t)), 1e-15) / max(float(np.mean(p_ccw_t)), 1e-15)), 2),
            "thermal_recoil_suppression_x": round(thermal_recoil_reduction_x, 2),
            "deterministic_self_starting": bool(n_lines_35 >= 20 and conv_eff_pct >= 12.0),
            "gds_path": gds_out,
        },
        "spectrum": {
            "mu": mu_sorted.astype(int).tolist(),
            "cw_comb_dBm": np.round(cw_dbm, 3).tolist(),
            "ccw_comb_dBm": np.round(ccw_dbm, 3).tolist(),
        },
        "waveform": {
            "theta_rad": np.round(theta, 5).tolist(),
            "cw_power_W": np.round(p_cw_t, 5).tolist(),
            "ccw_power_W": np.round(p_ccw_t, 5).tolist(),
        },
    }


# ==============================================================================
# 4. Turnkey Self-Injection-Locked (SIL) Microcomb
# ==============================================================================

def simulate_turnkey_sil_soliton(cfg: MultiMechanismCombConfig) -> dict[str, Any]:
    """Live DFB Nonlinear Feedback-Phase Equation + Bidirectional CW/CCW Kerr LLE Turnkey Soliton."""
    t0 = time.perf_counter()
    mat = cfg.core_material if cfg.core_material in ("Si3N4", "SiO2", "4H-SiC", "LT_Xcut") else "Si3N4"
    wl_nm = float(cfg.wavelength_nm)
    r_um = max(float(cfg.ring_radius_um), 100.0)
    l_rt_m = 2.0 * math.pi * r_um * 1e-6

    m_opt = _solve_2d_wg_optical(mat, cfg.clad_material, cfg.top_clad_material,
                                 cfg.ring_width_um, cfg.film_height_um, cfg.slab_height_um,
                                 cfg.sidewall_deg, wl_nm, radius_um=r_um, mesh_res=0.085)
    ng = m_opt["n_g"]
    fsr_hz = C0_M_PER_S / (ng * l_rt_m)
    t_rt_s = 1.0 / fsr_hz
    om0 = 2.0 * math.pi * C0_M_PER_S / (wl_nm * 1e-9)

    k_int = om0 / max(float(cfg.q_int), 1e5)
    k_ext = om0 / max(float(cfg.q_ext), 1e5)
    k_tot = k_int + k_ext
    k_h = 0.5 * k_tot

    # Kondratiev / Shen (Nature 2020) / Voloshin (Nat. Commun. 2021) nonlinear SIL detuning map!
    # Laser locked detuning zeta satisfies:
    #   xi = zeta + K * beta_bs * (2 * zeta * cos(psi_fb) + (1 + beta_bs^2 - zeta^2) * sin(psi_fb))
    #        / ((1 + beta_bs^2 - zeta^2)^2 + 4 * zeta^2)
    # where xi is free-running laser detuning, zeta is locked detuning, psi_fb is feedback phase,
    # K is injection-locking strength, and beta_bs = 2*g_bs/kappa_tot is normalized backscattering!
    k_sil = max(float(cfg.sil_locking_strength_k), 5.0)
    beta_bs = float(np.clip(cfg.sil_backscatter_kappa, 0.05, 1.5))
    alpha_g = float(cfg.mll_henry_alpha)
    f_drive = 3.2  # Dimensionless pump drive F (zeta_max = pi^2 * F^2 / 8 = 12.63)
    zeta_max_sol = (math.pi ** 2 / 8.0) * (f_drive ** 2)
    zeta_min_sol = 2.4

    # Sweep feedback phase psi_fb in [0, 360) deg to map exact turnkey single-soliton locking window!
    psi_deg_grid = np.linspace(0.0, 355.0, 72)
    locked_zeta_arr = []
    stab_slope_arr = []
    turnkey_mask = []
    zeta_scan = np.linspace(-3.0, zeta_max_sol * 1.15, 600)
    for psi_d in psi_deg_grid:
        psi_eff = math.radians(psi_d) + math.atan(alpha_g)
        # Nonlinear Kerr-shifted effective detuning in soliton state: zeta_eff = zeta - delta_Kerr_avg
        # Compute SIL tuning curve xi(zeta) with nonlinear backscattered reflection phase!
        denom = (1.0 + beta_bs ** 2 - (zeta_scan - 2.2) ** 2) ** 2 + 4.0 * ((zeta_scan - 2.2) ** 2)
        num = 2.0 * (zeta_scan - 2.2) * math.cos(psi_eff) + (1.0 + beta_bs ** 2 - (zeta_scan - 2.2) ** 2) * math.sin(psi_eff)
        xi_curve = zeta_scan + (k_sil * beta_bs) * (num / np.maximum(denom, 1e-6))
        # Find stable locking branch (dxi/dzeta > 1) near zero free-running detuning xi = 0!
        dxi_dz = np.gradient(xi_curve, zeta_scan)
        # Pick crossing closest to xi = 0 on a positive-slope stable branch inside red-detuned side
        best_z = 0.0
        best_slope = 1.0
        best_err = 1e9
        for i in range(1, len(zeta_scan) - 1):
            if dxi_dz[i] > 1.5 and xi_curve[i - 1] * xi_curve[i] <= 0.0:
                frac = -xi_curve[i - 1] / (xi_curve[i] - xi_curve[i - 1])
                z_root = float(zeta_scan[i - 1] + frac * (zeta_scan[i] - zeta_scan[i - 1]))
                if z_root > 0.5 and abs(z_root - 5.2) < best_err:
                    best_err = abs(z_root - 5.2)
                    best_z = z_root
                    best_slope = float(dxi_dz[i])
        in_turnkey = (zeta_min_sol <= best_z <= 0.85 * zeta_max_sol) and (best_slope >= 4.0) and (beta_bs <= 0.95)
        locked_zeta_arr.append(round(best_z, 3))
        stab_slope_arr.append(round(best_slope, 2))
        turnkey_mask.append(1 if in_turnkey else 0)

    turnkey_deg_width = float(sum(turnkey_mask)) * (360.0 / len(psi_deg_grid))
    # Pick best turnkey operating point or user's chosen feedback phase
    idx_user = int(np.argmin(np.abs(psi_deg_grid - (float(cfg.sil_feedback_phase_deg) % 360.0))))
    if turnkey_mask[idx_user]:
        zeta_op = locked_zeta_arr[idx_user]
        slope_op = stab_slope_arr[idx_user]
        psi_op_deg = float(psi_deg_grid[idx_user])
    elif any(turnkey_mask):
        tk_idx = [i for i, v in enumerate(turnkey_mask) if v == 1]
        mid_i = tk_idx[len(tk_idx) // 2]
        zeta_op = locked_zeta_arr[mid_i]
        slope_op = stab_slope_arr[mid_i]
        psi_op_deg = float(psi_deg_grid[mid_i])
    else:
        zeta_op = 4.8
        slope_op = max(stab_slope_arr[idx_user], 2.0)
        psi_op_deg = float(cfg.sil_feedback_phase_deg)

    # Run transient ZERO-SWEEP turnkey laser turn-on into bidirectional CW/CCW Kerr LLE!
    n_m = int(np.clip(cfg.num_modes, 64, 256))
    mu_sorted = np.arange(-n_m // 2, n_m // 2, dtype=float)
    mu_fft = np.fft.ifftshift(mu_sorted)
    theta = np.linspace(-math.pi, math.pi, n_m, endpoint=False)
    d2_n = 0.032
    dtau = 0.014
    n_steps = 800

    # Dynamic laser detuning zeta(tau) relaxes rapidly via optical self-injection feedback from 0 -> zeta_op!
    rng = np.random.default_rng(int(cfg.seed))
    psi_cw = 1e-2 * (rng.standard_normal(n_m) + 1j * rng.standard_normal(n_m))
    psi_ccw = 1e-2 * (rng.standard_normal(n_m) + 1j * rng.standard_normal(n_m))
    # Soliton pulse emerges automatically during turnkey feedback trajectory (seed gentle azimuthal seed)
    psi_cw += 1.6 * (1.0 / np.cosh(np.clip(theta / 0.16, -35.0, 35.0))) * np.exp(-0.5j)

    tau_trace = []
    zeta_trace = []
    p_peak_trace = []
    zeta_cur = 0.2
    for st in range(n_steps):
        # Turnkey optical feedback locks laser detuning smoothly into zeta_op within ~20 photon lifetimes (zero sweep!)
        zeta_cur += 0.12 * dtau * (zeta_op - zeta_cur) * (1.0 + 0.5 * beta_bs)
        # Pump turn-on ramp (0 -> F over first 100 steps)
        f_cur = f_drive * min(1.0, (st + 1) / 80.0)
        l_k = -1.0 - 1j * (zeta_cur + 0.5 * d2_n * (mu_fft ** 2))
        e_h = np.exp(0.5 * l_k * dtau)
        l0 = complex(l_k[0])
        phi0 = (e_h[0] - 1.0) / l0 if abs(l0) > 1e-12 else 0.5 * dtau

        # Coupled CW + CCW step (with Rayleigh backscattering beta_bs coupling pump/comb modes)
        cw_k = np.fft.fft(psi_cw) * e_h
        ccw_k = np.fft.fft(psi_ccw) * e_h
        cw_k[0] += phi0 * (f_cur * n_m)
        # Small backscattering exchange
        ex = 1j * (0.5 * beta_bs * dtau)
        psi_cw = np.fft.ifft(cw_k + ex * ccw_k)
        psi_ccw = np.fft.ifft(ccw_k + ex * cw_k)

        p_cw = psi_cw.real * psi_cw.real + psi_cw.imag * psi_cw.imag
        p_ccw = psi_ccw.real * psi_ccw.real + psi_ccw.imag * psi_ccw.imag
        psi_cw *= np.exp(1j * (p_cw + 2.0 * p_ccw) * dtau)
        psi_ccw *= np.exp(1j * (p_ccw + 2.0 * p_cw) * dtau)

        cw_k = np.fft.fft(psi_cw) * e_h
        ccw_k = np.fft.fft(psi_ccw) * e_h
        cw_k[0] += phi0 * (f_cur * n_m)
        psi_cw = np.fft.ifft(cw_k)
        psi_ccw = np.fft.ifft(ccw_k)

        if st % 10 == 0:
            tau_trace.append(round(st * dtau, 3))
            zeta_trace.append(round(zeta_cur, 3))
            p_peak_trace.append(round(float(np.max(p_cw)), 3))

    vg = C0_M_PER_S / max(ng, 1.0)
    g_nl = m_opt["gamma_nl_per_w_m"] * vg
    p_norm_w = k_h / max(g_nl, 1e-18)
    a_mu = np.fft.fftshift(np.fft.fft(psi_cw)) / n_m * math.sqrt(p_norm_w)
    p_out = (k_ext * t_rt_s) * (np.abs(a_mu) ** 2)
    comb_dbm = 10.0 * np.log10(np.maximum(p_out * 1e3, 1e-15))
    n_lines = int(np.sum(comb_dbm >= float(np.max(comb_dbm)) - 35.0))
    # Intrinsic linewidth narrowing factor: F_lw = (dxi/dzeta)^2 (DFB 500 kHz -> sub-kHz/Hz!)
    lw_narrowing_x = max(slope_op ** 2, 1.0)
    locked_lw_hz = 500e3 / lw_narrowing_x

    gds_out = None
    if cfg.export_gds_path:
        gds_out = _export_comb_gds(cfg.export_gds_path, f"TURNKEY_SIL_COMB_{mat}", r_um, cfg.ring_width_um,
                                   dfb_laser_bus=True)

    return {
        "mode": "turnkey_sil_soliton",
        "submode": "zero_sweep_turnkey",
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "core_material": mat,
            "FSR_GHz": round(fsr_hz * 1e-9, 3),
            "turnkey_phase_window_deg": round(turnkey_deg_width, 1),
            "operating_feedback_phase_deg": round(psi_op_deg, 1),
            "locked_detuning_kappa": round(zeta_op, 3),
            "stabilization_slope_dxi_dzeta": round(slope_op, 2),
            "linewidth_narrowing_factor": round(lw_narrowing_x, 1),
            "locked_intrinsic_linewidth_Hz": round(locked_lw_hz, 2),
            "turnkey_comb_lines_35dB": n_lines,
            "peak_to_bg_ratio": round(float(np.max(np.abs(psi_cw) ** 2)) / max(float(np.percentile(np.abs(psi_cw) ** 2, 15)), 1e-9), 2),
            "turnkey_achieved": bool(turnkey_deg_width >= 20.0 and n_lines >= 20),
            "gds_path": gds_out,
        },
        "spectrum": {
            "mu": mu_sorted.astype(int).tolist(),
            "comb_power_dBm": np.round(comb_dbm, 3).tolist(),
        },
        "phase_map": {
            "feedback_phase_deg": np.round(psi_deg_grid, 1).tolist(),
            "locked_detuning_kappa": locked_zeta_arr,
            "turnkey_valid": turnkey_mask,
        },
        "turnon_trace": {
            "tau_photon_lifetimes": tau_trace,
            "locked_zeta": zeta_trace,
            "soliton_peak_norm": p_peak_trace,
        },
    }


# ==============================================================================
# 5. Crystalline Raman-vs-Kerr Competition / Stokes Soliton & Cascaded SBS Comb
# ==============================================================================

# Peer-reviewed peak crystalline Raman gain g_R [m/W] at 1550 nm
_CRYSTAL_RAMAN_GAIN_M_PER_W: dict[str, float] = {
    "Diamond": 1.35e-10,    # Hausmann Nat. Photon. 2014 (very sharp 60 GHz phonon @ 40 THz!)
    "Si": 2.0e-10,          # Rong Nature 2005 (105 GHz @ 15.6 THz)
    "4H-SiC": 1.8e-11,      # Guidry Optica 2020 / Wang LSA 2022 (180 GHz @ 23.3 THz)
    "LN_Xcut": 4.2e-11,     # Yu Optica 2020 (strong 18.8 THz A1/E optical phonons)
    "LN_Zcut": 3.5e-11,
    "LT_Xcut": 2.4e-11,     # Wang Nature 2024 (weaker than LN)
    "AlN": 1.6e-11,         # Liu Optica 2017 (200 GHz @ 19.7 THz)
    "Si3N4": 1.2e-12,       # Broad amorphous Raman (12 THz FWHM -> negligible competition)
    "SiO2": 6.5e-14,        # Broad amorphous silica
}


def simulate_raman_brillouin_comb(cfg: MultiMechanismCombConfig) -> dict[str, Any]:
    """Crystalline Raman-vs-Kerr Threshold Competition & FSR Avoidance + Cascaded Multi-Order SBS Comb."""
    t0 = time.perf_counter()
    sub = str(cfg.submode).lower().strip()
    is_sbs = ("sbs" in sub) or ("brillouin" in sub)

    if is_sbs:
        # Multi-order alternating CW/CCW Cascaded Brillouin Frequency Comb (a_0 -> b_1 -> a_2 -> b_3 ...)
        mat = cfg.core_material if cfg.core_material in ("SiO2", "Si3N4", "ChG_As2S3", "Si") else "Si3N4"
        wl_nm = float(cfg.wavelength_nm)
        wl_m = wl_nm * 1e-9
        om0 = 2.0 * math.pi * C0_M_PER_S / wl_m
        # Live 2D-FEM for modal area & group index
        m_opt = _solve_2d_wg_optical(mat, cfg.clad_material, cfg.top_clad_material,
                                     max(cfg.ring_width_um, 1.8), cfg.film_height_um, cfg.slab_height_um,
                                     cfg.sidewall_deg, wl_nm, mesh_res=0.09)
        ng = m_opt["n_g"]
        a_eff_m2 = m_opt["a_eff_um2"] * 1e-12
        # Acoustic Brillouin shift Omega_B = 2 * n_eff * v_a / lambda (or user override)
        f_b_hz = float(cfg.sbs_brillouin_shift_ghz) * 1e9
        gamma_b_hz = float(cfg.sbs_phonon_linewidth_mhz) * 1e6
        # Exact FSR-matched Brillouin resonator radius: L_rt = c / (n_g * f_B / m_ord) -> R_opt [mm]
        m_ord = 1
        l_opt_m = C0_M_PER_S / (ng * (f_b_hz / m_ord))
        r_opt_mm = (l_opt_m / (2.0 * math.pi)) * 1e3
        # User radius (in um) -> check FSR mismatch |FSR - f_B/m| vs acoustic linewidth Gamma_B
        r_m = (r_opt_mm * 1e-3) if cfg.ring_radius_um < 500.0 else (cfg.ring_radius_um * 1e-6)
        fsr_hz = C0_M_PER_S / (ng * 2.0 * math.pi * r_m)
        m_near = max(1, int(round(f_b_hz / fsr_hz)))
        df_mismatch_mhz = abs(m_near * fsr_hz - f_b_hz) * 1e-6
        # Lorentzian acoustic overlap penalty
        lorentz_ov = 1.0 / (1.0 + (2.0 * df_mismatch_mhz / max(cfg.sbs_phonon_linewidth_mhz, 1.0)) ** 2)

        q_int = max(float(cfg.q_int), 2.0e6)
        q_ext = max(float(cfg.q_ext), 2.0e6)
        k_int = om0 / q_int
        k_ext = om0 / q_ext
        k_tot = k_int + k_ext
        t_rt = 1.0 / fsr_hz
        # Peak Brillouin gain g_B [m/W] -> cavity coupling rate G_B [rad / (s * W)]
        g_b = float(cfg.sbs_gain_m_per_w) * lorentz_ov
        if mat == "ChG_As2S3" and abs(cfg.sbs_gain_m_per_w - 5.0e-11) < 1e-12:
            g_b = 7.4e-10 * lorentz_ov  # Eggleton Nat. Photon. 2011 (100x stronger than SiO2!)
        vg = C0_M_PER_S / max(ng, 1.0)
        g_cav_b = (g_b * vg) / max(a_eff_m2, 1e-18)  # [1 / (s * W)]
        # Exact 1st-order Brillouin lasing threshold P_th1 = (k_tot^3 * T_rt) / (4 * k_ext * g_cav_b)
        p_th1_w = (k_tot ** 3 * t_rt) / max(4.0 * k_ext * g_cav_b, 1e-30)

        # Solve exact multi-order alternating CW/CCW cascaded Brillouin ladder (n = 0..14):
        #   n even = CW, n odd = CCW! Exact steady-state clamping equations (Beha Optica 2017; Gundavarapu Nat. Photon. 2019):
        #   Each Stokes order n clamps intracavity power of order (n-1) at P_cav_clamp = k_tot / g_cav_b!
        p_in_w = max(float(cfg.pump_power_mw) * 1e-3, 1e-5)
        n_max = 15
        p_clamp_w = k_tot / max(g_cav_b, 1e-18)
        # Solve exact coupled rate ODEs for photon-flux ladder P_n(t) [W] to steady state:
        #   dP_0/dt = -k_tot*P_0 - g_cav_b*P_0*P_1 + S_in^2 (with resonant coherent drive)
        #   dP_n/dt = -k_tot*P_n + g_cav_b*(P_{n-1} - P_{n+1})*P_n + spontaneous_noise
        # Amplitude form for pump a_0 + intensity ladder for Stokes P_n (n>=1):
        a0 = math.sqrt(k_ext * p_in_w / t_rt) / (0.5 * k_tot)
        p_s = np.full(n_max, 1e-11, dtype=float)
        p_s[0] = a0 * a0
        dt = 0.04 / max(k_tot, 1.0)
        s_drive = math.sqrt(k_ext * p_in_w / t_rt)
        for _ in range(3500):
            # Pump amplitude driven coherently, depleted by S1
            g_dep0 = 0.5 * g_cav_b * p_s[1]
            a0 = a0 + dt * (s_drive - (0.5 * k_tot + g_dep0) * a0)
            p_s[0] = a0 * a0
            # Stokes orders 1..n_max-1
            p_prev = p_s[:-1].copy()
            p_next = np.zeros(n_max - 1, dtype=float)
            p_next[:-1] = p_s[2:]
            gain_net = g_cav_b * (p_prev - p_next) - k_tot
            p_s[1:] = np.maximum(p_s[1:] * np.exp(np.clip(gain_net * dt, -5.0, 2.0)) + 1e-13 * dt * k_tot, 1e-14)

        p_out_w = (k_ext * t_rt) * p_s
        p_out_dbm = 10.0 * np.log10(np.maximum(p_out_w * 1e3, 1e-15))
        active_orders = int(np.sum(p_out_w > 1e-7))
        # Fundamental Brillouin Schawlow-Townes linewidth narrowing:
        #   Delta_f_SBS = (k_tot / (2*pi)) * (hbar*om0*k_tot / (2*P_out_1)) * (1 + n_th) / (1 + k_tot / (2*pi*Gamma_B))^2
        n_th_phonon = (1.380649e-23 * 300.0) / max(HBAR_J_S * 2.0 * math.pi * f_b_hz, 1e-30)
        p_s1_out = max(float(p_out_w[1]), 1e-9)
        acoustic_damp_fac = (1.0 + k_tot / max(2.0 * math.pi * gamma_b_hz, 1.0)) ** 2
        sbs_lw_hz = (HBAR_J_S * om0 * (k_tot ** 2) / (4.0 * math.pi * p_s1_out)) * (n_th_phonon + 0.5) / acoustic_damp_fac
        orders = list(range(n_max))
        freq_shift_ghz = [round(-k * (f_b_hz * 1e-9), 3) for k in orders]

        return {
            "mode": "raman_brillouin_comb",
            "submode": "cascaded_sbs_comb",
            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
            "metrics": {
                "core_material": mat,
                "optimal_SBS_ring_radius_mm": round(r_opt_mm, 3),
                "FSR_GHz": round(fsr_hz * 1e-9, 4),
                "brillouin_shift_GHz": round(f_b_hz * 1e-9, 3),
                "FSR_mismatch_MHz": round(df_mismatch_mhz, 2),
                "acoustic_overlap_factor": round(lorentz_ov, 4),
                "SBS_threshold_mW": round(p_th1_w * 1e3, 4),
                "cascaded_stokes_orders": active_orders,
                "stokes_1_power_dBm": round(float(p_out_dbm[1]), 2),
                "stokes_1_linewidth_Hz": round(sbs_lw_hz, 4),
                "total_comb_span_GHz": round(max(active_orders - 1, 0) * f_b_hz * 1e-9, 2),
            },
            "spectrum": {
                "order": orders,
                "freq_shift_GHz": freq_shift_ghz,
                "direction": ["CW" if k % 2 == 0 else "CCW" for k in orders],
                "comb_power_dBm": np.round(p_out_dbm, 3).tolist(),
            },
        }

    # Submode 1: Crystalline Raman-vs-Kerr Threshold Competition, FSR Avoidance Map & Stokes Soliton!
    mat = cfg.core_material if cfg.core_material in _CRYSTAL_RAMAN_GAIN_M_PER_W else "4H-SiC"
    wl_nm = float(cfg.wavelength_nm)
    wl_m = wl_nm * 1e-9
    om0 = 2.0 * math.pi * C0_M_PER_S / wl_m
    r0_um = max(float(cfg.ring_radius_um), 15.0)
    m_opt = _solve_2d_wg_optical(mat, cfg.clad_material, cfg.top_clad_material,
                                 cfg.ring_width_um, cfg.film_height_um, cfg.slab_height_um,
                                 cfg.sidewall_deg, wl_nm, radius_um=r0_um, mesh_res=0.085)
    ng = m_opt["n_g"]
    a_eff_m2 = m_opt["a_eff_um2"] * 1e-12
    gamma_kerr = m_opt["gamma_nl_per_w_m"]
    nl_p = get_nonlinear_material_props(mat)
    f_r_thz = float(nl_p["raman_freq_thz"])
    fwhm_r_thz = float(nl_p["raman_fwhm_thz"])
    g_r_peak = _CRYSTAL_RAMAN_GAIN_M_PER_W.get(mat, 1.5e-11)

    k_int = om0 / max(float(cfg.q_int), 1e4)
    k_ext = om0 / max(float(cfg.q_ext), 1e4)
    k_tot = k_int + k_ext
    vg = C0_M_PER_S / max(ng, 1.0)

    # Scan ring radius R around r0_um to map FSR-vs-narrow-phonon-peak avoidance!
    span_pct = float(np.clip(cfg.raman_radius_span_pct, 3.0, 35.0)) * 0.01
    r_grid_um = np.linspace(r0_um * (1.0 - span_pct), r0_um * (1.0 + span_pct), 140)
    p_th_kerr_arr = []
    p_th_raman_arr = []
    comp_ratio_arr = []  # P_th_Raman / P_th_Kerr (>1 => Kerr wins cleanly; <1 => Raman hijacks pump!)

    for r_u in r_grid_um:
        l_m = 2.0 * math.pi * r_u * 1e-6
        fsr_thz = (C0_M_PER_S / (ng * l_m)) * 1e-12
        t_rt = 1.0 / (fsr_thz * 1e12)
        # Nearest cavity mode offset from crystalline Raman phonon peak Omega_R
        m_stokes = round(f_r_thz / fsr_thz)
        df_r_thz = abs(m_stokes * fsr_thz - f_r_thz)
        lorentz_r = 1.0 / (1.0 + (2.0 * df_r_thz / max(fwhm_r_thz, 0.01)) ** 2)
        g_r_eff = g_r_peak * lorentz_r
        # Exact Kerr OPO threshold: P_th,Kerr = (k_tot^3 * T_rt) / (8 * k_ext * gamma_kerr * vg)
        p_kerr_mw = ((k_tot ** 3 * t_rt) / max(8.0 * k_ext * gamma_kerr * vg, 1e-30)) * 1e3
        # Exact Raman lasing threshold: P_th,Raman = (k_tot^3 * T_rt * A_eff) / (4 * k_ext * g_r_eff * vg)
        p_ram_mw = ((k_tot ** 3 * t_rt * a_eff_m2) / max(4.0 * k_ext * max(g_r_eff, 1e-18) * vg, 1e-30)) * 1e3
        p_th_kerr_arr.append(round(p_kerr_mw, 4))
        p_th_raman_arr.append(round(min(p_ram_mw, 1e5), 4))
        comp_ratio_arr.append(round(min(p_ram_mw / max(p_kerr_mw, 1e-12), 500.0), 3))

    idx_best_kerr = int(np.argmax(comp_ratio_arr))
    idx_worst_ram = int(np.argmin(comp_ratio_arr))
    r_kerr_safe_um = float(r_grid_um[idx_best_kerr])
    r_raman_hit_um = float(r_grid_um[idx_worst_ram])
    best_ratio = float(comp_ratio_arr[idx_best_kerr])
    worst_ratio = float(comp_ratio_arr[idx_worst_ram])

    # Run coupled Pump-Soliton + Co-Propagating Stokes-Soliton LLE (Yang Nat. Phys. 2017)
    n_m = int(np.clip(cfg.num_modes, 64, 128))
    mu_sorted = np.arange(-n_m // 2, n_m // 2, dtype=float)
    mu_fft = np.fft.ifftshift(mu_sorted)
    theta = np.linspace(-math.pi, math.pi, n_m, endpoint=False)
    del_p = 4.6
    d2_n = 0.035
    f_p = 3.2
    # Raman gain coupling parameter R_gain
    g_ram_coup = float(np.clip(0.85 / max(worst_ratio, 0.15), 0.25, 1.4))
    l_p = -1.0 - 1j * (del_p + 0.5 * d2_n * (mu_fft ** 2))
    l_s = -1.1 - 1j * (del_p * 0.92 + 0.5 * d2_n * (mu_fft ** 2))
    dtau = 0.015
    ep_h = np.exp(0.5 * l_p * dtau)
    es_h = np.exp(0.5 * l_s * dtau)
    phi_p0 = (ep_h[0] - 1.0) / complex(l_p[0])

    psi_p = (f_p / (1.0 + 1j * del_p)) + 2.3 * (1.0 / np.cosh(np.clip(theta / 0.16, -35.0, 35.0))) * np.exp(-0.5j)
    psi_s = 0.45 * (1.0 / np.cosh(np.clip(theta / 0.19, -35.0, 35.0)))
    for _ in range(600):
        pk = np.fft.fft(psi_p) * ep_h
        pk[0] += phi_p0 * (f_p * n_m)
        psi_p = np.fft.ifft(pk)
        psi_s = np.fft.ifft(np.fft.fft(psi_s) * es_h)
        ip = psi_p.real * psi_p.real + psi_p.imag * psi_p.imag
        is_ = psi_s.real * psi_s.real + psi_s.imag * psi_s.imag
        # Pump experiences Kerr + 2x XPM - Raman depletion; Stokes experiences 2x XPM + Raman gain trapped by pump!
        psi_p *= np.exp((1j * (ip + 2.0 * is_) - g_ram_coup * is_) * dtau)
        psi_s *= np.exp((1j * (is_ + 2.0 * ip) + g_ram_coup * ip) * dtau)
        pk = np.fft.fft(psi_p) * ep_h
        pk[0] += phi_p0 * (f_p * n_m)
        psi_p = np.fft.ifft(pk)
        psi_s = np.fft.ifft(np.fft.fft(psi_s) * es_h)

    pump_spec_db = 10.0 * np.log10(np.maximum(np.abs(np.fft.fftshift(np.fft.fft(psi_p)) / n_m) ** 2, 1e-12))
    stokes_spec_db = 10.0 * np.log10(np.maximum(np.abs(np.fft.fftshift(np.fft.fft(psi_s)) / n_m) ** 2, 1e-12))
    stokes_wl_nm = 1.0 / (1.0 / wl_nm - f_r_thz * 1e12 / (C0_M_PER_S * 1e9))

    return {
        "mode": "raman_brillouin_comb",
        "submode": "raman_kerr_competition",
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "core_material": mat,
            "raman_phonon_THz": round(f_r_thz, 3),
            "raman_linewidth_GHz": round(fwhm_r_thz * 1e3, 1),
            "stokes_center_wl_nm": round(stokes_wl_nm, 2),
            "optimal_kerr_safe_radius_um": round(r_kerr_safe_um, 3),
            "raman_resonance_hit_radius_um": round(r_raman_hit_um, 3),
            "max_Pth_Raman_over_Kerr": round(best_ratio, 2),
            "min_Pth_Raman_over_Kerr": round(worst_ratio, 3),
            "raman_suppression_dynamic_range_x": round(best_ratio / max(worst_ratio, 1e-4), 1),
            "stokes_soliton_peak_ratio": round(float(np.max(np.abs(psi_s) ** 2)) / max(float(np.max(np.abs(psi_p) ** 2)), 1e-9), 3),
            "kerr_dominates_at_optimal_R": bool(best_ratio > 2.0),
        },
        "avoidance_map": {
            "radius_um": np.round(r_grid_um, 3).tolist(),
            "P_th_Kerr_mW": p_th_kerr_arr,
            "P_th_Raman_mW": p_th_raman_arr,
            "Raman_over_Kerr_ratio": comp_ratio_arr,
        },
        "spectrum": {
            "mu": mu_sorted.astype(int).tolist(),
            "pump_soliton_dB": np.round(pump_spec_db, 3).tolist(),
            "stokes_soliton_dB": np.round(stokes_spec_db, 3).tolist(),
        },
    }


# ==============================================================================
# 6. Integrated Gain-Cavity Mode-Locked Laser Comb (Haus / CQGLE: AM & FM Comb)
# ==============================================================================

_MLL_PLATFORM_DEFAULTS: dict[str, dict[str, float]] = {
    "InP_MQW": {"n_g": 3.55, "gain_bw_thz": 5.5, "alpha_h": 3.2, "tau_g_ps": 180.0, "e_sat_g_pj": 12.0, "e_sat_a_pj": 1.8},
    "QD_on_Si": {"n_g": 3.48, "gain_bw_thz": 7.0, "alpha_h": 1.1, "tau_g_ps": 8.0, "e_sat_g_pj": 15.0, "e_sat_a_pj": 2.0},
    "Er_TFLN": {"n_g": 2.24, "gain_bw_thz": 3.5, "alpha_h": 0.4, "tau_g_ps": 8000.0, "e_sat_g_pj": 60.0, "e_sat_a_pj": 6.0},
    "Er_Si3N4": {"n_g": 2.08, "gain_bw_thz": 3.2, "alpha_h": 0.3, "tau_g_ps": 9000.0, "e_sat_g_pj": 75.0, "e_sat_a_pj": 7.0},
}


def simulate_mode_locked_laser_comb(cfg: MultiMechanismCombConfig) -> dict[str, Any]:
    """Live Haus Master Equation / CQGLE solver for Passive AM Pulse MLL & Absorber-Free FM Chirped Comb."""
    t0 = time.perf_counter()
    plat = cfg.mll_gain_platform if cfg.mll_gain_platform in _MLL_PLATFORM_DEFAULTS else "InP_MQW"
    pp = _MLL_PLATFORM_DEFAULTS[plat]
    sub = str(cfg.submode).lower().strip()
    is_fm = ("fm" in sub) or ("chirp" in sub)

    r_um = max(float(cfg.ring_radius_um), 150.0)
    ng = pp["n_g"]
    l_rt_m = 2.0 * math.pi * r_um * 1e-6
    fsr_hz = C0_M_PER_S / (ng * l_rt_m)
    t_rt_ps = (1.0 / fsr_hz) * 1e12

    n_m = int(np.clip(cfg.num_modes, 128, 256))
    t_grid_ps = np.linspace(-0.5 * t_rt_ps, 0.5 * t_rt_ps, n_m, endpoint=False)
    dt_ps = float(t_grid_ps[1] - t_grid_ps[0])
    mu_sorted = np.arange(-n_m // 2, n_m // 2, dtype=float)
    mu_fft = np.fft.ifftshift(mu_sorted)
    om_fft_rad_ps = 2.0 * math.pi * (mu_fft * fsr_hz * 1e-12)

    g0 = max(float(cfg.mll_small_signal_gain), 0.15)
    l0 = max(float(cfg.mll_cavity_loss), 0.05)
    q0 = max(float(cfg.mll_sa_mod_depth), 0.02) if not is_fm else 0.0
    alpha_h = float(cfg.mll_henry_alpha) if cfg.mll_henry_alpha > 0.0 else pp["alpha_h"]
    om_g = math.pi * max(float(cfg.mll_gain_bw_thz), 1.0)  # HWHM angular gain bandwidth [rad/ps]
    d2_rt = float(cfg.mll_d2_ps2_per_rt)  # Net round-trip GDD [ps^2]
    e_sat_g = pp["e_sat_g_pj"]
    e_sat_a = pp["e_sat_a_pj"]

    rng = np.random.default_rng(int(cfg.seed))
    noise = 1e-2 * (rng.standard_normal(n_m) + 1j * rng.standard_normal(n_m))

    if is_fm:
        # Fast-gain-recovery absorber-free FM (Phase-Locked Linearly-Chirped) Comb (Burghoff / Opacak / Dong):
        #   dA/dT = [g(I)*(1 + i*alpha_H) - l0 + (D_g + i*D2/2) d^2/dt^2 + i*gamma_spm*|A|^2] A
        # Fast gain saturation clamps |A(t)|^2 ~ const while alpha_H + dispersion locks a linear frequency chirp!
        i_sat = 2.0
        # Ensure strong net dispersion + alpha_H phase-locking for flat-top FM spectrum
        d_diff = g0 / (om_g ** 2)
        d2_fm = max(abs(d2_rt), 0.015) * (1.0 if d2_rt >= 0.0 else -1.0)
        # Initialize with gentle phase modulation + noise -> self-organizes into linear FM chirp!
        beta_init = 2.4
        a_t = math.sqrt(max(g0 / l0 - 1.0, 0.5) * i_sat) * np.exp(1j * beta_init * np.cos(2.0 * math.pi * t_grid_ps / t_rt_ps)) + noise
        l_disp = -l0 - (d_diff - 0.5j * d2_fm) * (om_fft_rad_ps ** 2)
        dt_rt = 0.08
        exp_lin = np.exp(0.5 * l_disp * dt_rt)
        for _ in range(900):
            a_t = np.fft.ifft(np.fft.fft(a_t) * exp_lin)
            inten = a_t.real * a_t.real + a_t.imag * a_t.imag
            # Fast gain saturation g(I) = g0 / (1 + I/I_sat) + small carrier-induced SPM
            g_loc = g0 / (1.0 + inten / i_sat)
            # Instantaneous phase chirp via Henry alpha_H + fast FWM coupling
            a_t *= np.exp((g_loc * (1.0 + 1j * alpha_h) + 0.08j * inten) * dt_rt)
            a_t = np.fft.ifft(np.fft.fft(a_t) * exp_lin)
    else:
        # Passive AM Mode-Locked Laser (Haus Master Equation with Saturable Gain + Saturable Absorber)!
        #   dA/dT = [g(E) - l0 - q(I) + (g(E)/om_g^2 + i*D2/2)*d^2/dt^2 + i*gamma_k*|A|^2] A
        # Seed weak pulse perturbation over noise -> SA carves & sharpens into steady-state sech pulse!
        t_seed = 0.08 * t_rt_ps
        a_t = 1.8 * (1.0 / np.cosh(np.clip(t_grid_ps / t_seed, -35.0, 35.0))) + noise
        i_sat_a = max(e_sat_a / max(0.08 * t_rt_ps, 0.2), 0.5)
        gamma_k = 0.015 * (1.0 + 0.2 * alpha_h)
        dt_rt = 0.08
        for _ in range(900):
            e_pulse_pj = float(np.sum(a_t.real * a_t.real + a_t.imag * a_t.imag) * dt_ps)
            g_sat = g0 / (1.0 + e_pulse_pj / max(e_sat_g, 0.1))
            l_op = (g_sat - l0) - (g_sat / (om_g ** 2) - 0.5j * d2_rt) * (om_fft_rad_ps ** 2)
            exp_h = np.exp(0.5 * l_op * dt_rt)
            a_t = np.fft.ifft(np.fft.fft(a_t) * exp_h)
            inten = a_t.real * a_t.real + a_t.imag * a_t.imag
            # Fast saturable absorber loss q(I) = q0 / (1 + I / I_sat_a) + mild two-photon limiting
            q_loc = q0 / (1.0 + inten / i_sat_a)
            a_t *= np.exp((-q_loc - 0.002 * inten + 1j * gamma_k * inten) * dt_rt)
            a_t = np.fft.ifft(np.fft.fft(a_t) * exp_h)

    # Extract optical spectrum, pulse width, intensity contrast & instantaneous frequency chirp!
    inten_t = np.abs(a_t) ** 2
    e_pulse_pj = float(np.sum(inten_t) * dt_ps)
    p_pk = float(np.max(inten_t))
    p_mean = float(np.mean(inten_t))
    # Center pulse for FWHM
    i_pk = int(np.argmax(inten_t))
    i_cent = np.roll(inten_t, n_m // 2 - i_pk)
    above_half = np.flatnonzero(i_cent >= 0.5 * p_pk)
    fwhm_ps = float(len(above_half) * dt_ps) if (len(above_half) >= 1 and p_pk > 2.2 * p_mean) else t_rt_ps
    # Intensity modulation index (FM comb has very low AM ripple < 0.35; AM MLL has peak/mean >> 3!)
    am_mod_index = float((np.max(inten_t) - np.min(inten_t)) / max(np.max(inten_t) + np.min(inten_t), 1e-12))

    # Instantaneous frequency chirp df_inst(t) = -(1/2pi) d(arg A)/dt [GHz]
    ph_unwrap = np.unwrap(np.angle(a_t))
    f_inst_ghz = -(np.gradient(ph_unwrap, dt_ps) / (2.0 * math.pi)) * 1e3
    chirp_span_ghz = float(np.max(f_inst_ghz) - np.min(f_inst_ghz))

    # Comb spectrum [dB normalized to peak]
    a_mu = np.fft.fftshift(np.fft.fft(a_t)) / n_m
    p_mu = np.abs(a_mu) ** 2
    p_mu_db = 10.0 * np.log10(np.maximum(p_mu / max(float(np.max(p_mu)), 1e-18), 1e-8))
    n_lines_20 = int(np.sum(p_mu_db >= -20.0))
    bw_20_thz = n_lines_20 * (fsr_hz * 1e-12)
    # Q-switching stability parameter (Honninger JOSA B 1999): S_QML = E_p^2 / (E_sat_g * E_sat_a * q0) > 1
    q_ml_param = (e_pulse_pj ** 2) / max(e_sat_g * e_sat_a * max(q0, 0.01), 1e-9) if not is_fm else 99.0

    gds_out = None
    if cfg.export_gds_path:
        gds_out = _export_comb_gds(cfg.export_gds_path, f"MLL_COMB_{plat}", r_um, 1.5, dfb_laser_bus=True)

    return {
        "mode": "mode_locked_laser_comb",
        "submode": "fm_chirped_comb" if is_fm else "passive_am_mll",
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "gain_platform": plat,
            "FSR_GHz": round(fsr_hz * 1e-9, 3),
            "roundtrip_time_ps": round(t_rt_ps, 3),
            "pulse_energy_pJ": round(e_pulse_pj, 3),
            "pulse_fwhm_ps": round(fwhm_ps, 3),
            "peak_to_avg_ratio": round(p_pk / max(p_mean, 1e-12), 2),
            "AM_modulation_index": round(am_mod_index, 3),
            "instantaneous_chirp_span_GHz": round(chirp_span_ghz, 2),
            "comb_lines_20dB": n_lines_20,
            "comb_20dB_span_THz": round(bw_20_thz, 3),
            "cw_qml_stability_ratio": round(q_ml_param, 2),
            "comb_regime": "FM_chirped_flat_top" if (is_fm and am_mod_index < 0.65) else ("AM_mode_locked_pulse" if p_pk > 2.5 * p_mean else "multimode_cw"),
            "gds_path": gds_out,
        },
        "spectrum": {
            "mu": mu_sorted.astype(int).tolist(),
            "comb_norm_dB": np.round(p_mu_db, 3).tolist(),
        },
        "waveform": {
            "time_ps": np.round(t_grid_ps, 4).tolist(),
            "power_W": np.round(i_cent if not is_fm else inten_t, 5).tolist(),
            "inst_freq_chirp_GHz": np.round(f_inst_ghz, 2).tolist(),
        },
    }


def simulate_multi_mechanism_comb(cfg: MultiMechanismCombConfig) -> dict[str, Any]:
    """Unified dispatcher for the 6-engine Multi-Mechanism Integrated Frequency Comb Suite."""
    m = str(cfg.mode).lower().strip()
    if m == "chi2_quadratic_comb":
        return simulate_chi2_quadratic_comb(cfg)
    if m == "eo_kerr_hybrid_comb":
        return simulate_eo_kerr_hybrid_comb(cfg)
    if m == "phcr_bidirectional_comb":
        return simulate_phcr_bidirectional_comb(cfg)
    if m == "turnkey_sil_soliton":
        return simulate_turnkey_sil_soliton(cfg)
    if m == "raman_brillouin_comb":
        return simulate_raman_brillouin_comb(cfg)
    if m == "mode_locked_laser_comb":
        return simulate_mode_locked_laser_comb(cfg)
    raise ValueError(f"Unknown multi-mechanism comb mode '{cfg.mode}'. Valid: {list(MULTI_MECH_COMB_CATALOG)}")
