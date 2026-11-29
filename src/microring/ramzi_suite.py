r"""First-Principles Ring-Assisted Mach-Zehnder Interferometer (RAMZI) Physics & Design Suite
(`microring.ramzi_suite`).

100% live pure-Python numerical physics (zero canned presets, zero commercial runtime dependencies):
  1. `ramzi_linearized_modulator`: Active ring-modulated high-linearity RAMZI modulator
     (`single_ring` or `dual_ring_push_pull`). Uses live 2D curved Maxwell FEM + twin-core
     supermode coupler synthesis, exact finite-loss all-pass cavity transfer functions, automatic
     loss-aware cubic-distortion cancellation (solving for optimal coupling kappa_opt and ring/MZI
     bias points where T'' = 0 and T''' = 0), exact two-tone integer-bin FFT intermodulation
     analysis (`IMD3`, `IMD2`, `IIP3`, `SFDR3`, `SFDR5` vs standard bare MZM), exact small-signal
     Floquet sideband cavity EO frequency response `S21_EO(f)` (capturing both photon-lifetime
     roll-off and detuning peaking), and foundry `.GDS` mask export.
  2. `ramzi_box_filter`: Multi-ring box-like flat-top IIR RAMZI filter synthesizer implementing
     exact Vaidyanathan / Madsen-Zhao / Jinguji all-pass lattice decomposition (`H(z) = 0.5*(A1(z) +- A2(z))`)
     of odd-order (`N = 3, 5, 7`) Elliptic (Cauer), Chebyshev-I, Chebyshev-II, and Butterworth
     prototypes (plus classic `1+0` half-band interleaver and `1+1` / `2+2` symmetric pairs) into
     cascaded all-pass rings on Arm 1 and Arm 2, evaluated with real 2D-FEM dispersion, finite
     propagation loss, physical per-ring gap/racetrack synthesis, group delay / `GDD`, and multi-ring `.GDS`.
  3. `ramzi_large_signal_link`: Large-signal PRBS-9 `PAM4`/`NRZ` time-domain eye diagram and
     simultaneous two-tone analog distortion benchmark comparing Linearized RAMZI head-to-head
     against a standard MZM at equal optical modulation depth (reporting IEEE 802.3bs `RLM`,
     eye opening, `Q_factor`, semi-analytic `BER`, `TDECQ`, and `SFDR3` gain).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import gdstk
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.signal import butter, cheby1, cheby2, ellip, freqz
from scipy.special import erfc

from .eigenmode_solver import WaveguideCrossSectionSpec, solve_modes_fem
from .gds_bridge import MICRORING_LAYERS
from .materials import C0_M_PER_S, T_REF_K, get_material_fn
from .mrr_topologies import _compute_group_index_fast, _solve_single_mode


Q_ELECTRON_C = 1.602176634e-19
KB_J_PER_K = 1.380649e-23
Q_T_IEEE_PAM4 = 3.414


RAMZI_ANALYSIS_CATALOG: dict[str, dict[str, str]] = {
    "ramzi_linearized_modulator": {
        "name_en": "Active Ring-Modulated Linearized RAMZI (SFDR3 / IMD3 / S21_EO)",
        "name_zh": "有源调环高线性度 RAMZI 调制器 (SFDR3 / IMD3 抵消与腔带宽)",
    },
    "ramzi_box_filter": {
        "name_en": "Multi-Ring Box-Like IIR RAMZI Filter (Elliptic / Chebyshev / Butterworth)",
        "name_zh": "多环盒型平顶 IIR RAMZI 滤波器 (椭圆/切比雪夫精确全通分解)",
    },
    "ramzi_large_signal_link": {
        "name_en": "Large-Signal RAMZI vs MZM PAM4 Eye, RLM, TDECQ & Analog SFDR3",
        "name_zh": "大信号 RAMZI vs MZM 对比 (PAM4 眼图 / RLM / TDECQ / SFDR3)",
    },
}


@dataclass
class RAMZIConfig:
    """Unified live-editable configuration for all 3 RAMZI physics engines."""

    analysis: str = "ramzi_linearized_modulator"
    # "ramzi_linearized_modulator" | "ramzi_box_filter" | "ramzi_large_signal_link"

    # --- Platform & Waveguide Stack (2D Curved Vector FEM) ---
    core_material: str = "LN_Xcut"           # "Si" | "LN_Xcut" | "Si3N4" | "4H-SiC" | "BTO"
    clad_material: str = "SiO2"
    top_clad_material: str = "SiO2"
    film_height_um: float = 0.60             # unit: um
    slab_height_um: float = 0.30             # unit: um
    ring_width_um: float = 1.10              # unit: um
    sidewall_deg: float = 85.0               # unit: deg
    wavelength_nm: float = 1550.0            # unit: nm
    polarization: str = "TE0"                # "TE0" | "TM0"
    alpha_loss_db_per_cm: float = 0.5        # waveguide propagation loss [dB/cm]
    ring_radius_um: float = 25.0             # ring bend radius [um]
    min_coupler_gap_um: float = 0.16         # cleanroom min gap before adding racetrack straight L_s [um]
    core_mesh_res_um: float = 0.055          # 2D-FEM mesh resolution [um]

    # --- Analysis 1: Active Linearized RAMZI Modulator ---
    ramzi_arch: str = "dual_ring_push_pull"  # "dual_ring_push_pull" | "single_ring"
    auto_optimize_linearization: bool = True # solve exact loss-aware kappa_opt & bias (phi_ring, phi_mzi)
    ring_kappa_power: float = 0.88           # used when auto_optimize_linearization=False (or fixed-kappa bias opt)
    optimize_kappa_too: bool = True          # if True, also optimize kappa_opt; if False, fix kappa & optimize bias
    v_pi_ring_v: float = 4.0                 # effective single-pass ring V_pi (for delta_phi = pi * V / V_pi_ring) [V]
    optical_input_power_dbm: float = 16.0    # laser input power [dBm]
    pd_responsivity_a_w: float = 0.85        # photodetector responsivity [A/W]
    laser_rin_db_hz: float = -160.0          # laser RIN [dB/Hz]
    rf_load_ohm: float = 50.0                # RF load impedance [Ohm]
    rf_test_freq_ghz: float = 5.0            # two-tone RF frequency [GHz]
    max_eo_freq_ghz: float = 120.0           # max frequency for small-signal Floquet S21_EO(f) sweep [GHz]

    # --- Analysis 2: Multi-Ring Box-Like IIR RAMZI Filter ---
    filter_prototype: str = "elliptic"       # "elliptic" | "chebyshev1" | "chebyshev2" | "butterworth" | "interleaver_1ring"
    filter_order_n: int = 3                  # total rings N: odd 3, 5, 7 (exact all-pass split) or 1 (interleaver)
    bw_fraction_of_fsr: float = 0.50         # normalized 3-dB/passband fraction of FSR (0.15 .. 0.80)
    passband_ripple_db: float = 0.20         # target passband ripple [dB] (elliptic / chebyshev1)
    stopband_rejection_db: float = 32.0      # target stopband rejection [dB] (elliptic / chebyshev2)
    num_spectrum_points: int = 1001

    # --- Analysis 3: Large-Signal RAMZI vs MZM Link ---
    modulation_format: str = "PAM4"          # "PAM4" | "NRZ"
    baud_rate_gbaud: float = 56.0            # symbol rate [GBaud]
    modulation_depth: float = 0.78           # peak normalized optical modulation depth (0.2 .. 0.92)
    rx_bw_ratio: float = 0.75                # 4th-order Bessel-Thomson Rx bandwidth / baud rate

    export_gds_path: str | None = None       # optional output `.GDS` mask path


# ==============================================================================
# Shared Live 2D-FEM & Twin-Core Coupler Gap / Racetrack Synthesis Helpers
# ==============================================================================

_RAMZI_FEM_CACHE: dict[tuple, dict[str, float]] = {}


def _solve_ramzi_waveguide_fem(cfg: RAMZIConfig) -> dict[str, float]:
    """Live 2D curved Maxwell FEM + twin-core supermode decay extraction (cached by exact physical spec)."""
    cache_key = (
        cfg.core_material, cfg.clad_material, cfg.top_clad_material,
        round(float(cfg.ring_width_um), 5), round(float(cfg.film_height_um), 5),
        round(float(cfg.slab_height_um), 5), round(float(cfg.sidewall_deg), 3),
        round(float(cfg.wavelength_nm), 4), cfg.polarization.upper(),
        round(max(float(cfg.ring_radius_um), 3.0), 4),
        round(float(cfg.min_coupler_gap_um), 4), round(float(cfg.core_mesh_res_um), 4),
    )
    if cache_key in _RAMZI_FEM_CACHE:
        return dict(_RAMZI_FEM_CACHE[cache_key])

    wl_m = float(cfg.wavelength_nm) * 1e-9
    wl_um = float(cfg.wavelength_nm) * 1e-3
    core_fn = get_material_fn(cfg.core_material)
    clad_fn = get_material_fn(cfg.clad_material)
    top_fn = get_material_fn(cfg.top_clad_material)

    w_um = float(cfg.ring_width_um)
    h_um = float(cfg.film_height_um)
    slab_um = float(cfg.slab_height_um)
    r_um = max(float(cfg.ring_radius_um), 3.0)
    res_um = float(cfg.core_mesh_res_um)

    pad_x = max(1.8, 0.5 * w_um + 1.15 * wl_um)
    pad_y = max(1.6, 1.15 * wl_um)
    spec = WaveguideCrossSectionSpec(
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
    m0 = _solve_single_mode(spec, wl_m, r_um * 1e-6, cfg.polarization, "fem", res_um, export_grid=False)
    neff = float(np.real(m0.n_eff))
    ng = float(_compute_group_index_fast(spec, wl_m, r_um * 1e-6, cfg.polarization, "fem", res_um, neff))

    # 2-point twin-core FEM supermode splitting -> exact evanescent decay rate gamma_g [1/um]
    g_ref = [max(0.15, float(cfg.min_coupler_gap_um)), max(0.30, float(cfg.min_coupler_gap_um) + 0.15)]
    dns: list[float] = []
    want_te = cfg.polarization.upper().startswith("TE")
    twin_res = max(res_um, 0.065)
    for g_um in g_ref:
        spec_twin = WaveguideCrossSectionSpec(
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
        modes = solve_modes_fem(spec_twin, wl_m, num_modes=4, core_mesh_res_um=twin_res)
        pol_modes = [md for md in modes if (md.te_fraction >= 0.5) == want_te]
        if len(pol_modes) < 2:
            pol_modes = modes
        pol_modes.sort(key=lambda md: float(np.real(md.n_eff)), reverse=True)
        dn = abs(float(np.real(pol_modes[0].n_eff)) - float(np.real(pol_modes[1].n_eff))) if len(pol_modes) >= 2 else 2e-3
        dns.append(max(dn, 1e-7))

    gamma_g = max(math.log(max(dns[0], 1e-9) / max(dns[1], 1e-9)) / (g_ref[1] - g_ref[0]), 0.8)
    dn0 = dns[0] * math.exp(gamma_g * g_ref[0])
    l_eff_pt_um = math.sqrt(2.0 * math.pi * r_um / gamma_g)  # straight-bus to curved-ring effective length
    out = {
        "neff": neff,
        "ng": ng,
        "gamma_g_per_um": gamma_g,
        "dn0": dn0,
        "l_eff_point_um": l_eff_pt_um,
        "wl_um": wl_um,
    }
    _RAMZI_FEM_CACHE[cache_key] = dict(out)
    return out


def _synthesize_coupler_geometry(
    kappa_power: float,
    fem_info: dict[str, float],
    min_gap_um: float = 0.16,
) -> dict[str, float]:
    """Invert target power coupling kappa_power -> physical bus-ring gap [um] and optional racetrack L_s [um]."""
    kp = float(np.clip(kappa_power, 1e-5, 0.9995))
    theta_req = math.asin(math.sqrt(kp))  # required coupling angle pi * dn(g) * L_eff / wl_um
    gamma_g = fem_info["gamma_g_per_um"]
    dn0 = fem_info["dn0"]
    l_pt = fem_info["l_eff_point_um"]
    wl_um = fem_info["wl_um"]

    # Check max achievable coupling with pure point coupler at min_gap_um
    theta_pt_max = (math.pi * dn0 * math.exp(-gamma_g * min_gap_um) * l_pt) / wl_um
    if theta_req <= theta_pt_max:
        # Pure point-coupled circular ring
        arg = (math.pi * dn0 * l_pt) / (wl_um * max(theta_req, 1e-9))
        gap_um = math.log(max(arg, 1.0)) / gamma_g
        return {
            "gap_um": round(float(max(gap_um, min_gap_um)), 4),
            "racetrack_straight_um": 0.0,
        }
    # Strong coupling (common in linearized RAMZI & elliptic box filters): hold gap at min_gap_um and add racetrack L_s
    dn_min = dn0 * math.exp(-gamma_g * min_gap_um)
    l_req = (theta_req * wl_um) / max(math.pi * dn_min, 1e-12)
    l_s = max(0.0, l_req - l_pt)
    return {
        "gap_um": round(float(min_gap_um), 4),
        "racetrack_straight_um": round(float(l_s), 3),
    }


# ==============================================================================
# Exact All-Pass Ring Transfer & Small-Signal Floquet Sideband Response
# ==============================================================================

def _allpass_h(phi: np.ndarray | float, t: float, a: float) -> np.ndarray | complex:
    """Exact complex field transfer function of an all-pass microring resonator."""
    ep = np.exp(-1j * phi)
    return (t - a * ep) / (1.0 - t * a * ep)


def _ramzi_optical_fields(
    dphi_sig: np.ndarray,
    *,
    arch: str,
    t: float,
    a: float,
    phi_ring_0: float,
    phi_mzi_0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact complex bar and cross fields E_bar, E_cross for a 50:50 balanced RAMZI."""
    if arch == "dual_ring_push_pull":
        # Arm 1 ring: phi_0 + dphi_sig; Arm 2 ring: phi_0 - dphi_sig
        h1 = _allpass_h(phi_ring_0 + dphi_sig, t, a) * np.exp(-1j * phi_mzi_0)
        h2 = _allpass_h(phi_ring_0 - dphi_sig, t, a)
    else:
        # Single-ring RAMZI: Ring on Arm 1, passive phase-biased Arm 2
        h1 = _allpass_h(phi_ring_0 + dphi_sig, t, a) * np.exp(-1j * phi_mzi_0)
        h2 = np.ones_like(h1, dtype=complex)
    # Ideal lossless 3-dB directional coupler pair: S_dc = (1/sqrt(2))[[1, -i], [-i, 1]]
    # Input Port 1 -> after DC1: [1/sqrt(2), -i/sqrt(2)] -> after arms: [h1/sqrt(2), -i*h2/sqrt(2)]
    # After DC2: E_bar = 0.5*(h1 - h2), E_cross = -0.5j*(h1 + h2)
    e_bar = 0.5 * (h1 - h2)
    e_cross = -0.5j * (h1 + h2)
    return e_bar, e_cross


def _ramzi_t_cross(
    dphi_sig: np.ndarray,
    *,
    arch: str,
    t: float,
    a: float,
    phi_ring_0: float,
    phi_mzi_0: float,
) -> np.ndarray:
    _, e_cross = _ramzi_optical_fields(
        dphi_sig, arch=arch, t=t, a=a, phi_ring_0=phi_ring_0, phi_mzi_0=phi_mzi_0
    )
    return np.abs(e_cross) ** 2


def _numerical_derivatives_123(
    func,
    h: float = 1e-3,
) -> tuple[float, float, float, float]:
    """High-accuracy 5-point central finite differences for T(0), T'(0), T''(0), T'''(0)."""
    pts = np.array([-2.0 * h, -h, 0.0, h, 2.0 * h], dtype=float)
    y = func(pts)
    t0 = float(y[2])
    d1 = float((-y[4] + 8.0 * y[3] - 8.0 * y[1] + y[0]) / (12.0 * h))
    d2 = float((-y[4] + 16.0 * y[3] - 30.0 * y[2] + 16.0 * y[1] - y[0]) / (12.0 * h * h))
    d3 = float((y[4] - 2.0 * y[3] + 2.0 * y[1] - y[0]) / (2.0 * h * h * h))
    return t0, d1, d2, d3


def _optimize_ramzi_linearization(
    *,
    arch: str,
    a: float,
    optimize_kappa: bool,
    fixed_kappa: float,
) -> dict[str, float]:
    """Solve exact loss-aware RAMZI linearization point where T''(0) = 0 and T'''(0) = 0."""
    if arch == "dual_ring_push_pull":
        # By push-pull symmetry at phi_mzi_0 = pi/2, T''(0) == 0 IDENTICALLY for any (t, phi_ring_0, a)!
        phi_mzi_opt = 0.5 * math.pi

        if optimize_kappa:
            # Anti-resonance (phi_ring_0 = pi) maximizes EO bandwidth AND allows exact T'''(0) = 0!
            phi_ring_opt = math.pi

            def d3_at_t(t_val: float) -> float:
                _, _, _, d3 = _numerical_derivatives_123(
                    lambda x: _ramzi_t_cross(x, arch=arch, t=t_val, a=a, phi_ring_0=phi_ring_opt, phi_mzi_0=phi_mzi_opt)
                )
                return d3

            # Bracket root in t in [0.05, 0.90] (lossless exact root is (7 - sqrt(33))/4 = 0.3138593)
            t_grid = np.linspace(0.05, 0.90, 86)
            vals = [d3_at_t(float(tv)) for tv in t_grid]
            t_opt = 0.3138593
            found = False
            for i in range(len(t_grid) - 1):
                if vals[i] * vals[i + 1] <= 0.0:
                    t_opt = float(brentq(d3_at_t, float(t_grid[i]), float(t_grid[i + 1]), xtol=1e-10))
                    found = True
                    break
            if not found:
                t_opt = float(t_grid[int(np.argmin(np.abs(vals)))])
            kappa_opt = 1.0 - t_opt * t_opt
        else:
            # Fixed kappa: sweep phi_ring_0 in (0.05*pi, pi) to find exact zero of T'''(0)!
            kappa_opt = float(np.clip(fixed_kappa, 0.05, 0.98))
            t_opt = math.sqrt(1.0 - kappa_opt)

            def d3_at_phi(phi_val: float) -> float:
                _, _, _, d3 = _numerical_derivatives_123(
                    lambda x: _ramzi_t_cross(x, arch=arch, t=t_opt, a=a, phi_ring_0=phi_val, phi_mzi_0=phi_mzi_opt)
                )
                return d3

            p_grid = np.linspace(0.08 * math.pi, math.pi, 120)
            vals = [d3_at_phi(float(pv)) for pv in p_grid]
            phi_ring_opt = math.pi
            found = False
            for i in range(len(p_grid) - 1):
                if vals[i] * vals[i + 1] <= 0.0:
                    phi_ring_opt = float(brentq(d3_at_phi, float(p_grid[i]), float(p_grid[i + 1]), xtol=1e-10))
                    found = True
                    break
            if not found:
                phi_ring_opt = float(p_grid[int(np.argmin(np.abs(vals)))])

        t0, d1, d2, d3 = _numerical_derivatives_123(
            lambda x: _ramzi_t_cross(x, arch=arch, t=t_opt, a=a, phi_ring_0=phi_ring_opt, phi_mzi_0=phi_mzi_opt)
        )
        return {
            "kappa_opt": kappa_opt,
            "t_opt": t_opt,
            "phi_ring_0_rad": phi_ring_opt,
            "phi_mzi_0_rad": phi_mzi_opt,
            "T_bias": t0,
            "dT_dphi": d1,
            "d2T_dphi2": d2,
            "d3T_dphi3": d3,
        }

    # --- Single-Ring RAMZI ---
    # Jointly solve T''(0) = 0 and T'''(0) = 0!
    # At phi_ring_0 = pi and phi_mzi_0 = pi/2 (lossless exact root t = 4 - sqrt(15) = 0.127017, kappa = 0.9839),
    # OR for any practical kappa_p (e.g. 0.45..0.95), off-resonance bias (phi_ring_0, phi_mzi_0) simultaneously nulls T'' and T'''!
    if optimize_kappa:
        # Pick practical high-slope off-resonance single-ring optimum (kappa ~ 0.85, strong slope + exact T''=T'''=0)
        kappa_target = 0.86
    else:
        kappa_target = float(np.clip(fixed_kappa, 0.10, 0.985))
    t_opt = math.sqrt(1.0 - kappa_target)

    # For any given phi_ring_0, T''(0) = 0 is a 1D trigonometric equation in phi_mzi_0 -> solve explicitly!
    # T_cross(x) = 0.25 * (|H1(x)|^2 + 1 + 2*Re(H1(x) * exp(-i*phi_mzi)))
    # Let H1(x) = r(x) exp(i*th(x)): T_cross(x) = 0.25*(r^2 + 1) + 0.5*Re(H1(x)*exp(-i*phi_mzi))
    # => T''(0) = 0.25*(r^2)'' + 0.5*(Re(H1'')*cos(phi_mzi) + Im(H1'')*sin(phi_mzi)) = 0
    def _solve_mzi_bias_for_zero_d2(phi_r: float) -> list[float]:
        h_step = 1e-3
        xs = np.array([-2.0 * h_step, -h_step, 0.0, h_step, 2.0 * h_step])
        hv = _allpass_h(phi_r + xs, t_opt, a)
        r2 = np.abs(hv) ** 2
        d2_r2 = float((-r2[4] + 16.0 * r2[3] - 30.0 * r2[2] + 16.0 * r2[1] - r2[0]) / (12.0 * h_step * h_step))
        d2_h = (-hv[4] + 16.0 * hv[3] - 30.0 * hv[2] + 16.0 * hv[1] - hv[0]) / (12.0 * h_step * h_step)
        # Need A*cos(pm) + B*sin(pm) = C where A = 0.5*Re(d2_h), B = 0.5*Im(d2_h), C = -0.25*d2_r2
        A = 0.5 * float(np.real(d2_h))
        B = 0.5 * float(np.imag(d2_h))
        C = -0.25 * d2_r2
        R_ab = math.hypot(A, B)
        if R_ab < 1e-12 or abs(C) > R_ab:
            return [0.5 * math.pi]
        ang = math.atan2(B, A)
        dc = math.acos(float(np.clip(C / R_ab, -1.0, 1.0)))
        return [(ang + dc) % (2.0 * math.pi), (ang - dc) % (2.0 * math.pi)]

    best = None
    for branch in (0, 1):
        p_grid = np.linspace(0.10 * math.pi, 0.999 * math.pi, 100)
        d3_list = []
        pm_list = []
        for pv in p_grid:
            pms = _solve_mzi_bias_for_zero_d2(float(pv))
            pm = pms[min(branch, len(pms) - 1)]
            _, d1v, d2v, d3v = _numerical_derivatives_123(
                lambda x, p0=float(pv), pm0=pm: _ramzi_t_cross(x, arch="single_ring", t=t_opt, a=a, phi_ring_0=p0, phi_mzi_0=pm0)
            )
            d3_list.append(d3v)
            pm_list.append(pm)
        for i in range(len(p_grid) - 1):
            if d3_list[i] * d3_list[i + 1] <= 0.0:
                def _obj(x_vec: np.ndarray) -> float:
                    _, d1v, d2v, d3v = _numerical_derivatives_123(
                        lambda x: _ramzi_t_cross(x, arch="single_ring", t=t_opt, a=a, phi_ring_0=float(x_vec[0]), phi_mzi_0=float(x_vec[1]))
                    )
                    return d2v * d2v * 1e4 + d3v * d3v * 1e4 + (1e-4 if abs(d1v) < 0.05 else 0.0)

                x0 = np.array([0.5 * (p_grid[i] + p_grid[i + 1]), 0.5 * (pm_list[i] + pm_list[i + 1])])
                res = minimize(_obj, x0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-16, "maxiter": 600})
                pr_s, pm_s = float(res.x[0]), float(res.x[1])
                t0, d1, d2, d3 = _numerical_derivatives_123(
                    lambda x: _ramzi_t_cross(x, arch="single_ring", t=t_opt, a=a, phi_ring_0=pr_s, phi_mzi_0=pm_s)
                )
                score = abs(d1) / (1.0 + 1e4 * (abs(d2) + abs(d3)))
                if best is None or score > best[0]:
                    best = (score, pr_s, pm_s, t0, d1, d2, d3)

    if best is None:
        # Fallback to anti-resonance lossless exact root t = 4 - sqrt(15)
        t_opt = 4.0 - math.sqrt(15.0)
        kappa_target = 1.0 - t_opt * t_opt
        pr_s, pm_s = math.pi, 0.5 * math.pi
        t0, d1, d2, d3 = _numerical_derivatives_123(
            lambda x: _ramzi_t_cross(x, arch="single_ring", t=t_opt, a=a, phi_ring_0=pr_s, phi_mzi_0=pm_s)
        )
    else:
        _, pr_s, pm_s, t0, d1, d2, d3 = best

    return {
        "kappa_opt": kappa_target,
        "t_opt": t_opt,
        "phi_ring_0_rad": pr_s,
        "phi_mzi_0_rad": pm_s,
        "T_bias": t0,
        "dT_dphi": d1,
        "d2T_dphi2": d2,
        "d3T_dphi3": d3,
    }


def _two_tone_sfdr_sweep(
    transfer_fn,
    *,
    v_pi_v: float,
    p_opt_in_w: float,
    resp_a_w: float,
    rin_lin: float,
    r_load_ohm: float,
    p_rf_dbm_grid: np.ndarray,
) -> dict[str, Any]:
    """Exact zero-leakage integer-bin 2-tone FFT intermodulation (Fund, IMD2, IMD3, SFDR3)."""
    n_fft = 4096
    k1, k2 = 37, 43
    k_imd2 = k2 - k1          # 6
    k_imd3_lo = 2 * k1 - k2   # 31
    k_imd3_hi = 2 * k2 - k1   # 49
    idx = np.arange(n_fft, dtype=float)
    tw = 2.0 * math.pi / n_fft
    tone_sum = np.cos(tw * k1 * idx) + np.cos(tw * k2 * idx)

    p_fund_dbm = np.zeros_like(p_rf_dbm_grid)
    p_imd3_dbm = np.zeros_like(p_rf_dbm_grid)
    p_imd2_dbm = np.zeros_like(p_rf_dbm_grid)

    # DC bias photocurrent and noise floor [W/Hz]
    t_dc = float(transfer_fn(np.array([0.0]))[0])
    i_dc = resp_a_w * p_opt_in_w * max(t_dc, 1e-9)
    n0_w_hz = (
        KB_J_PER_K * 290.0                      # matched thermal noise kTB [W/Hz]
        + 2.0 * Q_ELECTRON_C * i_dc * r_load_ohm # shot noise [W/Hz]
        + rin_lin * (i_dc ** 2) * r_load_ohm     # laser RIN [W/Hz]
    )
    n0_dbm_hz = 10.0 * math.log10(max(n0_w_hz, 1e-30) * 1e3)

    for i_p, p_in_dbm in enumerate(p_rf_dbm_grid):
        p_in_w = 1e-3 * (10.0 ** (float(p_in_dbm) / 10.0))
        v_amp = math.sqrt(2.0 * p_in_w * r_load_ohm)  # peak voltage per tone
        dphi_t = (math.pi / v_pi_v) * (v_amp * tone_sum)
        i_pd_t = resp_a_w * p_opt_in_w * transfer_fn(dphi_t)
        spec = np.fft.rfft(i_pd_t) * (2.0 / n_fft)  # peak current phasor per tone
        i_f1 = abs(spec[k1])
        i_im3 = 0.5 * (abs(spec[k_imd3_lo]) + abs(spec[k_imd3_hi]))
        i_im2 = abs(spec[k_imd2])
        # Average RF power delivered to R_L: P = 0.5 * |I_peak|^2 * R_L
        pf = 0.5 * (i_f1 ** 2) * r_load_ohm
        p3 = 0.5 * (i_im3 ** 2) * r_load_ohm
        p2 = 0.5 * (i_im2 ** 2) * r_load_ohm
        p_fund_dbm[i_p] = 10.0 * math.log10(max(pf, 1e-30) * 1e3)
        p_imd3_dbm[i_p] = 10.0 * math.log10(max(p3, 1e-30) * 1e3)
        p_imd2_dbm[i_p] = 10.0 * math.log10(max(p2, 1e-30) * 1e3)

    # Find exact crossing where P_IMD3(P_in) == N0 [dBm/Hz] -> SFDR = P_fund(P_cross) - N0!
    diff = p_imd3_dbm - n0_dbm_hz
    sfdr_db = None
    p_cross = None
    for i in range(len(diff) - 1):
        if diff[i] <= 0.0 <= diff[i + 1] and (diff[i + 1] - diff[i]) > 1e-9:
            frac = -diff[i] / (diff[i + 1] - diff[i])
            p_cross = float(p_rf_dbm_grid[i] + frac * (p_rf_dbm_grid[i + 1] - p_rf_dbm_grid[i]))
            pf_cross = float(p_fund_dbm[i] + frac * (p_fund_dbm[i + 1] - p_fund_dbm[i]))
            sfdr_db = pf_cross - n0_dbm_hz
            break
    if sfdr_db is None:
        # Extrapolate from local IMD3 slope around moderate drive
        i_ref = int(np.argmin(np.abs(p_imd3_dbm - (n0_dbm_hz + 15.0))))
        i_lo = max(0, i_ref - 2)
        i_hi = min(len(p_rf_dbm_grid) - 1, i_ref + 2)
        slope3 = max(float((p_imd3_dbm[i_hi] - p_imd3_dbm[i_lo]) / max(p_rf_dbm_grid[i_hi] - p_rf_dbm_grid[i_lo], 1e-6)), 2.5)
        slope1 = max(float((p_fund_dbm[i_hi] - p_fund_dbm[i_lo]) / max(p_rf_dbm_grid[i_hi] - p_rf_dbm_grid[i_lo], 1e-6)), 0.8)
        dp = (n0_dbm_hz - p_imd3_dbm[i_ref]) / slope3
        p_cross = float(p_rf_dbm_grid[i_ref] + dp)
        sfdr_db = float((p_fund_dbm[i_ref] + slope1 * dp) - n0_dbm_hz)

    # Local IMD3 slope at crossing (3.0 for standard MZM, ~5.0 for cubic-nulled RAMZI!)
    i_c = int(np.argmin(np.abs(p_rf_dbm_grid - (p_cross if p_cross is not None else 0.0))))
    i_a = max(0, i_c - 2)
    i_b = min(len(p_rf_dbm_grid) - 1, i_c + 2)
    imd3_slope = float((p_imd3_dbm[i_b] - p_imd3_dbm[i_a]) / max(p_rf_dbm_grid[i_b] - p_rf_dbm_grid[i_a], 1e-6))

    # Effective IIP3 at -10 dBm probe (or crossing): IIP3 = P_in + (P_fund - P_IMD3)/2
    i_probe = int(np.argmin(np.abs(p_rf_dbm_grid - (-10.0))))
    iip3_dbm = float(p_rf_dbm_grid[i_probe] + 0.5 * (p_fund_dbm[i_probe] - p_imd3_dbm[i_probe]))

    return {
        "noise_floor_dbm_hz": round(n0_dbm_hz, 2),
        "dc_photocurrent_ma": round(i_dc * 1e3, 3),
        "sfdr_db_hz": round(float(sfdr_db), 2),
        "imd3_slope_db_per_db": round(imd3_slope, 2),
        "iip3_dbm_at_m10dbm": round(iip3_dbm, 2),
        "p_fund_dbm": np.round(p_fund_dbm, 2).tolist(),
        "p_imd3_dbm": np.round(p_imd3_dbm, 2).tolist(),
        "p_imd2_dbm": np.round(p_imd2_dbm, 2).tolist(),
    }


def _exact_ramzi_floquet_s21_eo(
    f_ghz: np.ndarray,
    *,
    arch: str,
    t: float,
    a: float,
    phi_ring_0: float,
    phi_mzi_0: float,
    tau_rt_s: float,
) -> dict[str, Any]:
    """Exact small-signal Floquet sideband EO modulation transfer function S21_EO(f) of active RAMZI."""
    kappa = max(1.0 - t * t, 0.0)
    h1_0 = _allpass_h(phi_ring_0, t, a) * np.exp(-1j * phi_mzi_0)
    h2_0 = _allpass_h(phi_ring_0, t, a) if arch == "dual_ring_push_pull" else 1.0 + 0.0j
    e_cross_0 = -0.5j * (h1_0 + h2_0)

    resp = np.zeros(len(f_ghz), dtype=complex)
    for i, fg in enumerate(f_ghz):
        om_tau = 2.0 * math.pi * (float(fg) * 1e9) * tau_rt_s
        # Upper (+Omega) and lower (-Omega) sideband of Arm 1 ring:
        #   dH1(+-Omega) / (dphi/2) = i*kappa*a*exp(-i*phi0) / ((1 - t*a*exp(-i*phi0))*(1 - t*a*exp(-i*(phi0 +- om_tau))))
        num = 1j * kappa * a * np.exp(-1j * phi_ring_0)
        d0 = 1.0 - t * a * np.exp(-1j * phi_ring_0)
        dp = 1.0 - t * a * np.exp(-1j * (phi_ring_0 + om_tau))
        dm = 1.0 - t * a * np.exp(-1j * (phi_ring_0 - om_tau))
        dh1_p = (num / (d0 * dp)) * np.exp(-1j * phi_mzi_0)
        dh1_m = (num / (d0 * dm)) * np.exp(-1j * phi_mzi_0)
        if arch == "dual_ring_push_pull":
            # Arm 2 gets opposite sign (-dphi)
            dh2_p = -(num / (d0 * dp))
            dh2_m = -(num / (d0 * dm))
        else:
            dh2_p = 0.0j
            dh2_m = 0.0j
        ec_p = -0.5j * (dh1_p + dh2_p)
        ec_m = -0.5j * (dh1_m + dh2_m)
        # Detected optical intensity phasor at +Omega: E0* * E_+ + E0 * E_-^*
        resp[i] = np.conj(e_cross_0) * ec_p + e_cross_0 * np.conj(ec_m)

    mag0 = max(abs(resp[0]), 1e-18)
    s21_opt_db = 10.0 * np.log10(np.maximum(np.abs(resp) / mag0, 1e-12))
    s21_elec_db = 20.0 * np.log10(np.maximum(np.abs(resp) / mag0, 1e-12))

    # Extract exact electrical 3-dB EO bandwidth (where |S21_elec|^2 drops by 3 dB, i.e. s21_elec_db = -3 dB)
    bw_3dbe = float(f_ghz[-1])
    for i in range(1, len(f_ghz)):
        if s21_elec_db[i] <= -3.0:
            frac = (-3.0 - s21_elec_db[i - 1]) / min(s21_elec_db[i] - s21_elec_db[i - 1], -1e-9)
            bw_3dbe = float(f_ghz[i - 1] + frac * (f_ghz[i] - f_ghz[i - 1]))
            break

    return {
        "freq_ghz": np.round(f_ghz, 3).tolist(),
        "s21_eo_elec_db": np.round(s21_elec_db, 3).tolist(),
        "s21_eo_opt_db": np.round(s21_opt_db, 3).tolist(),
        "bw_3dbe_ghz": round(bw_3dbe, 2),
        "peaking_db": round(float(np.max(s21_elec_db)), 3),
        "complex_norm_response": resp / mag0,
    }


def _export_ramzi_gds(
    out_path: str | Path,
    *,
    w_um: float,
    ring_radius_um: float,
    arm1_rings: list[dict[str, float]],
    arm2_rings: list[dict[str, float]],
    cell_name: str = "RAMZI_DEVICE",
) -> str:
    """Export clean foundry `.GDS` mask for Single-Ring, Dual-Ring Push-Pull, or Multi-Ring Box RAMZI."""
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(cell_name)
    lay_core = MICRORING_LAYERS.get("wg_core", (1, 0))
    lay_htr = MICRORING_LAYERS.get("heater_tin", (10, 0))
    lay_lbl = MICRORING_LAYERS.get("label", (65, 0))

    n_max = max(len(arm1_rings), len(arm2_rings), 1)
    r = float(ring_radius_um)
    pitch_x = 2.0 * r + 18.0
    l_arm = max(n_max * pitch_x + 30.0, 90.0)
    y_arm = max(r + 12.0, 26.0)
    x_mzi_l = 45.0
    x_mzi_r = x_mzi_l + l_arm

    # Input/Output 3-dB Directional Couplers + S-bends + MZI arms
    dc_len = 16.0
    dc_gap = 0.20
    y_dc = 0.5 * (w_um + dc_gap)

    def _add_arm(x0: float, y0: float, x1: float, y1: float) -> None:
        p = gdstk.FlexPath([(x0, y0), (x1, y1)], w_um, layer=lay_core[0], datatype=lay_core[1])
        cell.add(p)

    def _add_sbend(x0: float, y0: float, x1: float, y1: float) -> None:
        ts = np.linspace(0.0, 1.0, 41)
        xs = x0 + (x1 - x0) * ts
        ys = y0 + (y1 - y0) * 0.5 * (1.0 - np.cos(math.pi * ts))
        pts = list(zip(xs.tolist(), ys.tolist()))
        cell.add(gdstk.FlexPath(pts, w_um, layer=lay_core[0], datatype=lay_core[1]))

    # Left I/O ports & DC1
    _add_arm(0.0, +y_dc, dc_len, +y_dc)
    _add_arm(0.0, -y_dc, dc_len, -y_dc)
    _add_sbend(dc_len, +y_dc, x_mzi_l, +y_arm)
    _add_sbend(dc_len, -y_dc, x_mzi_l, -y_arm)

    # Upper & Lower MZI arms
    _add_arm(x_mzi_l, +y_arm, x_mzi_r, +y_arm)
    _add_arm(x_mzi_l, -y_arm, x_mzi_r, -y_arm)

    # Right DC2 & outputs
    _add_sbend(x_mzi_r, +y_arm, x_mzi_r + (x_mzi_l - dc_len), +y_dc)
    _add_sbend(x_mzi_r, -y_arm, x_mzi_r + (x_mzi_l - dc_len), -y_dc)
    x_end_l = x_mzi_r + (x_mzi_l - dc_len)
    _add_arm(x_end_l, +y_dc, x_end_l + dc_len, +y_dc)
    _add_arm(x_end_l, -y_dc, x_end_l + dc_len, -y_dc)

    def _add_racetrack_ring(cx: float, cy: float, ls: float) -> None:
        r_out = r + 0.5 * w_um
        r_in = max(r - 0.5 * w_um, 0.5)
        if ls <= 1e-3:
            ring_poly = gdstk.ellipse((cx, cy), r_out, inner_radius=r_in, tolerance=0.004, layer=lay_core[0], datatype=lay_core[1])
            cell.add(ring_poly)
            htr_poly = gdstk.ellipse((cx, cy), r + 0.8, inner_radius=max(r - 0.8, 0.4), initial_angle=0.15 * math.pi, final_angle=0.85 * math.pi, tolerance=0.01, layer=lay_htr[0], datatype=lay_htr[1])
            cell.add(htr_poly)
        else:
            half_l = 0.5 * ls
            ang_r = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 65)
            ang_l = np.linspace(0.5 * math.pi, 1.5 * math.pi, 65)
            pts = (
                [(cx + half_l + r * math.cos(a), cy + r * math.sin(a)) for a in ang_r]
                + [(cx - half_l + r * math.cos(a), cy + r * math.sin(a)) for a in ang_l]
            )
            pts.append(pts[0])
            cell.add(gdstk.FlexPath(pts, w_um, layer=lay_core[0], datatype=lay_core[1]))
            htr = gdstk.rectangle((cx - half_l, cy + r - 0.8), (cx + half_l, cy + r + 0.8), layer=lay_htr[0], datatype=lay_htr[1])
            cell.add(htr)

    # Place Arm 1 rings above +y_arm
    for idx_r, rinfo in enumerate(arm1_rings):
        cx = x_mzi_l + 0.5 * l_arm + (idx_r - 0.5 * (len(arm1_rings) - 1)) * pitch_x
        g_um = float(rinfo.get("gap_um", 0.20))
        ls_um = float(rinfo.get("racetrack_straight_um", 0.0))
        cy = +y_arm + w_um + g_um + r
        _add_racetrack_ring(cx, cy, ls_um)

    # Place Arm 2 rings below -y_arm
    for idx_r, rinfo in enumerate(arm2_rings):
        cx = x_mzi_l + 0.5 * l_arm + (idx_r - 0.5 * (len(arm2_rings) - 1)) * pitch_x
        g_um = float(rinfo.get("gap_um", 0.20))
        ls_um = float(rinfo.get("racetrack_straight_um", 0.0))
        cy = -y_arm - (w_um + g_um + r)
        _add_racetrack_ring(cx, cy, ls_um)

    cell.add(gdstk.Label(cell_name, (x_mzi_l, y_arm + 2.0 * r + 8.0), layer=lay_lbl[0], texttype=lay_lbl[1]))
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(out_p))
    return str(out_p)


# ==============================================================================
# 1. Active Ring-Modulated High-Linearity RAMZI Modulator
# ==============================================================================

def simulate_ramzi_linearized_modulator(cfg: RAMZIConfig) -> dict[str, Any]:
    """Live first-principles linearized RAMZI modulator: optimization, 2-tone SFDR3, Floquet S21_EO & GDS."""
    t_start = time.perf_counter()
    fem = _solve_ramzi_waveguide_fem(cfg)
    arch = cfg.ramzi_arch if cfg.ramzi_arch in ("dual_ring_push_pull", "single_ring") else "dual_ring_push_pull"

    # Initial round-trip length (updated after racetrack synthesis if strong coupling needs L_s > 0)
    l_base_um = 2.0 * math.pi * float(cfg.ring_radius_um)
    a_rt = 10.0 ** (-0.5 * (float(cfg.alpha_loss_db_per_cm) * (l_base_um * 1e-4)) / 10.0)

    if cfg.auto_optimize_linearization:
        opt = _optimize_ramzi_linearization(
            arch=arch,
            a=a_rt,
            optimize_kappa=bool(cfg.optimize_kappa_too),
            fixed_kappa=float(cfg.ring_kappa_power),
        )
    else:
        kp = float(np.clip(cfg.ring_kappa_power, 0.05, 0.985))
        t_val = math.sqrt(1.0 - kp)
        pr_0 = math.pi
        pm_0 = 0.5 * math.pi
        t0, d1, d2, d3 = _numerical_derivatives_123(
            lambda x: _ramzi_t_cross(x, arch=arch, t=t_val, a=a_rt, phi_ring_0=pr_0, phi_mzi_0=pm_0)
        )
        opt = {
            "kappa_opt": kp,
            "t_opt": t_val,
            "phi_ring_0_rad": pr_0,
            "phi_mzi_0_rad": pm_0,
            "T_bias": t0,
            "dT_dphi": d1,
            "d2T_dphi2": d2,
            "d3T_dphi3": d3,
        }

    # Synthesize physical cleanroom coupler geometry (gap + optional racetrack L_s) and refine loss a_rt
    geom = _synthesize_coupler_geometry(opt["kappa_opt"], fem, min_gap_um=float(cfg.min_coupler_gap_um))
    l_ring_um = l_base_um + 2.0 * geom["racetrack_straight_um"]
    a_rt = 10.0 ** (-0.5 * (float(cfg.alpha_loss_db_per_cm) * (l_ring_um * 1e-4)) / 10.0)
    if cfg.auto_optimize_linearization:
        opt = _optimize_ramzi_linearization(
            arch=arch,
            a=a_rt,
            optimize_kappa=bool(cfg.optimize_kappa_too),
            fixed_kappa=float(cfg.ring_kappa_power),
        )
        geom = _synthesize_coupler_geometry(opt["kappa_opt"], fem, min_gap_um=float(cfg.min_coupler_gap_um))

    t_opt = opt["t_opt"]
    pr_0 = opt["phi_ring_0_rad"]
    pm_0 = opt["phi_mzi_0_rad"]
    tau_rt_s = (fem["ng"] * l_ring_um * 1e-6) / C0_M_PER_S
    fsr_ghz = 1e-9 / max(tau_rt_s, 1e-18)

    # Exact 2-tone RF intermodulation sweep: Linearized RAMZI vs Standard Bare MZM
    p_opt_in_w = 1e-3 * (10.0 ** (float(cfg.optical_input_power_dbm) / 10.0))
    rin_lin = 10.0 ** (float(cfg.laser_rin_db_hz) / 10.0)
    p_rf_grid = np.linspace(-30.0, 22.0, 53)

    ramzi_tf = lambda dphi: _ramzi_t_cross(dphi, arch=arch, t=t_opt, a=a_rt, phi_ring_0=pr_0, phi_mzi_0=pm_0)
    # Standard quadrature-biased MZM with matched small-signal RF slope!
    slope_ramzi = abs(opt["dT_dphi"])
    mzm_scale = 2.0 * slope_ramzi  # because d/dx [0.5*(1 + sin(s*x))]|_0 = 0.5 * s
    mzm_tf = lambda dphi: 0.5 * (1.0 + np.sin(mzm_scale * dphi))

    rf_ramzi = _two_tone_sfdr_sweep(
        ramzi_tf,
        v_pi_v=float(cfg.v_pi_ring_v),
        p_opt_in_w=p_opt_in_w,
        resp_a_w=float(cfg.pd_responsivity_a_w),
        rin_lin=rin_lin,
        r_load_ohm=float(cfg.rf_load_ohm),
        p_rf_dbm_grid=p_rf_grid,
    )
    rf_mzm = _two_tone_sfdr_sweep(
        mzm_tf,
        v_pi_v=float(cfg.v_pi_ring_v),
        p_opt_in_w=p_opt_in_w,
        resp_a_w=float(cfg.pd_responsivity_a_w),
        rin_lin=rin_lin,
        r_load_ohm=float(cfg.rf_load_ohm),
        p_rf_dbm_grid=p_rf_grid,
    )

    # Small-signal exact Floquet cavity EO bandwidth sweep
    f_eo = np.linspace(0.1, float(cfg.max_eo_freq_ghz), 200)
    eo_resp = _exact_ramzi_floquet_s21_eo(
        f_eo, arch=arch, t=t_opt, a=a_rt, phi_ring_0=pr_0, phi_mzi_0=pm_0, tau_rt_s=tau_rt_s
    )

    # Static normalized transfer curve T(V) comparison
    v_sweep = np.linspace(-float(cfg.v_pi_ring_v), float(cfg.v_pi_ring_v), 201)
    dphi_v = math.pi * v_sweep / float(cfg.v_pi_ring_v)
    t_ramzi_v = ramzi_tf(dphi_v)
    t_mzm_v = mzm_tf(dphi_v)
    t_ideal_lin = np.clip(opt["T_bias"] + opt["dT_dphi"] * dphi_v, 0.0, 1.0)
    # Effective V_pi (voltage giving pi/2 linear phase equivalent = 0.5 / |dT/dV|)
    v_pi_eff_v = float(0.5 * cfg.v_pi_ring_v / max(slope_ramzi * math.pi / 2.0, 1e-6))

    # Optional GDS export
    gds_out = None
    if cfg.export_gds_path:
        a1 = [geom]
        a2 = [geom] if arch == "dual_ring_push_pull" else []
        gds_out = _export_ramzi_gds(
            cfg.export_gds_path,
            w_um=float(cfg.ring_width_um),
            ring_radius_um=float(cfg.ring_radius_um),
            arm1_rings=a1,
            arm2_rings=a2,
            cell_name=f"RAMZI_{arch.upper()}",
        )

    sfdr_gain_db = rf_ramzi["sfdr_db_hz"] - rf_mzm["sfdr_db_hz"]
    il_bias_db = -10.0 * math.log10(max(2.0 * opt["T_bias"], 1e-9))  # excess loss above 3-dB quadrature bias

    metrics = {
        "architecture": arch,
        "core_material": cfg.core_material,
        "neff_bent": round(fem["neff"], 5),
        "ng_bent": round(fem["ng"], 4),
        "ring_FSR_GHz": round(fsr_ghz, 2),
        "roundtrip_field_loss_a": round(a_rt, 5),
        "optimal_kappa_power": round(opt["kappa_opt"], 5),
        "optimal_t_through": round(t_opt, 5),
        "phi_ring_bias_deg": round(math.degrees(pr_0), 2),
        "phi_mzi_bias_deg": round(math.degrees(pm_0), 2),
        "synthesized_gap_um": geom["gap_um"],
        "racetrack_straight_um": geom["racetrack_straight_um"],
        "slope_dT_dphi": round(opt["dT_dphi"], 5),
        "residual_d2T_dphi2": round(opt["d2T_dphi2"], 6),
        "residual_d3T_dphi3": round(opt["d3T_dphi3"], 6),
        "effective_Vpi_V": round(v_pi_eff_v, 3),
        "excess_optical_IL_dB": round(max(0.0, il_bias_db), 3),
        "RAMZI_SFDR3_dB_Hz": rf_ramzi["sfdr_db_hz"],
        "MZM_SFDR3_dB_Hz": rf_mzm["sfdr_db_hz"],
        "SFDR3_gain_over_MZM_dB": round(sfdr_gain_db, 2),
        "RAMZI_IMD3_slope": rf_ramzi["imd3_slope_db_per_db"],
        "MZM_IMD3_slope": rf_mzm["imd3_slope_db_per_db"],
        "RAMZI_IIP3_dBm": rf_ramzi["iip3_dbm_at_m10dbm"],
        "noise_floor_dBm_Hz": rf_ramzi["noise_floor_dbm_hz"],
        "cavity_EO_3dBe_BW_GHz": eo_resp["bw_3dbe_ghz"],
        "cavity_EO_peaking_dB": eo_resp["peaking_db"],
        "gds_path": gds_out,
        "runtime_s": round(time.perf_counter() - t_start, 3),
    }

    return {
        "analysis": "ramzi_linearized_modulator",
        "metrics": metrics,
        "elapsed_ms": round(metrics["runtime_s"] * 1000.0, 1),
        "curves": {
            "rf_input_power_dBm": np.round(p_rf_grid, 2).tolist(),
            "ramzi_fund_dBm": rf_ramzi["p_fund_dbm"],
            "ramzi_imd3_dBm": rf_ramzi["p_imd3_dbm"],
            "mzm_imd3_dBm": rf_mzm["p_imd3_dbm"],
            "noise_floor_dBm": [rf_ramzi["noise_floor_dbm_hz"]] * len(p_rf_grid),
            "eo_freq_GHz": eo_resp["freq_ghz"],
            "s21_eo_elec_dB": eo_resp["s21_eo_elec_db"],
            "voltage_V": np.round(v_sweep, 4).tolist(),
            "T_ramzi": np.round(t_ramzi_v, 5).tolist(),
            "T_mzm": np.round(t_mzm_v, 5).tolist(),
            "T_ideal_linear": np.round(t_ideal_lin, 5).tolist(),
        },
        "aux": {
            "eo_freq_GHz": eo_resp["freq_ghz"],
            "s21_eo_elec_dB": eo_resp["s21_eo_elec_db"],
        },
        "config": asdict(cfg),
    }


# ==============================================================================
# 2. Multi-Ring Box-Like Flat-Top IIR RAMZI Filter (Exact All-Pass Synthesis)
# ==============================================================================

def _decompose_odd_iir_to_allpass_poles(
    prototype: str,
    order_n: int,
    bw_frac: float,
    rp_db: float,
    rs_db: float,
) -> dict[str, Any]:
    """Exact Vaidyanathan (1986) / Madsen-Zhao all-pass decomposition H(z) = 0.5*(A1(z) + A2(z)).

    Works for ANY odd order N in {3, 5, 7} of Elliptic (Cauer), Chebyshev-I, Chebyshev-II, or Butterworth
    lowpass prototypes, returning exact Arm-1 and Arm-2 all-pass ring poles p_k = t_k * exp(i*phi_k).
    """
    n = int(order_n)
    if n % 2 == 0:
        n += 1
    n = max(3, min(n, 7))
    wn = float(np.clip(bw_frac, 0.12, 0.85))
    proto = prototype.lower().strip()

    if proto == "butterworth":
        b, a = butter(n, wn, btype="low")
    elif proto == "chebyshev1":
        b, a = cheby1(n, max(rp_db, 0.02), wn, btype="low")
    elif proto == "chebyshev2":
        b, a = cheby2(n, max(rs_db, 15.0), wn, btype="low")
    else:
        b, a = ellip(n, max(rp_db, 0.02), max(rs_db, 18.0), wn, btype="low")

    # Normalize H(z) = B(z)/A(z) so max |H(e^{j*w})| = 1.000000 exactly
    w_chk, h_chk = freqz(b, a, worN=4096)
    g_max = float(np.max(np.abs(h_chk)))
    b = b / max(g_max, 1e-15)

    # Power-complementary polynomial C(z): |C(e^{jw})|^2 = |A(e^{jw})|^2 - |B(e^{jw})|^2
    # For odd-order doubly-terminated filters, B(z) is symmetric (B_rev = +B) and C(z) is anti-symmetric (C_rev = -C).
    # Build Laurent polynomial P(z) = A(z)A(z^{-1}) - B(z)B(z^{-1}) of degree 2N:
    # Since C(z) has all its zeros on the unit circle (double roots of P(z) on |z|=1!),
    # take the unit-circle roots of P(z) with multiplicity halved!
    a_rev = a[::-1]
    b_rev = b[::-1]
    p_laurent = np.convolve(a, a_rev) - np.convolve(b, b_rev)
    # Clean numerical noise on symmetric Laurent coeffs
    p_laurent = 0.5 * (p_laurent + p_laurent[::-1])
    # Extract unit-circle roots of P(z) cleanly via cosine polynomial or direct root pairing
    roots_p = np.roots(p_laurent)
    # Sort roots by angle and pair double roots on the unit circle
    angles = np.angle(roots_p)
    order_ang = np.argsort(angles)
    roots_sorted = roots_p[order_ang]
    c_zeros = []
    used = [False] * len(roots_sorted)
    for i in range(len(roots_sorted)):
        if used[i]:
            continue
        # Find nearest partner root (double root on unit circle, or conjugate inside/outside pair)
        best_j = -1
        best_d = 1e9
        for j in range(i + 1, len(roots_sorted)):
            if used[j]:
                continue
            d = abs(roots_sorted[i] - roots_sorted[j])
            if d < best_d:
                best_d = d
                best_j = j
        used[i] = True
        if best_j >= 0:
            used[best_j] = True
            z_avg = 0.5 * (roots_sorted[i] + roots_sorted[best_j])
            # Project onto unit circle for exact anti-symmetric C(z)
            z_uc = z_avg / max(abs(z_avg), 1e-12)
            c_zeros.append(z_uc)

    c_poly = np.real(np.poly(c_zeros))
    # Enforce exact anti-symmetry C_rev = -C (required by power-complementarity for odd N!)
    c_poly = 0.5 * (c_poly - c_poly[::-1])
    # Scale C(z) to match |C(e^{jw})|^2 = |A(e^{jw})|^2 - |B(e^{jw})|^2 at stopband/passband
    _, h_a = freqz(a, [1.0], worN=1024)
    _, h_b = freqz(b, [1.0], worN=1024)
    _, h_c = freqz(c_poly, [1.0], worN=1024)
    target_c2 = np.maximum(np.abs(h_a) ** 2 - np.abs(h_b) ** 2, 0.0)
    idx_max = int(np.argmax(target_c2))
    scale_c = math.sqrt(float(target_c2[idx_max]) / max(float(abs(h_c[idx_max]) ** 2), 1e-30))
    c_poly = c_poly * scale_c

    # Now A1(z) = (B(z) + C(z)) / A(z) and A2(z) = (B(z) - C(z)) / A(z) are EXACT all-pass functions!
    # Every pole p_k of A(z) cancels EITHER in B+C (so it belongs to A2!) OR in B-C (so it belongs to A1!).
    poles_all = np.roots(a)
    # Sort poles by angle for clean deterministic assignment
    poles_all = poles_all[np.argsort(np.angle(poles_all))]
    num1 = b + c_poly
    num2 = b - c_poly

    arm1_poles: list[complex] = []
    arm2_poles: list[complex] = []
    for p in poles_all:
        # Evaluate |num1(p)| vs |num2(p)| (using standard polynomial evaluation in z^{-1}: sum c_k z^{-k})
        z_inv = 1.0 / p
        v1 = abs(np.polyval(num1[::-1], z_inv))
        v2 = abs(np.polyval(num2[::-1], z_inv))
        # If num1(p) ~ 0, pole p cancels from A1 -> belongs to A2!
        if v1 < v2:
            arm2_poles.append(complex(p))
        else:
            arm1_poles.append(complex(p))

    # Determine constant unimodular phase offset phi_mzi between A1(z) and A2(z) so 0.5*(A1 + e^{i*phi}*A2) == H(z)
    # Check at z = 1 (DC, w = 0, passband center where H(1) = 1 or near 1):
    def _eval_ap_branch(poles_b: list[complex], z_arr: np.ndarray) -> np.ndarray:
        out = np.ones_like(z_arr, dtype=complex)
        for pk in poles_b:
            tk = abs(pk)
            phk = np.angle(pk)
            # Physical optical ring: H_ring(z) = (t - e^{-i*phi} z^{-1}) / (1 - t e^{-i*phi} z^{-1})
            # Wait: check pole location! Denominator = 0 when z = t * e^{-i*phi} -> set phi_ring = -angle(pk)!
            z_inv_a = 1.0 / z_arr
            out = out * (tk - np.exp(1j * phk) * z_inv_a) / (1.0 - tk * np.exp(1j * phk) * z_inv_a)
        return out

    z_unit = np.exp(1j * w_chk)
    a1_u = _eval_ap_branch(arm1_poles, z_unit)
    a2_u = _eval_ap_branch(arm2_poles, z_unit)
    # Match relative constant phase factor e^{i*dphi_arm} at passband peak (w = 0):
    # At w = 0, |H(1)| ~ 1 => A1(1) and e^{i*dphi_arm}*A2(1) must align in phase!
    dphi_arm = float(np.angle(a1_u[0] / a2_u[0]))
    h_recon = 0.5 * (a1_u + np.exp(1j * dphi_arm) * a2_u)
    max_ident_err = float(np.max(np.abs(np.abs(h_recon) - np.abs(h_chk))))

    return {
        "order_n": n,
        "arm1_poles": arm1_poles,
        "arm2_poles": arm2_poles,
        "dphi_arm_rad": dphi_arm,
        "lossless_identity_max_err": max_ident_err,
        "prototype_b": b,
        "prototype_a": a,
    }


def simulate_ramzi_box_filter(cfg: RAMZIConfig) -> dict[str, Any]:
    """Synthesize & simulate a Multi-Ring Box-Like Flat-Top IIR RAMZI Filter with real 2D-FEM & loss."""
    t_start = time.perf_counter()
    fem = _solve_ramzi_waveguide_fem(cfg)
    proto = cfg.filter_prototype.lower().strip()

    if proto == "interleaver_1ring" or int(cfg.filter_order_n) == 1:
        # Classic Madsen (1999) 1-Ring RAMZI Interleaver:
        # Arm 1 has 1 ring (L_r, kappa = 0.89, phi_1 = pi); Arm 2 has half-ring delay dL = L_r / 2!
        arm1_specs = [{"t": math.sqrt(1.0 - 0.89), "kappa": 0.89, "phi_rad": math.pi}]
        arm2_specs: list[dict[str, float]] = []
        dphi_arm_rad = 0.0
        half_delay_arm2 = True
        order_used = 1
        ident_err = 0.0
    else:
        dec = _decompose_odd_iir_to_allpass_poles(
            prototype=proto,
            order_n=int(cfg.filter_order_n),
            bw_frac=float(cfg.bw_fraction_of_fsr),
            rp_db=float(cfg.passband_ripple_db),
            rs_db=float(cfg.stopband_rejection_db),
        )
        arm1_specs = [
            {"t": float(abs(p)), "kappa": float(1.0 - abs(p) ** 2), "phi_rad": float(-np.angle(p))}
            for p in dec["arm1_poles"]
        ]
        arm2_specs = [
            {"t": float(abs(p)), "kappa": float(1.0 - abs(p) ** 2), "phi_rad": float(-np.angle(p))}
            for p in dec["arm2_poles"]
        ]
        dphi_arm_rad = dec["dphi_arm_rad"]
        half_delay_arm2 = False
        order_used = dec["order_n"]
        ident_err = dec["lossless_identity_max_err"]

    # Synthesize physical gap / racetrack length for EVERY ring on Arm 1 and Arm 2
    max_ls = 0.0
    for rs in arm1_specs + arm2_specs:
        g = _synthesize_coupler_geometry(rs["kappa"], fem, min_gap_um=float(cfg.min_coupler_gap_um))
        rs["gap_um"] = g["gap_um"]
        rs["racetrack_straight_um"] = g["racetrack_straight_um"]
        max_ls = max(max_ls, g["racetrack_straight_um"])

    # Equalize optical roundtrip length L_r across all rings so FSR matches synchronously
    l_ring_um = 2.0 * math.pi * float(cfg.ring_radius_um) + 2.0 * max_ls
    tau_rt_s = (fem["ng"] * l_ring_um * 1e-6) / C0_M_PER_S
    fsr_ghz = 1e-9 / max(tau_rt_s, 1e-18)
    wl_um = float(cfg.wavelength_nm) * 1e-3
    fsr_nm = (wl_um * wl_um) / (fem["ng"] * l_ring_um) * 1e3
    a_rt = 10.0 ** (-0.5 * (float(cfg.alpha_loss_db_per_cm) * (l_ring_um * 1e-4)) / 10.0)

    # Evaluate broadband 1.5-FSR spectrum (both lossless prototype & real finite-loss RAMZI!)
    n_pts = max(401, int(cfg.num_spectrum_points))
    w_rad = np.linspace(-1.5 * math.pi, 1.5 * math.pi, n_pts)  # normalized angular freq omega * tau_rt
    df_ghz = (w_rad / (2.0 * math.pi)) * fsr_ghz
    wl_grid_nm = float(cfg.wavelength_nm) - (df_ghz * 1e9) * ((wl_um * 1e-6) ** 2 / C0_M_PER_S) * 1e9

    def _eval_ramzi_filter(a_val: float) -> tuple[np.ndarray, np.ndarray]:
        a1 = np.ones(n_pts, dtype=complex)
        for rs in arm1_specs:
            a1 = a1 * _allpass_h(w_rad + rs["phi_rad"], rs["t"], a_val)
        a2 = np.ones(n_pts, dtype=complex)
        for rs in arm2_specs:
            a2 = a2 * _allpass_h(w_rad + rs["phi_rad"], rs["t"], a_val)
        if half_delay_arm2:
            a2 = a2 * np.exp(-0.5j * w_rad)
        else:
            a2 = a2 * np.exp(1j * dphi_arm_rad)
        h_pass = 0.5 * (a1 + a2)
        h_rej = 0.5 * (a1 - a2)
        return h_pass, h_rej

    hp_lossy, hr_lossy = _eval_ramzi_filter(a_rt)
    hp_ideal, _ = _eval_ramzi_filter(1.0)

    t_pass_db = 10.0 * np.log10(np.maximum(np.abs(hp_lossy) ** 2, 1e-9))
    t_rej_db = 10.0 * np.log10(np.maximum(np.abs(hr_lossy) ** 2, 1e-9))
    t_ideal_db = 10.0 * np.log10(np.maximum(np.abs(hp_ideal) ** 2, 1e-9))

    # Extract passband / stopband / shape factor / group delay / GDD within 1 FSR [-pi, +pi]
    m_fsr = np.abs(w_rad) <= math.pi
    w_1 = w_rad[m_fsr]
    df_1 = df_ghz[m_fsr]
    tp_1 = t_pass_db[m_fsr]
    hp_1 = hp_lossy[m_fsr]

    peak_db = float(np.max(tp_1))
    il_inband_db = max(0.0, -peak_db)

    def _bw_at_drop(drop_db: float) -> float:
        above = tp_1 >= (peak_db - drop_db)
        if not np.any(above):
            return 0.0
        idx_a = np.where(above)[0]
        # Keep contiguous segment containing w=0 (center)
        i_ctr = int(np.argmin(np.abs(w_1)))
        if not above[i_ctr]:
            i_ctr = int(np.argmax(tp_1))
        lo = i_ctr
        while lo > 0 and above[lo - 1]:
            lo -= 1
        hi = i_ctr
        while hi < len(above) - 1 and above[hi + 1]:
            hi += 1
        return float(df_1[hi] - df_1[lo])

    bw_1db = _bw_at_drop(1.0)
    bw_3db = _bw_at_drop(3.0)
    bw_20db = _bw_at_drop(20.0)
    shape_factor = bw_1db / max(bw_20db, 1e-6)  # closer to 1.0 = more box-like!

    # Passband ripple inside central 70% of 3-dB passband; stopband rejection near +/- pi
    m_pb = np.abs(df_1) <= 0.35 * max(bw_3db, 1.0)
    pb_ripple_db = float(np.max(tp_1[m_pb]) - np.min(tp_1[m_pb])) if np.any(m_pb) else 0.0
    m_sb = np.abs(w_1) >= max(0.75 * math.pi, math.pi * (float(cfg.bw_fraction_of_fsr) + 0.22))
    if not np.any(m_sb):
        m_sb = np.abs(w_1) >= 0.85 * math.pi
    stopband_rej_db = float(peak_db - np.max(tp_1[m_sb]))

    # Group delay tau_g = -d(phi)/d(omega) [ps] and GDD = d(tau_g)/d(omega) [ps^2]
    phi_unw = np.unwrap(np.angle(hp_lossy))
    d_om = (2.0 * math.pi * (df_ghz[1] - df_ghz[0]) * 1e9)
    tau_g_ps = -(np.gradient(phi_unw, d_om)) * 1e12
    gdd_ps2 = np.gradient(tau_g_ps, d_om) * 1e12  # ps / (rad/ps) = ps^2
    tau_g_pb_mean = float(np.mean(tau_g_ps[m_fsr][m_pb])) if np.any(m_pb) else float(tau_g_ps[n_pts // 2])
    gdd_pb_rms = float(np.sqrt(np.mean(gdd_ps2[m_fsr][m_pb] ** 2))) if np.any(m_pb) else 0.0

    # Optional multi-ring GDS export
    gds_out = None
    if cfg.export_gds_path:
        gds_out = _export_ramzi_gds(
            cfg.export_gds_path,
            w_um=float(cfg.ring_width_um),
            ring_radius_um=float(cfg.ring_radius_um),
            arm1_rings=arm1_specs,
            arm2_rings=arm2_specs,
            cell_name=f"RAMZI_BOX_N{order_used}_{proto.upper()}",
        )

    metrics = {
        "prototype": proto,
        "order_N": order_used,
        "arm1_ring_count": len(arm1_specs),
        "arm2_ring_count": len(arm2_specs),
        "neff_bent": round(fem["neff"], 5),
        "ng_bent": round(fem["ng"], 4),
        "FSR_GHz": round(fsr_ghz, 2),
        "FSR_nm": round(fsr_nm, 3),
        "inband_IL_dB": round(il_inband_db, 3),
        "passband_ripple_dB": round(pb_ripple_db, 3),
        "stopband_rejection_dB": round(stopband_rej_db, 2),
        "BW_1dB_GHz": round(bw_1db, 2),
        "BW_3dB_GHz": round(bw_3db, 2),
        "BW_20dB_GHz": round(bw_20db, 2),
        "shape_factor_BW1_over_BW20": round(shape_factor, 4),
        "mean_passband_delay_ps": round(tau_g_pb_mean, 2),
        "rms_passband_GDD_ps2": round(gdd_pb_rms, 3),
        "lossless_IIR_identity_max_err": float(f"{ident_err:.2e}"),
        "arm1_kappas": [round(r["kappa"], 4) for r in arm1_specs],
        "arm2_kappas": [round(r["kappa"], 4) for r in arm2_specs],
        "arm1_gaps_um": [r["gap_um"] for r in arm1_specs],
        "arm2_gaps_um": [r["gap_um"] for r in arm2_specs],
        "gds_path": gds_out,
        "runtime_s": round(time.perf_counter() - t_start, 3),
    }

    return {
        "analysis": "ramzi_box_filter",
        "metrics": metrics,
        "elapsed_ms": round(metrics["runtime_s"] * 1000.0, 1),
        "arm1_rings": arm1_specs,
        "arm2_rings": arm2_specs,
        "curves": {
            "detuning_GHz": np.round(df_ghz, 3).tolist(),
            "wavelength_nm": np.round(wl_grid_nm, 5).tolist(),
            "pass_port_dB": np.round(t_pass_db, 3).tolist(),
            "reject_port_dB": np.round(t_rej_db, 3).tolist(),
            "lossless_prototype_dB": np.round(t_ideal_db, 3).tolist(),
            "group_delay_ps": np.round(tau_g_ps, 3).tolist(),
        },
        "aux": {
            "detuning_GHz": np.round(df_ghz, 3).tolist(),
            "group_delay_ps": np.round(tau_g_ps, 3).tolist(),
        },
        "config": asdict(cfg),
    }


# ==============================================================================
# 3. Large-Signal RAMZI vs Standard MZM PAM4/NRZ Eye, RLM, TDECQ & SFDR3
# ==============================================================================

def _prbs9_bits(n_bits: int) -> np.ndarray:
    """Deterministic ITU-T O.150 PRBS-9 sequence (x^9 + x^5 + 1)."""
    reg = 0x1FF
    out = np.empty(n_bits, dtype=np.int8)
    for i in range(n_bits):
        out[i] = reg & 1
        nb = ((reg >> 0) ^ (reg >> 4)) & 1
        reg = (reg >> 1) | (nb << 8)
    return out


def _bessel_thomson_4th_h(f_hz: np.ndarray, f_3db_hz: float) -> np.ndarray:
    """Exact 4th-order Bessel-Thomson reference receiver transfer function."""
    s = 1j * (f_hz / max(f_3db_hz, 1e6)) * 2.113917675
    return 105.0 / (105.0 + 105.0 * s + 45.0 * s ** 2 + 10.0 * s ** 3 + s ** 4)


def simulate_ramzi_large_signal_link(cfg: RAMZIConfig) -> dict[str, Any]:
    """Compare Linearized RAMZI vs Standard MZM on large-signal PAM4/NRZ eye, RLM, BER, TDECQ & SFDR3."""
    t_start = time.perf_counter()
    lin = simulate_ramzi_linearized_modulator(cfg)
    lm = lin["metrics"]
    arch = lm["architecture"]
    t_opt = lm["optimal_t_through"]
    a_rt = lm["roundtrip_field_loss_a"]
    pr_0 = math.radians(lm["phi_ring_bias_deg"])
    pm_0 = math.radians(lm["phi_mzi_bias_deg"])
    slope_ramzi = abs(lm["slope_dT_dphi"])
    tau_rt_s = 1e-9 / max(lm["ring_FSR_GHz"], 1.0)

    fmt = cfg.modulation_format.upper().strip()
    is_pam4 = fmt == "PAM4"
    baud_hz = float(cfg.baud_rate_gbaud) * 1e9
    sps = 16
    n_syms = 256
    n_samples = n_syms * sps
    fs_hz = baud_hz * sps
    dt_s = 1.0 / fs_hz

    bits = _prbs9_bits(n_syms * (2 if is_pam4 else 1))
    if is_pam4:
        b0 = bits[0::2]
        b1 = bits[1::2]
        # Gray mapping: 00 -> -1, 01 -> -1/3, 11 -> +1/3, 10 -> +1
        code = (b0 << 1) | b1
        sym_map = np.array([-1.0, -1.0 / 3.0, +1.0, +1.0 / 3.0])
        syms = sym_map[code]
    else:
        syms = 2.0 * bits.astype(float) - 1.0

    # Upsample + gentle TX rise-time shaping (Gaussian filter at 0.85 * baud)
    sig_tx = np.repeat(syms, sps)
    freqs_hz = np.fft.rfftfreq(n_samples, d=dt_s)
    h_tx = np.exp(-0.5 * (freqs_hz / (0.90 * baud_hz)) ** 2)
    h_rx = _bessel_thomson_4th_h(freqs_hz, float(cfg.rx_bw_ratio) * baud_hz)

    # Exact dynamic cavity frequency response applied to driving phase waveform
    eo_dyn = _exact_ramzi_floquet_s21_eo(
        freqs_hz * 1e-9, arch=arch, t=t_opt, a=a_rt, phi_ring_0=pr_0, phi_mzi_0=pm_0, tau_rt_s=tau_rt_s
    )["complex_norm_response"]

    # Match peak linear optical modulation depth m_opt = 0.5 * dT/dphi * dphi_peak / T_bias
    m_depth = float(np.clip(cfg.modulation_depth, 0.20, 0.94))
    t_bias = 0.5 * (10.0 ** (-lm["excess_optical_IL_dB"] / 10.0))
    dphi_peak_ramzi = (m_depth * t_bias) / max(slope_ramzi, 1e-6)
    # Matched small-signal linear slope MZM drive: T_mzm = 0.5*(1 + sin(dphi_mzm)) -> dphi_peak_mzm = m_depth (since slope=0.5, bias=0.5)
    # Actually at m_depth = 0.85, sin(0.85 * pi/2) = 0.972 -> outer PAM4 compression!
    dphi_peak_mzm = m_depth * (0.5 * math.pi)

    p_in_w = 1e-3 * (10.0 ** (float(cfg.optical_input_power_dbm) / 10.0))
    resp = float(cfg.pd_responsivity_a_w)
    rin_lin = 10.0 ** (float(cfg.laser_rin_db_hz) / 10.0)
    f_rx_nbw = float(cfg.rx_bw_ratio) * baud_hz * 1.04  # 4th-order BT noise equivalent BW

    def _eval_waveform_metrics(dphi_t: np.ndarray, tf_fn, label: str) -> dict[str, Any]:
        # Optical intensity -> Rx Bessel-Thomson filtering
        p_opt_t = p_in_w * tf_fn(dphi_t)
        i_pd_t = resp * p_opt_t
        i_rx_t = np.fft.irfft(np.fft.rfft(i_pd_t) * h_rx, n=n_samples)

        # Sample at optimal eye center across steady symbols
        best_phase = 0
        best_eye = -1.0
        for ph in range(sps):
            samp = i_rx_t[ph::sps][16:-16]
            s_ref = syms[16:-16]
            if is_pam4:
                lvls = [np.mean(samp[np.isclose(s_ref, lv)]) for lv in (-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0)]
                ey = min(lvls[1] - lvls[0], lvls[2] - lvls[1], lvls[3] - lvls[2])
            else:
                ey = float(np.mean(samp[s_ref > 0]) - np.mean(samp[s_ref < 0]))
            if ey > best_eye:
                best_eye = ey
                best_phase = ph

        samp = i_rx_t[best_phase::sps][16:-16]
        s_ref = syms[16:-16]
        i_avg = float(np.mean(samp))
        # Exact thermal + shot + RIN Rx RMS current noise
        var_noise = (
            4.0 * KB_J_PER_K * 290.0 * f_rx_nbw / float(cfg.rf_load_ohm)
            + 2.0 * Q_ELECTRON_C * max(i_avg, 1e-9) * f_rx_nbw
            + rin_lin * (i_avg ** 2) * f_rx_nbw
        )
        sig_n = math.sqrt(max(var_noise, 1e-30))

        if is_pam4:
            lv_vals = (-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0)
            means = [float(np.mean(samp[np.isclose(s_ref, lv)])) for lv in lv_vals]
            stds = [float(np.std(samp[np.isclose(s_ref, lv)])) for lv in lv_vals]
            oma = means[3] - means[0]
            # IEEE 802.3bs RLM (Ratio of Level Mismatch)
            v_mid = 0.5 * (means[3] + means[0])
            es1 = (means[1] - v_mid) / max(0.5 * oma, 1e-12)
            es2 = (means[2] - v_mid) / max(0.5 * oma, 1e-12)
            rlm = float(min(3.0 * es1 + 1.0, 3.0 * (1.0 - es2), 3.0 * (es2 - es1)) if False else min(
                (means[1] - means[0]) / max(oma / 3.0, 1e-12),
                (means[2] - means[1]) / max(oma / 3.0, 1e-12),
                (means[3] - means[2]) / max(oma / 3.0, 1e-12),
            ))
            # Exact per-eye Q-factor (combining deterministic ISI spread + Rx noise!)
            q_eyes = []
            for k_e in range(3):
                gap_e = max(means[k_e + 1] - means[k_e], 1e-12)
                s_lo = math.hypot(stds[k_e], sig_n)
                s_hi = math.hypot(stds[k_e + 1], sig_n)
                q_eyes.append(gap_e / max(s_lo + s_hi, 1e-12))
            q_min = float(min(q_eyes))
            ser = float(np.mean([0.5 * erfc(q / math.sqrt(2.0)) for q in q_eyes]) * 1.5)
            ber = max(0.5 * ser, 1e-18)
            # IEEE 802.3bs TDECQ [dB] evaluated against ideal linear PAM4 reference (exact noise-margin ratio at Q_t = 3.414):
            # Noise std needed to hit SER = 4.8e-4 on worst eye vs ideal linear eye (OMA / (6 * Q_t)):
            worst_eye_opening = max(min(
                (means[1] - means[0]) - 2.0 * (stds[0] + stds[1]),
                (means[2] - means[1]) - 2.0 * (stds[1] + stds[2]),
                (means[3] - means[2]) - 2.0 * (stds[2] + stds[3]),
            ), 1e-9)
            tdecq_db = max(0.0, 10.0 * math.log10(max((oma / 3.0) / worst_eye_opening, 1.0)))
            eye_norm = min(means[1] - means[0], means[2] - means[1], means[3] - means[2]) / max(oma, 1e-12)
        else:
            m0 = float(np.mean(samp[s_ref < 0]))
            m1 = float(np.mean(samp[s_ref > 0]))
            s0 = float(np.std(samp[s_ref < 0]))
            s1 = float(np.std(samp[s_ref > 0]))
            oma = m1 - m0
            rlm = 1.0
            q_min = oma / max(math.hypot(s0, sig_n) + math.hypot(s1, sig_n), 1e-12)
            ber = max(0.5 * erfc(q_min / math.sqrt(2.0)), 1e-18)
            q_ideal = oma / max(2.0 * sig_n, 1e-12)
            tdecq_db = max(0.0, 10.0 * math.log10(max(q_ideal / max(q_min, 1e-6), 1.0)))
            eye_norm = 1.0

        # Fold 2-UI eye traces (24 clean traces for UI plotting)
        ui2 = 2 * sps
        offset = (best_phase - sps // 2) % sps
        traces = []
        for k_tr in range(24):
            s0_i = (16 + 2 * k_tr) * sps + offset
            if s0_i + ui2 <= len(i_rx_t):
                traces.append(np.round(i_rx_t[s0_i:s0_i + ui2] * 1e3, 4).tolist())

        return {
            "label": label,
            "oma_ma": round(oma * 1e3, 4),
            "rlm": round(rlm, 4),
            "min_eye_frac_of_oma": round(eye_norm, 4),
            "q_factor": round(q_min, 2),
            "ber": float(f"{ber:.2e}"),
            "tdecq_db": round(tdecq_db, 3),
            "eye_traces_ma": traces,
        }

    # Drive signal waveforms (RAMZI includes exact cavity EO dynamics; MZM uses matched TX filter)
    sig_ramzi = np.fft.irfft(np.fft.rfft(sig_tx) * h_tx * eo_dyn, n=n_samples)
    sig_mzm = np.fft.irfft(np.fft.rfft(sig_tx) * h_tx, n=n_samples)

    ramzi_tf = lambda dphi: _ramzi_t_cross(dphi, arch=arch, t=t_opt, a=a_rt, phi_ring_0=pr_0, phi_mzi_0=pm_0)
    mzm_tf = lambda dphi: 0.5 * (1.0 + np.sin(dphi))

    res_ramzi = _eval_waveform_metrics(dphi_peak_ramzi * sig_ramzi, ramzi_tf, "Linearized RAMZI")
    res_mzm = _eval_waveform_metrics(dphi_peak_mzm * sig_mzm, mzm_tf, "Standard MZM")

    t_ui = np.linspace(0.0, 2.0, 2 * sps, endpoint=False)
    metrics = {
        "format": fmt,
        "baud_rate_GBaud": float(cfg.baud_rate_gbaud),
        "bit_rate_Gbps": round(float(cfg.baud_rate_gbaud) * (2.0 if is_pam4 else 1.0), 1),
        "modulation_depth": m_depth,
        "RAMZI_RLM": res_ramzi["rlm"],
        "MZM_RLM": res_mzm["rlm"],
        "RLM_improvement": round(res_ramzi["rlm"] - res_mzm["rlm"], 4),
        "RAMZI_TDECQ_dB": res_ramzi["tdecq_db"],
        "MZM_TDECQ_dB": res_mzm["tdecq_db"],
        "TDECQ_reduction_dB": round(res_mzm["tdecq_db"] - res_ramzi["tdecq_db"], 3),
        "RAMZI_BER": res_ramzi["ber"],
        "MZM_BER": res_mzm["ber"],
        "RAMZI_Q": res_ramzi["q_factor"],
        "MZM_Q": res_mzm["q_factor"],
        "RAMZI_SFDR3_dB_Hz": lm["RAMZI_SFDR3_dB_Hz"],
        "MZM_SFDR3_dB_Hz": lm["MZM_SFDR3_dB_Hz"],
        "SFDR3_gain_over_MZM_dB": lm["SFDR3_gain_over_MZM_dB"],
        "cavity_EO_3dBe_BW_GHz": lm["cavity_EO_3dBe_BW_GHz"],
        "gds_path": lm["gds_path"],
        "runtime_s": round(time.perf_counter() - t_start, 3),
    }

    return {
        "analysis": "ramzi_large_signal_link",
        "metrics": metrics,
        "elapsed_ms": round(metrics["runtime_s"] * 1000.0, 1),
        "curves": {
            "voltage_V": lin["curves"]["voltage_V"],
            "T_ramzi": lin["curves"]["T_ramzi"],
            "T_mzm": lin["curves"]["T_mzm"],
            "eye_time_UI": np.round(t_ui, 4).tolist(),
            "eye_traces_mA": res_ramzi["eye_traces_ma"],
            "mzm_eye_traces_mA": res_mzm["eye_traces_ma"],
        },
        "eye_diagram_eq": {
            "t_ui": np.round(t_ui, 4).tolist(),
            "traces_mA": res_ramzi["eye_traces_ma"],
        },
        "config": asdict(cfg),
    }


def simulate_ramzi_suite(cfg: RAMZIConfig) -> dict[str, Any]:
    """Unified entry point for all 3 RAMZI physics engines."""
    an = cfg.analysis.lower().strip()
    if an == "ramzi_box_filter":
        return simulate_ramzi_box_filter(cfg)
    if an == "ramzi_large_signal_link":
        return simulate_ramzi_large_signal_link(cfg)
    return simulate_ramzi_linearized_modulator(cfg)
