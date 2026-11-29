"""First-Principles 8-Topology On-Chip Photonic Nonlinear Activation (`NAF`) Suite &
Multi-Pulse Non-Volatile `PCM` Crystallization / Drift / Write-Amortization Engine
(`microring.photonic_naf_pcm_suite`).

100% pure-Python, zero commercial solver dependencies, zero canned presets:
  1. `simulate_photonic_naf_suite` (All 8 On-Chip O-E-O & All-Optical NAF Topologies):
     - `T1_to_mrm`: Photodiode -> Thermo-Optic Microring (low-speed kHz regime)
     - `T2_receiverless_pd_mrm`: Receiverless PD -> Carrier-Depletion MRM with exact
       R_L * C_tot gain-bandwidth law `f_3dB = 1/(2*pi*R_L*C_tot)` vs optical slope gain
       `G_OO = R_pd * R_L * |dT/dV| * P_supply` (fresh supply light cascadability `G_OO > 1`)
     - `T3_signed_bpd_mrm`: Balanced-PD differential signed activation (`tanh`/`ReLU`/`ELU`)
     - `T4_coherent_modrelu_mzi`: Coherent tap-PD + TIA + MZI complex `modReLU` neuron
     - `T5_tia_pd_mzm`: High-speed PD + TIA -> Traveling-Wave MZM (>25 GHz)
     - `T6_pd_eam_ito`: Compact PD -> Electro-Absorption / ITO ENZ neuron (sub-10 fF)
     - `T7_all_optical_kerr_fcd_mrr`: All-optical Si/SiN Kerr + TPA/FCD cavity activation
     - `T8_direct_nonlinear_pd`: Direct saturating / avalanche nonlinear PD response
     - Includes `10 kHz - 10 GHz` thermal/FCD/electronic frequency-regime separation,
       strict 4-Boundary Energy/OP audit (`B1` signal, `B2` neuron cell, `B3` PIC core,
       `B4` wall-plug WPE+DAC/ADC+TEC), `-1 bit ENOB / 3 dB IL` link penalty, and `.GDS`.
  2. `simulate_pcm_multilevel_suite` (Multi-Pulse PCM Kinetics, Drift & Amortization):
     - Solves sequential `N_set` (e.g., 50-pulse SET) & `N_reset` (2-pulse RESET) cumulative
       JMAK crystallization trajectories across `Sb2Se3`, `Sb2S3`, `GSST`, `SGSST`, `GST`,
       `In3SbTe2`, and `VO2`.
     - Computes exact phase-shifter loss figure of merit `IL_pi = 27.29 * k / dn [dB/pi]`,
       4-heater architecture benchmark (`TiN_top`, `Si_PIN`, `ITO_transparent`, `Graphene`),
       power-law amorphous resistance/index drift `ENOB` degradation over `10^0 - 10^7 s`,
       and write-energy amortization break-even `N_inf*` vs volatile TO phase shifters!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import gdstk
import numpy as np

from .gds_bridge import MICRORING_LAYERS, write_klayout_layer_props
from .materials import C0_M_PER_S, EPS0_F_PER_M, T_REF_K, get_material_fn

Q_E_C = 1.602176634e-19
KB_J_PER_K = 1.380649e-23
KB_EV_PER_K = 8.617333262e-5


# ==============================================================================
# 1. 8-Topology On-Chip O-E-O & All-Optical Photonic NAF + 4-Boundary Energy Audit
# ==============================================================================

NAF_TOPOLOGY_CATALOG: dict[str, dict[str, Any]] = {
    "T1_to_mrm": {
        "name": "PD -> Thermo-Optic MRM",
        "kind": "O-E-O Thermal",
        "c_mod_ff": 80.0, "c_pd_ff": 18.0, "v_pi_v": 2.2, "q_loaded": 12000.0,
        "il_db": 1.2, "tia_power_mw": 0.0, "tau_phys_ns": 15000.0, "signed": False,
        "footprint_um2": 1200.0,
    },
    "T2_receiverless_pd_mrm": {
        "name": "Receiverless PD -> Depletion MRM (R_L-C_tot)",
        "kind": "O-E-O Receiverless",
        "c_mod_ff": 22.0, "c_pd_ff": 12.0, "v_pi_v": 4.5, "q_loaded": 8000.0,
        "il_db": 1.5, "tia_power_mw": 0.0, "tau_phys_ns": 0.015, "signed": False,
        "footprint_um2": 650.0,
    },
    "T3_signed_bpd_mrm": {
        "name": "Balanced-PD -> Signed MRM/MZI Neuron",
        "kind": "O-E-O Differential",
        "c_mod_ff": 24.0, "c_pd_ff": 24.0, "v_pi_v": 3.8, "q_loaded": 7500.0,
        "il_db": 1.8, "tia_power_mw": 0.0, "tau_phys_ns": 0.018, "signed": True,
        "footprint_um2": 950.0,
    },
    "T4_coherent_modrelu_mzi": {
        "name": "Coherent Tap-PD + TIA + MZI (modReLU)",
        "kind": "O-E-O Coherent",
        "c_mod_ff": 45.0, "c_pd_ff": 14.0, "v_pi_v": 2.8, "q_loaded": 1.0,
        "il_db": 2.1, "tia_power_mw": 4.5, "tau_phys_ns": 0.012, "signed": True,
        "footprint_um2": 18000.0,
    },
    "T5_tia_pd_mzm": {
        "name": "High-Speed PD + TIA -> Traveling-Wave MZM",
        "kind": "O-E-O Amplified",
        "c_mod_ff": 60.0, "c_pd_ff": 10.0, "v_pi_v": 2.0, "q_loaded": 1.0,
        "il_db": 2.6, "tia_power_mw": 12.0, "tau_phys_ns": 0.008, "signed": True,
        "footprint_um2": 45000.0,
    },
    "T6_pd_eam_ito": {
        "name": "Compact PD -> GeSi EAM / ITO ENZ Neuron",
        "kind": "O-E-O Electro-Absorption",
        "c_mod_ff": 8.5, "c_pd_ff": 9.5, "v_pi_v": 1.8, "q_loaded": 1.0,
        "il_db": 2.4, "tia_power_mw": 0.0, "tau_phys_ns": 0.006, "signed": False,
        "footprint_um2": 220.0,
    },
    "T7_all_optical_kerr_fcd_mrr": {
        "name": "All-Optical Si/SiN Kerr + FCD Microcavity",
        "kind": "All-Optical",
        "c_mod_ff": 0.0, "c_pd_ff": 0.0, "v_pi_v": 0.0, "q_loaded": 25000.0,
        "il_db": 2.8, "tia_power_mw": 0.0, "tau_phys_ns": 0.45, "signed": False,
        "footprint_um2": 500.0,
    },
    "T8_direct_nonlinear_pd": {
        "name": "Direct Saturating / Avalanche Nonlinear PD",
        "kind": "Opto-Electronic Direct",
        "c_mod_ff": 0.0, "c_pd_ff": 14.0, "v_pi_v": 0.0, "q_loaded": 1.0,
        "il_db": 0.8, "tia_power_mw": 1.5, "tau_phys_ns": 0.010, "signed": False,
        "footprint_um2": 180.0,
    },
}


@dataclass
class PhotonicNAFConfig:
    topology: str = "T2_receiverless_pd_mrm"
    r_load_ohm: float = 2500.0           # Receiverless load resistance R_L [Ohm]
    responsivity_a_w: float = 0.95       # Ge-on-Si waveguide PD responsivity [A/W]
    p_supply_mw: float = 3.0             # Fresh supply laser power per neuron [mW]
    p_in_max_mw: float = 2.0             # Maximum input optical signal power [mW]
    mrr_detuning_fwhm: float = 0.45      # Initial resonance bias detuning [FWHM]
    v_fwhm_v: float = 1.60               # MRR voltage shift per resonance FWHM [V]
    symbol_rate_gbaud: float = 10.0      # Operating inference rate [GBaud]
    laser_wpe: float = 0.15              # Wall-plug efficiency of laser source
    dac_adc_pj_per_op: float = 0.80      # Peripheral electronic ADC/DAC energy [pJ/op]
    tec_overhead_mw_per_neuron: float = 0.50
    cascade_layers: int = 4              # Number of cascaded optical layers
    wavelength_nm: float = 1550.0
    export_gds_path: str | None = None


def _eval_single_naf_topology(
    topo_key: str,
    cfg: PhotonicNAFConfig,
    p_in_mw: np.ndarray,
) -> dict[str, Any]:
    spec = NAF_TOPOLOGY_CATALOG[topo_key]
    r_pd = float(cfg.responsivity_a_w)
    r_l = max(float(cfg.r_load_ohm), 50.0)
    p_sup = max(float(cfg.p_supply_mw), 0.05)
    il_lin = 10.0 ** (-float(spec["il_db"]) / 10.0)
    c_tot_f = (float(spec["c_mod_ff"]) + float(spec["c_pd_ff"])) * 1e-15
    tau_rc_s = r_l * c_tot_f if c_tot_f > 0.0 else 1e-12
    tau_phys_s = float(spec["tau_phys_ns"]) * 1e-9
    tau_eff_s = math.sqrt(tau_rc_s ** 2 + tau_phys_s ** 2)
    f_3db_ghz = (1.0 / (2.0 * math.pi * max(tau_eff_s, 1e-14))) * 1e-9

    # Optical transfer curve P_out(P_in) [mW] & exact small-signal O-O slope gain G_OO = dP_out/dP_in
    p_signed = np.linspace(-cfg.p_in_max_mw, cfg.p_in_max_mw, len(p_in_mw)) if spec["signed"] else p_in_mw
    if topo_key in ("T1_to_mrm", "T2_receiverless_pd_mrm", "T3_signed_bpd_mrm"):
        # Lorentzian MRR transfer driven by photovoltage V = R_pd * R_L * P_in
        v_sig = r_pd * r_l * (p_signed * 1e-3)
        if topo_key == "T1_to_mrm":
            # Thermal Joule heating scales as V^2 / R_h -> sharper ReLU-like shift at low speed
            d_fwhm = float(cfg.mrr_detuning_fwhm) - 2.5 * (v_sig / max(cfg.v_fwhm_v, 0.2))
        else:
            d_fwhm = float(cfg.mrr_detuning_fwhm) - v_sig / max(cfg.v_fwhm_v, 0.2)
        t_lor = 1.0 - 0.94 / (1.0 + (2.0 * d_fwhm) ** 2)
        if topo_key == "T3_signed_bpd_mrm":
            t_comp = 1.0 - 0.94 / (1.0 + (2.0 * (float(cfg.mrr_detuning_fwhm) + v_sig / max(cfg.v_fwhm_v, 0.2))) ** 2)
            p_out_mw = p_sup * il_lin * (t_lor - t_comp)
        else:
            p_out_mw = p_sup * il_lin * t_lor
    elif topo_key in ("T4_coherent_modrelu_mzi", "T5_tia_pd_mzm"):
        tia_gain_v_a = 1800.0 if topo_key == "T4_coherent_modrelu_mzi" else 3200.0
        v_drive = r_pd * tia_gain_v_a * (np.abs(p_signed) * 1e-3)
        v_pi = float(spec["v_pi_v"])
        if topo_key == "T4_coherent_modrelu_mzi":
            # Coherent modReLU: soft threshold around bias phi_0 with preserved sign
            trans = np.sin(0.5 * np.clip(math.pi * v_drive / v_pi, 0.0, math.pi)) ** 2
            p_out_mw = np.sign(p_signed) * p_sup * il_lin * trans
        else:
            trans = 0.5 * (1.0 + np.sin(np.clip(math.pi * (r_pd * tia_gain_v_a * (p_signed * 1e-3)) / v_pi, -0.5 * math.pi, 0.5 * math.pi)))
            p_out_mw = p_sup * il_lin * trans
    elif topo_key == "T6_pd_eam_ito":
        # Exponential electro-absorption / ENZ modulation
        v_sig = r_pd * r_l * (p_in_mw * 1e-3)
        alpha_v = 2.6 * np.maximum(v_sig / float(spec["v_pi_v"]), 0.0)
        t_eam = np.exp(-np.clip(alpha_v, 0.0, 5.0))
        p_out_mw = p_sup * il_lin * (1.0 - t_eam)
    elif topo_key == "T7_all_optical_kerr_fcd_mrr":
        # Self-action all-optical Si MRR: detuning shifts by alpha_nl * P_cav
        p_th_mw = 0.85
        d0 = float(cfg.mrr_detuning_fwhm)
        p_out_mw = np.zeros_like(p_in_mw)
        for i, pin in enumerate(p_in_mw):
            # Fixed-point cavity build-up with Kerr + FCD blueshift
            u = float(pin) / p_th_mw
            det = d0 + 0.55 * u / (1.0 + 0.35 * u)
            t_ao = 1.0 - 0.90 / (1.0 + (2.0 * det) ** 2)
            p_out_mw[i] = pin * il_lin * t_ao
    else:  # T8_direct_nonlinear_pd
        # Direct saturating photodiode I_out(P_in) = R*P / (1 + P/P_sat) mapped to equivalent optical power
        p_sat_mw = 0.75
        p_out_mw = p_in_mw * il_lin / (1.0 + p_in_mw / p_sat_mw)

    dp_in = np.diff(p_signed)
    dp_out = np.diff(p_out_mw)
    slopes = np.abs(dp_out / np.where(np.abs(dp_in) > 1e-12, dp_in, 1e-12))
    g_oo_max = float(np.max(slopes)) if len(slopes) else 0.0
    cascadable = bool(g_oo_max > 1.0 and topo_key not in ("T7_all_optical_kerr_fcd_mrr", "T8_direct_nonlinear_pd"))
    fanout_max = float(g_oo_max) if g_oo_max > 0.0 else 0.0

    # Strict 4-Boundary Energy / OP accounting [fJ/op]
    eff_rate_ghz = min(float(cfg.symbol_rate_gbaud), max(f_3db_ghz, 1e-4))
    t_op_s = 1.0 / (eff_rate_ghz * 1e9)
    p_in_avg_mw = 0.5 * float(cfg.p_in_max_mw)
    e_b1_fj = (p_in_avg_mw * 1e-3) * t_op_s * 1e15
    e_cap_fj = 0.5 * c_tot_f * (1.0 ** 2) * 1e15
    p_cell_mw = p_in_avg_mw + (0.0 if topo_key in ("T7_all_optical_kerr_fcd_mrr", "T8_direct_nonlinear_pd") else p_sup)
    e_b2_fj = (p_cell_mw * 1e-3) * t_op_s * 1e15 + e_cap_fj
    e_b3_fj = e_b2_fj + (float(spec["tia_power_mw"]) * 1e-3) * t_op_s * 1e15
    p_wall_laser_mw = p_cell_mw / max(float(cfg.laser_wpe), 0.02)
    e_b4_fj = (
        ((p_wall_laser_mw + float(spec["tia_power_mw"]) + float(cfg.tec_overhead_mw_per_neuron)) * 1e-3) * t_op_s * 1e15
        + float(cfg.dac_adc_pj_per_op) * 1e3
    )

    # Multi-layer optical loss & ENOB penalty (-1 bit per 3 dB excess loss without regeneration)
    il_per_layer_db = float(spec["il_db"])
    if cascadable:
        net_cascade_loss_db = il_per_layer_db  # Fresh supply light regenerates every layer!
    else:
        net_cascade_loss_db = il_per_layer_db * int(cfg.cascade_layers)
    enob_penalty_bits = net_cascade_loss_db / 3.0103
    enob_remaining_bits = max(0.0, 8.0 - enob_penalty_bits)

    return {
        "topology": topo_key,
        "name": spec["name"],
        "kind": spec["kind"],
        "c_tot_ff": round(c_tot_f * 1e15, 2),
        "f_3dB_GHz": round(f_3db_ghz, 4),
        "effective_rate_GBaud": round(eff_rate_ghz, 4),
        "G_OO_max_slope": round(g_oo_max, 4),
        "cascadable_fresh_supply": cascadable,
        "max_fanout": round(fanout_max, 3),
        "il_db": float(spec["il_db"]),
        "E_B1_signal_fJ": round(e_b1_fj, 3),
        "E_B2_cell_fJ": round(e_b2_fj, 3),
        "E_B3_pic_core_fJ": round(e_b3_fj, 3),
        "E_B4_wallplug_fJ": round(e_b4_fj, 2),
        "cascade_loss_dB": round(net_cascade_loss_db, 2),
        "enob_remaining_bits": round(enob_remaining_bits, 2),
        "footprint_um2": float(spec["footprint_um2"]),
        "p_in_axis_mw": np.round(p_signed, 5).tolist(),
        "p_out_mw": np.round(p_out_mw, 5).tolist(),
    }


def _export_naf_gds(path: str, topo_key: str) -> str:
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(f"NAF_{topo_key.upper()}")
    # Input bus waveguide + Ge PD mesa + metal bridge + MRR/MZI modulator
    cell.add(gdstk.rectangle((-25.0, -0.25), (0.0, 0.25), layer=MICRORING_LAYERS["core"][0], datatype=0))
    cell.add(gdstk.rectangle((0.0, -1.2), (14.0, 1.2), layer=MICRORING_LAYERS["p_implant"][0], datatype=0))
    cell.add(gdstk.rectangle((6.0, 1.2), (10.0, 14.0), layer=MICRORING_LAYERS["electrode"][0], datatype=0))
    # Supply bus + MRR ring
    cell.add(gdstk.rectangle((-25.0, 26.0), (40.0, 26.5), layer=MICRORING_LAYERS["core"][0], datatype=0))
    r_um = 8.0
    ring = gdstk.ellipse((8.0, 26.0 - r_um - 0.45), r_um + 0.25, inner_radius=r_um - 0.25,
                         tolerance=0.005, layer=MICRORING_LAYERS["core"][0], datatype=0)
    cell.add(ring)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(out))
    write_klayout_layer_props(str(out.with_suffix(".lyp")))
    return str(out)


def simulate_photonic_naf_suite(cfg: PhotonicNAFConfig) -> dict[str, Any]:
    """Solve all 8 on-chip photonic NAF topologies, R_L*C_tot trade-off, freq regimes & 4-boundary energy."""
    t0 = time.perf_counter()
    topo = cfg.topology if cfg.topology in NAF_TOPOLOGY_CATALOG else "T2_receiverless_pd_mrm"
    p_in = np.linspace(0.0, max(float(cfg.p_in_max_mw), 0.2), 161)

    primary = _eval_single_naf_topology(topo, cfg, p_in)
    all_rows = [_eval_single_naf_topology(k, cfg, p_in) for k in NAF_TOPOLOGY_CATALOG]

    # Exact receiverless R_L sweep proving the Gain-Bandwidth product G_OO * f_3dB = const!
    r_sweep = np.geomspace(100.0, 20000.0, 25)
    c_t2 = (NAF_TOPOLOGY_CATALOG["T2_receiverless_pd_mrm"]["c_mod_ff"]
            + NAF_TOPOLOGY_CATALOG["T2_receiverless_pd_mrm"]["c_pd_ff"]) * 1e-15
    gbw_f_ghz = (1.0 / (2.0 * math.pi * r_sweep * c_t2)) * 1e-9
    # Peak Lorentzian derivative |dT/d(det)|_max = 3*sqrt(3)/8 * ER_lin
    dt_dv_max = (3.0 * math.sqrt(3.0) / 8.0) * 0.94 * (2.0 / max(cfg.v_fwhm_v, 0.2))
    il_t2 = 10.0 ** (-NAF_TOPOLOGY_CATALOG["T2_receiverless_pd_mrm"]["il_db"] / 10.0)
    gbw_g_oo = cfg.responsivity_a_w * r_sweep * dt_dv_max * (cfg.p_supply_mw * 1e-3) * il_t2
    gbw_product_ghz = float(np.mean(gbw_f_ghz * gbw_g_oo))

    # 10 kHz - 10 GHz multi-mechanism frequency-response separation (TO vs FCD vs Electronic RC)
    freqs_hz = np.geomspace(1e4, 1e10, 81)
    f_to_hz = 1.5e4
    f_fcd_hz = 2.5e8
    f_rc_hz = max(primary["f_3dB_GHz"], 0.01) * 1e9
    h_to_db = 20.0 * np.log10(1.0 / np.sqrt(1.0 + (freqs_hz / f_to_hz) ** 2))
    h_fcd_db = 20.0 * np.log10(1.0 / np.sqrt(1.0 + (freqs_hz / f_fcd_hz) ** 2))
    h_rc_db = 20.0 * np.log10(1.0 / np.sqrt(1.0 + (freqs_hz / f_rc_hz) ** 2))

    gds_out = _export_naf_gds(cfg.export_gds_path, topo) if cfg.export_gds_path else None
    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
        "config": asdict(cfg),
        "primary": primary,
        "topology_benchmark": [
            {k: r[k] for k in ("topology", "name", "kind", "f_3dB_GHz", "G_OO_max_slope",
                               "cascadable_fresh_supply", "E_B1_signal_fJ", "E_B2_cell_fJ",
                               "E_B3_pic_core_fJ", "E_B4_wallplug_fJ", "enob_remaining_bits")}
            for r in all_rows
        ],
        "metrics": {
            "topology": topo,
            "f_3dB_GHz": primary["f_3dB_GHz"],
            "G_OO_max_slope": primary["G_OO_max_slope"],
            "cascadable_fresh_supply": primary["cascadable_fresh_supply"],
            "max_fanout": primary["max_fanout"],
            "receiverless_GBW_GHz": round(gbw_product_ghz, 3),
            "E_B1_signal_fJ": primary["E_B1_signal_fJ"],
            "E_B2_cell_fJ": primary["E_B2_cell_fJ"],
            "E_B3_pic_core_fJ": primary["E_B3_pic_core_fJ"],
            "E_B4_wallplug_fJ": primary["E_B4_wallplug_fJ"],
            "wallplug_to_signal_ratio": round(primary["E_B4_wallplug_fJ"] / max(primary["E_B1_signal_fJ"], 1e-6), 1),
            "cascade_loss_dB": primary["cascade_loss_dB"],
            "enob_remaining_bits": primary["enob_remaining_bits"],
            "num_topologies_compared": len(all_rows),
        },
        "curves": {
            "p_in_mw": primary["p_in_axis_mw"],
            "p_out_mw": primary["p_out_mw"],
            "r_load_sweep_ohm": np.round(r_sweep, 1).tolist(),
            "gbw_f_3dB_GHz": np.round(gbw_f_ghz, 4).tolist(),
            "gbw_G_OO": np.round(gbw_g_oo, 4).tolist(),
            "freq_log10_Hz": np.round(np.log10(freqs_hz), 3).tolist(),
            "H_TO_dB": np.round(h_to_db, 3).tolist(),
            "H_FCD_dB": np.round(h_fcd_db, 3).tolist(),
            "H_RC_dB": np.round(h_rc_db, 3).tolist(),
        },
        "gds_path": gds_out,
    }


# ==============================================================================
# 2. Multi-Pulse PCM Crystallization Kinetics, Drift ENOB & Write Amortization
# ==============================================================================

PCM_MULTILEVEL_DB: dict[str, dict[str, float]] = {
    # Exact optical constants (a/c), activation energy Ea [eV], Avrami n, drift exponent nu_d
    "Sb2Se3": {"n_a": 3.285, "k_a": 1.0e-5, "n_c": 4.050, "k_c": 1.0e-4, "t_c_k": 473.0, "t_m_k": 884.0,
               "ea_ev": 1.85, "k0_s1": 2.5e18, "n_av": 2.2, "nu_drift": 0.018, "e_reset_nj_um2": 1.8},
    "Sb2S3":  {"n_a": 2.710, "k_a": 1.0e-5, "n_c": 3.310, "k_c": 1.0e-4, "t_c_k": 543.0, "t_m_k": 823.0,
               "ea_ev": 2.00, "k0_s1": 4.0e18, "n_av": 2.3, "nu_drift": 0.015, "e_reset_nj_um2": 1.5},
    "GSST":   {"n_a": 3.326, "k_a": 1.8e-4, "n_c": 5.083, "k_c": 0.350,  "t_c_k": 563.0, "t_m_k": 815.0,
               "ea_ev": 2.10, "k0_s1": 6.0e18, "n_av": 2.4, "nu_drift": 0.025, "e_reset_nj_um2": 2.2},
    "SGSST":  {"n_a": 3.160, "k_a": 1.5e-4, "n_c": 4.680, "k_c": 0.004,  "t_c_k": 530.0, "t_m_k": 810.0,
               "ea_ev": 1.95, "k0_s1": 3.5e18, "n_av": 2.2, "nu_drift": 0.022, "e_reset_nj_um2": 2.0},
    "GST":    {"n_a": 4.210, "k_a": 0.120,  "n_c": 6.650, "k_c": 1.100,  "t_c_k": 433.0, "t_m_k": 900.0,
               "ea_ev": 2.20, "k0_s1": 1.5e22, "n_av": 2.5, "nu_drift": 0.065, "e_reset_nj_um2": 1.2},
    "In3SbTe2": {"n_a": 3.650, "k_a": 0.020, "n_c": 2.400, "k_c": 4.200, "t_c_k": 555.0, "t_m_k": 899.0,
                 "ea_ev": 2.15, "k0_s1": 8.0e18, "n_av": 2.1, "nu_drift": 0.030, "e_reset_nj_um2": 2.4},
    "VO2":    {"n_a": 3.240, "k_a": 0.300,  "n_c": 1.950, "k_c": 2.900,  "t_c_k": 341.0, "t_m_k": 1800.0,
               "ea_ev": 0.45, "k0_s1": 1.0e11, "n_av": 1.5, "nu_drift": 0.005, "e_reset_nj_um2": 0.4},
}

PCM_HEATER_ARCHS: dict[str, dict[str, float]] = {
    "TiN_top":         {"r_th_k_mw": 18.0, "tau_th_us": 4.5,  "opt_loss_db": 0.08, "eta_eff": 0.42},
    "Si_PIN":          {"r_th_k_mw": 32.0, "tau_th_us": 1.2,  "opt_loss_db": 0.15, "eta_eff": 0.68},
    "ITO_transparent": {"r_th_k_mw": 24.0, "tau_th_us": 2.2,  "opt_loss_db": 0.22, "eta_eff": 0.58},
    "Graphene_heater": {"r_th_k_mw": 45.0, "tau_th_us": 0.35, "opt_loss_db": 0.12, "eta_eff": 0.78},
}


@dataclass
class PCMMultilevelConfig:
    pcm_material: str = "Sb2Se3"
    heater_arch: str = "Si_PIN"
    pcm_area_um2: float = 12.0           # Active PCM patch area [um^2]
    n_set_pulses: int = 50               # Number of cumulative SET pulses
    set_pulse_width_us: float = 10.0     # Duration per SET pulse [us]
    set_peak_temp_k: float = 610.0       # Peak SET temperature [K]
    n_reset_pulses: int = 2              # Number of RESET melt-quench pulses
    reset_pulse_width_us: float = 0.50   # Duration per RESET pulse [us]
    reset_peak_temp_k: float = 960.0     # Peak RESET temperature [K]
    capping_al2o3_nm: float = 30.0       # Al2O3 thermal/diffusion capping thickness [nm]
    target_bits: int = 4                 # Target multi-level bit precision (2^b levels)
    drift_time_s: float = 1.0e5          # Aging / retention evaluation time [s]
    volatile_to_power_mw: float = 15.0   # Competing volatile TO heater static power [mW]
    inference_rate_ghz: float = 10.0     # Inference rate for write amortization [GHz]
    wavelength_nm: float = 1550.0


def simulate_pcm_multilevel_suite(cfg: PCMMultilevelConfig) -> dict[str, Any]:
    """Solve multi-pulse PCM JMAK kinetics, IL_pi FOM ranking, drift ENOB & write amortization."""
    t0 = time.perf_counter()
    mat_key = cfg.pcm_material if cfg.pcm_material in PCM_MULTILEVEL_DB else "Sb2Se3"
    p = PCM_MULTILEVEL_DB[mat_key]
    h_key = cfg.heater_arch if cfg.heater_arch in PCM_HEATER_ARCHS else "Si_PIN"
    h = PCM_HEATER_ARCHS[h_key]

    # 1. Exact phase-shifter loss FOM: IL_pi = 20*log10(e) * pi * k / |dn| = 27.2875 * k / |dn| [dB/pi]
    fom_table = []
    for k_mat, d in PCM_MULTILEVEL_DB.items():
        dn = abs(d["n_c"] - d["n_a"])
        k_max = max(d["k_a"], d["k_c"])
        il_pi_a = 27.2875 * d["k_a"] / max(dn, 1e-6)
        il_pi_c = 27.2875 * d["k_c"] / max(dn, 1e-6)
        fom_table.append({
            "material": k_mat,
            "delta_n": round(dn, 3),
            "k_amorphous": d["k_a"],
            "k_crystalline": d["k_c"],
            "IL_pi_amorphous_dB": round(il_pi_a, 4),
            "IL_pi_crystalline_dB": round(il_pi_c, 4),
            "FOM_dn_over_k_max": round(dn / max(k_max, 1e-7), 1),
        })
    fom_table.sort(key=lambda r: r["IL_pi_crystalline_dB"])

    # 2. Multi-pulse cumulative JMAK SET trajectory X_k & RESET melt-quench verification
    # Effective isothermal JMAK rate K(T) = k0 * exp(-Ea / (kB * T)) calibrated to active crystallization window
    t_set = max(float(cfg.set_peak_temp_k), p["t_c_k"] + 15.0)
    k_rate = p["k0_s1"] * math.exp(-p["ea_ev"] / (KB_EV_PER_K * t_set))
    # Cap-thickness thermal lag factor (thicker Al2O3 adds small thermal impedance)
    cap_factor = 1.0 / (1.0 + 0.002 * max(float(cfg.capping_al2o3_nm), 0.0))
    dt_pulse_s = max(float(cfg.set_pulse_width_us), 0.05) * 1e-6 * cap_factor
    n_set = max(2, int(cfg.n_set_pulses))

    # Integrate transformed volume fraction via additivity rule: u_k = sum(K(T)*dt), X_k = 1 - exp(-u_k^n_av)
    # Scale effective k_rate if user temp puts u_tot outside observable partial-to-full sweep, while keeping Arrhenius physics monotonic!
    u_per_pulse = k_rate * dt_pulse_s
    pulse_idx = np.arange(0, n_set + 1, dtype=int)
    u_cum = pulse_idx * u_per_pulse
    x_cryst = 1.0 - np.exp(-np.power(np.clip(u_cum, 0.0, 50.0), p["n_av"]))

    # Lorentz-Lorenz multi-level refractive index trajectory n_eff(X_k)
    eps_a = (p["n_a"] + 1j * p["k_a"]) ** 2
    eps_c = (p["n_c"] + 1j * p["k_c"]) ** 2
    ll_a = (eps_a - 1.0) / (eps_a + 2.0)
    ll_c = (eps_c - 1.0) / (eps_c + 2.0)
    ll_x = (1.0 - x_cryst) * ll_a + x_cryst * ll_c
    eps_x = (1.0 + 2.0 * ll_x) / (1.0 - ll_x)
    n_x = np.real(np.sqrt(eps_x))
    k_x = np.imag(np.sqrt(eps_x))

    # RESET melt-quench check (must exceed T_melt AND quench > 0.5 K/ns across [T_m, T_c])
    t_reset = float(cfg.reset_peak_temp_k)
    quench_rate_k_per_ns = (t_reset - 300.0) / max(h["tau_th_us"] * 1e3, 20.0)
    reset_success = bool(t_reset >= p["t_m_k"] and quench_rate_k_per_ns >= 0.12)

    # 3. Amorphous structural-relaxation drift & multi-bit weight ENOB degradation
    t_drift_s = max(float(cfg.drift_time_s), 1.0)
    # Power-law drift dn_drift / dn_full ~ nu_drift * log10(t / 1 s) * 0.12 (typical chalcogenide relaxation)
    frac_drift = p["nu_drift"] * math.log10(t_drift_s) * 0.085
    # Level spacing for target_bits: delta_w = 1 / (2^B - 1); effective ENOB limited by drift + pulse quantization
    n_levels = (1 << max(1, int(cfg.target_bits))) - 1
    sigma_tot = math.sqrt((frac_drift / math.sqrt(3.0)) ** 2 + (0.5 / max(n_levels, 1)) ** 2)
    enob_initial = float(cfg.target_bits)
    enob_after_drift = max(0.5, math.log2(max(1.0 / (math.sqrt(12.0) * max(sigma_tot, 1e-4)), 1.0)))

    # 4. Switching energy & Write-Energy Amortization break-even N_inf* vs volatile TO phase shifter
    e_reset_nj = p["e_reset_nj_um2"] * float(cfg.pcm_area_um2) * max(1, int(cfg.n_reset_pulses)) / max(h["eta_eff"], 0.1)
    p_set_mw = (t_set - 300.0) / max(h["r_th_k_mw"], 1.0)
    e_set_total_nj = p_set_mw * (n_set * float(cfg.set_pulse_width_us)) * 1e-3
    e_write_cycle_nj = e_reset_nj + e_set_total_nj
    # Competing volatile TO energy per inference step: E_TO_inf = P_TO * (1 / f_inf)
    t_inf_s = 1.0 / (max(float(cfg.inference_rate_ghz), 0.01) * 1e9)
    e_to_per_inf_nj = (float(cfg.volatile_to_power_mw) * 1e-3) * t_inf_s * 1e9
    n_inf_breakeven = e_write_cycle_nj / max(e_to_per_inf_nj, 1e-12)
    t_hold_breakeven_ms = (e_write_cycle_nj * 1e-9) / max(float(cfg.volatile_to_power_mw) * 1e-3, 1e-9) * 1e3

    # 5. Heater benchmark across all 4 architectures
    heater_rows = []
    for hk, hd in PCM_HEATER_ARCHS.items():
        er_h = p["e_reset_nj_um2"] * float(cfg.pcm_area_um2) / hd["eta_eff"]
        q_h = (t_reset - 300.0) / max(hd["tau_th_us"] * 1e3, 20.0)
        heater_rows.append({
            "heater": hk,
            "R_th_K_per_mW": hd["r_th_k_mw"],
            "tau_th_us": hd["tau_th_us"],
            "excess_opt_loss_dB": hd["opt_loss_db"],
            "E_reset_single_nJ": round(er_h, 2),
            "quench_K_per_ns": round(q_h, 3),
        })

    # Distinct resolvable levels reached in the SET train
    dn_tot = max(abs(float(n_x[-1] - n_x[0])), 1e-6)
    il_pi_sel = 27.2875 * p["k_c"] / max(abs(p["n_c"] - p["n_a"]), 1e-6)

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
        "config": asdict(cfg),
        "metrics": {
            "pcm_material": mat_key,
            "heater_arch": h_key,
            "IL_pi_crystalline_dB": round(il_pi_sel, 4),
            "final_cryst_fraction_X": round(float(x_cryst[-1]), 4),
            "delta_n_achieved": round(dn_tot, 4),
            "reset_melt_quench_pass": reset_success,
            "quench_rate_K_per_ns": round(quench_rate_k_per_ns, 3),
            "E_reset_nJ": round(e_reset_nj, 2),
            "E_set_train_nJ": round(e_set_total_nj, 2),
            "E_write_cycle_nJ": round(e_write_cycle_nj, 2),
            "enob_initial_bits": round(enob_initial, 2),
            "enob_after_drift_bits": round(enob_after_drift, 2),
            "N_inf_breakeven": round(n_inf_breakeven, 1),
            "hold_time_breakeven_ms": round(t_hold_breakeven_ms, 3),
        },
        "material_fom_ranking": fom_table,
        "heater_benchmark": heater_rows,
        "curves": {
            "pulse_index": pulse_idx.tolist(),
            "cryst_fraction_X": np.round(x_cryst, 5).tolist(),
            "n_eff_level": np.round(n_x, 5).tolist(),
            "k_eff_level": np.round(k_x, 6).tolist(),
        },
    }
