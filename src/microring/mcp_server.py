"""Zero-Dependency Model Context Protocol (`MCP`) Stdio Server (`microring mcp`).

Connects `MicroRing Studio` directly to **Claude Code**, **Claude Desktop**, **OpenAI Codex**,
**Cursor**, and **Antigravity** over JSON-RPC 2.0 (`stdin`/`stdout`).

Token-efficiency guarantees:
  - Compact tool schemas across all 15 tools.
  - Heavy 2D FEM, spatial CMT, GPU/AMX TMM spectra, and GDS polygon parsing run 100% locally.
  - Tool responses return single-line scalar KPI JSON (<150 tokens) + local CSV/GDS paths.
"""
from __future__ import annotations

import json
import sys
import traceback

from . import __version__
from .agent_tools import (
    agent_active_tuning,
    agent_advanced_mrr,
    agent_comb_engineering_suite,
    agent_coherent_td_dml_suite,
    agent_coupled_cavity_nonlinear,
    agent_cryo_snspd_iiiv,
    agent_design_mrr,
    agent_design_mzi,
    agent_eam_soa,
    agent_eom_multiphysics,
    agent_eom_rf_eye,
    agent_eocomb_opo_ssb,
    agent_export_scripts,
    agent_fab_tolerance,
    agent_fit_spectrum,
    agent_generic_2d_fdfd,
    agent_gnlse_ppln,
    agent_high_q_fdtd,
    agent_inspect_gds,
    agent_io_coupler,
    agent_isolator_mems,
    agent_lab_inversion,
    agent_mpw_floorplan_lvs,
    agent_mrr_mwp,
    agent_multi_mechanism_comb,
    agent_multi_mrr,
    agent_nanoantenna_tcmt,
    agent_2d_material_mrr,
    agent_inverse_adjoint,
    agent_mrr_ep,
    agent_nonlinear_lle,
    agent_oam_optomech_topo,
    agent_opa_lidar,
    agent_pcm_photonics,
    agent_pdk_drc,
    agent_phc_nanocavity_suite,
    agent_photodetector,
    agent_photonic_computing,
    agent_pic_netlist,
    agent_polarization_mdm,
    agent_prism_optimize,
    agent_ramzi_multi_mrr_eom,
    agent_ramzi_suite,
    agent_reservoir_switch_sensing,
    agent_routing_crossings,
    agent_saw_sbs,
    agent_slab_diffractive,
    agent_slot_plasmonic_rcwa,
    agent_status,
    agent_sweep_mrr,
    agent_swg_phc,
    agent_swg_photonics_suite,
    agent_vernier_sil_gyro,
    agent_wbg_awg,
    agent_wdm_link,
    agent_width_cutoff,
    agent_photonic_naf_pcm,
    agent_bilayer_ferroelectric_aom,
    agent_metasurface_2d_midir_thz,
    agent_ising_bayesian_thermal,
    agent_quantum_nonlinear_advanced,
    agent_general_eme_pml_yield,
    agent_fdtd_2d_timedomain,
    agent_bpm_3d_interlayer,
    agent_eo_metaline_dpnn,
    agent_fiber_packaging_2dgc,
    agent_laser_apd_midir_link,
    agent_stress_optic_fem,
    agent_fmcw_cpo_robust_inv,
    agent_eda_compact_compiler,
)

MCP_TOOLS = [
    {
        "name": "microring_status",
        "description": "Probe local GPU/AMX/CPU accelerator & list supported 56 bulk optical materials and 7 MRR topologies.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "microring_width_cutoff",
        "description": "Sweep waveguide width via local 2D FEM to find exact single-mode cutoff W_SM and n_eff/n_g.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mat": {"type": "string", "description": "Core material key (e.g. Si, Si3N4, 4H-SiC, LN_Xcut, AlN, ScAlN_20)"},
                "h_um": {"type": "number", "description": "Film height [um]"},
                "slab_um": {"type": "number", "description": "Slab height [um] (0 for strip)"},
                "wl_nm": {"type": "number", "description": "Wavelength [nm]"},
                "pol": {"type": "string", "description": "TE0 or TM0"},
                "w_min_um": {"type": "number"},
                "w_max_um": {"type": "number"},
            },
            "required": ["mat", "h_um"],
        },
    },
    {
        "name": "microring_design_mrr",
        "description": "Run local 2D bent FEM + spatial CMT + TMM spectrum for an MRR; optional target FSR, critical coupling & GDS export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "top": {"type": "string", "description": "point_circular_ap/ad, racetrack_ap/ad, pulley_ap/ad, vernier_crow_ad"},
                "mat": {"type": "string"},
                "h_um": {"type": "number"},
                "slab_um": {"type": "number"},
                "w_ring_um": {"type": "number"},
                "w_bus_um": {"type": "number"},
                "r_um": {"type": "number"},
                "gap_um": {"type": "number"},
                "ls_um": {"type": "number"},
                "theta_deg": {"type": "number"},
                "wl_nm": {"type": "number"},
                "pol": {"type": "string"},
                "target_fsr_ghz": {"type": "number", "description": "Auto-solve radius R for target FSR [GHz]"},
                "apply_cc": {"type": "boolean", "description": "Auto-apply synthesized critical coupling"},
                "export_gds": {"type": "boolean", "description": "Write .gds and KLayout .lyp locally"},
            },
        },
    },
    {
        "name": "microring_sweep_mrr",
        "description": "Sweep gap, pulley angle, straight length, radius, temp, or voltage locally (reusing cached FEM modes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "top": {"type": "string"},
                "mat": {"type": "string"},
                "h_um": {"type": "number"},
                "r_um": {"type": "number"},
                "w_ring_um": {"type": "number"},
                "w_bus_um": {"type": "number"},
                "gap_um": {"type": "number"},
                "param_name": {"type": "string", "description": "gap_thru_um, pulley_angle_thru_deg, straight_length_um, delta_temp_k, voltage_v"},
                "v_min": {"type": "number"},
                "v_max": {"type": "number"},
                "num_points": {"type": "integer"},
                "export_array_gds": {"type": "boolean"},
            },
            "required": ["param_name", "v_min", "v_max"],
        },
    },
    {
        "name": "microring_inspect_gds",
        "description": "Extract MRR topology, R, W_ring, W_bus, gap, L_s & pulley angle from a local .gds/.oas file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gds_path": {"type": "string"},
                "cell_name": {"type": "string"},
            },
            "required": ["gds_path"],
        },
    },
    {
        "name": "microring_fit_spectrum",
        "description": "Fit a local lab spectrum CSV/TXT via CMT (auto BIC: Lorentzian / Split-Doublet / Fano / Multi-FSR).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "csv_path": {"type": "string"},
                "model_type": {"type": "string", "description": "auto, lorentzian, split_doublet, fano, multi_fsr"},
                "known_regime": {"type": "string", "description": "under or over"},
                "ring_length_um": {"type": "number"},
            },
            "required": ["csv_path"],
        },
    },
    {
        "name": "microring_fab_tolerance",
        "description": "Analyze cleanroom lithography over-dose/under-dose (positive_pr vs negative_pr) and CD-bias errors on ER, Q_L, and resonance shift; optional pre-biased OPC .gds array.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "resist": {"type": "string", "description": "positive_pr, negative_pr, or direct_cd"},
                "dose_pct": {"type": "number", "description": "Max exposure dose error [+/- %]"},
                "slope_nm_pct": {"type": "number", "description": "CD shift slope [nm per % dose]"},
                "cd_nm": {"type": "number", "description": "Max CD bias [nm] when resist=direct_cd"},
                "top": {"type": "string"},
                "mat": {"type": "string"},
                "h_um": {"type": "number"},
                "w_ring_um": {"type": "number"},
                "w_bus_um": {"type": "number"},
                "r_um": {"type": "number"},
                "gap_um": {"type": "number"},
                "apply_cc": {"type": "boolean"},
                "export_bias_gds": {"type": "boolean"},
                "corners": {"type": "boolean", "description": "Run multi-parameter foundry process corners (Nominal/SS/FF/SF/FS + wafer Monte-Carlo)"},
                "pdk": {"type": "string", "description": "Foundry PDK profile key (gsip_soi220, cornerstone_soi220, siepic_ebeam_soi220, tfln_xcut_600, scaln_soi_bilayer)"},
            },
        },
    },
    {
        "name": "microring_active_tuning",
        "description": "Compute 2D-FEM TO/EO/Si-PN/Si-PIN tuning efficiency & multi-state spectra (V, I, P, Delta_T, or E-field) linked to cross-section geometry (zero COMSOL), plus optional Lumerical INTERCONNECT export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mechanism": {"type": "string", "description": "auto, si_pn_depletion, pockels_eo, thermo_optic, si_pin_injection"},
                "drive_type": {"type": "string", "description": "auto, voltage_v, current_ma, power_mw, delta_temp_k, e_field_v_per_um"},
                "bias_values": {"type": "array", "items": {"type": "number"}},
                "top": {"type": "string"},
                "mat": {"type": "string"},
                "h_um": {"type": "number"},
                "slab_um": {"type": "number"},
                "w_ring_um": {"type": "number"},
                "r_um": {"type": "number"},
                "gap_um": {"type": "number"},
                "heater_gap_um": {"type": "number"},
                "box_thickness_um": {"type": "number"},
                "electrode_gap_um": {"type": "number"},
                "na_p_cm3": {"type": "number"},
                "nd_n_cm3": {"type": "number"},
                "pn_offset_nm": {"type": "number"},
                "apply_cc": {"type": "boolean"},
                "export_interconnect": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_io_coupler",
        "description": "Design Butt/Edge Inverse-Taper Couplers (2D FEM + Poynting overlap + alignment tolerance) or Surface Grating Couplers (Bragg/apodization + Native 2D Full-Wave Maxwell FDFD), plus focusing .gds, 127um FA ring loopback .gds & INTERCONNECT export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "coupler_type": {"type": "string", "description": "butt_edge or grating_coupler"},
                "mat": {"type": "string", "description": "Core material (Si, Si3N4, 4H-SiC, LN_Xcut, AlN, Ge)"},
                "wl_nm": {"type": "number"},
                "pol": {"type": "string"},
                "h_um": {"type": "number"},
                "etch_depth_um": {"type": "number"},
                "w_bus_um": {"type": "number"},
                "w_tip_um": {"type": "number"},
                "taper_length_um": {"type": "number"},
                "taper_profile": {"type": "string", "description": "adiabatic, parabolic, linear"},
                "fiber_preset": {"type": "string", "description": "SMF28_1550, SMF28_1310, UHNA_3, Lensed_2p5um, DFB_Laser_Butt"},
                "fiber_angle_deg": {"type": "number"},
                "apodized": {"type": "boolean"},
                "focusing": {"type": "boolean"},
                "box_um": {"type": "number"},
                "export_gds": {"type": "boolean"},
                "include_loopback": {"type": "boolean"},
                "export_interconnect": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_high_q_fdtd",
        "description": "Diagnose High-Q FDTD ring-down non-convergence (tau_ph, required 1e-5 shutoff time, truncated FDTD sinc ripples vs exact infinite-roundtrip TMM) and export non-resonant coupler-only 3D-FDTD cutout .gds/.lsf.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "top": {"type": "string"},
                "mat": {"type": "string"},
                "h_um": {"type": "number"},
                "w_ring_um": {"type": "number"},
                "w_bus_um": {"type": "number"},
                "r_um": {"type": "number"},
                "gap_um": {"type": "number"},
                "alpha_loss_db_per_cm": {"type": "number"},
                "apply_cc": {"type": "boolean"},
                "export_cutout": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_design_mzi",
        "description": "Design & simulate a Mach-Zehnder Interferometer (MZI) with selectable 50:50 splitters (directional_coupler, mmi_2x2, mmi_1x2, y_branch), active tuning (Si PN, Pockels EO, TiN TO, PIN; push_pull or single_arm -> V_pi*L, V_pi, P_pi, 3-dB BW), RAMZI, .GDS mask, and Lumerical INTERCONNECT export without 3D FDTD.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "splitter": {"type": "string", "description": "directional_coupler | mmi_2x2 | mmi_1x2 | y_branch"},
                "mat": {"type": "string", "description": "Core material (Si, Si3N4, LN_Xcut, AlN, 4H-SiC, etc.)"},
                "wl_nm": {"type": "number"},
                "pol": {"type": "string"},
                "h_um": {"type": "number"},
                "slab_um": {"type": "number"},
                "w1_um": {"type": "number"},
                "l1_um": {"type": "number"},
                "dl_um": {"type": "number"},
                "fsr_nm": {"type": "number"},
                "dc_gap_um": {"type": "number"},
                "mmi_width_um": {"type": "number"},
                "y_apex_gap_um": {"type": "number"},
                "ramzi_enabled": {"type": "boolean"},
                "mechanism": {"type": "string", "description": "auto | si_pn_depletion | pockels_eo | thermo_optic | si_pin_injection"},
                "drive_type": {"type": "string", "description": "auto | voltage_v | current_ma | power_mw | delta_temp_k | e_field_v_per_um"},
                "drive_scheme": {"type": "string", "description": "auto | push_pull | single_arm"},
                "bias_values": {"type": "string", "description": "Comma-separated bias points, e.g. '-1,-2,-3,-4'"},
                "export_gds": {"type": "boolean"},
                "export_interconnect": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_eom_multiphysics",
        "description": "Compute 2D Quasi-TEM RF EOM Electrodes (gsg_cpw, t_rail_cpw, gs_coplanar, vertical_microstrip, lumped_ring_gsg -> Z0, n_RF vs n_g, S21_EO(f), V_pi*L, Touchstone .s2p & RF .GDS), 3D Crystal-Tensor EO Wafer Orientation & 0-360 deg Azimuth Finder (wafer_orientation -> optimal azimuth, signed r_eff(phi), SEMI wafer flat, ring split push-pull efficiency), 2D Nonlinear Poisson-Boltzmann Si PN/PIN Doping TCAD (lateral_pn, l_shaped_pn, u_shaped_pn, pin_diode -> Cj(V), Rs, V_pi*L, FCA & implant .GDS), or 2D Steady+Crank-Nicolson Transient Thermal FEM (top_heater, deep_trench, undercut_suspended, doped_si_rib -> P_pi, t_rise/fall, crosstalk & heater+trench .GDS).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "rf_electrode | wafer_orientation | pn_doping | thermal_fem"},
                "topology": {"type": "string", "description": "gsg_cpw | t_rail_cpw | gs_coplanar | vertical_microstrip | lumped_ring_gsg"},
                "wafer_cut": {"type": "string", "description": "auto | x_cut_ln | y_cut_ln | z_cut_ln | x_cut_lt | z_cut_lt | a_cut_bto_si | c_cut_bto | inplane_poled_pzt | c_plane_6mm | a_plane_6mm | cubic_001_43m | cubic_110_43m"},
                "azimuth_deg": {"type": "number", "description": "In-plane waveguide propagation azimuth phi [deg] relative to wafer primary crystal axis"},
                "electrode_field_axis": {"type": "string", "description": "auto | horizontal_ex | vertical_ey"},
                "junction_type": {"type": "string", "description": "lateral_pn | l_shaped_pn | u_shaped_pn | pin_diode"},
                "structure": {"type": "string", "description": "top_heater | deep_trench | undercut_suspended | doped_si_rib"},
                "mat": {"type": "string", "description": "Core material (LN_Xcut, LT_Xcut, BTO, PZT, Si, LN_Zcut, LT_Zcut, AlN, ScAlN_20, 4H-SiC, 3C-SiC, Si3N4)"},
                "substrate": {"type": "string", "description": "hr_si | quartz | undercut_si | std_si | sapphire"},
                "metal": {"type": "string", "description": "Au | Cu | Al"},
                "t_metal_um": {"type": "number"},
                "wl_nm": {"type": "number"},
                "h_um": {"type": "number"},
                "slab_um": {"type": "number"},
                "w_um": {"type": "number"},
                "l_um": {"type": "number"},
                "gap_um": {"type": "number"},
                "ws_um": {"type": "number"},
                "l_rail_um": {"type": "number"},
                "t_period_um": {"type": "number"},
                "t_cap_w_um": {"type": "number"},
                "f_max_ghz": {"type": "number"},
                "na_core_cm3": {"type": "number"},
                "nd_core_cm3": {"type": "number"},
                "pn_offset_nm": {"type": "number"},
                "pn_sink": {"type": "boolean", "description": "Include parasitic W-VIAC/M1 PN contact heat-sinking in 2D Thermal FEM"},
                "export_gds": {"type": "boolean"},
                "export_bundle": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_pdk_drc",
        "description": "Foundry PDK layout verification & native cutline solver (zero Lumerical): build DRC/LVS-clean Co-Integrated PN+TiN Heater Ring Modulator .gds/.lyp/.lyrdb, run headless polygon DRC + 3D multi-metal Union-Find LVS on any .gds/.oas, slice .gds along a 2D cutline to drive native 2D Maxwell/PN/Thermal FEM, or export NDA-safe PDK CSV tables.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "build_pn_heater_ring | verify_gds | cutline_solve | export_csv"},
                "pdk": {"type": "string", "description": "gsip_soi220 | cornerstone_soi220 | siepic_ebeam_soi220 | tfln_xcut_600 | scaln_soi_bilayer | microring_generic"},
                "gds_path": {"type": "string"},
                "pdk_csv_dir": {"type": "string"},
                "r_um": {"type": "number"},
                "w_ring_um": {"type": "number"},
                "gap_um": {"type": "number"},
                "pn_offset_nm": {"type": "number"},
                "wl_nm": {"type": "number"},
            },
        },
    },
    {
        "name": "microring_prism_optimize",
        "description": "PRISM-style Physics Closure Gate (cavity Q-budget decomposition vs FWHM Q_L, TMM passivity, core/slab perturbation split) & Prediction-Gated Closed-Loop Real-2D-FEM Optimizer with online Bayesian surrogate and auditable journal.jsonl.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "optimize | closure_audit"},
                "problem": {"type": "string", "description": "pn_ring_modulator | high_er_pulley_mrr | low_vpil_eom"},
                "max_iterations": {"type": "integer"},
                "seed": {"type": "integer"},
                "mat": {"type": "string"},
                "r_um": {"type": "number"},
                "gap_um": {"type": "number"},
            },
        },
    },
    {
        "name": "microring_wdm_link",
        "description": "Multi-channel Microring WDM Optical Link, NRZ/PAM4 PRBS Eye-Diagram, BER & Closed-Loop PI TiN Heater Wavelength-Locking Simulator driven 100% by native 2D-FEM device physics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario": {"type": "string", "description": "nominal | thermal_drift | heater_relocked | dense_crosstalk | low_laser_power"},
                "n_ch": {"type": "integer"},
                "rate_gbps": {"type": "number"},
                "format": {"type": "string", "description": "nrz | pam4"},
                "spacing_ghz": {"type": "number"},
                "dt_k": {"type": "number"},
                "r_um": {"type": "number"},
                "gap_um": {"type": "number"},
                "vpp": {"type": "number"},
            },
        },
    },
    {
        "name": "microring_nonlinear_lle",
        "description": "First-principles Nonlinear Photonics & LLE Microcomb Engine: broadband 2D-FEM D_int(mu) + vector gamma_NL/P_th, GPU/CPU Split-Step Fourier LLE (solitons, dispersive waves, Raman, thermal, Si TPA/FCA), cross-band FWM-BS, Chi(2) SHG, and photothermal-Kerr bistability.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "lle | dispersion | fwm_bs | shg | bistability"},
                "mat": {"type": "string", "description": "Core material (Si3N4, 4H-SiC, LN_Xcut, Si, AlN, ScAlN_20, Hydex)"},
                "h_um": {"type": "number"},
                "slab_um": {"type": "number"},
                "w_ring_um": {"type": "number"},
                "r_um": {"type": "number"},
                "wl_nm": {"type": "number"},
                "mode": {"type": "string", "description": "single_soliton | soliton_sweep | dark_pulse"},
                "p_mw": {"type": "number", "description": "Pump power [mW]"},
                "include_raman": {"type": "boolean"},
                "include_thermal": {"type": "boolean"},
                "include_tpa_fca": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_advanced_mrr",
        "description": "High-order N-ring CROW/SCISSOR filters & group delay, Euler spiral bends, biosensing/athermal, large-signal TD-CMT modulator, MZI-MRR, photonic molecule/EP, Quantum SFWM/squeezing & active MRR lasers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "high_order_filter | crow | scissor | euler_bend | sensor_athermal | td_cmt_modulator | mzi_mrr | photonic_molecule | quantum_sfwm | mrr_laser"},
                "mat": {"type": "string"},
                "r_um": {"type": "number"},
                "n": {"type": "integer", "description": "Filter order N (2..10)"},
                "target_bw_ghz": {"type": "number"},
                "bitrate_gbps": {"type": "number"},
                "modulation_type": {"type": "string", "description": "detuning | coupling"},
                "gain_medium": {"type": "string", "description": "Er_TFLN | Er_Si3N4 | InGaAsP_MQW"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_swg_phc",
        "description": "Subwavelength Grating (SWG) 2nd-order Rytov EMT + 1D Bloch-Floquet microring & Photonic Crystal Ring (PhCR) selective-mode-splitting Bragg resonator + GDS export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "swg | phcr"},
                "mat": {"type": "string"},
                "h_um": {"type": "number"},
                "w_ring_um": {"type": "number"},
                "r_um": {"type": "number"},
                "swg_period_nm": {"type": "number"},
                "duty_cycle": {"type": "number"},
                "modulation_amplitude_nm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_saw_sbs",
        "description": "First-principles 2D Solid Mechanics / Piezoelectric SAW-Lamb acousto-optic modulator FEM (v_open/v_short, K_eff^2, g0, V_pi) & 2D-FEM Stimulated Brillouin Scattering (SBS) gain G_B.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "saw | sbs"},
                "mat": {"type": "string", "description": "AlN | ScAlN_20 | ScAlN_30 | LN_Xcut | LN_Zcut | Si | Si3N4 | 4H-SiC"},
                "substrate_material": {"type": "string", "description": "Si | Sapphire | Air"},
                "h_um": {"type": "number"},
                "idt_period_um": {"type": "number"},
                "acoustic_mode": {"type": "string", "description": "rayleigh_or_s0 | lamb_s0"},
                "sbs_direction": {"type": "string", "description": "backward | forward"},
            },
        },
    },
    {
        "name": "microring_nanoantenna_tcmt",
        "description": "Energy-conserving multi-mode Nanoantenna & Metasurface TCMT: MIM perfect absorber, Fano/EIT/qBIC, Mid-IR SEIRA molecular vibrational coupling & non-Hermitian Exceptional Point.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "regime": {"type": "string", "description": "mim_absorber | fano_eit_qbic | seira_molecular | metasurface_ep"},
                "num_ports": {"type": "integer"},
                "nu0_bright_cm1": {"type": "number"},
                "gamma_rad_bright_cm1": {"type": "number"},
                "gamma_abs_bright_cm1": {"type": "number"},
                "coupling_mu_cm1": {"type": "number"},
                "analyte_preset": {"type": "string", "description": "PMMA | Protein_Amide | CO2 | CH4 | CBP_Polystyrene"},
            },
        },
    },
    {
        "name": "microring_2d_material_mrr",
        "description": "27-Material 2D vdW Library on Microring Resonators (full rotated anisotropic tensor + normal perturbation): Graphene/Bilayer_Graphene, TMDs (WS2/MoS2/WSe2/MoSe2/MoTe2), Bulk vdW (MoS2_Bulk_vdW/WS2_Bulk_vdW), Noble/Biaxial TMDs (PtSe2/PdSe2/ReS2), Hyperbolic Phonons (hBN/hBN_Isotopic_10B/alpha_MoO3/alpha_V2O5), Mid-IR Anisotropic (Black_Phosphorus/b_AsP/Te_Tellurene), MXenes (Ti3C2Tx_MXene/Nb2CTx_MXene), Topological/Weyl (Bi2Se3/WTe2), and Ferroelectric/chi2 EO (NbOCl2/In2Se3_alpha/CuInP2S6/GaSe).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "material_2d": {"type": "string", "description": "Any of 27 catalog keys: Graphene, Bilayer_Graphene, WS2, MoS2, WSe2, MoSe2, MoTe2, MoS2_Bulk_vdW, WS2_Bulk_vdW, PtSe2, PdSe2, ReS2, hBN, hBN_Isotopic_10B, alpha_MoO3, alpha_V2O5, Black_Phosphorus, b_AsP, Te_Tellurene, Ti3C2Tx_MXene, Nb2CTx_MXene, Bi2Se3, WTe2, NbOCl2, In2Se3_alpha, CuInP2S6, GaSe"},
                "capacitor_type": {"type": "string", "description": "SLG | DLG (for Graphene)"},
                "mat": {"type": "string", "description": "Core waveguide material (Si | Si3N4 | LN_Xcut | Ge)"},
                "wl_nm": {"type": "number"},
                "r_um": {"type": "number"},
                "spacer_ox_nm": {"type": "number"},
                "crystal_angle_deg": {"type": "number", "description": "In-plane crystal principal axis angle vs waveguide x-axis [deg]"},
                "thickness_nm_override": {"type": "number", "description": "Optional flake thickness override [nm]"},
                "list_materials": {"type": "boolean", "description": "Set true to list all 27 2D materials and families"},
                "family": {"type": "string", "description": "Optional family filter when list_materials=true"},
            },
        },
    },
    {
        "name": "microring_photodetector",
        "description": "First-principles 2D-FEM Ge-on-Si PIN/MUTC waveguide photodetector (R, QE, f_3dB, I_dark, GDS) & O-E-O PD->MRM photonic neuron.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "waveguide_pd | oeo_neuron"},
                "pd_architecture": {"type": "string", "description": "vertical_pin | lateral_pin | mutc"},
                "ge_length_um": {"type": "number"},
                "wavelength_nm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_polarization_mdm",
        "description": "First-principles 2D-FEM Polarization Splitter-Rotator (PSR TM0<->TE1 hybridization), PBS & MDM (TE0<->TE1/TE2) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "psr | mdm_te1 | mdm_te2 | pbs_dc"},
                "taper_length_um": {"type": "number"},
                "coupler_gap_um": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_pcm_photonics",
        "description": "Non-volatile Phase-Change Material (Sb2Se3/Sb2S3/GSST/GST/VO2) multi-level 2D-FEM MRR switch & 2D transient Crank-Nicolson SET/RESET thermal pulse FEM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "pcm_mrr | pcm_pulse"},
                "pcm_material": {"type": "string", "description": "Sb2Se3 | Sb2S3 | GSST | GST | VO2"},
                "pcm_thickness_nm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_photonic_computing",
        "description": "Photonic Neural Network matrix engine: N x M MRR Weight Bank, Full-BEOL DRC/LVS-clean Clements/Reck/SVD (U*Sigma*V^T + Ge dumps) MZI meshes, delay-matched SWG broadband F(lambda), 3D Hankel thermal/coupler self-calibration & noise-aware Optical Conv2D ENOB + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "mrr_weight_bank | clements | reck | clements_beol_broadband | svd_multiplier | mzi_thermal_coupler_cal | optical_conv2d_enob"},
                "mesh_size_n": {"type": "integer"},
                "num_rows": {"type": "integer"},
                "num_cols": {"type": "integer"},
                "matrix_preset": {"type": "string", "description": "random_real | ill_conditioned | haar_orthogonal"},
                "coupler_type": {"type": "string", "description": "strip_dc | swg_broadband"},
                "match_delay": {"type": "boolean"},
                "systematic_gap_error_nm": {"type": "number"},
                "optical_power_dbm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_wbg_awg",
        "description": "2D-FEM Waveguide Bragg Gratings (uniform/apodized/pi-shifted/chirped) & Rowland-circle Arrayed Waveguide Grating (AWG 1x8/1x16 WDM) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "wbg | awg"},
                "grating_type": {"type": "string", "description": "uniform | gaussian_apodized | pi_phase_shifted | chirped"},
                "num_channels": {"type": "integer"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_pic_netlist",
        "description": "Native license-free frequency-domain PIC S-matrix circuit netlist solver (Schur-complement arbitrary graph, passivity check & Touchstone .sNp export).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "ramzi_linearized | mzi_filter | wbg_fabry_perot | dual_ring_vernier"},
                "export_snp": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_inverse_adjoint",
        "description": "Native 2D-FDFD exact Maxwell adjoint-gradient inverse photonic shape optimizer (ultra-compact <0.1 dB Y-branch) + foundry GDS export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "design_length_um": {"type": "number"},
                "max_iterations": {"type": "integer"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_mrr_ep",
        "description": "Microring Resonator Exceptional Point (MRR-EP) & Non-Hermitian Photonics Engine: single-ring chiral CW/CCW EP2, fab-immune bus-mirror Exceptional Surface (ES), N-ring higher-order PT EP2/EP3/EP4 (eps^(1/N)), bus-coupled Anti-PT EP, dynamic CW/CCW topological encircling, Petermann K_P noise metrology, 2D-FEM gap synthesis & GDS export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "regime": {"type": "string", "description": "chiral_single_ring | exceptional_surface | pt_ep_n | anti_pt_bus | ep_encircling"},
                "order_n": {"type": "integer", "description": "Order N (2, 3, or 4) for pt_ep_n"},
                "coupling_j_ghz": {"type": "number"},
                "perturbation_ghz": {"type": "number"},
                "synthesize_fem_gap": {"type": "boolean"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_opa_lidar",
        "description": "Live first-principles 1D/2D Optical Phased Array & LiDAR engine (2D-FEM emitter & mutual coupling + continuous Fraunhofer steering + SLSR + GDS).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "core_material": {"type": "string"},
                "num_antennas": {"type": "integer"},
                "array_pitch_um": {"type": "number"},
                "pitch_layout": {"type": "string", "description": "aperiodic | uniform | half_lambda"},
                "steer_theta_deg": {"type": "number"},
                "wavelength_nm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_slab_diffractive",
        "description": "Live first-principles 2D Angular-Spectrum Slab Rowland FPR Star Coupler & End-to-End Trainable On-Chip Diffractive PDDNN/EO-DPNN + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "diffractive_pddnn | rowland_fpr"},
                "core_material": {"type": "string"},
                "target_task": {"type": "string", "description": "beam_router | power_splitter | dft_unitary"},
                "num_diffractive_layers": {"type": "integer"},
                "num_phase_slots": {"type": "integer"},
                "fpr_length_um": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_eam_soa",
        "description": "Live first-principles GeSi Franz-Keldysh & InP MQW QCSE Electro-Absorption Modulator (2D-FEM + Airy/KK) and Traveling-Wave SOA / Er-EDWA Optical Amplifier + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "eam | soa | edwa"},
                "eam_type": {"type": "string", "description": "gesi_fke | inp_qcse"},
                "wavelength_nm": {"type": "number"},
                "eam_length_um": {"type": "number"},
                "pump_or_current_ma": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_gnlse_ppln",
        "description": "Live first-principles Single-Pass Waveguide Nonlinear Optics: 2D-FEM RK4IP GNLSE Supercontinuum/Dispersive-Wave & Single-Pass PPLN QPM SHG/SFG/DFG + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "ppln | gnlse"},
                "process": {"type": "string", "description": "shg | sfg | dfg"},
                "core_material": {"type": "string"},
                "pump_wavelength_nm": {"type": "number"},
                "pump_power_mw": {"type": "number"},
                "peak_power_w": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_routing_crossings",
        "description": "Live first-principles 2D-FDFD Self-Imaging MMI Waveguide Crossing, Milton-Burns CLMT Adiabatic Taper & Multi-Port Path-Matched PIC Auto-Router + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "crossing | taper | router"},
                "core_material": {"type": "string"},
                "mmi_width_um": {"type": "number"},
                "taper_length_um": {"type": "number"},
                "num_channels": {"type": "integer"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_isolator_mems",
        "description": "Live first-principles Ce:YIG Magneto-Optic 2D-FEM NRPS & Spatiotemporal EO Optical Isolators plus Hermite-FEM Electrostatic Pull-In Photonic MEMS Switch + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "isolator | mems"},
                "iso_type": {"type": "string", "description": "magneto_optic_ceyig | spatiotemporal_eo"},
                "beam_type": {"type": "string", "description": "cantilever | doubly_clamped"},
                "beam_length_um": {"type": "number"},
                "initial_gap_um": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_eom_rf_eye",
        "description": "Live HFSS-class EOM RF packaging ABCD (GSG pad/taper, 3D wirebond, flip-chip bump, thin-film load) -> complex S11/S21_RF/S21_EO + 100G-400G NRZ/PAM4 eye diagram, BER, IEEE TDECQ & MMSE FFE + Touchstone .s2p.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "core_material": {"type": "string", "description": "LN_Xcut | Si | BTO | AlN | ScAlN_20 | 4H-SiC"},
                "electrode_topology": {"type": "string", "description": "t_rail_cpw | gsg_cpw | gs_coplanar | vertical_microstrip | lumped_ring_gsg"},
                "substrate_type": {"type": "string", "description": "quartz | hr_si | undercut_si | std_si | sapphire"},
                "launch_type": {"type": "string", "description": "gsg_probe | wirebond | flip_chip_bump"},
                "wirebond_length_um": {"type": "number"},
                "bump_height_um": {"type": "number"},
                "modulation_format": {"type": "string", "description": "PAM4 | NRZ"},
                "baud_rate_gbaud": {"type": "number"},
                "v_pp_drive_v": {"type": "number"},
                "ffe_taps": {"type": "integer"},
                "fiber_length_km": {"type": "number"},
                "export_s2p": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_vernier_sil_gyro",
        "description": "Live External-Cavity Vernier Tunable Laser, Self-Injection-Locked (SIL) Ultra-Narrow-Linewidth Laser + Huang TRN Noise & Integrated RFOG Sagnac Optical Gyroscope + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "vernier_ecl | self_injection_locked | rfog"},
                "core_material": {"type": "string"},
                "ring1_radius_um": {"type": "number"},
                "ring2_radius_um": {"type": "number"},
                "ring_radius_um": {"type": "number"},
                "q_int": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_mrr_mwp",
        "description": "Live MRR Microwave Photonics: Cascaded True-Time Delay (TTD/OBFN), Ultra-Deep RF Notch Filter (RF Gain/NF/SFDR3), OEO Leeson Phase Noise & All-Optical Differentiator/Integrator + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "ttd_obfn | rf_notch_filter | oeo_oscillator | temporal_calculus"},
                "num_ttd_rings": {"type": "integer"},
                "calculus_op": {"type": "string", "description": "differentiator | integrator"},
                "pulse_fwhm_ps": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_eocomb_opo_ssb",
        "description": "Live Resonant EO Frequency Comb (Single/Coupled Ring), Synthetic Frequency Dimension (SFD), Kerr SSB Magnet-Free Passive Isolator & Integrated chi(3)/chi(2) MRR OPO + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "single_ring_eocomb | coupled_ring_eocomb | synthetic_freq_dim | kerr_ssb_isolator | chi3_opo | chi2_dropo"},
                "core_material": {"type": "string"},
                "pump_power_mw": {"type": "number"},
                "rf_mod_index_beta": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_oam_optomech_topo",
        "description": "Live Angular-Grating OAM Vortex Beam MRR Emitter, Cavity Optomechanics (OMIT/Cooling) & Microwave-to-Optical Quantum Transducer, and 1D SSH / 2D Hafezi Topological MRR Lattices + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "oam_vortex_mrr | cavity_optomechanics | quantum_transducer | ssh_1d | hafezi_2d_qh"},
                "target_oam_charge_l": {"type": "integer"},
                "laser_power_mw": {"type": "number"},
                "inject_edge_defect": {"type": "boolean"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_reservoir_switch_sensing",
        "description": "Live All-Optical Silicon MRR Photonic Reservoir Computer (XOR/NARMA-10), N×N Non-Blocking MRR Switch Matrix, Single-Nanoparticle Mode-Splitting Sizing & Dual-Comb Spectroscopy (DCS) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "photonic_reservoir | switch_fabric | nanoparticle_sizing | dual_comb_spectroscopy"},
                "prc_task": {"type": "string", "description": "delayed_xor | narma10"},
                "switch_ports_n": {"type": "integer"},
                "particle_radius_nm": {"type": "number"},
                "gas_species": {"type": "string", "description": "HCN | CO2 | CH4 | NH3"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_lab_inversion",
        "description": "Live Lab-to-Sim experimental data inversion: VNA .s2p RF de-embedding (Z0/n_RF/alpha/L_wb/C_pad), high-power Shark-Fin R_th/Q fit, oscilloscope transient bi-exponential BIC fit & OSA lab-vs-sim overlay.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "vna_s2p_deembed | sharkfin_fit | transient_step_fit | lab_vs_sim_overlay"},
                "data_path": {"type": "string"},
                "electrode_length_mm": {"type": "number"},
                "input_power_mw": {"type": "number"},
                "step_edge": {"type": "string", "description": "rising | falling"},
            },
        },
    },
    {
        "name": "microring_generic_2d_fdfd",
        "description": "Universal arbitrary-layout 2D full-wave Maxwell TE/TM FDFD (2.5D EIM + SC-PML) solver for parametric PIC primitives or ANY uploaded .GDS polygon layout returning S-parameters & 2D field map.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "structure": {"type": "string", "description": "mmi_1x2 | bend_90 | y_splitter | ring_coupler | gds_import"},
                "polarization": {"type": "string", "description": "TE | TM"},
                "core_material": {"type": "string"},
                "gds_path": {"type": "string"},
                "wavelength_nm": {"type": "number"},
                "num_wavelengths": {"type": "integer"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_mpw_floorplan_lvs",
        "description": "Chip-level MPW die floorplan generator (127/250 um fiber array, fiducials, CMP dummy fill density audit) & geometric Optical LVS (connectivity, min bend radius curvature & waveguide collision check).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "mpw_floorplan | optical_lvs"},
                "die_width_um": {"type": "number"},
                "die_height_um": {"type": "number"},
                "gds_path": {"type": "string"},
                "min_bend_radius_um": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_cryo_snspd_iiiv",
        "description": "Live Cryogenic 4 K/10 mK Debye tuning audit, 2D-FEM Waveguide SNSPD (NbN/WSi/MoSi SDE/L_k/jitter), Heterogeneous III-V-on-Si hybrid taper (Gamma_MQW) & Quantum Squeezing Loss-Chain / Microcomb Timing Jitter.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "waveguide_snspd | cryo_tuning_audit | heterogeneous_iiiv | quantum_loss_chain | microcomb_timing_jitter"},
                "snspd_material": {"type": "string", "description": "NbN | WSi | MoSi"},
                "temperature_k": {"type": "number"},
                "bonding_oxide_nm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_ramzi_suite",
        "description": "Live RAMZI physics suite: active ring-modulated linearized RAMZI (single/dual-ring push-pull SFDR3/IMD3/Floquet S21_EO), multi-ring box-like IIR RAMZI filter (Elliptic/Chebyshev/Butterworth all-pass decomposition), and large-signal RAMZI vs MZM PAM4 eye/RLM/TDECQ link + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "ramzi_linearized_modulator | ramzi_box_filter | ramzi_large_signal_link"},
                "ramzi_arch": {"type": "string", "description": "dual_ring_push_pull | single_ring"},
                "filter_prototype": {"type": "string", "description": "elliptic | chebyshev1 | chebyshev2 | butterworth | interleaver_1ring"},
                "filter_order_n": {"type": "integer"},
                "bw_fraction_of_fsr": {"type": "number"},
                "modulation_format": {"type": "string", "description": "PAM4 | NRZ"},
                "baud_rate_gbaud": {"type": "number"},
                "modulation_depth": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_multi_mrr",
        "description": "Live Multi-MRR suite: arbitrary multi-ring coupled networks (CROW/SCISSOR/2D Grid/Nested/Taiji), CRIT/EIT slow-light vs Autler-Townes Splitting & Fano switch, 2/3/4-ring extended-FSR Vernier & 4/8/16-ch WDM MRR bank, and wafer fabrication disorder Monte-Carlo + thermal-crosstalk multi-heater auto-alignment + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "coupled_mrr_network | multi_mrr_eit_ats_fano | multi_mrr_vernier_wdm | multi_mrr_disorder_tuning"},
                "network_topology": {"type": "string", "description": "crow_chain | scissor_array | grid_2d | nested_concentric | taiji_feedback"},
                "num_rings": {"type": "integer"},
                "eit_scheme": {"type": "string", "description": "direct_bright_dark | indirect_bus_scissor"},
                "vernier_mode": {"type": "string", "description": "vernier_cascade | wdm_mux_bank"},
                "wdm_channels": {"type": "integer"},
                "disorder_sigma_w_nm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_ramzi_multi_mrr_eom",
        "description": "Live RAMZI & Multi-MRR EOM deep physics suite: multiphysics Si-PN TCAD / TFLN RF-packaging co-optimized RAMZI EOM, dual-ring Photonic Molecule EO Frequency Shifter / CS-SSB (exact non-RWA Floquet), CROW slow-light traveling-wave EOM (V_piL compression & velocity matching), 5th-order SFDR5 dual-drive RAMZI (T''=T'''=T^(5)=0), and Coherent I/Q RAMZI (16/64-QAM EVM) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "multiphysics_ramzi_eom | photonic_molecule_eo | crow_slow_light_eom | high_order_ramzi_and_iq"},
                "platform_mode": {"type": "string", "description": "si_pn_depletion | tfln_pockels_rf"},
                "pn_junction_type": {"type": "string", "description": "lateral_pn | l_shaped_pn | u_shaped_pn"},
                "high_order_mode": {"type": "string", "description": "sfdr5_cascaded_ramzi | iq_ramzi_qam"},
                "qam_order": {"type": "integer", "description": "16 or 64"},
                "crow_num_rings": {"type": "integer"},
                "crow_core_material": {"type": "string", "description": "LN_Xcut | Si"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_coupled_cavity_nonlinear",
        "description": "Live Coupled-Cavity & RAMZI Nonlinear Photonics suite: true 2-field coupled SSFM LLE microcomb (high-efficiency pump-recycled platicon / dimer soliton molecule / tunable AMX dispersive wave), CROW slow-light enhanced SHG (S^2) & FWM (S^4) with optimal N_opt, octave-spanning Dichroic MZI/RAMZI nonlinear cavity (1550/775 nm TFLN & 1550/750 nm 4H-SiC), auxiliary-ring AMX exact dispersion phase matching, and dual coupled Kerr optical diode + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string", "description": "coupled_dual_ring_lle | crow_slow_light_nonlinear | dichroic_ramzi_nonlinear_cavity | multi_ring_phase_matching | coupled_kerr_optical_diode"},
                "lle_regime": {"type": "string", "description": "high_eff_pump_recycled | dimer_soliton_molecule | tunable_amx_dw"},
                "nl_process": {"type": "string", "description": "fwm_chi3 | shg_chi2"},
                "dichroic_process": {"type": "string", "description": "tfln_shg_1550_775 | sic_fwm_bs_1550_750"},
                "pm_process": {"type": "string", "description": "sic_fwm_bs_qfc | tfln_shg"},
                "initial_mismatch_ghz": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_multi_mechanism_comb",
        "description": "Live Multi-Mechanism Frequency Comb suite: coupled dual-envelope Chi(2)-Chi(3) Quadratic/Pockels dual-band (f+2f) comb with GVM & QPM, time-domain EO+Kerr / synchronous pulse-pumped hybrid LLE with multilayer CPW RF walk-off, PhCR multi-harmonic corrugation + bidirectional CW/CCW Platicon LLE, Turnkey Self-Injection-Locked (SIL) microcomb feedback phase map, crystalline Raman-vs-Kerr FSR avoidance / Stokes soliton & cascaded multi-order Brillouin comb, and gain-cavity Haus/CQGLE AM/FM mode-locked laser comb + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "chi2_quadratic_comb | eo_kerr_hybrid_comb | phcr_bidirectional_comb | turnkey_sil_soliton | raman_brillouin_comb | mode_locked_laser_comb"},
                "submode": {"type": "string", "description": "pockels_soliton_dual_band | cascaded_chi2_normal_disp | eo_pinned_kerr_soliton | pulse_pumped_sync_comb | raman_kerr_competition | cascaded_sbs_comb | passive_am_mll | fm_chirped_comb"},
                "core_material": {"type": "string", "description": "LN_Xcut | LT_Xcut | Si3N4 | 4H-SiC | AlN | AlGaAs | GaP | Diamond | Si"},
                "mll_gain_platform": {"type": "string", "description": "InP_MQW | QD_on_Si | Er_TFLN | Er_Si3N4"},
                "ring_radius_um": {"type": "number"},
                "pump_power_mw": {"type": "number"},
                "phcr_corrugation_nm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_comb_engineering_suite",
        "description": "Live Octave-Spanning f-2f Self-Referenced Comb + Broadband Pulley Coupler (vs Point Coupler Q_ext) + Thermal Recoil / Auxiliary Laser & Optical Frequency Division (OFD) microwave phase noise, AND 9-platform Multi-Material Microcomb Benchmark with live parasitic LLE audits (TFLN photorefractive vs LiTaO3, AlGaAs 3PA + thermal, Si 1550 nm 0V vs -15V PIN carrier sweep-out) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "octave_f2f_pulley_comb | material_comb_benchmark"},
                "submode": {"type": "string", "description": "tfln_vs_litao3_pr | algaas_3pa_thermal | si_pin_sweepout"},
                "core_material": {"type": "string", "description": "Si3N4 | 4H-SiC | LT_Xcut | LN_Xcut | AlGaAs"},
                "ring_radius_um": {"type": "number"},
                "pulley_wrap_deg": {"type": "number"},
                "pump_power_mw": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_swg_photonics_suite",
        "description": "Live Subwavelength Grating (SWG) Nanophotonics suite (2nd-order Rytov anisotropic tensor + 2D-FEM): broadband SWG-DC/MMI/PBS, metamaterial SWG edge spot-size converter & single-etch 220 nm SWG grating coupler, and trapezoidal-pillar anti-bend-loss SWG-MRR (extending existing SWG-MRR) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "swg_broadband_dc_mmi | swg_io_couplers | swg_trapezoidal_bend_mrr"},
                "submode": {"type": "string", "description": "swg_dc | swg_mmi | swg_pbs | swg_edge_coupler | swg_grating_coupler | trapezoidal_bend_mrr"},
                "core_material": {"type": "string", "description": "Si | Si3N4 | 4H-SiC"},
                "swg_period_nm": {"type": "number"},
                "duty_cycle": {"type": "number"},
                "bend_radius_um": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_phc_nanocavity_suite",
        "description": "Live 1D & 2D Photonic Crystal (PhC) suite: Quan-Loncar deterministic 1D PhC nanobeam cavity (dielectric/air mode, Bloch mirror strength, Fourier light-cone Q_rad, V_eff, Purcell F_P), exact Ho-Chan-Soukoulis 2D PWE Gamma-M-K-Gamma bands / W1 slow-light NDBP / Akahane L3 nanocavity, and C6->C3 Honeycomb Valley-Hall Topological PhC (Berry curvature, C_v=+/-0.5, 120-deg Z-bend) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "phc_1d_nanobeam_cavity | phc_2d_pwe_bands_cavity | phc_valley_hall_topological"},
                "submode": {"type": "string", "description": "dielectric_mode | air_mode | triangular_te_gap | w1_slow_light | l3_purcell_cavity | honeycomb_valley_hall"},
                "core_material": {"type": "string", "description": "Si | Si3N4 | 4H-SiC | AlN | GaP"},
                "hole_radius_over_a": {"type": "number"},
                "l3_end_shift_over_a": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_slot_plasmonic_rcwa",
        "description": "Live exact de Rham 2D Vector Maxwell FEM for Vertical SOH Slot, Horizontal Slot & Au Hybrid Plasmonic Waveguide (complex Drude-Lorentz Au, V_pi*L, A_eff/A_0), strict 1D RCWA with Li inverse rule & Redheffer S-matrix (1e-14 unitarity) + Hyperbolic Metalens ASM focusing PSF, and Broadband Sagnac Loop Mirror / Folded Half-V_pi Cavity + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "slot_hybrid_plasmonic_wg | rcwa_metasurface_metalens | sagnac_loop_and_codegen"},
                "submode": {"type": "string", "description": "vertical_slot_soh | horizontal_slot | hybrid_plasmonic_hpw | rcwa_grating | metalens_design | sagnac_mirror | sagnac_folded_cavity | export_scripts"},
                "core_material": {"type": "string", "description": "Si | Si3N4 | 4H-SiC"},
                "slot_gap_nm": {"type": "number"},
                "slot_index": {"type": "number"},
                "rcwa_pol": {"type": "string", "description": "TE | TM"},
                "rcwa_period_nm": {"type": "number"},
                "rcwa_height_nm": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_coherent_td_dml_suite",
        "description": "Live 400G/800G Coherent DP-QPSK/16-QAM/64-QAM Transceiver (4x4 MMI 90-deg hybrid + BPD + Wiener phase noise + pilot-aided BPS DSP), Causal Time-Domain PIC Circuit Netlist (1024-pt Schur-complement FFT + IEEE Touchstone .sNp black-box importer), and Direct-Modulated DFB/DBR Laser (DML) coupled RK4 rate equations (f_R, K-factor, RIN, NRZ frequency chirp) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "coherent_dp_qam_link | pic_time_domain_netlist | dml_laser_dynamics"},
                "submode": {"type": "string", "description": "dp_16qam | dp_qpsk | dp_64qam | pulse_propagation | pam4_circuit_td | snp_blackbox_import | small_signal_rin | large_signal_chirp"},
                "baud_rate_gbaud": {"type": "number"},
                "osnr_db": {"type": "number"},
                "combined_linewidth_khz": {"type": "number"},
                "snp_file_path": {"type": "string"},
                "dml_bias_ma": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_export_scripts",
        "description": "1-Click Foundry & Verification Code Generator: emits runnable `gdsfactory` Python layout code AND Ansys Lumerical MODE/FDTD `.lsf` verification script for MRR Pulley, MZI Modulator, SWG-MRR, or SOH Slot Waveguide.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "string", "description": "mrr_pulley | mzi_modulator | swg_mrr | slot_soh"},
                "core_material": {"type": "string", "description": "Si | Si3N4 | LN_Xcut | 4H-SiC"},
                "wavelength_nm": {"type": "number"},
                "output_dir": {"type": "string"},
            },
        },
    },
    {
        "name": "microring_photonic_naf_pcm",
        "description": "8-Topology On-Chip Photonic Nonlinear Activation (T1-T8 O-E-O / All-Optical, receiverless R_L*C_tot GBW, fresh-supply cascadability, 4-boundary B1-B4 fJ/op energy audit) AND Multi-Pulse Non-Volatile PCM Kinetics (50-pulse SET / 2-pulse RESET, IL_pi ranking, 4 heaters, drift ENOB & write amortization N_inf*).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "photonic_naf_suite | pcm_multilevel_suite"},
                "topology": {"type": "string", "description": "T1_to_mrm | T2_receiverless_pd_mrm | T3_signed_bpd_mrm | T4_coherent_modrelu_mzi | T5_tia_pd_mzm | T6_pd_eam_ito | T7_all_optical_kerr_fcd_mrr | T8_direct_nonlinear_pd"},
                "pcm_material": {"type": "string", "description": "Sb2Se3 | Sb2S3 | GSST | SGSST | GST | In3SbTe2 | VO2"},
                "r_load_ohm": {"type": "number"},
                "n_set_pulses": {"type": "integer"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_bilayer_ferroelectric_aom",
        "description": "Bilayer Heterogeneous EO+TO MRR (Si/AlN, ScAlN/Si, Si/TFLN 2D-FEM supermode confinement, 2D Laplace dielectric screening, clamped GHz vs unclamped DC Pockels, ferroelectric coercive breakdown margin) AND Suspended Piezo-MEMS S0-Lamb/FBAR/HBAR Acousto-Optic MZM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "bilayer_eo_to_mrr | suspended_piezo_aom"},
                "upper_eo_material": {"type": "string", "description": "AlN | ScAlN_10 | ScAlN_20 | ScAlN_30 | LN_Xcut | LT_Xcut"},
                "piezo_material": {"type": "string", "description": "ScAlN_30 | ScAlN_20 | AlN | LN_Xcut"},
                "acoustic_mode": {"type": "string", "description": "S0_lamb | FBAR_thickness | HBAR_overtone"},
                "polarization": {"type": "string", "description": "TM0 | TE0"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_metasurface_2d_midir_thz",
        "description": "True 2D-Periodic Full-Vector Maxwell RCWA Metasurface (Li 2D factorization + Rumpf S-matrix, Mie/qBIC finite-NA Cassegrain broadening, Mid-IR SEIRA cross, chiral CD) AND Mid-IR Kirchhoff Thermal Emitter / LWIR Cooling, s-SNOM 2D Polariton Fringe Fitter (hBN/a-MoO3/Graphene) & 0.1-3 THz RIM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "rcwa_2d_metasurface | thermal_emitter | ssnom_polariton | thz_rim"},
                "structure": {"type": "string", "description": "si_pillar_array | qbic_asymmetric_bar | midir_cross_seira | chiral_l_metasurface"},
                "polariton_material": {"type": "string", "description": "alpha_MoO3 | hBN | Graphene"},
                "rim_tunable_element": {"type": "string", "description": "VO2 | MEMS | GaN_2DEG | Graphene"},
                "na_objective": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_ising_bayesian_thermal",
        "description": "Photonic Coherent Ising Machine (CIM/DOPO + CAC Max-Cut), Stochastic Photonic Bayesian NN (PBNN ECE/OOD AUROC), Hardware-Aware Photonic Training (PAT recovery) AND Multi-Layer Substrate Hankel-TMM 3D Thermal Green's Kernel + Shared Ground-Spine XT + Transient Time-Gating.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "coherent_ising_cim | bayesian_pbnn | hardware_aware_training | thermal_green_kernel"},
                "num_spins": {"type": "integer"},
                "graph_type": {"type": "string", "description": "mobius_ladder | random_3regular | weighted_maxcut"},
                "gate_pulse_us": {"type": "number"},
                "neighbor_pitch_um": {"type": "number"},
            },
        },
    },
    {
        "name": "microring_quantum_nonlinear_advanced",
        "description": "Selective Pump-Overcoupling FWM-BS QFC (r_p* ridge, C_cl*=1 vs C_Q*=1/3, Raman+SFWM noise photons), Integrated Quantum Circuits (Ryser Permanent Boson Sampling / GBS, Dual-Rail CNOT/CHSH, Frequency-Bin QFP, On-Chip BHD) AND Chirped/Dual-Period PPLN (SHG/THG), Photo-Induced EFISH chi(2) & TFLN DC Bias Drift/ITO.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "quantum_fwm_bs_overcoupling | boson_sampling_gbs | dual_rail_cnot_bell | frequency_bin_qfp | onchip_bhd_cv | chirped_ppln | photo_induced_efish | tfln_dc_drift_ito"},
                "core_material": {"type": "string"},
                "qfp_gate": {"type": "string", "description": "hadamard | pauli_x | qft3"},
                "cladding_state": {"type": "string", "description": "as_deposited_sio2 | annealed_sio2 | air_clad"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_general_eme_pml_yield",
        "description": "General Multi-Segment Bidirectional Eigenmode Expansion (General EME with exact unitary/passive Redheffer cascade), Complex Cylindrical SC-PML Vector Maxwell FEM (ultra-tight bend radiation & thin-BOX Si-substrate leakage) AND End-to-End Foundry 5-Corner + Monte-Carlo Link Yield Sign-Off.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "general_eme_propagator | cylindrical_pml_bend_leakage | foundry_signoff_mc_yield"},
                "preset": {"type": "string", "description": "spot_size_converter | adiabatic_mode_coupler | stepped_taper | corrugated_bragg_cell"},
                "bend_radius_um": {"type": "number"},
                "box_thickness_um": {"type": "number"},
                "link_type": {"type": "string", "description": "wdm_pam4 | coherent_dp16qam | wdm_nrz"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_fdtd_2d_timedomain",
        "description": "True 2D Time-Domain Yee Leapfrog Maxwell FDTD with staggered Roden-Gedney CPML, broadband DFT Poynting flux (R+T=1.000), Bragg cavity ring-down Q, 1x2 MMI, S-bend, Kerr chi(3) pulse SPM & Fresnel slab benchmark + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "structure": {"type": "string", "description": "bragg_cavity_ringdown | mmi_1x2_broadband | waveguide_bend_90 | kerr_nonlinear_pulse | slab_fresnel_bench"},
                "core_material": {"type": "string"},
                "polarization": {"type": "string", "description": "TEz | TMz"},
                "dx_um": {"type": "number"},
                "n_steps": {"type": "integer"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_bpm_3d_interlayer",
        "description": "True 3D Wide-Angle Pade(1,1) Strictly Unitary Split-Step BPM with imaginary-distance 3D eigenmode launcher: Si-to-Si3N4 multi-layer interlayer escalator, 3D directional coupler, 3D spot-size taper & 7-core waveguide lattice + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "interlayer_escalator | directional_coupler_3d | taper_3d_spot_size | waveguide_lattice_3d"},
                "lower_material": {"type": "string"},
                "upper_material": {"type": "string"},
                "length_um": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_eo_metaline_dpnn",
        "description": "On-Chip Electro-Optic Metaline (PhC-GT cavity, Kerker/Huygens dual-cavity continuous slab, zero-chirp balanced 2x2-MMI + Twin-GT complex modulator) AND Multi-Layer Complex-Weight Slab EO-DPNN (Wirtinger complex backprop vs phase-only) + GDS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "onchip_eo_metaline | complex_slab_eodpnn"},
                "architecture": {"type": "string", "description": "phc_gt_single | huygens_dual_cavity | balanced_mmi_twin_gt"},
                "core_material": {"type": "string"},
                "cladding_window": {"type": "string", "description": "air_window | sio2_filled"},
                "num_layers": {"type": "integer"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_fiber_packaging_2dgc",
        "description": "2D Polarization-Splitting Grating Coupler (2D-GC rhombic tilt, PDL, PER + GDS), 6-DOF Fiber Array Unit (FAU) + Ball/GRIN Micro-Lens ABCD Packaging & Fresnel FP ripple, AND Exact Bessel LP_lm Few-Mode Fiber Eigenmodes + DMGD.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "twod_grating_coupler | fau_packaging_lenses | few_mode_fiber_lp"},
                "lens_type": {"type": "string", "description": "ball_lens | grin_lens"},
                "core_radius_um": {"type": "number"},
                "launch_offset_um": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_laser_apd_midir_link",
        "description": "Exact 2x2 Coupled-Wave TMM Semiconductor Laser (QWS-DFB / Uniform-DFB / DBR / FP exact complex threshold roots, SMSR, linewidth + GDS), McIntyre Excess-Noise Ge/Si & InGaAs APD Receiver vs PIN+TIA, AND Mid-IR QCL/ICL HITRAN Gas Sensing Link (NEA & 3-sigma ppb LOD).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "dfb_dbr_laser | avalanche_pd | midir_qcl_sensing_link"},
                "cavity_type": {"type": "string", "description": "qws_dfb | uniform_dfb | dbr | fp"},
                "platform": {"type": "string", "description": "Ge_Si_SACM | InGaAs_InP | InGaAs_InAlAs | Si_Visible"},
                "analyte": {"type": "string", "description": "CO2_4p26um | CH4_3p31um | CH4_7p66um | NO_5p26um | NH3_10p35um | N2O_4p53um"},
                "sensor_type": {"type": "string", "description": "suspended_wg | midir_mrr_cavity | seira_nanoantenna"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_stress_optic_fem",
        "description": "Live 2D Vector Quadratic Lagrange (ElementTriP2) Plane-Strain Thermo-Mechanical Elasticity FEM solving wafer cool-down CTE + biaxial intrinsic stress, core (sigma_xx, sigma_yy, sigma_zz) and photoelastic stress-induced birefringence (TE-TM).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "core_material": {"type": "string", "description": "Si3N4 | Si | ScAlN_20 | AlN | LN_Xcut"},
                "wg_width_um": {"type": "number"},
                "wg_height_um": {"type": "number"},
                "delta_t_k": {"type": "number"},
                "intrinsic_core_stress_mpa": {"type": "number"},
            },
        },
    },
    {
        "name": "microring_fmcw_cpo_robust_inv",
        "description": "Coherent Triangle-Chirp FMCW Photonic LiDAR (range-Doppler, coherence-limited SNR & k-clock), 1.6T-6.4T Co-Packaged Optics (CPO/LPO pJ/bit & Tbps/mm shoreline), AND 3-Corner Fabrication-Robust Minimax Adjoint 2D-FDFD Inverse Design (MFS filter + beta-continuation + GDS).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "description": "fmcw_lidar | cpo_codesign | robust_adjoint_inverse"},
                "architecture": {"type": "string", "description": "CPO_MRR_WDM | CPO_EAM_WDM | CPO_MZM_Coherent | Pluggable_DSP"},
                "device": {"type": "string", "description": "wdm_demux_1310_1550 | compact_bend_90 | mode_converter_te0_te1"},
                "aggregate_tbps": {"type": "number"},
                "export_gds": {"type": "boolean"},
            },
        },
    },
    {
        "name": "microring_eda_compact_compiler",
        "description": "Turnkey Electro-Photonic EDA Compiler: compiles live physical metrics into syntactically valid Verilog-A (.va), SPICE (.sp), gdsfactory (.py), Ansys Lumerical (.lsf), COMSOL Java (.java), MIT Meep (.py), and Flexcompute Tidy3D (.py) scripts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device_name": {"type": "string"},
                "device_type": {"type": "string", "description": "MRR_EOM | MZM_TFLN | Ge_PD"},
                "radius_um": {"type": "number"},
                "q_loaded": {"type": "number"},
                "v_pi_v": {"type": "number"},
                "export_files": {"type": "boolean"},
            },
        },
    },
]

_DISPATCH = {
    "microring_status": lambda _args: agent_status(),
    "microring_width_cutoff": agent_width_cutoff,
    "microring_design_mrr": agent_design_mrr,
    "microring_sweep_mrr": agent_sweep_mrr,
    "microring_inspect_gds": agent_inspect_gds,
    "microring_fit_spectrum": agent_fit_spectrum,
    "microring_fab_tolerance": agent_fab_tolerance,
    "microring_active_tuning": agent_active_tuning,
    "microring_io_coupler": agent_io_coupler,
    "microring_high_q_fdtd": agent_high_q_fdtd,
    "microring_design_mzi": agent_design_mzi,
    "microring_eom_multiphysics": agent_eom_multiphysics,
    "microring_pdk_drc": agent_pdk_drc,
    "microring_prism_optimize": agent_prism_optimize,
    "microring_wdm_link": agent_wdm_link,
    "microring_nonlinear_lle": agent_nonlinear_lle,
    "microring_advanced_mrr": agent_advanced_mrr,
    "microring_swg_phc": agent_swg_phc,
    "microring_saw_sbs": agent_saw_sbs,
    "microring_nanoantenna_tcmt": agent_nanoantenna_tcmt,
    "microring_2d_material_mrr": agent_2d_material_mrr,
    "microring_photodetector": agent_photodetector,
    "microring_polarization_mdm": agent_polarization_mdm,
    "microring_pcm_photonics": agent_pcm_photonics,
    "microring_photonic_computing": agent_photonic_computing,
    "microring_wbg_awg": agent_wbg_awg,
    "microring_pic_netlist": agent_pic_netlist,
    "microring_inverse_adjoint": agent_inverse_adjoint,
    "microring_mrr_ep": agent_mrr_ep,
    "microring_opa_lidar": agent_opa_lidar,
    "microring_slab_diffractive": agent_slab_diffractive,
    "microring_eam_soa": agent_eam_soa,
    "microring_gnlse_ppln": agent_gnlse_ppln,
    "microring_routing_crossings": agent_routing_crossings,
    "microring_isolator_mems": agent_isolator_mems,
    "microring_eom_rf_eye": agent_eom_rf_eye,
    "microring_vernier_sil_gyro": agent_vernier_sil_gyro,
    "microring_mrr_mwp": agent_mrr_mwp,
    "microring_eocomb_opo_ssb": agent_eocomb_opo_ssb,
    "microring_oam_optomech_topo": agent_oam_optomech_topo,
    "microring_reservoir_switch_sensing": agent_reservoir_switch_sensing,
    "microring_lab_inversion": agent_lab_inversion,
    "microring_generic_2d_fdfd": agent_generic_2d_fdfd,
    "microring_mpw_floorplan_lvs": agent_mpw_floorplan_lvs,
    "microring_cryo_snspd_iiiv": agent_cryo_snspd_iiiv,
    "microring_ramzi_suite": agent_ramzi_suite,
    "microring_multi_mrr": agent_multi_mrr,
    "microring_ramzi_multi_mrr_eom": agent_ramzi_multi_mrr_eom,
    "microring_coupled_cavity_nonlinear": agent_coupled_cavity_nonlinear,
    "microring_multi_mechanism_comb": agent_multi_mechanism_comb,
    "microring_comb_engineering_suite": agent_comb_engineering_suite,
    "microring_swg_photonics_suite": agent_swg_photonics_suite,
    "microring_phc_nanocavity_suite": agent_phc_nanocavity_suite,
    "microring_slot_plasmonic_rcwa": agent_slot_plasmonic_rcwa,
    "microring_coherent_td_dml_suite": agent_coherent_td_dml_suite,
    "microring_export_scripts": agent_export_scripts,
    "microring_photonic_naf_pcm": agent_photonic_naf_pcm,
    "microring_bilayer_ferroelectric_aom": agent_bilayer_ferroelectric_aom,
    "microring_metasurface_2d_midir_thz": agent_metasurface_2d_midir_thz,
    "microring_ising_bayesian_thermal": agent_ising_bayesian_thermal,
    "microring_quantum_nonlinear_advanced": agent_quantum_nonlinear_advanced,
    "microring_general_eme_pml_yield": agent_general_eme_pml_yield,
    "microring_fdtd_2d_timedomain": agent_fdtd_2d_timedomain,
    "microring_bpm_3d_interlayer": agent_bpm_3d_interlayer,
    "microring_eo_metaline_dpnn": agent_eo_metaline_dpnn,
    "microring_fiber_packaging_2dgc": agent_fiber_packaging_2dgc,
    "microring_laser_apd_midir_link": agent_laser_apd_midir_link,
    "microring_stress_optic_fem": agent_stress_optic_fem,
    "microring_fmcw_cpo_robust_inv": agent_fmcw_cpo_robust_inv,
    "microring_eda_compact_compiler": agent_eda_compact_compiler,
}


def handle_mcp_request(msg: dict) -> dict | None:
    """Process a single JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if req_id is None:
        # JSON-RPC notification (e.g., notifications/initialized)
        return None

    if method == "initialize":
        proto = params.get("protocolVersion", "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "microring-studio", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        if name not in _DISPATCH:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool '{name}'"},
            }
        try:
            res = _DISPATCH[name](args)
            compact = json.dumps(res, separators=(",", ":"))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": compact}], "isError": False},
            }
        except Exception as exc:
            err_txt = json.dumps({"error": str(exc), "trace": traceback.format_exc()[-300:]}, separators=(",", ":"))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": err_txt}], "isError": True},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method '{method}' not supported"},
    }


def run_mcp_stdio() -> None:
    """Run JSON-RPC 2.0 line-delimited MCP server over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_mcp_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_mcp_stdio()
