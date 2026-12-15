"""Token-Minimal Local-Compute Tooling for AI Agents (`Codex`, `Claude`, `Antigravity`, `Ollama`).

Design philosophy:
  1. **100% Local Physics Execution**: 2D vector FEM eigenmodes (with persistent SSD mode
     caching), spatial pulley/point/racetrack CMT integrals, GPU/AMX/CPU broadband TMM
     spectra, GDSII polygon extraction, and BIC curve fitting run entirely on local hardware.
  2. **Zero Array Dumping (<150 Tokens per Call)**: Large arrays (`wavelength_nm`, `thru_dB`,
     2D mode fields, GDS vertex lists) are written to local `.csv`/`.gds` files under
     `outputs/agent_runs/`, while stdout / MCP returns ONLY compact scalar KPIs + file paths.
"""
from __future__ import annotations

from dataclasses import fields, replace
import math
import os
from pathlib import Path
import time

import numpy as np

from .active_tuning import export_lumerical_interconnect_bundle, run_active_tuning_analysis
from .acousto_optic_saw import (
    SAWAcoustoOpticConfig,
    SBSBrillouinConfig,
    simulate_saw_acousto_optic_mrr,
    simulate_sbs_brillouin_mrr,
)
from .advanced_mrr import (
    EulerBendConfig,
    HighOrderFilterConfig,
    LargeSignalTDCMTConfig,
    MZICoupledMRRConfig,
    PhotonicMoleculeConfig,
    SensorAthermalConfig,
    design_euler_racetrack_bend,
    simulate_high_order_mrr_filter,
    simulate_large_signal_td_cmt_modulator,
    simulate_mrr_sensor_and_athermal,
    simulate_mzi_coupled_mrr,
    simulate_photonic_molecule,
)
from .quantum_and_laser_mrr import (
    MRRLaserConfig,
    QuantumSFWMConfig,
    simulate_mrr_laser,
    simulate_quantum_sfwm_mrr,
)
from .swg_and_phc_mrr import (
    PhCMicroringConfig,
    SWGMicroringConfig,
    simulate_phc_microring,
    simulate_swg_microring,
)
from .nanoantenna_tcmt import (
    NanoantennaTCMTConfig,
    fit_nanoantenna_tcmt_spectrum,
    simulate_nanoantenna_tcmt,
)
from .photodetector_oeo import (
    OEONeuronConfig,
    WaveguidePDConfig,
    simulate_oeo_neuron,
    simulate_waveguide_photodetector,
)
from .polarization_mdm import (
    PBSMDMConfig,
    PSRConfig,
    simulate_pbs_or_mdm,
    simulate_psr_rotator,
)
from .pcm_photonics import (
    PCMMRRConfig,
    PCMThermalPulseConfig,
    simulate_pcm_mrr_switch,
    simulate_pcm_thermal_pulse,
)
from .photonic_computing import (
    MRRWeightBankConfig,
    MZIMeshConfig,
    simulate_mrr_weight_bank,
    simulate_mzi_unitary_mesh,
)
from .wbg_and_awg import (
    AWGConfig,
    WaveguideBraggConfig,
    simulate_awg_demux,
    simulate_waveguide_bragg_grating,
)
from .pic_circuit_netlist import PICNetlistConfig, simulate_pic_circuit_netlist
from .inverse_design_adjoint import AdjointInverseConfig, optimize_inverse_photonic_device
from .photonic_naf_pcm_suite import (
    PCMMultilevelConfig,
    PhotonicNAFConfig,
    simulate_pcm_multilevel_suite,
    simulate_photonic_naf_suite,
)
from .bilayer_ferroelectric_aom import (
    BilayerEOTOMRRConfig,
    SuspendedPiezoAOMConfig,
    simulate_bilayer_eo_to_mrr,
    simulate_suspended_piezo_aom_mzm,
)
from .metasurface_2d_midir_thz import (
    MidIRThermalPolaritonTHzConfig,
    RCWA2DMetasurfaceConfig,
    simulate_2d_rcwa_metasurface,
    simulate_midir_thermal_polariton_thz,
)
from .photonic_ising_bayesian_thermal import (
    PhotonicIsingBayesianConfig,
    ThermalGreenKernelConfig,
    simulate_multilayer_thermal_green_kernel,
    simulate_photonic_ising_bayesian,
)
from .quantum_nonlinear_advanced_suite import (
    ChirpedPPLNEFISHDriftConfig,
    IntegratedQuantumCircuitConfig,
    QuantumFWMBSOvercouplingConfig,
    simulate_chirped_ppln_efish_drift,
    simulate_integrated_quantum_circuits,
    simulate_quantum_fwm_bs_overcoupling,
)
from .general_eme_pml_yield import (
    CylindricalPMLBendConfig,
    FoundrySignoffYieldConfig,
    GeneralEMEConfig,
    simulate_cylindrical_pml_bend_leakage,
    simulate_foundry_signoff_mc_yield,
    simulate_general_eme_propagator,
)
from .fdtd_2d_timedomain import FDTD2DConfig, simulate_2d_fdtd_timedomain
from .bpm_3d_interlayer import BPM3DConfig, simulate_3d_bpm_interlayer
from .metaline_eodpnn_suite import (
    ComplexSlabEODPNNConfig,
    OnChipEOMetalineConfig,
    simulate_complex_slab_eodpnn,
    simulate_onchip_eo_metaline,
)
from .fiber_packaging_2dgc import (
    FAUPackagingLensConfig,
    FewModeFiberConfig,
    TwoDGratingCouplerConfig,
    simulate_2d_polarization_grating,
    simulate_fau_packaging_and_lenses,
    simulate_few_mode_fiber_lp_modes,
)
from .active_laser_apd_midir_link import (
    AvalanchePDConfig,
    DFBDBRLaserConfig,
    MidIRSensingLinkConfig,
    simulate_avalanche_photodiode,
    simulate_dfb_dbr_fp_laser,
    simulate_midir_qcl_sensing_link,
)
from .stress_fmcw_cpo_inv_eda import (
    CPOSystemCoDesignConfig,
    EDACompactModelConfig,
    FMCWLiDARConfig,
    RobustAdjointInverseConfig,
    ThermoMechStressOpticConfig,
    generate_eda_compact_models_and_scripts,
    simulate_cpo_system_codesign,
    simulate_fmcw_coherent_lidar,
    simulate_robust_adjoint_inverse_design,
    simulate_thermomech_stress_optic_fem,
)
from .fab_tolerance import (
    export_fab_bias_array_gds,
    run_fabrication_error_analysis,
    run_foundry_process_corners,
)
from .foundry_pdk import (
    FOUNDRY_PDK_CATALOG,
    build_pn_heater_ring_modulator_gds,
    export_pdk_csv_tables,
    extract_3d_electrical_lvs,
    load_pdk_from_csv_dir,
    run_gds_polygon_drc,
    solve_gds_cutline_multiphysics,
)
from .coherent_svd_mesh_suite import (
    BroadbandClementsBEOLConfig,
    MZIMeshCalibrationAuditConfig,
    OpticalConv2DReceiverConfig,
    SVDMatrixMultiplierConfig,
    simulate_broadband_beol_clements_mesh,
    simulate_mzi_mesh_thermal_and_coupler_calibration,
    simulate_optical_conv2d_receiver_benchmark,
    simulate_svd_optical_matrix_multiplier,
)
from .gds_bridge import (
    analyze_uploaded_gds,
    export_sweep_array_gds,
    write_klayout_layer_props,
)
from .hardware_accel import detect_hardware_profile, run_compute_benchmark
from .io_couplers import (
    design_butt_edge_coupler,
    design_grating_coupler,
    export_io_coupler_gds,
    export_io_coupler_interconnect,
)
from .materials import C0_M_PER_S, MATERIAL_CATALOG
from .mrr_cmt_fit_predict import fit_multi_resonance_spectrum, fit_single_resonance_cmt
from .mrr_topologies import (
    MRRDesignConfig,
    TOPOLOGY_CATALOG,
    analyze_high_q_fdtd_convergence,
    export_coupler_cutout_gds,
    export_mrr_gds,
    get_default_output_root,
    simulate_mrr_topology,
)
from .mzi_interferometer import (
    MZIDesignConfig,
    export_mzi_gds,
    export_mzi_interconnect_bundle,
    simulate_mzi,
)
from .eom_electrode import (
    EOMElectrodeConfig,
    analyze_eo_wafer_orientation,
    design_eom_electrode,
    export_eom_electrode_gds,
    export_eom_rf_interconnect_bundle,
)
from .eom_rf_link_eye import (
    EOMRFLinkConfig,
    simulate_eom_eye_ber_link,
    simulate_eom_rf_packaging,
)
from .multiphysics_tcad import (
    PNDopingTCADConfig,
    ThermalSimConfig,
    export_pn_doping_gds,
    export_tcad_data_bundle,
    export_thermal_shifter_gds,
    simulate_cointegrated_pn_heater_ring,
    simulate_pn_doping_tcad,
    simulate_thermal_phase_shifter,
)
from .prism_optimizer import (
    PRISM_PROBLEM_CATALOG,
    audit_mrr_and_pn_physics_closure,
    run_prism_closed_loop_optimizer,
)
from .sweeps import run_mrr_parameter_sweep, run_waveguide_width_sweep
from .nonlinear_lle import (
    FWMBSConfig,
    LLEConfig,
    SHGConfig,
    ThermalKerrBistabilityConfig,
    compute_resonator_dispersion_and_nl,
    simulate_chi2_shg_resonator,
    simulate_fwm_bragg_scattering,
    simulate_lle_microcomb,
    simulate_thermal_kerr_bistability,
)
from .wdm_link import WDMLinkConfig, simulate_wdm_microring_link
from .twod_materials_mrr import TWOD_MATERIAL_CATALOG, TwoDMaterialMRRConfig, list_2d_materials, simulate_2d_material_mrr
from .ep_microring import MRRExceptionalPointConfig, simulate_mrr_exceptional_point
from .optical_phased_array import OPALiDARConfig, simulate_optical_phased_array
from .slab_diffractive_pic import SlabDiffractiveConfig, simulate_slab_diffractive_pic
from .eam_and_soa import EAMConfig, OpticalAmplifierConfig, simulate_eam_modulator, simulate_optical_amplifier
from .waveguide_nonlinear_gnlse import GNLSEConfig, PPLNQPMConfig, simulate_gnlse_supercontinuum, simulate_ppln_qpm
from .routing_and_crossings import AdiabaticTaperConfig, PICAutoRouterConfig, WaveguideCrossingConfig, route_pic_waveguides, simulate_adiabatic_taper, simulate_waveguide_crossing
from .isolator_and_mems import OpticalIsolatorConfig, PhotonicMEMSConfig, simulate_optical_isolator, simulate_photonic_mems_switch
from .mrr_lasers_gyro import MRRGyroscopeConfig, VernierSILLaserConfig, simulate_mrr_optical_gyroscope, simulate_vernier_sil_laser
from .mrr_microwave_photonics import MRRMWPConfig, simulate_mrr_mwp_processor
from .mrr_eocomb_opo_ssb import EOCombSFDConfig, MRROPOSSBConfig, simulate_eo_comb_and_sfd, simulate_mrr_opo_and_kerr_ssb
from .mrr_oam_optomech_topo import (
    MRROAMEmitterConfig,
    MRROptomechConfig,
    TopologicalMRRConfig,
    simulate_mrr_oam_emitter,
    simulate_mrr_optomechanics_transducer,
    simulate_topological_mrr_lattice,
)
from .mrr_reservoir_switch_sensing import (
    MRRSensingSpecConfig,
    MRRSystemAppConfig,
    simulate_mrr_nanoparticle_and_dcs,
    simulate_mrr_reservoir_and_switch,
)
from .lab_data_inversion import LabInversionConfig, simulate_lab_data_inversion
from .generic_2d_fdfd import Generic2DFDFDConfig, simulate_generic_2d_fdfd
from .chip_floorplan_optical_lvs import MPWFloorplanConfig, simulate_chip_floorplan_or_optical_lvs
from .cryo_snspd_iiiv_quantum import (
    CryoSNSPDConfig,
    HeterogeneousIIIVConfig,
    QuantumLossJitterConfig,
    simulate_cryo_photonics_and_snspd,
    simulate_heterogeneous_iiiv_taper,
    simulate_quantum_loss_chain_and_comb_jitter,
)
from .ramzi_suite import RAMZIConfig, simulate_ramzi_suite
from .multi_mrr_synthesis import MultiMRRConfig, simulate_multi_mrr_suite
from .ramzi_multi_mrr_eom import RAMZIMultiMRREOMConfig, simulate_ramzi_multi_mrr_eom
from .coupled_cavity_nonlinear import CoupledCavityNonlinearConfig, simulate_coupled_cavity_nonlinear
from .multi_mechanism_comb import MultiMechanismCombConfig, simulate_multi_mechanism_comb
from .comb_engineering_suite import CombEngineeringConfig, simulate_comb_engineering_suite
from .swg_photonics_suite import SWGSuiteConfig, simulate_swg_photonics_suite
from .phc_nanocavity_suite import PhCNanocavityConfig, simulate_phc_nanocavity_suite
from .slot_plasmonic_rcwa import SlotPlasmonicRCWAConfig, generate_foundry_scripts, simulate_slot_plasmonic_rcwa
from .coherent_td_dml_suite import CoherentTDDMLConfig, simulate_coherent_td_dml_suite

AGENT_OUT_DIR = Path(os.environ.get("MICRORING_AGENT_OUT", str(get_default_output_root() / "agent_runs")))


def _cfg_from_dict(d: dict) -> MRRDesignConfig:
    valid = {f.name for f in fields(MRRDesignConfig)}
    aliases = {
        "mat": "core_material",
        "material": "core_material",
        "clad": "clad_material",
        "top_clad": "top_clad_material",
        "top": "topology",
        "h_um": "film_height_um",
        "slab_um": "slab_height_um",
        "w_ring_um": "ring_width_um",
        "w_bus_um": "bus_width_um",
        "r_um": "ring_radius_um",
        "r2_um": "ring2_radius_um",
        "gap_um": "gap_thru_um",
        "ls_um": "straight_length_um",
        "theta_deg": "pulley_angle_thru_deg",
        "wl_nm": "wavelength_nm",
        "pol": "polarization",
        "loss_db_cm": "alpha_loss_db_per_cm",
        "dt_k": "delta_temp_k",
    }
    _mat_defaults = {
        "Si3N4": {"film_height_um": 0.40, "ring_width_um": 1.30, "bus_width_um": 1.00, "gap_thru_um": 0.52},
        "4H-SiC": {"film_height_um": 0.60, "ring_width_um": 1.10, "bus_width_um": 0.82, "gap_thru_um": 0.30},
        "LN_Xcut": {"film_height_um": 0.60, "slab_height_um": 0.30, "ring_width_um": 1.20, "bus_width_um": 1.00, "gap_thru_um": 0.38},
        "AlN": {"film_height_um": 0.45, "ring_width_um": 1.10, "bus_width_um": 0.90, "gap_thru_um": 0.35},
        "Ge": {"film_height_um": 2.00, "ring_width_um": 2.20, "bus_width_um": 2.20, "gap_thru_um": 0.45, "clad_material": "Air", "top_clad_material": "Air"},
    }
    mapped: dict = {}
    for k, v in d.items():
        if v is None:
            continue
        target_k = aliases.get(k, k)
        if target_k in valid:
            mapped[target_k] = v
    mat_name = mapped.get("core_material")
    if mat_name in _mat_defaults:
        for dk, dv in _mat_defaults[mat_name].items():
            mapped.setdefault(dk, dv)
    if "gap_thru_um" in mapped and "gap_drop_um" not in mapped:
        mapped["gap_drop_um"] = mapped["gap_thru_um"]
    return MRRDesignConfig(**mapped)


def agent_status() -> dict:
    """Return compact local compute profile + valid material/topology identifiers (~90 tokens)."""
    hw = detect_hardware_profile()
    bench = run_compute_benchmark(50_000)
    return {
        "os": f"{hw.os_name}-{hw.arch}",
        "backend": hw.selected_spectrum_backend,
        "cores": hw.physical_cores,
        "ram_avail_gb": hw.ram_available_gb,
        "cuda_gpu": hw.cuda_device_name,
        "tmm_mpts_s": bench["throughput_mpts_per_s"],
        "materials": list(MATERIAL_CATALOG.keys()),
        "topologies": list(TOPOLOGY_CATALOG.keys()),
        "pdks": list(FOUNDRY_PDK_CATALOG.keys()),
    }


def agent_width_cutoff(params: dict) -> dict:
    """Run local 2D FEM waveguide width sweep; save full CSV locally, return compact cutoff KPIs."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mat = str(params.get("core_material") or params.get("mat") or "Si3N4")
    pol = str(params.get("polarization") or params.get("pol") or "TE0")
    h_um = float(params.get("film_height_um") or params.get("h_um") or 0.40)
    slab_um = float(params.get("slab_height_um") or params.get("slab_um") or 0.0)
    sw_deg = float(params.get("sidewall_deg") or 85.0)
    wl_nm = float(params.get("wavelength_nm") or params.get("wl_nm") or 1550.0)
    w_min = float(params.get("w_min_um") or 0.50)
    w_max = float(params.get("w_max_um") or 2.00)
    n_pts = int(params.get("num_points") or 7)
    top_clad = str(params.get("top_clad_material") or "SiO2")
    clad = str(params.get("clad_material") or "SiO2")

    res = run_waveguide_width_sweep(
        core_material=mat,
        clad_material=clad,
        top_clad_material=top_clad,
        h_film_um=h_um,
        h_slab_um=slab_um,
        sidewall_deg=sw_deg,
        wavelength_nm=wl_nm,
        w_min_um=w_min,
        w_max_um=w_max,
        num_points=n_pts,
        polarization=pol,
    )
    csv_path = AGENT_OUT_DIR / f"width_sweep_{mat}_{pol}.csv"
    ho_clean = [np.nan if v is None else v for v in res["neff_higher_order"]]
    np.savetxt(
        csv_path,
        np.column_stack([
            res["widths_um"],
            res["neff_fundamental"],
            res["ng_fundamental"],
            ho_clean,
            res["core_confinement"],
        ]),
        delimiter=",",
        header="width_um,neff_fund,ng_fund,neff_higher_order,core_confinement",
        comments="",
    )
    idx_rec = int(np.argmin(np.abs(np.asarray(res["widths_um"]) - res["recommended_ring_width_um"])))
    return {
        "mat": mat,
        "pol": pol,
        "sm_max_w_um": res["single_mode_max_width_um"],
        "rec_w_bus_um": res["recommended_bus_width_um"],
        "rec_w_ring_um": res["recommended_ring_width_um"],
        "neff_at_rec": res["neff_fundamental"][idx_rec],
        "ng_at_rec": res["ng_fundamental"][idx_rec],
        "csv": str(csv_path),
    }


def agent_design_mrr(params: dict) -> dict:
    """Synthesize MRR locally (optional target FSR, 1-click critical coupling & GDS export)."""
    t0 = time.perf_counter()
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = _cfg_from_dict(params)

    # Optional: auto-solve radius R for requested target_fsr_ghz
    target_fsr_ghz = params.get("target_fsr_ghz")
    if target_fsr_ghz:
        scout = simulate_mrr_topology(replace(cfg, num_spectrum_points=256))
        ng = float(scout["metrics"]["ng_ring"])
        l_rt_m = C0_M_PER_S / (ng * float(target_fsr_ghz) * 1e9)
        ls_um = cfg.straight_length_um if cfg.topology.startswith("racetrack") else 0.0
        r_solved = max(5.0, round((l_rt_m * 1e6 - 2.0 * ls_um) / (2.0 * math.pi), 3))
        cfg = replace(cfg, ring_radius_um=r_solved)

    res = simulate_mrr_topology(cfg)
    if params.get("apply_cc"):
        cc_info = res["critical_coupling"]
        p_cc = cc_info["parameter"]
        cfg = replace(cfg, **{p_cc: float(cc_info["recommended_value"])})
        res = simulate_mrr_topology(cfg)

    m = res["metrics"]
    cc = res["critical_coupling"]
    sp = res["spectrum"]
    tag = f"{cfg.topology}_{cfg.core_material}_R{cfg.ring_radius_um:.1f}"
    csv_path = AGENT_OUT_DIR / f"spec_{tag}.csv"
    np.savetxt(
        csv_path,
        np.column_stack([sp["wavelength_nm"], sp["thru_dB"], sp["drop_dB"]]),
        delimiter=",",
        header="wavelength_nm,thru_dB,drop_dB",
        comments="",
    )

    out = {
        "top": cfg.topology,
        "mat": cfg.core_material,
        "R_um": cfg.ring_radius_um,
        "W_ring_um": cfg.ring_width_um,
        "W_bus_um": cfg.bus_width_um,
        "gap_um": cfg.gap_thru_um,
        "loss_dB_cm": round(m["alpha_loss_db_per_cm"], 3),
        "neff": round(m["neff_ring"], 5),
        "ng": round(m["ng_ring"], 5),
        "FSR_GHz": round(m["FSR_GHz"], 2),
        "FSR_nm": round(m["FSR_nm"], 4),
        "Q_L": int(m["Q_loaded"]),
        "Q_int": int(m["Q_int"]),
        "Q_ext": int(m["Q_ext_thru"]),
        "ER_dB": round(m["ER_thru_dB"], 2),
        "regime": cc["regime"],
        "cc_param": cc["parameter"],
        "cc_val": cc["recommended_value"],
        "ms": round((time.perf_counter() - t0) * 1e3, 1),
        "csv": str(csv_path),
    }
    if abs(float(m.get("tuning_shift_pm", 0.0))) > 1e-6:
        out["shift_pm"] = round(m["tuning_shift_pm"], 2)
    if params.get("export_gds"):
        gds_path = export_mrr_gds(cfg, AGENT_OUT_DIR / f"{tag}.gds")
        write_klayout_layer_props(Path(gds_path).with_suffix(".lyp"))
        out["gds"] = gds_path
    return out


def agent_sweep_mrr(params: dict) -> dict:
    """Run local multi-point MRR sweep (cached 2D FEM modes); save CSV/GDS locally, return compact best point."""
    t0 = time.perf_counter()
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = _cfg_from_dict(params)
    p_name = str(params.get("param_name") or TOPOLOGY_CATALOG[cfg.topology]["coupler_param"])
    if "values" in params and params["values"]:
        vals = [float(x) for x in params["values"]]
    else:
        vmin = float(params.get("v_min", 0.16))
        vmax = float(params.get("v_max", 0.32))
        n_pts = int(params.get("num_points", 7))
        vals = [round(float(x), 4) for x in np.linspace(vmin, vmax, max(2, n_pts))]

    sw = run_mrr_parameter_sweep(cfg, p_name, vals)
    csv_path = AGENT_OUT_DIR / f"sweep_{cfg.core_material}_{p_name}.csv"
    np.savetxt(
        csv_path,
        np.column_stack([sw["values"], sw["ER_thru_dB"], sw["Q_loaded"], sw["resonance_shift_pm"]]),
        delimiter=",",
        header=f"{p_name}_{sw['unit']},ER_thru_dB,Q_loaded,resonance_shift_pm",
        comments="",
    )
    out = {
        "param": p_name,
        "unit": sw["unit"],
        "n_pts": len(vals),
        "range": [vals[0], vals[-1]],
        "best_val": sw["best_extinction_value"],
        "best_ER_dB": sw["best_extinction_dB"],
        "Q_L_at_best": int(sw["Q_loaded"][sw["best_critical_coupling_index"]]),
        "shift_span_pm": [sw["resonance_shift_pm"][0], sw["resonance_shift_pm"][-1]],
        "ms": round((time.perf_counter() - t0) * 1e3, 1),
        "csv": str(csv_path),
    }
    if params.get("export_array_gds"):
        arr_gds = export_sweep_array_gds(cfg, p_name, vals, AGENT_OUT_DIR / f"array_{cfg.core_material}_{p_name}.gds")
        out["array_gds"] = arr_gds
    return out


def agent_inspect_gds(params: dict) -> dict:
    """Extract MRR topology & dimensions from a local `.gds`/`.oas` without dumping polygon vertices."""
    gds_path = str(params["gds_path"])
    lyr = params.get("core_layer")
    core_tuple = (int(lyr[0]), int(lyr[1])) if lyr else None
    info = analyze_uploaded_gds(gds_path, core_layer=core_tuple, cell_name=params.get("cell_name"))
    return {
        "file": info["file_name"],
        "cell": info["cell_name"],
        "core_layer": info["selected_core_layer"],
        "bbox_um": info["bbox_um"],
        "extracted": info["extracted_geometry"],
    }


def agent_fit_spectrum(params: dict) -> dict:
    """Fit a local experimental `.csv`/`.txt` transmission trace via CMT without loading trace into LLM context."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_in = Path(str(params["csv_path"]))
    raw = np.genfromtxt(csv_in, delimiter="," if csv_in.suffix.lower() == ".csv" else None, comments="#")
    if raw.ndim != 2 or raw.shape[1] < 2:
        # Handle header row gracefully
        raw = np.genfromtxt(csv_in, delimiter="," if csv_in.suffix.lower() == ".csv" else None, skip_header=1)
    mask = np.isfinite(raw[:, 0]) & np.isfinite(raw[:, 1])
    wl, tr = raw[mask, 0], raw[mask, 1]
    if np.min(tr) < 0.0:
        # Auto-convert dB transmission to linear power if user passed dB CSV
        tr = 10.0 ** (tr / 10.0)

    model_type = str(params.get("model_type") or "auto")
    regime = params.get("known_regime") or None
    l_rt = float(params.get("ring_length_um") or 250.0)
    ng_in = float(params.get("ng") or params.get("ng_assumed") or 2.10)
    if model_type == "multi_fsr":
        m_res = fit_multi_resonance_spectrum(wl, tr, ring_length_um=l_rt, known_regime=regime)
        return {
            "mode": "multi_fsr",
            "n_peaks": m_res["num_resonances"],
            "FSR_GHz": round(m_res["mean_fsr_ghz"], 3),
            "FSR_nm": round(m_res["mean_fsr_nm"], 4),
            "ng_extracted": round(m_res["ng_extracted"], 5) if m_res["ng_extracted"] else None,
            "mean_Q_L": int(m_res["mean_Q_loaded"]),
            "mean_Q_int": int(m_res["mean_Q_int"]),
            "loss_dB_cm": m_res["alpha_loss_db_per_cm"],
        }

    s, y_fit, _ = fit_single_resonance_cmt(
        wl, tr, model_type=model_type, known_regime=regime, ng_assumed=ng_in, ring_length_um=l_rt
    )
    fit_csv = AGENT_OUT_DIR / f"fitted_{csv_in.stem}.csv"
    np.savetxt(
        fit_csv,
        np.column_stack([wl, tr, y_fit]),
        delimiter=",",
        header="wavelength_nm,measured_linear,cmt_fit_linear",
        comments="",
    )
    return {
        "model": s.model_type,
        "lambda0_nm": round(s.lambda0_nm, 5),
        "FWHM_pm": round(s.fwhm_pm, 3),
        "Q_L": int(s.Q_loaded),
        "Q_int": int(s.Q_int),
        "Q_ext": int(s.Q_ext),
        "loss_dB_cm": round(s.alpha_loss_db_per_cm, 4),
        "loss_under_dB_cm": s.alpha_loss_under_db_per_cm,
        "loss_over_dB_cm": s.alpha_loss_over_db_per_cm,
        "ng_used": s.ng_used,
        "ER_dB": round(s.extinction_ratio_db, 2),
        "split_2g_ghz": round(2.0 * s.mu_split_ghz, 4),
        "regime": s.coupling_regime_status,
        "r2": round(s.r_squared, 5),
        "fit_csv": str(fit_csv),
    }


def agent_fab_tolerance(params: dict) -> dict:
    """Run lithography exposure dose / photoresist-tone / CD-bias error analysis (<150 tokens)."""
    t0 = time.perf_counter()
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = _cfg_from_dict(params)
    if params.get("apply_cc"):
        scout = simulate_mrr_topology(cfg)
        cc_info = scout["critical_coupling"]
        cfg = replace(cfg, **{cc_info["parameter"]: float(cc_info["recommended_value"])})

    if params.get("corner_mode") or params.get("corners") or str(params.get("mode") or "").lower() in ("foundry_corners", "corners"):
        pdk_k = str(params.get("pdk") or params.get("pdk_key") or "gsip_soi220")
        pc = run_foundry_process_corners(
            cfg,
            pdk_key=pdk_k,
            delta_w_3sigma_nm=float(params["cd_nm"]) if params.get("cd_nm") is not None else None,
            delta_h_core_3sigma_nm=float(params["dh_nm"]) if params.get("dh_nm") is not None else None,
            mc_trials=int(params.get("mc_trials") or 128),
        )
        mc = pc["monte_carlo_summary"]
        return {
            "mode": "foundry_corners",
            "pdk": pdk_k,
            "lam_3sig_nm": mc["lambda_res_3sigma_nm"],
            "fsr_3sig_pct": mc["fsr_3sigma_spread_pct"],
            "trim_3sig_K": mc["heater_trim_3sigma_K"],
            "yield_ER15_pct": mc["yield_ER_gt_15dB_pct"],
            "ER_p05_p50_p95": mc["ER_dB_p05_p50_p95"],
            "dl_dW_pm_nm": pc["sensitivities"]["dlambda_dW_pm_per_nm"],
            "dl_dHc_pm_nm": pc["sensitivities"]["dlambda_dH_core_pm_per_nm"],
            "ms": round((time.perf_counter() - t0) * 1e3, 1),
        }

    resist = str(params.get("resist_tone") or params.get("resist") or "positive_pr")
    dose_pct = float(params.get("max_dose_error_pct") or params.get("dose_pct") or 15.0)
    slope = params.get("dose_slope_nm_per_pct") or params.get("slope_nm_pct")
    cd_nm = float(params.get("max_cd_bias_nm") or params.get("cd_nm") or 30.0)
    prox = params.get("proximity_gap_factor") or params.get("prox")
    dh_nm = float(params.get("delta_h_film_nm") or params.get("dh_nm") or 0.0)
    n_pts = int(params.get("num_points") or 7)

    fab = run_fabrication_error_analysis(
        cfg,
        resist_tone=resist,
        max_dose_error_pct=dose_pct,
        dose_slope_nm_per_pct=float(slope) if slope is not None else None,
        max_cd_bias_nm=cd_nm,
        proximity_gap_factor=float(prox) if prox is not None else None,
        delta_h_film_nm=dh_nm,
        num_points=n_pts,
    )
    corners = fab["corners"]
    csv_path = AGENT_OUT_DIR / f"fab_{cfg.core_material}_{resist}.csv"
    np.savetxt(
        csv_path,
        np.column_stack([
            [c["dose_error_pct"] for c in corners],
            [c["delta_cd_nm"] for c in corners],
            [c["w_ring_fab_um"] for c in corners],
            [c["gap_fab_um"] for c in corners],
            [c["extinction_ratio_dB"] for c in corners],
            [c["Q_loaded"] for c in corners],
            [c["delta_wl_res_nm"] for c in corners],
        ]),
        delimiter=",",
        header="dose_error_pct,delta_cd_nm,w_ring_fab_um,gap_fab_um,ER_dB,Q_loaded,delta_wl_res_nm",
        comments="",
    )
    s = fab["summary"]
    out = {
        "resist": fab["resist_tone"],
        "nom_ER_dB": s["nominal_er_dB"],
        "under_dose": {
            "dose_pct": s["under_dose_corner"]["dose_error_pct"],
            "dCD_nm": s["under_dose_corner"]["delta_cd_nm"],
            "gap_nm": round(s["under_dose_corner"]["gap_fab_um"] * 1e3, 1),
            "ER_dB": s["under_dose_corner"]["extinction_ratio_dB"],
            "dwl_nm": s["under_dose_corner"]["delta_wl_res_nm"],
            "regime": s["under_dose_corner"]["coupling_regime"],
        },
        "over_dose": {
            "dose_pct": s["over_dose_corner"]["dose_error_pct"],
            "dCD_nm": s["over_dose_corner"]["delta_cd_nm"],
            "gap_nm": round(s["over_dose_corner"]["gap_fab_um"] * 1e3, 1),
            "ER_dB": s["over_dose_corner"]["extinction_ratio_dB"],
            "dwl_nm": s["over_dose_corner"]["delta_wl_res_nm"],
            "regime": s["over_dose_corner"]["coupling_regime"],
        },
        "cd_win_ER15_nm": s["cd_window_er15_nm"],
        "dose_win_ER15_pct": s["dose_window_er15_pct"],
        "dl_dCD_pm_nm": s["sensitivity_dl_dcd_pm_per_nm"],
        "ms": round((time.perf_counter() - t0) * 1e3, 1),
        "csv": str(csv_path),
    }
    if params.get("export_bias_gds"):
        gds_info = export_fab_bias_array_gds(
            cfg,
            AGENT_OUT_DIR / f"opc_bias_array_{cfg.core_material}_{cfg.topology}.gds",
            proximity_gap_factor=fab["proximity_gap_factor"],
        )
        out["bias_gds"] = gds_info["gds_path"]
    return out


def agent_active_tuning(params: dict) -> dict:
    """Run 2D-FEM active tuning (TO/EO/Si-PN/Si-PIN + T/E/V/I sweeps) & optional INTERCONNECT export (<150 tokens)."""
    t0 = time.perf_counter()
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = _cfg_from_dict(params)
    if params.get("apply_cc"):
        scout = simulate_mrr_topology(cfg)
        cc_info = scout["critical_coupling"]
        cfg = replace(cfg, **{cc_info["parameter"]: float(cc_info["recommended_value"])})

    raw_b = params.get("bias_values") or params.get("biases")
    bias_list: list[float] | None = None
    if isinstance(raw_b, str) and raw_b.strip():
        bias_list = [float(x.strip()) for x in raw_b.split(",") if x.strip()]
    elif isinstance(raw_b, (list, tuple)) and len(raw_b) > 0:
        bias_list = [float(x) for x in raw_b]

    mech = str(params.get("mechanism") or "auto")
    drv = str(params.get("drive_type") or params.get("drive") or "auto")

    tune = run_active_tuning_analysis(
        cfg,
        mechanism=mech,
        drive_type=drv,
        bias_values=bias_list,
        active_fraction=float(params.get("active_fraction") or 0.78),
        heater_material=str(params.get("heater_material") or "TiN"),
        heater_width_um=float(params.get("heater_width_um") or 1.60),
        heater_gap_um=float(params.get("heater_gap_um") or 0.90),
        box_thickness_um=float(params.get("box_thickness_um") or 2.00),
        electrode_gap_um=float(params["electrode_gap_um"]) if params.get("electrode_gap_um") is not None else None,
        na_p_cm3=float(params.get("na_p_cm3") or 5.0e17),
        nd_n_cm3=float(params.get("nd_n_cm3") or 5.0e17),
        pn_offset_nm=float(params.get("pn_offset_nm") or 25.0),
        heavy_contact_offset_um=float(params.get("heavy_contact_offset_um") or 0.85),
    )

    eff = tune["efficiency"]
    states = tune["states"]
    csv_path = AGENT_OUT_DIR / f"tuning_{cfg.core_material}_{eff['mechanism']}.csv"
    np.savetxt(
        csv_path,
        np.column_stack([
            [s["bias_value"] for s in states],
            [s["delta_neff_active_real"] for s in states],
            [s["alpha_active_db_per_cm"] for s in states],
            [s["delta_wl_pm"] for s in states],
            [s["ER_thru_dB"] for s in states],
        ]),
        delimiter=",",
        header=f"bias_{eff['drive_unit']},delta_neff_active_real,alpha_active_dB_per_cm,delta_wl_pm,ER_thru_dB",
        comments="",
    )

    out = {
        "mech": eff["mechanism"],
        "drive": f"{eff['drive_type']}[{eff['drive_unit']}]",
        "slope": f"{eff['primary_slope']} {eff['primary_slope_unit']}",
        "freq_slope": f"{eff['freq_slope']} {eff['freq_slope_unit']}",
        "pi_fom": f"{eff['pi_figure']} {eff['pi_figure_unit']}",
        "bw_3dB": f"{eff['bandwidth_3db']} {eff['bandwidth_unit']}" if eff.get("bandwidth_3db") else None,
        "dwl_span_pm": [states[0]["delta_wl_pm"], states[-1]["delta_wl_pm"]],
        "loss_span_dB_cm": [states[0]["alpha_active_db_per_cm"], states[-1]["alpha_active_db_per_cm"]],
        "ms": round((time.perf_counter() - t0) * 1e3, 1),
        "csv": str(csv_path),
    }
    if params.get("export_interconnect"):
        ic = export_lumerical_interconnect_bundle(
            cfg,
            tune,
            AGENT_OUT_DIR / f"interconnect_{cfg.core_material}_{eff['mechanism']}",
            make_zip=True,
        )
        out["interconnect_zip"] = ic["zip_path"]
    return out


def agent_io_coupler(params: dict) -> dict:
    """Design Butt/Edge Coupler or 2D-FDFD Surface Grating Coupler locally (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctype = str(params.get("coupler_type") or params.get("type") or "grating_coupler").lower()
    mat = str(params.get("core_material") or params.get("mat") or "Si")
    wl = float(params.get("wavelength_nm") or params.get("wl_nm") or 1550.0)
    h_um = float(params.get("film_height_um") or params.get("h_um") or 0.22)
    pol = str(params.get("polarization") or params.get("pol") or "TE0")
    wb = float(params.get("w_bus_um") or 0.48)
    box_um = float(params.get("box_thickness_um") or params.get("box_um") or 2.0)
    fib = str(params.get("fiber_preset") or params.get("fiber") or ("Lensed_2p5um" if "butt" in ctype or "edge" in ctype else "SMF28_1550"))

    if "butt" in ctype or "edge" in ctype:
        res = design_butt_edge_coupler(
            core_material=mat,
            wavelength_nm=wl,
            polarization=pol,
            film_height_um=h_um,
            w_bus_um=wb,
            w_tip_um=float(params["w_tip_um"]) if params.get("w_tip_um") is not None else None,
            taper_length_um=float(params.get("taper_length_um") or 180.0),
            taper_profile=str(params.get("taper_profile") or "adiabatic"),
            fiber_preset=fib,
            mfd_x_um=float(params["mfd_um"]) if params.get("mfd_um") is not None else None,
            ar_coating=bool(params.get("ar_coating", True)),
            box_thickness_um=box_um,
        )
        m = res["metrics"]
        out = {
            "coupler": "butt_edge",
            "mat": mat,
            "fiber": res["fiber_preset"],
            "w_tip_um": res["w_tip_um"],
            "w_tip_opt_um": res["w_tip_optimal_um"],
            "IL_total_dB": m["total_il_db"],
            "eff_pct": m["total_efficiency_pct"],
            "RL_dB": m["return_loss_db"],
            "tol_1dB_xy_um": [m["tol_1db_x_um"], m["tol_1db_y_um"]],
            "rec_L_taper_um": res["recommended_taper_length_um"],
            "ms": res["elapsed_ms"],
        }
    else:
        etch_in = params.get("etch_depth_um") if params.get("etch_depth_um") is not None else params.get("etch_um")
        res = design_grating_coupler(
            core_material=mat,
            wavelength_nm=wl,
            polarization=pol,
            film_height_um=h_um,
            etch_depth_um=float(etch_in) if etch_in is not None else None,
            fiber_angle_deg=float(params.get("fiber_angle_deg") or 10.0),
            apodized=bool(params.get("apodized", True)),
            focusing=bool(params.get("focusing", True)),
            pitch_um=float(params["pitch_um"]) if params.get("pitch_um") is not None else None,
            num_periods=int(params.get("num_periods") or 26),
            grating_width_um=float(params.get("grating_width_um") or 12.0),
            w_bus_um=wb,
            box_thickness_um=box_um,
            fiber_preset=fib,
        )
        m = res["metrics"]
        out = {
            "coupler": "grating_coupler",
            "mat": mat,
            "apodized": res["apodized"],
            "focusing": res["focusing"],
            "pitch_mean_um": res["synthesis"]["pitch_mean_um"],
            "etch_um": res["etch_depth_um"],
            "peak_IL_dB": m["peak_il_db"],
            "eff_pct": m["peak_efficiency_pct"],
            "peak_wl_nm": m["peak_wavelength_nm"],
            "bw_1dB_3dB_nm": [m["bw_1db_nm"], m["bw_3db_nm"]],
            "S11_dB": m["back_reflection_s11_db"],
            "ms": res["elapsed_ms"],
        }

    if params.get("export_gds") or params.get("include_loopback"):
        ginfo = export_io_coupler_gds(
            res,
            AGENT_OUT_DIR / f"io_{res['coupler_type']}_{mat}.gds",
            include_ring_loopback=bool(params.get("include_loopback", False)),
        )
        out["gds"] = ginfo["gds_path"]
    if params.get("export_interconnect"):
        ic = export_io_coupler_interconnect(res, AGENT_OUT_DIR / f"io_ic_{res['coupler_type']}_{mat}")
        out["interconnect_zip"] = ic["zip_path"]
    return out


def agent_high_q_fdtd(params: dict) -> dict:
    """Diagnose High-Q FDTD non-convergence vs exact infinite-roundtrip TMM + optional coupler cutout GDS (<140 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = _cfg_from_dict(params)
    if params.get("apply_cc"):
        scout = simulate_mrr_topology(cfg)
        cc_info = scout["critical_coupling"]
        cfg = replace(cfg, **{cc_info["parameter"]: float(cc_info["recommended_value"])})

    hq = analyze_high_q_fdtd_convergence(cfg)
    out = {
        "Q_L": int(hq["Q_loaded"]),
        "FWHM_pm": hq["FWHM_pm"],
        "tau_ph_ps": hq["photon_lifetime_ps"],
        "req_FDTD_1e5_ns": hq["required_fdtd_sim_time_1e5_ns"],
        "req_roundtrips": hq["required_fdtd_roundtrips_1e5"],
        "coupler_only_ps": hq["coupler_only_fdtd_time_ps"],
        "speedup_x": int(hq["time_domain_speedup_factor"]),
        "true_ER_dB": hq["true_converged_er_db"],
        "truncated_ER_dB": [
            {"t_ps": t["fdtd_sim_time_ps"], "ER_dB": t["apparent_er_db"]}
            for t in hq["truncated_fdtd_traces"]
        ],
    }
    if params.get("export_cutout") or params.get("export_cutout_gds"):
        cut = export_coupler_cutout_gds(cfg, AGENT_OUT_DIR)
        out["cutout_gds"] = cut["gds_path"]
        out["cutout_lsf"] = cut["lsf_path"]
    return out


def agent_design_mzi(params: dict) -> dict:
    """Design & simulate a Mach-Zehnder Interferometer (`Y-Branch`, `DC`, `2x2/1x2 MMI`) + active tuning (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mzi_fields = {f.name for f in fields(MZIDesignConfig)}
    aliases = {
        "mat": "core_material",
        "material": "core_material",
        "clad": "clad_material",
        "top_clad": "top_clad_material",
        "wl_nm": "wavelength_nm",
        "pol": "polarization",
        "h_um": "film_height_um",
        "slab_um": "slab_height_um",
        "splitter": "splitter_type",
        "combiner": "combiner_type",
        "w_um": "arm1_width_um",
        "w1_um": "arm1_width_um",
        "w2_um": "arm2_width_um",
        "l_arm_um": "arm1_length_um",
        "l1_um": "arm1_length_um",
        "dl_um": "delta_length_um",
        "fsr_nm": "target_fsr_nm",
        "fsr_ghz": "target_fsr_ghz",
        "loss_db_cm": "alpha_loss_db_per_cm",
    }
    kw: dict = {}
    for k, v in params.items():
        if v is None:
            continue
        target = aliases.get(k, k)
        if target in mzi_fields:
            kw[target] = v
    cfg = MZIDesignConfig(**kw)

    raw_b = params.get("bias_values") or params.get("biases")
    bias_list: list[float] | None = None
    if isinstance(raw_b, str) and raw_b.strip():
        bias_list = [float(x.strip()) for x in raw_b.split(",") if x.strip()]
    elif isinstance(raw_b, (list, tuple)) and len(raw_b) > 0:
        bias_list = [float(x) for x in raw_b]

    include_tuning = bool(params.get("include_active_tuning", True))
    res = simulate_mzi(
        cfg,
        include_active_tuning=include_tuning,
        mechanism=str(params.get("mechanism") or "auto"),
        drive_type=str(params.get("drive_type") or params.get("drive") or "auto"),
        drive_scheme=str(params.get("drive_scheme") or "auto"),
        bias_values=bias_list,
        heater_material=str(params.get("heater_material") or "TiN"),
        electrode_gap_um=float(params["electrode_gap_um"]) if params.get("electrode_gap_um") is not None else None,
    )

    ps = res["passive_spectrum"]
    sp = res["splitter"]
    m = res["metrics"]
    csv_path = AGENT_OUT_DIR / f"mzi_{sp['splitter_type']}_{cfg.core_material}.csv"
    np.savetxt(
        csv_path,
        np.column_stack([ps["wavelength_nm"], ps["bar_dB"], ps["cross_dB"]]),
        delimiter=",",
        header="wavelength_nm,bar_dB,cross_dB",
        comments="",
    )

    out = {
        "splitter": sp["splitter_type"],
        "mat": cfg.core_material,
        "L1_um": res["arm_eigenmodes"]["arm1"]["length_um"],
        "dL_um": res["arm_eigenmodes"]["delta_length_um"],
        "FSR_nm": m["FSR_nm"],
        "FSR_GHz": m["FSR_GHz"],
        "ER_bar_dB": m["ER_bar_passive_dB"],
        "IL_min_dB": m["IL_min_passive_dB"],
        "splitter_IL_dB": m["splitter_excess_loss_dB"],
        "splitter_imb_dB": m["splitter_imbalance_dB"],
        "ms": res["elapsed_ms"],
        "csv": str(csv_path),
    }
    act = res.get("active_tuning")
    if act:
        out["tuning"] = {
            "mech": act["mechanism"],
            "scheme": act["drive_scheme"],
            "V_pi_V": act["v_pi_v"],
            "V_pi_L_Vcm": act["v_pi_l_vcm"],
            "P_pi_mW": act["p_pi_mw"],
            "bw_3dB": f"{act['bandwidth_3db']} {act['bandwidth_unit']}" if act.get("bandwidth_3db") else None,
            "dyn_ER_dB": act["dynamic_er_bar_db"],
        }
    if params.get("export_gds"):
        ginfo = export_mzi_gds(res, AGENT_OUT_DIR / f"mzi_{sp['splitter_type']}_{cfg.core_material}.gds")
        out["gds"] = ginfo["gds_path"]
    if params.get("export_interconnect"):
        ic = export_mzi_interconnect_bundle(res, AGENT_OUT_DIR / f"mzi_ic_{sp['splitter_type']}_{cfg.core_material}")
        out["interconnect_zip"] = ic["zip_path"]
    return out


def agent_eom_multiphysics(params: dict) -> dict:
    """Run local 2D-FEM RF EOM Electrode (`rf_electrode`), EO Wafer Orientation (`wafer_orientation`), Si PN Doping TCAD (`pn_doping`), or Steady+Transient Thermal FEM (`thermal_fem`) (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or "rf_electrode").lower().strip()

    if mode in ("wafer_orientation", "orientation", "wafer_cut"):
        q_raw = params.get("query_azimuth_deg", params.get("azimuth_deg"))
        q_deg = None if q_raw in (None, "", "auto") else float(q_raw)
        ovl_raw = params.get("eo_overlap_factor")
        ovl_val = None if ovl_raw in (None, "", "auto") else float(ovl_raw)
        h_raw = params.get("film_height_um", params.get("h_um"))
        s_raw = params.get("slab_height_um", params.get("slab_um"))
        w_raw = params.get("waveguide_width_um", params.get("w_um"))
        res = analyze_eo_wafer_orientation(
            core_material=str(params.get("core_material") or params.get("mat") or "LN_Xcut"),
            wafer_cut=str(params.get("wafer_cut") or "auto"),
            polarization=str(params.get("polarization") or params.get("pol") or "TE0"),
            electrode_field_axis=str(params.get("electrode_field_axis") or "auto"),
            wavelength_nm=float(params.get("wavelength_nm") or params.get("wl_nm") or 1550.0),
            electrode_gap_um=float(params.get("electrode_gap_um") or params.get("gap_um") or 5.0),
            eo_overlap_factor=ovl_val,
            query_azimuth_deg=q_deg,
            film_height_um=float(h_raw) if h_raw is not None else None,
            slab_height_um=float(s_raw) if s_raw is not None else None,
            waveguide_width_um=float(w_raw) if w_raw is not None else None,
            custom_r33_pm_v=float(params["custom_r33_pm_v"]) if params.get("custom_r33_pm_v") is not None else None,
            custom_r13_pm_v=float(params["custom_r13_pm_v"]) if params.get("custom_r13_pm_v") is not None else None,
            custom_r51_pm_v=float(params["custom_r51_pm_v"]) if params.get("custom_r51_pm_v") is not None else None,
            custom_r22_pm_v=float(params["custom_r22_pm_v"]) if params.get("custom_r22_pm_v") is not None else None,
            custom_eps_rf_perp=float(params["custom_eps_rf_perp"]) if params.get("custom_eps_rf_perp") is not None else None,
            custom_eps_rf_c=float(params["custom_eps_rf_c"]) if params.get("custom_eps_rf_c") is not None else None,
        )
        m = res["metrics"]
        return {
            "mode": "wafer_orientation",
            "mat": res["core_material"],
            "wafer_cut": res["wafer_cut"],
            "point_group": res["point_group"],
            "opt_azimuth_deg": m["optimal_azimuth_deg"],
            "r_eff_opt_pm_V": m["r_eff_optimal_pm_per_v"],
            "V_pi_L_opt_Vcm": m["V_pi_L_optimal_Vcm"],
            "active_azimuth_deg": m["active_azimuth_deg"],
            "r_eff_act_pm_V": m["r_eff_active_pm_per_v"],
            "ring_unsplit_pct": m["ring_unsplit_efficiency_pct"],
            "ring_split_pct": m["ring_split_pushpull_efficiency_pct"],
            "flat_label": res["crystal_axes"]["flat_label"],
            "ms": res["elapsed_ms"],
        }

    if mode in ("pn_doping", "pn_doping_tcad", "pn_tcad", "pn"):
        pn_fields = {f.name for f in fields(PNDopingTCADConfig)}
        aliases = {"wl_nm": "wavelength_nm", "pol": "polarization", "h_um": "film_height_um", "slab_um": "slab_height_um", "w_um": "waveguide_width_um", "l_um": "active_length_um"}
        kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in pn_fields}
        res = simulate_pn_doping_tcad(PNDopingTCADConfig(**kw))
        m = res["metrics"]
        out = {
            "mode": "pn_doping_tcad",
            "junction": res["config"]["junction_type"],
            "bias_V": m["operating_bias_V"],
            "V_pi_L_Vcm": m["V_pi_L_Vcm"],
            "V_pi_V": m["V_pi_V"],
            "FCA_dB_cm": m["alpha_FCA_bias_dB_per_cm"],
            "VpiL_alpha_VdB": m["V_pi_L_alpha_V_dB"],
            "Cj_fF_um": m["Cj_bias_fF_per_um"],
            "Rs_ohm_cm": m["R_series_ohm_cm"],
            "f_RC_GHz": m["f_RC_GHz"],
            "f_TW_3dBo_GHz": m["f_TW_3dBo_GHz"],
            "ms": res["elapsed_ms"],
        }
        if params.get("export_gds"):
            out["gds"] = export_pn_doping_gds(res, AGENT_OUT_DIR / f"eom_pn_{res['config']['junction_type']}.gds")["gds_path"]
        if params.get("export_bundle"):
            out["bundle_zip"] = export_tcad_data_bundle(res, AGENT_OUT_DIR / "tcad_pn")["zip_path"]
        return out

    if mode in ("cointegrated_pn_heater", "pn_heater_ring", "dual_drive_ring"):
        gds_out = (AGENT_OUT_DIR / "mrr_pn_heater_cointegrated.gds") if params.get("export_gds") else None
        res = simulate_cointegrated_pn_heater_ring(
            ring_radius_um=float(params.get("ring_radius_um") or params.get("r_um") or 12.0),
            ring_width_um=float(params.get("w_um") or 0.45),
            gap_um=float(params.get("gap_um") or 0.20),
            pn_offset_nm=float(params.get("pn_offset_nm") or 20.0),
            pdk_key=str(params.get("pdk") or "gsip_soi220"),
            output_gds_path=gds_out,
        )
        m = res["metrics"]
        out = {
            "mode": "cointegrated_pn_heater_ring",
            "FSR_GHz": m["FSR_GHz"],
            "Q_L": m["Q_loaded"],
            "OMA": m["OMA_normalized"],
            "ER_dyn_dB": m["ER_dynamic_dB"],
            "f_3dB_EO_GHz": m["f_3dB_EO_GHz"],
            "P_pi_mW": m["P_pi_heater_mW"],
            "pn_heat_steal_pct": m["pn_contact_heat_stealing_pct"],
            "flux_ratio": m["thermal_flux_balance_ratio"],
            "ms": res["elapsed_ms"],
        }
        if "layout_verification" in res:
            lv = res["layout_verification"]
            out["gds"] = lv["gds_path"]
            out["drc_clean"] = lv["drc"]["drc_clean"]
            out["lvs_clean"] = lv["lvs"]["lvs_clean"]
        return out

    if mode in ("thermal", "thermal_fem", "heater"):
        th_fields = {f.name for f in fields(ThermalSimConfig)}
        aliases = {"mat": "core_material", "wl_nm": "wavelength_nm", "pol": "polarization", "h_um": "film_height_um", "slab_um": "slab_height_um", "w_um": "waveguide_width_um", "l_um": "active_length_um", "structure": "thermal_structure", "pn_sink": "include_pn_contact_sinking"}
        kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in th_fields}
        res = simulate_thermal_phase_shifter(ThermalSimConfig(**kw))
        m = res["metrics"]
        out = {
            "mode": "thermal_fem",
            "structure": res["config"]["thermal_structure"],
            "mat": res["config"]["core_material"],
            "P_pi_mW": m["P_pi_mW"],
            "V_pi_V": m["V_pi_V"],
            "R_ohm": m["R_heater_ohm"],
            "f_3dB_kHz": m["f_3dB_thermal_kHz"],
            "t_rise_us": m["t_rise_10_90_us"],
            "t_fall_us": m["t_fall_90_10_us"],
            "Ppi_tau_mW_us": m["FOM_Ppi_tau_mW_us"],
            "xtalk_pct": m["crosstalk_at_neighbor_pct"],
            "pn_steal_pct": m["pn_contact_heat_stealing_pct"],
            "flux_ratio": m["flux_balance_ratio"],
            "ms": res["elapsed_ms"],
        }
        if params.get("export_gds"):
            out["gds"] = export_thermal_shifter_gds(res, AGENT_OUT_DIR / f"eom_thermal_{res['config']['thermal_structure']}.gds")["gds_path"]
        if params.get("export_bundle"):
            out["bundle_zip"] = export_tcad_data_bundle(res, AGENT_OUT_DIR / "tcad_thermal")["zip_path"]
        return out

    rf_fields = {f.name for f in fields(EOMElectrodeConfig)}
    aliases = {
        "topology": "electrode_topology",
        "mat": "core_material",
        "substrate": "substrate_type",
        "metal": "metal_material",
        "wl_nm": "wavelength_nm",
        "pol": "polarization",
        "h_um": "film_height_um",
        "slab_um": "slab_height_um",
        "w_um": "waveguide_width_um",
        "l_um": "active_length_um",
        "gap_um": "electrode_gap_um",
        "ws_um": "signal_width_um",
        "l_rail_um": "t_rail_length_um",
        "t_period_um": "t_rail_period_um",
        "t_cap_w_um": "t_rail_cap_width_um",
        "t_metal_um": "metal_thickness_um",
        "f_max_ghz": "max_freq_ghz",
        "azimuth_deg": "waveguide_azimuth_deg",
    }
    kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in rf_fields}
    kw.setdefault("run_gap_sweep", False)
    res = design_eom_electrode(EOMElectrodeConfig(**kw))
    m = res["metrics"]
    d = res["dimensions"]
    wo_m = res["wafer_orientation"]["metrics"]
    out = {
        "mode": "rf_electrode",
        "topology": res["resolved_topology"],
        "mat": res["config"]["core_material"],
        "wafer_cut": res["wafer_orientation"]["wafer_cut"],
        "azimuth_deg": wo_m["active_azimuth_deg"],
        "WS_um": d["signal_width_um"],
        "G_um": d["inner_gap_um"],
        "Z0_ohm": m["Z0_ohm"],
        "n_RF": m["n_RF"],
        "n_g_opt": m["n_g_opt"],
        "f_3dBo_GHz": m["f_3dBo_GHz"],
        "f_3dBe_GHz": m["f_3dBe_GHz"],
        "bottleneck": m["limiting_mechanism"],
        "PAM4_Gbps": m["max_pam4_gbps"],
        "V_pi_L_Vcm": m["V_pi_L_Vcm"],
        "V_pi_V": m["V_pi_V"],
        "alpha_RF_40G_dB_cm": m["alpha_RF_40GHz_dB_per_cm"],
        "alpha_metal_opt_dB_cm": m["alpha_metal_opt_db_per_cm"],
        "ms": res["elapsed_ms"],
    }
    if res["resolved_topology"] == "t_rail_cpw" or float(res["config"].get("max_freq_ghz", 150.0)) >= 200.0:
        out["L_rail_um"] = d["t_rail_length_um"]
        out["S21_EO_300G_dBe"] = m.get("S21_EO_300GHz_dBe")
        out["alpha_RF_300G_dB_cm"] = m.get("alpha_RF_300GHz_dB_per_cm")
        out["f_Bragg_GHz"] = m.get("f_bragg_cutoff_GHz")
    if params.get("export_gds"):
        out["gds"] = export_eom_electrode_gds(res, AGENT_OUT_DIR / f"eom_rf_{res['resolved_topology']}_{res['config']['core_material']}.gds")["gds_path"]
    if params.get("export_bundle"):
        out["bundle_zip"] = export_eom_rf_interconnect_bundle(res, AGENT_OUT_DIR / f"eom_rf_{res['resolved_topology']}")["zip_path"]
    return out


def agent_pdk_drc(params: dict) -> dict:
    """Foundry PDK Polygon DRC (`.lyrdb`), 3D Union-Find LVS, Co-Integrated PN+Heater Ring GDS, or Native GDS Cutline 2D-FEM (<140 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or "build_pn_heater_ring").lower().strip()
    pdk_key = str(params.get("pdk") or params.get("pdk_key") or "gsip_soi220")
    pdk_obj: dict | str = load_pdk_from_csv_dir(params["pdk_csv_dir"]) if params.get("pdk_csv_dir") else pdk_key

    if mode in ("export_csv", "pdk_csv"):
        out_dir = Path(params.get("out_dir") or (AGENT_OUT_DIR / f"pdk_{pdk_key}_csv"))
        exp = export_pdk_csv_tables(pdk_obj, out_dir)
        return {
            "mode": "export_csv",
            "pdk": pdk_key,
            "dir": exp["output_dir"],
            "files": len(exp["files"]),
        }

    if mode in ("verify_gds", "drc_lvs", "drc", "lvs"):
        gds_in = str(params["gds_path"])
        cell_n = params.get("cell_name")
        drc = run_gds_polygon_drc(gds_in, pdk_obj, cell_name=cell_n)
        lvs = extract_3d_electrical_lvs(gds_in, pdk_obj, cell_name=cell_n)
        return {
            "mode": "verify_gds",
            "pdk": pdk_key,
            "cell": drc["cell_name"],
            "drc_clean": drc["drc_clean"],
            "drc_errs": drc["total_violations"],
            "lvs_clean": lvs["lvs_clean"],
            "nets": lvs["total_nets"],
            "floating_vias": lvs["floating_via_count"],
            "shorts": len(lvs["short_violations"]),
            "opens": len(lvs["open_violations"]),
            "lyrdb": drc["lyrdb_path"],
        }

    if mode in ("cutline_solve", "cutline", "layer_builder"):
        gds_in = str(params["gds_path"])
        cs = solve_gds_cutline_multiphysics(
            gds_in,
            pdk=pdk_obj,
            wavelength_nm=float(params.get("wl_nm") or params.get("wavelength_nm") or 1550.0),
            polarization=str(params.get("pol") or params.get("polarization") or "TE0"),
            run_pn_tcad=bool(params.get("run_pn_tcad", True)),
            run_thermal_fem=bool(params.get("run_thermal_fem", True)),
        )
        xc = cs["extracted_cross_section"]
        out = {
            "mode": "cutline_solve",
            "pdk": pdk_key,
            "w_core_um": xc["w_core_um"],
            "h_film_um": xc["h_film_um"],
            "h_slab_um": xc["h_slab_um"],
            "neff_2dfem": cs["eigenmode_2d_fem"]["n_eff"],
            "te_frac": cs["eigenmode_2d_fem"]["te_fraction"],
            "probe_pts": len(cs["index_probe_10pt"]),
            "ms": cs["elapsed_ms"],
        }
        if "pn_tcad_2d_fem" in cs:
            out["V_pi_L_Vcm"] = cs["pn_tcad_2d_fem"]["V_pi_L_Vcm"]
            out["f_RC_GHz"] = cs["pn_tcad_2d_fem"]["f_RC_GHz"]
        if "thermal_2d_fem" in cs:
            out["P_pi_mW"] = cs["thermal_2d_fem"]["P_pi_mW"]
            out["pn_steal_pct"] = cs["thermal_2d_fem"]["pn_contact_heat_stealing_pct"]
        return out

    r_um = float(params.get("r_um") or params.get("ring_radius_um") or 12.0)
    gds_target = Path(params["gds_path"]) if params.get("gds_path") else (AGENT_OUT_DIR / f"mrr_pn_heater_{pdk_key}_R{int(round(r_um))}.gds")
    bld = build_pn_heater_ring_modulator_gds(
        gds_target,
        pdk=pdk_obj,
        ring_radius_um=r_um,
        ring_width_um=float(params.get("w_ring_um") or params.get("ring_width_um") or 0.45),
        bus_width_um=float(params.get("w_bus_um") or params.get("bus_width_um") or 0.45),
        gap_um=float(params.get("gap_um") or 0.20),
        pn_offset_nm=float(params.get("pn_offset_nm") or 20.0),
        apply_slab_fillets=bool(params.get("slab_fillets", True)),
        verify_drc_lvs=True,
    )
    drc = bld["drc"]
    lvs = bld["lvs"]
    return {
        "mode": "build_pn_heater_ring",
        "pdk": pdk_key,
        "R_um": bld["ring_radius_um"],
        "drc_clean": drc["drc_clean"],
        "drc_errs": drc["total_violations"],
        "lvs_clean": lvs["lvs_clean"],
        "nets": lvs["total_nets"],
        "vias": lvs["total_vias_checked"],
        "gds": bld["gds_path"],
        "lyrdb": drc["lyrdb_path"],
    }


def agent_prism_optimize(params: dict) -> dict:
    """Run PRISM-style Physics Closure Gate (`closure_audit`) or Prediction-Gated Real-2D-FEM Optimizer (`optimize`) (<140 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or "optimize").lower().strip()
    if mode in ("closure_audit", "closure", "audit"):
        has_mrr = any(k in params for k in ("mat", "core_material", "r_um", "ring_radius_um", "top", "topology", "gap_um"))
        cfg = _cfg_from_dict(params) if has_mrr else None
        inc_pn = bool(params.get("include_pn", cfg is None or cfg.core_material == "Si"))
        pn_cfg = PNDopingTCADConfig() if inc_pn else None
        aud = audit_mrr_and_pn_physics_closure(cfg=cfg, pn_cfg=pn_cfg)
        qb = aud["q_budget"]
        out = {
            "mode": "closure_audit",
            "closure_pass": aud["closure_pass"],
            "Q_budget": qb["Q_loaded_from_budget"],
            "Q_fwhm": qb["Q_loaded_from_tmm_fwhm"],
            "q_err_pct": qb["q_closure_error_pct"],
            "passivity": aud["unitary_passivity"]["passivity_pass"],
            "ms": aud["elapsed_ms"],
        }
        if aud.get("perturbation_closure"):
            out["pert_err_pct"] = aud["perturbation_closure"]["perturbation_closure_error_pct"]
            out["core_share_pct"] = aud["perturbation_closure"]["core_confinement_share_pct"]
        return out

    prob = str(params.get("problem") or params.get("problem_type") or "pn_ring_modulator")
    res = run_prism_closed_loop_optimizer(
        problem_type=prob,
        max_iterations=int(params.get("max_iterations") or params.get("n_iter") or 8),
        seed=int(params.get("seed") or 42),
        output_dir=AGENT_OUT_DIR,
    )
    return {
        "mode": "prism_optimize",
        "problem": res["problem_type"],
        "iters": res["iterations_run"],
        "recal_gates": res["understanding_gate_recalibrations"],
        "init_fom": res["initial_design"]["display_fom"],
        "best_fom": res["best_design"]["display_fom"],
        "feasible": res["best_design"]["feasible"],
        "best_params": res["best_design"]["params"],
        "journal": res["journal_jsonl_path"],
        "ms": res["elapsed_ms"],
    }


def agent_wdm_link(params: dict) -> dict:
    """Simulate Multi-Channel Microring WDM Optical Link, NRZ/PAM4 Eye Diagram & Closed-Loop PI Thermal Locking (<140 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    wdm_fields = {f.name for f in fields(WDMLinkConfig)}
    aliases = {
        "n_ch": "num_channels",
        "channels": "num_channels",
        "rate_gbps": "data_rate_per_ch_gbps",
        "format": "modulation_format",
        "mod": "modulation_format",
        "spacing_ghz": "channel_spacing_ghz",
        "dt_k": "ambient_drift_k",
        "p_laser_dbm": "laser_power_per_ch_dbm",
        "r_um": "ring_radius_um",
        "w_ring_um": "ring_width_um",
        "w_bus_um": "bus_width_um",
        "wl_nm": "wavelength_nm",
        "vpp": "drive_vpp",
        "bias_v": "dc_bias_v",
    }
    kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in wdm_fields}
    cfg = WDMLinkConfig(**kw)
    res = simulate_wdm_microring_link(cfg, export_csv_dir=AGENT_OUT_DIR)
    m = res["metrics"]
    return {
        "scen": cfg.scenario,
        "fmt": m["modulation_format"],
        "agg_Gbps": m["aggregate_bandwidth_Gbps"],
        "OMA_dBm": m["OMA_dBm"],
        "eye_h_uW": m["eye_height_uW"],
        "eye_w_UI": m["eye_width_UI"],
        "Q": m["Q_factor"],
        "BER": m["BER_estimate"],
        "xtalk_dB": m["crosstalk_penalty_dB"],
        "P_lock_mW": m["total_heater_lock_power_mW"],
        "pn_steal_pct": m["pn_contact_heat_stealing_pct"],
        "E_pJ_bit": m["E_total_pJ_per_bit"],
        "pass": m["link_open_pass"],
        "csv": res.get("eye_csv_path"),
        "ms": res["elapsed_ms"],
    }


def agent_nonlinear_lle(params: dict) -> dict:
    """First-principles Nonlinear Photonics & LLE Microcomb Engine (<150 tokens): dispersion, LLE, FWM-BS, SHG, bistability."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or params.get("kind") or "lle").lower().strip()
    aliases = {
        "mat": "core_material",
        "h_um": "film_height_um",
        "slab_um": "slab_height_um",
        "w_ring_um": "ring_width_um",
        "w_bus_um": "bus_width_um",
        "r_um": "ring_radius_um",
        "gap_um": "gap_thru_um",
        "wl_nm": "wavelength_nm",
        "pol": "polarization",
        "p_mw": "pump_power_mw",
    }

    def _kw_for(cls):
        valid = {f.name for f in fields(cls)}
        return {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}

    if analysis == "dispersion":
        cfg = LLEConfig(**_kw_for(LLEConfig))
        res = compute_resonator_dispersion_and_nl(cfg)
        m = res["metrics"]
        return {
            "analysis": "dispersion",
            "mat": cfg.core_material,
            "FSR_GHz": m["FSR_GHz"],
            "D2_kHz": m["D2_2pi_kHz"],
            "regime": m["dispersion_regime"],
            "beta2_ps2_km": m["beta2_ps2_per_km"],
            "gamma_W_m": m["gamma_NL_per_W_m"],
            "A_eff_um2": m["A_eff_NL_um2"],
            "g0_Hz": m["g0_2pi_Hz"],
            "P_th_mW": m["P_th_OPO_mW"],
            "ZDW_nm": m["zero_dispersion_wls_nm"][:3],
            "ms": res["elapsed_ms"],
        }

    if analysis in ("fwm_bs", "fwm", "qfc"):
        cfg = FWMBSConfig(**_kw_for(FWMBSConfig))
        res = simulate_fwm_bragg_scattering(cfg)
        m = res["metrics"]
        return {
            "analysis": "fwm_bs",
            "mat": cfg.core_material,
            "wl_i_nm": res["wavelengths_nm"]["idler"],
            "gamma_BS": m["gamma_BS_per_W_m"],
            "C_BS": m["cooperativity_C_BS"],
            "eff_pm_pct": m["conversion_eff_phase_matched_pct"],
            "P_opt_mW": m["optimal_pump_geom_mean_mW"],
            "spur_dB": m["spurious_suppression_dB"],
            "ms": res["elapsed_ms"],
        }

    if analysis in ("shg", "chi2"):
        kw = _kw_for(SHGConfig)
        if "wl_nm" in params and "fundamental_wl_nm" not in kw:
            kw["fundamental_wl_nm"] = float(params["wl_nm"])
        cfg = SHGConfig(**kw)
        res = simulate_chi2_shg_resonator(cfg)
        m = res["metrics"]
        return {
            "analysis": "shg",
            "mat": cfg.core_material,
            "QPM_um": m["QPM_period_um"],
            "d_eff_pmV": m["d_eff_pm_per_V"],
            "g2_MHz": m["g2_2pi_MHz"],
            "eta_pct_W": m["eta_SHG_undepleted_pct_per_W"],
            "max_eff_pct": m["max_depleted_eff_pct"],
            "ms": res["elapsed_ms"],
        }

    if analysis in ("bistability", "shark_fin", "thermal_kerr"):
        kw = _kw_for(ThermalKerrBistabilityConfig)
        if "p_mw" in params and "input_power_mw" not in kw:
            kw["input_power_mw"] = float(params["p_mw"])
        cfg = ThermalKerrBistabilityConfig(**kw)
        res = simulate_thermal_kerr_bistability(cfg)
        m = res["metrics"]
        return {
            "analysis": "bistability",
            "bistable": m["is_bistable"],
            "P_bist_mW": m["bistability_threshold_mW"],
            "broaden_x": m["thermal_broadening_factor"],
            "hyst_GHz": m["scan_hysteresis_GHz"],
            "dT_pk_K": m["peak_delta_T_K"],
            "ms": res["elapsed_ms"],
        }

    # Default: Generalized LLE microcomb simulation
    cfg = LLEConfig(**_kw_for(LLEConfig))
    res = simulate_lle_microcomb(cfg)
    m = res["metrics"]
    dm = res["dispersion"]
    csv_path = AGENT_OUT_DIR / f"lle_comb_{cfg.core_material}_R{cfg.ring_radius_um:.1f}um.csv"
    sp = res["spectrum"]
    with csv_path.open("w", encoding="utf-8") as fh:
        fh.write("mu,wavelength_nm,D_int_2pi_GHz,comb_power_dBm,intracavity_power_dBm\n")
        for mu_v, wl_v, di_v, pc_v, pi_v in zip(
            sp["mu"], sp["wavelength_nm"], sp["D_int_2pi_GHz"], sp["comb_power_dBm"], sp["intracavity_power_dBm"]
        ):
            fh.write(f"{mu_v},{wl_v},{di_v},{pc_v},{pi_v}\n")
    return {
        "analysis": "lle",
        "state": m["comb_state"],
        "backend": res["compute_backend"],
        "D2_kHz": dm["D2_2pi_kHz"],
        "P_th_mW": m["P_th_OPO_mW"],
        "pk_W": m["soliton_peak_power_W"],
        "fwhm_fs": m["pulse_fwhm_fs"],
        "bw3dB_THz": m["comb_3db_bandwidth_THz"],
        "eff_pct": m["comb_conversion_eff_pct"],
        "raman_THz": m["raman_shift_THz"],
        "csv": str(csv_path),
        "ms": res["elapsed_ms"],
    }


def agent_advanced_mrr(params: dict) -> dict:
    """Advanced MRR engines (<150 tokens): high_order_filter (CROW/SCISSOR), euler_bend, sensor_athermal,
    td_cmt_modulator, mzi_mrr, photonic_molecule, quantum_sfwm, or mrr_laser."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or params.get("kind") or "high_order_filter").lower().strip()
    aliases = {
        "mat": "core_material", "h_um": "film_height_um", "slab_um": "slab_height_um",
        "w_ring_um": "ring_width_um", "r_um": "ring_radius_um", "wl_nm": "wavelength_nm",
        "pol": "polarization", "p_mw": "pump_power_mw", "n": "order_n",
    }

    def _kw(cls):
        valid = {f.name for f in fields(cls)}
        return {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}

    if analysis in ("high_order_filter", "crow", "scissor"):
        kw = _kw(HighOrderFilterConfig)
        if analysis in ("crow", "scissor") and "architecture" not in kw:
            kw["architecture"] = analysis
        res = simulate_high_order_mrr_filter(HighOrderFilterConfig(**kw))
        m = res["metrics"]
        return {"analysis": "high_order_filter", "arch": m["architecture"], "N": m["order_N"], "bw3dB_GHz": m["bw_3dB_GHz"], "sf": m["shape_factor_3_to_20dB"], "oob_dB": m["oob_rejection_dB"], "IL_dB": m["drop_IL_dB"], "tau_ps": m["center_group_delay_ps"], "kappas": m["synthesized_kappas_power"], "ms": res["elapsed_ms"]}

    if analysis in ("euler_bend", "euler"):
        kw = _kw(EulerBendConfig)
        if "r_um" in params and "effective_radius_um" not in kw:
            kw["effective_radius_um"] = float(params["r_um"])
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"euler_racetrack_R{kw.get('effective_radius_um', 5.0):.1f}um.gds")
        res = design_euler_racetrack_bend(EulerBendConfig(**kw))
        m = res["metrics"]
        return {"analysis": "euler_bend", "R_eff": m["effective_radius_um"], "R_min": m["euler_min_radius_um"], "circ_junc_dB": m["circular_junction_mismatch_dB"], "euler_junc_dB": m["euler_junction_mismatch_dB"], "opt_off_nm": m["optimal_lateral_offset_nm"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}

    if analysis in ("sensor_athermal", "sensor", "athermal"):
        res = simulate_mrr_sensor_and_athermal(SensorAthermalConfig(**_kw(SensorAthermalConfig)))
        m = res["metrics"]
        return {"analysis": "sensor_athermal", "S_bulk": m["S_bulk_nm_per_RIU"], "S_surf": m["S_surface_pm_per_nm"], "FoM": m["intrinsic_FoM_per_RIU"], "LOD_RIU": m["LOD_bulk_RIU"], "L_eff_mm": m["effective_gas_path_mm"], "dlam_dT": m["bare_dlambda_dT_pm_per_K"], "h_ath_um": res["athermal"].get("athermal_cap_thickness_um"), "ms": res["elapsed_ms"]}

    if analysis in ("td_cmt_modulator", "td_cmt"):
        res = simulate_large_signal_td_cmt_modulator(LargeSignalTDCMTConfig(**_kw(LargeSignalTDCMTConfig)))
        m = res["metrics"]
        return {"analysis": "td_cmt_modulator", "mod": m["modulation_type"], "Gbps": m["bitrate_Gbps"], "ER_dB": m["dynamic_ER_dB"], "OMA": m["dynamic_OMA_linear"], "eye": m["eye_opening_linear"], "ovsh_pct": m["optical_peaking_overshoot_pct"], "chirp_GHz": m["peak_transient_chirp_GHz"], "alpha_H": m["effective_chirp_alpha_H"], "ms": res["elapsed_ms"]}

    if analysis in ("mzi_mrr", "tunable_kappa"):
        res = simulate_mzi_coupled_mrr(MZICoupledMRRConfig(**_kw(MZICoupledMRRConfig)))
        m = res["metrics"]
        return {"analysis": "mzi_mrr", "FSR_GHz": m["FSR_GHz"], "Q_int": m["Q_int"], "k_cc": m["kappa_critical_coupling"], "phi_cc_rad": m["mzi_phase_critical_coupling_rad"], "Q_range": [m["min_Q_loaded"], m["max_Q_loaded"]], "ms": res["elapsed_ms"]}

    if analysis in ("photonic_molecule", "molecule", "ep"):
        res = simulate_photonic_molecule(PhotonicMoleculeConfig(**_kw(PhotonicMoleculeConfig)))
        m = res["metrics"]
        return {"analysis": "photonic_molecule", "2J_GHz": m["avoided_crossing_2J_GHz"], "EP_4J_GHz": m["exact_EP_loss_contrast_4J_GHz"], "regime": m["pt_regime"], "EP_gain": m["EP_vs_DP_sensitivity_gain_at_1e-3J"], "ms": res["elapsed_ms"]}

    if analysis in ("quantum_sfwm", "sfwm", "quantum", "squeezing"):
        kw = _kw(QuantumSFWMConfig)
        if "wl_nm" in params and "pump_wavelength_nm" not in kw:
            kw["pump_wavelength_nm"] = float(params["wl_nm"])
        res = simulate_quantum_sfwm_mrr(QuantumSFWMConfig(**kw))
        m = res["metrics"]
        return {"analysis": "quantum_sfwm", "R_MHz": m["pair_rate_MHz"], "bright_MHz_mW2": m["brightness_MHz_per_mW2"], "CAR": m["CAR"], "g2_0": m["heralded_g2_0"], "purity": m["JSA_spectral_purity"], "sq_onchip_dB": m["max_squeezing_0p85Pth_onchip_dB"], "ms": res["elapsed_ms"]}

    kw = _kw(MRRLaserConfig)
    if "wl_nm" in params and "lasing_wavelength_nm" not in kw:
        kw["lasing_wavelength_nm"] = float(params["wl_nm"])
    res = simulate_mrr_laser(MRRLaserConfig(**kw))
    m = res["metrics"]
    return {"analysis": "mrr_laser", "medium": m["gain_medium"], "lasing": m["lasing_achieved"], "th": m["threshold_value"], "unit": m["threshold_unit"], "P_out_mW": m["operating_output_power_mW"], "lw_Hz": m["intrinsic_linewidth_Hz"], "SMSR_dB": m["SMSR_dB"], "f_RO_GHz": m["relaxation_osc_f_RO_GHz"], "ms": res["elapsed_ms"]}


def agent_swg_phc(params: dict) -> dict:
    """First-principles Subwavelength Grating (SWG) & Photonic Crystal Ring (PhCR) solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or params.get("kind") or "swg").lower().strip()
    aliases = {"mat": "core_material", "h_um": "film_height_um", "w_ring_um": "ring_width_um", "r_um": "ring_radius_um", "wl_nm": "wavelength_nm", "pol": "polarization"}

    def _kw(cls):
        valid = {f.name for f in fields(cls)}
        return {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}

    if analysis in ("phc", "phcr", "photonic_crystal"):
        kw = _kw(PhCMicroringConfig)
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"phcr_{kw.get('core_material', 'Si3N4')}_A{kw.get('modulation_amplitude_nm', 40):.0f}nm.gds")
        res = simulate_phc_microring(PhCMicroringConfig(**kw))
        m = res["metrics"]
        return {"analysis": "phcr", "m": m["target_azimuthal_order_m"], "period_nm": m["corrugation_period_nm"], "split_GHz": m["selective_mode_split_GHz"], "johnson_GHz": m["johnson_field_split_check_GHz"], "ng_slow": m["band_edge_slow_ng_at_1p15g"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}

    kw = _kw(SWGMicroringConfig)
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"swg_ring_P{kw.get('swg_period_nm', 220):.0f}nm.gds")
    res = simulate_swg_microring(SWGMicroringConfig(**kw))
    m = res["metrics"]
    return {"analysis": "swg", "neff_swg": m["neff_swg"], "ng_swg": m["ng_swg"], "bragg_edge_nm": m["bragg_band_edge_nm"], "subwl_ok": m["in_subwavelength_regime"], "FSR_GHz": m["FSR_GHz"], "S_bulk": m["S_bulk_nm_per_RIU"], "pillars": m["num_pillars_around_ring"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_saw_sbs(params: dict) -> dict:
    """First-principles 2D Solid Mechanics / Piezoelectric SAW-Lamb Acousto-Optic & SBS Brillouin FEM (<150 tokens)."""
    analysis = str(params.get("analysis") or params.get("kind") or "saw").lower().strip()
    aliases = {"mat": "waveguide_material", "h_um": "film_height_um", "w_ring_um": "ring_width_um", "r_um": "ring_radius_um", "wl_nm": "wavelength_nm", "pol": "polarization"}

    def _kw(cls, extra_alias=None):
        al = dict(aliases)
        if extra_alias:
            al.update(extra_alias)
        valid = {f.name for f in fields(cls)}
        return {al.get(k, k): v for k, v in params.items() if v is not None and al.get(k, k) in valid}

    if analysis in ("sbs", "brillouin"):
        res = simulate_sbs_brillouin_mrr(SBSBrillouinConfig(**_kw(SBSBrillouinConfig, {"mat": "core_material"})))
        m = res["metrics"]
        return {"analysis": "sbs", "dir": m["sbs_direction"], "Omega_GHz": m["Omega_B_2pi_GHz"], "G_B": m["G_B_per_W_m"], "G_pe": m["G_B_photoelastic_only"], "G_mb": m["G_B_moving_boundary_only"], "P_th_mW": m["SBS_ring_threshold_mW"], "ms": res["elapsed_ms"]}

    res = simulate_saw_acousto_optic_mrr(SAWAcoustoOpticConfig(**_kw(SAWAcoustoOpticConfig)))
    m = res["metrics"]
    return {"analysis": "saw", "mode": m["acoustic_mode_type"], "v_open": m["v_open_m_per_s"], "f_SAW_GHz": m["f_SAW_GHz"], "K2_pct": m["K_eff_sq_pct"], "g0_kHz": m["optomechanical_g0_2pi_kHz"], "V_pi_V": m["V_pi_MRR_V"], "P_pi_mW": m["P_pi_MRR_mW"], "ms": res["elapsed_ms"]}


def agent_nanoantenna_tcmt(params: dict) -> dict:
    """First-principles Nanoantenna / Metasurface TCMT solver (<150 tokens): MIM absorber, Fano/EIT/qBIC, Mid-IR SEIRA & EP."""
    valid = {f.name for f in fields(NanoantennaTCMTConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    res = simulate_nanoantenna_tcmt(NanoantennaTCMTConfig(**kw))
    m = res["metrics"]
    return {k: v for k, v in m.items() if v is not None} | {"ms": res["elapsed_ms"]}


def agent_2d_material_mrr(params: dict) -> dict:
    """First-principles 27-Material 2D vdW on MRR solver (<150 tokens): Graphene/BLG, TMDs, Bulk vdW, PtSe2/PdSe2/ReS2, hBN/h10BN/a-MoO3/a-V2O5, BP/b-AsP/Te, MXenes, Bi2Se3/WTe2, NbOCl2/In2Se3/CIPS/GaSe."""
    if params.get("list_materials"):
        mats = list_2d_materials(family=params.get("family"), wavelength_nm=params.get("wl_nm") or params.get("wavelength_nm"))
        return {"count": len(mats), "materials": [f"{m['name']}({m['family']})" for m in mats]}
    aliases = {
        "mat_2d": "material_2d", "mat": "core_material", "wl_nm": "wavelength_nm",
        "r_um": "ring_radius_um", "h_um": "film_height_um", "w_ring_um": "ring_width_um",
        "angle_deg": "crystal_angle_deg", "t_2d_nm": "thickness_nm_override",
    }
    valid = {f.name for f in fields(TwoDMaterialMRRConfig)}
    kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}
    res = simulate_2d_material_mrr(TwoDMaterialMRRConfig(**kw))
    m = res["metrics"]
    return {
        "mat_2d": m["material_2d"],
        "fam": m["family"],
        "cap": m["capacitor_type"],
        "alpha_min": m["alpha_2d_min_dB_per_cm"],
        "alpha_max": m["alpha_2d_max_dB_per_cm"],
        "EA_dB_cm": m["EA_modulation_depth_dB_per_cm"],
        "shift_pm": m["max_resonance_shift_pm"],
        "dn_dk": m["phase_to_loss_ratio_dn_dk"],
        "MRR_ER_dB": m["MRR_dynamic_ER_dB"],
        "f_3dB_GHz": m["f_3dB_total_GHz"],
        "E_fJ": m["energy_per_bit_fJ"],
        "regime": m["dispersion_regime"],
        "ms": res["elapsed_ms"],
    }


def agent_photodetector(params: dict) -> dict:
    """First-principles Ge-on-Si Waveguide PD & O-E-O Photonic Neuron solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "waveguide_pd").lower().strip()
    if analysis in ("oeo", "oeo_neuron", "neuron"):
        valid = {f.name for f in fields(OEONeuronConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_oeo_neuron(OEONeuronConfig(**kw))
        m = res["metrics"]
        return {"analysis": "oeo_neuron", "shape": m["activation_shape"], "gain": m["max_differential_gain_dPout_dPin"], "cascadable": m["optical_cascadable"], "BW_GHz": m["neuron_bandwidth_GHz"], "E_fJ": m["energy_total_fJ_per_op"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(WaveguidePDConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"ge_si_pd_{kw.get('pd_architecture', 'vertical_pin')}.gds")
    res = simulate_waveguide_photodetector(WaveguidePDConfig(**kw))
    m = res["metrics"]
    return {"analysis": "waveguide_pd", "arch": m["pd_architecture"], "R_AW": m["responsivity_A_per_W"], "QE_pct": m["quantum_efficiency_pct"], "alpha_dB_um": m["effective_modal_alpha_dB_per_um"], "f_3dB_GHz": m["f_3dB_OE_GHz"], "I_dark_nA": m["dark_current_nA"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_polarization_mdm(params: dict) -> dict:
    """First-principles PSR Polarization Rotator, PBS & MDM Mode Multiplexer solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "psr").lower().strip()
    if analysis in ("mdm", "mdm_te1", "mdm_te2", "pbs", "pbs_dc"):
        valid = {f.name for f in fields(PBSMDMConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if analysis in ("mdm_te1", "mdm_te2", "pbs_dc") and "device_type" not in kw:
            kw["device_type"] = analysis
        elif analysis == "pbs" and "device_type" not in kw:
            kw["device_type"] = "pbs_dc"
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"{kw.get('device_type', 'mdm_te1')}.gds")
        res = simulate_pbs_or_mdm(PBSMDMConfig(**kw))
        m = res["metrics"]
        return {"analysis": m["device_type"], "W_bus_um": m["phase_matched_w_bus_um"], "L_pi_um": m["coupling_length_L_pi_um"], "IL_dB": m["insertion_loss_dB"], "XT_dB": m["crosstalk_or_PER_dB"], "BW_1dB_nm": m["bw_1dB_nm"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(PSRConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / "psr_rotator.gds")
    res = simulate_psr_rotator(PSRConfig(**kw))
    m = res["metrics"]
    return {"analysis": "psr", "W_hyb_um": m["hybridization_width_um"], "dn_hyb": m["anticrossing_gap_dn"], "conv_pct": m["conversion_efficiency_pct"], "PER_dB": m["PER_dB"], "L99_um": m["L_taper_99pct_um"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_pcm_photonics(params: dict) -> dict:
    """First-principles Non-Volatile PCM (Sb2Se3/Sb2S3/GSST/GST/VO2) MRR & SET/RESET Thermal Pulse FEM (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "pcm_mrr").lower().strip()
    if analysis in ("pcm_pulse", "pulse", "thermal_pulse", "set_reset"):
        valid = {f.name for f in fields(PCMThermalPulseConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_pcm_thermal_pulse(PCMThermalPulseConfig(**kw))
        m = res["metrics"]
        return {"analysis": "pcm_pulse", "pcm": m["pcm_material"], "R_th": m["R_th_PCM_K_per_mW"], "RST_T_K": m["RESET_T_peak_K"], "quench_K_ns": m["RESET_quench_rate_K_per_ns"], "RST_ok": m["RESET_amorphization_pass"], "SET_T_K": m["SET_T_peak_K"], "SET_X": m["SET_crystallized_fraction"], "SET_ok": m["SET_crystallization_pass"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(PCMMRRConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"pcm_{kw.get('pcm_material', 'Sb2Se3')}_mrr.gds")
    res = simulate_pcm_mrr_switch(PCMMRRConfig(**kw))
    m = res["metrics"]
    return {"analysis": "pcm_mrr", "pcm": m["pcm_material"], "dn": m["delta_neff_a_to_c"], "FOM": m["modal_FOM_dn_over_dk"], "L_pi_um": m["L_pi_um"], "shift_nm": m["resonance_shift_a_to_c_nm"], "ER_dB": m["MRR_switching_ER_dB"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_photonic_computing(params: dict) -> dict:
    """First-principles Photonic Neural Network Matrix Engine: MRR Weight Bank, BEOL Clements/Reck/SVD Mesh, Thermal/Coupler Self-Cal & Optical Conv2D (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "mrr_weight_bank").lower().strip()
    if analysis in ("clements_beol_broadband", "beol_clements", "clements_broadband"):
        valid = {f.name for f in fields(BroadbandClementsBEOLConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"clements_beol_N{kw.get('mesh_size_n', 4)}.gds")
        res = simulate_broadband_beol_clements_mesh(BroadbandClementsBEOLConfig(**kw))
        m = res["metrics"]
        return {"analysis": "clements_beol_broadband", "N": m["mesh_size_N"], "heaters": m["num_heaters"], "pads": m["num_BEOL_pads"], "one_minus_F": m["one_minus_fidelity_1550nm"], "IL_dB": m["insertion_loss_dB"], "bw_unmatched_nm": m["bw_F99_unmatched_edge_nm"], "bw_DC_nm": m["bw_F99_delay_matched_DC_nm"], "bw_SWG_nm": m["bw_F99_delay_matched_SWG_nm"], "drc": m["drc_clean"], "lvs": m["lvs_clean"], "loops": m["lvs_heater_loops_verified"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}
    if analysis in ("svd_multiplier", "svd_mvm", "svd_mesh", "usvt"):
        valid = {f.name for f in fields(SVDMatrixMultiplierConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"svd_multiplier_N{kw.get('mesh_size_n', 4)}.gds")
        res = simulate_svd_optical_matrix_multiplier(SVDMatrixMultiplierConfig(**kw))
        m = res["metrics"]
        return {"analysis": "svd_multiplier", "N": m["mesh_size_N"], "heaters": m["total_heaters"], "pads": m["total_BEOL_pads"], "ge_dumps": m["ge_dump_terminators"], "sigma_floor": m["attenuator_sigma_floor"], "err_no_precomp": m["err_without_attenuator_phase_precomp"], "err_stage1": m["err_stage1_separate_mesh_fit"], "err_stage2": m["err_stage2_joint_36heater_fit"], "fidelity": m["fidelity_1550nm"], "bw_F99_nm": m["bw_F99_nm"], "drc": m["drc_clean"], "lvs": m["lvs_clean"], "loops": m["lvs_heater_loops_verified"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}
    if analysis in ("mzi_thermal_coupler_cal", "mzi_calibration", "thermal_coupler_cal"):
        valid = {f.name for f in fields(MZIMeshCalibrationAuditConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_mzi_mesh_thermal_and_coupler_calibration(MZIMeshCalibrationAuditConfig(**kw))
        m = res["metrics"]
        return {"analysis": "mzi_thermal_coupler_cal", "N": m["mesh_size_N"], "xt_max_pct": m["max_neighbor_thermal_share_pct"], "infid_no_heat": m["infidelity_no_heat"], "infid_sub_heat": m["infidelity_with_substrate_heat"], "infid_naive_Hinv": m["infidelity_naive_linear_H_inv"], "infid_Pge0_fit": m["infidelity_nonnegative_circuit_fit"], "Hinv_dP_mW": m["linear_cal_power_penalty_mW"], "miller_Tmax": m["miller_max_cross_transmission"], "mc_infid_raw": m["mc_median_infidelity_as_programmed"], "mc_infid_cal": m["mc_median_infidelity_recalibrated"], "yield_pct": m["mc_yield_F999_recalibrated_pct"], "ms": res["elapsed_ms"]}
    if analysis in ("optical_conv2d_enob", "conv2d_enob", "optical_conv2d"):
        valid = {f.name for f in fields(OpticalConv2DReceiverConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_optical_conv2d_receiver_benchmark(OpticalConv2DReceiverConfig(**kw))
        m = res["metrics"]
        return {"analysis": "optical_conv2d_enob", "n_tr": m["train_samples_writer_disjoint"], "n_te": m["test_samples_writer_disjoint"], "acc_coh_pct": m["optical_coherent_noisy_acc_pct"], "acc_sign_lost_PD_pct": m["optical_sign_lost_mismatched_PD_acc_pct"], "acc_matched_PD_pct": m["optical_hardware_matched_PD_noisy_acc_pct"], "gain_pp": m["hardware_matched_PD_recovery_gain_pp"], "ENOB_bits": m["measured_MVM_ENOB_bits"], "SNR_dB": m["analog_receiver_SNR_dB"], "bw_coh_nm": m["bw_within_1p5pp_coherent_nm"], "bw_PD_nm": m["bw_within_1p5pp_square_law_PD_nm"], "ms": res["elapsed_ms"]}
    if analysis in ("mzi_mesh", "clements", "reck", "unitary_mesh"):
        valid = {f.name for f in fields(MZIMeshConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if analysis in ("clements", "reck") and "architecture" not in kw:
            kw["architecture"] = analysis
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mzi_mesh_{kw.get('architecture', 'clements')}_N{kw.get('mesh_size_n', 6)}.gds")
        res = simulate_mzi_unitary_mesh(MZIMeshConfig(**kw))
        m = res["metrics"]
        return {"analysis": "mzi_mesh", "arch": m["architecture"], "N": m["mesh_size_N"], "MZIs": m["num_MZIs"], "fro_err": m["ideal_decomposition_fro_err"], "fidelity": m["mean_unitary_fidelity"], "IL_dB": m["mean_insertion_loss_dB"], "TOPS": m["throughput_TOPS"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(MRRWeightBankConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    res = simulate_mrr_weight_bank(MRRWeightBankConfig(**kw))
    m = res["metrics"]
    return {"analysis": "mrr_weight_bank", "shape": m["matrix_shape"], "xt_pct": m["nearest_neighbor_crosstalk_pct"], "ENOB_raw": m["ENOB_bits_uncompensated"], "ENOB_comp": m["ENOB_bits_precompensated"], "TOPS_mm2": m["compute_density_TOPS_per_mm2"], "fJ_MAC": m["energy_efficiency_fJ_per_MAC"], "ms": res["elapsed_ms"]}


def agent_wbg_awg(params: dict) -> dict:
    """First-principles Waveguide Bragg Grating (WBG) & Arrayed Waveguide Grating (AWG) solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "wbg").lower().strip()
    if analysis in ("awg", "awg_demux"):
        valid = {f.name for f in fields(AWGConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"awg_1x{kw.get('num_channels', 8)}.gds")
        res = simulate_awg_demux(AWGConfig(**kw))
        m = res["metrics"]
        return {"analysis": "awg", "ch": m["num_channels"], "m_ord": m["diffraction_order_m"], "R_FPR_um": m["FPR_focal_length_um"], "FSR_nm": m["FSR_nm"], "IL_dB": m["center_channel_IL_dB"], "XT_dB": m["adjacent_crosstalk_dB"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(WaveguideBraggConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"wbg_{kw.get('grating_type', 'pi_phase_shifted')}.gds")
    res = simulate_waveguide_bragg_grating(WaveguideBraggConfig(**kw))
    m = res["metrics"]
    return {"analysis": "wbg", "type": m["grating_type"], "period_nm": m["bragg_period_nm"], "R_pct": m["peak_reflectivity_pct"], "SB_nm": m["stopband_3dB_nm"], "SLSR_dB": m["sidelobe_suppression_dB"], "pi_Q": m["pi_defect_Q"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_pic_netlist(params: dict) -> dict:
    """Native License-Free Frequency-Domain Photonic IC S-Matrix Circuit Netlist Solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(PICNetlistConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_snp") and not kw.get("export_snp_path"):
        kw["export_snp_path"] = str(AGENT_OUT_DIR / f"pic_{kw.get('preset', 'ramzi_linearized')}.s4p")
    res = simulate_pic_circuit_netlist(PICNetlistConfig(**kw))
    m = res["metrics"]
    return {"circuit": m["circuit_name"], "comps": m["num_components"], "ports": m["num_external_ports"], "passive": m["passivity_verified"], "min_IL_dB": m["min_insertion_loss_dB"], "max_ER_dB": m["max_extinction_ratio_dB"], "tau_ps": m["peak_group_delay_ps"], "snp": m["snp_path"], "ms": res["elapsed_ms"]}


def agent_inverse_adjoint(params: dict) -> dict:
    """Native 2D-FDFD Exact Adjoint-Gradient Inverse Photonic Shape Optimizer (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(AdjointInverseConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / "adjoint_inverse_y_branch.gds")
    res = optimize_inverse_photonic_device(AdjointInverseConfig(**kw))
    m = res["metrics"]
    return {"device": m["device_type"], "T_init_pct": m["initial_transmission_pct"], "IL_init_dB": m["initial_IL_dB"], "T_opt_pct": m["optimized_transmission_pct"], "IL_opt_dB": m["optimized_IL_dB"], "gain_dB": m["IL_improvement_dB"], "evals": m["adjoint_evaluations"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_mrr_ep(params: dict) -> dict:
    """First-principles Microring Resonator Exceptional Point (MRR-EP) solver (<150 tokens): Chiral CW/CCW EP2, Bus-Mirror Exceptional Surface (ES), Higher-Order PT EP2/EP3/EP4, Anti-PT Bus EP, Dynamic Encircling & Petermann K_P audit."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    aliases = {"n": "order_n", "mat": "core_material", "wl_nm": "wavelength_nm", "r_um": "ring_radius_um", "j_ghz": "coupling_j_ghz", "eps_ghz": "perturbation_ghz"}
    valid = {f.name for f in fields(MRRExceptionalPointConfig)}
    kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mrr_ep_{kw.get('regime', 'chiral_single_ring')}.gds")
    res = simulate_mrr_exceptional_point(MRRExceptionalPointConfig(**kw))
    m = res["metrics"]
    out = {"regime": m["regime"], "N": m["order_N"], "ms": res["elapsed_ms"]}
    for k in (
        "fitted_power_law_exponent", "EP_vs_DP_signal_gain", "Petermann_K_P_at_perturbation",
        "SNR_ratio_vs_DP_at_perturbation", "eigenvector_chirality", "reflection_asymmetry_dB",
        "fab_drift_immune_ES", "exact_AntiPT_EP_detuning_GHz", "chiral_switching_contrast",
        "synthesized_gap_EP_um", "gds_path",
    ):
        if k in m:
            out[k] = m[k]
    return out


def agent_opa_lidar(params: dict) -> dict:
    """Live first-principles 1D/2D Optical Phased Array & LiDAR solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    aliases = {"mat": "core_material", "n": "num_antennas", "pitch_um": "array_pitch_um", "wl_nm": "wavelength_nm", "steer_deg": "steer_theta_deg"}
    valid = {f.name for f in fields(OPALiDARConfig)}
    kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"opa_N{kw.get('num_antennas', 16)}.gds")
    res = simulate_optical_phased_array(OPALiDARConfig(**kw))
    m = res["metrics"]
    return {"N": m["num_antennas"], "layout": m["pitch_layout"], "peak_deg": m["steered_peak_theta_deg"], "FWHM_deg": m["beam_FWHM_theta_deg"], "SLSR_dB": m["SLSR_sidelobe_suppression_dB"], "FoV_x": m["FoV_theta_deg"], "dpsi_dlam": m["wavelength_steering_deg_per_nm"], "spots_2D": m["resolvable_2D_spots"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_slab_diffractive(params: dict) -> dict:
    """Live first-principles 2D ASM Slab Rowland FPR & trainable On-Chip Diffractive PDDNN solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    aliases = {"mat": "core_material", "wl_nm": "wavelength_nm", "layers": "num_diffractive_layers", "slots": "num_phase_slots", "task": "target_task"}
    valid = {f.name for f in fields(SlabDiffractiveConfig)}
    kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"slab_{kw.get('mode', 'diffractive_pddnn')}.gds")
    res = simulate_slab_diffractive_pic(SlabDiffractiveConfig(**kw))
    m = res["metrics"]
    return {k: v for k, v in m.items() if k != "initial_loss"} | {"ms": res["elapsed_ms"]}


def agent_eam_soa(params: dict) -> dict:
    """Live first-principles GeSi FKE / InP QCSE EAM & Traveling-Wave SOA/EDWA solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "eam").lower().strip()
    if analysis in ("soa", "edwa", "amplifier", "soa_ingaasp", "edwa_si3n4"):
        valid = {f.name for f in fields(OpticalAmplifierConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if analysis in ("edwa", "edwa_si3n4") and "amp_type" not in kw:
            kw["amp_type"] = "edwa_si3n4"
            kw.setdefault("length_mm", 100.0)
            kw.setdefault("pump_or_current_ma", 250.0)
            kw.setdefault("internal_loss_db_per_cm", 0.15)
            kw.setdefault("active_width_um", 1.6)
            kw.setdefault("active_height_um", 0.8)
            kw.setdefault("confinement_gamma", 0.75)
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"amp_{kw.get('amp_type', 'soa_ingaasp')}.gds")
        res = simulate_optical_amplifier(OpticalAmplifierConfig(**kw))
        m = res["metrics"]
        return {"analysis": m["amp_type"], "G0_dB": m["small_signal_gain_G0_dB"], "G_op_dB": m["operating_gain_dB"], "Psat_dBm": m["P_sat_out_3dB_dBm"], "NF_dB": m["noise_figure_NF_dB"], "ripple_dB": m["facet_gain_ripple_dB"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(EAMConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"eam_{kw.get('eam_type', 'gesi_fke')}.gds")
    res = simulate_eam_modulator(EAMConfig(**kw))
    m = res["metrics"]
    return {"analysis": m["eam_type"], "IL_dB": m["insertion_loss_dB"], "ER_dB": m["extinction_ratio_dB"], "OMA_dB": m["OMA_dB"], "chirp": m["henry_chirp_alpha_H"], "f_3dB_GHz": m["f_3dB_RC_GHz"], "E_fJ": m["energy_per_bit_fJ"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_gnlse_ppln(params: dict) -> dict:
    """Live first-principles Single-Pass GNLSE Supercontinuum & PPLN QPM SHG/SFG/DFG solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "ppln").lower().strip()
    if analysis in ("gnlse", "supercontinuum", "sc"):
        aliases = {"mat": "core_material", "wl_nm": "pump_wavelength_nm", "p_w": "peak_power_w", "l_mm": "waveguide_length_mm"}
        valid = {f.name for f in fields(GNLSEConfig)}
        kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}
        res = simulate_gnlse_supercontinuum(GNLSEConfig(**kw))
        m = res["metrics"]
        return {"analysis": "gnlse", "mat": m["core_material"], "beta2": m["beta2_ps2_per_km"], "gamma": m["gamma_Kerr_W_per_m"], "N_sol": m["soliton_order_N"], "SC_nm": m["SC_20dB_bandwidth_nm"], "octaves": m["SC_20dB_octaves"], "ms": res["elapsed_ms"]}
    aliases = {"mat": "core_material", "wl_nm": "pump_wavelength_nm", "p_mw": "pump_power_mw", "l_mm": "length_mm"}
    valid = {f.name for f in fields(PPLNQPMConfig)}
    kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"ppln_{kw.get('process', 'shg')}.gds")
    res = simulate_ppln_qpm(PPLNQPMConfig(**kw))
    m = res["metrics"]
    return {"analysis": f"ppln_{m['process']}", "Lambda_um": m["QPM_poling_period_um"], "eta0_pct_Wcm2": m["normalized_efficiency_pct_per_W_cm2"], "P_out_mW": m["output_generated_power_mW"], "eff_pct": m["conversion_efficiency_pct"], "FWHM_nm": m["acceptance_FWHM_nm"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_routing_crossings(params: dict) -> dict:
    """Live first-principles 2D-FDFD MMI Waveguide Crossing, Adiabatic Taper & PIC Auto-Router (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "crossing").lower().strip()
    if analysis in ("taper", "adiabatic_taper"):
        valid = {f.name for f in fields(AdiabaticTaperConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"taper_{kw.get('profile', 'milton_burns')}.gds")
        res = simulate_adiabatic_taper(AdiabaticTaperConfig(**kw))
        return res["metrics"] | {"ms": res["elapsed_ms"]}
    if analysis in ("router", "auto_router", "route"):
        valid = {f.name for f in fields(PICAutoRouterConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"pic_route_N{kw.get('num_channels', 4)}.gds")
        res = route_pic_waveguides(PICAutoRouterConfig(**kw))
        return res["metrics"] | {"ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(WaveguideCrossingConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / "mmi_crossing.gds")
    res = simulate_waveguide_crossing(WaveguideCrossingConfig(**kw))
    return res["metrics"] | {"ms": res["elapsed_ms"]}


def agent_isolator_mems(params: dict) -> dict:
    """Live first-principles Ce:YIG / Spatiotemporal Optical Isolator & Photonic MEMS Switch (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or "isolator").lower().strip()
    if analysis in ("mems", "mems_switch", "cantilever", "doubly_clamped"):
        valid = {f.name for f in fields(PhotonicMEMSConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if analysis in ("cantilever", "doubly_clamped") and "beam_type" not in kw:
            kw["beam_type"] = analysis
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mems_{kw.get('beam_type', 'cantilever')}.gds")
        res = simulate_photonic_mems_switch(PhotonicMEMSConfig(**kw))
        return res["metrics"] | {"ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(OpticalIsolatorConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"isolator_{kw.get('iso_type', 'magneto_optic_ceyig')}.gds")
    res = simulate_optical_isolator(OpticalIsolatorConfig(**kw))
    return res["metrics"] | {"ms": res["elapsed_ms"]}


def agent_eom_rf_eye(params: dict) -> dict:
    """Live HFSS-class EOM RF Packaging ABCD + 100G-400G NRZ/PAM4 Eye Diagram, BER, TDECQ & FFE solver (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    aliases = {
        "mat": "core_material",
        "top": "electrode_topology",
        "sub": "substrate_type",
        "launch": "launch_type",
        "fmt": "modulation_format",
        "baud": "baud_rate_gbaud",
        "vpp": "v_pp_drive_v",
        "wb_um": "wirebond_length_um",
        "bump_h_um": "bump_height_um",
        "ffe": "ffe_taps",
        "fiber_km": "fiber_length_km",
        "len_um": "active_length_um",
    }
    valid = {f.name for f in fields(EOMRFLinkConfig)}
    kw = {aliases.get(k, k): v for k, v in params.items() if v is not None and aliases.get(k, k) in valid}
    res = simulate_eom_eye_ber_link(EOMRFLinkConfig(**kw))
    s2p_path = None
    if params.get("export_s2p"):
        s2p_file = AGENT_OUT_DIR / f"eom_pkg_{kw.get('launch_type', 'gsg_probe')}_{kw.get('core_material', 'LN_Xcut')}.s2p"
        s2p_file.write_text(res["rf_packaging"]["touchstone_s2p"], encoding="utf-8")
        s2p_path = str(s2p_file)
    m = res["metrics"]
    out = {
        "launch": m["launch_type"],
        "fmt": m["modulation_format"],
        "Gbps": m["bit_rate_Gbps"],
        "f3dBo_bare_GHz": m["f_3dBo_bare_GHz"],
        "f3dBo_pkg_GHz": m["f_3dBo_packaged_GHz"],
        "S11_67G_dB": m["S11_max_67GHz_dB"],
        "OMA_dBm": m["OMA_outer_dBm"],
        "ER_dB": m["ER_dB"],
        "raw_BER": float(f"{m['raw_BER']:.3e}"),
        "eq_BER": float(f"{m['eq_BER']:.3e}"),
        "TDECQ_dB": m["TDECQ_dB"],
        "verdict": m["fec_verdict"],
        "ms": res["elapsed_ms"],
    }
    if s2p_path:
        out["s2p"] = s2p_path
    return out


def agent_vernier_sil_gyro(params: dict) -> dict:
    """Live External-Cavity Vernier Tunable Laser, Self-Injection-Locked (SIL) Laser + TRN & RFOG Optical Gyroscope (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or params.get("mode") or "vernier_ecl").lower().strip()
    if analysis in ("rfog", "gyro", "gyroscope", "mrr_gyroscope"):
        valid = {f.name for f in fields(MRRGyroscopeConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if "ring_radius_um" in params and "ring_radius_mm" not in kw and params["ring_radius_um"] is not None:
            kw["ring_radius_mm"] = float(params["ring_radius_um"]) * 1e-3
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"rfog_R{kw.get('ring_radius_mm', 5.0):.1f}mm.gds")
        res = simulate_mrr_optical_gyroscope(MRRGyroscopeConfig(**kw))
        m = res["metrics"]
        return {"analysis": "rfog", "Sf_Hz_dps": m["sagnac_scale_factor_Hz_per_deg_s"], "lockin_dps": m["rayleigh_lockin_deadband_deg_per_s"], "kerr_dph": m["kerr_nonreciprocal_bias_deg_per_h"], "ARW": m["shot_noise_ARW_deg_per_rt_h"], "Q_load": m["loaded_Q"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(VernierSILLaserConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if analysis in ("vernier_ecl", "self_injection_locked") and "mode" not in kw:
        kw["mode"] = analysis
    elif analysis in ("sil", "sil_laser", "trn"):
        kw["mode"] = "self_injection_locked"
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mrr_{kw.get('mode', 'vernier_ecl')}.gds")
    res = simulate_vernier_sil_laser(VernierSILLaserConfig(**kw))
    m = res["metrics"]
    if res["mode"] == "self_injection_locked":
        return {"analysis": "sil_laser", "K": m["SIL_stabilization_K"], "lock_GHz": m["locking_bandwidth_GHz"], "lw_free_kHz": m["free_running_linewidth_kHz"], "lw_SIL_Hz": m["SIL_intrinsic_linewidth_Hz"], "TRN_Hz": m["TRN_integrated_linewidth_Hz"], "S10k": m["freq_noise_10kHz_Hz2_per_Hz"], "ms": res["elapsed_ms"]}
    return {"analysis": "vernier_ecl", "M": m["vernier_enhancement_M"], "tune_nm": m["vernier_tuning_range_nm"], "SMSR_dB": m["estimated_SMSR_dB"], "dR_dB": m["sidemode_discrimination_dB"], "lw_kHz": m["intrinsic_linewidth_kHz"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_mrr_mwp(params: dict) -> dict:
    """Live MRR Microwave Photonics: Cascaded TTD/OBFN, Ultra-Deep RF Notch, OEO Phase Noise & Optical Diff/Integrator (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(MRRMWPConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mrr_mwp_{kw.get('mode', 'ttd_obfn')}.gds")
    res = simulate_mrr_mwp_processor(MRRMWPConfig(**kw))
    m = res["metrics"]
    return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}


def agent_eocomb_opo_ssb(params: dict) -> dict:
    """Live Resonant EO Comb (1R/2R), Synthetic Frequency Dimension (SFD), Kerr SSB Magnet-Free Isolator & chi(3)/chi(2) OPO (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or params.get("mode") or "coupled_ring_eocomb").lower().strip()
    if analysis in ("kerr_ssb_isolator", "kerr_ssb", "ssb", "chi3_opo", "chi2_dropo", "opo"):
        valid = {f.name for f in fields(MRROPOSSBConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if analysis in ("kerr_ssb", "ssb"):
            kw["mode"] = "kerr_ssb_isolator"
        elif analysis == "opo":
            kw["mode"] = "chi3_opo"
        elif analysis in ("kerr_ssb_isolator", "chi3_opo", "chi2_dropo"):
            kw["mode"] = analysis
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mrr_{kw.get('mode', 'kerr_ssb_isolator')}.gds")
        res = simulate_mrr_opo_and_kerr_ssb(MRROPOSSBConfig(**kw))
        m = res["metrics"]
        return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(EOCombSFDConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if analysis in ("single_ring_eocomb", "coupled_ring_eocomb", "synthetic_freq_dim") and "mode" not in kw:
        kw["mode"] = analysis
    elif analysis in ("sfd", "synthetic_freq"):
        kw["mode"] = "synthetic_freq_dim"
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mrr_{kw.get('mode', 'coupled_ring_eocomb')}.gds")
    res = simulate_eo_comb_and_sfd(EOCombSFDConfig(**kw))
    m = res["metrics"]
    return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}


def agent_oam_optomech_topo(params: dict) -> dict:
    """Live Angular-Grating OAM Vortex MRR, Cavity Optomechanics / Quantum Transducer & 1D SSH / 2D Hafezi Topological MRR (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or params.get("mode") or "oam_vortex_mrr").lower().strip()
    if analysis in ("cavity_optomechanics", "quantum_transducer", "optomech", "omit", "transducer"):
        valid = {f.name for f in fields(MRROptomechConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if analysis in ("quantum_transducer", "transducer"):
            kw["mode"] = "quantum_transducer"
        else:
            kw["mode"] = "cavity_optomechanics"
        res = simulate_mrr_optomechanics_transducer(MRROptomechConfig(**kw))
        m = res["metrics"]
        return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}
    if analysis in ("ssh_1d", "hafezi_2d_qh", "topological", "topo", "topological_mrr"):
        valid = {f.name for f in fields(TopologicalMRRConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if analysis in ("ssh_1d", "hafezi_2d_qh"):
            kw["mode"] = analysis
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"topo_{kw.get('mode', 'hafezi_2d_qh')}.gds")
        res = simulate_topological_mrr_lattice(TopologicalMRRConfig(**kw))
        m = res["metrics"]
        return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(MRROAMEmitterConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"oam_mrr_l{kw.get('target_oam_charge_l', 2)}.gds")
    res = simulate_mrr_oam_emitter(MRROAMEmitterConfig(**kw))
    m = res["metrics"]
    return {"mode": "oam_vortex_mrr", "l": m["OAM_topological_charge_ell"], "m": m["azimuthal_WGM_order_m"], "q": m["grating_teeth_q"], "wind": m["measured_phase_winding"], "purity_pct": m["OAM_mode_purity_pct"], "theta_deg": m["divergence_peak_theta_deg"], "gds": m["gds_path"], "ms": res["elapsed_ms"]}


def agent_reservoir_switch_sensing(params: dict) -> dict:
    """Live Silicon MRR Photonic Reservoir Computer (XOR/NARMA-10), N×N Optical Switch Fabric, Nanoparticle Sizing & Dual-Comb DCS (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or params.get("mode") or "photonic_reservoir").lower().strip()
    if analysis in ("nanoparticle_sizing", "nanoparticle", "dual_comb_spectroscopy", "dcs", "dual_comb"):
        valid = {f.name for f in fields(MRRSensingSpecConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if analysis in ("dual_comb_spectroscopy", "dcs", "dual_comb"):
            kw["mode"] = "dual_comb_spectroscopy"
        else:
            kw["mode"] = "nanoparticle_sizing"
        res = simulate_mrr_nanoparticle_and_dcs(MRRSensingSpecConfig(**kw))
        m = res["metrics"]
        return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(MRRSystemAppConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if analysis in ("switch_fabric", "switch", "crossbar", "benes"):
        kw["mode"] = "switch_fabric"
        if analysis == "benes":
            kw.setdefault("switch_topology", "benes_2x2")
    else:
        kw["mode"] = "photonic_reservoir"
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mrr_switch_{kw.get('switch_ports_n', 8)}x{kw.get('switch_ports_n', 8)}.gds")
    res = simulate_mrr_reservoir_and_switch(MRRSystemAppConfig(**kw))
    m = res["metrics"]
    return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}


def agent_lab_inversion(params: dict) -> dict:
    """Live Lab-to-Sim Data Inversion (<150 tokens): VNA .s2p de-embedding, Shark-fin R_th fit, Transient step BIC fit & OSA overlay."""
    valid = {f.name for f in fields(LabInversionConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    res = simulate_lab_data_inversion(LabInversionConfig(**kw))
    m = res["metrics"]
    return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}


def agent_generic_2d_fdfd(params: dict) -> dict:
    """Universal Arbitrary-Layout 2D Full-Wave Maxwell TE/TM FDFD & 2.5D EIM solver for primitives or uploaded `.GDS` (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(Generic2DFDFDConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"fdfd_{kw.get('structure', 'mmi_1x2')}.gds")
    res = simulate_generic_2d_fdfd(Generic2DFDFDConfig(**kw))
    m = res["metrics"]
    return {k: v for k, v in list(m.items())[:9] if v is not None} | {"ms": res["elapsed_ms"]}


def agent_mpw_floorplan_lvs(params: dict) -> dict:
    """Foundry MPW Die Floorplan + 127 um Fiber Array + CMP Dummy Fill Density Checker & Geometric Optical LVS (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(MPWFloorplanConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path") and kw.get("mode", "mpw_floorplan") == "mpw_floorplan":
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"mpw_die_{int(kw.get('die_width_um', 1200))}x{int(kw.get('die_height_um', 900))}.gds")
    res = simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(**kw))
    m = res["metrics"]
    return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}


def agent_cryo_snspd_iiiv(params: dict) -> dict:
    """Live Cryogenic 4 K/10 mK Tuning Audit, 2D-FEM Waveguide SNSPD, Heterogeneous III-V-on-Si Taper & Quantum Loss-Chain / Comb Jitter (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(params.get("analysis") or params.get("mode") or "waveguide_snspd").lower().strip()
    if analysis in ("heterogeneous_iiiv", "iiiv", "iii_v", "hybrid_taper"):
        valid = {f.name for f in fields(HeterogeneousIIIVConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / "hybrid_iiiv_si_taper.gds")
        res = simulate_heterogeneous_iiiv_taper(HeterogeneousIIIVConfig(**kw))
        m = res["metrics"]
        return {"mode": "heterogeneous_iiiv"} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}
    if analysis in ("quantum_loss_chain", "microcomb_timing_jitter", "quantum_loss", "comb_jitter", "hom"):
        valid = {f.name for f in fields(QuantumLossJitterConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        kw["mode"] = "microcomb_timing_jitter" if ("jitter" in analysis) else "quantum_loss_chain"
        res = simulate_quantum_loss_chain_and_comb_jitter(QuantumLossJitterConfig(**kw))
        m = res["metrics"]
        return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(CryoSNSPDConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    kw["mode"] = "cryo_tuning_audit" if ("cryo" in analysis and "snspd" not in analysis) else "waveguide_snspd"
    if params.get("export_gds") and not kw.get("export_gds_path") and kw["mode"] == "waveguide_snspd":
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"snspd_{kw.get('snspd_material', 'NbN')}.gds")
    res = simulate_cryo_photonics_and_snspd(CryoSNSPDConfig(**kw))
    m = res["metrics"]
    return {"mode": res["mode"]} | {k: v for k, v in list(m.items())[:8] if v is not None} | {"ms": res["elapsed_ms"]}


def agent_ramzi_suite(params: dict) -> dict:
    """Live Active Ring-Modulated Linearized RAMZI (SFDR3/IMD3/S21_EO), Multi-Ring Box IIR Filter & Large-Signal PAM4 Link (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(RAMZIConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("mode") and "analysis" not in kw:
        kw["analysis"] = str(params["mode"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"ramzi_{kw.get('analysis', 'linearized')}.gds")
    res = simulate_ramzi_suite(RAMZIConfig(**kw))
    m = res["metrics"]
    keep_keys = [
        "architecture", "prototype", "order_N", "optimal_kappa_power", "RAMZI_SFDR3_dB_Hz",
        "SFDR3_gain_over_MZM_dB", "cavity_EO_3dBe_BW_GHz", "passband_ripple_dB", "stopband_rejection_dB",
        "shape_factor_BW1_over_BW20", "RAMZI_RLM", "MZM_RLM", "RAMZI_TDECQ_dB", "TDECQ_reduction_dB", "gds_path",
    ]
    out = {"analysis": res["analysis"]}
    for k in keep_keys:
        if k in m and m[k] is not None:
            out[k] = m[k]
    out["ms"] = round(float(m.get("runtime_s", 0.0)) * 1000.0, 1)
    return out


def agent_multi_mrr(params: dict) -> dict:
    """Live Arbitrary Multi-MRR Network (CROW/SCISSOR/2D Grid/Nested/Taiji), CRIT/EIT Slow-Light, 3/4R Vernier/WDM Bank & Disorder Thermal Auto-Alignment (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(MultiMRRConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("mode") and "analysis" not in kw:
        m_str = str(params["mode"]).lower().strip()
        if m_str in ("vernier_cascade", "wdm_mux_bank"):
            kw["analysis"] = "multi_mrr_vernier_wdm"
            kw["vernier_mode"] = m_str
        else:
            kw["analysis"] = m_str
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"multi_mrr_{kw.get('analysis', 'network')}.gds")
    res = simulate_multi_mrr_suite(MultiMRRConfig(**kw))
    m = res["metrics"]
    keep_keys = [
        "topology", "mode", "scheme", "num_rings", "channels", "supermode_span_GHz", "drop_peak_IL_dB",
        "max_passivity_T_plus_D", "regime", "EIT_contrast_dB", "peak_slow_light_delay_ps", "slow_light_factor_S",
        "extended_FSR_nm", "interstitial_SMSR_dB", "adjacent_crosstalk_dB", "yield_1dB_before_pct",
        "yield_1dB_after_pct", "mean_total_heater_power_mW", "gds_path",
    ]
    out = {"analysis": res["analysis"]}
    for k in keep_keys:
        if k in m and m[k] is not None:
            out[k] = m[k]
    out["ms"] = round(float(m.get("runtime_s", 0.0)) * 1000.0, 1)
    return out


def agent_ramzi_multi_mrr_eom(params: dict) -> dict:
    """Live Multiphysics Si-PN/TFLN RAMZI EOM, Photonic Molecule EO Frequency Shifter/CS-SSB, CROW Slow-Light EOM, 5th-Order SFDR5 RAMZI & Coherent I/Q QAM RAMZI (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(RAMZIMultiMRREOMConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("mode") and "analysis" not in kw:
        m_str = str(params["mode"]).lower().strip()
        if m_str in ("sfdr5_cascaded_ramzi", "iq_ramzi_qam"):
            kw["analysis"] = "high_order_ramzi_and_iq"
            kw["high_order_mode"] = m_str
        else:
            kw["analysis"] = m_str
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"ramzi_eom_{kw.get('analysis', 'multiphysics')}.gds")
    res = simulate_ramzi_multi_mrr_eom(RAMZIMultiMRREOMConfig(**kw))
    m = res["metrics"]
    keep_keys = [
        "platform", "mode", "core_material", "co_optimized_kappa_power", "coopt_RAMZI_SFDR3_dB_Hz",
        "SFDR3_gain_over_MZM_dB", "total_EO_3dBe_BW_GHz", "peak_rabi_conversion_eff_pct",
        "carrier_suppression_dB", "unwanted_sideband_suppression_dB", "slow_light_factor_S",
        "slow_light_V_pi_L_Vcm", "BW_3dBe_TRail_GHz", "optimal_ring_count_N_opt",
        "SFDR5_dual_drive_RAMZI_dB_Hz", "SFDR_gain_over_MZM_dB", "SFDR5_IMD3_slope",
        "IQ_RAMZI_EVM_total_pct", "IQ_MZM_EVM_total_pct", "nonlinear_EVM_reduction_x", "gds_path",
    ]
    out = {"analysis": res["analysis"]}
    for k in keep_keys:
        if k in m and m[k] is not None:
            out[k] = m[k]
    out["ms"] = round(float(m.get("runtime_s", 0.0)) * 1000.0, 1)
    return out


def agent_coupled_cavity_nonlinear(params: dict) -> dict:
    """Live Coupled Dual-Ring SSFM LLE Microcomb (High-Eff Pump-Recycled / Dimer Soliton / AMX-DW), CROW Slow-Light SHG(S^2)/FWM(S^4), Dichroic MZI Nonlinear Cavity, AMX Phase Matching & Coupled Kerr Optical Diode (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(CoupledCavityNonlinearConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("mode") and "analysis" not in kw:
        kw["analysis"] = str(params["mode"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path") and kw.get("analysis", "coupled_dual_ring_lle") != "crow_slow_light_nonlinear":
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"coupled_nl_{kw.get('analysis', 'lle')}.gds")
    res = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(**kw))
    m = res["metrics"]
    keep_keys = [
        "lle_regime", "nl_process", "process", "core_material", "pump_to_comb_efficiency_pct",
        "comb_lines_above_m60dBm", "slow_light_factor_S", "optimal_ring_count_N_opt",
        "enhancement_at_N_opt_dB", "synthesized_MZI_dL_um", "dichroic_signal_extraction_pct",
        "net_conversion_boost_over_point_coupler_x", "optimal_aux_detuning_GHz",
        "residual_mismatch_after_GHz", "conversion_boost_x", "linear_reciprocity_err",
        "peak_nonreciprocal_contrast_dB", "optimal_operating_power_mW", "gds_path",
    ]
    out = {"analysis": res["analysis"]}
    for k in keep_keys:
        if k in m and m[k] is not None:
            out[k] = m[k]
    out["ms"] = round(float(m.get("runtime_s", 0.0)) * 1000.0, 1)
    return out


def agent_multi_mechanism_comb(params: dict) -> dict:
    """Live Multi-Mechanism Frequency Comb Suite: Chi(2) Quadratic/Pockels dual-band (f+2f), EO+Kerr/Pulse-Pumped hybrid, PhCR bidirectional CW/CCW Platicon, Turnkey SIL Soliton, Crystalline Raman-vs-Kerr / Cascaded SBS, and Haus/CQGLE AM/FM Mode-Locked Laser Comb (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(MultiMechanismCombConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"comb_{kw.get('mode', 'chi2_quadratic_comb')}.gds")
    res = simulate_multi_mechanism_comb(MultiMechanismCombConfig(**kw))
    m = res["metrics"]
    keep_keys = [
        "core_material", "gain_platform", "FSR_GHz", "FSR_fundamental_GHz", "raw_GVM_ps_per_m",
        "QPM_period_um", "cascaded_n2_eff_over_n2", "fundamental_comb_lines_45dB",
        "second_harmonic_comb_lines_45dB", "self_referenced_f2f_ready", "RF_optical_walkoff_dn",
        "hybrid_comb_lines_35dB", "spectral_broadening_ratio", "hybrid_conversion_eff_pct",
        "selective_splitting_GHz", "platicon_comb_lines_35dB", "platicon_conversion_eff_pct",
        "deterministic_self_starting", "turnkey_phase_window_deg", "linewidth_narrowing_factor",
        "turnkey_comb_lines_35dB", "turnkey_achieved", "optimal_kerr_safe_radius_um",
        "max_Pth_Raman_over_Kerr", "SBS_threshold_mW", "cascaded_stokes_orders",
        "stokes_1_linewidth_Hz", "pulse_fwhm_ps", "AM_modulation_index", "comb_lines_20dB",
        "comb_regime", "gds_path",
    ]
    out = {"mode": res["mode"], "submode": res.get("submode", "")}
    for k in keep_keys:
        if k in m and m[k] is not None:
            out[k] = m[k]
    out["ms"] = res.get("elapsed_ms", 0.0)
    return out


def agent_comb_engineering_suite(params: dict) -> dict:
    """Live Octave-Spanning f-2f + Broadband Pulley Coupler + Thermal Recoil / OFD Phase Noise AND Multi-Material Comb Platform Benchmark & Parasitic LLE Audit (3PA / Si PIN / TFLN PR vs LiTaO3) (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(CombEngineeringConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path") and kw.get("mode", "octave_f2f_pulley_comb") == "octave_f2f_pulley_comb":
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"octave_pulley_{kw.get('core_material', 'Si3N4')}.gds")
    res = simulate_comb_engineering_suite(CombEngineeringConfig(**kw))
    m = res["metrics"]
    keep_keys = [
        "core_material", "FSR_GHz", "D2_2pi_MHz", "DW_short_nm", "DW_long_nm", "octave_span",
        "pulley_short_DW_recovery_dB", "thermal_stability_FOM", "needs_aux_thermal_laser",
        "f2f_beatnote_SNR_dB_100kHz", "f2f_pll_lock_ready", "OFD_phase_noise_10kHz_dBc_Hz",
        "platforms_benchmarked", "lowest_Pth_platform", "lowest_Pth_mW", "case_A_label",
        "case_A_peak_W", "case_A_pr_shift_GHz", "case_A_free_carrier_cm3", "case_B_label",
        "case_B_peak_W", "case_B_pr_shift_GHz", "case_B_free_carrier_cm3", "gds_path",
    ]
    out = {"mode": res["mode"]}
    if res.get("submode"):
        out["submode"] = res["submode"]
    for k in keep_keys:
        if k in m and m[k] is not None:
            out[k] = m[k]
    out["ms"] = res.get("elapsed_ms", 0.0)
    return out


def agent_swg_photonics_suite(params: dict) -> dict:
    """Live SWG Photonics Suite: Broadband SWG-DC/MMI/PBS, Metamaterial SWG Edge/Single-Etch Grating Couplers & Trapezoidal-Pillar Anti-Bend-Loss SWG-MRR (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(SWGSuiteConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"swg_{kw.get('submode', kw.get('mode', 'dc'))}.gds")
    res = simulate_swg_photonics_suite(SWGSuiteConfig(**kw))
    m = res["metrics"]
    out = {"mode": res["mode"], "submode": res.get("submode", "")}
    for k, v in m.items():
        if v is not None:
            out[k] = v
    out["ms"] = res.get("elapsed_ms", 0.0)
    return out


def agent_phc_nanocavity_suite(params: dict) -> dict:
    """Live 1D & 2D PhC Suite: Quan-Loncar 1D Nanobeam Cavity (Q_rad/V_eff/Purcell), 2D PWE Bandgap/W1 Slow-Light/Akahane L3 Cavity, and C6->C3 Valley-Hall Topological PhC (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(PhCNanocavityConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"phc_{kw.get('submode', kw.get('mode', '1d'))}.gds")
    res = simulate_phc_nanocavity_suite(PhCNanocavityConfig(**kw))
    m = res["metrics"]
    out = {"mode": res["mode"], "submode": res.get("submode", "")}
    for k, v in m.items():
        if v is not None:
            out[k] = v
    out["ms"] = res.get("elapsed_ms", 0.0)
    return out


def agent_slot_plasmonic_rcwa(params: dict) -> dict:
    """Live 2D Vector FEM Slot/Au Hybrid Plasmonic Waveguides, Strict 1D RCWA Grating & Hyperbolic Metalens, and Broadband Sagnac Loop Mirror / Folded Cavity (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(SlotPlasmonicRCWAConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    if params.get("polarization") and "rcwa_pol" not in kw:
        kw["rcwa_pol"] = str(params["polarization"]).upper()
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"slot_rcwa_{kw.get('submode', kw.get('mode', 'slot'))}.gds")
    res = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(**kw))
    m = res["metrics"]
    out = {"mode": res["mode"], "submode": res.get("submode", "")}
    for k, v in m.items():
        if v is not None:
            out[k] = v
    out["ms"] = res.get("elapsed_ms", 0.0)
    return out


def agent_coherent_td_dml_suite(params: dict) -> dict:
    """Live 400G/800G Coherent DP-QPSK/16-QAM/64-QAM Link (4x4 MMI + BPD + BPS DSP), Time-Domain PIC Circuit Netlist + Touchstone .sNp Importer, and DML Laser Rate Equations (f_R, K-factor, RIN, Chirp) (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(CoherentTDDMLConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("analysis") and "mode" not in kw:
        kw["mode"] = str(params["analysis"]).lower().strip()
    if params.get("export_gds") and not kw.get("export_gds_path") and kw.get("mode", "coherent_dp_qam_link") == "coherent_dp_qam_link":
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"coherent_mmi4x4_{kw.get('submode', 'dp_16qam')}.gds")
    res = simulate_coherent_td_dml_suite(CoherentTDDMLConfig(**kw))
    m = res["metrics"]
    out = {"mode": res["mode"], "submode": res.get("submode", "")}
    for k, v in m.items():
        if v is not None:
            out[k] = v
    out["ms"] = res.get("elapsed_ms", 0.0)
    return out


def agent_export_scripts(params: dict) -> dict:
    """Generate runnable `gdsfactory` Python layout code AND Ansys Lumerical MODE/FDTD `.lsf` verification script for any PIC device (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = str(params.get("device") or params.get("codegen_device") or "mrr_pulley").lower().strip()
    mat = str(params.get("core_material") or params.get("mat") or "Si")
    wl = float(params.get("wavelength_nm") or params.get("wl_nm") or 1550.0)
    out_dir = Path(str(params.get("output_dir") or (AGENT_OUT_DIR / "codegen_scripts")))
    out_dir.mkdir(parents=True, exist_ok=True)
    scripts = generate_foundry_scripts(dev, params={"core_material": mat, "wavelength_nm": wl, **{k: v for k, v in params.items() if v is not None}})
    gf_path = out_dir / f"{dev}_{mat}_gdsfactory.py"
    lsf_path = out_dir / f"{dev}_{mat}_lumerical.lsf"
    gf_path.write_text(scripts["gdsfactory_python"], encoding="utf-8")
    lsf_path.write_text(scripts["lumerical_lsf"], encoding="utf-8")
    return {
        "device": dev,
        "core_material": mat,
        "wavelength_nm": wl,
        "gdsfactory_py_path": str(gf_path),
        "gdsfactory_chars": len(scripts["gdsfactory_python"]),
        "lumerical_lsf_path": str(lsf_path),
        "lumerical_lsf_chars": len(scripts["lumerical_lsf"]),
    }


def agent_photonic_naf_pcm(params: dict) -> dict:
    """8-Topology On-Chip Photonic NAF + 4-Boundary Energy Audit OR Multi-Pulse PCM Kinetics/Drift/Amortization (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "photonic_naf_suite").lower().strip()
    if mode in ("pcm_multilevel_suite", "pcm_multilevel", "pcm_kinetics", "pcm_drift"):
        valid = {f.name for f in fields(PCMMultilevelConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_pcm_multilevel_suite(PCMMultilevelConfig(**kw))
        return {"mode": "pcm_multilevel_suite", **res["metrics"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(PhotonicNAFConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"naf_{kw.get('topology', 'T2_receiverless_pd_mrm')}.gds")
    res = simulate_photonic_naf_suite(PhotonicNAFConfig(**kw))
    return {"mode": "photonic_naf_suite", **res["metrics"], "gds": res["gds_path"], "ms": res["elapsed_ms"]}


def agent_bilayer_ferroelectric_aom(params: dict) -> dict:
    """Bilayer Heterogeneous EO+TO MRR (2D-FEM + Screening + FE Margin) OR Suspended Piezo-MEMS AOM-MZM (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "bilayer_eo_to_mrr").lower().strip()
    if mode in ("suspended_piezo_aom", "piezo_aom", "aom_mzm", "fbar", "lamb_aom"):
        valid = {f.name for f in fields(SuspendedPiezoAOMConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"piezo_aom_{kw.get('piezo_material', 'ScAlN_30')}.gds")
        res = simulate_suspended_piezo_aom_mzm(SuspendedPiezoAOMConfig(**kw))
        return {"mode": "suspended_piezo_aom", **res["metrics"], "gds": res["gds_path"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(BilayerEOTOMRRConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"bilayer_{kw.get('upper_eo_material', 'ScAlN_20')}.gds")
    res = simulate_bilayer_eo_to_mrr(BilayerEOTOMRRConfig(**kw))
    return {"mode": "bilayer_eo_to_mrr", **res["metrics"], "gds": res["gds_path"], "ms": res["elapsed_ms"]}


def agent_metasurface_2d_midir_thz(params: dict) -> dict:
    """2D-Periodic Vector RCWA Metasurface (qBIC Finite-NA / Chiral) OR Mid-IR Thermal Emitter / s-SNOM Polariton / 6G THz RIM (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "rcwa_2d_metasurface").lower().strip()
    if mode in ("thermal_emitter", "ssnom_polariton", "thz_rim", "midir_thermal_polariton_thz"):
        valid = {f.name for f in fields(MidIRThermalPolaritonTHzConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if mode != "midir_thermal_polariton_thz":
            kw["mode"] = mode
        elif params.get("submode"):
            kw["mode"] = str(params["submode"])
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"midir_thz_{kw.get('mode', 'thz_rim')}.gds")
        res = simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(**kw))
        return {**res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(RCWA2DMetasurfaceConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("submode") and "structure" not in kw:
        kw["structure"] = str(params["submode"])
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"rcwa2d_{kw.get('structure', 'si_pillar_array')}.gds")
    res = simulate_2d_rcwa_metasurface(RCWA2DMetasurfaceConfig(**kw))
    return {"mode": "rcwa_2d_metasurface", **res["metrics"], "gds": res["gds_path"], "ms": res["elapsed_ms"]}


def agent_ising_bayesian_thermal(params: dict) -> dict:
    """Coherent Ising Machine (CIM/DOPO), Photonic Bayesian NN (PBNN), Hardware-Aware PAT OR Hankel-TMM 3D Thermal Green's Kernel (<150 tokens)."""
    mode = str(params.get("mode") or params.get("analysis") or "coherent_ising_cim").lower().strip()
    if mode in ("thermal_green_kernel", "hankel_thermal", "time_gating"):
        valid = {f.name for f in fields(ThermalGreenKernelConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_multilayer_thermal_green_kernel(ThermalGreenKernelConfig(**kw))
        return {"mode": "thermal_green_kernel", **res["metrics"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(PhotonicIsingBayesianConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if mode != "photonic_ising_bayesian":
        kw["mode"] = mode
    elif params.get("submode"):
        kw["mode"] = str(params["submode"])
    res = simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(**kw))
    return {**res["metrics"], "ms": res["elapsed_ms"]}


def agent_quantum_nonlinear_advanced(params: dict) -> dict:
    """FWM-BS Selective Pump Overcoupling QFC, Boson Sampling/GBS/CNOT/QFP/BHD, OR Chirped PPLN/EFISH/TFLN DC Drift (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "quantum_fwm_bs_overcoupling").lower().strip()
    if mode in ("boson_sampling_gbs", "dual_rail_cnot_bell", "frequency_bin_qfp", "onchip_bhd_cv", "integrated_quantum_circuits"):
        valid = {f.name for f in fields(IntegratedQuantumCircuitConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if mode != "integrated_quantum_circuits":
            kw["mode"] = mode
        elif params.get("submode"):
            kw["mode"] = str(params["submode"])
        res = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(**kw))
        return {**res["metrics"], "ms": res["elapsed_ms"]}
    if mode in ("chirped_ppln", "photo_induced_efish", "tfln_dc_drift_ito", "chirped_ppln_efish_drift"):
        valid = {f.name for f in fields(ChirpedPPLNEFISHDriftConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if mode != "chirped_ppln_efish_drift":
            kw["mode"] = mode
        elif params.get("submode"):
            kw["mode"] = str(params["submode"])
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"ppln_{kw.get('mode', 'chirped_ppln')}.gds")
        res = simulate_chirped_ppln_efish_drift(ChirpedPPLNEFISHDriftConfig(**kw))
        return {**res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(QuantumFWMBSOvercouplingConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    res = simulate_quantum_fwm_bs_overcoupling(QuantumFWMBSOvercouplingConfig(**kw))
    return {"mode": "quantum_fwm_bs_overcoupling", **res["metrics"], "ms": res["elapsed_ms"]}


def agent_general_eme_pml_yield(params: dict) -> dict:
    """General Multi-Segment EME Propagator, Complex Cylindrical SC-PML Bend/Thin-BOX FEM OR Foundry Corner/MC Yield Sign-Off (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "general_eme_propagator").lower().strip()
    if mode in ("cylindrical_pml_bend_leakage", "pml_bend", "thin_box", "bend_radiation"):
        valid = {f.name for f in fields(CylindricalPMLBendConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_cylindrical_pml_bend_leakage(CylindricalPMLBendConfig(**kw))
        return {"mode": "cylindrical_pml_bend_leakage", **res["metrics"], "ms": res["elapsed_ms"]}
    if mode in ("foundry_signoff_mc_yield", "signoff_yield", "mc_yield", "corner_yield"):
        valid = {f.name for f in fields(FoundrySignoffYieldConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_foundry_signoff_mc_yield(FoundrySignoffYieldConfig(**kw))
        return {"mode": "foundry_signoff_mc_yield", **res["metrics"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(GeneralEMEConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("submode") and "preset" not in kw:
        kw["preset"] = str(params["submode"])
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"eme_{kw.get('preset', 'spot_size_converter')}.gds")
    res = simulate_general_eme_propagator(GeneralEMEConfig(**kw))
    return {"mode": "general_eme_propagator", **res["metrics"], "gds": res["gds_path"], "ms": res["elapsed_ms"]}


def agent_fdtd_2d_timedomain(params: dict) -> dict:
    """2D Time-Domain Yee FDTD + CPML + Broadband DFT Flux + Ring-Down Q + Kerr SPM (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(FDTD2DConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("mode") and "structure" not in kw:
        kw["structure"] = str(params["mode"])
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"fdtd2d_{kw.get('structure', 'bragg_cavity_ringdown')}.gds")
    res = simulate_2d_fdtd_timedomain(FDTD2DConfig(**kw))
    return {**res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}


def agent_bpm_3d_interlayer(params: dict) -> dict:
    """3D Wide-Angle Pade(1,1) Split-Step BPM for Interlayer Escalators, 3D DC, Spot Tapers & Lattices (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(BPM3DConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("device") and "mode" not in kw:
        kw["mode"] = str(params["device"])
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"bpm3d_{kw.get('mode', 'interlayer_escalator')}.gds")
    res = simulate_3d_bpm_interlayer(BPM3DConfig(**kw))
    return {**res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}


def agent_eo_metaline_dpnn(params: dict) -> dict:
    """On-Chip EO-Metaline (PhC-GT / Huygens / Balanced Twin-GT) OR Complex-Weight Slab EO-DPNN (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "eo_metaline").lower().strip()
    if mode in ("complex_slab_eodpnn", "eo_dpnn", "dpnn", "diffractive_eodpnn"):
        valid = {f.name for f in fields(ComplexSlabEODPNNConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / "complex_slab_eodpnn.gds")
        res = simulate_complex_slab_eodpnn(ComplexSlabEODPNNConfig(**kw))
        return {"mode": "complex_slab_eodpnn", **res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(OnChipEOMetalineConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if mode in ("phc_gt_single", "huygens_dual_cavity", "balanced_mmi_twin_gt") and "architecture" not in kw:
        kw["architecture"] = mode
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"eo_metaline_{kw.get('architecture', 'balanced_mmi_twin_gt')}.gds")
    res = simulate_onchip_eo_metaline(OnChipEOMetalineConfig(**kw))
    return {"mode": "onchip_eo_metaline", **res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}


def agent_fiber_packaging_2dgc(params: dict) -> dict:
    """2D Polarization Grating Coupler (2D-GC), 6-DOF FAU/Micro-Lens ABCD Packaging, OR Exact Bessel LP_lm Few-Mode Fiber (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "twod_grating_coupler").lower().strip()
    if mode in ("fau_packaging_lenses", "fau", "packaging", "ball_lens", "grin_lens"):
        valid = {f.name for f in fields(FAUPackagingLensConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_fau_packaging_and_lenses(FAUPackagingLensConfig(**kw))
        return {"mode": "fau_packaging_lenses", **res["metrics"], "ms": res["elapsed_ms"]}
    if mode in ("few_mode_fiber_lp", "fmf", "lp_modes", "fiber_modes"):
        valid = {f.name for f in fields(FewModeFiberConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_few_mode_fiber_lp_modes(FewModeFiberConfig(**kw))
        return {"mode": "few_mode_fiber_lp", **res["metrics"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(TwoDGratingCouplerConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / "grating_2d_pol_splitter.gds")
    res = simulate_2d_polarization_grating(TwoDGratingCouplerConfig(**kw))
    return {"mode": "twod_grating_coupler", **res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}


def agent_laser_apd_midir_link(params: dict) -> dict:
    """Exact TMM DFB/DBR/FP Laser (SMSR), McIntyre Ge/Si & InGaAs APD Receiver, OR Mid-IR QCL/ICL Gas Sensing Link (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "dfb_dbr_laser").lower().strip()
    if mode in ("avalanche_pd", "apd", "ge_si_apd", "ingaas_apd"):
        valid = {f.name for f in fields(AvalanchePDConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_avalanche_photodiode(AvalanchePDConfig(**kw))
        return {"mode": "avalanche_pd", **res["metrics"], "ms": res["elapsed_ms"]}
    if mode in ("midir_qcl_sensing_link", "midir_link", "qcl_sensing", "gas_lod"):
        valid = {f.name for f in fields(MidIRSensingLinkConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_midir_qcl_sensing_link(MidIRSensingLinkConfig(**kw))
        return {"mode": "midir_qcl_sensing_link", **res["metrics"], "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(DFBDBRLaserConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if mode in ("qws_dfb", "uniform_dfb", "dbr", "fp") and "cavity_type" not in kw:
        kw["cavity_type"] = mode
    if params.get("export_gds") and not kw.get("export_gds_path"):
        kw["export_gds_path"] = str(AGENT_OUT_DIR / f"laser_{kw.get('cavity_type', 'qws_dfb')}.gds")
    res = simulate_dfb_dbr_fp_laser(DFBDBRLaserConfig(**kw))
    return {"mode": "dfb_dbr_laser", **res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}


def agent_stress_optic_fem(params: dict) -> dict:
    """Live 2D Vector Plane-Strain Thermo-Mechanical Stress-Optic FEM (ElementTriP2) (<150 tokens)."""
    valid = {f.name for f in fields(ThermoMechStressOpticConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    res = simulate_thermomech_stress_optic_fem(ThermoMechStressOpticConfig(**kw))
    return {"mode": "thermomech_stress_optic_fem", **res["metrics"], "ms": res["elapsed_ms"]}


def agent_fmcw_cpo_robust_inv(params: dict) -> dict:
    """Coherent FMCW LiDAR, 1.6T-6.4T CPO Co-Design, OR 3-Corner Fabrication-Robust Adjoint 2D-FDFD Inverse Design (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(params.get("mode") or params.get("analysis") or "fmcw_lidar").lower().strip()
    if mode in ("cpo_codesign", "cpo", "lpo", "shoreline"):
        valid = {f.name for f in fields(CPOSystemCoDesignConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        res = simulate_cpo_system_codesign(CPOSystemCoDesignConfig(**kw))
        return {"mode": "cpo_codesign", **res["metrics"], "ms": res["elapsed_ms"]}
    if mode in ("robust_adjoint_inverse", "robust_inverse", "three_corner_inverse", "wdm_demux_1310_1550"):
        valid = {f.name for f in fields(RobustAdjointInverseConfig)}
        kw = {k: v for k, v in params.items() if v is not None and k in valid}
        if params.get("export_gds") and not kw.get("export_gds_path"):
            kw["export_gds_path"] = str(AGENT_OUT_DIR / f"robust_inv_{kw.get('device', 'wdm_demux_1310_1550')}.gds")
        res = simulate_robust_adjoint_inverse_design(RobustAdjointInverseConfig(**kw))
        return {"mode": "robust_adjoint_inverse", **res["metrics"], "gds": res.get("gds_path"), "ms": res["elapsed_ms"]}
    valid = {f.name for f in fields(FMCWLiDARConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    res = simulate_fmcw_coherent_lidar(FMCWLiDARConfig(**kw))
    return {"mode": "fmcw_lidar", **res["metrics"], "ms": res["elapsed_ms"]}


def agent_eda_compact_compiler(params: dict) -> dict:
    """Turnkey Verilog-A / SPICE / gdsfactory / Lumerical / COMSOL / Meep / Tidy3D EDA Compact Model Compiler (<150 tokens)."""
    AGENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = {f.name for f in fields(EDACompactModelConfig)}
    kw = {k: v for k, v in params.items() if v is not None and k in valid}
    if params.get("export_files") and not kw.get("export_dir"):
        kw["export_dir"] = str(AGENT_OUT_DIR / f"eda_bundle_{kw.get('device_name', 'mrr_modulator_cband')}")
    res = generate_eda_compact_models_and_scripts(EDACompactModelConfig(**kw))
    return {"mode": "eda_compact_compiler", **res["metrics"], "files": len(res.get("exported_files", [])), "ms": res["elapsed_ms"]}








