"""Local Starlette ASGI Backend for `MicroRing Studio v3.0` (`127.0.0.1` Only).

Serves the offline native desktop / browser UI and exposes clean JSON endpoints for:
  - Conversational Photonics Design Copilot (`/api/chat_init`, `/api/chat`)
  - Bidirectional GDSII / OASIS upload, polygon geometry extraction & sweep-array export
    (`/api/upload_gds`, `/api/export_gds`, `/api/export_sweep_gds`, `/api/download_file`)
  - Automated waveguide single-mode width sweeps & MRR parameter sweeps
    (`/api/sweep_width`, `/api/sweep_mrr`)
  - 2D full-vector Maxwell eigenmode solver (`/api/solve_mode`)
  - 7-topology MRR synthesis + critical coupling + EO/TO tuning (`/api/design_mrr`)
  - Experimental lab spectrum CMT fitting (`/api/demo_spectrum`, `/api/fit_spectrum`)
  - 18-material dispersion library & GPU/AMX/CPU benchmark (`/api/materials`, `/api/hardware`)
"""
from __future__ import annotations

import base64
from dataclasses import fields
import math
import os
from pathlib import Path
import re
import time

import anyio
import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from .active_tuning import (
    TUNING_MECHANISM_CATALOG,
    export_lumerical_interconnect_bundle,
    run_active_tuning_analysis,
)
from .copilot import (
    create_initial_session,
    get_welcome_chips,
    inject_uploaded_gds_into_session,
    probe_ai_backends,
    process_chat_turn,
)
from .eigenmode_solver import (
    WaveguideCrossSectionSpec,
    solve_modes_fde_tidy3d,
    solve_modes_fem,
)
from .fab_tolerance import (
    RESIST_TONE_CATALOG,
    export_fab_bias_array_gds,
    run_fabrication_error_analysis,
    run_foundry_process_corners,
)
from .foundry_pdk import (
    FOUNDRY_PDK_CATALOG,
    build_pn_heater_ring_modulator_gds,
    export_pdk_csv_tables,
    extract_3d_electrical_lvs,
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
    export_mrr_gds_with_pdk,
    export_sweep_array_gds,
    write_klayout_layer_props,
)
from .hardware_accel import detect_hardware_profile, run_compute_benchmark
from .io_couplers import (
    FIBER_LASER_CATALOG,
    design_butt_edge_coupler,
    design_grating_coupler,
    export_io_coupler_gds,
    export_io_coupler_interconnect,
)
from .materials import (
    MATERIAL_CATALOG,
    T_REF_K,
    WAVEBAND_PRESETS,
    evaluate_material_dispersion_table,
    get_material_fn,
)
from .mrr_cmt_fit_predict import (
    cmt_all_pass_complex_amplitude,
    cmt_fano_background_power,
    cmt_split_doublet_power,
    fit_multi_resonance_spectrum,
    fit_single_resonance_cmt,
    tmm_broadband_mrr_spectrum,
)
from .mrr_topologies import (
    MRRDesignConfig,
    TOPOLOGY_CATALOG,
    analyze_high_q_fdtd_convergence,
    export_coupler_cutout_gds,
    export_mrr_gds,
    get_default_output_root,
    simulate_mrr_topology,
)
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
from .nanoantenna_tcmt import (
    NanoantennaTCMTConfig,
    fit_nanoantenna_tcmt_spectrum,
    simulate_nanoantenna_tcmt,
)
from .twod_materials_mrr import (
    TwoDMaterialMRRConfig,
    simulate_2d_material_mrr,
)
from .ep_microring import (
    MRRExceptionalPointConfig,
    simulate_mrr_exceptional_point,
)
from .optical_phased_array import OPALiDARConfig, simulate_optical_phased_array
from .slab_diffractive_pic import SlabDiffractiveConfig, simulate_slab_diffractive_pic
from .eam_and_soa import EAMConfig, OpticalAmplifierConfig, simulate_eam_modulator, simulate_optical_amplifier
from .waveguide_nonlinear_gnlse import GNLSEConfig, PPLNQPMConfig, simulate_gnlse_supercontinuum, simulate_ppln_qpm
from .routing_and_crossings import AdiabaticTaperConfig, PICAutoRouterConfig, WaveguideCrossingConfig, route_pic_waveguides, simulate_adiabatic_taper, simulate_waveguide_crossing
from .isolator_and_mems import OpticalIsolatorConfig, PhotonicMEMSConfig, simulate_optical_isolator, simulate_photonic_mems_switch
from .eom_rf_link_eye import EOMRFLinkConfig, simulate_eom_eye_ber_link, simulate_eom_rf_packaging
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
from .slot_plasmonic_rcwa import SlotPlasmonicRCWAConfig, simulate_slot_plasmonic_rcwa
from .coherent_td_dml_suite import CoherentTDDMLConfig, simulate_coherent_td_dml_suite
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
from .mzi_interferometer import (
    MZI_SPLITTER_CATALOG,
    MZIDesignConfig,
    export_mzi_gds,
    export_mzi_interconnect_bundle,
    simulate_mzi,
)
from .eom_electrode import (
    ELECTRODE_METAL_CATALOG,
    EO_WAFER_CUT_CATALOG,
    EOM_ELECTRODE_CATALOG,
    RF_SUBSTRATE_CATALOG,
    EOMElectrodeConfig,
    analyze_eo_wafer_orientation,
    design_eom_electrode,
    export_eom_electrode_gds,
    export_eom_rf_interconnect_bundle,
)
from .multiphysics_tcad import (
    PN_JUNCTION_CATALOG,
    THERMAL_STRUCTURE_CATALOG,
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
from .ui_frontend import HTML_APP_PAGE
from .wdm_link import (
    WDM_SCENARIO_CATALOG,
    WDMLinkConfig,
    simulate_wdm_microring_link,
)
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

DEFAULT_OUT_ROOT = get_default_output_root()
GDS_EXPORT_DIR = DEFAULT_OUT_ROOT / "gds_exports"
GDS_UPLOAD_DIR = DEFAULT_OUT_ROOT / "gds_uploads"


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)
    return cleaned or "layout.gds"


async def homepage(_request: Request) -> HTMLResponse:
    return HTMLResponse(HTML_APP_PAGE)


async def api_hardware(_request: Request) -> JSONResponse:
    prof = detect_hardware_profile()
    return JSONResponse(prof.to_dict())


async def api_benchmark(_request: Request) -> JSONResponse:
    res = await anyio.to_thread.run_sync(run_compute_benchmark, 100_000)
    return JSONResponse(res)


async def api_materials(_request: Request) -> JSONResponse:
    items = []
    for key, meta in MATERIAL_CATALOG.items():
        ref_wl_m = float(meta["default_band_nm"]) * 1e-9
        props = meta["fn"](ref_wl_m, T_REF_K).to_dict()
        items.append({
            "key": key,
            "name": meta["name"],
            "category": meta["category"],
            "default_band_nm": meta["default_band_nm"],
            "typical_loss_db_cm": meta["typical_loss_db_cm"],
            "ref_props": props,
        })
    return JSONResponse({"materials": items, "topologies": TOPOLOGY_CATALOG, "wavebands": WAVEBAND_PRESETS})


async def api_material_dispersion(request: Request) -> JSONResponse:
    key = request.query_params.get("key", "4H-SiC")
    wmin = float(request.query_params.get("wmin", "380"))
    wmax = float(request.query_params.get("wmax", "10000"))
    try:
        table = evaluate_material_dispersion_table(key, wavelength_min_nm=wmin, wavelength_max_nm=wmax)
        return JSONResponse(table)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_chat_init(request: Request) -> JSONResponse:
    lang = request.query_params.get("lang", "en")
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get("lang"):
            lang = str(body["lang"])
    except Exception:
        pass
    sess = create_initial_session(lang=lang)
    return JSONResponse({
        "session": sess,
        "assistant_message": sess["history"][-1]["content"],
        "chips": get_welcome_chips(lang=lang),
    })


async def api_ai_backends(_request: Request) -> JSONResponse:
    res = await anyio.to_thread.run_sync(probe_ai_backends)
    return JSONResponse(res)


def _chat_turn_sync(payload: dict) -> dict:
    session = payload.get("session")
    message = str(payload.get("message", "")).strip()
    use_ollama = bool(payload.get("use_ollama", False))
    ai_mode = str(payload.get("ai_mode") or ("ollama" if use_ollama else "offline"))
    ai_api_key = str(payload.get("ai_api_key") or "").strip() or None
    lang = payload.get("lang")
    res = process_chat_turn(
        session,
        message,
        gds_export_dir=GDS_EXPORT_DIR,
        use_ollama=use_ollama,
        ai_mode=ai_mode,
        ai_api_key=ai_api_key,
        lang=str(lang) if lang else None,
    )
    if "gds_export" in res:
        gp = Path(res["gds_export"]["gds_path"])
        lp = Path(res["gds_export"]["lyp_path"])
        res["gds_export"]["gds_download_url"] = f"/api/download_file?name={gp.name}"
        res["gds_export"]["lyp_download_url"] = f"/api/download_file?name={lp.name}"
    if "foundry_pdk_result" in res and isinstance(res["foundry_pdk_result"], dict):
        fp = res["foundry_pdk_result"]
        if fp.get("gds_path") and Path(fp["gds_path"]).is_file():
            gp2 = Path(fp["gds_path"])
            fp["gds_download_url"] = f"/api/download_file?name={gp2.name}"
            if "gds_view" not in fp:
                fp["gds_view"] = analyze_uploaded_gds(gp2)
        if fp.get("lyp_path"):
            fp["lyp_download_url"] = f"/api/download_file?name={Path(fp['lyp_path']).name}"
        drc_d = fp.get("drc") if isinstance(fp.get("drc"), dict) else {}
        if drc_d.get("lyrdb_path"):
            fp["lyrdb_download_url"] = f"/api/download_file?name={Path(drc_d['lyrdb_path']).name}"
    if "prism_result" in res and isinstance(res["prism_result"], dict):
        pr = res["prism_result"]
        if pr.get("journal_jsonl_path"):
            pr["journal_download_url"] = f"/api/download_file?name={Path(pr['journal_jsonl_path']).name}"
    if "wdm_result" in res and isinstance(res["wdm_result"], dict):
        wr = res["wdm_result"]
        if wr.get("eye_csv_path"):
            wr["eye_csv_download_url"] = f"/api/download_file?name={Path(wr['eye_csv_path']).name}"
    if "interconnect_export" in res and res["interconnect_export"].get("zip_path"):
        zp = Path(res["interconnect_export"]["zip_path"])
        res["interconnect_export"]["zip_download_url"] = f"/api/download_file?name={zp.name}"
    return res


async def api_chat(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_chat_turn_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _upload_gds_sync(payload: dict) -> dict:
    fname = _safe_filename(str(payload.get("filename", "uploaded.gds")))
    b64 = str(payload.get("content_b64", ""))
    if "," in b64 and b64.lstrip().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    raw_bytes = base64.b64decode(b64)
    GDS_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = GDS_UPLOAD_DIR / fname
    saved_path.write_bytes(raw_bytes)

    core_layer = payload.get("core_layer")
    lyr_tuple = (int(core_layer[0]), int(core_layer[1])) if core_layer else None
    cell_name = payload.get("cell_name") or None

    gds_info = analyze_uploaded_gds(saved_path, core_layer=lyr_tuple, cell_name=cell_name)
    lang = str(payload.get("lang") or "en")
    session = payload.get("session") or create_initial_session(lang=lang)
    chat_sync = inject_uploaded_gds_into_session(session, gds_info, lang=lang)
    return {
        "gds_info": gds_info,
        "session": chat_sync["session"],
        "assistant_message": chat_sync["assistant_message"],
        "chips": chat_sync["chips"],
    }


async def api_upload_gds(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_upload_gds_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _solve_mode_sync(payload: dict) -> dict:
    t0 = time.perf_counter()
    core_mat = str(payload.get("core_material", "4H-SiC"))
    custom_n_raw = payload.get("custom_n")
    custom_n = float(custom_n_raw) if custom_n_raw not in (None, "") else None
    custom_k = float(payload.get("custom_k", 0.0) or 0.0)
    custom_clad_raw = payload.get("custom_clad_n")
    custom_clad_n = float(custom_clad_raw) if custom_clad_raw not in (None, "") else None
    custom_top_raw = payload.get("custom_top_clad_n")
    custom_top_n = float(custom_top_raw) if custom_top_raw not in (None, "") else None
    core_fn = get_material_fn(
        core_mat,
        sc_fraction=float(payload.get("sc_fraction", 0.20)) if core_mat.startswith("ScAlN") else None,
        custom_n=custom_n,
        custom_k=custom_k,
    )
    clad_fn = get_material_fn(
        "Custom" if custom_clad_n is not None else str(payload.get("clad_material", "SiO2")),
        custom_n=custom_clad_n,
    )
    top_fn = get_material_fn(
        "Custom" if custom_top_n is not None else str(payload.get("top_clad_material", "SiO2")),
        custom_n=custom_top_n,
    )

    wl_nm = float(payload.get("wavelength_nm", 1550.0))
    wl_m = wl_nm * 1e-9
    wl_um = wl_nm * 1e-3
    wl_scale = float(np.clip(wl_nm / 1550.0, 0.35, 4.50))
    w_bot = float(payload.get("w_bottom_um", 1.2))
    box_pad = max(1.8, 1.35 * wl_um)

    spec = WaveguideCrossSectionSpec(
        w_bottom_um=w_bot,
        h_film_um=float(payload.get("h_film_um", 0.4)),
        h_slab_um=float(payload.get("h_slab_um", 0.0)),
        sidewall_deg=float(payload.get("sidewall_deg", 85.0)),
        core_material_fn=core_fn,
        clad_material_fn=clad_fn,
        top_clad_material_fn=top_fn,
        domain_width_um=max(3.6 * wl_scale, w_bot + 2.4 * wl_um),
        h_box_um=box_pad,
        h_top_clad_um=box_pad,
    )

    r_um = float(payload.get("bend_radius_um", 0.0))
    bend_m = math.inf if r_um <= 0.0 else (r_um * 1e-6)
    n_modes = int(payload.get("num_modes", 4))
    raw_res = float(payload.get("core_mesh_res_um", 0.040))
    res_um = round(float(np.clip(raw_res * wl_scale, 0.016, 0.160)), 4)
    grid_step = round(float(np.clip(0.040 * wl_scale, 0.018, 0.120)), 4)
    backend = str(payload.get("solver_backend", "fem"))

    if backend == "fde":
        modes = solve_modes_fde_tidy3d(
            spec, wl_m, bend_radius_m=bend_m, num_modes=n_modes, core_dl_um=max(res_um * 0.65, 0.012)
        )
    else:
        modes = solve_modes_fem(
            spec,
            wl_m,
            bend_radius_m=bend_m,
            num_modes=n_modes,
            core_mesh_res_um=res_um,
            clad_mesh_res_um=max(res_um * 5.0, 0.15 * wl_scale),
            eval_grid_step_um=grid_step,
            mesh_backend="bsd_conformal",
        )

    outlines = []
    for name, poly in spec.build_polygons_um().items():
        if name in ("core", "slab", "upper_core", "cap"):
            coords = list(poly.exterior.coords)
            outlines.append([[round(float(x), 4), round(float(y), 4)] for x, y in coords])

    serialized_modes = []
    for m in modes:
        sy = max(1, len(m.y_m) // 110)
        sx = max(1, len(m.x_m) // 130)
        ex_sub = np.abs(m.Ex[::sy, ::sx])
        ey_sub = np.abs(m.Ey[::sy, ::sx])
        ez_sub = np.abs(m.Ez[::sy, ::sx])
        e_tot = np.sqrt(ex_sub ** 2 + ey_sub ** 2 + ez_sub ** 2)
        serialized_modes.append({
            "mode_index": m.mode_index,
            "solver_backend": m.solver_backend,
            "n_eff_real": float(np.real(m.n_eff)),
            "n_eff_imag": float(np.imag(m.n_eff)),
            "te_fraction": round(m.te_fraction, 4),
            "a_eff_um2": round(m.a_eff_um2, 4),
            "core_confinement": round(m.core_confinement, 4),
            "m_azimuthal": round(m.m_azimuthal, 3) if math.isfinite(m.m_azimuthal) else None,
            "x_um": np.round(m.x_m[::sx] * 1e6, 4).tolist(),
            "y_um": np.round(m.y_m[::sy] * 1e6, 4).tolist(),
            "E_abs": np.round(e_tot, 2).tolist(),
            "Ex_abs": np.round(ex_sub, 2).tolist(),
            "Ey_abs": np.round(ey_sub, 2).tolist(),
            "Ez_abs": np.round(ez_sub, 2).tolist(),
        })

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "polygon_outlines_um": outlines,
        "modes": serialized_modes,
    }


async def api_solve_mode(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_solve_mode_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _sweep_width_sync(payload: dict) -> dict:
    return run_waveguide_width_sweep(
        core_material=str(payload.get("core_material", "Si3N4")),
        clad_material=str(payload.get("clad_material", "SiO2")),
        top_clad_material=str(payload.get("top_clad_material", "SiO2")),
        h_film_um=float(payload.get("h_film_um", 0.40)),
        h_slab_um=float(payload.get("h_slab_um", 0.0)),
        sidewall_deg=float(payload.get("sidewall_deg", 85.0)),
        wavelength_nm=float(payload.get("wavelength_nm", 1550.0)),
        w_min_um=float(payload.get("w_min_um", 0.50)),
        w_max_um=float(payload.get("w_max_um", 2.00)),
        num_points=int(payload.get("num_points", 8)),
        polarization=str(payload.get("polarization", "TE0")),
        custom_n=float(payload["custom_n"]) if payload.get("custom_n") not in (None, "") else None,
        custom_k=float(payload.get("custom_k", 0.0) or 0.0),
        custom_clad_n=float(payload["custom_clad_n"]) if payload.get("custom_clad_n") not in (None, "") else None,
        custom_top_clad_n=float(payload["custom_top_clad_n"]) if payload.get("custom_top_clad_n") not in (None, "") else None,
    )


async def api_sweep_width(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_sweep_width_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _dict_to_mrr_config(payload: dict) -> MRRDesignConfig:
    valid_keys = {f.name for f in fields(MRRDesignConfig)}
    filtered = {k: v for k, v in payload.items() if k in valid_keys}
    return MRRDesignConfig(**filtered)


async def api_design_mrr(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        cfg = _dict_to_mrr_config(payload)
        res = await anyio.to_thread.run_sync(simulate_mrr_topology, cfg)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _sweep_mrr_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload.get("config", payload))
    param_name = str(payload.get("param_name", "gap_thru_um"))
    if "values" in payload and payload["values"]:
        vals = [float(v) for v in payload["values"]]
    else:
        vmin = float(payload.get("v_min", 0.15))
        vmax = float(payload.get("v_max", 0.35))
        npts = int(payload.get("num_points", 7))
        vals = np.linspace(vmin, vmax, max(3, npts)).tolist()
    return run_mrr_parameter_sweep(cfg, param_name, vals)


async def api_sweep_mrr(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_sweep_mrr_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_single_gds_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload)
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"MicroRing_{cfg.topology}_{cfg.core_material}_R{int(cfg.ring_radius_um)}um.gds"
    out_path = GDS_EXPORT_DIR / fname
    saved = export_mrr_gds(cfg, out_path)
    lyp_saved = write_klayout_layer_props(out_path.with_suffix(".lyp"))
    gds_view = analyze_uploaded_gds(saved)
    return {
        "saved_path": saved,
        "lyp_path": lyp_saved,
        "gds_download_url": f"/api/download_file?name={Path(saved).name}",
        "lyp_download_url": f"/api/download_file?name={Path(lyp_saved).name}",
        "gds_view": gds_view,
    }


async def api_export_gds(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_single_gds_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_sweep_gds_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload.get("config", payload))
    param_name = str(payload.get("param_name", TOPOLOGY_CATALOG[cfg.topology]["coupler_param"]))
    if "values" in payload and payload["values"]:
        vals = [float(v) for v in payload["values"]]
    else:
        vmin = float(payload.get("v_min", 0.16))
        vmax = float(payload.get("v_max", 0.32))
        npts = int(payload.get("num_devices", 5))
        vals = [round(float(x), 4) for x in np.linspace(vmin, vmax, max(2, npts))]
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"MicroRing_SweepArray_{cfg.core_material}_{param_name}_{len(vals)}x.gds"
    out_path = GDS_EXPORT_DIR / fname
    saved = export_sweep_array_gds(cfg, param_name, vals, out_path)
    lyp_saved = str(Path(saved).with_suffix(".lyp"))
    gds_view = analyze_uploaded_gds(saved)
    return {
        "saved_path": saved,
        "lyp_path": lyp_saved,
        "values": vals,
        "param_name": param_name,
        "gds_download_url": f"/api/download_file?name={Path(saved).name}",
        "lyp_download_url": f"/api/download_file?name={Path(lyp_saved).name}",
        "gds_view": gds_view,
    }


async def api_export_sweep_gds(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_sweep_gds_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _fab_tolerance_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload.get("config", payload))
    return run_fabrication_error_analysis(
        cfg,
        resist_tone=str(payload.get("resist_tone", "positive_pr")),
        max_dose_error_pct=float(payload.get("max_dose_error_pct", 15.0)),
        dose_slope_nm_per_pct=float(payload["dose_slope_nm_per_pct"]) if payload.get("dose_slope_nm_per_pct") not in (None, "") else None,
        max_cd_bias_nm=float(payload.get("max_cd_bias_nm", 30.0)),
        proximity_gap_factor=float(payload["proximity_gap_factor"]) if payload.get("proximity_gap_factor") not in (None, "") else None,
        delta_h_film_nm=float(payload.get("delta_h_film_nm", 0.0)),
        delta_sidewall_deg=float(payload.get("delta_sidewall_deg", 0.0)),
        num_points=int(payload.get("num_points", 7)),
    )


async def api_fab_tolerance(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_fab_tolerance_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_fab_gds_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload.get("config", payload))
    prox = float(payload.get("proximity_gap_factor") or 1.0)
    biases = payload.get("cd_prebias_list_nm")
    bias_list = [float(b) for b in biases] if biases else [-20.0, -10.0, 0.0, 10.0, 20.0]
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"MicroRing_OPC_DoseBracket_{cfg.core_material}_{cfg.topology}.gds"
    out_path = GDS_EXPORT_DIR / fname
    info = export_fab_bias_array_gds(
        cfg,
        out_path,
        cd_prebias_list_nm=bias_list,
        proximity_gap_factor=prox,
    )
    saved = info["gds_path"]
    lyp_saved = info["lyp_path"]
    gds_view = analyze_uploaded_gds(saved)
    return {
        "saved_path": saved,
        "lyp_path": lyp_saved,
        "cells": info["cells"],
        "gds_download_url": f"/api/download_file?name={Path(saved).name}",
        "lyp_download_url": f"/api/download_file?name={Path(lyp_saved).name}",
        "gds_view": gds_view,
    }


async def api_export_fab_gds(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_fab_gds_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _parse_bias_payload(raw_b) -> list[float] | None:
    if isinstance(raw_b, str) and raw_b.strip():
        return [float(x.strip()) for x in raw_b.split(",") if x.strip()]
    if isinstance(raw_b, (list, tuple)) and len(raw_b) > 0:
        return [float(x) for x in raw_b]
    return None


def _active_tuning_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload.get("config", payload))
    return run_active_tuning_analysis(
        cfg,
        mechanism=str(payload.get("mechanism", "auto")),
        drive_type=str(payload.get("drive_type", "auto")),
        bias_values=_parse_bias_payload(payload.get("bias_values")),
        active_fraction=float(payload.get("active_fraction", 0.78)),
        heater_material=str(payload.get("heater_material", "TiN")),
        heater_width_um=float(payload.get("heater_width_um", 1.60)),
        heater_thickness_um=float(payload.get("heater_thickness_um", 0.12)),
        heater_gap_um=float(payload.get("heater_gap_um", 0.90)),
        heater_offset_um=float(payload.get("heater_offset_um", 0.0)),
        heater_resistance_ohm=float(payload["heater_resistance_ohm"]) if payload.get("heater_resistance_ohm") not in (None, "") else None,
        box_thickness_um=float(payload.get("box_thickness_um", 2.00)),
        top_clad_thickness_um=float(payload.get("top_clad_thickness_um", 1.80)),
        electrode_config=str(payload.get("electrode_config", "auto")),
        electrode_gap_um=float(payload["electrode_gap_um"]) if payload.get("electrode_gap_um") not in (None, "") else None,
        electrode_width_um=float(payload.get("electrode_width_um", 4.00)),
        na_p_cm3=float(payload.get("na_p_cm3", 5.0e17)),
        nd_n_cm3=float(payload.get("nd_n_cm3", 5.0e17)),
        pn_offset_nm=float(payload.get("pn_offset_nm", 25.0)),
        heavy_contact_offset_um=float(payload.get("heavy_contact_offset_um", 0.85)),
        carrier_lifetime_ns=float(payload.get("carrier_lifetime_ns", 1.0)),
    )


async def api_active_tuning(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_active_tuning_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_interconnect_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload.get("config", payload))
    tune = payload.get("tuning_result")
    if not isinstance(tune, dict) or "states" not in tune:
        tune = _active_tuning_sync(payload)
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    safe_mat = str(cfg.core_material).replace("-", "")
    mech = str(tune["efficiency"]["mechanism"])
    sub_dir = GDS_EXPORT_DIR / f"interconnect_{safe_mat}_{mech}"
    ic = export_lumerical_interconnect_bundle(cfg, tune, sub_dir, make_zip=True)
    zp = Path(ic["zip_path"]) if ic.get("zip_path") else None
    ic["zip_download_url"] = f"/api/download_file?name={zp.name}" if zp else None
    ic["mechanisms"] = TUNING_MECHANISM_CATALOG
    return ic


async def api_export_interconnect(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_interconnect_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _io_coupler_sync(payload: dict) -> dict:
    ctype = str(payload.get("coupler_type", "grating_coupler")).lower()
    mat = str(payload.get("core_material", "Si"))
    wl = float(payload.get("wavelength_nm", 1550.0))
    pol = str(payload.get("polarization", "TE0"))
    h_um = float(payload.get("film_height_um", 0.22))
    wb = float(payload.get("w_bus_um", 0.48))
    box_um = float(payload.get("box_thickness_um", 2.0))
    fib = str(payload.get("fiber_preset", "Lensed_2p5um" if "butt" in ctype else "SMF28_1550"))

    if "butt" in ctype or "edge" in ctype:
        wt_raw = payload.get("w_tip_um")
        wt_val = float(wt_raw) if wt_raw not in (None, "", "auto", 0, "0") else None
        res = design_butt_edge_coupler(
            core_material=mat,
            clad_material=str(payload.get("clad_material", "SiO2")),
            top_clad_material=str(payload.get("top_clad_material", "SiO2")),
            wavelength_nm=wl,
            polarization=pol,
            film_height_um=h_um,
            slab_height_um=float(payload.get("slab_height_um", 0.0)),
            sidewall_deg=float(payload.get("sidewall_deg", 88.0)),
            w_bus_um=wb,
            w_tip_um=wt_val,
            taper_length_um=float(payload.get("taper_length_um", 180.0)),
            taper_profile=str(payload.get("taper_profile", "adiabatic")),
            fiber_preset=fib,
            mfd_x_um=float(payload["mfd_x_um"]) if payload.get("mfd_x_um") not in (None, "") else None,
            mfd_y_um=float(payload["mfd_y_um"]) if payload.get("mfd_y_um") not in (None, "") else None,
            ar_coating=bool(payload.get("ar_coating", True)),
            box_thickness_um=box_um,
            min_feature_nm=float(payload.get("min_feature_nm", 100.0)),
        )
    else:
        etch_raw = payload.get("etch_depth_um")
        etch_val = float(etch_raw) if etch_raw not in (None, "", "auto", 0, "0") else None
        pitch_raw = payload.get("pitch_um")
        pitch_val = float(pitch_raw) if pitch_raw not in (None, "", "auto", 0, "0") else None
        res = design_grating_coupler(
            core_material=mat,
            clad_material=str(payload.get("clad_material", "SiO2")),
            top_clad_material=str(payload.get("top_clad_material", "SiO2")),
            wavelength_nm=wl,
            polarization=pol,
            film_height_um=h_um,
            etch_depth_um=etch_val,
            fiber_angle_deg=float(payload.get("fiber_angle_deg", 10.0)),
            apodized=bool(payload.get("apodized", True)),
            focusing=bool(payload.get("focusing", True)),
            pitch_um=pitch_val,
            fill_factor=float(payload.get("fill_factor", 0.50)),
            num_periods=int(payload.get("num_periods", 26)),
            grating_width_um=float(payload.get("grating_width_um", 12.0)),
            w_bus_um=wb,
            box_thickness_um=box_um,
            top_clad_thickness_um=float(payload.get("top_clad_thickness_um", 1.5)),
            fiber_preset=fib,
            min_feature_nm=float(payload.get("min_feature_nm", 80.0)),
        )
    res["fiber_catalog"] = FIBER_LASER_CATALOG
    return res


async def api_io_coupler(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_io_coupler_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_io_gds_sync(payload: dict) -> dict:
    coupler = payload.get("coupler_result")
    if not isinstance(coupler, dict) or "coupler_type" not in coupler:
        coupler = _io_coupler_sync(payload)
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    loopback = bool(payload.get("include_ring_loopback", False))
    ring_cfg = _dict_to_mrr_config(payload["ring_config"]) if isinstance(payload.get("ring_config"), dict) else None
    safe_mat = str(coupler["core_material"]).replace("-", "")
    loop_tag = "_RingTestLoop" if loopback else ""
    out_file = GDS_EXPORT_DIR / f"MicroRing_{coupler['coupler_type']}_{safe_mat}{loop_tag}.gds"
    info = export_io_coupler_gds(
        coupler,
        out_file,
        include_ring_loopback=loopback,
        ring_config=ring_cfg,
        fa_pitch_um=float(payload.get("fa_pitch_um", 127.0)),
    )
    saved = Path(info["gds_path"])
    lyp_saved = Path(info["lyp_path"])
    info["saved_path"] = str(saved)
    info["gds_download_url"] = f"/api/download_file?name={saved.name}"
    info["lyp_download_url"] = f"/api/download_file?name={lyp_saved.name}"
    info["gds_view"] = analyze_uploaded_gds(str(saved))
    return info


async def api_export_io_gds(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_io_gds_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_io_interconnect_sync(payload: dict) -> dict:
    coupler = payload.get("coupler_result")
    if not isinstance(coupler, dict) or "coupler_type" not in coupler:
        coupler = _io_coupler_sync(payload)
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    safe_mat = str(coupler["core_material"]).replace("-", "")
    sub_dir = GDS_EXPORT_DIR / f"io_interconnect_{coupler['coupler_type']}_{safe_mat}"
    ic = export_io_coupler_interconnect(coupler, sub_dir)
    # Copy zip to GDS_EXPORT_DIR root if not already there
    zp = Path(ic["zip_path"])
    ic["zip_download_url"] = f"/api/download_file?name={zp.name}"
    return ic


async def api_export_io_interconnect(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_io_interconnect_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _high_q_fdtd_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload.get("config", payload))
    sim_times = _parse_bias_payload(payload.get("sim_times_ps"))
    hq = analyze_high_q_fdtd_convergence(cfg, sim_times_ps=sim_times)
    if payload.get("export_cutout"):
        GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        cut = export_coupler_cutout_gds(cfg, GDS_EXPORT_DIR)
        hq["cutout"] = {
            "saved_path": cut["gds_path"],
            "gds_download_url": f"/api/download_file?name={Path(cut['gds_path']).name}",
            "lsf_download_url": f"/api/download_file?name={Path(cut['lsf_path']).name}",
            "gds_view": analyze_uploaded_gds(str(cut["gds_path"])),
            **cut,
        }
    return hq


async def api_high_q_fdtd(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_high_q_fdtd_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _dict_to_mzi_config(payload: dict) -> MZIDesignConfig:
    valid_keys = {f.name for f in fields(MZIDesignConfig)}
    filtered = {}
    for k, v in payload.items():
        if k not in valid_keys:
            continue
        if v in ("", "auto"):
            continue
        filtered[k] = v
    return MZIDesignConfig(**filtered)


def _design_mzi_sync(payload: dict) -> dict:
    cfg = _dict_to_mzi_config(payload.get("config", payload))
    biases = _parse_bias_payload(payload.get("bias_values"))
    egap_raw = payload.get("electrode_gap_um")
    egap = float(egap_raw) if egap_raw not in (None, "", "auto", 0, "0") else None
    res = simulate_mzi(
        cfg,
        include_active_tuning=bool(payload.get("include_active_tuning", True)),
        mechanism=str(payload.get("mechanism", "auto")),
        drive_type=str(payload.get("drive_type", "auto")),
        drive_scheme=str(payload.get("drive_scheme", "auto")),
        bias_values=biases,
        heater_material=str(payload.get("heater_material", "TiN")),
        heater_width_um=float(payload.get("heater_width_um", 1.60)),
        heater_gap_um=float(payload.get("heater_gap_um", 0.90)),
        box_thickness_um=float(payload.get("box_thickness_um", 2.00)),
        electrode_gap_um=egap,
        na_p_cm3=float(payload.get("na_p_cm3", 5.0e17)),
        nd_n_cm3=float(payload.get("nd_n_cm3", 5.0e17)),
        pn_offset_nm=float(payload.get("pn_offset_nm", 25.0)),
    )
    res["splitter_catalog"] = MZI_SPLITTER_CATALOG
    return res


async def api_design_mzi(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_design_mzi_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_mzi_gds_sync(payload: dict) -> dict:
    mzi_res = payload.get("mzi_result")
    if not isinstance(mzi_res, dict) or "splitter" not in mzi_res:
        mzi_res = _design_mzi_sync(payload)
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    sp_type = mzi_res["splitter"]["splitter_type"]
    safe_mat = str(mzi_res["config"]["core_material"]).replace("-", "")
    out_file = GDS_EXPORT_DIR / f"MicroRing_MZI_{sp_type}_{safe_mat}.gds"
    info = export_mzi_gds(mzi_res, out_file)
    saved = Path(info["gds_path"])
    lyp_saved = Path(info["lyp_path"])
    info["saved_path"] = str(saved)
    info["gds_download_url"] = f"/api/download_file?name={saved.name}"
    info["lyp_download_url"] = f"/api/download_file?name={lyp_saved.name}"
    info["gds_view"] = analyze_uploaded_gds(str(saved))
    return info


async def api_export_mzi_gds(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_mzi_gds_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_mzi_interconnect_sync(payload: dict) -> dict:
    mzi_res = payload.get("mzi_result")
    if not isinstance(mzi_res, dict) or "splitter" not in mzi_res:
        mzi_res = _design_mzi_sync(payload)
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    sp_type = mzi_res["splitter"]["splitter_type"]
    safe_mat = str(mzi_res["config"]["core_material"]).replace("-", "")
    sub_dir = GDS_EXPORT_DIR / f"mzi_ic_{sp_type}_{safe_mat}"
    ic = export_mzi_interconnect_bundle(mzi_res, sub_dir)
    zp = Path(ic["zip_path"])
    ic["zip_download_url"] = f"/api/download_file?name={zp.name}"
    return ic


async def api_export_mzi_interconnect(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_mzi_interconnect_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _filter_dataclass_kwargs(dc_cls, payload: dict) -> dict:
    valid_keys = {f.name for f in fields(dc_cls)}
    out = {}
    for k, v in payload.items():
        if k not in valid_keys or v in ("", None):
            continue
        if v == "auto" and k not in ("electrode_topology", "wafer_cut"):
            continue
        out[k] = v
    return out


def _eom_multiphysics_sync(payload: dict) -> dict:
    mode = str(payload.get("mode") or "rf_electrode").lower().strip()
    if mode in ("wafer_orientation", "orientation", "wafer_cut"):
        q_raw = payload.get("query_azimuth_deg", payload.get("waveguide_azimuth_deg"))
        q_deg = None if q_raw in (None, "", "auto") else float(q_raw)
        ovl_raw = payload.get("eo_overlap_factor")
        ovl_val = None if ovl_raw in (None, "", "auto") else float(ovl_raw)

        def _opt_flt(key: str) -> float | None:
            v = payload.get(key)
            return None if v in (None, "", "auto") else float(v)

        res = analyze_eo_wafer_orientation(
            core_material=str(payload.get("core_material") or "LN_Xcut"),
            wafer_cut=str(payload.get("wafer_cut") or "auto"),
            polarization=str(payload.get("polarization") or "TE0"),
            electrode_field_axis=str(payload.get("electrode_field_axis") or "auto"),
            wavelength_nm=float(payload.get("wavelength_nm") or 1550.0),
            electrode_gap_um=float(payload.get("electrode_gap_um") or 5.0),
            eo_overlap_factor=ovl_val,
            push_pull=bool(payload.get("push_pull", True)),
            query_azimuth_deg=q_deg,
            film_height_um=_opt_flt("film_height_um"),
            slab_height_um=_opt_flt("slab_height_um"),
            waveguide_width_um=_opt_flt("waveguide_width_um"),
            sidewall_deg=float(payload.get("sidewall_deg") or 80.0),
            clad_material=str(payload.get("clad_material") or "SiO2"),
            top_clad_material=str(payload.get("top_clad_material") or "SiO2"),
            box_thickness_um=float(payload.get("box_thickness_um") or 2.0),
            metal_thickness_um=float(payload.get("metal_thickness_um") or 1.0),
            custom_r33_pm_v=_opt_flt("custom_r33_pm_v"),
            custom_r13_pm_v=_opt_flt("custom_r13_pm_v"),
            custom_r51_pm_v=_opt_flt("custom_r51_pm_v"),
            custom_r22_pm_v=_opt_flt("custom_r22_pm_v"),
            custom_no=_opt_flt("custom_no"),
            custom_ne=_opt_flt("custom_ne"),
            custom_eps_rf_perp=_opt_flt("custom_eps_rf_perp"),
            custom_eps_rf_c=_opt_flt("custom_eps_rf_c"),
        )
        res["cuts"] = EO_WAFER_CUT_CATALOG
        return res

    if mode in ("pn_doping", "pn_doping_tcad"):
        kw = _filter_dataclass_kwargs(PNDopingTCADConfig, payload)
        if "bias_voltages_v" in payload:
            bv = _parse_bias_payload(payload.get("bias_voltages_v"))
            if bv:
                kw["bias_voltages_v"] = bv
        res = simulate_pn_doping_tcad(PNDopingTCADConfig(**kw))
        res["catalog"] = PN_JUNCTION_CATALOG
        return res

    if mode in ("cointegrated_pn_heater", "pn_heater_ring", "dual_drive_ring"):
        GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        pdk_k = str(payload.get("pdk_key") or payload.get("pdk") or "gsip_soi220")
        r_um = float(payload.get("ring_radius_um") or 12.0)
        gds_out = GDS_EXPORT_DIR / f"MicroRing_PN_Heater_{pdk_k}_R{int(round(r_um))}um.gds"
        res = simulate_cointegrated_pn_heater_ring(
            ring_radius_um=r_um,
            ring_width_um=float(payload.get("waveguide_width_um") or payload.get("ring_width_um") or 0.45),
            gap_um=float(payload.get("gap_um") or 0.20),
            pn_offset_nm=float(payload.get("pn_offset_nm") or 20.0),
            pdk_key=pdk_k,
            output_gds_path=gds_out,
        )
        return res

    if mode in ("thermal_fem", "thermal"):
        kw = _filter_dataclass_kwargs(ThermalSimConfig, payload)
        res = simulate_thermal_phase_shifter(ThermalSimConfig(**kw))
        res["catalog"] = THERMAL_STRUCTURE_CATALOG
        return res

    kw = _filter_dataclass_kwargs(EOMElectrodeConfig, payload)
    if payload.get("signal_width_um") in (None, "", "auto", 0, "0"):
        kw.pop("signal_width_um", None)
    if payload.get("t_rail_length_um") in (None, "", "auto", 0, "0"):
        kw.pop("t_rail_length_um", None)
    if payload.get("t_rail_cap_width_um") in (None, "", "auto", 0, "0"):
        kw.pop("t_rail_cap_width_um", None)
    if payload.get("waveguide_azimuth_deg") in (None, "", "auto"):
        kw.pop("waveguide_azimuth_deg", None)
    elif "waveguide_azimuth_deg" in kw:
        kw["waveguide_azimuth_deg"] = float(kw["waveguide_azimuth_deg"])
    res = design_eom_electrode(EOMElectrodeConfig(**kw))
    res["mode"] = "rf_electrode"
    res["catalog"] = EOM_ELECTRODE_CATALOG
    res["substrates"] = RF_SUBSTRATE_CATALOG
    res["metals"] = ELECTRODE_METAL_CATALOG
    res["cuts"] = EO_WAFER_CUT_CATALOG
    return res


async def api_eom_multiphysics(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_eom_multiphysics_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _upgrade_wafer_orientation_to_rf(payload: dict, sim_res: dict) -> dict:
    if sim_res.get("mode") != "wafer_orientation":
        return sim_res
    cmat = str(sim_res.get("core_material") or payload.get("core_material") or "LN_Xcut")
    is_si = cmat == "Si"
    kw_rf = _filter_dataclass_kwargs(EOMElectrodeConfig, payload)
    kw_rf.update({
        "core_material": cmat,
        "wafer_cut": str(sim_res.get("wafer_cut") or payload.get("wafer_cut") or "auto"),
        "waveguide_azimuth_deg": float(sim_res["metrics"]["active_azimuth_deg"]),
        "polarization": str(sim_res.get("polarization") or payload.get("polarization") or "TE0"),
        "wavelength_nm": float(payload.get("wavelength_nm") or 1550.0),
        "film_height_um": float(payload.get("film_height_um") or (0.22 if is_si else 0.50)),
        "slab_height_um": float(payload["slab_height_um"]) if payload.get("slab_height_um") not in (None, "") else (0.09 if is_si else 0.20),
        "waveguide_width_um": float(payload.get("waveguide_width_um") or (0.45 if is_si else 1.00)),
        "electrode_gap_um": float(payload.get("electrode_gap_um") or 5.0),
        "run_gap_sweep": False,
    })
    return design_eom_electrode(EOMElectrodeConfig(**kw_rf))


def _export_eom_multiphysics_gds_sync(payload: dict) -> dict:
    mode = str(payload.get("mode") or "rf_electrode").lower().strip()
    sim_res = payload.get("sim_result")
    if not isinstance(sim_res, dict) or "metrics" not in sim_res:
        sim_res = _eom_multiphysics_sync(payload)
    sim_res = _upgrade_wafer_orientation_to_rf(payload, sim_res)

    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if mode in ("pn_doping", "pn_doping_tcad") or sim_res.get("mode") == "pn_doping_tcad":
        jtype = sim_res["config"]["junction_type"]
        info = export_pn_doping_gds(sim_res, GDS_EXPORT_DIR / f"MicroRing_Si_PN_{jtype}.gds")
    elif mode in ("thermal_fem", "thermal") or sim_res.get("mode") == "thermal_fem":
        ts = sim_res["config"]["thermal_structure"]
        smat = str(sim_res["config"]["core_material"]).replace("-", "")
        info = export_thermal_shifter_gds(sim_res, GDS_EXPORT_DIR / f"MicroRing_Thermal_{ts}_{smat}.gds")
    else:
        etop = sim_res["resolved_topology"]
        smat = str(sim_res["config"]["core_material"]).replace("-", "")
        info = export_eom_electrode_gds(sim_res, GDS_EXPORT_DIR / f"MicroRing_EOM_{etop}_{smat}.gds")

    saved = Path(info["gds_path"])
    lyp_saved = Path(info["lyp_path"])
    info["saved_path"] = str(saved)
    info["gds_download_url"] = f"/api/download_file?name={saved.name}"
    info["lyp_download_url"] = f"/api/download_file?name={lyp_saved.name}"
    info["gds_view"] = analyze_uploaded_gds(str(saved))
    return info


async def api_export_eom_multiphysics_gds(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_eom_multiphysics_gds_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _export_eom_multiphysics_bundle_sync(payload: dict) -> dict:
    mode = str(payload.get("mode") or "rf_electrode").lower().strip()
    sim_res = payload.get("sim_result")
    if not isinstance(sim_res, dict) or "metrics" not in sim_res:
        sim_res = _eom_multiphysics_sync(payload)
    sim_res = _upgrade_wafer_orientation_to_rf(payload, sim_res)

    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if mode in ("pn_doping", "pn_doping_tcad", "thermal_fem", "thermal") or sim_res.get("mode") in ("pn_doping_tcad", "thermal_fem"):
        sub = GDS_EXPORT_DIR / f"tcad_{sim_res.get('mode', mode)}"
        bundle = export_tcad_data_bundle(sim_res, sub)
    else:
        etop = sim_res["resolved_topology"]
        smat = str(sim_res["config"]["core_material"]).replace("-", "")
        sub = GDS_EXPORT_DIR / f"eom_rf_{etop}_{smat}"
        bundle = export_eom_rf_interconnect_bundle(sim_res, sub)

    zp = Path(bundle["zip_path"])
    bundle["zip_download_url"] = f"/api/download_file?name={zp.name}"
    return bundle


async def api_export_eom_multiphysics_bundle(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_export_eom_multiphysics_bundle_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_download_file(request: Request) -> Response:
    raw_name = request.query_params.get("name", "")
    safe = _safe_filename(raw_name)
    candidate = (GDS_EXPORT_DIR / safe).resolve()
    if not candidate.is_relative_to(GDS_EXPORT_DIR.resolve()) or not candidate.is_file():
        return JSONResponse({"error": f"File '{safe}' not found in exports."}, status_code=404)
    return Response(
        content=candidate.read_bytes(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{candidate.name}"'},
    )


async def api_demo_spectrum(request: Request) -> JSONResponse:
    kind = request.query_params.get("kind", "split_doublet")
    rng = np.random.default_rng(20261031)
    if kind == "lorentzian":
        wl = np.linspace(1549.94, 1550.06, 450)
        amp = cmt_all_pass_complex_amplitude(wl, 1550.000, kappa_int_ghz=0.42, kappa_ext_ghz=0.35)
        tr = (0.98 - 0.03 * (wl - 1550.0)) * (np.abs(amp) ** 2) + rng.normal(0.0, 0.004, len(wl))
        return JSONResponse({
            "wavelength_nm": np.round(wl, 6).tolist(),
            "transmission": np.round(np.clip(tr, 0.001, 1.2), 6).tolist(),
            "ring_length_um": 251.33,
        })

    if kind == "fano":
        wl = np.linspace(1549.90, 1550.10, 450)
        tr = cmt_fano_background_power(
            wl, 1550.000, kappa_int_ghz=0.65, kappa_ext_ghz=0.55,
            fano_phase_rad=1.05, bg_refl_amp=0.18, baseline_level=0.96
        ) + rng.normal(0.0, 0.004, len(wl))
        return JSONResponse({
            "wavelength_nm": np.round(wl, 6).tolist(),
            "transmission": np.round(np.clip(tr, 0.001, 1.3), 6).tolist(),
            "ring_length_um": 251.33,
        })

    if kind == "multi_fsr":
        wl = np.linspace(1542.0, 1558.0, 3600)
        pred = tmm_broadband_mrr_spectrum(
            wl,
            radius_um=42.0,
            neff_at_ref=2.12,
            ng_at_ref=2.385,
            lambda_ref_nm=1550.0,
            dispersion_d2_per_nm2=1.2e-5,
            alpha_loss_db_per_cm=0.55,
            kappa_power_thru=0.035,
        )
        tr = pred["thru_T"] + rng.normal(0.0, 0.003, len(wl))
        return JSONResponse({
            "wavelength_nm": np.round(wl, 5).tolist(),
            "transmission": np.round(np.clip(tr, 0.001, 1.15), 6).tolist(),
            "ring_length_um": round(2.0 * math.pi * 42.0, 3),
        })

    wl = np.linspace(1550.66, 1550.74, 500)
    tr = cmt_split_doublet_power(
        wl,
        lambda0_nm=1550.700,
        kappa_int_ghz=0.18,
        kappa_ext_ghz=0.15,
        mu_split_ghz=0.26,
        baseline_level=0.97,
        baseline_slope_per_nm=-0.04,
    ) + rng.normal(0.0, 0.0035, len(wl))
    return JSONResponse({
        "wavelength_nm": np.round(wl, 6).tolist(),
        "transmission": np.round(np.clip(tr, 0.001, 1.2), 6).tolist(),
        "ring_length_um": 263.89,
    })


def _fit_spectrum_sync(payload: dict) -> dict:
    wl = np.asarray(payload["wavelength_nm"], dtype=float)
    tr = np.asarray(payload["transmission"], dtype=float)
    model_type = str(payload.get("model_type", "auto"))
    known_regime = payload.get("known_regime") or None
    l_rt = float(payload.get("ring_length_um", 250.0))
    ng_assumed = payload.get("ng_assumed")
    ng_val = float(ng_assumed) if ng_assumed not in (None, "") else 2.10

    if model_type == "multi_fsr":
        multi = fit_multi_resonance_spectrum(wl, tr, ring_length_um=l_rt, known_regime=known_regime)
        return {"mode": "multi_fsr", "result": multi}

    summary, y_fit, _ = fit_single_resonance_cmt(
        wl,
        tr,
        model_type=model_type,
        known_regime=known_regime,
        ng_assumed=ng_val,
        ring_length_um=l_rt,
    )
    # Also return normalized linear trace actually fitted (in case input was dB/dBm)
    tr_norm = 10.0 ** ((tr - float(np.percentile(tr, 95))) / 10.0) if float(np.min(tr)) < -0.25 else tr
    return {
        "mode": "single",
        "summary": summary.to_dict(),
        "y_measured_linear": np.round(tr_norm, 6).tolist(),
        "y_fit": np.round(y_fit, 6).tolist(),
        "residuals": np.round(tr_norm - y_fit, 6).tolist(),
    }


async def api_fit_spectrum(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_fit_spectrum_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _pdk_drc_lvs_sync(payload: dict) -> dict:
    import zipfile

    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(payload.get("mode") or "build_pn_heater_ring").lower().strip()
    pdk_key = str(payload.get("pdk_key") or payload.get("pdk") or "gsip_soi220")

    if mode in ("export_pdk_csv", "export_csv"):
        sub_dir = GDS_EXPORT_DIR / f"pdk_{pdk_key}_csv"
        exp = export_pdk_csv_tables(pdk_key, sub_dir)
        zip_path = GDS_EXPORT_DIR / f"Foundry_PDK_{pdk_key}_NDA_Safe_Tables.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in exp["files"].values():
                p_f = Path(fp)
                zf.write(p_f, arcname=p_f.name)
        exp["zip_download_url"] = f"/api/download_file?name={zip_path.name}"
        exp["pdk_catalog"] = {k: {"name_en": v["name_en"], "name_zh": v["name_zh"]} for k, v in FOUNDRY_PDK_CATALOG.items()}
        return exp

    if mode in ("verify_gds", "drc_lvs"):
        raw_p = payload.get("gds_path")
        target_gds = Path(str(raw_p)) if raw_p else None
        if target_gds is None or not target_gds.is_file():
            # Fall back to latest uploaded or exported GDS if present
            cands = sorted(
                list(GDS_UPLOAD_DIR.glob("*.gds")) + list(GDS_EXPORT_DIR.glob("*.gds")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not cands:
                raise ValueError("No .GDS file specified or uploaded yet; build a PN+Heater Ring GDS first or upload a .GDS.")
            target_gds = cands[0]
        lyrdb_out = GDS_EXPORT_DIR / f"{target_gds.stem}_{pdk_key}_drc.lyrdb"
        drc = run_gds_polygon_drc(target_gds, pdk_key, cell_name=payload.get("cell_name"), output_lyrdb_path=lyrdb_out)
        lvs = extract_3d_electrical_lvs(target_gds, pdk_key, cell_name=payload.get("cell_name"))
        out = {
            "mode": "verify_gds",
            "pdk_key": pdk_key,
            "gds_path": str(target_gds.resolve()),
            "drc": drc,
            "lvs": lvs,
            "lyrdb_download_url": f"/api/download_file?name={lyrdb_out.name}",
            "gds_view": analyze_uploaded_gds(target_gds),
        }
        if payload.get("run_cutline", True):
            try:
                out["cutline"] = solve_gds_cutline_multiphysics(target_gds, pdk=pdk_key)
            except Exception as exc_cut:
                out["cutline_notice"] = str(exc_cut)
        return out

    if mode in ("cutline_solve", "cutline"):
        raw_p = payload.get("gds_path")
        if not raw_p or not Path(str(raw_p)).is_file():
            gds_tmp = GDS_EXPORT_DIR / f"MicroRing_PN_Heater_{pdk_key}_Cutline.gds"
            build_pn_heater_ring_modulator_gds(gds_tmp, pdk=pdk_key, verify_drc_lvs=False)
            raw_p = str(gds_tmp)
        cs = solve_gds_cutline_multiphysics(
            raw_p,
            pdk=pdk_key,
            wavelength_nm=float(payload.get("wavelength_nm") or 1550.0),
            polarization=str(payload.get("polarization") or "TE0"),
        )
        cs["mode"] = "cutline_solve"
        return cs

    if mode == "export_mrr_pdk":
        cfg = _dict_to_mrr_config(payload.get("config", payload))
        out_gds = GDS_EXPORT_DIR / f"MicroRing_{cfg.topology}_{pdk_key}_R{int(round(cfg.ring_radius_um))}um.gds"
        info = export_mrr_gds_with_pdk(cfg, out_gds, pdk=pdk_key, conformal_rib_slab=True, run_drc=True)
        lyrdb_p = Path(info["drc"]["lyrdb_path"])
        info["mode"] = "export_mrr_pdk"
        info["gds_download_url"] = f"/api/download_file?name={out_gds.name}"
        info["lyp_download_url"] = f"/api/download_file?name={Path(info['lyp_path']).name}"
        info["lyrdb_download_url"] = f"/api/download_file?name={lyrdb_p.name}"
        info["gds_view"] = analyze_uploaded_gds(out_gds)
        return info

    # Default: Build Co-Integrated Dual-Drive PN + TiN Heater Ring Modulator + DRC + 3D LVS + Cutline 2D-FEM
    r_um = float(payload.get("ring_radius_um") or 12.0)
    out_gds = GDS_EXPORT_DIR / f"MicroRing_PN_Heater_{pdk_key}_R{int(round(r_um))}um.gds"
    bld = build_pn_heater_ring_modulator_gds(
        out_gds,
        pdk=pdk_key,
        ring_radius_um=r_um,
        ring_width_um=float(payload.get("ring_width_um") or 0.45),
        bus_width_um=float(payload.get("bus_width_um") or 0.45),
        gap_um=float(payload.get("gap_um") or 0.20),
        pn_offset_nm=float(payload.get("pn_offset_nm") or 20.0),
        apply_slab_fillets=bool(payload.get("apply_slab_fillets", True)),
        verify_drc_lvs=True,
    )
    lyrdb_p = Path(bld["drc"]["lyrdb_path"])
    bld["mode"] = "build_pn_heater_ring"
    bld["pdk_key"] = pdk_key
    bld["gds_download_url"] = f"/api/download_file?name={out_gds.name}"
    bld["lyp_download_url"] = f"/api/download_file?name={Path(bld['lyp_path']).name}"
    bld["lyrdb_download_url"] = f"/api/download_file?name={lyrdb_p.name}"
    bld["gds_view"] = analyze_uploaded_gds(out_gds)
    if bool(payload.get("run_cutline_fem", True)):
        try:
            bld["cutline"] = solve_gds_cutline_multiphysics(
                out_gds,
                pdk=pdk_key,
                wavelength_nm=float(payload.get("wavelength_nm") or 1550.0),
            )
        except Exception as exc_c:
            bld["cutline_notice"] = str(exc_c)
    return bld


async def api_pdk_drc_lvs(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_pdk_drc_lvs_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _prism_optimize_sync(payload: dict) -> dict:
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    mode = str(payload.get("mode") or "optimize").lower().strip()
    if mode in ("closure_audit", "closure", "audit"):
        cfg = _dict_to_mrr_config(payload["config"]) if isinstance(payload.get("config"), dict) else None
        inc_pn = bool(payload.get("include_pn", cfg is None or cfg.core_material == "Si"))
        pn_cfg = PNDopingTCADConfig() if inc_pn else None
        aud = audit_mrr_and_pn_physics_closure(cfg=cfg, pn_cfg=pn_cfg)
        aud["mode"] = "closure_audit"
        return aud

    prob = str(payload.get("problem_type") or payload.get("problem") or "pn_ring_modulator")
    res = run_prism_closed_loop_optimizer(
        problem_type=prob,
        max_iterations=int(payload.get("max_iterations") or 8),
        seed=int(payload.get("seed") or 42),
        output_dir=GDS_EXPORT_DIR,
    )
    res["mode"] = "optimize"
    res["catalog"] = PRISM_PROBLEM_CATALOG
    jp = Path(res["journal_jsonl_path"])
    res["journal_download_url"] = f"/api/download_file?name={jp.name}"
    return res


async def api_prism_optimize(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_prism_optimize_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _wdm_link_sync(payload: dict) -> dict:
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    kw = _filter_dataclass_kwargs(WDMLinkConfig, payload)
    res = simulate_wdm_microring_link(WDMLinkConfig(**kw), export_csv_dir=GDS_EXPORT_DIR)
    res["scenarios"] = WDM_SCENARIO_CATALOG
    if res.get("eye_csv_path"):
        ep = Path(res["eye_csv_path"])
        res["eye_csv_download_url"] = f"/api/download_file?name={ep.name}"
    return res


async def api_wdm_link(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_wdm_link_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _process_corners_sync(payload: dict) -> dict:
    cfg = _dict_to_mrr_config(payload.get("config", payload))
    pdk_key = str(payload.get("pdk_key") or payload.get("pdk") or "gsip_soi220")
    dw_raw = payload.get("delta_w_3sigma_nm")
    dh_raw = payload.get("delta_h_core_3sigma_nm")
    ds_raw = payload.get("delta_h_slab_3sigma_nm")
    return run_foundry_process_corners(
        cfg,
        pdk_key=pdk_key,
        delta_w_3sigma_nm=float(dw_raw) if dw_raw not in (None, "") else None,
        delta_h_core_3sigma_nm=float(dh_raw) if dh_raw not in (None, "") else None,
        delta_h_slab_3sigma_nm=float(ds_raw) if ds_raw not in (None, "") else None,
        mc_trials=int(payload.get("mc_trials") or 160),
    )


async def api_process_corners(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_process_corners_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _nonlinear_lle_sync(payload: dict) -> dict:
    analysis = str(payload.get("analysis") or "lle").lower().strip()
    if analysis == "dispersion":
        kw = _filter_dataclass_kwargs(LLEConfig, payload)
        res = compute_resonator_dispersion_and_nl(LLEConfig(**kw))
        return {"analysis": "dispersion", "elapsed_ms": res["elapsed_ms"], "metrics": res["metrics"]}
    if analysis in ("fwm_bs", "fwm", "qfc"):
        kw = _filter_dataclass_kwargs(FWMBSConfig, payload)
        res = simulate_fwm_bragg_scattering(FWMBSConfig(**kw))
        res["analysis"] = "fwm_bs"
        return res
    if analysis in ("shg", "chi2"):
        kw = _filter_dataclass_kwargs(SHGConfig, payload)
        res = simulate_chi2_shg_resonator(SHGConfig(**kw))
        res["analysis"] = "shg"
        return res
    if analysis in ("bistability", "shark_fin", "thermal_kerr"):
        kw = _filter_dataclass_kwargs(ThermalKerrBistabilityConfig, payload)
        res = simulate_thermal_kerr_bistability(ThermalKerrBistabilityConfig(**kw))
        res["analysis"] = "bistability"
        return res
    kw = _filter_dataclass_kwargs(LLEConfig, payload)
    res = simulate_lle_microcomb(LLEConfig(**kw))
    res["analysis"] = "lle"
    return res


async def api_nonlinear_lle(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_nonlinear_lle_sync, payload)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _advanced_frontier_sync(payload: dict) -> dict:
    GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = str(payload.get("analysis") or "high_order_filter").lower().strip()
    want_gds = bool(payload.get("export_gds"))
    if want_gds and not payload.get("export_gds_path"):
        payload = dict(payload)
        payload["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_Frontier_{re.sub(r'[^a-zA-Z0-9_]+', '_', analysis)}.gds")

    def _attach_downloads(res: dict) -> dict:
        m = res.get("metrics") or {}
        gp = m.get("gds_path") or res.get("gds_path")
        if gp and Path(str(gp)).is_file():
            res["gds_download_url"] = f"/api/download_file?name={Path(str(gp)).name}"
        rf_p = res.get("rf_packaging") or {}
        if rf_p.get("touchstone_s2p"):
            s2p_f = GDS_EXPORT_DIR / f"MicroRing_EOM_{m.get('launch_type', 'gsg')}.s2p"
            s2p_f.write_text(rf_p["touchstone_s2p"], encoding="utf-8")
            res["s2p_download_url"] = f"/api/download_file?name={s2p_f.name}"
        return res
    if analysis in ("high_order_filter", "crow", "scissor"):
        kw = _filter_dataclass_kwargs(HighOrderFilterConfig, payload)
        if analysis in ("crow", "scissor") and "architecture" not in kw:
            kw["architecture"] = analysis
        return {"analysis": analysis, **simulate_high_order_mrr_filter(HighOrderFilterConfig(**kw))}
    if analysis in ("euler_bend", "euler"):
        kw = _filter_dataclass_kwargs(EulerBendConfig, payload)
        return {"analysis": "euler_bend", **design_euler_racetrack_bend(EulerBendConfig(**kw))}
    if analysis in ("sensor_athermal", "sensor", "athermal"):
        kw = _filter_dataclass_kwargs(SensorAthermalConfig, payload)
        return {"analysis": "sensor_athermal", **simulate_mrr_sensor_and_athermal(SensorAthermalConfig(**kw))}
    if analysis in ("td_cmt_modulator", "td_cmt"):
        kw = _filter_dataclass_kwargs(LargeSignalTDCMTConfig, payload)
        return {"analysis": "td_cmt_modulator", **simulate_large_signal_td_cmt_modulator(LargeSignalTDCMTConfig(**kw))}
    if analysis in ("mzi_mrr", "tunable_kappa"):
        kw = _filter_dataclass_kwargs(MZICoupledMRRConfig, payload)
        return {"analysis": "mzi_mrr", **simulate_mzi_coupled_mrr(MZICoupledMRRConfig(**kw))}
    if analysis in ("photonic_molecule", "molecule", "ep"):
        kw = _filter_dataclass_kwargs(PhotonicMoleculeConfig, payload)
        return {"analysis": "photonic_molecule", **simulate_photonic_molecule(PhotonicMoleculeConfig(**kw))}
    if analysis in ("quantum_sfwm", "sfwm", "quantum", "squeezing"):
        kw = _filter_dataclass_kwargs(QuantumSFWMConfig, payload)
        return {"analysis": "quantum_sfwm", **simulate_quantum_sfwm_mrr(QuantumSFWMConfig(**kw))}
    if analysis in ("mrr_laser", "laser"):
        kw = _filter_dataclass_kwargs(MRRLaserConfig, payload)
        return {"analysis": "mrr_laser", **simulate_mrr_laser(MRRLaserConfig(**kw))}
    if analysis in ("swg", "swg_ring"):
        kw = _filter_dataclass_kwargs(SWGMicroringConfig, payload)
        return {"analysis": "swg", **simulate_swg_microring(SWGMicroringConfig(**kw))}
    if analysis in ("phcr", "phc"):
        kw = _filter_dataclass_kwargs(PhCMicroringConfig, payload)
        return {"analysis": "phcr", **simulate_phc_microring(PhCMicroringConfig(**kw))}
    if analysis in ("saw", "acousto_optic"):
        kw = _filter_dataclass_kwargs(SAWAcoustoOpticConfig, payload)
        return {"analysis": "saw", **simulate_saw_acousto_optic_mrr(SAWAcoustoOpticConfig(**kw))}
    if analysis in ("sbs", "brillouin"):
        kw = _filter_dataclass_kwargs(SBSBrillouinConfig, payload)
        return {"analysis": "sbs", **simulate_sbs_brillouin_mrr(SBSBrillouinConfig(**kw))}
    if analysis in ("nanoantenna_tcmt", "nanoantenna", "seira", "tcmt"):
        kw = _filter_dataclass_kwargs(NanoantennaTCMTConfig, payload)
        return {"analysis": "nanoantenna_tcmt", **simulate_nanoantenna_tcmt(NanoantennaTCMTConfig(**kw))}
    if analysis in ("twod_material", "2d_material", "graphene", "tmd", "ws2", "hbn", "moo3", "mxene", "mote2", "nbocl2", "wte2", "bi2se3"):
        kw = _filter_dataclass_kwargs(TwoDMaterialMRRConfig, payload)
        return {"analysis": "twod_material", **simulate_2d_material_mrr(TwoDMaterialMRRConfig(**kw))}
    if analysis in ("waveguide_pd", "ge_pd", "photodetector"):
        kw = _filter_dataclass_kwargs(WaveguidePDConfig, payload)
        return {"analysis": "waveguide_pd", **simulate_waveguide_photodetector(WaveguidePDConfig(**kw))}
    if analysis in ("oeo_neuron", "oeo", "photonic_neuron"):
        kw = _filter_dataclass_kwargs(OEONeuronConfig, payload)
        return {"analysis": "oeo_neuron", **simulate_oeo_neuron(OEONeuronConfig(**kw))}
    if analysis in ("psr", "polarization_rotator"):
        kw = _filter_dataclass_kwargs(PSRConfig, payload)
        return {"analysis": "psr", **simulate_psr_rotator(PSRConfig(**kw))}
    if analysis in ("mdm", "mdm_te1", "mdm_te2", "pbs", "pbs_dc"):
        kw = _filter_dataclass_kwargs(PBSMDMConfig, payload)
        if analysis in ("mdm_te1", "mdm_te2", "pbs_dc") and "device_type" not in kw:
            kw["device_type"] = analysis
        elif analysis == "pbs" and "device_type" not in kw:
            kw["device_type"] = "pbs_dc"
        return {"analysis": analysis, **simulate_pbs_or_mdm(PBSMDMConfig(**kw))}
    if analysis in ("pcm_mrr", "pcm", "pcm_switch"):
        kw = _filter_dataclass_kwargs(PCMMRRConfig, payload)
        return {"analysis": "pcm_mrr", **simulate_pcm_mrr_switch(PCMMRRConfig(**kw))}
    if analysis in ("pcm_pulse", "set_reset"):
        kw = _filter_dataclass_kwargs(PCMThermalPulseConfig, payload)
        return {"analysis": "pcm_pulse", **simulate_pcm_thermal_pulse(PCMThermalPulseConfig(**kw))}
    if analysis in ("mrr_weight_bank", "weight_bank"):
        kw = _filter_dataclass_kwargs(MRRWeightBankConfig, payload)
        return {"analysis": "mrr_weight_bank", **simulate_mrr_weight_bank(MRRWeightBankConfig(**kw))}
    if analysis in (
        "clements_beol_broadband", "beol_clements", "svd_multiplier", "svd_mvm",
        "mzi_thermal_coupler_cal", "mzi_calibration", "optical_conv2d_enob", "conv2d_enob",
    ):
        sub_an = analysis
    elif analysis in ("mzi_mesh", "clements", "reck"):
        arch_req = str(payload.get("architecture") or "").lower().strip()
        sub_an = arch_req if arch_req in (
            "clements_beol_broadband", "svd_multiplier", "mzi_thermal_coupler_cal", "optical_conv2d_enob"
        ) else ""
    else:
        sub_an = ""

    if sub_an in ("clements_beol_broadband", "beol_clements"):
        kw = _filter_dataclass_kwargs(BroadbandClementsBEOLConfig, payload)
        if payload.get("export_gds") and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_Clements_BEOL_N{kw.get('mesh_size_n', 4)}.gds")
        return _attach_downloads({"analysis": "clements_beol_broadband", **simulate_broadband_beol_clements_mesh(BroadbandClementsBEOLConfig(**kw))})
    if sub_an in ("svd_multiplier", "svd_mvm"):
        kw = _filter_dataclass_kwargs(SVDMatrixMultiplierConfig, payload)
        if payload.get("export_gds") and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_SVD_Multiplier_N{kw.get('mesh_size_n', 4)}.gds")
        return _attach_downloads({"analysis": "svd_multiplier", **simulate_svd_optical_matrix_multiplier(SVDMatrixMultiplierConfig(**kw))})
    if sub_an in ("mzi_thermal_coupler_cal", "mzi_calibration"):
        kw = _filter_dataclass_kwargs(MZIMeshCalibrationAuditConfig, payload)
        return {"analysis": "mzi_thermal_coupler_cal", **simulate_mzi_mesh_thermal_and_coupler_calibration(MZIMeshCalibrationAuditConfig(**kw))}
    if sub_an in ("optical_conv2d_enob", "conv2d_enob"):
        kw = _filter_dataclass_kwargs(OpticalConv2DReceiverConfig, payload)
        return {"analysis": "optical_conv2d_enob", **simulate_optical_conv2d_receiver_benchmark(OpticalConv2DReceiverConfig(**kw))}
    if analysis in ("mzi_mesh", "clements", "reck"):
        kw = _filter_dataclass_kwargs(MZIMeshConfig, payload)
        if analysis in ("clements", "reck") and "architecture" not in kw:
            kw["architecture"] = analysis
        if payload.get("export_gds") and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_MZI_{kw.get('architecture', 'clements')}_N{kw.get('mesh_size_n', 4)}.gds")
        return _attach_downloads({"analysis": "mzi_mesh", **simulate_mzi_unitary_mesh(MZIMeshConfig(**kw))})
    if analysis in ("wbg", "bragg_grating"):
        kw = _filter_dataclass_kwargs(WaveguideBraggConfig, payload)
        return {"analysis": "wbg", **simulate_waveguide_bragg_grating(WaveguideBraggConfig(**kw))}
    if analysis in ("awg", "awg_demux"):
        kw = _filter_dataclass_kwargs(AWGConfig, payload)
        return {"analysis": "awg", **simulate_awg_demux(AWGConfig(**kw))}
    if analysis in ("pic_netlist", "netlist", "circuit_netlist"):
        kw = _filter_dataclass_kwargs(PICNetlistConfig, payload)
        return {"analysis": "pic_netlist", **simulate_pic_circuit_netlist(PICNetlistConfig(**kw))}
    if analysis in ("inverse_adjoint", "adjoint_y_branch", "inverse_design"):
        kw = _filter_dataclass_kwargs(AdjointInverseConfig, payload)
        return {"analysis": "inverse_adjoint", **optimize_inverse_photonic_device(AdjointInverseConfig(**kw))}
    if analysis in ("mrr_ep", "ep", "exceptional_point", "exceptional_surface", "ep3", "anti_pt", "chiral_ep", "ep_encircling"):
        kw = _filter_dataclass_kwargs(MRRExceptionalPointConfig, payload)
        if analysis in ("exceptional_surface", "ep_encircling") and "regime" not in kw:
            kw["regime"] = analysis
        elif analysis == "ep3" and "regime" not in kw:
            kw["regime"] = "pt_ep_n"
            kw.setdefault("order_n", 3)
        elif analysis == "anti_pt" and "regime" not in kw:
            kw["regime"] = "anti_pt_bus"
        return {"analysis": "mrr_ep", **simulate_mrr_exceptional_point(MRRExceptionalPointConfig(**kw))}
    if analysis in ("opa_lidar", "opa", "lidar"):
        kw = _filter_dataclass_kwargs(OPALiDARConfig, payload)
        return {"analysis": "opa_lidar", **simulate_optical_phased_array(OPALiDARConfig(**kw))}
    if analysis in ("slab_diffractive", "rowland_fpr", "diffractive_pddnn", "pddnn"):
        kw = _filter_dataclass_kwargs(SlabDiffractiveConfig, payload)
        if analysis in ("rowland_fpr", "diffractive_pddnn") and "mode" not in kw:
            kw["mode"] = analysis
        return {"analysis": "slab_diffractive", **simulate_slab_diffractive_pic(SlabDiffractiveConfig(**kw))}
    if analysis in ("eam_modulator", "eam", "gesi_fke", "inp_qcse"):
        kw = _filter_dataclass_kwargs(EAMConfig, payload)
        if analysis in ("gesi_fke", "inp_qcse") and "eam_type" not in kw:
            kw["eam_type"] = analysis
        return {"analysis": "eam_modulator", **simulate_eam_modulator(EAMConfig(**kw))}
    if analysis in ("optical_amplifier", "soa", "edwa", "soa_ingaasp", "edwa_si3n4"):
        kw = _filter_dataclass_kwargs(OpticalAmplifierConfig, payload)
        if analysis in ("edwa", "edwa_si3n4") and "amp_type" not in kw:
            kw["amp_type"] = "edwa_si3n4"
        return {"analysis": "optical_amplifier", **simulate_optical_amplifier(OpticalAmplifierConfig(**kw))}
    if analysis in ("gnlse_ppln", "gnlse", "supercontinuum", "ppln", "ppln_qpm"):
        if analysis in ("gnlse", "supercontinuum") or str(payload.get("sub_mode", "")).lower() == "gnlse":
            kw = _filter_dataclass_kwargs(GNLSEConfig, payload)
            return {"analysis": "gnlse", **simulate_gnlse_supercontinuum(GNLSEConfig(**kw))}
        kw = _filter_dataclass_kwargs(PPLNQPMConfig, payload)
        return {"analysis": "ppln_qpm", **simulate_ppln_qpm(PPLNQPMConfig(**kw))}
    if analysis in ("routing_crossings", "crossing", "taper", "router"):
        sub = str(payload.get("sub_mode") or analysis).lower()
        if sub == "taper":
            kw = _filter_dataclass_kwargs(AdiabaticTaperConfig, payload)
            return {"analysis": "adiabatic_taper", **simulate_adiabatic_taper(AdiabaticTaperConfig(**kw))}
        if sub == "router":
            kw = _filter_dataclass_kwargs(PICAutoRouterConfig, payload)
            return {"analysis": "pic_router", **route_pic_waveguides(PICAutoRouterConfig(**kw))}
        kw = _filter_dataclass_kwargs(WaveguideCrossingConfig, payload)
        return {"analysis": "mmi_crossing", **simulate_waveguide_crossing(WaveguideCrossingConfig(**kw))}
    if analysis in ("isolator_mems", "isolator", "mems", "mems_switch"):
        sub = str(payload.get("sub_mode") or analysis).lower()
        if sub in ("mems", "mems_switch", "cantilever", "doubly_clamped"):
            kw = _filter_dataclass_kwargs(PhotonicMEMSConfig, payload)
            if sub in ("cantilever", "doubly_clamped") and "beam_type" not in kw:
                kw["beam_type"] = sub
            return {"analysis": "photonic_mems", **simulate_photonic_mems_switch(PhotonicMEMSConfig(**kw))}
        kw = _filter_dataclass_kwargs(OpticalIsolatorConfig, payload)
        return {"analysis": "optical_isolator", **simulate_optical_isolator(OpticalIsolatorConfig(**kw))}
    if analysis in ("eom_rf_eye", "eom_eye", "eom_packaging", "wirebond", "flip_chip_bump", "pam4_eye", "tdecq"):
        kw = _filter_dataclass_kwargs(EOMRFLinkConfig, payload)
        if analysis in ("wirebond", "flip_chip_bump") and "launch_type" not in kw:
            kw["launch_type"] = analysis
        return {"analysis": "eom_rf_eye", **simulate_eom_eye_ber_link(EOMRFLinkConfig(**kw))}
    if analysis in ("vernier_sil_laser", "vernier_ecl", "self_injection_locked", "sil_laser"):
        kw = _filter_dataclass_kwargs(VernierSILLaserConfig, payload)
        if analysis in ("vernier_ecl", "self_injection_locked") and "mode" not in kw:
            kw["mode"] = analysis
        elif analysis == "sil_laser" and "mode" not in kw:
            kw["mode"] = "self_injection_locked"
        return {"analysis": "vernier_sil_laser", **simulate_vernier_sil_laser(VernierSILLaserConfig(**kw))}
    if analysis in ("mrr_gyroscope", "rfog", "gyro", "sagnac_mrr"):
        kw = _filter_dataclass_kwargs(MRRGyroscopeConfig, payload)
        return {"analysis": "mrr_gyroscope", **simulate_mrr_optical_gyroscope(MRRGyroscopeConfig(**kw))}
    if analysis in ("mrr_mwp", "ttd_obfn", "rf_notch_filter", "oeo_oscillator", "temporal_calculus"):
        kw = _filter_dataclass_kwargs(MRRMWPConfig, payload)
        if analysis != "mrr_mwp" and "mode" not in kw:
            kw["mode"] = analysis
        return {"analysis": "mrr_mwp", **simulate_mrr_mwp_processor(MRRMWPConfig(**kw))}
    if analysis in ("eo_comb_sfd", "single_ring_eocomb", "coupled_ring_eocomb", "synthetic_freq_dim"):
        kw = _filter_dataclass_kwargs(EOCombSFDConfig, payload)
        if analysis != "eo_comb_sfd" and "mode" not in kw:
            kw["mode"] = analysis
        return {"analysis": "eo_comb_sfd", **simulate_eo_comb_and_sfd(EOCombSFDConfig(**kw))}
    if analysis in ("opo_kerr_ssb", "kerr_ssb_isolator", "chi3_opo", "chi2_dropo"):
        kw = _filter_dataclass_kwargs(MRROPOSSBConfig, payload)
        if analysis != "opo_kerr_ssb" and "mode" not in kw:
            kw["mode"] = analysis
        return {"analysis": "opo_kerr_ssb", **simulate_mrr_opo_and_kerr_ssb(MRROPOSSBConfig(**kw))}
    if analysis in ("oam_vortex_mrr", "oam", "vortex_mrr"):
        kw = _filter_dataclass_kwargs(MRROAMEmitterConfig, payload)
        return {"analysis": "oam_vortex_mrr", **simulate_mrr_oam_emitter(MRROAMEmitterConfig(**kw))}
    if analysis in ("optomech_transducer", "cavity_optomechanics", "quantum_transducer"):
        kw = _filter_dataclass_kwargs(MRROptomechConfig, payload)
        if analysis != "optomech_transducer" and "mode" not in kw:
            kw["mode"] = analysis
        return {"analysis": "optomech_transducer", **simulate_mrr_optomechanics_transducer(MRROptomechConfig(**kw))}
    if analysis in ("topological_mrr", "ssh_1d", "hafezi_2d_qh"):
        kw = _filter_dataclass_kwargs(TopologicalMRRConfig, payload)
        if analysis != "topological_mrr" and "mode" not in kw:
            kw["mode"] = analysis
        return {"analysis": "topological_mrr", **simulate_topological_mrr_lattice(TopologicalMRRConfig(**kw))}
    if analysis in ("reservoir_switch", "photonic_reservoir", "switch_fabric"):
        kw = _filter_dataclass_kwargs(MRRSystemAppConfig, payload)
        if analysis != "reservoir_switch" and "mode" not in kw:
            kw["mode"] = analysis
        return {"analysis": "reservoir_switch", **simulate_mrr_reservoir_and_switch(MRRSystemAppConfig(**kw))}
    if analysis in ("nanoparticle_dcs", "nanoparticle_sizing", "dual_comb_spectroscopy"):
        kw = _filter_dataclass_kwargs(MRRSensingSpecConfig, payload)
        if analysis != "nanoparticle_dcs" and "mode" not in kw:
            kw["mode"] = analysis
        return _attach_downloads({"analysis": "nanoparticle_dcs", **simulate_mrr_nanoparticle_and_dcs(MRRSensingSpecConfig(**kw))})
    if analysis in ("lab_inversion", "vna_s2p_deembed", "sharkfin_fit", "transient_step_fit", "lab_vs_sim_overlay"):
        kw = _filter_dataclass_kwargs(LabInversionConfig, payload)
        if analysis != "lab_inversion" and "mode" not in kw:
            kw["mode"] = analysis
        return _attach_downloads({"analysis": "lab_inversion", **simulate_lab_data_inversion(LabInversionConfig(**kw))})
    if analysis in ("generic_2d_fdfd", "fdfd_2d", "gds_fdfd"):
        kw = _filter_dataclass_kwargs(Generic2DFDFDConfig, payload)
        return _attach_downloads({"analysis": "generic_2d_fdfd", **simulate_generic_2d_fdfd(Generic2DFDFDConfig(**kw))})
    if analysis in ("mpw_floorplan", "optical_lvs", "chip_floorplan"):
        kw = _filter_dataclass_kwargs(MPWFloorplanConfig, payload)
        if analysis == "optical_lvs" and "mode" not in kw:
            kw["mode"] = "optical_lvs"
        return _attach_downloads({"analysis": "mpw_floorplan", **simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(**kw))})
    if analysis in ("cryo_snspd", "waveguide_snspd", "cryo_tuning_audit", "snspd"):
        kw = _filter_dataclass_kwargs(CryoSNSPDConfig, payload)
        if analysis == "cryo_tuning_audit" and "mode" not in kw:
            kw["mode"] = "cryo_tuning_audit"
        return _attach_downloads({"analysis": "cryo_snspd", **simulate_cryo_photonics_and_snspd(CryoSNSPDConfig(**kw))})
    if analysis in ("heterogeneous_iiiv", "iiiv_taper", "hybrid_iiiv"):
        kw = _filter_dataclass_kwargs(HeterogeneousIIIVConfig, payload)
        return _attach_downloads({"analysis": "heterogeneous_iiiv", **simulate_heterogeneous_iiiv_taper(HeterogeneousIIIVConfig(**kw))})
    if analysis in ("quantum_loss_jitter", "quantum_loss_chain", "microcomb_timing_jitter"):
        kw = _filter_dataclass_kwargs(QuantumLossJitterConfig, payload)
        if analysis != "quantum_loss_jitter" and "mode" not in kw:
            kw["mode"] = analysis
        return _attach_downloads({"analysis": "quantum_loss_jitter", **simulate_quantum_loss_chain_and_comb_jitter(QuantumLossJitterConfig(**kw))})
    if analysis in ("ramzi_linearized_modulator", "ramzi_box_filter", "ramzi_large_signal_link", "ramzi_mod", "ramzi_sfdr", "ramzi_filter", "ramzi_pam4"):
        kw = _filter_dataclass_kwargs(RAMZIConfig, payload)
        alias_map = {
            "ramzi_mod": "ramzi_linearized_modulator",
            "ramzi_sfdr": "ramzi_linearized_modulator",
            "ramzi_filter": "ramzi_box_filter",
            "ramzi_pam4": "ramzi_large_signal_link",
        }
        an_r = alias_map.get(analysis, analysis)
        kw["analysis"] = an_r
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_{an_r}.gds")
        return _attach_downloads(simulate_ramzi_suite(RAMZIConfig(**kw)))
    if analysis in (
        "coupled_mrr_network", "multi_mrr_eit_ats_fano", "multi_mrr_vernier_wdm", "multi_mrr_disorder_tuning",
        "multi_mrr_network", "mrr_grid_2d", "nested_mrr", "taiji_mrr", "mrr_eit", "crit_eit", "vernier_3r", "wdm_mrr_bank", "mrr_disorder",
    ):
        kw = _filter_dataclass_kwargs(MultiMRRConfig, payload)
        alias_m = {
            "multi_mrr_network": ("coupled_mrr_network", None),
            "mrr_grid_2d": ("coupled_mrr_network", ("network_topology", "grid_2d")),
            "nested_mrr": ("coupled_mrr_network", ("network_topology", "nested_concentric")),
            "taiji_mrr": ("coupled_mrr_network", ("network_topology", "taiji_feedback")),
            "mrr_eit": ("multi_mrr_eit_ats_fano", None),
            "crit_eit": ("multi_mrr_eit_ats_fano", None),
            "vernier_3r": ("multi_mrr_vernier_wdm", ("vernier_mode", "vernier_cascade")),
            "wdm_mrr_bank": ("multi_mrr_vernier_wdm", ("vernier_mode", "wdm_mux_bank")),
            "mrr_disorder": ("multi_mrr_disorder_tuning", None),
        }
        if analysis in alias_m:
            an_m, extra_kv = alias_m[analysis]
            kw["analysis"] = an_m
            if extra_kv and extra_kv[0] not in kw:
                kw[extra_kv[0]] = extra_kv[1]
        else:
            kw["analysis"] = analysis
        if kw["analysis"] != "multi_mrr_disorder_tuning" and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_{kw['analysis']}.gds")
        return _attach_downloads(simulate_multi_mrr_suite(MultiMRRConfig(**kw)))
    if analysis in (
        "multiphysics_ramzi_eom", "photonic_molecule_eo", "crow_slow_light_eom", "high_order_ramzi_and_iq",
        "sfdr5_cascaded_ramzi", "iq_ramzi_qam", "pm_eo", "crow_eom",
    ):
        kw = _filter_dataclass_kwargs(RAMZIMultiMRREOMConfig, payload)
        if analysis in ("sfdr5_cascaded_ramzi", "iq_ramzi_qam"):
            kw["analysis"] = "high_order_ramzi_and_iq"
            kw.setdefault("high_order_mode", analysis)
        elif analysis == "pm_eo":
            kw["analysis"] = "photonic_molecule_eo"
        elif analysis == "crow_eom":
            kw["analysis"] = "crow_slow_light_eom"
        else:
            kw["analysis"] = analysis
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_{kw['analysis']}.gds")
        return _attach_downloads(simulate_ramzi_multi_mrr_eom(RAMZIMultiMRREOMConfig(**kw)))
    if analysis in (
        "coupled_dual_ring_lle", "crow_slow_light_nonlinear", "dichroic_ramzi_nonlinear_cavity",
        "multi_ring_phase_matching", "coupled_kerr_optical_diode",
        "pump_recycled_lle", "dimer_soliton", "dichroic_nl", "amx_phase_matching", "kerr_diode",
    ):
        kw = _filter_dataclass_kwargs(CoupledCavityNonlinearConfig, payload)
        alias_nl = {
            "pump_recycled_lle": ("coupled_dual_ring_lle", ("lle_regime", "high_eff_pump_recycled")),
            "dimer_soliton": ("coupled_dual_ring_lle", ("lle_regime", "dimer_soliton_molecule")),
            "dichroic_nl": ("dichroic_ramzi_nonlinear_cavity", None),
            "amx_phase_matching": ("multi_ring_phase_matching", None),
            "kerr_diode": ("coupled_kerr_optical_diode", None),
        }
        if analysis in alias_nl:
            an_n, extra_kv = alias_nl[analysis]
            kw["analysis"] = an_n
            if extra_kv and extra_kv[0] not in kw:
                kw[extra_kv[0]] = extra_kv[1]
        else:
            kw["analysis"] = analysis
        if kw["analysis"] != "crow_slow_light_nonlinear" and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_{kw['analysis']}.gds")
        return _attach_downloads(simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(**kw)))
    if analysis in (
        "chi2_quadratic_comb", "eo_kerr_hybrid_comb", "phcr_bidirectional_comb",
        "turnkey_sil_soliton", "raman_brillouin_comb", "mode_locked_laser_comb",
        "pockels_comb", "quadratic_comb", "pulse_sync_comb", "phcr_platicon", "turnkey_comb",
        "raman_comb", "sbs_comb", "mll_comb", "fm_comb",
    ):
        kw = _filter_dataclass_kwargs(MultiMechanismCombConfig, payload)
        alias_mc = {
            "pockels_comb": ("chi2_quadratic_comb", None),
            "quadratic_comb": ("chi2_quadratic_comb", None),
            "pulse_sync_comb": ("eo_kerr_hybrid_comb", ("submode", "pulse_pumped_sync_comb")),
            "phcr_platicon": ("phcr_bidirectional_comb", None),
            "turnkey_comb": ("turnkey_sil_soliton", None),
            "raman_comb": ("raman_brillouin_comb", ("submode", "raman_kerr_competition")),
            "sbs_comb": ("raman_brillouin_comb", ("submode", "cascaded_sbs_comb")),
            "mll_comb": ("mode_locked_laser_comb", ("submode", "passive_am_mll")),
            "fm_comb": ("mode_locked_laser_comb", ("submode", "fm_chirped_comb")),
        }
        if analysis in alias_mc:
            an_mc, ex_mc = alias_mc[analysis]
            kw["mode"] = an_mc
            if ex_mc and ex_mc[0] not in kw:
                kw[ex_mc[0]] = ex_mc[1]
        else:
            kw["mode"] = analysis
        if kw["mode"] != "raman_brillouin_comb" and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_{kw['mode']}.gds")
        res_mc = simulate_multi_mechanism_comb(MultiMechanismCombConfig(**kw))
        return _attach_downloads({"analysis": kw["mode"], **res_mc})
    if analysis in (
        "octave_f2f_pulley_comb", "material_comb_benchmark",
        "octave_comb", "pulley_comb", "f2f_ofd", "comb_benchmark",
    ):
        kw = _filter_dataclass_kwargs(CombEngineeringConfig, payload)
        kw["mode"] = "material_comb_benchmark" if analysis in ("material_comb_benchmark", "comb_benchmark") else "octave_f2f_pulley_comb"
        if kw["mode"] == "octave_f2f_pulley_comb" and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_octave_pulley_{kw.get('core_material', 'Si3N4')}.gds")
        res_ce = simulate_comb_engineering_suite(CombEngineeringConfig(**kw))
        return _attach_downloads({"analysis": kw["mode"], **res_ce})
    if analysis in (
        "swg_broadband_dc_mmi", "swg_io_couplers", "swg_trapezoidal_bend_mrr",
        "swg_dc", "swg_mmi", "swg_pbs", "swg_edge_coupler", "swg_grating_coupler", "trapezoidal_swg_mrr",
    ):
        kw = _filter_dataclass_kwargs(SWGSuiteConfig, payload)
        alias_swg = {
            "swg_dc": ("swg_broadband_dc_mmi", "swg_dc"),
            "swg_mmi": ("swg_broadband_dc_mmi", "swg_mmi"),
            "swg_pbs": ("swg_broadband_dc_mmi", "swg_pbs"),
            "swg_edge_coupler": ("swg_io_couplers", "swg_edge_coupler"),
            "swg_grating_coupler": ("swg_io_couplers", "swg_grating_coupler"),
            "trapezoidal_swg_mrr": ("swg_trapezoidal_bend_mrr", "trapezoidal_bend_mrr"),
        }
        if analysis in alias_swg:
            kw["mode"], def_sub = alias_swg[analysis]
            kw.setdefault("submode", def_sub)
        else:
            kw["mode"] = analysis
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_{kw['mode']}_{kw.get('submode', 'default')}.gds")
        res_swg = simulate_swg_photonics_suite(SWGSuiteConfig(**kw))
        return _attach_downloads({"analysis": kw["mode"], **res_swg})
    if analysis in (
        "phc_1d_nanobeam_cavity", "phc_2d_pwe_bands_cavity", "phc_valley_hall_topological",
        "nanobeam_cavity", "phc_2d_pwe", "w1_slow_light", "l3_cavity", "valley_hall_phc",
    ):
        kw = _filter_dataclass_kwargs(PhCNanocavityConfig, payload)
        alias_phc = {
            "nanobeam_cavity": ("phc_1d_nanobeam_cavity", "dielectric_mode"),
            "phc_2d_pwe": ("phc_2d_pwe_bands_cavity", "triangular_te_gap"),
            "w1_slow_light": ("phc_2d_pwe_bands_cavity", "w1_slow_light"),
            "l3_cavity": ("phc_2d_pwe_bands_cavity", "l3_purcell_cavity"),
            "valley_hall_phc": ("phc_valley_hall_topological", "honeycomb_valley_hall"),
        }
        if analysis in alias_phc:
            kw["mode"], def_sub = alias_phc[analysis]
            kw.setdefault("submode", def_sub)
        else:
            kw["mode"] = analysis
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_{kw['mode']}_{kw.get('submode', 'default')}.gds")
        res_phc = simulate_phc_nanocavity_suite(PhCNanocavityConfig(**kw))
        return _attach_downloads({"analysis": kw["mode"], **res_phc})
    if analysis in (
        "slot_hybrid_plasmonic_wg", "rcwa_metasurface_metalens", "sagnac_loop_and_codegen",
        "vertical_slot", "horizontal_slot", "hybrid_plasmonic", "rcwa_grating", "metalens", "sagnac_mirror", "export_scripts",
    ):
        kw = _filter_dataclass_kwargs(SlotPlasmonicRCWAConfig, payload)
        alias_sl = {
            "vertical_slot": ("slot_hybrid_plasmonic_wg", "vertical_slot_soh"),
            "horizontal_slot": ("slot_hybrid_plasmonic_wg", "horizontal_slot"),
            "hybrid_plasmonic": ("slot_hybrid_plasmonic_wg", "hybrid_plasmonic_hpw"),
            "rcwa_grating": ("rcwa_metasurface_metalens", "rcwa_grating"),
            "metalens": ("rcwa_metasurface_metalens", "metalens_design"),
            "sagnac_mirror": ("sagnac_loop_and_codegen", "sagnac_mirror"),
            "export_scripts": ("sagnac_loop_and_codegen", "export_scripts"),
        }
        if analysis in alias_sl:
            kw["mode"], def_sub = alias_sl[analysis]
            kw.setdefault("submode", def_sub)
        else:
            kw["mode"] = analysis
        if not kw.get("export_gds_path") and kw.get("submode", "") != "rcwa_grating":
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_{kw['mode']}_{kw.get('submode', 'default')}.gds")
        res_sl = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(**kw))
        return _attach_downloads({"analysis": kw["mode"], **res_sl})
    if analysis in (
        "coherent_dp_qam_link", "pic_time_domain_netlist", "dml_laser_dynamics",
        "dp_16qam", "dp_qpsk", "dp_64qam", "td_netlist", "dml_laser",
    ):
        kw = _filter_dataclass_kwargs(CoherentTDDMLConfig, payload)
        alias_cd = {
            "dp_16qam": ("coherent_dp_qam_link", "dp_16qam"),
            "dp_qpsk": ("coherent_dp_qam_link", "dp_qpsk"),
            "dp_64qam": ("coherent_dp_qam_link", "dp_64qam"),
            "td_netlist": ("pic_time_domain_netlist", "pulse_propagation"),
            "dml_laser": ("dml_laser_dynamics", "small_signal_rin"),
        }
        if analysis in alias_cd:
            kw["mode"], def_sub = alias_cd[analysis]
            kw.setdefault("submode", def_sub)
        else:
            kw["mode"] = analysis
        if kw["mode"] == "coherent_dp_qam_link" and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_coherent_mmi4x4_{kw.get('submode', 'dp_16qam')}.gds")
        res_cd = simulate_coherent_td_dml_suite(CoherentTDDMLConfig(**kw))
        return _attach_downloads({"analysis": kw["mode"], **res_cd})
    if analysis in ("photonic_naf_suite", "naf_suite", "naf_8topo"):
        kw = _filter_dataclass_kwargs(PhotonicNAFConfig, payload)
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_NAF_{kw.get('topology', 'T2_receiverless_pd_mrm')}.gds")
        return _attach_downloads({"analysis": "photonic_naf_suite", **simulate_photonic_naf_suite(PhotonicNAFConfig(**kw))})
    if analysis in ("pcm_multilevel_suite", "pcm_kinetics", "pcm_drift"):
        kw = _filter_dataclass_kwargs(PCMMultilevelConfig, payload)
        return _attach_downloads({"analysis": "pcm_multilevel_suite", **simulate_pcm_multilevel_suite(PCMMultilevelConfig(**kw))})
    if analysis in ("bilayer_eo_to_mrr", "bilayer_mrr", "scaln_bilayer"):
        kw = _filter_dataclass_kwargs(BilayerEOTOMRRConfig, payload)
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_Bilayer_{kw.get('upper_eo_material', 'ScAlN_20')}.gds")
        return _attach_downloads({"analysis": "bilayer_eo_to_mrr", **simulate_bilayer_eo_to_mrr(BilayerEOTOMRRConfig(**kw))})
    if analysis in ("suspended_piezo_aom", "piezo_aom_mzm", "fbar_aom"):
        kw = _filter_dataclass_kwargs(SuspendedPiezoAOMConfig, payload)
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_PiezoAOM_{kw.get('piezo_material', 'ScAlN_30')}.gds")
        return _attach_downloads({"analysis": "suspended_piezo_aom", **simulate_suspended_piezo_aom_mzm(SuspendedPiezoAOMConfig(**kw))})
    if analysis in ("rcwa_2d_metasurface", "rcwa_2d", "qbic_2d", "chiral_metasurface"):
        kw = _filter_dataclass_kwargs(RCWA2DMetasurfaceConfig, payload)
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_2DRCWA_{kw.get('structure', 'si_pillar_array')}.gds")
        return _attach_downloads({"analysis": "rcwa_2d_metasurface", **simulate_2d_rcwa_metasurface(RCWA2DMetasurfaceConfig(**kw))})
    if analysis in ("midir_thermal_polariton_thz", "thermal_emitter", "ssnom_polariton", "thz_rim"):
        kw = _filter_dataclass_kwargs(MidIRThermalPolaritonTHzConfig, payload)
        if analysis != "midir_thermal_polariton_thz":
            kw["mode"] = analysis
        if kw.get("mode") == "thz_rim" and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_THzRIM_{kw.get('rim_tunable_element', 'VO2')}.gds")
        return _attach_downloads({"analysis": "midir_thermal_polariton_thz", **simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(**kw))})
    if analysis in ("photonic_ising_bayesian", "coherent_ising_cim", "bayesian_pbnn", "hardware_aware_training"):
        kw = _filter_dataclass_kwargs(PhotonicIsingBayesianConfig, payload)
        if analysis != "photonic_ising_bayesian":
            kw["mode"] = analysis
        return _attach_downloads({"analysis": "photonic_ising_bayesian", **simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(**kw))})
    if analysis in ("thermal_green_kernel", "hankel_thermal", "thermal_time_gating"):
        kw = _filter_dataclass_kwargs(ThermalGreenKernelConfig, payload)
        return _attach_downloads({"analysis": "thermal_green_kernel", **simulate_multilayer_thermal_green_kernel(ThermalGreenKernelConfig(**kw))})
    if analysis in ("quantum_fwm_bs_overcoupling", "fwm_bs_overcoupling", "qfc_overcoupling"):
        kw = _filter_dataclass_kwargs(QuantumFWMBSOvercouplingConfig, payload)
        return _attach_downloads({"analysis": "quantum_fwm_bs_overcoupling", **simulate_quantum_fwm_bs_overcoupling(QuantumFWMBSOvercouplingConfig(**kw))})
    if analysis in ("integrated_quantum_circuits", "boson_sampling_gbs", "dual_rail_cnot_bell", "frequency_bin_qfp", "onchip_bhd_cv"):
        kw = _filter_dataclass_kwargs(IntegratedQuantumCircuitConfig, payload)
        if analysis != "integrated_quantum_circuits":
            kw["mode"] = analysis
        return _attach_downloads({"analysis": "integrated_quantum_circuits", **simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(**kw))})
    if analysis in ("chirped_ppln_efish_drift", "chirped_ppln", "photo_induced_efish", "tfln_dc_drift_ito"):
        kw = _filter_dataclass_kwargs(ChirpedPPLNEFISHDriftConfig, payload)
        if analysis != "chirped_ppln_efish_drift":
            kw["mode"] = analysis
        if kw.get("mode", "chirped_ppln") == "chirped_ppln" and not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / "MicroRing_ChirpedPPLN.gds")
        return _attach_downloads({"analysis": "chirped_ppln_efish_drift", **simulate_chirped_ppln_efish_drift(ChirpedPPLNEFISHDriftConfig(**kw))})
    if analysis in ("general_eme_propagator", "general_eme", "eme_taper"):
        kw = _filter_dataclass_kwargs(GeneralEMEConfig, payload)
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_EME_{kw.get('preset', 'spot_size_converter')}.gds")
        return _attach_downloads({"analysis": "general_eme_propagator", **simulate_general_eme_propagator(GeneralEMEConfig(**kw))})
    if analysis in ("cylindrical_pml_bend_leakage", "pml_bend_loss", "thin_box_leakage"):
        kw = _filter_dataclass_kwargs(CylindricalPMLBendConfig, payload)
        return _attach_downloads({"analysis": "cylindrical_pml_bend_leakage", **simulate_cylindrical_pml_bend_leakage(CylindricalPMLBendConfig(**kw))})
    if analysis in ("foundry_signoff_mc_yield", "foundry_mc_yield", "link_signoff_yield"):
        kw = _filter_dataclass_kwargs(FoundrySignoffYieldConfig, payload)
        return _attach_downloads({"analysis": "foundry_signoff_mc_yield", **simulate_foundry_signoff_mc_yield(FoundrySignoffYieldConfig(**kw))})
    if analysis in ("fdtd_2d_timedomain", "fdtd_2d", "yee_fdtd"):
        kw = _filter_dataclass_kwargs(FDTD2DConfig, payload)
        if not kw.get("export_gds_path") and kw.get("structure", "bragg_cavity_ringdown") in ("bragg_cavity_ringdown", "mmi_1x2_broadband", "waveguide_bend_90"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_FDTD2D_{kw.get('structure', 'bragg_cavity_ringdown')}.gds")
        return _attach_downloads({"analysis": "fdtd_2d_timedomain", **simulate_2d_fdtd_timedomain(FDTD2DConfig(**kw))})
    if analysis in ("bpm_3d_interlayer", "bpm_3d", "interlayer_escalator"):
        kw = _filter_dataclass_kwargs(BPM3DConfig, payload)
        if payload.get("device") and "mode" not in kw:
            kw["mode"] = str(payload["device"])
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_BPM3D_{kw.get('mode', 'interlayer_escalator')}.gds")
        return _attach_downloads({"analysis": "bpm_3d_interlayer", **simulate_3d_bpm_interlayer(BPM3DConfig(**kw))})
    if analysis in ("onchip_eo_metaline", "eo_metaline", "phc_gt_single", "huygens_dual_cavity", "balanced_mmi_twin_gt"):
        kw = _filter_dataclass_kwargs(OnChipEOMetalineConfig, payload)
        if analysis in ("phc_gt_single", "huygens_dual_cavity", "balanced_mmi_twin_gt") and "architecture" not in kw:
            kw["architecture"] = analysis
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_EOMetaline_{kw.get('architecture', 'balanced_mmi_twin_gt')}.gds")
        return _attach_downloads({"analysis": "onchip_eo_metaline", **simulate_onchip_eo_metaline(OnChipEOMetalineConfig(**kw))})
    if analysis in ("complex_slab_eodpnn", "eo_dpnn", "complex_dpnn"):
        kw = _filter_dataclass_kwargs(ComplexSlabEODPNNConfig, payload)
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / "MicroRing_ComplexSlabEODPNN.gds")
        return _attach_downloads({"analysis": "complex_slab_eodpnn", **simulate_complex_slab_eodpnn(ComplexSlabEODPNNConfig(**kw))})
    if analysis in ("twod_grating_coupler", "2d_gc", "grating_2d"):
        kw = _filter_dataclass_kwargs(TwoDGratingCouplerConfig, payload)
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / "MicroRing_2D_GratingCoupler.gds")
        return _attach_downloads({"analysis": "twod_grating_coupler", **simulate_2d_polarization_grating(TwoDGratingCouplerConfig(**kw))})
    if analysis in ("fau_packaging_lenses", "fau_packaging", "ball_lens", "grin_lens"):
        kw = _filter_dataclass_kwargs(FAUPackagingLensConfig, payload)
        return _attach_downloads({"analysis": "fau_packaging_lenses", **simulate_fau_packaging_and_lenses(FAUPackagingLensConfig(**kw))})
    if analysis in ("few_mode_fiber_lp", "fmf_lp", "lp_modes"):
        kw = _filter_dataclass_kwargs(FewModeFiberConfig, payload)
        return _attach_downloads({"analysis": "few_mode_fiber_lp", **simulate_few_mode_fiber_lp_modes(FewModeFiberConfig(**kw))})
    if analysis in ("dfb_dbr_laser", "qws_dfb", "uniform_dfb", "dbr_laser", "fp_laser"):
        kw = _filter_dataclass_kwargs(DFBDBRLaserConfig, payload)
        if analysis in ("qws_dfb", "uniform_dfb") and "cavity_type" not in kw:
            kw["cavity_type"] = analysis
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_Laser_{kw.get('cavity_type', 'qws_dfb')}.gds")
        return _attach_downloads({"analysis": "dfb_dbr_laser", **simulate_dfb_dbr_fp_laser(DFBDBRLaserConfig(**kw))})
    if analysis in ("avalanche_pd", "apd", "ge_si_apd"):
        kw = _filter_dataclass_kwargs(AvalanchePDConfig, payload)
        return _attach_downloads({"analysis": "avalanche_pd", **simulate_avalanche_photodiode(AvalanchePDConfig(**kw))})
    if analysis in ("midir_qcl_sensing_link", "midir_gas_link", "qcl_sensing"):
        kw = _filter_dataclass_kwargs(MidIRSensingLinkConfig, payload)
        return _attach_downloads({"analysis": "midir_qcl_sensing_link", **simulate_midir_qcl_sensing_link(MidIRSensingLinkConfig(**kw))})
    if analysis in ("thermomech_stress_optic_fem", "stress_optic_fem", "wafer_stress"):
        kw = _filter_dataclass_kwargs(ThermoMechStressOpticConfig, payload)
        return _attach_downloads({"analysis": "thermomech_stress_optic_fem", **simulate_thermomech_stress_optic_fem(ThermoMechStressOpticConfig(**kw))})
    if analysis in ("fmcw_lidar", "fmcw_coherent_lidar"):
        kw = _filter_dataclass_kwargs(FMCWLiDARConfig, payload)
        return _attach_downloads({"analysis": "fmcw_lidar", **simulate_fmcw_coherent_lidar(FMCWLiDARConfig(**kw))})
    if analysis in ("cpo_codesign", "cpo_lpo"):
        kw = _filter_dataclass_kwargs(CPOSystemCoDesignConfig, payload)
        return _attach_downloads({"analysis": "cpo_codesign", **simulate_cpo_system_codesign(CPOSystemCoDesignConfig(**kw))})
    if analysis in ("robust_adjoint_inverse", "three_corner_inverse"):
        kw = _filter_dataclass_kwargs(RobustAdjointInverseConfig, payload)
        if not kw.get("export_gds_path"):
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            kw["export_gds_path"] = str(GDS_EXPORT_DIR / f"MicroRing_RobustInv_{kw.get('device', 'wdm_demux_1310_1550')}.gds")
        return _attach_downloads({"analysis": "robust_adjoint_inverse", **simulate_robust_adjoint_inverse_design(RobustAdjointInverseConfig(**kw))})
    if analysis in ("eda_compact_compiler", "verilog_a_compiler", "spice_compiler"):
        kw = _filter_dataclass_kwargs(EDACompactModelConfig, payload)
        return _attach_downloads({"analysis": "eda_compact_compiler", **generate_eda_compact_models_and_scripts(EDACompactModelConfig(**kw))})
    return _attach_downloads(_nonlinear_lle_sync(payload))


async def api_frontier_physics(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        res = await anyio.to_thread.run_sync(_advanced_frontier_sync, payload)
        # Ensure gds_download_url & s2p_download_url are always populated even for earlier Stage-12 branches!
        m = res.get("metrics") or {}
        gp = m.get("gds_path") or res.get("gds_path")
        if gp and Path(str(gp)).is_file() and "gds_download_url" not in res:
            res["gds_download_url"] = f"/api/download_file?name={Path(str(gp)).name}"
        rf_p = res.get("rf_packaging") or {}
        if rf_p.get("touchstone_s2p") and "s2p_download_url" not in res:
            GDS_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            s2p_f = GDS_EXPORT_DIR / f"MicroRing_EOM_{m.get('launch_type', 'gsg')}.s2p"
            s2p_f.write_text(rf_p["touchstone_s2p"], encoding="utf-8")
            res["s2p_download_url"] = f"/api/download_file?name={s2p_f.name}"
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def create_app() -> Starlette:
    routes = [
        Route("/", homepage, methods=["GET"]),
        Route("/api/hardware", api_hardware, methods=["GET"]),
        Route("/api/ai_backends", api_ai_backends, methods=["GET"]),
        Route("/api/benchmark", api_benchmark, methods=["GET"]),
        Route("/api/materials", api_materials, methods=["GET"]),
        Route("/api/material_dispersion", api_material_dispersion, methods=["GET"]),
        Route("/api/chat_init", api_chat_init, methods=["POST"]),
        Route("/api/chat", api_chat, methods=["POST"]),
        Route("/api/upload_gds", api_upload_gds, methods=["POST"]),
        Route("/api/solve_mode", api_solve_mode, methods=["POST"]),
        Route("/api/sweep_width", api_sweep_width, methods=["POST"]),
        Route("/api/design_mrr", api_design_mrr, methods=["POST"]),
        Route("/api/sweep_mrr", api_sweep_mrr, methods=["POST"]),
        Route("/api/export_gds", api_export_gds, methods=["POST"]),
        Route("/api/export_sweep_gds", api_export_sweep_gds, methods=["POST"]),
        Route("/api/fab_tolerance", api_fab_tolerance, methods=["POST"]),
        Route("/api/export_fab_gds", api_export_fab_gds, methods=["POST"]),
        Route("/api/process_corners", api_process_corners, methods=["POST"]),
        Route("/api/active_tuning", api_active_tuning, methods=["POST"]),
        Route("/api/export_interconnect", api_export_interconnect, methods=["POST"]),
        Route("/api/io_coupler", api_io_coupler, methods=["POST"]),
        Route("/api/export_io_gds", api_export_io_gds, methods=["POST"]),
        Route("/api/export_io_interconnect", api_export_io_interconnect, methods=["POST"]),
        Route("/api/high_q_fdtd", api_high_q_fdtd, methods=["POST"]),
        Route("/api/design_mzi", api_design_mzi, methods=["POST"]),
        Route("/api/export_mzi_gds", api_export_mzi_gds, methods=["POST"]),
        Route("/api/export_mzi_interconnect", api_export_mzi_interconnect, methods=["POST"]),
        Route("/api/eom_multiphysics", api_eom_multiphysics, methods=["POST"]),
        Route("/api/export_eom_multiphysics_gds", api_export_eom_multiphysics_gds, methods=["POST"]),
        Route("/api/export_eom_multiphysics_bundle", api_export_eom_multiphysics_bundle, methods=["POST"]),
        Route("/api/pdk_drc_lvs", api_pdk_drc_lvs, methods=["POST"]),
        Route("/api/prism_optimize", api_prism_optimize, methods=["POST"]),
        Route("/api/wdm_link", api_wdm_link, methods=["POST"]),
        Route("/api/nonlinear_lle", api_nonlinear_lle, methods=["POST"]),
        Route("/api/frontier_physics", api_frontier_physics, methods=["POST"]),
        Route("/api/download_file", api_download_file, methods=["GET"]),
        Route("/api/demo_spectrum", api_demo_spectrum, methods=["GET"]),
        Route("/api/fit_spectrum", api_fit_spectrum, methods=["POST"]),
    ]
    return Starlette(debug=False, routes=routes)


app = create_app()
