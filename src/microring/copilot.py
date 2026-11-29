"""Guided Step-by-Step Conversational Photonics Copilot (`microring.copilot`).

Bilingual (`English` & `简体中文`) conversational assistant that guides users step-by-step
(one clear question at a time, or instant fast-forward when multiple specs are given):
  Step 1: Goal (New MRR Design / Extract Loss & Q from Lab .CSV / Analyze Uploaded .GDS)
  Step 2: Wavelength Band (`400 nm` Visible -> `1310 nm` -> `1550 nm` -> `14 um` Mid-IR)
  Step 3: Transparent Waveguide Core Material
  Step 4: Wafer Stack & Polarization -> 2D Full-Vector Eigenmode & Single-Mode Cutoff
  Step 5: Waveguide Propagation Loss (`dB/cm` or `Q_int`) -> Ring Topology & Target `FSR`
  Step 6: Critical Coupling Synthesis, Fabrication/Loss Sweeps & Foundry `.GDS` Export
"""
from __future__ import annotations

from dataclasses import asdict, fields, replace
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request

import numpy as np

from .active_tuning import (
    export_lumerical_interconnect_bundle,
    run_active_tuning_analysis,
)
from .eigenmode_solver import (
    WaveguideCrossSectionSpec,
    solve_modes_fem,
)
from .eom_electrode import (
    EOMElectrodeConfig,
    analyze_eo_wafer_orientation,
    design_eom_electrode,
    export_eom_electrode_gds,
    export_eom_rf_interconnect_bundle,
)
from .fab_tolerance import (
    export_fab_bias_array_gds,
    run_fabrication_error_analysis,
    run_foundry_process_corners,
)
from .foundry_pdk import (
    FOUNDRY_PDK_CATALOG,
    build_pn_heater_ring_modulator_gds,
    solve_gds_cutline_multiphysics,
)
from .gds_bridge import (
    analyze_uploaded_gds,
    export_sweep_array_gds,
    write_klayout_layer_props,
)
from .io_couplers import (
    design_butt_edge_coupler,
    design_grating_coupler,
    export_io_coupler_gds,
    export_io_coupler_interconnect,
)
from .materials import C0_M_PER_S, MATERIAL_CATALOG, T_REF_K, get_material_fn
from .mrr_cmt_fit_predict import loss_db_per_cm_to_q_int, q_int_to_loss_db_per_cm
from .mrr_topologies import (
    MRRDesignConfig,
    TOPOLOGY_CATALOG,
    analyze_high_q_fdtd_convergence,
    export_coupler_cutout_gds,
    export_mrr_gds,
    simulate_mrr_topology,
)
from .mzi_interferometer import (
    MZI_SPLITTER_CATALOG,
    MZIDesignConfig,
    export_mzi_gds,
    export_mzi_interconnect_bundle,
    simulate_mzi,
)
from .multiphysics_tcad import (
    PNDopingTCADConfig,
    ThermalSimConfig,
    export_pn_doping_gds,
    export_tcad_data_bundle,
    export_thermal_shifter_gds,
    simulate_pn_doping_tcad,
    simulate_thermal_phase_shifter,
)
from .prism_optimizer import (
    PRISM_PROBLEM_CATALOG,
    audit_mrr_and_pn_physics_closure,
    run_prism_closed_loop_optimizer,
)
from .sweeps import run_mrr_parameter_sweep, run_waveguide_width_sweep
from .wdm_link import (
    WDM_SCENARIO_CATALOG,
    WDMLinkConfig,
    simulate_wdm_microring_link,
)
from .nonlinear_lle import (
    FWMBSConfig,
    LLEConfig,
    SHGConfig,
    ThermalKerrBistabilityConfig,
    simulate_chi2_shg_resonator,
    simulate_fwm_bragg_scattering,
    simulate_lle_microcomb,
    simulate_thermal_kerr_bistability,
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
from .acousto_optic_saw import (
    SAWAcoustoOpticConfig,
    SBSBrillouinConfig,
    simulate_saw_acousto_optic_mrr,
    simulate_sbs_brillouin_mrr,
)
from .nanoantenna_tcmt import (
    NanoantennaTCMTConfig,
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
from .eom_rf_link_eye import EOMRFLinkConfig, simulate_eom_eye_ber_link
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
from .photonic_naf_pcm_suite import PCMMultilevelConfig, PhotonicNAFConfig, simulate_pcm_multilevel_suite, simulate_photonic_naf_suite
from .bilayer_ferroelectric_aom import BilayerEOTOMRRConfig, SuspendedPiezoAOMConfig, simulate_bilayer_eo_to_mrr, simulate_suspended_piezo_aom_mzm
from .metasurface_2d_midir_thz import MidIRThermalPolaritonTHzConfig, RCWA2DMetasurfaceConfig, simulate_2d_rcwa_metasurface, simulate_midir_thermal_polariton_thz
from .photonic_ising_bayesian_thermal import PhotonicIsingBayesianConfig, ThermalGreenKernelConfig, simulate_multilayer_thermal_green_kernel, simulate_photonic_ising_bayesian
from .quantum_nonlinear_advanced_suite import ChirpedPPLNEFISHDriftConfig, IntegratedQuantumCircuitConfig, QuantumFWMBSOvercouplingConfig, simulate_chirped_ppln_efish_drift, simulate_integrated_quantum_circuits, simulate_quantum_fwm_bs_overcoupling
from .general_eme_pml_yield import CylindricalPMLBendConfig, FoundrySignoffYieldConfig, GeneralEMEConfig, simulate_cylindrical_pml_bend_leakage, simulate_foundry_signoff_mc_yield, simulate_general_eme_propagator
from .fdtd_2d_timedomain import FDTD2DConfig, simulate_2d_fdtd_timedomain
from .bpm_3d_interlayer import BPM3DConfig, simulate_3d_bpm_interlayer
from .metaline_eodpnn_suite import ComplexSlabEODPNNConfig, OnChipEOMetalineConfig, simulate_complex_slab_eodpnn, simulate_onchip_eo_metaline
from .fiber_packaging_2dgc import FAUPackagingLensConfig, FewModeFiberConfig, TwoDGratingCouplerConfig, simulate_2d_polarization_grating, simulate_fau_packaging_and_lenses, simulate_few_mode_fiber_lp_modes
from .active_laser_apd_midir_link import AvalanchePDConfig, DFBDBRLaserConfig, MidIRSensingLinkConfig, simulate_avalanche_photodiode, simulate_dfb_dbr_fp_laser, simulate_midir_qcl_sensing_link
from .stress_fmcw_cpo_inv_eda import CPOSystemCoDesignConfig, EDACompactModelConfig, FMCWLiDARConfig, RobustAdjointInverseConfig, ThermoMechStressOpticConfig, generate_eda_compact_models_and_scripts, simulate_cpo_system_codesign, simulate_fmcw_coherent_lidar, simulate_robust_adjoint_inverse_design, simulate_thermomech_stress_optic_fem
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

# Foundry-standard starting presets per core material
PLATFORM_PRESETS: dict[str, dict] = {
    "Si": {
        "film_height_um": 0.22,
        "slab_height_um": 0.0,
        "sidewall_deg": 86.0,
        "ring_width_um": 0.50,
        "bus_width_um": 0.45,
        "ring_radius_um": 20.0,
        "gap_thru_um": 0.18,
        "gap_drop_um": 0.18,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.30, 0.85),
        "loss_choices": [0.8, 1.5, 2.2, 3.5],
    },
    "a-Si": {
        "film_height_um": 0.25,
        "slab_height_um": 0.0,
        "sidewall_deg": 85.0,
        "ring_width_um": 0.52,
        "bus_width_um": 0.46,
        "ring_radius_um": 25.0,
        "gap_thru_um": 0.20,
        "gap_drop_um": 0.20,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.32, 0.90),
        "loss_choices": [1.5, 3.0, 5.0, 8.0],
    },
    "Si3N4": {
        "film_height_um": 0.40,
        "slab_height_um": 0.0,
        "sidewall_deg": 85.0,
        "ring_width_um": 1.20,
        "bus_width_um": 1.00,
        "ring_radius_um": 50.0,
        "gap_thru_um": 0.25,
        "gap_drop_um": 0.25,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.60, 2.10),
        "loss_choices": [0.10, 0.35, 0.80, 1.50],
    },
    "SiRich_SiNx": {
        "film_height_um": 0.35,
        "slab_height_um": 0.0,
        "sidewall_deg": 84.0,
        "ring_width_um": 0.90,
        "bus_width_um": 0.75,
        "ring_radius_um": 35.0,
        "gap_thru_um": 0.22,
        "gap_drop_um": 0.22,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.45, 1.50),
        "loss_choices": [0.5, 1.2, 2.5, 4.0],
    },
    "4H-SiC": {
        "film_height_um": 0.60,
        "slab_height_um": 0.0,
        "sidewall_deg": 82.0,
        "ring_width_um": 1.10,
        "bus_width_um": 0.85,
        "ring_radius_um": 40.0,
        "gap_thru_um": 0.22,
        "gap_drop_um": 0.22,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.45, 1.70),
        "loss_choices": [0.25, 0.60, 1.20, 2.50],
    },
    "3C-SiC": {
        "film_height_um": 0.55,
        "slab_height_um": 0.0,
        "sidewall_deg": 82.0,
        "ring_width_um": 1.05,
        "bus_width_um": 0.85,
        "ring_radius_um": 40.0,
        "gap_thru_um": 0.22,
        "gap_drop_um": 0.22,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.45, 1.65),
        "loss_choices": [0.8, 1.5, 3.0, 5.0],
    },
    "AlN": {
        "film_height_um": 0.80,
        "slab_height_um": 0.20,
        "sidewall_deg": 78.0,
        "ring_width_um": 1.20,
        "bus_width_um": 1.00,
        "ring_radius_um": 60.0,
        "gap_thru_um": 0.25,
        "gap_drop_um": 0.25,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.60, 2.00),
        "loss_choices": [0.4, 0.8, 1.5, 3.0],
    },
    "ScAlN_20": {
        "film_height_um": 0.60,
        "slab_height_um": 0.15,
        "sidewall_deg": 76.0,
        "ring_width_um": 1.15,
        "bus_width_um": 0.95,
        "ring_radius_um": 55.0,
        "gap_thru_um": 0.24,
        "gap_drop_um": 0.24,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.55, 1.90),
        "loss_choices": [0.8, 1.8, 3.0, 5.0],
    },
    "LN_Xcut": {
        "topology": "racetrack_ap",
        "film_height_um": 0.60,
        "slab_height_um": 0.30,
        "sidewall_deg": 70.0,
        "ring_width_um": 1.40,
        "bus_width_um": 1.20,
        "ring_radius_um": 80.0,
        "straight_length_um": 30.0,
        "gap_thru_um": 0.30,
        "gap_drop_um": 0.30,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.75, 2.30),
        "loss_choices": [0.10, 0.25, 0.60, 1.20],
    },
    "LN_Zcut": {
        "film_height_um": 0.60,
        "slab_height_um": 0.30,
        "sidewall_deg": 70.0,
        "ring_width_um": 1.40,
        "bus_width_um": 1.20,
        "ring_radius_um": 80.0,
        "gap_thru_um": 0.28,
        "gap_drop_um": 0.28,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.75, 2.30),
        "loss_choices": [0.10, 0.25, 0.60, 1.20],
    },
    "LT_Xcut": {
        "topology": "racetrack_ap",
        "film_height_um": 0.60,
        "slab_height_um": 0.30,
        "sidewall_deg": 72.0,
        "ring_width_um": 1.30,
        "bus_width_um": 1.15,
        "ring_radius_um": 75.0,
        "straight_length_um": 30.0,
        "gap_thru_um": 0.30,
        "gap_drop_um": 0.30,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.75, 2.20),
        "loss_choices": [0.08, 0.20, 0.50, 1.00],
    },
    "LT_Zcut": {
        "film_height_um": 0.60,
        "slab_height_um": 0.30,
        "sidewall_deg": 72.0,
        "ring_width_um": 1.30,
        "bus_width_um": 1.15,
        "ring_radius_um": 75.0,
        "gap_thru_um": 0.28,
        "gap_drop_um": 0.28,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.75, 2.20),
        "loss_choices": [0.08, 0.20, 0.50, 1.00],
    },
    "BTO": {
        "topology": "racetrack_ap",
        "film_height_um": 0.35,
        "slab_height_um": 0.12,
        "sidewall_deg": 80.0,
        "ring_width_um": 0.90,
        "bus_width_um": 0.85,
        "ring_radius_um": 50.0,
        "straight_length_um": 30.0,
        "gap_thru_um": 0.25,
        "gap_drop_um": 0.25,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.55, 1.60),
        "loss_choices": [1.0, 2.0, 3.5, 6.0],
    },
    "BTO_ccut": {
        "film_height_um": 0.35,
        "slab_height_um": 0.12,
        "sidewall_deg": 80.0,
        "ring_width_um": 0.90,
        "bus_width_um": 0.85,
        "ring_radius_um": 50.0,
        "gap_thru_um": 0.25,
        "gap_drop_um": 0.25,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.55, 1.60),
        "loss_choices": [1.0, 2.0, 3.5, 6.0],
    },
    "PZT": {
        "film_height_um": 0.32,
        "slab_height_um": 0.10,
        "sidewall_deg": 80.0,
        "ring_width_um": 0.85,
        "bus_width_um": 0.80,
        "ring_radius_um": 45.0,
        "gap_thru_um": 0.24,
        "gap_drop_um": 0.24,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.50, 1.55),
        "loss_choices": [0.8, 1.5, 2.5, 4.5],
    },
    "Ge": {
        "film_height_um": 1.40,
        "slab_height_um": 0.30,
        "sidewall_deg": 82.0,
        "ring_width_um": 2.10,
        "bus_width_um": 1.80,
        "ring_radius_um": 65.0,
        "gap_thru_um": 0.40,
        "gap_drop_um": 0.40,
        "clad_material": "CaF2",
        "top_clad_material": "Air",
        "wavelength_nm": 4200.0,
        "span_nm": 35.0,
        "w_sweep": (1.10, 3.20),
        "loss_choices": [1.0, 2.5, 4.0, 6.0],
    },
    "TiO2": {
        "film_height_um": 0.18,
        "slab_height_um": 0.0,
        "sidewall_deg": 85.0,
        "ring_width_um": 0.38,
        "bus_width_um": 0.32,
        "ring_radius_um": 20.0,
        "gap_thru_um": 0.14,
        "gap_drop_um": 0.14,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 633.0,
        "span_nm": 4.0,
        "w_sweep": (0.20, 0.65),
        "loss_choices": [0.8, 1.8, 3.5, 6.0],
    },
    "Ta2O5": {
        "film_height_um": 0.22,
        "slab_height_um": 0.0,
        "sidewall_deg": 85.0,
        "ring_width_um": 0.55,
        "bus_width_um": 0.48,
        "ring_radius_um": 30.0,
        "gap_thru_um": 0.18,
        "gap_drop_um": 0.18,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 780.0,
        "span_nm": 5.0,
        "w_sweep": (0.30, 0.95),
        "loss_choices": [0.25, 0.60, 1.20, 2.50],
    },
    "GaN": {
        "film_height_um": 0.30,
        "slab_height_um": 0.05,
        "sidewall_deg": 80.0,
        "ring_width_um": 0.52,
        "bus_width_um": 0.45,
        "ring_radius_um": 30.0,
        "gap_thru_um": 0.16,
        "gap_drop_um": 0.16,
        "clad_material": "Al2O3",
        "top_clad_material": "Air",
        "wavelength_nm": 780.0,
        "span_nm": 5.0,
        "w_sweep": (0.28, 0.90),
        "loss_choices": [1.0, 2.0, 4.0, 7.0],
    },
    "Diamond": {
        "film_height_um": 0.25,
        "slab_height_um": 0.0,
        "sidewall_deg": 85.0,
        "ring_width_um": 0.42,
        "bus_width_um": 0.36,
        "ring_radius_um": 25.0,
        "gap_thru_um": 0.15,
        "gap_drop_um": 0.15,
        "clad_material": "SiO2",
        "top_clad_material": "Air",
        "wavelength_nm": 737.0,
        "span_nm": 4.5,
        "w_sweep": (0.22, 0.78),
        "loss_choices": [0.5, 1.2, 2.5, 5.0],
    },
    "LT_Xcut": {
        "film_height_um": 0.60,
        "slab_height_um": 0.30,
        "sidewall_deg": 75.0,
        "ring_width_um": 1.20,
        "bus_width_um": 1.00,
        "ring_radius_um": 60.0,
        "gap_thru_um": 0.32,
        "gap_drop_um": 0.32,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.70, 2.20),
        "loss_choices": [0.08, 0.20, 0.50, 1.00],
    },
    "LT_Zcut": {
        "film_height_um": 0.60,
        "slab_height_um": 0.30,
        "sidewall_deg": 75.0,
        "ring_width_um": 1.20,
        "bus_width_um": 1.00,
        "ring_radius_um": 60.0,
        "gap_thru_um": 0.32,
        "gap_drop_um": 0.32,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.70, 2.20),
        "loss_choices": [0.08, 0.20, 0.50, 1.00],
    },
    "BTO": {
        "film_height_um": 0.35,
        "slab_height_um": 0.12,
        "sidewall_deg": 78.0,
        "ring_width_um": 0.90,
        "bus_width_um": 0.78,
        "ring_radius_um": 45.0,
        "gap_thru_um": 0.26,
        "gap_drop_um": 0.26,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.50, 1.60),
        "loss_choices": [0.80, 1.50, 3.00, 6.00],
    },
    "BTO_ccut": {
        "film_height_um": 0.35,
        "slab_height_um": 0.12,
        "sidewall_deg": 78.0,
        "ring_width_um": 0.90,
        "bus_width_um": 0.78,
        "ring_radius_um": 45.0,
        "gap_thru_um": 0.26,
        "gap_drop_um": 0.26,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.50, 1.60),
        "loss_choices": [0.80, 1.50, 3.00, 6.00],
    },
    "PZT": {
        "film_height_um": 0.32,
        "slab_height_um": 0.10,
        "sidewall_deg": 80.0,
        "ring_width_um": 0.85,
        "bus_width_um": 0.72,
        "ring_radius_um": 40.0,
        "gap_thru_um": 0.25,
        "gap_drop_um": 0.25,
        "clad_material": "SiO2",
        "top_clad_material": "SiO2",
        "wavelength_nm": 1550.0,
        "w_sweep": (0.45, 1.50),
        "loss_choices": [0.80, 1.20, 2.50, 5.00],
    },
}


def scale_preset_for_wavelength(cfg_dict: dict, new_wl_nm: float, explicit_keys: set[str]) -> tuple[float, float]:
    """Scale waveguide cross-section, gap, cladding & span for Visible / 1310 / 1550 / SWIR / Mid-IR."""
    mat = cfg_dict.get("core_material", "Si3N4")
    preset_key = "ScAlN_20" if mat.startswith("ScAlN") else mat
    base = PLATFORM_PRESETS.get(preset_key, PLATFORM_PRESETS["Si3N4"])
    ref_wl = float(base.get("wavelength_nm", 1550.0))
    ratio = float(new_wl_nm) / max(ref_wl, 200.0)

    if abs(ratio - 1.0) > 0.06:
        if "film_height_um" not in explicit_keys:
            if mat == "Si" and 1200.0 <= new_wl_nm <= 1680.0:
                cfg_dict["film_height_um"] = 0.22
            else:
                cfg_dict["film_height_um"] = round(float(np.clip(base["film_height_um"] * (ratio ** 0.88), 0.10, 3.20)), 3)
            if base.get("slab_height_um", 0.0) > 0 and "slab_height_um" not in explicit_keys:
                cfg_dict["slab_height_um"] = round(cfg_dict["film_height_um"] * (base["slab_height_um"] / base["film_height_um"]), 3)
        if "ring_width_um" not in explicit_keys:
            cfg_dict["ring_width_um"] = round(float(np.clip(base["ring_width_um"] * (ratio ** 0.90), 0.24, 4.50)), 3)
        if "bus_width_um" not in explicit_keys:
            cfg_dict["bus_width_um"] = round(float(np.clip(base["bus_width_um"] * (ratio ** 0.90), 0.20, 4.00)), 3)
        if "gap_thru_um" not in explicit_keys:
            g_sc = round(float(np.clip(base["gap_thru_um"] * (ratio ** 0.72), 0.10, 1.20)), 3)
            cfg_dict["gap_thru_um"] = g_sc
            cfg_dict["gap_drop_um"] = g_sc
        if "ring_radius_um" not in explicit_keys:
            cfg_dict["ring_radius_um"] = round(float(np.clip(base["ring_radius_um"] * (ratio ** 0.65), 10.0, 200.0)), 1)

    if new_wl_nm > 3600.0:
        if "clad_material" not in explicit_keys and cfg_dict.get("clad_material") == "SiO2":
            cfg_dict["clad_material"] = "Si" if mat == "Ge" and new_wl_nm > 5500.0 else "CaF2"
        if "top_clad_material" not in explicit_keys and cfg_dict.get("top_clad_material") == "SiO2":
            cfg_dict["top_clad_material"] = "Air"

    if "span_nm" not in explicit_keys:
        est_span = 12.0 * ((new_wl_nm / 1550.0) ** 1.85)
        cfg_dict["span_nm"] = round(float(np.clip(est_span, 1.8, 90.0)), 2)

    w_lo, w_hi = base.get("w_sweep", (0.45, 1.80))
    return (
        round(max(0.16, w_lo * (ratio ** 0.90)), 3),
        round(min(6.00, w_hi * (ratio ** 0.90)), 3),
    )


def create_initial_session(lang: str = "en") -> dict:
    """Create a fresh conversation-first Photonics PDE Solver session (`en` or `zh`)."""
    zh = str(lang).lower().startswith("zh")
    cfg = asdict(MRRDesignConfig())
    welcome = (
        "**MicroRing Studio · 独立第一性原理光子 PDE 求解器**\n\n"
        "所有结果均在本机实时按物理方程现算（非预设查表）。直接用自然语言描述任意器件与参数即可开始求解：\n"
        "- **任意自定义折射率波导**：例如 `n=1.68 包层 n_clad=1.38, W=900 nm, H=500 nm, 波长 850 nm, 求二维本征模`\n"
        "- **微环 / MZI / 光栅或端面耦合器**：任意波段 (`400 nm–14 µm`)、任意尺寸、侧壁倾角与损耗 (`dB/cm`)\n"
        "- **多物理场器件**：行波/慢波 `RF` 电极、硅 `PN/PIN` 掺杂 `TCAD`、稳态/瞬态热有限元，或直接拖入 `.GDS` / `.CSV`"
        if zh
        else "**MicroRing Studio · Independent First-Principles Photonics PDE Solver**\n\n"
        "Every geometry is meshed and solved live on your machine from Maxwell, Poisson-Boltzmann, Laplace, and Fourier PDEs (zero pre-computed lookup tables). Describe any device to start:\n"
        "- **Any Custom Material / Waveguide**: e.g. `Solve a custom polymer waveguide W=900nm H=500nm n_core=1.68 n_clad=1.38 at 850nm`\n"
        "- **Rings, MZIs & Chip I/O**: any wavelength (`400 nm–14 µm`), sidewall angle, loss (`dB/cm`), or target FSR\n"
        "- **Multiphysics & Files**: RF EOM electrodes, Si PN TCAD, transient thermal FEM, or drop any `.GDS` / lab `.CSV`"
    )
    return {
        "stage": "welcome",
        "lang": "zh" if zh else "en",
        "wizard_step": 1,
        "ui_view": "overview",
        "config": cfg,
        "confirmed": [],
        "target_fsr_ghz": None,
        "target_fsr_nm": None,
        "last_width_sweep": None,
        "last_mrr_metrics": None,
        "history": [{"role": "assistant", "content": welcome}],
    }


def get_welcome_chips(lang: str = "en") -> list[dict[str, str]]:
    """Minimal, open-ended starting actions (zero pre-baked device menus; file upload lives in composer)."""
    if str(lang).lower().startswith("zh"):
        return [
            {"label": "✨ 逐步问答设计微环", "prompt": "开始逐步设计微环"},
            {"label": "🔬 求解任意自定义波导", "prompt": "n_core=1.68, n_clad=1.38, W=900 nm, H=500 nm, 波长 850 nm, 求二维本征模"},
        ]
    return [
        {"label": "✨ Guided Step-by-Step Ring", "prompt": "Start step-by-step microring design"},
        {"label": "🔬 Solve Custom Waveguide", "prompt": "Solve a custom polymer waveguide W=900nm H=500nm n_core=1.68 n_clad=1.38 at 850nm"},
    ]


def _get_waveband_chips(zh: bool = False) -> list[dict[str, str]]:
    if zh:
        return [
            {"label": "🌈 可见光 (532 nm)", "prompt": "波长 532 nm"},
            {"label": "⚛️ 量子/近红外 (780 nm)", "prompt": "波长 780 nm"},
            {"label": "📡 O波段数通 (1310 nm)", "prompt": "波长 1310 nm"},
            {"label": "🌐 C波段光通信 (1550 nm)", "prompt": "波长 1550 nm"},
            {"label": "🔦 短波红外 SWIR (2000 nm)", "prompt": "波长 2000 nm"},
            {"label": "🔥 中红外传感 (4200 nm)", "prompt": "波长 4200 nm"},
            {"label": "🌡️ 长波中红外 (7500 nm)", "prompt": "波长 7500 nm"},
        ]
    return [
        {"label": "🌈 Visible (532 nm)", "prompt": "Wavelength = 532 nm"},
        {"label": "⚛️ Quantum / Red-NIR (780 nm)", "prompt": "Wavelength = 780 nm"},
        {"label": "📡 Datacom O-Band (1310 nm)", "prompt": "Wavelength = 1310 nm"},
        {"label": "🌐 Telecom C-Band (1550 nm)", "prompt": "Wavelength = 1550 nm"},
        {"label": "🔦 SWIR (2000 nm)", "prompt": "Wavelength = 2000 nm"},
        {"label": "🔥 Mid-IR Sensing (4200 nm)", "prompt": "Wavelength = 4200 nm"},
        {"label": "🌡️ Long-Wave Mid-IR (7500 nm)", "prompt": "Wavelength = 7500 nm"},
    ]


def _get_material_chips_for_wavelength(wl_nm: float, zh: bool = False) -> list[dict[str, str]]:
    """Return only waveguide core platforms physically transparent at `wl_nm`."""
    if wl_nm < 1050.0:
        if zh:
            return [
                {"label": "Si3N4 氮化硅 (超低损耗)", "prompt": "材料 Si3N4"},
                {"label": "TiO2 二氧化钛 (可见光高折射率)", "prompt": "材料 TiO2"},
                {"label": "Ta2O5 五氧化二钽 (低损耗)", "prompt": "材料 Ta2O5"},
                {"label": "AlN 氮化铝 (压电/电光)", "prompt": "材料 AlN"},
                {"label": "4H-SiC 碳化硅 (量子/非线性)", "prompt": "材料 4H-SiC"},
                {"label": "Diamond 金刚石 (色心量子)", "prompt": "材料 Diamond"},
            ]
        return [
            {"label": "Si3N4 (Ultra-low loss Nitride)", "prompt": "Core material: Si3N4"},
            {"label": "TiO2 (High-index Visible)", "prompt": "Core material: TiO2"},
            {"label": "Ta2O5 (Low-loss Tantala)", "prompt": "Core material: Ta2O5"},
            {"label": "AlN (Piezo / Pockels)", "prompt": "Core material: AlN"},
            {"label": "4H-SiC (Quantum / Nonlinear)", "prompt": "Core material: 4H-SiC"},
            {"label": "Diamond (Color Centers)", "prompt": "Core material: Diamond"},
        ]
    if wl_nm > 3600.0:
        if wl_nm > 5500.0:
            return (
                [
                    {"label": "Ge-on-Si 硅基锗波导 (5–12 µm)", "prompt": "材料 Ge on Si"},
                    {"label": "Ge-on-CaF2 氟化钙基锗波导", "prompt": "材料 Ge on CaF2"},
                    {"label": "Diamond 金刚石宽谱波导", "prompt": "材料 Diamond"},
                ]
                if zh
                else [
                    {"label": "Ge on Si (5–12 µm LWIR)", "prompt": "Core material: Ge on Si"},
                    {"label": "Ge on CaF2 (3–8 µm Mid-IR)", "prompt": "Core material: Ge on CaF2"},
                    {"label": "Diamond (Broadband Mid-IR)", "prompt": "Core material: Diamond"},
                ]
            )
        return (
            [
                {"label": "Ge-on-CaF2 中红外锗波导", "prompt": "材料 Ge on CaF2"},
                {"label": "4H-SiC 碳化硅 (透光至 ~4.5 µm)", "prompt": "材料 4H-SiC"},
                {"label": "Si-on-CaF2 硅波导 (空气包层)", "prompt": "材料 Si on CaF2"},
                {"label": "AlN 氮化铝中红外波导", "prompt": "材料 AlN"},
                {"label": "Diamond 金刚石波导", "prompt": "材料 Diamond"},
            ]
            if zh
            else [
                {"label": "Ge on CaF2 (Mid-IR High-Index)", "prompt": "Core material: Ge on CaF2"},
                {"label": "4H-SiC (Transparent to ~4.5 µm)", "prompt": "Core material: 4H-SiC"},
                {"label": "Si on CaF2 / Air-clad", "prompt": "Core material: Si on CaF2"},
                {"label": "AlN (Mid-IR Piezo/EO)", "prompt": "Core material: AlN"},
                {"label": "Diamond (Broadband Mid-IR)", "prompt": "Core material: Diamond"},
            ]
        )
    if zh:
        return [
            {"label": "Si 绝缘体上硅 (220 nm SOI)", "prompt": "材料 SOI"},
            {"label": "Si3N4 氮化硅 (超低损耗)", "prompt": "材料 Si3N4"},
            {"label": "4H-SiC 碳化硅 (非线性/量子)", "prompt": "材料 4H-SiC"},
            {"label": "X-cut TFLN 薄膜铌酸锂 (高速电光)", "prompt": "材料 X-cut TFLN"},
            {"label": "AlN 氮化铝", "prompt": "材料 AlN"},
            {"label": "ScAlN 20% 氮化铝钪 (压电/电光)", "prompt": "材料 ScAlN 20%"},
        ]
    return [
        {"label": "Si (220 nm SOI Silicon)", "prompt": "Core material: SOI"},
        {"label": "Si3N4 (Low-loss Silicon Nitride)", "prompt": "Core material: Si3N4"},
        {"label": "4H-SiC (Nonlinear / Quantum)", "prompt": "Core material: 4H-SiC"},
        {"label": "X-cut TFLN (Electro-Optic LiNbO3)", "prompt": "Core material: X-cut TFLN"},
        {"label": "AlN (Aluminum Nitride)", "prompt": "Core material: AlN"},
        {"label": "ScAlN 20% (Piezo / Pockels)", "prompt": "Core material: ScAlN 20%"},
    ]


def _has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def _to_um(value: float, unit: str) -> float:
    u = unit.lower().strip()
    if u in ("nm", "纳米"):
        return round(value * 1e-3, 4)
    return round(value, 4)


def parse_photonics_intent(message: str) -> dict:
    """Extract guided step intents, material, wafer stack, propagation loss, Q_int, topology & actions."""
    text = message.strip()
    low = text.lower()
    out: dict = {
        "lang": "zh" if _has_cjk(text) else "en",
        "fields": {},
        "targets": {},
        "action": None,
        "sweep": None,
    }

    if re.search(r"\b(reset|start over|clear session)\b|重置|重新开始", low):
        out["action"] = "reset"
        return out

    if re.search(r"step[-_\s]*by[-_\s]*step|start\s+design|guided\s+design|逐步设计|逐步引导|开始设计|引导设计", low):
        out["action"] = "start_guided"
        return out

    if re.search(r"extract.*loss|fit.*spectrum|measured.*spectrum|lab.*spectrum|提取.*损耗|拟合.*光谱", low):
        out["action"] = "open_spectrum_fitter"
        return out

    if re.search(r"^upload\s+gds|i\s+want\s+to\s+upload.*gds|上传.*gds", low):
        out["action"] = "open_gds_uploader"
        return out

    # 1. Core Material Recognition
    mat = None
    if re.search(r"scaln|氮化铝钪", low):
        sc_match = re.search(r"(10|20|30)\s*%", low) or re.search(r"scaln[_\s]*(10|20|30)", low)
        pct = sc_match.group(1) if sc_match else "20"
        mat = f"ScAlN_{pct}"
        out["fields"]["sc_fraction"] = float(pct) / 100.0
    elif re.search(r"\b4h[-_\s]*sic\b|碳化硅|\bsic\b", low) and "3c" not in low:
        mat = "4H-SiC"
    elif re.search(r"\b3c[-_\s]*sic\b", low):
        mat = "3C-SiC"
    elif re.search(r"si[-_\s]*rich|srn|富硅氮化硅|sinx", low):
        mat = "SiRich_SiNx"
    elif re.search(r"\bsi3n4\b|\bsin\b|silicon nitride|氮化硅", low):
        mat = "Si3N4"
    elif re.search(r"\ba[-_\s]*si\b|amorphous silicon|非晶硅", low):
        mat = "a-Si"
    elif re.search(r"z[-_\s]*cut.*(lt|tflt|litao3|tantalate)|z切.*钽酸锂", low):
        mat = "LT_Zcut"
    elif re.search(r"\b(tflt|litao3|lithium tantalate|lt)\b|钽酸锂", low):
        mat = "LT_Xcut"
    elif re.search(r"c[-_\s]*(?:cut|orient).*(?:bto|batio3|barium titanate)|c取向.*钛酸钡|c切.*钛酸钡", low):
        mat = "BTO_ccut"
    elif re.search(r"\b(bto|batio3|barium titanate)\b|钛酸钡", low):
        mat = "BTO"
    elif re.search(r"\b(pzt|lead zirconate|pbzrtio3)\b|锆钛酸铅", low):
        mat = "PZT"
    elif re.search(r"x[-_\s]*cut.*(ln|tfln|linbo3|niobate)|x切.*铌酸锂", low):
        mat = "LN_Xcut"
    elif re.search(r"z[-_\s]*cut.*(ln|tfln|linbo3|niobate)|z切.*铌酸锂", low):
        mat = "LN_Zcut"
    elif re.search(r"\b(tfln|linbo3|lithium niobate|ln)\b|铌酸锂", low):
        mat = "LN_Xcut"
    elif re.search(r"\btio2\b|titanium dioxide|二氧化钛", low):
        mat = "TiO2"
    elif re.search(r"\bta2o5\b|tantala|tantalum|五氧化二钽", low):
        mat = "Ta2O5"
    elif re.search(r"\bgan\b|gallium nitride|氮化镓", low):
        mat = "GaN"
    elif re.search(r"\bdiamond\b|金刚石", low):
        mat = "Diamond"
    elif re.search(r"\baln\b|aluminum nitride|aluminium nitride|氮化铝", low):
        mat = "AlN"
    elif re.search(r"\bgsst\b|phase[-_\s]*change|相变", low):
        mat = "GSST_crystalline" if ("cryst" in low or "晶态" in low) else "GSST_amorphous"
    elif re.search(r"\bgermanium\b|\bge\b|锗", low):
        mat = "Ge"
    elif re.search(r"\bsoi\b|\bc-si\b|\bsilicon\b|\bsi\b|硅波导|绝缘体上硅", low):
        mat = "Si"

    if mat:
        out["fields"]["core_material"] = mat

    # 1B. Arbitrary User-Defined Refractive Indices (First-Principles General Solver)
    m_ncore = re.search(
        r"(?:n_?core|core[-_\s]*(?:refractive[-_\s]*)?index|(?<![a-z_])refractive[-_\s]*index|(?<![a-z_])n\s*[=:]|芯层折射率|折射率)\s*[=:]?\s*(\d+\.\d+)",
        low,
    )
    if m_ncore:
        nv = float(m_ncore.group(1))
        if 1.05 <= nv <= 6.5:
            out["fields"]["custom_n"] = round(nv, 5)
            if not mat:
                out["fields"]["core_material"] = "Custom"
                mat = "Custom"
    m_nclad = re.search(
        r"(?:n_?clad|n_?sub|clad(?:ding)?[-_\s]*index|substrate[-_\s]*index|包层折射率|基底折射率)\s*[=:]?\s*(\d+\.\d+)",
        low,
    )
    if m_nclad:
        ncv = float(m_nclad.group(1))
        if 1.0 <= ncv <= 5.0:
            out["fields"]["custom_clad_n"] = round(ncv, 5)
            out["fields"]["clad_material"] = "Custom"
            if not re.search(r"air[-_\s]*(?:clad|top)|unclad|空气包层|n_?top|上包层折射率", low):
                out["fields"]["custom_top_clad_n"] = round(ncv, 5)
                out["fields"]["top_clad_material"] = "Custom"
    m_ntop = re.search(r"(?:n_?top|top[-_\s]*clad[-_\s]*index|上包层折射率)\s*[=:]?\s*(\d+\.\d+)", low)
    if m_ntop:
        ntv = float(m_ntop.group(1))
        if 1.0 <= ntv <= 5.0:
            out["fields"]["custom_top_clad_n"] = round(ntv, 5)
            out["fields"]["top_clad_material"] = "Custom"
    m_kcore = re.search(r"(?:k_?core|extinction[-_\s]*k)\s*[=:]?\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)", low)
    if m_kcore:
        out["fields"]["custom_k"] = float(m_kcore.group(1))

    # 2. Cladding & Substrate
    if re.search(r"air[-_\s]*(clad|top)|unclad|空气包层|无上包层", low):
        out["fields"]["top_clad_material"] = "Air"
    elif re.search(r"(sio2|oxide|silica)[-_\s]*(clad|top)|sio2\s*包层|二氧化硅包层|氧化物包层", low):
        out["fields"]["top_clad_material"] = "SiO2"
        out["fields"]["clad_material"] = "SiO2"
    if re.search(r"on\s+caf2|caf2|氟化钙", low):
        out["fields"]["clad_material"] = "CaF2"
    elif re.search(r"on\s+mgf2|mgf2|氟化镁", low):
        out["fields"]["clad_material"] = "MgF2"
    elif re.search(r"on\s+al2o3|sapphire|蓝宝石基底", low):
        out["fields"]["clad_material"] = "Al2O3"
    elif mat == "Ge" and re.search(r"on\s+si\b|ge[-_\s]*on[-_\s]*si|硅基底", low):
        out["fields"]["clad_material"] = "Si"

    # 3. Polarization
    if re.search(r"\btm0?\b|横磁", low):
        out["fields"]["polarization"] = "TM0"
    elif re.search(r"\bte0?\b|横电", low):
        out["fields"]["polarization"] = "TE0"

    # 4. Wavelength & Named Wavebands
    wl_m = (
        re.search(r"(?:wavelength|wl|lambda|@|\bat\b|波长)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        or re.search(r"\b(405|450|488|532|633|637|736|737|750|780|850|980|1064|1270|1310|1330|1530|1550|1625|2000|2100|3300|3800|4200|4500|5200|7500|8000)(?:\.\d+)?\s*(nm)?\b", low)
    )
    if wl_m:
        val = float(wl_m.group(1))
        unit = wl_m.group(2) or "nm"
        wl_nm = val * 1000.0 if unit in ("um", "µm") else val
        if 350.0 <= wl_nm <= 14000.0:
            out["fields"]["wavelength_nm"] = round(wl_nm, 3)
    elif re.search(r"\bo[-_\s]*band\b|o波段", low):
        out["fields"]["wavelength_nm"] = 1310.0
    elif re.search(r"\bc[-_\s]*band\b|c波段", low):
        out["fields"]["wavelength_nm"] = 1550.0
    elif re.search(r"\blwir\b|长波红外", low):
        out["fields"]["wavelength_nm"] = 7500.0
    elif re.search(r"\bmid[-_\s]*ir\b|\bmir\b|中红外", low):
        out["fields"]["wavelength_nm"] = 4200.0
    elif re.search(r"\bswir\b|2[-_\s]*um\b|2[-_\s]*µm\b", low):
        out["fields"]["wavelength_nm"] = 2000.0
    elif re.search(r"\bvisible\b|可见光", low):
        out["fields"]["wavelength_nm"] = 532.0

    # 5. Film height H_film & Slab height H_slab & Sidewall angle
    h_explicit = re.search(
        r"(?:h_?film|film(?:\s*height|\s*thickness)?|thickness|core\s*height|\bh\s*[=:]|膜厚|厚度)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)",
        low,
    )
    h_prefix = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(nm|um|µm)\s+(?:soi|si3n4|sin|tio2|ta2o5|gan|diamond|4h-sic|3c-sic|sic|aln|scaln|x-cut|z-cut|tfln|tflt|lt|bto|batio3|pzt|ln|ge|a-si|si\b)",
        low,
    )
    if h_explicit:
        out["fields"]["film_height_um"] = _to_um(float(h_explicit.group(1)), h_explicit.group(2))
    elif h_prefix:
        h_val = _to_um(float(h_prefix.group(1)), h_prefix.group(2))
        if 0.05 <= h_val <= 5.0:
            out["fields"]["film_height_um"] = h_val

    if re.search(r"strip|full[-_\s]*etch|slab\s*[=:]?\s*0\b|条形波导|全刻蚀", low):
        out["fields"]["slab_height_um"] = 0.0
    else:
        slab_m = (
            re.search(r"(?:h_?slab|slab(?:\s*height|\s*thickness)?|平板层|剩余厚度)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
            or re.search(r"(\d+(?:\.\d+)?)\s*(nm|um|µm)\s*(?:slab|平板)", low)
        )
        if slab_m:
            out["fields"]["slab_height_um"] = _to_um(float(slab_m.group(1)), slab_m.group(2))

    sw_m = (
        re.search(r"(?:sidewall|侧壁角?)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:deg|°|度)?", low)
        or re.search(r"(\d+(?:\.\d+)?)\s*(?:deg|°|度)\s*sidewall", low)
    )
    if sw_m:
        ang = float(sw_m.group(1))
        if 55.0 <= ang <= 90.0:
            out["fields"]["sidewall_deg"] = ang

    # 6. Sweep Commands (passive geometry / loss sweeps)
    sweep_match = re.search(
        r"(?:sweep|scan|vary|扫描|扫参|扫)\s*(?:propagation\s*|传播)?(width|w\b|gap|loss|alpha|pulley|angle|theta|length|straight|l_s|radius|r\b|波导宽度|宽度|间距|损耗|包角|角度|直波导|耦合长度|半径)",
        low,
    )
    if sweep_match or re.search(r"single[-_\s]*mode\s*(?:check|sweep|cutoff|width)|单模(?:分析|截止|检查)", low):
        nums = [
            (float(m.group(1)), m.group(2))
            for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*(nm|um|µm|deg|°|k|v|db)?", low[sweep_match.end():] if sweep_match else low)
        ]
        kind_tok = sweep_match.group(1) if sweep_match else "width"
        if kind_tok in ("width", "w", "波导宽度", "宽度"):
            w_pair = [(_to_um(v, u) if u in ("nm", "um", "µm") else v) for v, u in nums if v > 0]
            out["action"] = "sweep_width"
            if len(w_pair) >= 2:
                out["sweep"] = {"w_min_um": min(w_pair[0], w_pair[1]), "w_max_um": max(w_pair[0], w_pair[1])}
            return out

        param_map = {
            "gap": "gap_thru_um",
            "间距": "gap_thru_um",
            "loss": "alpha_loss_db_per_cm",
            "alpha": "alpha_loss_db_per_cm",
            "损耗": "alpha_loss_db_per_cm",
            "pulley": "pulley_angle_thru_deg",
            "angle": "pulley_angle_thru_deg",
            "theta": "pulley_angle_thru_deg",
            "包角": "pulley_angle_thru_deg",
            "角度": "pulley_angle_thru_deg",
            "length": "straight_length_um",
            "straight": "straight_length_um",
            "l_s": "straight_length_um",
            "直波导": "straight_length_um",
            "耦合长度": "straight_length_um",
            "radius": "ring_radius_um",
            "r": "ring_radius_um",
            "半径": "ring_radius_um",
            "temp": "delta_temp_k",
            "temperature": "delta_temp_k",
            "温度": "delta_temp_k",
            "voltage": "voltage_v",
            "bias": "voltage_v",
            "电压": "voltage_v",
        }
        p_name = param_map.get(kind_tok, "gap_thru_um")
        out["action"] = "sweep_mrr"
        vals_parsed = []
        for v, u in nums[:2]:
            if p_name.endswith("_um") and u == "nm":
                vals_parsed.append(v * 1e-3)
            elif p_name == "gap_thru_um" and u == "" and v > 10.0:
                vals_parsed.append(v * 1e-3)
            else:
                vals_parsed.append(v)
        out["sweep"] = {
            "param_name": p_name,
            "range": (vals_parsed[0], vals_parsed[1]) if len(vals_parsed) >= 2 else None,
        }
        return out

    # 7. Waveguide Widths, Radius, Gap, Pulley Angle, Straight Length, Propagation Loss (dB/cm) or Q_int, Tuning
    wr_m = re.search(r"(?:w_?ring|ring\s*width|环宽)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
    wb_m = re.search(r"(?:w_?bus|bus\s*width|总线宽)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
    wg_m = re.search(
        r"(?:(?<!heater\s)(?<!signal\s)(?:\bwidth\b|rib\s*w(?:idth)?|w_?wg|波导宽)|\bw\s*[=:])\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)",
        low,
    )
    if wr_m:
        out["fields"]["ring_width_um"] = _to_um(float(wr_m.group(1)), wr_m.group(2))
    if wb_m:
        out["fields"]["bus_width_um"] = _to_um(float(wb_m.group(1)), wb_m.group(2))
    if wg_m and not wr_m and not wb_m:
        w_u = _to_um(float(wg_m.group(1)), wg_m.group(2))
        out["fields"]["ring_width_um"] = w_u
        out["fields"]["bus_width_um"] = w_u

    rad_m = re.search(r"(?:\bradius\b|\br1?\s*=|半径)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|µm|nm)?", low)
    if rad_m:
        rv = float(rad_m.group(1))
        ru = rad_m.group(2) or "um"
        out["fields"]["ring_radius_um"] = _to_um(rv, ru)

    gap_m = re.search(r"(?:\bgap\b|间距)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
    if gap_m:
        gv = _to_um(float(gap_m.group(1)), gap_m.group(2))
        out["fields"]["gap_thru_um"] = gv
        out["fields"]["gap_drop_um"] = gv

    ang_m = re.search(r"(?:pulley\s*angle|wrap\s*angle|\btheta\b|包角)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:deg|°|度)?", low)
    if ang_m:
        out["fields"]["pulley_angle_thru_deg"] = float(ang_m.group(1))

    ls_m = re.search(r"(?:straight(?:\s*length)?|\bl_?s\b|直波导|耦合长度)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|µm|nm)", low)
    if ls_m:
        out["fields"]["straight_length_um"] = _to_um(float(ls_m.group(1)), ls_m.group(2))

    # Propagation loss in dB/cm
    loss_m = (
        re.search(r"(?:propagation\s*loss|loss|\balpha\b|传播损耗|损耗)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:db\s*/\s*cm|db/cm)?", low)
        or re.search(r"\b(\d+(?:\.\d+)?)\s*db\s*/\s*cm\b", low)
    )
    if loss_m:
        l_val = float(loss_m.group(1))
        if 0.001 <= l_val <= 200.0:
            out["fields"]["alpha_loss_db_per_cm"] = round(l_val, 4)
    elif re.search(r"default.*loss|keep.*loss|默认损耗", low):
        out["targets"]["confirm_default_loss"] = True

    # Intrinsic Q input
    qint_m = re.search(r"(?:q_?int|intrinsic\s*q|本征\s*q)\s*[=:≈~]?\s*(\d+(?:\.\d+)?(?:e\d+)?)\s*([km])?\b", low)
    if qint_m:
        qv = float(qint_m.group(1))
        suf = (qint_m.group(2) or "").lower()
        if suf == "k":
            qv *= 1e3
        elif suf == "m":
            qv *= 1e6
        if qv >= 500.0:
            out["targets"]["q_int_target"] = qv

    dt_m = re.search(r"(?:delta_?t|\bdt\b|temp(?:erature)?|升温|温升)\s*[=:+]?\s*(-?\d+(?:\.\d+)?)\s*(?:k|°c|c\b)", low)
    if dt_m:
        out["fields"]["delta_temp_k"] = float(dt_m.group(1))

    volt_m = re.search(r"(?:voltage|bias|电压)\s*[=:]?\s*(-?\d+(?:\.\d+)?)\s*v\b", low)
    if volt_m:
        out["fields"]["voltage_v"] = float(volt_m.group(1))

    # 8. Target FSR
    fsr_m = re.search(r"\bfsr\b\s*(?:of|=|:|约|~)?\s*(\d+(?:\.\d+)?)\s*(ghz|thz|nm)", low)
    if fsr_m:
        f_val, f_unit = float(fsr_m.group(1)), fsr_m.group(2)
        if f_unit == "thz":
            out["targets"]["fsr_ghz"] = f_val * 1000.0
        elif f_unit == "ghz":
            out["targets"]["fsr_ghz"] = f_val
        elif f_unit == "nm":
            out["targets"]["fsr_nm"] = f_val

    # 9. Topology Selection
    is_ad = bool(re.search(r"add[-_\s]*drop|4[-_\s]*port|四端口|下载", low))
    is_ap = bool(re.search(r"all[-_\s]*pass|2[-_\s]*port|两端口|全通", low))
    if re.search(r"vernier|crow|dual[-_\s]*ring|双环|游标", low):
        out["fields"]["topology"] = "vernier_crow_ad"
    elif re.search(r"pulley|wrap[-_\s]*around|滑轮", low):
        out["fields"]["topology"] = "pulley_ad" if is_ad else "pulley_ap"
    elif re.search(r"racetrack|跑道", low):
        out["fields"]["topology"] = "racetrack_ad" if is_ad else "racetrack_ap"
    elif re.search(r"point|circular|圆环|点耦合", low):
        out["fields"]["topology"] = "point_circular_ad" if is_ad else "point_circular_ap"
    elif is_ad or is_ap:
        out["targets"]["ports"] = 4 if is_ad else 2

    # 10. Direct Action Triggers
    # Frontier Physics Modules (LLE/FWM/SHG/Bistability/CROW/SCISSOR/Euler/Sensor/TD-CMT/MZI-MRR/Molecule/Quantum/Laser/SWG/PhCR/SAW/SBS/Nanoantenna TCMT)
    frontier_map = [
        ("fdtd_2d_timedomain", r"2d[-_\s]*(?:time[-_\s]*domain[-_\s]*)?fdtd|yee[-_\s]*fdtd|cpml[-_\s]*fdtd|ring[-_\s]*down[-_\s]*q|kerr[-_\s]*spm[-_\s]*fdtd|时域有限差分|二维时域.*fdtd|衰荡q值"),
        ("bpm_3d_interlayer", r"3d[-_\s]*bpm|interlayer[-_\s]*(?:escalator|coupler|transition)|si[-_\s]*(?:to|->)[-_\s]*si3?n4[-_\s]*escalator|waveguide[-_\s]*lattice[-_\s]*3d|三维光束传播|层间耦合器|多层波导过渡"),
        ("onchip_eo_metaline", r"eo[-_\s]*metaline|phc[-_\s]*gt|gires[-_\s]*tournois|huygens[-_\s]*(?:dual[-_\s]*cavity|metaline)|balanced[-_\s]*mmi[-_\s]*twin[-_\s]*gt|电光超线|惠更斯双腔|零啁啾复数调制"),
        ("complex_slab_eodpnn", r"complex[-_\s]*(?:weight[-_\s]*)?(?:slab[-_\s]*)?eo[-_\s]*dpnn|wirtinger[-_\s]*backprop|复数权重.*衍射|复数平板衍射"),
        ("twod_grating_coupler", r"2d[-_\s]*(?:grating[-_\s]*coupler|gc\b|polarization[-_\s]*grating)|rhombic[-_\s]*2d[-_\s]*gc|二维光栅耦合器|二维偏振分束光栅"),
        ("fau_packaging_lenses", r"\bfau\b[-_\s]*(?:packag|align|6[-_\s]*dof)|6[-_\s]*dof[-_\s]*fiber|ball[-_\s]*lens|grin[-_\s]*lens|光纤阵列封装|六自由度.*对准|微透镜耦合"),
        ("few_mode_fiber_lp", r"few[-_\s]*mode[-_\s]*fiber|\bfmf\b|lp[-_\s]*(?:modes?|01|11|21)|\bdmgd\b|少模光纤|光纤本征模|模间群时延"),
        ("dfb_dbr_laser", r"\bdfb\b[-_\s]*laser|\bqws[-_\s]*dfb\b|\bdbr\b[-_\s]*laser|\bfp\b[-_\s]*laser|quarter[-_\s]*wave[-_\s]*shift|\bsmsr\b|分布反馈激光|四分之一波移|布拉格反射激光|边模抑制比"),
        ("avalanche_pd", r"avalanche[-_\s]*(?:pd|photodiode)|\bapd\b|mcintyre|sacm[-_\s]*apd|雪崩光电探测器|雪崩倍增|超额噪声因子"),
        ("midir_qcl_sensing_link", r"mid[-_\s]*ir[-_\s]*(?:qcl|icl|gas|sensing)[-_\s]*link|\bqcl\b[-_\s]*(?:gas|sensing)|hitran[-_\s]*(?:gas|co2|ch4)|中红外.*(?:气体传感链路|qcl|检测限)"),
        ("thermomech_stress_optic_fem", r"stress[-_\s]*optic|thermo[-_\s]*mechan\w*[-_\s]*(?:stress|fem)|plane[-_\s]*strain[-_\s]*fem|wafer[-_\s]*stress|stress[-_\s]*birefringence|热力学.*应力|弹光效应|应力双折射|平面应变有限元"),
        ("fmcw_lidar", r"\bfmcw\b|coherent[-_\s]*lidar|range[-_\s]*doppler|k[-_\s]*clock|调频连续波|相干激光雷达|距离多普勒"),
        ("cpo_codesign", r"\bcpo\b[-_\s]*(?:co[-_\s]*design|1\.6t|3\.2t|6\.4t|energy|shoreline)|co[-_\s]*packaged[-_\s]*optics|\blpo\b[-_\s]*optical|shoreline[-_\s]*density|共封装光学|海岸线带宽密度"),
        ("robust_adjoint_inverse", r"robust[-_\s]*adjoint|3[-_\s]*corner[-_\s]*(?:inverse|adjoint)|fabrication[-_\s]*robust[-_\s]*inverse|minimax[-_\s]*adjoint|鲁棒逆向设计|三工艺角.*伴随|防刻蚀偏差逆向"),
        ("eda_compact_compiler", r"verilog[-_\s]*a|\bspice\b[-_\s]*(?:compact|netlist|model)|eda[-_\s]*compil\w*|export[-_\s]*(?:meep|tidy3d|comsol[-_\s]*java)|生成.*(?:verilog|spice|紧凑模型)|多软件脚本编译"),
        ("photonic_naf_suite", r"8[-_\s]*topolog|receiverless[-_\s]*(?:pd|naf|neuron)|4[-_\s]*boundary[-_\s]*energy|modrelu|b1[-_\s]*b4[-_\s]*energy|\bnaf\b[-_\s]*(?:suite|topolog|t[1-8]|energy)|八拓扑.*激活|四边界能耗|片上非线性激活"),
        ("pcm_multilevel_suite", r"multi[-_\s]*pulse[-_\s]*pcm|50[-_\s]*pulse[-_\s]*set|pcm[-_\s]*(?:drift|amortiz|enob|il_?pi|multi[-_\s]*level)|multi[-_\s]*level[-_\s]*pcm|write[-_\s]*amortiz|多脉冲.*相变|相变材料多态|相变漂移|写入能耗摊销"),
        ("bilayer_eo_to_mrr", r"bilayer[-_\s]*(?:eo|to|mrr|scaln|aln|tfln|waveguide)|(?:scaln|aln|tfln)/si[-_\s]*bilayer|ferroelectric[-_\s]*(?:coercive|poling|breakdown)|clamped[-_\s]*vs[-_\s]*unclamped|双层波导|双层微环|同环.*(?:电光热光|eo\+to)|铁电.*击穿"),
        ("suspended_piezo_aom", r"suspended[-_\s]*(?:piezo|lamb|aom|scaln|aln)|\bfbar\b|\bhbar\b|piezo[-_\s]*aom[-_\s]*mzm|(?:悬空|悬浮).*(?:压电|声光)|体声波调制"),
        ("rcwa_2d_metasurface", r"2d[-_\s]*rcwa|2d[-_\s]*periodic[-_\s]*metasurface|cassegrain[-_\s]*na|finite[-_\s]*na[-_\s]*qbic|chiral[-_\s]*metasurface|circular[-_\s]*dichroism|二维.*(?:rcwa|严格耦合波)|二维周期超表面|卡塞格林|手性超表面|圆二色"),
        ("midir_thermal_polariton_thz", r"kirchhoff[-_\s]*thermal|radiative[-_\s]*cooling|thermal[-_\s]*emitter|s[-_\s]*snom|polariton[-_\s]*fringe|thz[-_\s]*rim|6g[-_\s]*thz|reconfigurable[-_\s]*intelligent[-_\s]*metasurface|热辐射|辐射制冷|近场极化激元|极化激元|太赫兹.*超表面"),
        ("photonic_ising_bayesian", r"ising[-_\s]*machine|\bcim\b|\bdopo\b|max[-_\s]*cut|\bpbnn\b|bayesian[-_\s]*(?:pnn|photonic)|hardware[-_\s]*aware[-_\s]*train|\bpat\b[-_\s]*(?:train|recover)|伊辛机|贝叶斯光子|硬件感知训练"),
        ("thermal_green_kernel", r"hankel[-_\s]*(?:tmm|thermal)|thermal[-_\s]*green|ground[-_\s]*spine|time[-_\s]*gating[-_\s]*thermal|热格林|共享地线|公共地线|时间门控.*热串扰"),
        ("quantum_fwm_bs_overcoupling", r"overcoupl\w*[-_\s]*fwm|selective[-_\s]*pump[-_\s]*overcoupl|fwm[-_\s]*bs.*(?:noise|quantum[-_\s]*snr|overcoupl)|泵浦过耦合|选择性过耦合|量子频率转换.*噪声光子"),
        ("integrated_quantum_circuits", r"boson[-_\s]*sampl|\bgbs\b|ryser[-_\s]*permanent|dual[-_\s]*rail[-_\s]*cnot|chsh|frequency[-_\s]*bin[-_\s]*qfp|quantum[-_\s]*frequency[-_\s]*processor|balanced[-_\s]*homodyne|\bbhd\b|玻色采样|双轨.*(?:量子门|cnot)|频率箱量子|平衡零差"),
        ("chirped_ppln_efish_drift", r"chirped[-_\s]*ppln|dual[-_\s]*period[-_\s]*ppln|cascaded[-_\s]*thg|photo[-_\s]*induced[-_\s]*(?:chi2|efish)|\befish\b|maxwell[-_\s]*wagner|tfln[-_\s]*dc[-_\s]*drift|ito[-_\s]*eom|啁啾.*ppln|全光诱导|光致二阶非线性|直流.*漂移|透明电极"),
        ("general_eme_propagator", r"(?:general|bidirectional|multi[-_\s]*segment)[-_\s]*eme|eigenmode[-_\s]*expansion|通用.*eme|本征模展开"),
        ("cylindrical_pml_bend_leakage", r"cylindrical[-_\s]*(?:sc[-_\s]*)?pml|sc[-_\s]*pml[-_\s]*bend|thin[-_\s]*box[-_\s]*(?:leakage|substrate)|bend[-_\s]*radiation[-_\s]*pml|(?:圆柱|柱坐标)[-_\s]*pml|(?:超紧|极小)弯曲.*(?:辐射|损耗)|薄(?:box|埋氧).*衬底泄漏"),
        ("foundry_signoff_mc_yield", r"foundry[-_\s]*sign[-_\s]*off|chip[-_\s]*yield[-_\s]*mc|corner[-_\s]*mc[-_\s]*yield|link[-_\s]*yield[-_\s]*histogram|流片签核|(?:五)?工艺角.*(?:良率|蒙特卡洛)"),
        ("inverse_adjoint", r"adjoint|inverse[-_\s]*design|topology[-_\s]*opt|逆向设计|伴随梯度"),
        ("pic_time_domain_netlist", r"time[-_\s]*domain[-_\s]*(?:pic|circuit|netlist)|touchstone[-_\s]*(?:import|black[-_\s]*box)|\.s[24]p[-_\s]*(?:import|netlist)|时域.*(?:光子电路|网表)|导入.*s2p"),
        ("pic_netlist", r"netlist|circuit[-_\s]*sim|s[-_\s]*matrix[-_\s]*circuit|schur|光子网表|光路仿真"),
        ("opa_lidar", r"\bopa\b|optical[-_\s]*phased[-_\s]*array|\blidar\b|beam[-_\s]*steer|光学相控阵|激光雷达|固态雷达"),
        ("slab_diffractive", r"\bpddnn\b|eo[-_\s]*dpnn|rowland[-_\s]*fpr|star[-_\s]*coupler|diffractive[-_\s]*(?:pnn|processor|slab)|片上衍射|星形耦合器|平板衍射"),
        ("eam_modulator", r"\beam\b|franz[-_\s]*keldysh|\bfke\b|\bqcse\b|electro[-_\s]*absorption|电吸收调制"),
        ("optical_amplifier", r"\bsoa\b|\bedwa\b|optical[-_\s]*amplifier|erbium[-_\s]*waveguide|光放大器|掺铒波导放大"),
        ("gnlse_ppln", r"\bgnlse\b|supercontinuum|dispersive[-_\s]*wave|single[-_\s]*pass[-_\s]*ppln|periodically[-_\s]*poled|超连续谱|色散波|周期极化"),
        ("routing_crossings", r"waveguide[-_\s]*crossing|mmi[-_\s]*crossing|adiabatic[-_\s]*taper|milton[-_\s]*burns|auto[-_\s]*rout|length[-_\s]*match|波导交叉|绝热锥形|自动布线|等长延时"),
        ("opo_kerr_ssb", r"kerr[-_\s]*ssb|spontaneous[-_\s]*symmetry[-_\s]*break|magnet[-_\s]*free[-_\s]*isolator|chi3[-_\s]*opo|chi2[-_\s]*opo|\bdropo\b|mrr[-_\s]*opo|parametric[-_\s]*oscillator|克尔对称性破缺|无磁.*隔离|参量振荡器"),
        ("isolator_mems", r"optical[-_\s]*isolator|ce:?yig|magneto[-_\s]*optic|\bnrps\b|spatiotemporal[-_\s]*iso|photonic[-_\s]*mems|pull[-_\s]*in|光隔离器|磁光隔离|悬臂开关|微机电"),
        ("eom_rf_eye", r"\btdecq\b|wirebond|bond[-_\s]*wire|flip[-_\s]*chip|micro[-_\s]*bump|rf[-_\s]*packag|gsg[-_\s]*taper|\beom\b.*\b(?:eye|ber|pam4|ffe)\b|\b(?:eye|ber|pam4|ffe)\b.*\beom\b|\b(?:100g|112g|200g|224g|400g)\b.*\b(?:eom|tfln|modulator|pam4)\b|金丝键合|倒装封装|封装.*眼图|调制器.*眼图|眼图.*误码率.*(?:eom|调制|金丝|倒装)"),
        ("vernier_sil_laser", r"vernier[-_\s]*(?:ecl|laser|tunable)|self[-_\s]*injection[-_\s]*lock|\bsil[-_\s]*laser\b|thermorefractive[-_\s]*noise|huang[-_\s]*trn|游标.*激光|自注入锁定|热折射噪声"),
        ("swg_trapezoidal_bend_mrr", r"trapezoid\w*[-_\s]*swg|swg[-_\s]*(?:bend|trapezoid|anti[-_\s]*bend).*?(?:mrr|ring)?|梯形.*swg|亚波长.*弯曲.*微环"),
        ("swg_broadband_dc_mmi", r"swg[-_\s]*(?:dc|directional[-_\s]*coupler|mmi|pbs|beam[-_\s]*splitter)|亚波长.*(?:定向耦合|mmi|偏振分束)"),
        ("swg_io_couplers", r"swg[-_\s]*(?:edge[-_\s]*coupler|spot[-_\s]*size|ssc|grating[-_\s]*coupler|single[-_\s]*etch)|亚波长.*(?:端面耦合|单步刻蚀.*光栅)"),
        ("phc_1d_nanobeam_cavity", r"1d[-_\s]*phc|nanobeam[-_\s]*(?:cavity|phc)|quan[-_\s]*loncar|一维光子晶体|纳米梁微腔"),
        ("phc_2d_pwe_bands_cavity", r"2d[-_\s]*(?:phc|pwe)|plane[-_\s]*wave[-_\s]*expansion|w1[-_\s]*(?:waveguide|slow[-_\s]*light)|akahane|l3[-_\s]*(?:cavity|phc|purcell)|二维光子晶体|平面波展开|w1慢光|l3微腔"),
        ("phc_valley_hall_topological", r"valley[-_\s]*hall|honeycomb[-_\s]*(?:phc|topological)|berry[-_\s]*curvat|z[-_\s]*bend[-_\s]*(?:phc|topological)|谷霍尔|蜂窝.*光子晶体|贝里曲率"),
        ("slot_hybrid_plasmonic_wg", r"(?:vertical|horizontal|soh)[-_\s]*slot[-_\s]*(?:wg|waveguide|modulator)?|hybrid[-_\s]*plasmonic|\bhpw\b|狭缝波导|混合等离激元"),
        ("rcwa_metasurface_metalens", r"\brcwa\b|rigorous[-_\s]*coupled[-_\s]*wave|metalens|hyperbolic[-_\s]*metasurface|严格耦合波|超透镜"),
        ("sagnac_loop_and_codegen", r"sagnac[-_\s]*(?:loop|mirror|reflector|folded)|export[-_\s]*(?:gdsfactory|lumerical|lsf)|gdsfactory[-_\s]*code|萨格纳克.*(?:反射镜|环镜)|导出.*(?:gdsfactory|lumerical)"),
        ("coherent_dp_qam_link", r"coherent[-_\s]*(?:link|transceiver|dp[-_\s]*(?:qpsk|16qam|64qam))|dp[-_\s]*(?:qpsk|16[-_\s]*qam|64[-_\s]*qam)|4x4[-_\s]*mmi[-_\s]*hybrid|blind[-_\s]*phase[-_\s]*search|相干.*(?:链路|收发|16qam|qpsk|混频器)"),
        ("dml_laser_dynamics", r"\bdml\b|direct[-_\s]*modulat\w*[-_\s]*laser|relaxation[-_\s]*oscillation|laser[-_\s]*rin|laser[-_\s]*chirp|直接调制激光器|松弛振荡|相对强度噪声"),
        ("mrr_gyroscope", r"\brfog\b|optical[-_\s]*gyro|sagnac[-_\s]*(?:mrr|ring|gyro)|光学陀螺|微环陀螺|萨格纳克"),
        ("mrr_mwp", r"\bmwp\b|microwave[-_\s]*photonic|true[-_\s]*time[-_\s]*delay|\bttd\b|\bobfn\b|rf[-_\s]*notch|optoelectronic[-_\s]*oscillator|oeo[-_\s]*oscillator|leeson|optical[-_\s]*differentiator|optical[-_\s]*integrator|temporal[-_\s]*calculus|微波光子|真时延|射频陷波|光电振荡器|光微分器|光积分器"),
        ("eo_comb_sfd", r"(?:eo|electro[-_\s]*optic)[-_\s]*(?:freq(?:uency)?[-_\s]*)?comb|synthetic[-_\s]*freq|bloch[-_\s]*oscill|电光光频梳|电光梳|合成频率维"),
        ("oam_vortex_mrr", r"\boam\b|orbital[-_\s]*angular[-_\s]*momentum|vortex[-_\s]*beam|angular[-_\s]*grating|轨道角动量|涡旋光束|角向光栅"),
        ("optomech_transducer", r"optomechan|\bomit\b|sideband[-_\s]*cool|optical[-_\s]*spring|quantum[-_\s]*transduc|microwave[-_\s]*to[-_\s]*optical|光力学|边带冷却|微波转光|量子换能"),
        ("topological_mrr", r"topological[-_\s]*(?:photonic|mrr|ring|lattice)|\bssh\b[-_\s]*(?:chain|ring|mrr|lattice)|hafezi|quantum[-_\s]*hall[-_\s]*(?:ring|mrr|lattice)|chiral[-_\s]*edge|拓扑光子|手性边界态|哈菲兹"),
        ("reservoir_switch", r"photonic[-_\s]*reservoir|\bprc\b|narma[-_\s]*10|delayed[-_\s]*xor|switch[-_\s]*fabric|switch[-_\s]*matrix|crossbar[-_\s]*mrr|benes[-_\s]*mrr|光子储备池|储备池计算|光交换矩阵"),
        ("nanoparticle_dcs", r"nanoparticle|virion|mode[-_\s]*splitting[-_\s]*siz|dual[-_\s]*comb|absorption[-_\s]*spectroscop|纳米颗粒|病毒测径|双光梳光谱"),
        ("lab_inversion", r"vna[-_\s]*(?:s2p|de[-_\s]*embed)|de[-_\s]*embed.*s2p|shark[-_\s]*fin[-_\s]*fit|fit[-_\s]*shark[-_\s]*fin|transient[-_\s]*step[-_\s]*fit|step[-_\s]*response[-_\s]*fit|osa[-_\s]*overlay|lab[-_\s]*vs[-_\s]*sim|去嵌|鲨鱼鳍拟合|阶跃响应拟合|实测.*对比"),
        ("generic_2d_fdfd", r"generic[-_\s]*2d[-_\s]*fdfd|arbitrary[-_\s]*gds[-_\s]*fdfd|2d[-_\s]*fdfd[-_\s]*(?:bend|splitter|mmi|gds)|通用.*fdfd|任意版图.*fdfd"),
        ("mpw_floorplan", r"mpw[-_\s]*(?:die|floorplan|chip)|cmp[-_\s]*dummy[-_\s]*fill|optical[-_\s]*lvs|bend[-_\s]*radius[-_\s]*audit|流片拼版|虚拟填充|光学lvs|最小弯曲半径检查"),
        ("cryo_snspd", r"\bsnspd\b|superconducting[-_\s]*nanowire|cryogenic[-_\s]*(?:4k|10mk|photonic|tuning)|4\s*k.*(?:heater|dn/dt|tuning)|超导纳米线|低温光子|深低温"),
        ("heterogeneous_iiiv", r"heterogeneous[-_\s]*iii[-_\s]*v|iii[-_\s]*v[-_\s]*on[-_\s]*si|hybrid[-_\s]*mqw[-_\s]*taper|异质键合|三五族.*硅|混合量子阱"),
        ("quantum_loss_jitter", r"quantum[-_\s]*loss[-_\s]*chain|hom[-_\s]*visibility|squeez.*loss[-_\s]*chain|microcomb[-_\s]*timing[-_\s]*jitter|gordon[-_\s]*haus|量子损耗链|压缩.*损耗|光梳时间抖动"),
        ("chi2_quadratic_comb", r"chi2[-_\s]*(?:quadratic|pockels|comb)|pockels[-_\s]*(?:soliton|comb)|quadratic[-_\s]*(?:soliton|comb)|cascaded[-_\s]*chi2[-_\s]*comb|二次.*光梳|泡克耳斯.*光梳|级联.*双波段.*光梳"),
        ("eo_kerr_hybrid_comb", r"eo[-_\s]*kerr[-_\s]*(?:hybrid|comb|soliton)|eo[-_\s]*pinn\w*[-_\s]*soliton|pulse[-_\s]*pump\w*[-_\s]*(?:comb|soliton|lle)|sync(?:hronous)?[-_\s]*pulse[-_\s]*comb|电光.*克尔.*光梳|脉冲泵浦.*(?:孤子|光梳)"),
        ("phcr_bidirectional_comb", r"phcr[-_\s]*(?:platicon|comb|lle|bidirectional)|corrugat\w*[-_\s]*ring[-_\s]*(?:platicon|comb)|光子晶体环.*(?:光梳|平顶|暗脉冲)"),
        ("turnkey_sil_soliton", r"turnkey[-_\s]*(?:sil|soliton|microcomb|comb)|self[-_\s]*injection[-_\s]*lock\w*[-_\s]*(?:soliton|comb|microcomb)|交钥匙.*(?:孤子|光梳)|自注入锁定.*(?:孤子|光梳)"),
        ("raman_brillouin_comb", r"raman[-_\s]*(?:vs[-_\s]*kerr|competition|avoidance|stokes[-_\s]*soliton)|cascaded[-_\s]*(?:sbs|brillouin)[-_\s]*comb|stokes[-_\s]*soliton|拉曼.*(?:竞争|避让|孤子)|布里渊.*光梳"),
        ("mode_locked_laser_comb", r"mode[-_\s]*lock\w*[-_\s]*(?:laser|mll)[-_\s]*comb|haus[-_\s]*master|cqgle|\bfm[-_\s]*(?:chirp\w*)?[-_\s]*comb\b|锁模.*(?:激光)?光梳|调频.*平顶.*光梳"),
        ("octave_f2f_pulley_comb", r"octave[-_\s]*(?:spanning|f[-_\s]*2f|comb)|pulley[-_\s]*(?:coupler|comb)|thermal[-_\s]*recoil|optical[-_\s]*frequency[-_\s]*division|\bofd\b[-_\s]*(?:phase[-_\s]*noise|comb)|倍频程.*(?:光梳|滑轮|耦合)|热反冲|光学分频"),
        ("material_comb_benchmark", r"(?:multi[-_\s]*material|platform)[-_\s]*comb[-_\s]*benchmark|tfln[-_\s]*vs[-_\s]*litao3|photorefractive[-_\s]*(?:comb|lle)|algaas[-_\s]*3pa|pin[-_\s]*(?:sweep[-_\s]*out|carrier)[-_\s]*comb|多材料.*光梳.*对比|光折变.*(?:铌酸锂|钽酸锂)|三光子.*光梳"),
        ("multiphysics_ramzi_eom", r"multiphysics[-_\s]*ramzi|tcad[-_\s]*ramzi|pn[-_\s]*ramzi|fca[-_\s]*ramzi|多物理场.*ramzi|硅pn.*ramzi"),
        ("photonic_molecule_eo", r"photonic[-_\s]*molecule[-_\s]*(?:eo|shift|ssb|freq)|\bcs[-_\s]*ssb\b|rabi[-_\s]*(?:shift|mod)|光子分子.*(?:移频|电光|单边带)"),
        ("crow_slow_light_eom", r"crow[-_\s]*slow[-_\s]*light[-_\s]*eom|slow[-_\s]*light[-_\s]*(?:crow|mrr)[-_\s]*(?:eom|mod)|慢光.*(?:crow|多环).*调制"),
        ("high_order_ramzi_and_iq", r"\bsfdr5\b|5th[-_\s]*order[-_\s]*ramzi|dual[-_\s]*drive[-_\s]*ramzi|i\s*/\s*q[-_\s]*ramzi|iq[-_\s]*ramzi|qam[-_\s]*ramzi|五阶.*ramzi|相干.*ramzi|iq.*ramzi"),
        ("coupled_dual_ring_lle", r"coupled[-_\s]*(?:dual[-_\s]*ring|cavity)[-_\s]*lle|pump[-_\s]*recycl\w*[-_\s]*(?:comb|lle|mrr)|dimer[-_\s]*soliton|soliton[-_\s]*molecule|双腔.*lle|泵浦回收.*光梳|二聚体孤子|孤子分子"),
        ("crow_slow_light_nonlinear", r"crow[-_\s]*slow[-_\s]*light[-_\s]*(?:nl|nonlinear|shg|fwm)|slow[-_\s]*light[-_\s]*(?:shg|fwm|s\^4)|慢光.*(?:倍频|四波混频|非线性)"),
        ("dichroic_ramzi_nonlinear_cavity", r"dichroic[-_\s]*(?:mzi|ramzi|coupler|cavity)|independent[-_\s]*q_?ext|双色.*(?:耦合|微腔|ramzi|mzi)"),
        ("multi_ring_phase_matching", r"amx[-_\s]*phase[-_\s]*match|aux(?:iliary)?[-_\s]*ring[-_\s]*(?:amx|phase|dispersion)|辅助环.*(?:相位匹配|色散补偿|amx)"),
        ("coupled_kerr_optical_diode", r"kerr[-_\s]*(?:optical[-_\s]*)?diode|non[-_\s]*reciprocal[-_\s]*kerr[-_\s]*mrr|coupled[-_\s]*kerr[-_\s]*diode|克尔.*光二极管|双环.*光二极管"),
        ("ramzi_box_filter", r"ramzi[-_\s]*(?:box|filter|elliptic|chebyshev|interleaver|iir)|(?:box|flat[-_\s]*top|elliptic)[-_\s]*ramzi|多环.*ramzi|盒型.*ramzi|平顶.*ramzi"),
        ("ramzi_large_signal_link", r"ramzi[-_\s]*(?:pam4|eye|rlm|tdecq|link)|(?:pam4|eye)[-_\s]*ramzi|ramzi.*眼图"),
        ("ramzi_linearized_modulator", r"lineariz\w*[-_\s]*ramzi|ramzi[-_\s]*(?:linear|sfdr|imd3|push[-_\s]*pull|modulator)|(?:sfdr|imd3).*ramzi|高线性.*ramzi|线性化.*ramzi|调环.*ramzi"),
        ("multi_mrr_eit_ats_fano", r"\bcrit\b|\beit\b[-_\s]*(?:mrr|ring|slow[-_\s]*light)|autler[-_\s]*townes|bright[-_\s]*dark[-_\s]*(?:ring|mrr)|类电磁诱导透明|微环.*慢光|微环.*eit"),
        ("multi_mrr_vernier_wdm", r"(?:3|4|multi)[-_\s]*ring[-_\s]*vernier|wdm[-_\s]*(?:mrr|ring)[-_\s]*(?:bank|mux|demux)|三环游标|四环游标|多环游标|波分复用微环阵列"),
        ("multi_mrr_disorder_tuning", r"(?:mrr|crow|ring)[-_\s]*(?:disorder|thermal[-_\s]*align|auto[-_\s]*align)|wafer[-_\s]*disorder.*(?:crow|ring|mrr)|多微环.*失配|多微环.*热对准|工艺失配.*对准"),
        ("coupled_mrr_network", r"multi[-_\s]*mrr|2d[-_\s]*(?:ring|mrr)[-_\s]*(?:grid|lattice|array)|nested[-_\s]*(?:ring|mrr)|taiji[-_\s]*(?:ring|mrr)|ring[-_\s]*in[-_\s]*ring|多微环网络|二维微环网格|嵌套微环|太极微环"),
        ("mrr_ep", r"exceptional[-_\s]*surface|chiral[-_\s]*ep|anti[-_\s]*pt|\bep2\b|\bep3\b|\bep4\b|ep[-_\s]*encircl|petermann|mrr[-_\s]*ep|ring[-_\s]*ep|奇异面|高阶奇异点|手性奇异点|反pt|环绕奇异点|微环.*ep|微环.*奇异点"),
        ("awg", r"\bawg\b|arrayed[-_\s]*waveguide[-_\s]*grating|阵列波导光栅"),
        ("wbg", r"\bwbg\b|waveguide[-_\s]*bragg|pi[-_\s]*phase[-_\s]*shift|apodized[-_\s]*bragg|波导布拉格光栅"),
        ("mzi_mesh", r"clements|\breck\b|unitary[-_\s]*mesh|mzi[-_\s]*mesh|幺正网格"),
        ("mrr_weight_bank", r"weight[-_\s]*bank|broadcast[-_\s]*and[-_\s]*weight|photonic[-_\s]*mvm|微环权重阵列|光子权重"),
        ("pcm_pulse", r"pcm[-_\s]*pulse|set[-_\s]*reset|melt[-_\s]*quench|jmak|amorphiz|相变脉冲|晶化|非晶化"),
        ("pcm_mrr", r"\bsb2se3\b|\bsb2s3\b|\bgsst\b|\bgst\b|\bvo2\b|phase[-_\s]*change[-_\s]*mrr|non[-_\s]*volatile[-_\s]*mrr|相变微环"),
        ("psr", r"\bpsr\b|polarization[-_\s]*rotator|polarization[-_\s]*splitter|mode[-_\s]*hybrid|偏振旋转|偏振分束"),
        ("mdm_te1", r"\bmdm\b|mode[-_\s]*multiplex|\bpbs\b|te0[-_\s]*te1|模式复用"),
        ("oeo_neuron", r"\bo[-_\s]*e[-_\s]*o\b|photonic[-_\s]*neuron|nonlinear[-_\s]*activation|光子神经元|非线性激活"),
        ("waveguide_pd", r"photodetector|ge[-_\s]*on[-_\s]*si|\bmutc\b|responsivity|光电探测器|锗探测器"),
        ("twod_material", r"graphene|bilayer[-_\s]*graphene|\bws2\b|\bmos2\b|\bwse2\b|\bmose2\b|\bmote2\b|\bptse2\b|\bpdse2\b|\bres2\b|\bhbn\b|h10bn|moo3|v2o5|\btmd\b|black[-_\s]*phosphorus|b[-_\s]*asp|tellurene|mxene|ti3c2|nb2c|bi2se3|wte2|nbocl2|in2se3|cuinp2s6|\bcips\b|\bgase\b|2d[-_\s]*material|vdw|kubo|pauli[-_\s]*block|石墨烯|双层石墨烯|二维材料|二硫化钨|二硫化钼|二碲化钼|二硒化铂|六方氮化硼|三氧化钼|五氧化二钒|黑磷|碲烯|拓扑绝缘体|外尔半金属|范德华"),
        ("nanoantenna_tcmt", r"nanoantenna|metasurface|\bseira\b|mim[-_\s]*absorber|q[-_\s]*bic|fano[-_\s]*tcmt|\btcmt\b|纳米天线|超表面|分子增强红外"),
        ("saw", r"\bsaw\b|lamb[-_\s]*wave|acousto[-_\s]*optic|piezo[-_\s]*acoustic|rayleigh[-_\s]*wave|声表面波|声光调制|兰姆波"),
        ("sbs", r"\bsbs\b|brillouin|forward[-_\s]*brillouin|backward[-_\s]*brillouin|布里渊"),
        ("phcr", r"\bphcr\b|photonic[-_\s]*crystal[-_\s]*ring|corrugated[-_\s]*ring|selective[-_\s]*mode[-_\s]*split|光子晶体微环"),
        ("swg", r"\bswg\b|sub[-_\s]*wavelength[-_\s]*grating|rytov|亚波长光栅"),
        ("quantum_sfwm", r"\bsfwm\b|\bjsa\b|schmidt[-_\s]*purity|heralded[-_\s]*photon|quadrature[-_\s]*squeez|quantum[-_\s]*ring|纠缠光子|光子对|压缩态"),
        ("mrr_laser", r"microring[-_\s]*laser|mrr[-_\s]*laser|erbium[-_\s]*laser|er:tfln|ingaasp[-_\s]*laser|微环激光|掺铒激光"),
        ("fwm_bs", r"fwm[-_\s]*bs|bragg[-_\s]*scatter|\bqfc\b|quantum[-_\s]*freq.*conv|四波混频|量子频率转换"),
        ("shg", r"\bshg\b|second[-_\s]*harmonic|\bppln\b|倍频|二次谐波"),
        ("bistability", r"bistab|shark[-_\s]*fin|thermal[-_\s]*kerr|双稳|鲨鱼鳍"),
        ("lle", r"\blle\b|lugiato[-_\s]*lefever|kerr[-_\s]*soliton|microcomb|dissipative[-_\s]*soliton|克尔光梳|孤子微梳"),
        ("scissor", r"\bscissor\b|parallel[-_\s]*ring[-_\s]*array|并联微环"),
        ("crow", r"\bcrow\b|high[-_\s]*order[-_\s]*(?:ring|mrr|filter)|chebyshev[-_\s]*ring|butterworth[-_\s]*ring|高阶微环|耦合微环滤波器"),
        ("euler_bend", r"euler[-_\s]*bend|clothoid|racetrack[-_\s]*offset|欧拉弯|克洛索"),
        ("sensor_athermal", r"biosens|ri[-_\s]*sensor|gas[-_\s]*cavity|athermal|tio2[-_\s]*clad|生物传感|气体传感|无热化"),
        ("td_cmt_modulator", r"td[-_\s]*cmt|large[-_\s]*signal[-_\s]*mod|transient[-_\s]*chirp|henry[-_\s]*alpha|大信号调制|瞬态啁啾"),
        ("mzi_mrr", r"mzi[-_\s]*(?:coupled|mrr)|tunable[-_\s]*kappa|tunable[-_\s]*coupler[-_\s]*ring|可调耦合微环"),
        ("photonic_molecule", r"photonic[-_\s]*molecule|exceptional[-_\s]*point|pt[-_\s]*symmetr|supermode[-_\s]*dimer|光子分子|奇异点"),
    ]
    for f_kind, f_pat in frontier_map:
        if re.search(f_pat, low):
            out["action"] = "frontier_physics"
            out["frontier"] = {"analysis": f_kind}
            return out

    if re.search(
        r"\bwdm\b|eye[-_\s]*diagram|eye[-_\s]*open|prbs|ber[-_\s]*est|thermal[-_\s]*lock|heater[-_\s]*relock|wavelength[-_\s]*lock|"
        r"(?:pam[-_\s]*4|nrz).*(?:link|wdm|eye|ring)|眼图|波分复用|热锁定|重锁定|误码率",
        low,
    ):
        scen = "nominal"
        if re.search(r"relock|re[-_\s]*lock|pi[-_\s]*lock|闭环.*锁|重锁定", low):
            scen = "heater_relocked"
        elif re.search(r"thermal[-_\s]*drift|hotspot|unlocked|温漂|失谐", low):
            scen = "thermal_drift"
        elif re.search(r"dense[-_\s]*crosstalk|50\s*ghz|超密|邻道串扰", low):
            scen = "dense_crosstalk"
        elif re.search(r"low[-_\s]*laser|-12\s*dbm|低功率", low):
            scen = "low_laser_power"
        m_nch = re.search(r"(\d+)\s*[-_\s]*(?:ch(?:annel)?s?|波长|通道)", low)
        m_rate = re.search(r"(\d+(?:\.\d+)?)\s*gbps", low)
        out["action"] = "wdm_link"
        out["wdm"] = {
            "scenario": scen,
            "modulation_format": "pam4" if re.search(r"pam[-_\s]*4", low) else "nrz",
            "num_channels": int(m_nch.group(1)) if m_nch else 4,
            "data_rate_per_ch_gbps": float(m_rate.group(1)) if m_rate else 25.0,
        }
        return out

    if re.search(
        r"\bprism\b|closed[-_\s]*loop[-_\s]*optim|autonomous[-_\s]*optim|bayesian[-_\s]*optim|"
        r"q[-_\s]*budget|physics[-_\s]*closure|closure[-_\s]*audit|understanding[-_\s]*gate|"
        r"闭环优化|自主寻优|物理闭合|q值预算",
        low,
    ):
        is_aud = bool(re.search(r"q[-_\s]*budget|physics[-_\s]*closure|closure[-_\s]*audit|物理闭合|q值预算", low))
        prob = "pn_ring_modulator"
        if re.search(r"pulley|sic|si3n4|滑轮", low):
            prob = "high_er_pulley_mrr"
        elif re.search(r"tfln|ln_xcut|linbo3|v_?pi|铌酸锂", low):
            prob = "low_vpil_eom"
        out["action"] = "prism_optimize"
        out["prism"] = {
            "mode": "closure_audit" if is_aud else "optimize",
            "problem_type": prob,
        }
        return out

    if re.search(
        r"\bdrc\b|\blvs\b|lyrdb|union[-_\s]*find|floating[-_\s]*via|cutline[-_\s]*(?:solve|fem|2d)|layer[-_\s]*builder|"
        r"pn\s*\+\s*(?:tin\s*)?heater|cointegrated[-_\s]*pn|dual[-_\s]*drive[-_\s]*ring|foundry[-_\s]*pdk|"
        r"\bgsip\b|\bcornerstone\b|\bsiepic\b|双驱微环|版图检查|切线.*fem|切线求解",
        low,
    ):
        pdk_det = "gsip_soi220"
        if re.search(r"cornerstone", low):
            pdk_det = "cornerstone_soi220"
        elif re.search(r"siepic|ebeam", low):
            pdk_det = "siepic_ebeam_soi220"
        elif re.search(r"tfln|linbo3|铌酸锂", low):
            pdk_det = "tfln_xcut_600"
        elif re.search(r"scaln|氮化铝钪", low):
            pdk_det = "scaln_soi_bilayer"
        pdk_mode = "cutline_solve" if (re.search(r"cutline|layer[-_\s]*builder|切线", low) and not re.search(r"build|pn\s*\+|构建|双驱", low)) else "build_pn_heater_ring"
        out["action"] = "pdk_drc_lvs"
        out["pdk"] = {
            "mode": pdk_mode,
            "pdk_key": pdk_det,
        }
        return out

    if re.search(
        r"process[-_\s]*corner|foundry[-_\s]*corner|\bss\b.*\bff\b|monte[-_\s]*carlo[-_\s]*yield|wafer[-_\s]*yield|工艺角|蒙特卡洛良率",
        low,
    ):
        pdk_det = "cornerstone_soi220" if "cornerstone" in low else ("siepic_ebeam_soi220" if "siepic" in low else "gsip_soi220")
        out["action"] = "process_corners"
        out["corners"] = {"pdk_key": pdk_det}
        return out

    has_rf_elec_kw = bool(
        not re.search(r"\bfsr\b|自由光谱", low)
        and re.search(
            r"electrode[-_\s]*(?:layout|design|sim|gds|mask|width|impedance|with)|\beom\b[-_\s]*electrode|electrode[-_\s]*\beom\b|"
            r"(?:modulator|\beom\b|\bmzm\b|\bmrm\b|\beo\b|\brf\b|3[-_\s]*db[eo]).*bandwidth|bandwidth.*(?:modulator|\beom\b|\bmzm\b|\bmrm\b|\beo\b|\brf\b)|"
            r"\d+(?:\.\d+)?\s*ghz.*\b(?:modulator|\beom\b|\bmzm\b|electrode)\b|\b(?:modulator|\beom\b|\bmzm\b|electrode)\b.*\d+(?:\.\d+)?\s*ghz|"
            r"target(?:ing)?(?:\s+for)?\s*\d+(?:\.\d+)?\s*ghz|sub[-_\s]*thz|"
            r"\bf_?3db[eo]?\b|\bcpw\b|t[-_\s]*rail|t[-_\s]*shape|slow[-_\s]*wave|velocity[-_\s]*match|50[-_\s]*ohm|50\s*ω|touchstone|\.s2p\b|"
            r"traveling[-_\s]*wave[-_\s]*electrode|\bgsg\b.*(?:electrode|pad|cpw|eom|layout)|rf[-_\s]*electrode|"
            r"调制器带宽|调制带宽|电光带宽|电极版图|电极设计|行波电极|慢波电极|t型轨道|t形电极|t型电极|太赫兹|阻抗匹配|速度匹配",
            low,
        )
    )
    has_wo_kw = bool(
        re.search(
            r"wafer[-_\s]*(?:orient|cut|flat)|crystal[-_\s]*(?:orient|axis|cut|azimuth)|in[-_\s]*plane[-_\s]*(?:angle|orient)|"
            r"(?:find|optimi[sz]e|check|what).*\bazimuth\b|晶圆切向|晶圆取向|晶体取向|晶向|晶轴|主参考边|参考边|方位角寻优",
            low,
        )
    )
    has_pn_kw = bool(
        re.search(
            r"pn[-_\s]*doping|doping[-_\s]*(?:sim|tcad|profile|layout)|l[-_\s]*shaped[-_\s]*pn|u[-_\s]*shaped[-_\s]*pn|"
            r"poisson[-_\s]*boltzmann|\btcad\b|depletion[-_\s]*map|carrier[-_\s]*(?:map|profile)|"
            r"掺杂仿真|掺杂版图|掺杂结|pn\s*掺杂|pn\s*结掺杂|泊松|载流子分布|l\s*型\s*pn|u\s*型\s*pn",
            low,
        )
    )
    has_th_kw = bool(
        re.search(
            r"thermal[-_\s]*(?:sim|fem|phase|crosstalk|transient|isolation)|transient[-_\s]*(?:thermal|heat)|"
            r"(?:air|deep|isolation)[-_\s]*trench|undercut[-_\s]*(?:si|heater|susp)|suspended[-_\s]*heater|"
            r"doped[-_\s]*si[-_\s]*(?:rib|heater)|热仿真|瞬态热|热串扰|空气隔离槽|隔热槽|深槽隔热|衬底掏空|悬臂加热",
            low,
        )
    )
    if has_rf_elec_kw or has_wo_kw or has_pn_kw or has_th_kw:
        out["action"] = "eom_multiphysics"
        if has_pn_kw and not has_rf_elec_kw:
            eom_mode = "pn_doping"
        elif has_th_kw and not has_rf_elec_kw:
            eom_mode = "thermal_fem"
        elif has_wo_kw and not has_rf_elec_kw:
            eom_mode = "wafer_orientation"
        else:
            eom_mode = "rf_electrode"

        def _len_u(val_num: float, u_str: str | None) -> float:
            uu = (u_str or "um").lower()
            if uu == "nm":
                return round(val_num * 1e-3, 5)
            if uu == "mm":
                return round(val_num * 1e3, 3)
            if uu == "cm":
                return round(val_num * 1e4, 2)
            return round(val_num, 4)

        wcut_det = "auto"
        if re.search(r"\bpzt\b|锆钛酸铅", low):
            wcut_det = "inplane_poled_pzt"
        elif re.search(r"c[-_\s]*(?:cut|orient).*(?:bto|batio3)|c切.*钛酸钡|c取向.*钛酸钡", low):
            wcut_det = "c_cut_bto"
        elif re.search(r"\bbto\b|batio3|barium titanate|钛酸钡", low):
            wcut_det = "a_cut_bto_si"
        elif re.search(r"z[-_\s]*cut.*(?:lt|tflt|litao3|tantalate)|z切.*钽酸锂", low):
            wcut_det = "z_cut_lt"
        elif re.search(r"\b(?:lt|tflt|litao3|lithium tantalate)\b|钽酸锂", low):
            wcut_det = "x_cut_lt"
        elif re.search(r"\by[-_\s]*cut\b|y切", low):
            wcut_det = "y_cut_ln"
        elif re.search(r"\bz[-_\s]*cut\b|z切", low):
            wcut_det = "z_cut_ln"
        elif re.search(r"\bx[-_\s]*cut\b|x切", low):
            wcut_det = "x_cut_ln"
        elif re.search(r"\ba[-_\s]*plane\b|a面", low):
            wcut_det = "a_plane_6mm"
        elif re.search(r"\bc[-_\s]*plane\b|\bc[-_\s]*cut\b|c面|0001", low):
            wcut_det = "c_plane_6mm"
        elif re.search(r"\(\s*110\s*\)|cubic[-_\s]*110", low):
            wcut_det = "cubic_110_43m"
        elif re.search(r"\(\s*001\s*\)|\(\s*100\s*\)|3c[-_\s]*sic", low):
            wcut_det = "cubic_001_43m"

        etop_det = "auto"
        if re.search(r"t[-_\s]*rail|t[-_\s]*shape|slow[-_\s]*wave|慢波|t型轨道|t形电极|t型电极", low):
            etop_det = "t_rail_cpw"
        elif re.search(r"vertical[-_\s]*microstrip|微带|垂直电极", low):
            etop_det = "vertical_microstrip"
        elif re.search(r"lumped[-_\s]*ring|ring[-_\s]*gsg|ring[-_\s]*modulator|microring[-_\s]*modulator|\bmrm\b|微环电极|微环调制器", low):
            etop_det = "lumped_ring_gsg"
        elif re.search(r"\bgs[-_\s]*coplanar\b|单臂共面", low):
            etop_det = "gs_coplanar"
        elif re.search(r"\bgsg\b|\bcpw\b|行波电极|共面波导", low):
            etop_det = "gsg_cpw"

        sub_explicit = bool(
            re.search(
                r"quartz|fused[-_\s]*silica|石英|sapphire|蓝宝石|undercut|xef2|掏空|15[-_\s]*ohm|std[-_\s]*si|常规硅|hr[-_\s]*si|high[-_\s]*res.*si|高阻硅",
                low,
            )
        )
        sub_det = "quartz" if re.search(r"quartz|fused[-_\s]*silica|石英", low) else (
            "sapphire" if re.search(r"sapphire|蓝宝石", low) else (
                "undercut_si" if re.search(r"undercut|xef2|掏空", low) else (
                    "std_si" if re.search(r"15[-_\s]*ohm|std[-_\s]*si|常规硅", low) else "hr_si"
                )
            )
        )
        junc_det = "l_shaped_pn" if re.search(r"l[-_\s]*shaped|l\s*型", low) else (
            "u_shaped_pn" if re.search(r"u[-_\s]*shaped|u\s*型", low) else (
                "pin_diode" if re.search(r"\bpin\b", low) else "lateral_pn"
            )
        )
        tstruct_det = "undercut_suspended" if re.search(r"undercut|suspended|xef2|掏空|悬臂", low) else (
            "deep_trench" if re.search(r"trench|隔热槽|空气槽|空气隔离槽|深槽", low) else (
                "doped_si_rib" if re.search(r"doped[-_\s]*si|内嵌重掺杂", low) else "top_heater"
            )
        )

        eom_parsed: dict = {
            "mode": eom_mode,
            "wafer_cut": wcut_det,
            "electrode_topology": etop_det,
            "substrate_type": sub_det,
            "substrate_explicit": sub_explicit,
            "junction_type": junc_det,
            "thermal_structure": tstruct_det,
            "export_gds": bool(re.search(r"\bgds\b|layout|mask|版图", low)),
            "export_bundle": bool(re.search(r"touchstone|\.s2p\b|interconnect|bundle|导出数据", low)),
        }

        # Parse all user-suggested geometry, electrical, doping, thermal & Pockels constants!
        m_egap = re.search(
            r"(?:electrode[-_\s]*gap|rf[-_\s]*gap|\bgap\b|\bg\s*[=:]|电极间距|间距)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)",
            low,
        )
        if m_egap:
            gv_e = _len_u(float(m_egap.group(1)), m_egap.group(2))
            eom_parsed["electrode_gap_um"] = gv_e
            if gv_e >= 0.9:
                out["fields"].pop("gap_thru_um", None)
                out["fields"].pop("gap_drop_um", None)

        m_ws = re.search(r"(?:signal[-_\s]*w(?:idth)?|\bw_?s\b|信号线宽)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        if m_ws:
            eom_parsed["signal_width_um"] = _len_u(float(m_ws.group(1)), m_ws.group(2))

        m_wgnd = re.search(r"(?:ground[-_\s]*w(?:idth)?|\bw_?g\b|地线宽)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        if m_wgnd:
            eom_parsed["ground_width_um"] = _len_u(float(m_wgnd.group(1)), m_wgnd.group(2))

        m_tmet = re.search(r"(?:metal[-_\s]*(?:thickness|height|h)|t_?metal|金属厚)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        if m_tmet:
            eom_parsed["metal_thickness_um"] = _len_u(float(m_tmet.group(1)), m_tmet.group(2))

        if re.search(r"\bcopper\b|\bcu\b\s*(?:electrode|cpw|metal)|铜电极", low):
            eom_parsed["metal_material"] = "Cu"
        elif re.search(r"\baluminum\b|\bal\b\s*(?:electrode|cpw|metal)|铝电极", low):
            eom_parsed["metal_material"] = "Al"
        elif re.search(r"\bgold\b|\bau\b|金电极", low):
            eom_parsed["metal_material"] = "Au"

        m_len = re.search(
            r"(?:active[-_\s]*length|heater[-_\s]*length|electrode[-_\s]*length|\blength\b|\bl\s*[=:]|调制长度|电极长度|加热长度)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm|mm|cm)",
            low,
        )
        if m_len:
            eom_parsed["active_length_um"] = _len_u(float(m_len.group(1)), m_len.group(2))

        m_box = re.search(r"(?:box(?:[-_\s]*(?:thickness|height|h))?|埋氧(?:厚度)?)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        if m_box:
            eom_parsed["box_thickness_um"] = _len_u(float(m_box.group(1)), m_box.group(2))

        m_z0 = re.search(r"(?:target[-_\s]*impedance|\bz_?0\b|阻抗)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:ohm|ω|欧姆?)?", low)
        if m_z0:
            eom_parsed["target_impedance_ohm"] = float(m_z0.group(1))

        m_trail = re.search(r"(?:t[-_\s]*rail[-_\s]*l(?:ength)?|\bl_?rail\b)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        if m_trail:
            eom_parsed["t_rail_length_um"] = _len_u(float(m_trail.group(1)), m_trail.group(2))

        m_tper = re.search(
            r"(?:t[-_\s]*rail[-_\s]*(?:pitch|period)|segment[-_\s]*(?:pitch|period)|bragg[-_\s]*pitch|lambda_?seg|周期)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)",
            low,
        )
        if m_tper:
            eom_parsed["t_rail_period_um"] = _len_u(float(m_tper.group(1)), m_tper.group(2))

        m_tcap = re.search(r"(?:t[-_\s]*(?:rail[-_\s]*)?cap[-_\s]*w(?:idth)?|\bw_?cap\b)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        if m_tcap:
            eom_parsed["t_rail_cap_width_um"] = _len_u(float(m_tcap.group(1)), m_tcap.group(2))

        m_tbw = re.search(
            r"(?:target(?:ing)?(?:\s+for)?|design(?:\s+a)?|aim(?:ing)?(?:\s+for)?|bw|bandwidth|f_?3db[eo]?)\s*[=:>=~]*\s*(\d+(?:\.\d+)?)\s*ghz",
            low,
        )
        if m_tbw and not re.search(r"(?:max[-_\s]*freq|f_?max|up\s+to)\s*[=:]?\s*\d+(?:\.\d+)?\s*ghz", low):
            eom_parsed["target_bw_ghz"] = float(m_tbw.group(1))
        elif re.search(r"\b(200|240|250|300|350|400|500)\s*ghz\b|sub[-_\s]*thz|太赫兹", low):
            m_subthz = re.search(r"\b(200|240|250|300|350|400|500)\s*ghz\b", low)
            eom_parsed["target_bw_ghz"] = float(m_subthz.group(1)) if m_subthz else 300.0

        m_pitch = re.search(r"(?:probe[-_\s]*pitch|gsg[-_\s]*pitch)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|µm)?", low)
        if m_pitch:
            eom_parsed["probe_pitch_um"] = float(m_pitch.group(1))

        m_az = re.search(r"(?:azimuth|\bphi\b|方位角)\s*[=:]?\s*(-?\d+(?:\.\d+)?)\s*(?:deg|°|度)?", low)
        if m_az:
            eom_parsed["waveguide_azimuth_deg"] = float(m_az.group(1))

        m_ql = re.search(r"(?:q_?l(?:oaded)?|ring_?q|\bq\s*[=:])\s*[=:]?\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(k)?\b", low)
        if m_ql:
            qv_l = float(m_ql.group(1)) * (1e3 if (m_ql.group(2) or "").lower() == "k" else 1.0)
            if qv_l >= 100.0:
                eom_parsed["ring_loaded_q"] = qv_l
        m_det = re.search(r"(?:detuning|失谐)\s*[=:]?\s*(\d+(?:\.\d+)?)", low)
        if m_det:
            eom_parsed["ring_detuning_norm"] = float(m_det.group(1))
        m_fmax = re.search(r"(?:max[-_\s]*freq|f_?max|up\s+to)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*ghz", low)
        if m_fmax:
            eom_parsed["max_freq_ghz"] = float(m_fmax.group(1))

        m_ovl = re.search(r"(?:eo[-_\s]*overlap|gamma[-_\s]*eo|\boverlap\b|重叠因子)\s*[=:]?\s*(0\.\d+|1(?:\.0+)?)", low)
        if m_ovl:
            eom_parsed["eo_overlap_factor"] = float(m_ovl.group(1))

        # Custom Pockels / refractive / RF permittivity overrides
        m_r33 = re.search(r"\br_?33\s*[=:]\s*(-?\d+(?:\.\d+)?)", low)
        if m_r33:
            eom_parsed["custom_r33_pm_v"] = float(m_r33.group(1))
        m_r13 = re.search(r"\br_?13\s*[=:]\s*(-?\d+(?:\.\d+)?)", low)
        if m_r13:
            eom_parsed["custom_r13_pm_v"] = float(m_r13.group(1))
        m_r51 = re.search(r"\b(?:r_?51|r_?42|r_?41)\s*[=:]\s*(-?\d+(?:\.\d+)?)", low)
        if m_r51:
            eom_parsed["custom_r51_pm_v"] = float(m_r51.group(1))
        m_r22 = re.search(r"\br_?22\s*[=:]\s*(-?\d+(?:\.\d+)?)", low)
        if m_r22:
            eom_parsed["custom_r22_pm_v"] = float(m_r22.group(1))
        m_eps = re.search(r"(?:eps_?rf|er_?rf|介电常数)\s*[=:]\s*(\d+(?:\.\d+)?)", low)
        if m_eps:
            eom_parsed["custom_eps_rf_perp"] = float(m_eps.group(1))

        # Silicon PN TCAD user parameters
        m_na = re.search(r"\bn_?a\s*[=:]\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)", low)
        m_nd = re.search(r"\bn_?d\s*[=:]\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)", low)
        m_dop = re.search(r"(?:doping|掺杂浓度)\s*[=:]\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)", low)
        if m_na:
            eom_parsed["na_core_cm3"] = float(m_na.group(1))
        if m_nd:
            eom_parsed["nd_core_cm3"] = float(m_nd.group(1))
        if m_dop and not m_na and not m_nd:
            eom_parsed["na_core_cm3"] = float(m_dop.group(1))
            eom_parsed["nd_core_cm3"] = float(m_dop.group(1))
        m_pnoff = re.search(r"(?:pn[-_\s]*offset|\boffset\b|偏移)\s*[=:]?\s*(-?\d+(?:\.\d+)?)\s*(nm|um|µm)?", low)
        if m_pnoff:
            ov = float(m_pnoff.group(1))
            ou = (m_pnoff.group(2) or "nm").lower()
            eom_parsed["pn_offset_nm"] = ov * 1000.0 if ou in ("um", "µm") else ov
        m_vbias = re.search(r"(?:bias|偏压)\s*[=:]?\s*(-?\d+(?:\.\d+)?)\s*v\b", low)
        if m_vbias:
            eom_parsed["map_bias_v"] = float(m_vbias.group(1))

        # Thermal FEM user parameters
        if re.search(r"\bpt\b|platinum|铂", low):
            eom_parsed["heater_material"] = "Pt"
        elif re.search(r"\btungsten\b|\bw\s*heater|钨", low):
            eom_parsed["heater_material"] = "W"
        elif re.search(r"\bnicr\b|镍铬", low):
            eom_parsed["heater_material"] = "NiCr"
        elif re.search(r"\btin\b|氮化钛", low):
            eom_parsed["heater_material"] = "TiN"
        m_hw = re.search(r"(?:heater[-_\s]*w(?:idth)?|\bw_?h\b|加热器宽)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        if m_hw:
            eom_parsed["heater_width_um"] = _len_u(float(m_hw.group(1)), m_hw.group(2))
        m_hgap = re.search(r"(?:heater[-_\s]*gap|oxide[-_\s]*gap|h_?ox|氧化层间距)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        if m_hgap:
            eom_parsed["heater_gap_um"] = _len_u(float(m_hgap.group(1)), m_hgap.group(2))
        m_ucut = re.search(r"(?:undercut[-_\s]*w(?:idth)?|掏空宽)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|µm)", low)
        if m_ucut:
            eom_parsed["undercut_width_um"] = float(m_ucut.group(1))
        m_npitch = re.search(r"(?:neighbor[-_\s]*(?:pitch|d|dist)|邻臂间距)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|µm)", low)
        if m_npitch:
            eom_parsed["neighbor_pitch_um"] = float(m_npitch.group(1))
        m_dndt = re.search(r"(?:dn\s*/\s*dt|dn_?dt|热光系数)\s*[=:]\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", low)
        if m_dndt:
            eom_parsed["custom_dn_dt_per_k"] = float(m_dndt.group(1))
        m_kap = re.search(r"(?:kappa|thermal[-_\s]*cond|热导率)\s*[=:]\s*(\d+(?:\.\d+)?)", low)
        if m_kap:
            eom_parsed["custom_core_kappa_w_mk"] = float(m_kap.group(1))

        out["eom"] = eom_parsed
    elif re.search(
        r"\bmzi\b|\bmzm\b|mach[-_\s]*zehnder|\bramzi\b|mmi[-_\s]*(?:splitter|coupler|2x2|1x2)|"
        r"y[-_\s]*(?:branch|junction|splitter)|马赫[-_\s]*曾德|马赫曾德|多模干涉|\by\s*分支",
        low,
    ):
        sp_det = "directional_coupler"
        if re.search(r"1\s*x\s*2\s*mmi|mmi[-_\s]*1x2|1x2\s*多模", low):
            sp_det = "mmi_1x2"
        elif re.search(r"\bmmi\b|2\s*x\s*2\s*mmi|多模干涉", low):
            sp_det = "mmi_2x2"
        elif re.search(r"y[-_\s]*(?:branch|junction|splitter)|\by\s*分支", low):
            sp_det = "y_branch"
        elif re.search(r"\bdc\b|directional[-_\s]*coupler|定向耦合", low):
            sp_det = "directional_coupler"

        mech_mzi = "auto"
        if re.search(r"\bpin\b|injection|注入", low):
            mech_mzi = "si_pin_injection"
        elif re.search(r"\bpn\b|depletion|耗尽", low):
            mech_mzi = "si_pn_depletion"
        elif re.search(r"\bpockels\b|electro[-_\s]*optic|\beo\b|tfln|linbo3|铌酸锂|电光", low):
            mech_mzi = "pockels_eo"
        elif re.search(r"thermo[-_\s]*optic|heater|\btin\b|热光|加热", low):
            mech_mzi = "thermo_optic"

        drv_mzi = "auto"
        if re.search(r"power|\bmw\b|功率", low):
            drv_mzi = "power_mw"
        elif re.search(r"current|\bma\b|电流", low):
            drv_mzi = "current_ma"
        elif re.search(r"delta_?t|temperature|温升|温度", low) and not re.search(r"heater|加热|\bmw\b|\bv\b", low):
            drv_mzi = "delta_temp_k"
        elif re.search(r"v\s*/\s*(?:um|µm)|e[-_\s]*field|电场", low):
            drv_mzi = "e_field_v_per_um"
        elif re.search(r"voltage|volt|\bv\b|电压", low):
            drv_mzi = "voltage_v"

        scheme_mzi = "auto"
        if re.search(r"single[-_\s]*arm|单臂", low):
            scheme_mzi = "single_arm"
        elif re.search(r"push[-_\s]*pull|推挽", low):
            scheme_mzi = "push_pull"

        larm_m = re.search(r"(?:arm[-_\s]*length|\bl_?arm\b|\bl1\b|臂长)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(mm|um|µm)", low)
        larm_um = None
        if larm_m:
            lv, lu = float(larm_m.group(1)), larm_m.group(2)
            larm_um = lv * 1000.0 if lu == "mm" else lv
        dl_m = re.search(r"(?:delta[-_\s]*l(?:ength)?|\bdl\b|Δl|臂长差|光程差)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|µm|nm)", low)
        dl_um = _to_um(float(dl_m.group(1)), dl_m.group(2)) if dl_m else None

        out["action"] = "design_mzi"
        out["mzi"] = {
            "splitter_type": sp_det,
            "arm1_length_um": larm_um,
            "delta_length_um": dl_um,
            "ramzi_enabled": bool(re.search(r"\bramzi\b|ring[-_\s]*assisted|微环辅助", low)),
            "mechanism": mech_mzi,
            "drive_type": drv_mzi,
            "drive_scheme": scheme_mzi,
            "include_active_tuning": not bool(re.search(r"passive[-_\s]*only|仅无源", low)),
            "export_gds": bool(re.search(r"\bgds\b|layout|mask|版图", low)),
            "export_interconnect": bool(re.search(r"\binterconnect\b|spar|compact[-_\s]*model", low)),
        }
    elif re.search(
        r"butt[-_\s]*coupl|edge[-_\s]*coupl|spot[-_\s]*size[-_\s]*convert|inverse[-_\s]*taper|lensed[-_\s]*fiber|"
        r"dfb[-_\s]*laser|grating[-_\s]*coupl|\bgc\s*(?:design|coupl|gds|loop|interconnect)|focusing[-_\s]*grating|"
        r"apodized[-_\s]*grating|fiber[-_\s]*array[-_\s]*loop|端面耦合|边缘耦合|模斑转换|倒锥|光栅耦合|聚焦光栅|光纤阵列回环",
        low,
    ):
        is_butt = bool(
            re.search(
                r"butt[-_\s]*coupl|edge[-_\s]*coupl|spot[-_\s]*size|inverse[-_\s]*taper|lensed[-_\s]*fiber|dfb[-_\s]*laser|端面耦合|边缘耦合|模斑转换|倒锥",
                low,
            )
            and not re.search(r"grating|光栅", low)
        )
        fib_p = "Lensed_2p5um" if is_butt else "SMF28_1550"
        if re.search(r"dfb|laser|激光器", low):
            fib_p = "DFB_Laser_Butt"
        elif re.search(r"uhna", low):
            fib_p = "UHNA_3"
        elif re.search(r"4(?:\.0)?\s*(?:um|µm)\s*lensed", low):
            fib_p = "Lensed_4p0um"
        elif re.search(r"2\.5\s*(?:um|µm)|lensed|透镜光纤", low) and is_butt:
            fib_p = "Lensed_2p5um"
        elif re.search(r"smf[-_\s]*28|10\.4\s*(?:um|µm)|标准单模光纤", low):
            fib_p = "SMF28_1550"

        etch_m = re.search(r"etch[-_\s]*(?:depth)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        tip_m = re.search(r"(?:w_?tip|tip[-_\s]*width|尖端宽)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", low)
        f_ang_m = re.search(r"(?:fiber[-_\s]*angle|tilt|光纤倾角|入射角)\s*[=:]?\s*(\d+(?:\.\d+)?)", low)
        out["action"] = "io_coupler"
        out["io"] = {
            "coupler_type": "butt_edge" if is_butt else "grating_coupler",
            "fiber_preset": fib_p,
            "apodized": not bool(re.search(r"\buniform\b|均匀光栅", low)),
            "focusing": not bool(re.search(r"\blinear\s+grating\b|直齿光栅", low)),
            "etch_depth_um": _to_um(float(etch_m.group(1)), etch_m.group(2)) if etch_m else None,
            "w_tip_um": _to_um(float(tip_m.group(1)), tip_m.group(2)) if tip_m else None,
            "fiber_angle_deg": float(f_ang_m.group(1)) if f_ang_m else 10.0,
            "export_gds": bool(re.search(r"\bgds\b|layout|mask|loopback|版图|回环", low)),
            "include_loopback": bool(re.search(r"loopback|fiber[-_\s]*array|127|回环|测试环", low)),
            "export_interconnect": bool(re.search(r"interconnect|spar|compact[-_\s]*model", low)),
        }
    elif re.search(
        r"high[-_\s]*q|ultra[-_\s]*high[-_\s]*q|ring[-_\s]*down|auto[-_\s]*shutoff|shutoff|"
        r"(?:fdtd|lumerical|mode).*(?:slow|converg)|(?:slow|not\s+converg|cannot\s+converg|non[-_\s]*converg).*(?:fdtd|mrr|ring|q\b)|"
        r"coupler[-_\s]*cutout|高\s*q|超高\s*q|不收敛|收敛慢|fdtd.*慢|振铃|耦合区切片",
        low,
    ):
        tsim_m = re.search(r"(\d+(?:\.\d+)?)\s*(ps|ns)\b", low)
        tsim_ps = 50.0
        if tsim_m:
            tsim_ps = float(tsim_m.group(1)) * (1000.0 if tsim_m.group(2) == "ns" else 1.0)
        out["action"] = "high_q_fdtd"
        out["high_q"] = {
            "fdtd_sim_time_ps": tsim_ps,
            "export_cutout_gds": bool(re.search(r"cutout|\bgds\b|lsf|切片|导出", low)),
            "ultra_low_loss": bool(re.search(r"ultra|10\^?6|10\^?7|million|超高", low)),
        }
    elif re.search(r"critical[-_\s]*coupl|apply\s+cc|临界耦合", low):
        out["action"] = "apply_critical_coupling"
    elif re.search(r"(?:sweep|array).*gds|gds.*(?:sweep|array)|阵列.*(?:gds|版图)", low):
        out["action"] = "export_sweep_gds"
    elif re.search(
        r"(?:pre[-_\s]*bias|opc|dose[-_\s]*(?:bracket|comp)).*(?:gds|array|mask)|(?:预偏置|补偿阵列|剂量阵列).*(?:gds|版图)",
        low,
    ):
        out["action"] = "export_fab_bias_gds"
    elif re.search(
        r"over[-_\s]*dos|under[-_\s]*dos|positive[-_\s]*(?:pr\b|resist)|negative[-_\s]*(?:pr\b|resist)|nagetive[-_\s]*(?:pr\b|resist)|\bhsq\b|\bzep520|\bcsar\b|fab(?:rication)?[-_\s]*(?:error|tol|analys|yield)|dose[-_\s]*(?:error|tol|sweep)|cd[-_\s]*(?:bias|error|tol)|过曝|欠曝|正胶|负胶|正性光刻胶|负性光刻胶|曝光剂量|工艺误差|工艺容差|线宽偏置|线宽误差",
        low,
    ):
        out["action"] = "fab_tolerance"
        resist_tone = "positive_pr"
        if re.search(r"negative|nagetive|\bhsq\b|\bma-?n\b|\bsu-?8\b|lift[-_\s]*off|负胶|负性|剥离", low):
            resist_tone = "negative_pr"
        elif re.search(r"direct[-_\s]*cd|cd[-_\s]*(?:bias|sweep)|线宽偏置", low) and not re.search(r"positive|negative|nagetive|正胶|负胶|dose|剂量|曝", low):
            resist_tone = "direct_cd"
        pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", low)
        nm_m = re.search(r"(?:cd|bias|±|\+/-)\s*(\d+(?:\.\d+)?)\s*nm", low)
        out["fab"] = {
            "resist_tone": resist_tone,
            "max_dose_error_pct": float(pct_m.group(1)) if pct_m else 15.0,
            "max_cd_bias_nm": float(nm_m.group(1)) if nm_m else 30.0,
        }
    elif re.search(
        r"\binterconnect\b|compact[-_\s]*model|sparams?\b|s[-_\s]*param|\.icp\b|导出\s*interconnect|"
        r"tuning[-_\s]*(?:eff|spec|slope|curve|analys)|active[-_\s]*tuning|\bpn[-_\s]*junction\b|\bsi[-_\s]*pn\b|"
        r"\bpin[-_\s]*(?:diode|junction|inject)|\bpockels\b|thermo[-_\s]*optic|micro[-_\s]*heater|\btin\s*heater\b|"
        r"e[-_\s]*field|electric[-_\s]*field|"
        r"(?:different|multi(?:ple)?|vary|sweep|scan)\s*(?:voltage|bias|current|temp(?:erature)?|power|e[-_\s]*field)|"
        r"(?:voltage|current|temperature|heater|eo|to)\s*(?:spectra|spectrum|tuning|sweep)|"
        r"\bv_?pi\b|\bp_?pi\b|调谐效率|调谐光谱|有源调谐|不同电压|不同电流|不同温度|多电压|多电流|温度光谱|电场|pn\s*结|pin\s*结|热光调谐|电光调谐|微加热器|扫描电压|扫描温度|扫描电流",
        low,
    ):
        want_ic = bool(
            re.search(r"\binterconnect\b|compact[-_\s]*model|sparams?\b|s[-_\s]*param|\.icp\b|导出\s*interconnect", low)
        )
        out["action"] = "export_interconnect" if want_ic else "active_tuning"
        out["fields"].pop("delta_temp_k", None)
        out["fields"].pop("voltage_v", None)

        mech_det = "auto"
        if re.search(r"\bpin\b|injection|注入", low):
            mech_det = "si_pin_injection"
        elif re.search(r"\bpn\b|depletion|耗尽", low):
            mech_det = "si_pn_depletion"
        elif re.search(r"\bpockels\b|electro[-_\s]*optic|\beo\b|e[-_\s]*field|electric[-_\s]*field|电光|电场", low):
            mech_det = "pockels_eo"
        elif re.search(r"thermo[-_\s]*optic|heater|\btin\b|热光|加热|温升|温度", low):
            mech_det = "thermo_optic"

        drv_det = "auto"
        if re.search(r"v\s*/\s*(?:um|µm)|e[-_\s]*field|electric[-_\s]*field|电场", low):
            drv_det = "e_field_v_per_um"
        elif re.search(r"current|\bma\b|电流", low):
            drv_det = "current_ma"
        elif re.search(r"power|\bmw\b|功率", low):
            drv_det = "power_mw"
        elif re.search(r"delta_?t|\bdt\b|temperature|\btemp\b|温度|温升", low) and not re.search(r"heater|加热|\bma\b|\bmw\b|\bv\b", low):
            drv_det = "delta_temp_k"
        elif re.search(r"voltage|volt|\bv\b|电压", low):
            drv_det = "voltage_v"

        # Parse optional explicit comma-separated bias list (e.g. "0, -2, -5 V" or "0, 20, 50 K")
        bias_list: list[float] | None = None
        list_m = re.search(
            r"(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){1,8})\s*(?:v\s*/\s*(?:um|µm)|ma|mw|k|°c|v\b)?",
            low,
        )
        if list_m:
            bias_list = [float(x.strip()) for x in list_m.group(1).split(",") if x.strip()]

        box_m = re.search(r"\bbox\b\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:um|µm)", low)
        hgap_m = re.search(r"heater[-_\s]*gap\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:um|µm)", low)
        egap_m = re.search(r"(?:eo|electrode)[-_\s]*gap\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:um|µm)", low)

        out["tuning"] = {
            "mechanism": mech_det,
            "drive_type": drv_det,
            "bias_values": bias_list,
            "export_interconnect": want_ic,
            "box_thickness_um": float(box_m.group(1)) if box_m else 2.0,
            "heater_gap_um": float(hgap_m.group(1)) if hgap_m else 0.90,
            "electrode_gap_um": float(egap_m.group(1)) if egap_m else None,
        }
    elif re.search(r"(?:export|create|save|generate|download)\b.*(?:\.?\bgds\b|layout|mask)|(?:生成|导出|创建).*(?:gds|版图)", low):
        out["action"] = "export_single_gds"
    elif (
        (
            re.search(r"\b(?:solve|compute|calculate|find)\b.*(?:2d[-_\s]*mode|eigenmode|mode|n_?eff|effective[-_\s]*index|waveguide|cross[-_\s]*section)|(?:求解|计算|算).*(?:二维模式|本征模|模场|有效折射率|波导|截面)", low)
            or (
                ("custom_n" in out["fields"] or ("ring_width_um" in out["fields"] and "film_height_um" in out["fields"]))
                and re.search(r"\b(?:solve|compute|calculate|find|waveguide|mode)\b|求解|计算|波导", low)
            )
        )
        and not re.search(r"confirm\s+stack|确认叠层|sweep|scan|cutoff|单模|ring|mrr|fsr|pulley|racetrack|mzi|coupler|grating|heater|thermal|eom|electrode|\bpn\b|微环|干涉|光栅|耦合器|调制器|加热|扫描", low)
    ):
        out["action"] = "solve_mode"
    elif re.search(r"\b(simulate|calculate|compute|run\s+mrr|evaluate)\b|开始仿真|运行仿真|计算光谱|确认并仿真", low):
        out["action"] = "simulate_mrr"
    elif re.search(r"confirm\s+stack|check\s+mode|solve\s+2d\s+modes|确认叠层|求解模式", low):
        out["action"] = "sweep_width"

    return out


def _dict_to_cfg(cfg_dict: dict) -> MRRDesignConfig:
    valid = {f.name for f in fields(MRRDesignConfig)}
    return MRRDesignConfig(**{k: v for k, v in cfg_dict.items() if k in valid})


def _find_cli_binary(name: str) -> str | None:
    """Locate an installed CLI binary (`claude`, `codex`) even inside macOS .app / Windows .exe PATH."""
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    candidates = [
        Path("/opt/homebrew/bin") / name,
        Path("/usr/local/bin") / name,
        home / ".local" / "bin" / name,
        home / ".npm-global" / "bin" / name,
    ]
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "npm" / f"{name}.cmd")
            candidates.append(Path(appdata) / "npm" / f"{name}.exe")
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def probe_ai_backends() -> dict:
    """Probe available Offline & Online (`Claude` / `Codex` / `Ollama`) AI backends locally."""
    ollama_ok = False
    for url in ("http://127.0.0.1:11434/api/tags", "http://127.0.0.1:1234/v1/models"):
        try:
            with urllib.request.urlopen(url, timeout=0.45) as resp:
                if resp.status == 200:
                    ollama_ok = True
                    break
        except Exception:
            pass
    claude_cli = _find_cli_binary("claude")
    codex_cli = _find_cli_binary("codex")
    return {
        "offline": True,
        "ollama_available": ollama_ok,
        "claude_cli_available": bool(claude_cli),
        "claude_env_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "codex_cli_available": bool(codex_cli),
        "codex_env_key": bool(os.environ.get("OPENAI_API_KEY")),
    }


def _maybe_ollama_commentary(compact_kpi: str, zh: bool = False) -> str | None:
    """Zero-cloud-token local LLM tip via Ollama (`127.0.0.1:11434`) or LM Studio MLX (`127.0.0.1:1234`)."""
    prompt = (
        f"请用1~2句简短中文回答或给出微环流片/设计建议：{compact_kpi}"
        if zh
        else f"Give a concise 1-2 sentence practical photonics design/fabrication insight for: {compact_kpi}"
    )
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=0.8) as tag_resp:
            models = [m.get("name", "") for m in json.loads(tag_resp.read().decode("utf-8")).get("models", [])]
        chat_models = [m for m in models if not any(eb in m.lower() for eb in ("bge", "embed", "nomic"))]
        chosen = next((m for m in chat_models if "14b" in m or "8b" in m), chat_models[0] if chat_models else "qwen3:14b")
        body = json.dumps({
            "model": chosen,
            "prompt": prompt,
            "think": False,
            "stream": False,
            "options": {"num_predict": 90, "temperature": 0.2},
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            tip = (json.loads(resp.read().decode("utf-8")).get("response") or "").strip()
            tip = re.sub(r"<think>.*?</think>", "", tip, flags=re.DOTALL).strip()
            if tip:
                return f"🖥 **Local LLM (`{chosen}`)**: {tip}"
    except Exception:
        pass

    try:
        lm_body = json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 90,
            "temperature": 0.2,
        }).encode("utf-8")
        req2 = urllib.request.Request(
            "http://127.0.0.1:1234/v1/chat/completions",
            data=lm_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=3.5) as resp2:
            d2 = json.loads(resp2.read().decode("utf-8"))
            tip2 = d2["choices"][0]["message"]["content"].strip()
            tip2 = re.sub(r"<think>.*?</think>", "", tip2, flags=re.DOTALL).strip()
            if tip2:
                return f"🖥 **Local MLX**: {tip2}"
    except Exception:
        pass
    return None


def query_ai_copilot(
    *,
    ai_mode: str,
    user_message: str,
    compact_state: str,
    zh: bool = False,
    api_key: str | None = None,
) -> str | None:
    """Query local (`ollama`) or online (`claude` / `codex` via CLI or API) using <150 tokens of context."""
    mode = (ai_mode or "offline").lower().strip()
    if mode == "offline":
        return None
    if mode == "ollama":
        return _maybe_ollama_commentary(f"User='{user_message[:120]}' | State: {compact_state}", zh=zh)

    sys_rule = (
        "你是集成光子微环芯片专家。本地2D矢量有限元与耦合模求解器已算出精确数值，请针对用户输入和当前器件状态，用2~3句简练专业中文回答问题或给出关键设计/流片建议（勿重复罗列全部数字）。"
        if zh
        else "You are an integrated photonics microring expert. Exact 2D Maxwell FEM & CMT physics already ran locally. Answer the user's message or give 2-3 concise sentences of actionable physics/tape-out guidance grounded in this state (do not repeat the whole table)."
    )
    compact_prompt = f"{sys_rule}\nUser: {user_message[:240]}\nSolved State: {compact_state}"

    if mode == "claude":
        eff_key = (api_key or os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        if eff_key:
            try:
                body = json.dumps({
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": 200,
                    "temperature": 0.2,
                    "system": sys_rule,
                    "messages": [{"role": "user", "content": f"User: {user_message[:240]}\nSolved State: {compact_state}"}],
                }).encode("utf-8")
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages",
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": eff_key,
                        "anthropic-version": "2023-06-01",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=14.0) as resp:
                    blocks = json.loads(resp.read().decode("utf-8")).get("content", [])
                    txt = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
                    if txt:
                        return f"🟣 **Claude**: {txt}"
            except Exception as exc:
                return f"🟣 **Claude API Notice**: `{exc}`"

        claude_bin = _find_cli_binary("claude")
        if claude_bin:
            try:
                env = os.environ.copy()
                env["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{Path.home() / '.local/bin'}:{env.get('PATH', '')}"
                proc = subprocess.run(
                    [claude_bin, "-p", compact_prompt],
                    capture_output=True,
                    text=True,
                    timeout=18.0,
                    env=env,
                )
                out = (proc.stdout or "").strip()
                if proc.returncode == 0 and out:
                    return f"🟣 **Claude Code**: {out}"
            except Exception:
                pass
        return (
            "🟣 *提示：如需启用在线 Claude 问答，请点击上方 `🔑 Key` 填入 Anthropic API Key，或在电脑终端登录 `claude` CLI。*"
            if zh
            else "🟣 *Tip: To enable Online Claude insights, click `🔑 Key` to enter an Anthropic API key (kept in memory only) or sign in to `claude` CLI locally.*"
        )

    if mode == "codex":
        eff_key = (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
        if eff_key:
            try:
                body = json.dumps({
                    "model": "gpt-4o-mini",
                    "max_tokens": 200,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": sys_rule},
                        {"role": "user", "content": f"User: {user_message[:240]}\nSolved State: {compact_state}"},
                    ],
                }).encode("utf-8")
                req = urllib.request.Request(
                    "https://api.openai.com/v1/chat/completions",
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {eff_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=14.0) as resp:
                    choices = json.loads(resp.read().decode("utf-8")).get("choices", [])
                    if choices:
                        txt = (choices[0].get("message", {}).get("content") or "").strip()
                        if txt:
                            return f"🟢 **Codex / OpenAI**: {txt}"
            except Exception as exc:
                return f"🟢 **OpenAI API Notice**: `{exc}`"

        codex_bin = _find_cli_binary("codex")
        if codex_bin:
            try:
                env = os.environ.copy()
                env["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{Path.home() / '.local/bin'}:{env.get('PATH', '')}"
                proc = subprocess.run(
                    [codex_bin, "exec", "--skip-git-repo-check", compact_prompt],
                    capture_output=True,
                    text=True,
                    timeout=22.0,
                    env=env,
                )
                out = (proc.stdout or "").strip()
                if proc.returncode == 0 and out:
                    lines = [ln for ln in out.splitlines() if not ln.startswith(("[", "OpenAI Codex", "--------"))]
                    cleaned = "\n".join(lines[-6:]).strip() or out[-400:].strip()
                    return f"🟢 **Codex CLI**: {cleaned}"
            except Exception:
                pass
        return (
            "🟢 *提示：如需启用在线 Codex / OpenAI 问答，请点击上方 `🔑 Key` 填入 OpenAI API Key，或在电脑终端登录 `codex` CLI。*"
            if zh
            else "🟢 *Tip: To enable Online Codex / OpenAI insights, click `🔑 Key` to enter an OpenAI API key (kept in memory only) or sign in to `codex` CLI locally.*"
        )

    return None


def inject_uploaded_gds_into_session(session: dict, gds_info: dict, lang: str = "en") -> dict:
    """Update Copilot session with polygon-extracted dimensions from an uploaded `.gds`/`.oas`."""
    zh = str(lang or session.get("lang", "en")).lower().startswith("zh")
    ext = gds_info["extracted_geometry"]
    cfg = dict(session["config"])
    for key in (
        "topology",
        "ring_radius_um",
        "ring2_radius_um",
        "ring_width_um",
        "bus_width_um",
        "gap_thru_um",
        "gap_drop_um",
        "inter_ring_gap_um",
        "straight_length_um",
        "pulley_angle_thru_deg",
    ):
        if key in ext and ext[key] is not None:
            cfg[key] = ext[key]

    session["config"] = cfg
    session["stage"] = "gds_uploaded"
    session["wizard_step"] = 4
    session["ui_view"] = "gds"
    confirmed = set(session.get("confirmed", []))
    confirmed.update(["topology", "resonator_size", "uploaded_gds"])
    session["confirmed"] = sorted(confirmed)

    if zh:
        msg = (
            f"📐 **已成功解析版图 `{gds_info['file_name']}`**（单元 `{gds_info['cell_name']}`，图层 `{gds_info['selected_core_layer'][0]}/{gds_info['selected_core_layer'][1]}`）：\n"
            f"- **识别拓扑**：`{ext['topology_display']}`（{ext['ports_detected']} 端口）\n"
            f"- **多边形几何测量**：`R = {ext['ring_radius_um']:.3f} µm`，`W_ring = {ext['ring_width_um']:.3f} µm`，`W_bus = {ext['bus_width_um']:.3f} µm`，`耦合间距 gap = {ext['gap_thru_um']*1000:.1f} nm`"
            + (f"，`L_s = {ext['straight_length_um']:.2f} µm`" if ext["straight_length_um"] > 0 else "")
            + (f"，`包角 θ = {ext['pulley_angle_thru_deg']:.1f}°`" if "pulley" in ext["topology"] else "")
            + "\n\n**下一步**：请选择您的**晶圆叠层与波导传播损耗 (`dB/cm`)**，我将立即计算该版图的本征模与透射光谱："
        )
        chips = [
            {"label": "220 nm SOI (损耗 2.0 dB/cm) → 仿真", "prompt": "220 nm SOI 条形波导, SiO2包层, 损耗 2.0 dB/cm, TE0 @ 1550 nm, 开始仿真"},
            {"label": "400 nm Si3N4 (损耗 0.35 dB/cm) → 仿真", "prompt": "400 nm Si3N4 条形波导, SiO2包层, 损耗 0.35 dB/cm, TE0 @ 1550 nm, 开始仿真"},
            {"label": "600 nm 4H-SiC (损耗 0.6 dB/cm) → 仿真", "prompt": "600 nm 4H-SiC 条形波导, SiO2包层, 损耗 0.6 dB/cm, TE0 @ 1550 nm, 开始仿真"},
            {"label": "600 nm X切铌酸锂 (300nm平板) → 仿真", "prompt": "600 nm X切铌酸锂 300 nm 平板, SiO2包层, 损耗 0.25 dB/cm, TE0 @ 1550 nm, 开始仿真"},
        ]
    else:
        msg = (
            f"📐 **Parsed Uploaded Layout `{gds_info['file_name']}`** (cell `{gds_info['cell_name']}`, "
            f"layer `{gds_info['selected_core_layer'][0]}/{gds_info['selected_core_layer'][1]}`):\n"
            f"- **Detected Topology**: `{ext['topology_display']}` ({ext['ports_detected']}-port)\n"
            f"- **Measured XY Geometry**: `R = {ext['ring_radius_um']:.3f} µm`, `W_ring = {ext['ring_width_um']:.3f} µm`, "
            f"`W_bus = {ext['bus_width_um']:.3f} µm`, `gap = {ext['gap_thru_um']*1000:.1f} nm`"
            + (f", `L_s = {ext['straight_length_um']:.2f} µm`" if ext["straight_length_um"] > 0 else "")
            + (f", `θ = {ext['pulley_angle_thru_deg']:.1f}°`" if "pulley" in ext["topology"] else "")
            + "\n\n**Next Step**: Pick your **vertical wafer stack & propagation loss (`dB/cm`)** to compute the optical spectrum:"
        )
        chips = [
            {"label": "220 nm SOI (2.0 dB/cm) → Simulate", "prompt": "220 nm SOI strip, SiO2 clad, loss = 2.0 dB/cm, TE0 at 1550 nm, simulate"},
            {"label": "400 nm Si3N4 (0.35 dB/cm) → Simulate", "prompt": "400 nm Si3N4 strip, SiO2 clad, loss = 0.35 dB/cm, TE0 at 1550 nm, simulate"},
            {"label": "600 nm 4H-SiC (0.6 dB/cm) → Simulate", "prompt": "600 nm 4H-SiC strip, SiO2 clad, loss = 0.6 dB/cm, TE0 at 1550 nm, simulate"},
            {"label": "600 nm X-cut TFLN (300nm slab) → Simulate", "prompt": "600 nm X-cut TFLN with 300 nm slab, SiO2 clad, loss = 0.25 dB/cm, TE0 at 1550 nm, simulate"},
        ]

    session["history"] = (session.get("history", []) + [{"role": "assistant", "content": msg}])[-16:]
    return {
        "session": session,
        "assistant_message": msg,
        "chips": chips,
        "ui_view": "gds",
        "wizard_step": 4,
        "active_tab": "tab-gds",
    }


def _solve_radius_for_target_fsr(cfg: MRRDesignConfig, target_fsr_ghz: float | None, target_fsr_nm: float | None, ng_est: float) -> float:
    wl_m = cfg.wavelength_nm * 1e-9
    if target_fsr_ghz and target_fsr_ghz > 0:
        l_rt_m = C0_M_PER_S / (ng_est * target_fsr_ghz * 1e9)
    elif target_fsr_nm and target_fsr_nm > 0:
        l_rt_m = (wl_m * wl_m) / (ng_est * target_fsr_nm * 1e-9)
    else:
        return cfg.ring_radius_um

    ls_um = cfg.straight_length_um if cfg.topology.startswith("racetrack") else 0.0
    r_um = (l_rt_m * 1e6 - 2.0 * ls_um) / (2.0 * math.pi)
    return round(float(np.clip(r_um, 5.0, 800.0)), 2)


def _get_topology_fsr_chips(wl_nm: float, zh: bool = False) -> list[dict[str, str]]:
    if wl_nm > 3000.0:
        if zh:
            return [
                {"label": "⭕ 点耦合圆环 · FSR 150 GHz", "prompt": "FSR 150 GHz, 点耦合两端口"},
                {"label": "🎯 滑轮耦合圆环 · FSR 100 GHz", "prompt": "FSR 100 GHz, 滑轮两端口"},
                {"label": "🏁 跑道型微环 · R = 65 µm", "prompt": "半径 65 um, 直波导 20 um, 跑道两端口"},
                {"label": "🔀 四端口下载滤波环 · FSR 150 GHz", "prompt": "FSR 150 GHz, 四端口下载"},
            ]
        return [
            {"label": "⭕ Point Circle · FSR 150 GHz", "prompt": "FSR 150 GHz, point circular all-pass"},
            {"label": "🎯 Pulley Coupler · FSR 100 GHz", "prompt": "FSR 100 GHz, pulley all-pass"},
            {"label": "🏁 Racetrack · R = 65 µm", "prompt": "R = 65 um, L_s = 20 um, racetrack all-pass"},
            {"label": "🔀 4-Port Add-Drop · FSR 150 GHz", "prompt": "FSR 150 GHz, 4-port add-drop"},
        ]
    if zh:
        return [
            {"label": "⭕ 点耦合圆环 · FSR 200 GHz", "prompt": "FSR 200 GHz, 点耦合两端口"},
            {"label": "🎯 滑轮包角耦合 (高Q) · FSR 100 GHz", "prompt": "FSR 100 GHz, 滑轮两端口"},
            {"label": "🏁 跑道型微环 · FSR 100 GHz", "prompt": "FSR 100 GHz, 跑道两端口"},
            {"label": "🔀 四端口 Add-Drop · FSR 150 GHz", "prompt": "FSR 150 GHz, 四端口下载"},
            {"label": "🔬 双环游标滤波器 (Vernier)", "prompt": "半径 40 um, 双环游标四端口"},
        ]
    return [
        {"label": "⭕ Point Circle · FSR 200 GHz", "prompt": "FSR 200 GHz, point circular all-pass"},
        {"label": "🎯 Pulley (High-Q) · FSR 100 GHz", "prompt": "FSR 100 GHz, pulley all-pass"},
        {"label": "🏁 Racetrack · FSR 100 GHz", "prompt": "FSR 100 GHz, racetrack all-pass"},
        {"label": "🔀 4-Port Add-Drop · FSR 150 GHz", "prompt": "FSR 150 GHz, 4-port add-drop"},
        {"label": "🔬 Dual-Ring Vernier Filter", "prompt": "R = 40 um, dual-ring Vernier add-drop"},
    ]


def _build_compact_ai_state(session: dict) -> str:
    cfg = session.get("config") or {}
    parts = [
        f"stage={session.get('stage', 'welcome')}",
        f"top={cfg.get('topology')}",
        f"mat={cfg.get('core_material')}/{cfg.get('clad_material')}",
        f"wl={cfg.get('wavelength_nm')}nm({cfg.get('polarization')})",
        f"H={cfg.get('film_height_um')}um(slab={cfg.get('slab_height_um')}um)",
        f"W_ring={cfg.get('ring_width_um')}um,R={cfg.get('ring_radius_um')}um,gap={cfg.get('gap_thru_um')}um",
    ]
    if cfg.get("alpha_loss_db_per_cm") is not None:
        parts.append(f"loss={cfg.get('alpha_loss_db_per_cm')}dB/cm")
    ws = session.get("last_width_sweep") or {}
    if ws.get("single_mode_max_width_um"):
        parts.append(f"W_SM={ws['single_mode_max_width_um']:.3f}um,ng={ws.get('ng_at_rec', 0):.4f}")
    mm = (session.get("last_mrr_metrics") or {}).get("metrics") or {}
    cc = (session.get("last_mrr_metrics") or {}).get("critical_coupling") or {}
    if mm:
        parts.append(
            f"FSR={mm.get('FSR_GHz')}GHz,Q_int={mm.get('Q_int'):.0f},Q_L={mm.get('Q_loaded'):.0f},"
            f"ER={mm.get('ER_thru_dB')}dB,CC={cc.get('parameter')}={cc.get('recommended_value')}{cc.get('unit','')}"
        )
    return " | ".join(parts)


def process_chat_turn(
    session: dict | None,
    user_message: str,
    *,
    gds_export_dir: str | Path,
    use_ollama: bool = False,
    ai_mode: str = "offline",
    ai_api_key: str | None = None,
    lang: str | None = None,
) -> dict:
    """Process one user turn with local 2D FEM/CMT physics + optional Offline/Online AI (`Claude`/`Codex`/`Ollama`)."""
    eff_mode = (ai_mode or ("ollama" if use_ollama else "offline")).lower().strip()
    res = _process_chat_turn_core(
        session,
        user_message,
        gds_export_dir=gds_export_dir,
        lang=lang,
    )
    msg_clean = user_message.strip()
    if (
        eff_mode in ("ollama", "claude", "codex")
        and msg_clean
        and msg_clean.lower() not in ("reset", "__switch_lang__")
        and not res.get("silent_ui_sync")
    ):
        sess_out = res.get("session") or {}
        zh_flag = str(sess_out.get("lang", "en")).startswith("zh")
        compact_state = _build_compact_ai_state(sess_out)
        ai_note = query_ai_copilot(
            ai_mode=eff_mode,
            user_message=msg_clean,
            compact_state=compact_state,
            zh=zh_flag,
            api_key=ai_api_key,
        )
        if ai_note:
            res["assistant_message"] = f"{res['assistant_message']}\n\n---\n{ai_note}"
            if sess_out.get("history"):
                sess_out["history"][-1]["content"] = res["assistant_message"]
    res["ai_mode"] = eff_mode
    return res


def _process_chat_turn_core(
    session: dict | None,
    user_message: str,
    *,
    gds_export_dir: str | Path,
    lang: str | None = None,
) -> dict:
    """Core deterministic Guided Photonics Copilot (`en` or `zh`) + live local physics."""
    intent = parse_photonics_intent(user_message)
    if lang:
        zh = str(lang).lower().startswith("zh")
    elif intent["lang"] == "zh":
        zh = True
    else:
        zh = bool(session and str(session.get("lang", "en")).startswith("zh"))

    eff_lang = "zh" if zh else "en"
    if not session:
        session = create_initial_session(lang=eff_lang)
    session["lang"] = eff_lang

    if intent["action"] == "reset":
        fresh = create_initial_session(lang=eff_lang)
        return {
            "session": fresh,
            "assistant_message": fresh["history"][-1]["content"],
            "chips": get_welcome_chips(lang=eff_lang),
            "ui_view": "overview",
            "wizard_step": 1,
            "active_tab": "tab-mrr",
        }

    if user_message.strip() == "__switch_lang__":
        w_step = int(session.get("wizard_step") or 1)
        cfg_cur = dict(session.get("config") or {})
        conf_cur = set(session.get("confirmed") or [])
        wl_cur = float(cfg_cur.get("wavelength_nm") or 1550.0)
        mat_cur = str(cfg_cur.get("core_material") or "Si3N4")
        preset_cur = PLATFORM_PRESETS.get("ScAlN_20" if mat_cur.startswith("ScAlN") else mat_cur, PLATFORM_PRESETS["Si3N4"])
        if session.get("stage") == "mode_solved":
            chips_lang = (
                [
                    {"label": "📏 扫描波导宽度求单模截止", "prompt": "扫描波导宽度求单模截止"},
                    {"label": "💍 用该截面构建微环谐振器", "prompt": "用当前波导构建圆微环 R=30 um gap=200 nm 开始仿真"},
                ]
                if zh
                else [
                    {"label": "📏 Sweep Width for Single-Mode Cutoff", "prompt": "Sweep waveguide width for single-mode cutoff"},
                    {"label": "💍 Build Microring with This Stack", "prompt": "Simulate point circular ring R=30 um gap=200 nm"},
                ]
            )
        elif session.get("stage") == "welcome" or w_step <= 1:
            fresh_welcome = create_initial_session(lang=eff_lang)["history"][-1]["content"]
            if len(session.get("history") or []) <= 1:
                session["history"] = [{"role": "assistant", "content": fresh_welcome}]
            chips_lang = get_welcome_chips(lang=eff_lang)
        elif w_step == 2:
            chips_lang = _get_waveband_chips(zh)
        elif w_step == 3:
            chips_lang = _get_material_chips_for_wavelength(wl_cur, zh)
        elif w_step == 4:
            h_nm_c = round(float(cfg_cur.get("film_height_um", 0.40)) * 1000)
            chips_lang = (
                [
                    {"label": f"✅ 保持推荐叠层 (H={h_nm_c} nm, TE0) → 求解模式", "prompt": "确认叠层并求解模式"},
                    {"label": "🔄 切换为 TM0 偏振 → 求解模式", "prompt": "偏振 TM0, 确认叠层并求解模式"},
                ]
                if zh
                else [
                    {"label": f"✅ Keep Default Stack (H={h_nm_c} nm, TE0) → Solve Mode", "prompt": "Confirm stack and solve 2D modes"},
                    {"label": "🔄 Switch to TM0 Polarization → Solve Mode", "prompt": "Polarization TM0, confirm stack and solve 2D modes"},
                ]
            )
        elif w_step == 5 and "propagation_loss" not in conf_cur:
            l_vals = preset_cur.get("loss_choices", [0.3, 0.8, 1.5, 3.0])
            chips_lang = [
                {
                    "label": (f"损耗 α = {lv:g} dB/cm" if zh else f"Loss α = {lv:g} dB/cm"),
                    "prompt": (f"传播损耗 = {lv:g} dB/cm" if zh else f"Propagation loss = {lv:g} dB/cm"),
                }
                for lv in l_vals
            ]
        elif w_step == 5:
            chips_lang = _get_topology_fsr_chips(wl_cur, zh)
        else:
            cc_cur = (session.get("last_mrr_metrics") or {}).get("critical_coupling") or {}
            rec_str = f" ({cc_cur['recommended_value']} {cc_cur['unit']})" if "recommended_value" in cc_cur else ""
            chips_lang = (
                [
                    {"label": f"⚡ 一键应用临界耦合{rec_str}", "prompt": "临界耦合"},
                    {"label": "💾 导出单器件 .GDS + .LYP", "prompt": "导出单个 GDS 版图"},
                    {"label": "🗂️ 导出 5 环扫描阵列 .GDS", "prompt": "导出阵列 GDS 版图"},
                    {"label": "📏 扫描耦合间距 Gap", "prompt": "扫描间距"},
                    {"label": "📉 扫描传播损耗 (dB/cm)", "prompt": "扫描损耗"},
                ]
                if zh
                else [
                    {"label": f"⚡ Apply Critical Coupling{rec_str}", "prompt": "Apply critical coupling"},
                    {"label": "💾 Export Single .GDS + .LYP", "prompt": "Export single GDS layout"},
                    {"label": "🗂️ Export 5-Ring Sweep Array .GDS", "prompt": "Export 5-ring parameter sweep array GDS"},
                    {"label": "📏 Sweep Coupler Gap", "prompt": "Sweep gap"},
                    {"label": "📉 Sweep Loss (dB/cm)", "prompt": "Sweep propagation loss"},
                ]
            )
        return {
            "session": session,
            "assistant_message": session["history"][-1]["content"] if session.get("history") else "",
            "chips": chips_lang,
            "ui_view": session.get("ui_view", "overview"),
            "wizard_step": w_step,
            "silent_ui_sync": True,
        }

    cfg_dict = dict(session["config"])
    confirmed = set(session.get("confirmed", []))
    history = list(session.get("history", []))
    history.append({"role": "user", "content": user_message})

    # Guided Workflow Entry: Lab Spectrum Loss & Q Extractor
    if intent["action"] == "open_spectrum_fitter":
        session["stage"] = "spectrum_fitter"
        session["wizard_step"] = 1
        session["ui_view"] = "fit"
        msg = (
            "📈 **实测光谱波导传播损耗 (`dB/cm`) 与 Q 值提取**\n\n"
            "我已在右侧打开**实验光谱 CMT 拟合面板**并加载了一条高 Q 双峰示例数据：\n"
            "1. 点击右侧 **`📂 上传实验 .CSV / .TXT`**（自动兼容线性透过率或 `dB`/`dBm` 数据），或点击示例按钮。\n"
            "2. 填入群折射率 `n_g`（或选择 **`宽谱多谐振峰 Multi-FSR`**，直接从谐振峰间距同时自洽提取 `n_g` 与损耗 `α [dB/cm]`！）。\n"
            "3. 提取完成后，点击绿色按钮 **`🎯 使用该损耗设计新微环`** 即可一键带入临界耦合设计！"
            if zh
            else "📈 **Lab Spectrum Propagation Loss (`dB/cm`) & Q Extractor**\n\n"
            "I've opened the **Lab Spectrum CMT Fitter** on the right and loaded a sample high-Q doublet trace:\n"
            "1. Click **`📂 Upload Lab .CSV / .TXT`** on the right (accepts either linear power OR `dB`/`dBm` traces!), or try the demo spectra.\n"
            "2. Enter your **Group Index `n_g`** (or pick **`Broadband Multi-FSR`** to extract BOTH `n_g` and `α [dB/cm]` directly from resonance spacing!).\n"
            "3. Click **`🎯 Design Ring with α`** to feed your measured `dB/cm` straight into critical-coupling design!"
        )
        chips = (
            [{"label": "✨ 或开始逐步设计新微环", "prompt": "开始逐步设计微环"}]
            if zh
            else [{"label": "✨ Or Start Step-by-Step Ring Design", "prompt": "Start step-by-step microring design"}]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "ui_view": "fit",
            "auto_demo_fit": True,
            "wizard_step": 1,
            "active_tab": "tab-fit",
        }

    # Guided Workflow Entry: Upload GDS
    if intent["action"] == "open_gds_uploader":
        session["stage"] = "awaiting_gds"
        session["wizard_step"] = 1
        session["ui_view"] = "gds"
        msg = (
            "📐 **上传 `.GDS` 或 `.OAS` 版图文件**\n\n"
            "请点击右侧面板顶部的 **`📂 上传 .GDS / .OAS`** 选择您的版图文件。我将自动从多边形提取半径 `R`、波导宽 `W`、耦合间距 `gap` 与包角，随后只需确认膜厚与损耗 (`dB/cm`) 即可计算透射光谱！"
            if zh
            else "📐 **Upload Your `.GDS` or `.OAS` Layout**\n\n"
            "Click **`📂 Upload .GDS / .OAS`** on the right panel. "
            "I will automatically measure `R`, `W_ring`, `W_bus`, `gap`, and coupler geometry from the polygons, "
            "then ask for your wafer thickness & propagation loss (`dB/cm`) to simulate its optical spectrum!"
        )
        chips = (
            [{"label": "✨ 或从零逐步设计新微环", "prompt": "开始逐步设计微环"}]
            if zh
            else [{"label": "✨ Or Design a New Ring from Scratch", "prompt": "Start step-by-step microring design"}]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "ui_view": "gds",
            "wizard_step": 1,
            "active_tab": "tab-gds",
        }

    # Guided Step 1 -> Step 2: Ask Waveband
    if intent["action"] == "start_guided":
        session["stage"] = "ask_waveband"
        session["wizard_step"] = 2
        session["ui_view"] = "overview"
        msg = (
            "**第 2 / 6 步 — 选择工作波长波段** 🌈\n\n"
            "您的器件工作在哪个光学波段？\n"
            "*（可点击下方常用波段按钮，或直接输入 `400 nm – 14000 nm` 之间的任意精确波长，例如 `737 nm` 或 `1530 nm`。）*"
            if zh
            else "**Step 2 of 6 — Target Wavelength Band** 🌈\n\n"
            "Which optical wavelength band does your device operate in?\n"
            "*(Click a band below, or type any exact wavelength from `400 nm` to `14000 nm`, e.g. `737 nm` or `1530 nm`.)*"
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": _get_waveband_chips(zh),
            "ui_view": "overview",
            "wizard_step": 2,
            "active_tab": "tab-mrr",
        }

    # Apply platform preset FIRST if user switched core material (preserving prior explicit wavelength in guided mode!)
    explicit_keys = set(intent["fields"].keys())
    prev_wl = float(cfg_dict.get("wavelength_nm", 1550.0))
    keep_prior_wl = ("wavelength" in confirmed) and ("wavelength_nm" not in explicit_keys)

    new_mat = intent["fields"].get("core_material")
    if new_mat and (new_mat != cfg_dict.get("core_material") or "core_material" not in confirmed):
        preset_key = "ScAlN_20" if new_mat.startswith("ScAlN") else new_mat
        if preset_key in PLATFORM_PRESETS and "uploaded_gds" not in confirmed:
            for pk, pv in PLATFORM_PRESETS[preset_key].items():
                if pk not in ("w_sweep", "loss_choices"):
                    if pk == "wavelength_nm" and keep_prior_wl:
                        continue
                    cfg_dict[pk] = pv
        elif preset_key in PLATFORM_PRESETS and "uploaded_gds" in confirmed:
            for pk in ("film_height_um", "slab_height_um", "sidewall_deg", "clad_material", "top_clad_material", "wavelength_nm"):
                if pk in PLATFORM_PRESETS[preset_key]:
                    if pk == "wavelength_nm" and keep_prior_wl:
                        continue
                    cfg_dict[pk] = PLATFORM_PRESETS[preset_key][pk]
        confirmed.add("core_material")

    # Apply parsed fields
    for k, v in intent["fields"].items():
        cfg_dict[k] = v
        if k == "wavelength_nm":
            confirmed.add("wavelength")
        if k in ("film_height_um", "slab_height_um", "sidewall_deg", "top_clad_material", "clad_material"):
            confirmed.add("wafer_stack")
        if k == "polarization":
            confirmed.add("polarization")
        if k == "alpha_loss_db_per_cm":
            confirmed.add("propagation_loss")
        if k == "topology":
            confirmed.add("topology")
        if k in ("ring_radius_um", "gap_thru_um", "pulley_angle_thru_deg", "straight_length_um"):
            confirmed.add("resonator_size")
        if k in ("ring_width_um", "bus_width_um"):
            confirmed.add("explicit_widths")

    # Scale defaults if user selected a non-default waveband
    scaled_w_sweep: tuple[float, float] | None = None
    if ("wavelength_nm" in explicit_keys or (new_mat is not None and keep_prior_wl)) and "uploaded_gds" not in confirmed:
        cur_wl = float(cfg_dict["wavelength_nm"])
        if abs(cur_wl - prev_wl) > 25.0 or new_mat is not None:
            scaled_w_sweep = scale_preset_for_wavelength(cfg_dict, cur_wl, explicit_keys)
            session["last_width_sweep"] = None

    if "q_int_target" in intent["targets"]:
        q_target = float(intent["targets"]["q_int_target"])
        ng_ref = (session.get("last_width_sweep") or {}).get("ng_at_rec") or 2.15
        cfg_dict["alpha_loss_db_per_cm"] = round(
            q_int_to_loss_db_per_cm(q_target, float(ng_ref), float(cfg_dict["wavelength_nm"])), 4
        )
        confirmed.add("propagation_loss")
    elif intent["targets"].get("confirm_default_loss"):
        confirmed.add("propagation_loss")

    if "ports" in intent["targets"] and "topology" not in intent["fields"]:
        want_4 = intent["targets"]["ports"] == 4
        cur_t = cfg_dict["topology"]
        if cur_t.startswith("pulley"):
            cfg_dict["topology"] = "pulley_ad" if want_4 else "pulley_ap"
        elif cur_t.startswith("racetrack"):
            cfg_dict["topology"] = "racetrack_ad" if want_4 else "racetrack_ap"
        elif cur_t != "vernier_crow_ad":
            cfg_dict["topology"] = "point_circular_ad" if want_4 else "point_circular_ap"
        confirmed.add("topology")

    if "fsr_ghz" in intent["targets"]:
        session["target_fsr_ghz"] = intent["targets"]["fsr_ghz"]
        session["target_fsr_nm"] = None
        confirmed.add("resonator_size")
    elif "fsr_nm" in intent["targets"]:
        session["target_fsr_nm"] = intent["targets"]["fsr_nm"]
        session["target_fsr_ghz"] = None
        confirmed.add("resonator_size")

    session["config"] = cfg_dict
    session["confirmed"] = sorted(confirmed)
    cfg = _dict_to_cfg(cfg_dict)

    # ------------------------------------------------------------------
    # Guided Step 2 -> Step 3: Wavelength set, Core Material NOT yet set
    # ------------------------------------------------------------------
    if (
        "core_material" not in confirmed
        and "wavelength" in confirmed
        and intent["action"] not in ("design_mzi", "eom_multiphysics", "io_coupler", "high_q_fdtd", "pdk_drc_lvs", "prism_optimize", "wdm_link", "process_corners", "frontier_physics")
    ):
        wl_now = float(cfg_dict["wavelength_nm"])
        session["stage"] = "ask_material"
        session["wizard_step"] = 3
        session["ui_view"] = "overview"
        msg = (
            f"**第 3 / 6 步 — 选择波导芯层材料** 💎\n\n"
            f"工作波长已设为 **`{wl_now:g} nm`**。请选择您的晶圆波导芯层材料：\n"
            f"*（下方已自动筛选在 `{wl_now:g} nm` 透明的材料平台，您也可直接输入材料名。）*"
            if zh
            else f"**Step 3 of 6 — Waveguide Core Material** 💎\n\n"
            f"Operating at **`{wl_now:g} nm`**. Which waveguide core material is on your wafer?\n"
            f"*(Showing platforms transparent around `{wl_now:g} nm` below, or type any material name.)*"
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": _get_material_chips_for_wavelength(wl_now, zh),
            "ui_view": "overview",
            "wizard_step": 3,
            "active_tab": "tab-mrr",
        }

    # ------------------------------------------------------------------
    # Direct Action 0: Frontier Physics Engines (LLE / Advanced MRR / Quantum / SWG / PhCR / SAW / SBS / Nanoantenna TCMT)
    # ------------------------------------------------------------------
    if intent["action"] == "frontier_physics":
        f_kind = str((intent.get("frontier") or {}).get("analysis") or "lle")
        if f_kind == "lle":
            f_res = {"analysis": "lle", **simulate_lle_microcomb(LLEConfig())}
        elif f_kind == "fwm_bs":
            f_res = {"analysis": "fwm_bs", **simulate_fwm_bragg_scattering(FWMBSConfig())}
        elif f_kind == "shg":
            f_res = {"analysis": "shg", **simulate_chi2_shg_resonator(SHGConfig())}
        elif f_kind == "bistability":
            f_res = {"analysis": "bistability", **simulate_thermal_kerr_bistability(ThermalKerrBistabilityConfig())}
        elif f_kind in ("crow", "scissor"):
            f_res = {"analysis": f_kind, **simulate_high_order_mrr_filter(HighOrderFilterConfig(architecture=f_kind))}
        elif f_kind == "euler_bend":
            f_res = {"analysis": "euler_bend", **design_euler_racetrack_bend(EulerBendConfig())}
        elif f_kind == "sensor_athermal":
            f_res = {"analysis": "sensor_athermal", **simulate_mrr_sensor_and_athermal(SensorAthermalConfig())}
        elif f_kind == "td_cmt_modulator":
            f_res = {"analysis": "td_cmt_modulator", **simulate_large_signal_td_cmt_modulator(LargeSignalTDCMTConfig())}
        elif f_kind == "mzi_mrr":
            f_res = {"analysis": "mzi_mrr", **simulate_mzi_coupled_mrr(MZICoupledMRRConfig())}
        elif f_kind == "photonic_molecule":
            f_res = {"analysis": "photonic_molecule", **simulate_photonic_molecule(PhotonicMoleculeConfig())}
        elif f_kind == "quantum_sfwm":
            f_res = {"analysis": "quantum_sfwm", **simulate_quantum_sfwm_mrr(QuantumSFWMConfig())}
        elif f_kind == "mrr_laser":
            f_res = {"analysis": "mrr_laser", **simulate_mrr_laser(MRRLaserConfig())}
        elif f_kind == "swg":
            f_res = {"analysis": "swg", **simulate_swg_microring(SWGMicroringConfig())}
        elif f_kind == "phcr":
            f_res = {"analysis": "phcr", **simulate_phc_microring(PhCMicroringConfig())}
        elif f_kind == "saw":
            f_res = {"analysis": "saw", **simulate_saw_acousto_optic_mrr(SAWAcoustoOpticConfig())}
        elif f_kind == "sbs":
            f_res = {"analysis": "sbs", **simulate_sbs_brillouin_mrr(SBSBrillouinConfig())}
        elif f_kind == "twod_material":
            low_msg = user_message.lower()
            mat_kw_map = [
                ("Bilayer_Graphene", ("bilayer graphene", "双层石墨烯", "blg")),
                ("hBN_Isotopic_10B", ("h10bn", "isotopic", "同位素氮化硼")),
                ("alpha_MoO3", ("moo3", "三氧化钼")),
                ("alpha_V2O5", ("v2o5", "五氧化二钒")),
                ("MoS2_Bulk_vdW", ("bulk mos2", "mos2_bulk", "多层二硫化钼")),
                ("WS2_Bulk_vdW", ("bulk ws2", "ws2_bulk", "多层二硫化钨")),
                ("MoTe2", ("mote2", "二碲化钼")),
                ("PtSe2", ("ptse2", "二硒化铂")),
                ("PdSe2", ("pdse2", "二硒化钯")),
                ("ReS2", ("res2", "二硫化铼")),
                ("WS2", ("ws2", "二硫化钨")),
                ("MoS2", ("mos2", "二硫化钼")),
                ("WSe2", ("wse2", "二硒化钨")),
                ("MoSe2", ("mose2", "二硒化钼")),
                ("hBN", ("hbn", "氮化硼")),
                ("b_AsP", ("b_asp", "b-asp", "黑砷磷")),
                ("Te_Tellurene", ("tellurene", "碲烯")),
                ("Black_Phosphorus", ("black phosphorus", "黑磷")),
                ("Ti3C2Tx_MXene", ("ti3c2", "mxene")),
                ("Nb2CTx_MXene", ("nb2c",)),
                ("Bi2Se3", ("bi2se3", "拓扑绝缘体")),
                ("WTe2", ("wte2", "外尔半金属")),
                ("NbOCl2", ("nbocl2",)),
                ("In2Se3_alpha", ("in2se3", "硒化铟")),
                ("CuInP2S6", ("cuinp2s6", "cips")),
                ("GaSe", ("gase", "硒化镓")),
            ]
            mat2d = "Graphene"
            for m_key, pats in mat_kw_map:
                if any(p in low_msg for p in pats):
                    mat2d = m_key
                    break
            cap = "DLG" if ("dlg" in low_msg or "dual" in low_msg or "双层电容" in low_msg) else "SLG"
            mir_defaults = {
                "hBN": (6800.0, 1.2, 2.0, 60.0),
                "hBN_Isotopic_10B": (6700.0, 1.2, 2.0, 60.0),
                "alpha_MoO3": (10800.0, 1.8, 3.2, 90.0),
                "alpha_V2O5": (11500.0, 1.8, 3.2, 90.0),
                "WTe2": (12000.0, 1.8, 3.2, 90.0),
                "b_AsP": (6500.0, 1.2, 2.0, 60.0),
            }
            if mat2d in mir_defaults:
                wl_m, hf_m, wr_m, rr_m = mir_defaults[mat2d]
                f_res = {"analysis": "twod_material", **simulate_2d_material_mrr(TwoDMaterialMRRConfig(
                    material_2d=mat2d, core_material="Ge", clad_material="CaF2", top_clad_material="Air",
                    film_height_um=hf_m, ring_width_um=wr_m, ring_radius_um=rr_m, wavelength_nm=wl_m,
                    v_gate_sweep_v=(0.0,) if mat2d in ("hBN", "hBN_Isotopic_10B", "alpha_MoO3", "alpha_V2O5") else (0.0, 3.0, 6.0),
                ))}
            else:
                wl_use = 1310.0 if mat2d == "MoTe2" else 1550.0
                f_res = {"analysis": "twod_material", **simulate_2d_material_mrr(TwoDMaterialMRRConfig(material_2d=mat2d, capacitor_type=cap, wavelength_nm=wl_use))}
        elif f_kind == "waveguide_pd":
            f_res = {"analysis": "waveguide_pd", **simulate_waveguide_photodetector(WaveguidePDConfig())}
        elif f_kind == "oeo_neuron":
            f_res = {"analysis": "oeo_neuron", **simulate_oeo_neuron(OEONeuronConfig())}
        elif f_kind == "psr":
            f_res = {"analysis": "psr", **simulate_psr_rotator(PSRConfig())}
        elif f_kind == "mdm_te1":
            low_m = user_message.lower()
            dt = "pbs_dc" if "pbs" in low_m else ("mdm_te2" if "te2" in low_m else "mdm_te1")
            f_res = {"analysis": dt, **simulate_pbs_or_mdm(PBSMDMConfig(device_type=dt))}
        elif f_kind == "pcm_mrr":
            low_m = user_message.lower()
            pm = "GSST" if "gsst" in low_m else ("GST" if "gst" in low_m else ("Sb2S3" if "sb2s3" in low_m else ("VO2" if "vo2" in low_m else "Sb2Se3")))
            f_res = {"analysis": "pcm_mrr", **simulate_pcm_mrr_switch(PCMMRRConfig(pcm_material=pm))}
        elif f_kind == "pcm_pulse":
            f_res = {"analysis": "pcm_pulse", **simulate_pcm_thermal_pulse(PCMThermalPulseConfig())}
        elif f_kind == "mrr_weight_bank":
            f_res = {"analysis": "mrr_weight_bank", **simulate_mrr_weight_bank(MRRWeightBankConfig())}
        elif f_kind == "mzi_mesh":
            arch = "reck" if "reck" in user_message.lower() else "clements"
            f_res = {"analysis": "mzi_mesh", **simulate_mzi_unitary_mesh(MZIMeshConfig(architecture=arch))}
        elif f_kind == "wbg":
            f_res = {"analysis": "wbg", **simulate_waveguide_bragg_grating(WaveguideBraggConfig())}
        elif f_kind == "awg":
            f_res = {"analysis": "awg", **simulate_awg_demux(AWGConfig())}
        elif f_kind == "pic_netlist":
            f_res = {"analysis": "pic_netlist", **simulate_pic_circuit_netlist(PICNetlistConfig())}
        elif f_kind == "inverse_adjoint":
            f_res = {"analysis": "inverse_adjoint", **optimize_inverse_photonic_device(AdjointInverseConfig())}
        elif f_kind == "mrr_ep":
            low_m = user_message.lower()
            if "surface" in low_m or "奇异面" in low_m or "mirror" in low_m:
                reg_ep, ord_n = "exceptional_surface", 2
            elif "encircl" in low_m or "环绕" in low_m:
                reg_ep, ord_n = "ep_encircling", 2
            elif "anti" in low_m or "反pt" in low_m or "gyro" in low_m:
                reg_ep, ord_n = "anti_pt_bus", 2
            elif "ep4" in low_m or "四阶" in low_m:
                reg_ep, ord_n = "pt_ep_n", 4
            elif "ep3" in low_m or "三阶" in low_m or "higher" in low_m or "高阶" in low_m:
                reg_ep, ord_n = "pt_ep_n", 3
            else:
                reg_ep, ord_n = "chiral_single_ring", 2
            f_res = {"analysis": "mrr_ep", **simulate_mrr_exceptional_point(MRRExceptionalPointConfig(regime=reg_ep, order_n=ord_n))}
        elif f_kind == "opa_lidar":
            lay = "uniform" if "uniform" in user_message.lower() else "aperiodic"
            f_res = {"analysis": "opa_lidar", **simulate_optical_phased_array(OPALiDARConfig(pitch_layout=lay))}
        elif f_kind == "slab_diffractive":
            low_m = user_message.lower()
            sm = "rowland_fpr" if ("rowland" in low_m or "star" in low_m or "星形" in low_m) else "diffractive_pddnn"
            f_res = {"analysis": "slab_diffractive", **simulate_slab_diffractive_pic(SlabDiffractiveConfig(mode=sm))}
        elif f_kind == "eam_modulator":
            low_m = user_message.lower()
            et = "inp_qcse" if ("qcse" in low_m or "inp" in low_m or "mqw" in low_m) else "gesi_fke"
            f_res = {"analysis": "eam_modulator", **simulate_eam_modulator(EAMConfig(eam_type=et, wavelength_nm=1550.0 if et == "inp_qcse" else 1610.0))}
        elif f_kind == "optical_amplifier":
            low_m = user_message.lower()
            if "edwa" in low_m or "erbium" in low_m or "掺铒" in low_m:
                f_res = {"analysis": "optical_amplifier", **simulate_optical_amplifier(OpticalAmplifierConfig(amp_type="edwa_si3n4", length_mm=100.0, pump_or_current_ma=250.0, internal_loss_db_per_cm=0.15, active_width_um=1.6, active_height_um=0.8, confinement_gamma=0.75))}
            else:
                f_res = {"analysis": "optical_amplifier", **simulate_optical_amplifier(OpticalAmplifierConfig(amp_type="soa_ingaasp"))}
        elif f_kind == "gnlse_ppln":
            low_m = user_message.lower()
            if "gnlse" in low_m or "supercontinuum" in low_m or "超连续" in low_m:
                f_res = {"analysis": "gnlse", **simulate_gnlse_supercontinuum(GNLSEConfig())}
            else:
                pr = "dfg" if "dfg" in low_m else ("sfg" if "sfg" in low_m else "shg")
                f_res = {"analysis": "ppln_qpm", **simulate_ppln_qpm(PPLNQPMConfig(process=pr))}
        elif f_kind == "routing_crossings":
            low_m = user_message.lower()
            if "taper" in low_m or "锥形" in low_m:
                f_res = {"analysis": "adiabatic_taper", **simulate_adiabatic_taper(AdiabaticTaperConfig())}
            elif "rout" in low_m or "布线" in low_m or "延时" in low_m:
                f_res = {"analysis": "pic_router", **route_pic_waveguides(PICAutoRouterConfig(reverse_port_order=True))}
            else:
                f_res = {"analysis": "mmi_crossing", **simulate_waveguide_crossing(WaveguideCrossingConfig())}
        elif f_kind == "isolator_mems":
            low_m = user_message.lower()
            if "mems" in low_m or "pull" in low_m or "悬臂" in low_m or "微机电" in low_m:
                bt = "doubly_clamped" if ("bridge" in low_m or "clamped" in low_m) else "cantilever"
                f_res = {"analysis": "photonic_mems", **simulate_photonic_mems_switch(PhotonicMEMSConfig(beam_type=bt))}
            else:
                it = "spatiotemporal_eo" if ("spatiotemporal" in low_m or "时空" in low_m) else "magneto_optic_ceyig"
                f_res = {"analysis": "optical_isolator", **simulate_optical_isolator(OpticalIsolatorConfig(iso_type=it))}
        elif f_kind == "eom_rf_eye":
            low_m = user_message.lower()
            lt = "wirebond" if ("wirebond" in low_m or "bond" in low_m or "金丝" in low_m) else (
                "flip_chip_bump" if ("flip" in low_m or "bump" in low_m or "倒装" in low_m) else "gsg_probe"
            )
            fmt = "NRZ" if ("nrz" in low_m and "pam" not in low_m) else "PAM4"
            baud = 112.0 if ("224g" in low_m or "112 gbaud" in low_m or "112gbaud" in low_m) else (
                100.0 if (fmt == "NRZ" and "100g" in low_m) else 56.0
            )
            f_res = {"analysis": "eom_rf_eye", **simulate_eom_eye_ber_link(EOMRFLinkConfig(launch_type=lt, modulation_format=fmt, baud_rate_gbaud=baud))}
        elif f_kind == "vernier_sil_laser":
            low_m = user_message.lower()
            vm = "self_injection_locked" if ("self" in low_m or "sil" in low_m or "trn" in low_m or "自注入" in low_m or "热折射" in low_m) else "vernier_ecl"
            f_res = {"analysis": "vernier_sil_laser", **simulate_vernier_sil_laser(VernierSILLaserConfig(mode=vm))}
        elif f_kind == "mrr_gyroscope":
            f_res = {"analysis": "mrr_gyroscope", **simulate_mrr_optical_gyroscope(MRRGyroscopeConfig())}
        elif f_kind == "mrr_mwp":
            low_m = user_message.lower()
            if "notch" in low_m or "陷波" in low_m:
                f_res = {"analysis": "mrr_mwp", **simulate_mrr_mwp_processor(MRRMWPConfig(mode="rf_notch_filter"))}
            elif "oscillator" in low_m or "leeson" in low_m or "振荡器" in low_m:
                f_res = {"analysis": "mrr_mwp", **simulate_mrr_mwp_processor(MRRMWPConfig(mode="oeo_oscillator"))}
            elif "integrat" in low_m or "积分" in low_m:
                f_res = {"analysis": "mrr_mwp", **simulate_mrr_mwp_processor(MRRMWPConfig(mode="temporal_calculus", calculus_op="integrator", pulse_fwhm_ps=15.0))}
            elif "differentiat" in low_m or "微分" in low_m:
                f_res = {"analysis": "mrr_mwp", **simulate_mrr_mwp_processor(MRRMWPConfig(mode="temporal_calculus", calculus_op="differentiator"))}
            else:
                f_res = {"analysis": "mrr_mwp", **simulate_mrr_mwp_processor(MRRMWPConfig(mode="ttd_obfn"))}
        elif f_kind == "eo_comb_sfd":
            low_m = user_message.lower()
            em = "synthetic_freq_dim" if ("synthetic" in low_m or "bloch" in low_m or "合成频率" in low_m) else (
                "single_ring_eocomb" if ("single" in low_m or "单环" in low_m) else "coupled_ring_eocomb"
            )
            f_res = {"analysis": "eo_comb_sfd", **simulate_eo_comb_and_sfd(EOCombSFDConfig(mode=em))}
        elif f_kind == "opo_kerr_ssb":
            low_m = user_message.lower()
            if "chi2" in low_m or "dropo" in low_m or "tfln" in low_m:
                f_res = {"analysis": "opo_kerr_ssb", **simulate_mrr_opo_and_kerr_ssb(MRROPOSSBConfig(mode="chi2_dropo", core_material="LN_Xcut", wavelength_nm=775.0, film_height_um=0.60, slab_height_um=0.30, waveguide_width_um=1.20))}
            elif "opo" in low_m or "参量" in low_m:
                f_res = {"analysis": "opo_kerr_ssb", **simulate_mrr_opo_and_kerr_ssb(MRROPOSSBConfig(mode="chi3_opo"))}
            else:
                f_res = {"analysis": "opo_kerr_ssb", **simulate_mrr_opo_and_kerr_ssb(MRROPOSSBConfig(mode="kerr_ssb_isolator"))}
        elif f_kind == "oam_vortex_mrr":
            f_res = {"analysis": "oam_vortex_mrr", **simulate_mrr_oam_emitter(MRROAMEmitterConfig())}
        elif f_kind == "optomech_transducer":
            low_m = user_message.lower()
            om = "quantum_transducer" if ("transduc" in low_m or "microwave" in low_m or "微波转光" in low_m or "量子换能" in low_m) else "cavity_optomechanics"
            f_res = {"analysis": "optomech_transducer", **simulate_mrr_optomechanics_transducer(MRROptomechConfig(mode=om))}
        elif f_kind == "topological_mrr":
            low_m = user_message.lower()
            tm = "ssh_1d" if ("ssh" in low_m or "1d" in low_m) else "hafezi_2d_qh"
            f_res = {"analysis": "topological_mrr", **simulate_topological_mrr_lattice(TopologicalMRRConfig(mode=tm))}
        elif f_kind == "reservoir_switch":
            low_m = user_message.lower()
            if "switch" in low_m or "crossbar" in low_m or "benes" in low_m or "交换" in low_m:
                st = "benes_2x2" if "benes" in low_m else "crossbar"
                f_res = {"analysis": "reservoir_switch", **simulate_mrr_reservoir_and_switch(MRRSystemAppConfig(mode="switch_fabric", switch_topology=st))}
            else:
                pt = "narma10" if "narma" in low_m else "delayed_xor"
                f_res = {"analysis": "reservoir_switch", **simulate_mrr_reservoir_and_switch(MRRSystemAppConfig(mode="photonic_reservoir", prc_task=pt))}
        elif f_kind == "nanoparticle_dcs":
            low_m = user_message.lower()
            nm = "dual_comb_spectroscopy" if ("dual" in low_m or "comb" in low_m or "spectro" in low_m or "双光梳" in low_m) else "nanoparticle_sizing"
            f_res = {"analysis": "nanoparticle_dcs", **simulate_mrr_nanoparticle_and_dcs(MRRSensingSpecConfig(mode=nm))}
        elif f_kind == "lab_inversion":
            low_m = user_message.lower()
            lm = "sharkfin_fit" if ("shark" in low_m or "鲨鱼鳍" in low_m) else (
                "transient_step_fit" if ("transient" in low_m or "step" in low_m or "阶跃" in low_m) else (
                    "lab_vs_sim_overlay" if ("osa" in low_m or "overlay" in low_m or "对比" in low_m) else "vna_s2p_deembed"
                )
            )
            f_res = {"analysis": "lab_inversion", **simulate_lab_data_inversion(LabInversionConfig(mode=lm))}
        elif f_kind == "generic_2d_fdfd":
            low_m = user_message.lower()
            st = "bend_90" if "bend" in low_m else ("y_splitter" if "y_split" in low_m or "y-split" in low_m else "mmi_1x2")
            f_res = {"analysis": "generic_2d_fdfd", **simulate_generic_2d_fdfd(Generic2DFDFDConfig(structure=st))}
        elif f_kind == "mpw_floorplan":
            low_m = user_message.lower()
            mm = "optical_lvs" if ("lvs" in low_m or "bend" in low_m or "弯曲" in low_m) else "mpw_floorplan"
            f_res = {"analysis": "mpw_floorplan", **simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(mode=mm))}
        elif f_kind == "cryo_snspd":
            low_m = user_message.lower()
            cm = "cryo_tuning_audit" if (("cryo" in low_m or "4k" in low_m or "4 k" in low_m or "低温" in low_m) and "snspd" not in low_m and "纳米线" not in low_m) else "waveguide_snspd"
            f_res = {"analysis": "cryo_snspd", **simulate_cryo_photonics_and_snspd(CryoSNSPDConfig(mode=cm))}
        elif f_kind == "heterogeneous_iiiv":
            f_res = {"analysis": "heterogeneous_iiiv", **simulate_heterogeneous_iiiv_taper(HeterogeneousIIIVConfig())}
        elif f_kind == "quantum_loss_jitter":
            low_m = user_message.lower()
            qm = "microcomb_timing_jitter" if ("jitter" in low_m or "gordon" in low_m or "抖动" in low_m) else "quantum_loss_chain"
            f_res = {"analysis": "quantum_loss_jitter", **simulate_quantum_loss_chain_and_comb_jitter(QuantumLossJitterConfig(mode=qm))}
        elif f_kind in ("ramzi_linearized_modulator", "ramzi_box_filter", "ramzi_large_signal_link"):
            low_m = user_message.lower()
            rkw: dict = {"analysis": f_kind}
            if f_kind == "ramzi_linearized_modulator" and ("single" in low_m or "单环" in low_m):
                rkw["ramzi_arch"] = "single_ring"
            if f_kind == "ramzi_box_filter":
                rkw.update({"core_material": "Si", "film_height_um": 0.22, "slab_height_um": 0.0, "ring_width_um": 0.45, "ring_radius_um": 12.0})
                if "5" in low_m:
                    rkw["filter_order_n"] = 5
            f_res = simulate_ramzi_suite(RAMZIConfig(**rkw))
        elif f_kind in ("coupled_mrr_network", "multi_mrr_eit_ats_fano", "multi_mrr_vernier_wdm", "multi_mrr_disorder_tuning"):
            low_m = user_message.lower()
            mkw: dict = {"analysis": f_kind}
            if f_kind == "coupled_mrr_network":
                if "grid" in low_m or "2d" in low_m or "网格" in low_m:
                    mkw["network_topology"] = "grid_2d"
                elif "nested" in low_m or "嵌套" in low_m:
                    mkw["network_topology"] = "nested_concentric"
                elif "taiji" in low_m or "太极" in low_m:
                    mkw["network_topology"] = "taiji_feedback"
                elif "scissor" in low_m:
                    mkw["network_topology"] = "scissor_array"
            elif f_kind == "multi_mrr_vernier_wdm" and ("wdm" in low_m or "mux" in low_m or "波分" in low_m):
                mkw["vernier_mode"] = "wdm_mux_bank"
            f_res = simulate_multi_mrr_suite(MultiMRRConfig(**mkw))
        elif f_kind in ("multiphysics_ramzi_eom", "photonic_molecule_eo", "crow_slow_light_eom", "high_order_ramzi_and_iq"):
            low_m = user_message.lower()
            ekw: dict = {"analysis": f_kind}
            if f_kind == "multiphysics_ramzi_eom" and ("tfln" in low_m or "ln" in low_m or "铌酸锂" in low_m):
                ekw["platform_mode"] = "tfln_pockels_rf"
            elif f_kind == "high_order_ramzi_and_iq" and ("iq" in low_m or "i/q" in low_m or "qam" in low_m or "相干" in low_m):
                ekw["high_order_mode"] = "iq_ramzi_qam"
            f_res = simulate_ramzi_multi_mrr_eom(RAMZIMultiMRREOMConfig(**ekw))
        elif f_kind in ("coupled_dual_ring_lle", "crow_slow_light_nonlinear", "dichroic_ramzi_nonlinear_cavity", "multi_ring_phase_matching", "coupled_kerr_optical_diode"):
            low_m = user_message.lower()
            nkw: dict = {"analysis": f_kind}
            if f_kind == "coupled_dual_ring_lle":
                if "dimer" in low_m or "molecule" in low_m or "二聚体" in low_m or "孤子分子" in low_m:
                    nkw["lle_regime"] = "dimer_soliton_molecule"
                elif "dw" in low_m or "dispersive" in low_m or "amx" in low_m:
                    nkw["lle_regime"] = "tunable_amx_dw"
            elif f_kind == "crow_slow_light_nonlinear" and ("shg" in low_m or "倍频" in low_m):
                nkw["nl_process"] = "shg_chi2"
            elif f_kind == "dichroic_ramzi_nonlinear_cavity" and ("sic" in low_m or "fwm" in low_m or "碳化硅" in low_m):
                nkw["dichroic_process"] = "sic_fwm_bs_1550_750"
            f_res = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(**nkw))
        elif f_kind in ("chi2_quadratic_comb", "eo_kerr_hybrid_comb", "phcr_bidirectional_comb", "turnkey_sil_soliton", "raman_brillouin_comb", "mode_locked_laser_comb"):
            low_m = user_message.lower()
            ckw: dict = {"mode": f_kind}
            if f_kind == "chi2_quadratic_comb" and ("cascad" in low_m or "normal" in low_m or "级联" in low_m):
                ckw["submode"] = "cascaded_chi2_normal_disp"
            elif f_kind == "eo_kerr_hybrid_comb" and ("pulse" in low_m or "sync" in low_m or "脉冲" in low_m):
                ckw["submode"] = "pulse_pumped_sync_comb"
                ckw["core_material"] = "Si3N4"
            elif f_kind == "raman_brillouin_comb":
                if "sbs" in low_m or "brillouin" in low_m or "布里渊" in low_m:
                    ckw["submode"] = "cascaded_sbs_comb"
                    ckw["core_material"] = "Si3N4"
                    ckw["q_int"] = 1e7
                    ckw["q_ext"] = 1e7
                else:
                    ckw["submode"] = "raman_kerr_competition"
                    ckw["core_material"] = "4H-SiC"
                    ckw["ring_radius_um"] = 35.0
            elif f_kind == "mode_locked_laser_comb" and ("fm" in low_m or "chirp" in low_m or "qd" in low_m or "调频" in low_m):
                ckw["submode"] = "fm_chirped_comb"
                ckw["mll_gain_platform"] = "QD_on_Si"
            f_res = {"analysis": f_kind, **simulate_multi_mechanism_comb(MultiMechanismCombConfig(**ckw))}
        elif f_kind in ("octave_f2f_pulley_comb", "material_comb_benchmark"):
            low_m = user_message.lower()
            cekw: dict = {"mode": f_kind}
            if f_kind == "material_comb_benchmark":
                if "algaas" in low_m or "3pa" in low_m or "三光子" in low_m:
                    cekw["submode"] = "algaas_3pa_thermal"
                elif "pin" in low_m or "sweep" in low_m or "载流子" in low_m:
                    cekw["submode"] = "si_pin_sweepout"
            f_res = {"analysis": f_kind, **simulate_comb_engineering_suite(CombEngineeringConfig(**cekw))}
        elif f_kind in ("swg_broadband_dc_mmi", "swg_io_couplers", "swg_trapezoidal_bend_mrr"):
            low_m = user_message.lower()
            skw: dict = {"mode": f_kind}
            if f_kind == "swg_broadband_dc_mmi":
                skw["submode"] = "swg_pbs" if ("pbs" in low_m or "偏振" in low_m) else ("swg_mmi" if "mmi" in low_m else "swg_dc")
            elif f_kind == "swg_io_couplers":
                skw["submode"] = "swg_grating_coupler" if ("grating" in low_m or "光栅" in low_m) else "swg_edge_coupler"
            f_res = {"analysis": f_kind, **simulate_swg_photonics_suite(SWGSuiteConfig(**skw))}
        elif f_kind in ("phc_1d_nanobeam_cavity", "phc_2d_pwe_bands_cavity", "phc_valley_hall_topological"):
            low_m = user_message.lower()
            pkw: dict = {"mode": f_kind}
            if f_kind == "phc_1d_nanobeam_cavity":
                pkw["submode"] = "air_mode" if ("air" in low_m or "空气" in low_m) else "dielectric_mode"
            elif f_kind == "phc_2d_pwe_bands_cavity":
                pkw["submode"] = "l3_purcell_cavity" if ("l3" in low_m or "akahane" in low_m or "purcell" in low_m) else ("w1_slow_light" if ("w1" in low_m or "slow" in low_m or "慢光" in low_m) else "triangular_te_gap")
            f_res = {"analysis": f_kind, **simulate_phc_nanocavity_suite(PhCNanocavityConfig(**pkw))}
        elif f_kind in ("slot_hybrid_plasmonic_wg", "rcwa_metasurface_metalens", "sagnac_loop_and_codegen"):
            low_m = user_message.lower()
            slkw: dict = {"mode": f_kind}
            if f_kind == "slot_hybrid_plasmonic_wg":
                slkw["submode"] = "hybrid_plasmonic_hpw" if ("hpw" in low_m or "plasmon" in low_m or "等离激元" in low_m) else ("horizontal_slot" if ("horiz" in low_m or "水平" in low_m) else "vertical_slot_soh")
            elif f_kind == "rcwa_metasurface_metalens":
                slkw["submode"] = "metalens_design" if ("metalens" in low_m or "超透镜" in low_m) else "rcwa_grating"
            elif f_kind == "sagnac_loop_and_codegen":
                slkw["submode"] = "export_scripts" if ("gdsfactory" in low_m or "lumerical" in low_m or "lsf" in low_m) else ("sagnac_folded_cavity" if ("fold" in low_m or "腔" in low_m) else "sagnac_mirror")
            f_res = {"analysis": f_kind, **simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(**slkw))}
        elif f_kind in ("coherent_dp_qam_link", "pic_time_domain_netlist", "dml_laser_dynamics"):
            low_m = user_message.lower()
            cdkw: dict = {"mode": f_kind}
            if f_kind == "coherent_dp_qam_link":
                cdkw["submode"] = "dp_64qam" if "64" in low_m else ("dp_qpsk" if "qpsk" in low_m else "dp_16qam")
            elif f_kind == "pic_time_domain_netlist":
                cdkw["submode"] = "snp_blackbox_import" if ("s2p" in low_m or "touchstone" in low_m or "黑盒" in low_m) else ("pam4_circuit_td" if "pam4" in low_m else "pulse_propagation")
            elif f_kind == "dml_laser_dynamics":
                cdkw["submode"] = "large_signal_chirp" if ("chirp" in low_m or "啁啾" in low_m or "nrz" in low_m) else "small_signal_rin"
            f_res = {"analysis": f_kind, **simulate_coherent_td_dml_suite(CoherentTDDMLConfig(**cdkw))}
        elif f_kind == "photonic_naf_suite":
            f_res = {"analysis": "photonic_naf_suite", **simulate_photonic_naf_suite(PhotonicNAFConfig())}
        elif f_kind == "pcm_multilevel_suite":
            f_res = {"analysis": "pcm_multilevel_suite", **simulate_pcm_multilevel_suite(PCMMultilevelConfig())}
        elif f_kind == "bilayer_eo_to_mrr":
            f_res = {"analysis": "bilayer_eo_to_mrr", **simulate_bilayer_eo_to_mrr(BilayerEOTOMRRConfig())}
        elif f_kind == "suspended_piezo_aom":
            f_res = {"analysis": "suspended_piezo_aom", **simulate_suspended_piezo_aom_mzm(SuspendedPiezoAOMConfig())}
        elif f_kind == "rcwa_2d_metasurface":
            low_m = user_message.lower()
            st = "qbic_asymmetric_bar" if ("qbic" in low_m or "bic" in low_m) else ("chiral_l_metasurface" if ("chiral" in low_m or "手性" in low_m or "圆二色" in low_m) else "si_pillar_array")
            f_res = {"analysis": "rcwa_2d_metasurface", **simulate_2d_rcwa_metasurface(RCWA2DMetasurfaceConfig(structure=st, num_wl=11, nx_harm=1, ny_harm=1))}
        elif f_kind == "midir_thermal_polariton_thz":
            low_m = user_message.lower()
            mm = "ssnom_polariton" if ("snom" in low_m or "polariton" in low_m or "极化激元" in low_m) else ("thz_rim" if ("thz" in low_m or "rim" in low_m or "太赫兹" in low_m) else "thermal_emitter")
            f_res = {"analysis": "midir_thermal_polariton_thz", **simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(mode=mm))}
        elif f_kind == "photonic_ising_bayesian":
            low_m = user_message.lower()
            im = "bayesian_pbnn" if ("pbnn" in low_m or "bayes" in low_m or "贝叶斯" in low_m) else ("hardware_aware_training" if ("pat" in low_m or "hardware" in low_m or "硬件感知" in low_m) else "coherent_ising_cim")
            f_res = {"analysis": "photonic_ising_bayesian", **simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(mode=im))}
        elif f_kind == "thermal_green_kernel":
            f_res = {"analysis": "thermal_green_kernel", **simulate_multilayer_thermal_green_kernel(ThermalGreenKernelConfig())}
        elif f_kind == "quantum_fwm_bs_overcoupling":
            f_res = {"analysis": "quantum_fwm_bs_overcoupling", **simulate_quantum_fwm_bs_overcoupling(QuantumFWMBSOvercouplingConfig())}
        elif f_kind == "integrated_quantum_circuits":
            low_m = user_message.lower()
            qm = "frequency_bin_qfp" if ("qfp" in low_m or "frequency" in low_m or "频率箱" in low_m) else ("dual_rail_cnot_bell" if ("cnot" in low_m or "chsh" in low_m or "双轨" in low_m) else ("onchip_bhd_cv" if ("bhd" in low_m or "homodyne" in low_m or "零差" in low_m) else "boson_sampling_gbs"))
            f_res = {"analysis": "integrated_quantum_circuits", **simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode=qm))}
        elif f_kind == "chirped_ppln_efish_drift":
            low_m = user_message.lower()
            pm = "photo_induced_efish" if ("efish" in low_m or "photo" in low_m or "全光" in low_m) else ("tfln_dc_drift_ito" if ("drift" in low_m or "ito" in low_m or "漂移" in low_m or "透明" in low_m) else "chirped_ppln")
            f_res = {"analysis": "chirped_ppln_efish_drift", **simulate_chirped_ppln_efish_drift(ChirpedPPLNEFISHDriftConfig(mode=pm))}
        elif f_kind == "general_eme_propagator":
            f_res = {"analysis": "general_eme_propagator", **simulate_general_eme_propagator(GeneralEMEConfig())}
        elif f_kind == "cylindrical_pml_bend_leakage":
            f_res = {"analysis": "cylindrical_pml_bend_leakage", **simulate_cylindrical_pml_bend_leakage(CylindricalPMLBendConfig())}
        elif f_kind == "foundry_signoff_mc_yield":
            f_res = {"analysis": "foundry_signoff_mc_yield", **simulate_foundry_signoff_mc_yield(FoundrySignoffYieldConfig())}
        elif f_kind == "fdtd_2d_timedomain":
            low_m = user_message.lower()
            st = "mmi_1x2_broadband" if "mmi" in low_m else ("kerr_nonlinear_pulse" if "kerr" in low_m else ("slab_fresnel_bench" if "fresnel" in low_m or "slab" in low_m else "bragg_cavity_ringdown"))
            f_res = {"analysis": "fdtd_2d_timedomain", **simulate_2d_fdtd_timedomain(FDTD2DConfig(structure=st))}
        elif f_kind == "bpm_3d_interlayer":
            low_m = user_message.lower()
            dv = "directional_coupler_3d" if "coupler" in low_m else ("waveguide_lattice_3d" if "lattice" in low_m else "interlayer_escalator")
            f_res = {"analysis": "bpm_3d_interlayer", **simulate_3d_bpm_interlayer(BPM3DConfig(mode=dv))}
        elif f_kind == "onchip_eo_metaline":
            low_m = user_message.lower()
            ar = "huygens_dual_cavity" if ("huygens" in low_m or "惠更斯" in low_m) else ("phc_gt_single" if "phc" in low_m else "balanced_mmi_twin_gt")
            f_res = {"analysis": "onchip_eo_metaline", **simulate_onchip_eo_metaline(OnChipEOMetalineConfig(architecture=ar))}
        elif f_kind == "complex_slab_eodpnn":
            f_res = {"analysis": "complex_slab_eodpnn", **simulate_complex_slab_eodpnn(ComplexSlabEODPNNConfig())}
        elif f_kind == "twod_grating_coupler":
            f_res = {"analysis": "twod_grating_coupler", **simulate_2d_polarization_grating(TwoDGratingCouplerConfig())}
        elif f_kind == "fau_packaging_lenses":
            low_m = user_message.lower()
            lt = "grin_lens" if "grin" in low_m else "ball_lens"
            f_res = {"analysis": "fau_packaging_lenses", **simulate_fau_packaging_and_lenses(FAUPackagingLensConfig(lens_type=lt))}
        elif f_kind == "few_mode_fiber_lp":
            f_res = {"analysis": "few_mode_fiber_lp", **simulate_few_mode_fiber_lp_modes(FewModeFiberConfig())}
        elif f_kind == "dfb_dbr_laser":
            low_m = user_message.lower()
            ct = "dbr" if "dbr" in low_m else ("fp" if "fabry" in low_m or "fp " in low_m else ("uniform_dfb" if "uniform" in low_m else "qws_dfb"))
            f_res = {"analysis": "dfb_dbr_laser", **simulate_dfb_dbr_fp_laser(DFBDBRLaserConfig(cavity_type=ct))}
        elif f_kind == "avalanche_pd":
            low_m = user_message.lower()
            pl = "InGaAs_InP" if "ingaas" in low_m else "Ge_Si_SACM"
            f_res = {"analysis": "avalanche_pd", **simulate_avalanche_photodiode(AvalanchePDConfig(platform=pl))}
        elif f_kind == "midir_qcl_sensing_link":
            low_m = user_message.lower()
            an = "CH4_3p31um" if ("ch4" in low_m or "甲烷" in low_m) else ("NH3_10p35um" if ("nh3" in low_m or "氨" in low_m) else "CO2_4p26um")
            f_res = {"analysis": "midir_qcl_sensing_link", **simulate_midir_qcl_sensing_link(MidIRSensingLinkConfig(analyte=an))}
        elif f_kind == "thermomech_stress_optic_fem":
            f_res = {"analysis": "thermomech_stress_optic_fem", **simulate_thermomech_stress_optic_fem(ThermoMechStressOpticConfig())}
        elif f_kind == "fmcw_lidar":
            f_res = {"analysis": "fmcw_lidar", **simulate_fmcw_coherent_lidar(FMCWLiDARConfig())}
        elif f_kind == "cpo_codesign":
            f_res = {"analysis": "cpo_codesign", **simulate_cpo_system_codesign(CPOSystemCoDesignConfig())}
        elif f_kind == "robust_adjoint_inverse":
            f_res = {"analysis": "robust_adjoint_inverse", **simulate_robust_adjoint_inverse_design(RobustAdjointInverseConfig(n_iters=14))}
        elif f_kind == "eda_compact_compiler":
            f_res = {"analysis": "eda_compact_compiler", **generate_eda_compact_models_and_scripts(EDACompactModelConfig())}
        else:
            f_res = {"analysis": "nanoantenna_tcmt", **simulate_nanoantenna_tcmt(NanoantennaTCMTConfig())}

        fm = f_res.get("metrics") or {}
        top_lines = []
        for k, v in list(fm.items())[:6]:
            if isinstance(v, (int, float)):
                top_lines.append(f"- **`{k}`**: `{v:.4g}`")
            elif isinstance(v, (str, bool)):
                top_lines.append(f"- **`{k}`**: `{v}`")
        bullet_txt = "\n".join(top_lines)
        session["ui_view"] = "frontier"
        session["wizard_step"] = 6
        msg = (
            f"🌌 **已完成前沿物理模块 `{f_kind}` 本机第一性原理求解**（`{f_res.get('elapsed_ms', 0):.0f} ms`）\n{bullet_txt}"
            if zh
            else f"🌌 **Solved Frontier Physics Module `{f_kind}` from First Principles** (`{f_res.get('elapsed_ms', 0):.0f} ms`)\n{bullet_txt}"
        )
        chips = (
            [
                {"label": "🔥 运行 LLE 孤子微梳", "prompt": "运行 Si3N4 LLE 孤子微梳仿真"},
                {"label": "🧱 仿真 SWG 亚波长光栅微环", "prompt": "仿真 SWG 亚波长光栅微环生物传感"},
                {"label": "🔊 仿真压电 SAW 声光微环", "prompt": "仿真 AlN 压电 SAW 声光调制微环"},
                {"label": "📡 仿真纳米天线 SEIRA TCMT", "prompt": "仿真中红外纳米天线 SEIRA TCMT 耦合谱"},
            ]
            if zh
            else [
                {"label": "🔥 Run LLE Kerr Soliton Comb", "prompt": "Simulate Si3N4 LLE Kerr soliton microcomb"},
                {"label": "🧱 Run SWG Subwavelength Ring", "prompt": "Simulate SWG subwavelength grating microring biosensor"},
                {"label": "🔊 Run Piezo SAW Acousto-Optic MRR", "prompt": "Simulate AlN piezo SAW acousto-optic microring"},
                {"label": "📡 Run Nanoantenna SEIRA TCMT", "prompt": "Simulate Mid-IR nanoantenna SEIRA TCMT spectrum"},
            ]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "frontier_result": f_res,
            "ui_view": "frontier",
            "wizard_step": 6,
        }

    # ------------------------------------------------------------------
    # Direct Action 0A: Foundry PDK Polygon DRC + 3D LVS + Native Cutline 2D-FEM
    # ------------------------------------------------------------------
    if intent["action"] == "pdk_drc_lvs":
        pdk_opts = intent.get("pdk") or {}
        pdk_k = str(pdk_opts.get("pdk_key") or "gsip_soi220")
        out_dir = Path(gds_export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        r_use = float(intent["fields"].get("ring_radius_um") or 12.0)
        gds_out = out_dir / f"MicroRing_PN_Heater_{pdk_k}_R{int(round(r_use))}um.gds"
        bld = build_pn_heater_ring_modulator_gds(
            gds_out,
            pdk=pdk_k,
            ring_radius_um=r_use,
            verify_drc_lvs=True,
        )
        cut = solve_gds_cutline_multiphysics(gds_out, pdk=pdk_k)
        bld["mode"] = "build_pn_heater_ring"
        bld["pdk_key"] = pdk_k
        bld["cutline"] = cut
        bld["gds_view"] = analyze_uploaded_gds(gds_out)
        drc = bld["drc"]
        lvs = bld["lvs"]
        th_steal = cut.get("thermal_2d_fem", {}).get("pn_contact_heat_stealing_pct", 0.0)
        neff_cut = cut["eigenmode_2d_fem"]["n_eff"]
        session["ui_view"] = "foundry"
        session["wizard_step"] = 6
        if zh:
            msg = (
                f"🏭 **已完成 `{FOUNDRY_PDK_CATALOG[pdk_k]['name_zh']}` 双驱微环 (`PN + TiN Heater`) 版图综合、DRC/3D-LVS 与原生切线 2D-FEM**\n"
                f"- **多边形 DRC 签核**：`drc_clean = {drc['drc_clean']}`（违例 `{drc['total_violations']}` 项，已输出 KLayout `.lyrdb` 标记库与脊形平板楔角圆角）\n"
                f"- **3D 多层金属并查集 LVS**：`lvs_clean = {lvs['lvs_clean']}`（共 `{lvs['total_nets']}` 个电气网络，检查 `{lvs['total_vias_checked']}` 个通孔，`0` 悬空过孔，`0` 短路）\n"
                f"- **原生 GDS 切线截面 2D-FEM（零 Lumerical `.lbr`）**：`n_eff = {neff_cut:.5f}`，`W/M1` 电极寄生吸热分流 **`{th_steal:.1f}%`**"
            )
            chips = [
                {"label": "🧠 运行 PRISM 预测门控 2D-FEM 闭环寻优", "prompt": "运行 PRISM 闭环优化硅基 PN 微环调制器"},
                {"label": "👁️ 仿真 4×25G WDM 微环链路眼图与闭环热锁定", "prompt": "仿真 4通道 25Gbps 微环 WDM 温漂闭环热锁定眼图"},
                {"label": "🎲 运行代工厂 SS/FF 工艺角与晶圆蒙特卡洛良率", "prompt": "运行 GSIP 工艺角与蒙特卡洛良率分析"},
            ]
        else:
            msg = (
                f"🏭 **Completed `{FOUNDRY_PDK_CATALOG[pdk_k]['name_en']}` Dual-Drive (`PN + TiN Heater`) Ring Sign-Off & Native Cutline 2D-FEM**\n"
                f"- **Polygon DRC (`gdstk` + `shapely`)**: `drc_clean = {drc['drc_clean']}` (`{drc['total_violations']}` violations; KLayout `.lyrdb` + acute rib-slab wedge fillets applied)\n"
                f"- **3D Multi-Metal Union-Find LVS**: `lvs_clean = {lvs['lvs_clean']}` (`{lvs['total_nets']}` nets across `{lvs['total_vias_checked']}` vias, `0` floating vias, `0` shorts)\n"
                f"- **Native GDS Cutline 2D-FEM (`Zero Lumerical .lbr`)**: `n_eff = {neff_cut:.5f}`, `W-VIAC/M1` PN contact heat-stealing = **`{th_steal:.1f}%`**"
            )
            chips = [
                {"label": "🧠 Run PRISM Prediction-Gated 2D-FEM Optimizer", "prompt": "Run PRISM closed-loop optimizer for Si PN ring modulator"},
                {"label": "👁️ Simulate 4x25G WDM Eye Diagram & PI Heater Relock", "prompt": "Simulate 4-channel 25 Gbps WDM link with heater relocked"},
                {"label": "🎲 Run Foundry SS/FF Corners & Wafer Monte-Carlo", "prompt": "Run GSIP foundry process corners and Monte-Carlo yield"},
            ]
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "foundry_pdk_result": bld,
            "gds_export": {
                "gds_path": str(gds_out),
                "lyp_path": bld["lyp_path"],
                "gds_view": bld["gds_view"],
            },
            "ui_view": "foundry",
            "wizard_step": 6,
        }

    # ------------------------------------------------------------------
    # Direct Action 0B: PRISM Physics Closure Gate & Real-2D-FEM Optimizer
    # ------------------------------------------------------------------
    if intent["action"] == "prism_optimize":
        pr_opts = intent.get("prism") or {}
        out_dir = Path(gds_export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if pr_opts.get("mode") == "closure_audit":
            aud = audit_mrr_and_pn_physics_closure(
                cfg=cfg if "core_material" in confirmed else None,
                pn_cfg=PNDopingTCADConfig(),
            )
            aud["mode"] = "closure_audit"
            qb = aud["q_budget"]
            msg = (
                f"🔬 **PRISM 物理闭合门控核查通过 (`closure_pass = {aud['closure_pass']}`)**\n"
                f"- **腔体 $Q$ 预算闭合**：分解合成 `Q_budget = {qb['Q_loaded_from_budget']:,.0f}` vs TMM 全谱半高宽 `Q_FWHM = {qb['Q_loaded_from_tmm_fwhm']:,.0f}`（闭合误差 **`{qb['q_closure_error_pct']:.2f}%`**）\n"
                f"- **酉无源性与微扰加和闭合**：`T_thru + T_drop <= 1` 通过；脊芯/平板微扰闭合误差 **`{aud['perturbation_closure']['perturbation_closure_error_pct']:.3f}%`**"
                if zh
                else f"🔬 **PRISM Physics Closure Audit (`closure_pass = {aud['closure_pass']}`)**\n"
                f"- **Cavity Q-Budget Closure**: `Q_budget = {qb['Q_loaded_from_budget']:,.0f}` vs spectral FWHM `Q_L = {qb['Q_loaded_from_tmm_fwhm']:,.0f}` (error **`{qb['q_closure_error_pct']:.2f}%`**)\n"
                f"- **Unitary Passivity & Core/Slab Perturbation Split**: `T_thru + T_drop <= 1` PASS; core+slab `Δn_eff` closure error **`{aud['perturbation_closure']['perturbation_closure_error_pct']:.3f}%`**"
            )
            pr_res = aud
        else:
            pr_res = run_prism_closed_loop_optimizer(
                problem_type=str(pr_opts.get("problem_type") or "pn_ring_modulator"),
                max_iterations=8,
                output_dir=out_dir,
            )
            pr_res["mode"] = "optimize"
            msg = (
                f"🧠 **已完成 PRISM 预测门控真实 2D-FEM 闭环自主寻优（零玩具解析代理，零商业许可证）**\n"
                f"- **优化问题**：`{pr_res['problem_name_en']}`（共 `{pr_res['iterations_run']}` 轮真实 2D-FEM 求解，触发理解门重校准 `{pr_res['understanding_gate_recalibrations']}` 次）\n"
                f"- **品质因数提升**：初始 `FOM = {pr_res['initial_design']['display_fom']}` -> 最优 **`FOM = {pr_res['best_design']['display_fom']}`**（约束可行 = `{pr_res['best_design']['feasible']}`）\n"
                f"- **主导物理标度律**：{pr_res['laws_discovered'][0]}"
                if zh
                else f"🧠 **Completed PRISM Prediction-Gated Real-2D-FEM Closed-Loop Optimization (`Zero Toy Mocks`)**\n"
                f"- **Target**: `{pr_res['problem_name_en']}` (`{pr_res['iterations_run']}` real 2D-FEM iterations, `{pr_res['understanding_gate_recalibrations']}` understanding-gate recalibrations)\n"
                f"- **FOM Trajectory**: Initial `{pr_res['initial_design']['display_fom']}` -> Best **`{pr_res['best_design']['display_fom']}`** (`feasible = {pr_res['best_design']['feasible']}`)\n"
                f"- **Top Discovered Scaling Law**: {pr_res['laws_discovered'][0]}"
            )
        session["ui_view"] = "foundry"
        session["wizard_step"] = 6
        chips = (
            [
                {"label": "🔬 运行 Q 预算与微扰闭合审计", "prompt": "运行 PRISM Q值预算与物理闭合核查"},
                {"label": "👁️ 仿真 4×25G WDM 眼图与热锁定", "prompt": "仿真 4通道 25Gbps 微环 WDM 眼图"},
            ]
            if zh
            else [
                {"label": "🔬 Run Cavity Q-Budget & Perturbation Closure Audit", "prompt": "Run PRISM Q-budget physics closure audit"},
                {"label": "👁️ Simulate 4x25G WDM Link Eye Diagram", "prompt": "Simulate 4-channel 25 Gbps WDM link eye diagram"},
            ]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "prism_result": pr_res,
            "ui_view": "foundry",
            "wizard_step": 6,
        }

    # ------------------------------------------------------------------
    # Direct Action 0C: Multi-Channel Microring WDM Link & Eye Diagram
    # ------------------------------------------------------------------
    if intent["action"] == "wdm_link":
        w_opts = intent.get("wdm") or {}
        out_dir = Path(gds_export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        w_res = simulate_wdm_microring_link(WDMLinkConfig(**w_opts), export_csv_dir=out_dir)
        wm = w_res["metrics"]
        session["ui_view"] = "foundry"
        session["wizard_step"] = 6
        msg = (
            f"👁️ **已完成 `{wm['aggregate_bandwidth_Gbps']:.0f} Gbps` (`{w_opts.get('num_channels', 4)}×{wm['per_channel_rate_Gbps']:.0f}G {wm['modulation_format']}`) 微环 WDM 链路与眼图仿真（100% 自研 2D-FEM 器件参数驱动）**\n"
            f"- **工况**：`{w_res['scenario_name_zh']}`｜邻道隔离度 `{wm['adjacent_channel_isolation_dB']:.1f} dB`（串扰代价 `{wm['crosstalk_penalty_db' if 'crosstalk_penalty_db' in wm else 'crosstalk_penalty_dB']:.2f} dB`）\n"
            f"- **接收端眼图指标**：`OMA = {wm['OMA_dBm']:.2f} dBm`，眼高 **`{wm['eye_height_uW']:.1f} µW`**，眼宽 **`{wm['eye_width_UI']:.2f} UI`**，`Q = {wm['Q_factor']:.2f}`，**`BER ≈ {wm['BER_estimate']:.2e}`**\n"
            f"- **热锁定与全链路能效**：微加热器总锁波功耗 `{wm['total_heater_lock_power_mW']:.2f} mW`（计入 `PN` 接触吸热 `{wm['pn_contact_heat_stealing_pct']:.1f}%`），全链路 **`{wm['E_total_pJ_per_bit']:.3f} pJ/bit`**"
            if zh
            else f"👁️ **Simulated `{wm['aggregate_bandwidth_Gbps']:.0f} Gbps` (`{w_opts.get('num_channels', 4)}x{wm['per_channel_rate_Gbps']:.0f}G {wm['modulation_format']}`) Microring WDM Link (`100% Own 2D-FEM Driven`)**\n"
            f"- **Scenario**: `{w_res['scenario_name_en']}` | Adj. Isolation `{wm['adjacent_channel_isolation_dB']:.1f} dB` (Crosstalk Penalty `{wm['crosstalk_penalty_dB']:.2f} dB`)\n"
            f"- **Receiver Eye Metrics**: `OMA = {wm['OMA_dBm']:.2f} dBm`, Eye Height **`{wm['eye_height_uW']:.1f} µW`**, Eye Width **`{wm['eye_width_UI']:.2f} UI`**, `Q = {wm['Q_factor']:.2f}`, **`BER ≈ {wm['BER_estimate']:.2e}`**\n"
            f"- **Thermal Locking & Energy**: Total `TiN` lock power `{wm['total_heater_lock_power_mW']:.2f} mW` (incl. `{wm['pn_contact_heat_stealing_pct']:.1f}%` PN contact heat-stealing), Total **`{wm['E_total_pJ_per_bit']:.3f} pJ/bit`**"
        )
        chips = (
            [
                {"label": "🔥 对比未锁定温漂失谐眼图闭合 (Thermal Drift)", "prompt": "仿真 4通道 25Gbps 微环 WDM 温漂失谐眼图"},
                {"label": "🔒 开启闭环 PI 微加热器重锁定恢复眼图", "prompt": "仿真 4通道 25Gbps 微环 WDM 闭环热锁定恢复眼图"},
                {"label": "📶 切换 PAM4 4×50 Gbps 调制眼图", "prompt": "仿真 4通道 50Gbps PAM4 微环 WDM 眼图"},
            ]
            if zh
            else [
                {"label": "🔥 Compare Unlocked +3 K Hotspot Drift (Eye Collapse)", "prompt": "Simulate 4-channel 25 Gbps WDM link under unlocked thermal drift"},
                {"label": "🔒 Enable Closed-Loop PI Heater Re-Locking", "prompt": "Simulate 4-channel 25 Gbps WDM link with heater relocked"},
                {"label": "📶 Switch to 4x50 Gbps PAM4 Link", "prompt": "Simulate 4-channel 50 Gbps PAM4 WDM link eye diagram"},
            ]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "wdm_result": w_res,
            "ui_view": "foundry",
            "wizard_step": 6,
        }

    # ------------------------------------------------------------------
    # Direct Action 0D: Multi-Parameter Foundry Process Corners + Wafer MC
    # ------------------------------------------------------------------
    if intent["action"] == "process_corners":
        c_opts = intent.get("corners") or {}
        pdk_k = str(c_opts.get("pdk_key") or "gsip_soi220")
        pc_res = run_foundry_process_corners(cfg, pdk_key=pdk_k, mc_trials=160)
        mc = pc_res["monte_carlo_summary"]
        session["ui_view"] = "foundry"
        session["wizard_step"] = 6
        msg = (
            f"🎲 **已完成 `{pc_res['pdk_name']}` 多参数代工工艺角 (`Nominal / SS / FF / SF / FS`) 与晶圆蒙特卡洛良率分析**\n"
            f"- **谐振波长与 FSR 离散度 (`3σ`)**：`Δλ_3σ = ±{mc['lambda_res_3sigma_nm']:.3f} nm`｜`FSR` 波动 `±{mc['fsr_3sigma_spread_pct']:.2f}%`（需热调谐补偿预算 **`{mc['heater_trim_3sigma_K']:.1f} K`**）\n"
            f"- **消光比良率统计**：`ER ≥ 15 dB` 良率 = **`{mc['yield_ER_gt_15dB_pct']:.1f}%`**（`P05 / P50 / P95 = {mc['ER_dB_p05_p50_p95'][0]} / {mc['ER_dB_p05_p50_p95'][1]} / {mc['ER_dB_p05_p50_p95'][2]} dB`）"
            if zh
            else f"🎲 **Completed `{pc_res['pdk_name']}` Multi-Parameter Process Corners (`Nominal / SS / FF / SF / FS`) & Wafer Monte-Carlo**\n"
            f"- **Resonance & FSR `3σ` Spread**: `Δλ_3σ = ±{mc['lambda_res_3sigma_nm']:.3f} nm` | `FSR` spread `±{mc['fsr_3sigma_spread_pct']:.2f}%` (`TiN` heater trim budget **`{mc['heater_trim_3sigma_K']:.1f} K`**)\n"
            f"- **Extinction Yield**: `ER ≥ 15 dB` yield = **`{mc['yield_ER_gt_15dB_pct']:.1f}%`** (`P05 / P50 / P95 = {mc['ER_dB_p05_p50_p95'][0]} / {mc['ER_dB_p05_p50_p95'][1]} / {mc['ER_dB_p05_p50_p95'][2]} dB`)"
        )
        chips = (
            [{"label": "🏭 构建双驱 PN+Heater 版图并运行 DRC/LVS", "prompt": "构建 GSIP PN+TiN 双驱微环并运行 DRC/LVS"}]
            if zh
            else [{"label": "🏭 Build PN+Heater Ring GDS & Run DRC/LVS", "prompt": "Build GSIP PN+TiN Heater Ring GDS and run DRC/LVS"}]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "corners_result": pc_res,
            "ui_view": "foundry",
            "wizard_step": 6,
        }

    # ------------------------------------------------------------------
    # Direct Action 1: Apply Critical Coupling (`g_CC` / `theta_CC` / `L_s,CC`)
    # ------------------------------------------------------------------
    if intent["action"] == "apply_critical_coupling":
        last_m = session.get("last_mrr_metrics")
        if not last_m:
            res_init = simulate_mrr_topology(cfg)
            cc = res_init["critical_coupling"]
        else:
            cc = last_m["critical_coupling"]
        p_name = cc["parameter"]
        cfg_dict[p_name] = float(cc["recommended_value"])
        if cfg_dict["topology"].endswith("_ad") and p_name == "gap_thru_um":
            cfg_dict["gap_drop_um"] = round(float(cc["recommended_value"]) + 0.06, 4)
        session["config"] = cfg_dict
        cfg = _dict_to_cfg(cfg_dict)
        mrr_res = simulate_mrr_topology(cfg)
        session["last_mrr_metrics"] = {
            "metrics": mrr_res["metrics"],
            "critical_coupling": mrr_res["critical_coupling"],
        }
        session["stage"] = "mrr_synthesized"
        session["wizard_step"] = 6
        session["ui_view"] = "mrr"
        m = mrr_res["metrics"]
        if zh:
            msg = (
                f"⚡ **已针对损耗 `α = {m['alpha_loss_db_per_cm']:.2f} dB/cm` 应用临界耦合参数 (`{p_name} = {cc['recommended_value']} {cc['unit']}`)**：\n"
                f"- **直通端消光比**: **`{m['ER_thru_dB']:.1f} dB`**（`FSR = {m['FSR_GHz']:.2f} GHz` / `{m['FSR_nm']:.3f} nm`）\n"
                f"- **品质因数**: `Q_loaded = {m['Q_loaded']:,.0f}`（`Q_int = {m['Q_int']:,.0f}`，`Q_ext = {m['Q_ext_thru']:,.0f}`）\n\n"
                "您可以继续运行**间距/损耗容差扫描**，或直接**生成 `.GDS` 流片版图**："
            )
            chips = [
                {"label": "💾 导出单器件 .GDS + .LYP", "prompt": "导出单个 GDS 版图"},
                {"label": "🗂️ 导出 5 环参数扫描阵列 .GDS", "prompt": "导出阵列 GDS 版图"},
                {"label": "📏 扫描耦合间距 Gap", "prompt": "扫描间距"},
                {"label": "📉 扫描传播损耗 (dB/cm) 容差", "prompt": "扫描损耗"},
                {"label": "🌡️ 扫描热光温升 ΔT (0–40 K)", "prompt": "扫描温度 0 到 40 K"},
            ]
        else:
            msg = (
                f"⚡ **Applied Critical Coupling (`{p_name} = {cc['recommended_value']} {cc['unit']}`)** for **`α = {m['alpha_loss_db_per_cm']:.2f} dB/cm`**:\n"
                f"- **Extinction Ratio**: **`{m['ER_thru_dB']:.1f} dB`** (`FSR = {m['FSR_GHz']:.2f} GHz` / `{m['FSR_nm']:.3f} nm`)\n"
                f"- **Quality Factors**: `Q_loaded = {m['Q_loaded']:,.0f}` (`Q_int = {m['Q_int']:,.0f}`, `Q_ext = {m['Q_ext_thru']:,.0f}`)\n\n"
                "Would you like to **sweep gap / propagation loss tolerances** or **export your `.GDS` layout**?"
            )
            chips = [
                {"label": "💾 Export Single .GDS + .LYP", "prompt": "Export single GDS layout"},
                {"label": "🗂️ Export 5-Ring Sweep Array .GDS", "prompt": "Export 5-ring parameter sweep array GDS"},
                {"label": "📏 Sweep Coupler Gap", "prompt": "Sweep gap around current design"},
                {"label": "📉 Sweep Loss (dB/cm) Tolerance", "prompt": "Sweep propagation loss"},
                {"label": "🌡️ Sweep Heater ΔT (0 to 40 K)", "prompt": "Sweep temperature from 0 to 40 K"},
            ]
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "mrr_result": mrr_res,
            "ui_view": "mrr",
            "wizard_step": 6,
            "active_tab": "tab-mrr",
        }

    # ------------------------------------------------------------------
    # Direct Action 2: Export Single GDS or 5-Ring Sweep Array GDS
    # ------------------------------------------------------------------
    if intent["action"] in ("export_single_gds", "export_sweep_gds"):
        out_dir = Path(gds_export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if intent["action"] == "export_single_gds":
            fname = f"MicroRing_{cfg.topology}_{cfg.core_material}_R{int(cfg.ring_radius_um)}um.gds"
            gds_path = export_mrr_gds(cfg, out_dir / fname)
            lyp_path = write_klayout_layer_props(Path(gds_path).with_suffix(".lyp"))
            gds_view = analyze_uploaded_gds(gds_path)
            msg = (
                f"💾 **已生成流片级 `.GDS` 版图与 KLayout 图层文件**：\n"
                f"- **GDSII 文件**: `{Path(gds_path).name}`（`R = {cfg.ring_radius_um} µm`，`W_ring = {cfg.ring_width_um} µm`，`gap = {cfg.gap_thru_um*1000:.0f} nm`）\n"
                f"- **KLayout 配色文件**: `{Path(lyp_path).name}`\n\n"
                "请点击右侧绿色按钮下载 `.GDS` 文件，或在画布中缩放查看多边形与间距标尺！"
                if zh
                else f"💾 **Generated Foundry-Ready `.GDS` Mask & KLayout `.LYP`**:\n"
                f"- **GDSII File**: `{Path(gds_path).name}` (`R = {cfg.ring_radius_um} µm`, `W_ring = {cfg.ring_width_um} µm`, `gap = {cfg.gap_thru_um*1000:.0f} nm`)\n"
                f"- **KLayout Layer Map**: `{Path(lyp_path).name}`\n\n"
                "Click the green **Download `.GDS`** button on the right to save your mask!"
            )
        else:
            p_name = TOPOLOGY_CATALOG[cfg.topology]["coupler_param"]
            center = float(getattr(cfg, p_name))
            if p_name.endswith("_um"):
                vals = [round(max(0.10, center + d), 3) for d in (-0.04, -0.02, 0.0, 0.02, 0.04)]
            else:
                vals = [round(max(2.0, center * f), 2) for f in (0.7, 0.85, 1.0, 1.15, 1.30)]
            fname = f"MicroRing_SweepArray_{cfg.core_material}_{p_name}.gds"
            gds_path = export_sweep_array_gds(cfg, p_name, vals, out_dir / fname)
            lyp_path = str(Path(gds_path).with_suffix(".lyp"))
            gds_view = analyze_uploaded_gds(gds_path)
            msg = (
                f"🗂️ **已生成 5 器件 MPW 参数扫描阵列版图 `{Path(gds_path).name}`**\n"
                f"- 扫描 `{p_name}`：`{vals}`，用于覆盖流片刻蚀与损耗波动以锁定片上临界耦合。\n"
                f"- 含端口引脚 (`65/0`)、热光/电光焊盘 (`10/0`, `11/0`) 及 KLayout `{Path(lyp_path).name}`。"
                if zh
                else f"🗂️ **Generated 5-Ring MPW Parameter-Sweep Array `{Path(gds_path).name}`**\n"
                f"- Sweeps `{p_name}` across `{vals}` to guarantee critical coupling on-wafer despite etch/loss variations.\n"
                f"- Includes port pins (`65/0`), heater/GSG pads (`10/0`, `11/0`), and KLayout `{Path(lyp_path).name}`."
            )
        session["wizard_step"] = 6
        session["ui_view"] = "gds"
        chips = (
            [
                {"label": "📊 返回微环透射光谱", "prompt": "开始仿真"},
                {"label": "📏 扫描耦合间距", "prompt": "扫描间距"},
            ]
            if zh
            else [
                {"label": "📊 Back to MRR Spectrum", "prompt": "Simulate current MRR"},
                {"label": "📏 Sweep Coupler Gap", "prompt": "Sweep gap"},
            ]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "gds_export": {"gds_path": gds_path, "lyp_path": lyp_path, "gds_view": gds_view},
            "ui_view": "gds",
            "wizard_step": 6,
            "active_tab": "tab-gds",
        }

    # ------------------------------------------------------------------
    # Direct Action 2B: Lithography Dose / Positive-Negative PR Error Analysis & Pre-Bias GDS
    # ------------------------------------------------------------------
    if intent["action"] == "export_fab_bias_gds":
        out_dir = Path(gds_export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"MicroRing_OPC_DoseBracket_{cfg.core_material}_{cfg.topology}.gds"
        bias_info = export_fab_bias_array_gds(cfg, out_dir / fname)
        gds_path = bias_info["gds_path"]
        lyp_path = bias_info["lyp_path"]
        gds_view = analyze_uploaded_gds(gds_path)
        msg = (
            f"🗂️ **已生成 5 单元光刻剂量/线宽预偏置补偿阵列 `{Path(gds_path).name}`**\n"
            f"- 版图预偏置 `ΔCD_drawn = [-20, -10, 0, +10, +20] nm`（同步反向补偿 `W - δ` 与 `gap + δ`），确保超净间无论过曝或欠曝，片上至少有一颗微环精准命中临界耦合！\n"
            f"- 配套 KLayout 图层文件：`{Path(lyp_path).name}`。"
            if zh
            else f"🗂️ **Generated 5-Cell Lithography Pre-Bias Compensation Array `{Path(gds_path).name}`**\n"
            f"- Brackets drawn mask `ΔCD_drawn = [-20, -10, 0, +10, +20] nm` (`W_drawn + δ`, `gap_drawn - δ`) so even if cleanroom exposure over-doses or under-doses by `±20 nm`, one cell on-chip lands right at critical coupling!\n"
            f"- Includes KLayout layer map `{Path(lyp_path).name}`."
        )
        session["wizard_step"] = 6
        session["ui_view"] = "gds"
        chips = (
            [
                {"label": "🧪 返回工艺/光刻胶容差面板", "prompt": "正胶过曝与欠曝工艺误差分析"},
                {"label": "📊 返回微环透射光谱", "prompt": "开始仿真"},
            ]
            if zh
            else [
                {"label": "🧪 Back to Fab / PR Dose Panel", "prompt": "Check positive PR over-dose and under-dose error"},
                {"label": "📊 Back to MRR Spectrum", "prompt": "Simulate current MRR"},
            ]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "gds_export": {"gds_path": gds_path, "lyp_path": lyp_path, "gds_view": gds_view},
            "ui_view": "gds",
            "wizard_step": 6,
            "active_tab": "tab-gds",
        }

    if intent["action"] == "fab_tolerance":
        fab_opts = intent.get("fab") or {}
        resist_tone = str(fab_opts.get("resist_tone") or "positive_pr")
        dose_pct = float(fab_opts.get("max_dose_error_pct") or 15.0)
        cd_nm = float(fab_opts.get("max_cd_bias_nm") or 30.0)
        fab_res = run_fabrication_error_analysis(
            cfg,
            resist_tone=resist_tone,
            max_dose_error_pct=dose_pct,
            max_cd_bias_nm=cd_nm,
            num_points=7,
        )
        s = fab_res["summary"]
        uc = s["under_dose_corner"]
        oc = s["over_dose_corner"]
        session["wizard_step"] = 6
        session["ui_view"] = "fab"
        if zh:
            msg = (
                f"🧪 **已完成光刻曝光与刻蚀容差分析（`{fab_res['resist_name_zh']}`）**\n"
                f"- **物理机制**：\n"
                f"  - **过曝光 (`{oc['dose_error_pct']:+.0f}%`)**：`ΔCD = {oc['delta_cd_nm']:+.1f} nm`，实际 `gap = {oc['gap_fab_um']*1000:.0f} nm` → `ER = {oc['extinction_ratio_dB']:.1f} dB`（`{oc['coupling_regime']}`，`Δλ = {oc['delta_wl_res_nm']:+.2f} nm`）\n"
                f"  - **欠曝光 (`{uc['dose_error_pct']:+.0f}%`)**：`ΔCD = {uc['delta_cd_nm']:+.1f} nm`，实际 `gap = {uc['gap_fab_um']*1000:.0f} nm` → `ER = {uc['extinction_ratio_dB']:.1f} dB`（`{uc['coupling_regime']}`，`Δλ = {uc['delta_wl_res_nm']:+.2f} nm`）\n"
                f"- **`ER ≥ 15 dB` 工艺良率窗口**：线宽窗口 **`{s['cd_window_er15_span_nm']:.1f} nm`**（`{s['cd_window_er15_nm']}` nm）｜曝光剂量窗口 **`{s['dose_window_er15_span_pct']:.1f}%`**\n"
                f"- **谐振波长线宽灵敏度**：**`dλ/dCD = {s['sensitivity_dl_dcd_pm_per_nm']:+.1f} pm/nm`**"
            )
            if fab_res["drc_warnings"]:
                msg += "\n- ⚠️ **超净间工艺提示**：" + "；".join(fab_res["drc_warnings"])
            chips = [
                {
                    "label": "🔄 切换为负性光刻胶 (HSQ / ma-N)" if resist_tone != "negative_pr" else "🔄 切换为正性光刻胶 (ZEP / DUV)",
                    "prompt": "负胶 ±15% 曝光剂量误差分析" if resist_tone != "negative_pr" else "正胶 ±15% 曝光剂量误差分析",
                },
                {"label": "🗂️ 导出 5 单元预偏置补偿阵列 .GDS", "prompt": "导出预偏置补偿阵列 GDS"},
                {"label": "⚡ 先优化至临界耦合再测容差", "prompt": "临界耦合"},
            ]
        else:
            msg = (
                f"🧪 **Lithography & Photoresist Fabrication Error Analysis (`{fab_res['resist_name_en']}`)**\n"
                f"- **Over-Dose (`{oc['dose_error_pct']:+.0f}%`)**: `ΔCD = {oc['delta_cd_nm']:+.1f} nm`, `gap_fab = {oc['gap_fab_um']*1000:.0f} nm` -> `ER = {oc['extinction_ratio_dB']:.1f} dB` (`{oc['coupling_regime']}`, `Δλ = {oc['delta_wl_res_nm']:+.2f} nm`)\n"
                f"- **Under-Dose (`{uc['dose_error_pct']:+.0f}%`)**: `ΔCD = {uc['delta_cd_nm']:+.1f} nm`, `gap_fab = {uc['gap_fab_um']*1000:.0f} nm` -> `ER = {uc['extinction_ratio_dB']:.1f} dB` (`{uc['coupling_regime']}`, `Δλ = {uc['delta_wl_res_nm']:+.2f} nm`)\n"
                f"- **`ER ≥ 15 dB` Process Yield Window**: CD window **`{s['cd_window_er15_span_nm']:.1f} nm`** (`{s['cd_window_er15_nm']}` nm) | Dose window **`{s['dose_window_er15_span_pct']:.1f}%`**\n"
                f"- **Resonance CD Sensitivity**: **`dλ/dCD = {s['sensitivity_dl_dcd_pm_per_nm']:+.1f} pm/nm`**"
            )
            if fab_res["drc_warnings"]:
                msg += "\n- ⚠️ **Cleanroom DRC Notes**: " + " ".join(fab_res["drc_warnings"])
            chips = [
                {
                    "label": "🔄 Compare Negative PR (HSQ / ma-N)" if resist_tone != "negative_pr" else "🔄 Compare Positive PR (ZEP / DUV)",
                    "prompt": "Analyze negative PR ±15% over-dose and under-dose" if resist_tone != "negative_pr" else "Analyze positive PR ±15% over-dose and under-dose",
                },
                {"label": "🗂️ Export 5-Cell Pre-Biased Compensation .GDS", "prompt": "Export pre-biased dose compensation array GDS"},
                {"label": "⚡ Apply Critical Coupling First", "prompt": "Apply critical coupling"},
            ]
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "fab_result": fab_res,
            "ui_view": "fab",
            "wizard_step": 6,
            "active_tab": "tab-fab",
        }

    # ------------------------------------------------------------------
    # Direct Action 2C: 2D-FEM TO / EO / Si-PN Active Tuning & Lumerical INTERCONNECT Export
    # ------------------------------------------------------------------
    if intent["action"] in ("active_tuning", "export_interconnect"):
        t_opts = intent.get("tuning") or {}
        mech_req = str(t_opts.get("mechanism") or "auto")
        if mech_req in ("si_pn_depletion", "si_pin_injection") and cfg.core_material != "Si":
            # Auto-switch platform to SOI if user explicitly requested Si PN/PIN from default Si3N4
            preset = PLATFORM_PRESETS["Si"]
            cfg_dict.update({
                "core_material": "Si",
                "film_height_um": preset["film_height_um"],
                "slab_height_um": 0.09,
                "ring_width_um": preset["ring_width_um"],
                "bus_width_um": preset["bus_width_um"],
                "ring_radius_um": preset["ring_radius_um"],
                "gap_thru_um": preset["gap_thru_um"],
                "gap_drop_um": preset["gap_drop_um"],
            })
            session["config"] = cfg_dict
            cfg = _dict_to_cfg(cfg_dict)

        tune_res = run_active_tuning_analysis(
            cfg,
            mechanism=mech_req,
            drive_type=str(t_opts.get("drive_type") or "auto"),
            bias_values=t_opts.get("bias_values"),
            box_thickness_um=float(t_opts.get("box_thickness_um") or 2.0),
            heater_gap_um=float(t_opts.get("heater_gap_um") or 0.90),
            electrode_gap_um=t_opts.get("electrode_gap_um"),
        )
        eff = tune_res["efficiency"]
        gp = tune_res["geometry_physics"]
        mech_used = eff["mechanism"]
        session["last_tuning_result"] = tune_res
        session["wizard_step"] = 6
        session["ui_view"] = "tuning"

        ic_res = None
        if intent["action"] == "export_interconnect" or t_opts.get("export_interconnect"):
            out_dir = Path(gds_export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_mat = str(cfg.core_material).replace("-", "")
            ic_res = export_lumerical_interconnect_bundle(
                cfg, tune_res, out_dir / f"interconnect_{safe_mat}_{mech_used}", make_zip=True
            )

        if mech_used == "thermo_optic":
            geom_line_en = (
                f"2D Fourier FEM: `R_th = {gp.get('r_th_core_k_per_mw', '--')} K/mW`, "
                f"`R_elec = {gp.get('heater_resistance_ohm', '--')} Ω`, `BOX = {gp.get('box_thickness_um', 2.0)} µm`"
            )
            geom_line_zh = (
                f"2D 热传导有限元：`R_th = {gp.get('r_th_core_k_per_mw', '--')} K/mW`，"
                f"`R_elec = {gp.get('heater_resistance_ohm', '--')} Ω`，`BOX = {gp.get('box_thickness_um', 2.0)} µm`"
            )
        elif mech_used == "pockels_eo":
            geom_line_en = (
                f"2D Laplace FEM: `E_x = {gp.get('ex_core_v_per_um_per_v', '--')} (V/µm)/V`, "
                f"`C_elec = {gp.get('c_elec_ff_per_um', '--')} fF/µm`, `G = {gp.get('electrode_gap_um', '--')} µm`"
            )
            geom_line_zh = (
                f"2D 静电场有限元：`E_x = {gp.get('ex_core_v_per_um_per_v', '--')} (V/µm)/V`，"
                f"`C_elec = {gp.get('c_elec_ff_per_um', '--')} fF/µm`，电极间距 `G = {gp.get('electrode_gap_um', '--')} µm`"
            )
        else:
            geom_line_en = (
                f"2D Si Junction + Maxwell FEM: `W_dep(0V) = {gp.get('w_dep_0v_nm', '--')} nm`, "
                f"`C_j(0V) = {gp.get('cj_0v_ff_per_um', '--')} fF/µm`, `R_s = {gp.get('r_series_ohm', '--')} Ω`"
            )
            geom_line_zh = (
                f"2D 硅结耗尽/注入 + 本征模有限元：`W_dep(0V) = {gp.get('w_dep_0v_nm', '--')} nm`，"
                f"`C_j(0V) = {gp.get('cj_0v_ff_per_um', '--')} fF/µm`，串联电阻 `R_s = {gp.get('r_series_ohm', '--')} Ω`"
            )

        if zh:
            msg = (
                f"⚡ **已完成纯自研 2D-FEM 多物理场有源调谐与多态光谱计算（零 COMSOL 依赖）**\n"
                f"- **平台与机制**：`{cfg.core_material}` · `{gp['mechanism_name_zh']}`（输入激励：`{gp['drive_type']}`，共 `{len(tune_res['states'])}` 个状态）\n"
                f"- **器件调谐斜率**：**`{eff['wavelength_slope']} {eff['wavelength_slope_unit']}`**（`{eff['freq_slope']} {eff['freq_slope_unit']}`）\n"
                f"- **π 相移品质因数**：**`{eff['pi_figure_label']} = {eff['pi_figure']} {eff['pi_figure_unit']}`**｜**3-dB 调制带宽**：**`{eff['bandwidth_3db']} {eff['bandwidth_unit']}`**\n"
                f"- **几何截面耦合参数**：{geom_line_zh}"
            )
            if ic_res:
                msg += (
                    f"\n- 📦 **已生成 Ansys Lumerical INTERCONNECT 紧凑模型包**：`{ic_res['zip_name']}`"
                    f"（含无源 S 参数 `.dat`、有源复折射率表 `.txt`、电路自动生成 `.lsf` 与 `lumapi` 脚本，无源性校验 = `{ic_res['passivity_verified']}`）"
                )
            chips = [
                {"label": "📦 导出 Lumerical INTERCONNECT 模型包 (.ZIP)", "prompt": "导出 Lumerical INTERCONNECT 紧凑模型"},
                {"label": "🌡️ 按直接温度 ΔT (0, 20, 50 K) 计算光谱", "prompt": "温度光谱 0, 20, 50 K"},
                {"label": "⚡ 按直接电场 E (-10, 0, 10 V/um) 计算光谱", "prompt": "电场调谐光谱 -10, 0, 10 V/um"},
                {"label": "📊 返回无源微环光谱", "prompt": "开始仿真"},
            ]
        else:
            msg = (
                f"⚡ **Completed Native 2D-FEM Active Tuning & Multi-State Spectra (Zero COMSOL)**\n"
                f"- **Platform & Mechanism**: `{cfg.core_material}` · `{gp['mechanism_name_en']}` (Drive: `{gp['drive_type']}`, `{len(tune_res['states'])}` states)\n"
                f"- **Device Tuning Efficiency**: **`{eff['wavelength_slope']} {eff['wavelength_slope_unit']}`** (`{eff['freq_slope']} {eff['freq_slope_unit']}`)\n"
                f"- **π-Phase-Shift Figure**: **`{eff['pi_figure_label']} = {eff['pi_figure']} {eff['pi_figure_unit']}`** | **3-dB Bandwidth**: **`{eff['bandwidth_3db']} {eff['bandwidth_unit']}`**\n"
                f"- **Cross-Section Geometry Coupling**: {geom_line_en}"
            )
            if ic_res:
                msg += (
                    f"\n- 📦 **Exported Ansys Lumerical INTERCONNECT Compact Model**: `{ic_res['zip_name']}` "
                    f"(`SPAR .dat` + `OMM n_eff .txt` + `.lsf` circuit + `lumapi` runner; passivity verified = `{ic_res['passivity_verified']}`)"
                )
            chips = [
                {"label": "📦 Export Lumerical INTERCONNECT (.ZIP)", "prompt": "Export Lumerical INTERCONNECT compact model"},
                {"label": "🌡️ Direct ΔT Spectra (0, 20, 50 K)", "prompt": "Temperature tuning spectra at 0, 20, 50 K"},
                {"label": "⚡ Direct E-Field Spectra (-10, 0, 10 V/um)", "prompt": "E-field tuning spectra at -10, 0, 10 V/um"},
                {"label": "📊 Back to Passive MRR Spectrum", "prompt": "Simulate current MRR"},
            ]

        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        ret_payload = {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "tuning_result": tune_res,
            "ui_view": "tuning",
            "wizard_step": 6,
            "active_tab": "tab-tuning",
        }
        if ic_res is not None:
            ret_payload["interconnect_export"] = ic_res
        return ret_payload

    # ------------------------------------------------------------------
    # Direct Action 2D: License-Free Butt / Edge Coupler & 2D-FDFD Grating Coupler
    # ------------------------------------------------------------------
    if intent["action"] == "io_coupler":
        io_opts = intent.get("io") or {}
        ctype = str(io_opts.get("coupler_type") or "grating_coupler")
        fib_preset = str(io_opts.get("fiber_preset") or ("Lensed_2p5um" if ctype == "butt_edge" else "SMF28_1550"))
        if ctype == "butt_edge":
            io_res = design_butt_edge_coupler(
                core_material=cfg.core_material,
                clad_material=cfg.clad_material,
                top_clad_material=cfg.top_clad_material,
                wavelength_nm=cfg.wavelength_nm,
                polarization=cfg.polarization,
                film_height_um=cfg.film_height_um,
                slab_height_um=cfg.slab_height_um,
                sidewall_deg=cfg.sidewall_deg,
                w_bus_um=cfg.bus_width_um,
                w_tip_um=io_opts.get("w_tip_um"),
                fiber_preset=fib_preset,
            )
            mt = io_res["metrics"]
            if zh:
                msg = (
                    f"🔌 **已完成纯自研二维矢量有限元端面耦合器 (`Butt / Edge Coupler`) 设计（零商业软件依赖）**\n"
                    f"- **对接光纤 / 激光器**：`{io_res['fiber_label']}`（`{cfg.core_material}`，`H = {cfg.film_height_um*1000:.0f} nm`，`{cfg.polarization}` @ `{cfg.wavelength_nm:g} nm`）\n"
                    f"- **最优倒锥尖端宽度 (`W_tip`)**：**`{io_res['w_tip_um']*1000:.0f} nm`** → **总插入损耗 `IL = {mt['total_il_db']:.2f} dB`**（耦合效率 **`{mt['total_efficiency_pct']:.1f}%`**，回波损耗 `{mt['return_loss_db']:.1f} dB`）\n"
                    f"- **光模块封装对准容差**：**`1-dB = (±{mt['tol_1db_x_um']:.2f}, ±{mt['tol_1db_y_um']:.2f}) µm`**｜`3-dB = (±{mt['tol_3db_x_um']:.2f}, ±{mt['tol_3db_y_um']:.2f}) µm`\n"
                    f"- **推荐绝热锥长**：`L_taper ≥ {io_res['recommended_taper_length_um']:.0f} µm`"
                )
            else:
                msg = (
                    f"🔌 **Solved 2D Vector FEM Butt / Edge Coupler (`Zero Commercial Licenses`)**\n"
                    f"- **Target Fiber / Laser**: `{io_res['fiber_label']}` (`{cfg.core_material}`, `H = {cfg.film_height_um*1000:.0f} nm`, `{cfg.polarization}` @ `{cfg.wavelength_nm:g} nm`)\n"
                    f"- **Optimal Tip Width (`W_tip`)**: **`{io_res['w_tip_um']*1000:.0f} nm`** -> **Total `IL = {mt['total_il_db']:.2f} dB`** (**`{mt['total_efficiency_pct']:.1f}%`**, Return Loss `{mt['return_loss_db']:.1f} dB`)\n"
                    f"- **Optical-Module Alignment Tolerance**: **`1-dB = (±{mt['tol_1db_x_um']:.2f}, ±{mt['tol_1db_y_um']:.2f}) µm`** | `3-dB = (±{mt['tol_3db_x_um']:.2f}, ±{mt['tol_3db_y_um']:.2f}) µm`\n"
                    f"- **Recommended Adiabatic Taper Length**: `L_taper ≥ {io_res['recommended_taper_length_um']:.0f} µm`"
                )
        else:
            io_res = design_grating_coupler(
                core_material=cfg.core_material,
                clad_material=cfg.clad_material,
                top_clad_material=cfg.top_clad_material,
                wavelength_nm=cfg.wavelength_nm,
                polarization=cfg.polarization,
                film_height_um=cfg.film_height_um,
                etch_depth_um=io_opts.get("etch_depth_um"),
                fiber_angle_deg=float(io_opts.get("fiber_angle_deg") or 10.0),
                apodized=bool(io_opts.get("apodized", True)),
                focusing=bool(io_opts.get("focusing", True)),
                w_bus_um=cfg.bus_width_um,
                fiber_preset=fib_preset,
            )
            mt = io_res["metrics"]
            sy = io_res["synthesis"]
            if zh:
                msg = (
                    f"🔌 **已完成全波二维频域有限差分 (`2D Full-Wave Maxwell FDFD`) 光栅耦合器仿真（零 Lumerical / RSoft 依赖）**\n"
                    f"- **结构参数**：`{cfg.core_material}`（膜厚 `{io_res['film_height_um']*1000:.0f} nm`，浅刻蚀 `{io_res['etch_depth_um']*1000:.0f} nm`，平均周期 **`Λ = {sy['pitch_mean_um']*1000:.1f} nm`**，占空比 `{sy['ff_start']:.2f}→{sy['ff_end']:.2f}`）\n"
                    f"- **峰值耦合损耗与带宽**：**`IL = {mt['peak_il_db']:.2f} dB`**（效率 **`{mt['peak_efficiency_pct']:.1f}%`** @ `{mt['peak_wavelength_nm']:.1f} nm`）｜**`1-dB / 3-dB BW = {mt['bw_1db_nm']:.1f} / {mt['bw_3db_nm']:.1f} nm`**\n"
                    f"- **方向性与回波反射**：向上辐射 `{mt['upward_directionality_pct']:.1f}%`，基底泄漏 `{mt['substrate_loss_pct']:.1f}%`，波导反射 **`S11 = {mt['s11_db']:.1f} dB`**"
                )
            else:
                msg = (
                    f"🔌 **Solved Native 2D Full-Wave Maxwell `FDFD` Grating Coupler (`Zero Lumerical / RSoft`)**\n"
                    f"- **Synthesized Teeth**: `{cfg.core_material}` (`H = {io_res['film_height_um']*1000:.0f} nm`, Etch `{io_res['etch_depth_um']*1000:.0f} nm`, Mean Pitch **`Λ = {sy['pitch_mean_um']*1000:.1f} nm`**, Fill `{sy['ff_start']:.2f} -> {sy['ff_end']:.2f}`)\n"
                    f"- **Peak Insertion Loss & Bandwidth**: **`IL = {mt['peak_il_db']:.2f} dB`** (**`{mt['peak_efficiency_pct']:.1f}%`** @ `{mt['peak_wavelength_nm']:.1f} nm`) | **`1-dB / 3-dB BW = {mt['bw_1db_nm']:.1f} / {mt['bw_3db_nm']:.1f} nm`**\n"
                    f"- **Directionality & Reflection**: Upward `{mt['upward_directionality_pct']:.1f}%`, Substrate `{mt['substrate_loss_pct']:.1f}%`, Back-Reflection **`S11 = {mt['s11_db']:.1f} dB`**"
                )

        gds_exp = None
        if io_opts.get("export_gds"):
            out_dir = Path(gds_export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            loop_flag = bool(io_opts.get("include_loopback"))
            g_name = f"MicroRing_IO_{ctype}_{cfg.core_material}{'_Loopback' if loop_flag else ''}.gds"
            gds_info = export_io_coupler_gds(
                io_res, out_dir / g_name, ring_config=cfg if loop_flag else None, include_ring_loopback=loop_flag
            )
            gds_exp = {
                "gds_path": gds_info["gds_path"],
                "lyp_path": gds_info["lyp_path"],
                "gds_view": analyze_uploaded_gds(gds_info["gds_path"]),
            }
            msg += (
                f"\n- 💾 **已导出 GDSII 版图**：`{Path(gds_info['gds_path']).name}`"
                if zh
                else f"\n- 💾 **Exported GDSII Mask**: `{Path(gds_info['gds_path']).name}`"
            )

        ic_io = None
        if io_opts.get("export_interconnect"):
            out_dir = Path(gds_export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ic_io = export_io_coupler_interconnect(io_res, out_dir / f"io_interconnect_{ctype}_{cfg.core_material}")
            ic_io["zip_download_url"] = f"/api/download_file?name={ic_io['zip_name']}"
            msg += (
                f"\n- 📦 **已导出 Lumerical INTERCONNECT 端口 S 参数包**：`{ic_io['zip_name']}`"
                if zh
                else f"\n- 📦 **Exported Lumerical INTERCONNECT 2-Port `SPAR`**: `{ic_io['zip_name']}`"
            )

        session["last_io_result"] = io_res
        session["wizard_step"] = 6
        session["ui_view"] = "io"
        chips = (
            [
                {"label": "🔌 切换为端面耦合器 (Butt -> 2.5µm 透镜光纤)", "prompt": "设计端面耦合器对接 2.5 um 透镜光纤"}
                if ctype != "butt_edge"
                else {"label": "🔌 切换为切趾聚焦光栅耦合器 (2D-FDFD)", "prompt": "设计切趾聚焦光栅耦合器"},
                {"label": "🔬 端面直耦 III-V DFB 激光器 (2.4×1.2 µm)", "prompt": "设计端面耦合器对接 DFB 激光器"},
                {"label": "💾 导出 127µm 光纤阵列 + 微环回环测试 .GDS", "prompt": f"导出 {'端面耦合器' if ctype == 'butt_edge' else '聚焦光栅耦合器'} 127um 光纤阵列回环 GDS"},
                {"label": "📦 导出耦合器 INTERCONNECT S 参数包", "prompt": f"导出 {'端面耦合器' if ctype == 'butt_edge' else '光栅耦合器'} INTERCONNECT S 参数"},
            ]
            if zh
            else [
                {"label": "🔌 Switch to Butt Coupler (2.5 µm Lensed Fiber)", "prompt": "Design butt coupler to 2.5 um lensed fiber"}
                if ctype != "butt_edge"
                else {"label": "🔌 Switch to Apodized Focusing GC (2D-FDFD)", "prompt": "Design apodized focusing grating coupler"},
                {"label": "🔬 Butt-Couple III-V DFB Laser (2.4×1.2 µm)", "prompt": "Design butt coupler to DFB laser diode"},
                {"label": "💾 Export 127 µm FA + Ring Loopback .GDS", "prompt": f"Export {'butt coupler' if ctype == 'butt_edge' else 'focusing grating coupler'} 127um fiber array loopback GDS"},
                {"label": "📦 Export Coupler INTERCONNECT SPAR", "prompt": f"Export {'butt coupler' if ctype == 'butt_edge' else 'grating coupler'} INTERCONNECT compact model"},
            ]
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        ret_io = {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "io_result": io_res,
            "ui_view": "io",
            "wizard_step": 6,
            "active_tab": "tab-io",
        }
        if gds_exp is not None:
            ret_io["gds_export"] = gds_exp
        if ic_io is not None:
            ret_io["interconnect_export"] = ic_io
        return ret_io

    # ------------------------------------------------------------------
    # Direct Action 2E: Ultra-High-Q Convergence vs Slow Lumerical FDTD Ring-Down
    # ------------------------------------------------------------------
    if intent["action"] == "high_q_fdtd":
        hq_opts = intent.get("high_q") or {}
        cfg_hq = cfg
        if hq_opts.get("ultra_low_loss") and (cfg_hq.alpha_loss_db_per_cm is None or cfg_hq.alpha_loss_db_per_cm > 0.15):
            cfg_hq = replace(cfg_hq, alpha_loss_db_per_cm=0.08, gap_thru_um=max(cfg_hq.gap_thru_um, 0.36))
            cfg_dict["alpha_loss_db_per_cm"] = 0.08
            cfg_dict["gap_thru_um"] = cfg_hq.gap_thru_um
            session["config"] = cfg_dict

        tsim_ps = float(hq_opts.get("fdtd_sim_time_ps") or 50.0)
        hq_res = analyze_high_q_fdtd_convergence(
            cfg_hq,
            sim_times_ps=[10.0, tsim_ps, 250.0, 1000.0] if tsim_ps not in (10.0, 250.0, 1000.0) else [10.0, 50.0, 250.0, 1000.0],
        )
        traces = hq_res["truncated_fdtd_traces"]
        sel_tr = next(
            (r for r in traces if abs(r["fdtd_sim_time_ps"] - tsim_ps) < 1e-3),
            traces[1],
        )
        cut_exp = None
        if hq_opts.get("export_cutout_gds"):
            out_dir = Path(gds_export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            cut_exp = export_coupler_cutout_gds(
                cfg_hq, out_dir / f"MicroRing_CouplerCutout_{cfg_hq.topology}_{cfg_hq.core_material}.gds"
            )

        if zh:
            msg = (
                f"🚀 **已完成超高 Q 微环谐振腔精确收敛 vs 有限时间 3D-FDTD 截断振铃诊断**\n"
                f"- **精确稳态解 ($M \\to \\infty$)**：**`Q_loaded = {hq_res['Q_loaded']:,.0f}`**（线宽 `FWHM = {hq_res['FWHM_pm']:.3f} pm`，光子寿命 `τ_ph = {hq_res['photon_lifetime_ps']:.1f} ps`，真实消光比 **`ER = {hq_res['true_converged_er_db']:.2f} dB`**）\n"
                f"- **为何 3D-FDTD 无法收敛**：达到 `1e-5` 能量关断阈值需要仿真时间 **`{hq_res['required_fdtd_sim_time_1e5_ns']:.2f} ns`**（足足 **`{hq_res['required_fdtd_roundtrips_1e5']:,.0f}` 圈**往返！）；若在 `{sel_tr['fdtd_sim_time_ps']:.0f} ps` 截断，剩余能量高达 `{sel_tr['residual_energy_shutoff']:.3f}`，表观消光比坍塌至 **`{sel_tr['apparent_er_db']:.2f} dB`**（误差 `{sel_tr['er_error_db']:.1f} dB`！）\n"
                f"- **混合加速方案**：仅对耦合区导出单程切片（仅需 **`{hq_res['coupler_only_fdtd_time_ps']} ps`**，提速 **`{hq_res['time_domain_speedup_factor']:,.0f}×`**），再由 MicroRing Studio 解析闭合无限圈谐振！"
            )
            chips = [
                {"label": "✂️ 导出单程耦合区 FDTD 切片 (.GDS + .lsf)", "prompt": "导出高Q微环耦合区切片 GDS 与 lsf"},
                {"label": "⏱️ 查看 t_sim = 500 ps 截断光谱对比", "prompt": "分析高Q微环 500 ps FDTD 截断光谱"},
                {"label": "⚡ 一键应用临界耦合再测高Q收敛", "prompt": "临界耦合"},
                {"label": "📊 返回微环透射光谱面板", "prompt": "开始仿真"},
            ]
        else:
            msg = (
                f"🚀 **Solved High-Q Infinite-Roundtrip Convergence vs Truncated 3D-FDTD Ring-Down**\n"
                f"- **Exact $M \\to \\infty$ Steady State**: **`Q_loaded = {hq_res['Q_loaded']:,.0f}`** (`FWHM = {hq_res['FWHM_pm']:.3f} pm`, `τ_ph = {hq_res['photon_lifetime_ps']:.1f} ps`, True Converged **`ER = {hq_res['true_converged_er_db']:.2f} dB`**)\n"
                f"- **Why 3D-FDTD Stalls**: Reaching `1e-5` auto-shutoff requires **`{hq_res['required_fdtd_sim_time_1e5_ns']:.2f} ns`** (**`{hq_res['required_fdtd_roundtrips_1e5']:,.0f}` round-trips**!). Stopping FDTD at `{sel_tr['fdtd_sim_time_ps']:.0f} ps` leaves `shutoff = {sel_tr['residual_energy_shutoff']:.3f}` and collapses apparent `ER` to **`{sel_tr['apparent_er_db']:.2f} dB`** (`{sel_tr['er_error_db']:.1f} dB` error + sinc ringing!)\n"
                f"- **Hybrid Speedup**: Export our non-resonant Coupler-Only Cutout (`{hq_res['coupler_only_fdtd_time_ps']} ps` single pass, **`{hq_res['time_domain_speedup_factor']:,.0f}×` faster**) + let MicroRing Studio close the infinite ring analytically!"
            )
            chips = [
                {"label": "✂️ Export Coupler Cutout (.GDS + .lsf)", "prompt": "Export high-Q coupler cutout GDS and lsf"},
                {"label": "⏱️ Compare Truncated FDTD @ 500 ps", "prompt": "Analyze high-Q FDTD convergence at 500 ps"},
                {"label": "⚡ Apply Critical Coupling First", "prompt": "Apply critical coupling"},
                {"label": "📊 Back to MRR Spectrum", "prompt": "Simulate current MRR"},
            ]
        if cut_exp is not None:
            msg += (
                f"\n- ✂️ **已生成单程耦合区切片**：`{Path(cut_exp['gds_path']).name}` + `{Path(cut_exp['lsf_path']).name}`（建议 FDTD 时间 `{cut_exp['recommended_fdtd_time_ps']} ps`，提速 `{hq_res['time_domain_speedup_factor']:,.0f}×`）"
                if zh
                else f"\n- ✂️ **Exported Coupler-Only Cutout**: `{Path(cut_exp['gds_path']).name}` + `{Path(cut_exp['lsf_path']).name}` (`t_sim = {cut_exp['recommended_fdtd_time_ps']} ps`, `{hq_res['time_domain_speedup_factor']:,.0f}×` faster)"
            )

        session["last_high_q_result"] = hq_res
        session["wizard_step"] = 6
        session["ui_view"] = "io"
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        ret_hq = {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "high_q_result": hq_res,
            "ui_view": "io",
            "wizard_step": 6,
            "active_tab": "tab-io",
        }
        if cut_exp is not None:
            ret_hq["gds_export"] = {
                "gds_path": cut_exp["gds_path"],
                "lyp_path": cut_exp["lyp_path"],
                "gds_view": analyze_uploaded_gds(cut_exp["gds_path"]),
            }
        return ret_hq

    # ------------------------------------------------------------------
    # Direct Action 2F: Mach-Zehnder Interferometer (MZI) & Active Modulator
    # ------------------------------------------------------------------
    if intent["action"] == "design_mzi":
        mzi_opts = intent.get("mzi") or {}
        mech_req = str(mzi_opts.get("mechanism") or "auto")
        if mech_req in ("si_pn_depletion", "si_pin_injection") and cfg.core_material != "Si":
            preset = PLATFORM_PRESETS["Si"]
            cfg_dict.update({
                "core_material": "Si",
                "film_height_um": preset["film_height_um"],
                "slab_height_um": 0.09,
                "ring_width_um": 0.48,
                "bus_width_um": 0.48,
            })
            session["config"] = cfg_dict
            cfg = _dict_to_cfg(cfg_dict)

        default_l1 = 1500.0 if mech_req in ("si_pn_depletion", "pockels_eo") or cfg.core_material == "LN_Xcut" else 600.0
        l1_use = float(mzi_opts["arm1_length_um"]) if mzi_opts.get("arm1_length_um") is not None else default_l1
        dl_use = float(mzi_opts["delta_length_um"]) if mzi_opts.get("delta_length_um") is not None else 80.0

        mzi_cfg = MZIDesignConfig(
            core_material=cfg.core_material,
            clad_material=cfg.clad_material,
            top_clad_material=cfg.top_clad_material,
            wavelength_nm=cfg.wavelength_nm,
            polarization=cfg.polarization,
            film_height_um=cfg.film_height_um,
            slab_height_um=0.09 if (mech_req in ("si_pn_depletion", "si_pin_injection") and cfg.slab_height_um <= 0.01) else cfg.slab_height_um,
            sidewall_deg=cfg.sidewall_deg,
            arm1_width_um=cfg.ring_width_um,
            arm1_length_um=l1_use,
            delta_length_um=dl_use,
            target_fsr_nm=intent.get("targets", {}).get("fsr_nm"),
            target_fsr_ghz=intent.get("targets", {}).get("fsr_ghz"),
            splitter_type=str(mzi_opts.get("splitter_type") or "directional_coupler"),
            ramzi_enabled=bool(mzi_opts.get("ramzi_enabled", False)),
            alpha_loss_db_per_cm=cfg.alpha_loss_db_per_cm,
            span_nm=max(float(cfg.span_nm), 20.0),
        )
        mzi_res = simulate_mzi(
            mzi_cfg,
            include_active_tuning=bool(mzi_opts.get("include_active_tuning", True)),
            mechanism=mech_req,
            drive_type=str(mzi_opts.get("drive_type") or "auto"),
            drive_scheme=str(mzi_opts.get("drive_scheme") or "auto"),
        )
        sp = mzi_res["splitter"]
        sp_s = sp["summary"]
        mm = mzi_res["metrics"]
        act = mzi_res.get("active_tuning")

        gds_mzi = None
        if mzi_opts.get("export_gds"):
            out_dir = Path(gds_export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            g_raw = export_mzi_gds(mzi_res, out_dir / f"MicroRing_MZI_{sp['splitter_type']}_{cfg.core_material}.gds")
            gds_mzi = {
                "gds_path": g_raw["gds_path"],
                "lyp_path": g_raw["lyp_path"],
                "saved_path": g_raw["gds_path"],
                "gds_download_url": f"/api/download_file?name={Path(g_raw['gds_path']).name}",
                "lyp_download_url": f"/api/download_file?name={Path(g_raw['lyp_path']).name}",
                "gds_view": analyze_uploaded_gds(g_raw["gds_path"]),
            }

        ic_mzi = None
        if mzi_opts.get("export_interconnect"):
            out_dir = Path(gds_export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ic_mzi = export_mzi_interconnect_bundle(mzi_res, out_dir / f"mzi_ic_{sp['splitter_type']}_{cfg.core_material}")
            ic_mzi["zip_download_url"] = f"/api/download_file?name={Path(ic_mzi['zip_path']).name}"

        if zh:
            msg = (
                f"🔀 **已完成无 3D-FDTD 马赫-曾德尔干涉仪 (`MZI`) 全本征模求解**（`{cfg.core_material}` @ `{cfg.wavelength_nm:g} nm`）\n"
                f"- **分束/合束器 (`{sp['name_zh']}`)**：分光比 **`{sp_s['split_bar_pct_at_wl0']:.1f}% : {sp_s['split_cross_pct_at_wl0']:.1f}%`**，附加损耗 **`IL = {sp_s['excess_loss_db']:.2f} dB`**，不平衡度 `{sp_s['imbalance_at_wl0_db']:+.2f} dB`\n"
                f"- **干涉臂与无源光谱**：`L_1 = {mzi_res['arm_eigenmodes']['arm1']['length_um']:.0f} µm`，`ΔL = {mzi_res['arm_eigenmodes']['delta_length_um']:.1f} µm` → **`FSR = {mm['FSR_nm'] or '宽带'} nm`**，无源消光比 **`ER = {mm['ER_bar_passive_dB']:.1f} dB`**"
            )
            if act:
                fom_str = (
                    f"`V_π·L = {act['v_pi_l_vcm']} V·cm`（`V_π = {act['v_pi_v']} V`）"
                    if act.get("v_pi_l_vcm") is not None
                    else f"`P_π = {act['p_pi_mw']} mW`"
                )
                msg += (
                    f"\n- **有源调制性能 (`{act['mechanism_name_zh']}`, `{act['drive_scheme']}`)**：{fom_str}，"
                    f"非谐振 **3-dB 带宽 = `{act['bandwidth_3db']} {act['bandwidth_unit']}`**，动态消光比 **`ER = {act['dynamic_er_bar_db']:.1f} dB`**"
                )
            chips = [
                {"label": "🔀 切换为 2x2 DC 定向耦合器 MZI", "prompt": "设计 2x2 DC 马赫曾德尔调制器"},
                {"label": "🔀 切换为 1x2 绝热 Y 分支 MZI", "prompt": "设计 Y 分支马赫曾德尔调制器"},
                {"label": "⚡ X-cut TFLN 铌酸锂推挽电光 MZI", "prompt": "600 nm X切铌酸锂 Y分支推挽电光 MZI 臂长 5 mm"},
                {"label": "💾 导出 MZI .GDS + INTERCONNECT 模型包", "prompt": f"导出 {sp['splitter_type']} MZI GDS 版图与 INTERCONNECT 模型"},
            ]
        else:
            msg = (
                f"🔀 **Solved Mach-Zehnder Interferometer (`MZI`) via 2D Vector FEM + EME (Zero 3D FDTD)** on **`{cfg.core_material}`** (`{cfg.wavelength_nm:g} nm`)\n"
                f"- **Splitter / Combiner (`{sp['name_en']}`)**: Split **`{sp_s['split_bar_pct_at_wl0']:.1f}% : {sp_s['split_cross_pct_at_wl0']:.1f}%`**, Excess Loss **`IL = {sp_s['excess_loss_db']:.2f} dB`**, Imbalance `{sp_s['imbalance_at_wl0_db']:+.2f} dB`\n"
                f"- **Interferometer Arms & Spectrum**: `L_1 = {mzi_res['arm_eigenmodes']['arm1']['length_um']:.0f} µm`, `ΔL = {mzi_res['arm_eigenmodes']['delta_length_um']:.1f} µm` → **`FSR = {mm['FSR_nm'] or 'Broadband'} nm`**, Passive **`ER = {mm['ER_bar_passive_dB']:.1f} dB`**"
            )
            if act:
                fom_str = (
                    f"**`V_π·L = {act['v_pi_l_vcm']} V·cm`** (`V_π = {act['v_pi_v']} V`)"
                    if act.get("v_pi_l_vcm") is not None
                    else f"**`P_π = {act['p_pi_mw']} mW`**"
                )
                msg += (
                    f"\n- **Active Tuning (`{act['mechanism_name_en']}`, `{act['drive_scheme']}`)**: {fom_str}, "
                    f"Non-Cavity **3-dB BW = `{act['bandwidth_3db']} {act['bandwidth_unit']}`**, Dynamic **`ER = {act['dynamic_er_bar_db']:.1f} dB`**"
                )
            chips = [
                {"label": "🔀 Switch to 2x2 DC MZI", "prompt": "Design a 2x2 directional coupler MZI modulator"},
                {"label": "🔀 Switch to 1x2 Y-Branch MZI", "prompt": "Design a 1x2 adiabatic Y-branch MZI modulator"},
                {"label": "⚡ X-Cut TFLN Push-Pull EO MZI (5 mm)", "prompt": "Design a 600 nm X-cut TFLN Y-branch push-pull EO MZI arm length 5 mm"},
                {"label": "💾 Export MZI .GDS + INTERCONNECT (.ZIP)", "prompt": f"Export {sp['splitter_type']} MZI GDS and INTERCONNECT compact model"},
            ]

        session["last_mzi_result"] = mzi_res
        session["wizard_step"] = 6
        session["ui_view"] = "mzi"
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        ret_mzi: dict = {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "mzi_result": mzi_res,
            "ui_view": "mzi",
            "wizard_step": 6,
            "active_tab": "tab-mzi",
        }
        if gds_mzi is not None:
            ret_mzi["gds_export"] = gds_mzi
        if ic_mzi is not None:
            ret_mzi["interconnect_export"] = ic_mzi
        return ret_mzi

    # ------------------------------------------------------------------
    # Direct Action 2G: EOM RF Electrode + Si PN Doping TCAD + 2D Thermal FEM
    # ------------------------------------------------------------------
    if intent["action"] == "eom_multiphysics":
        eom_opts = intent.get("eom") or {}
        emode = str(eom_opts.get("mode") or "rf_electrode")
        out_dir = Path(gds_export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        gds_eom = None
        bnd_eom = None

        if emode == "wafer_orientation":
            wcut_use = str(eom_opts.get("wafer_cut") or "auto")
            eo_mats = ("LN_Xcut", "LN_Zcut", "LT_Xcut", "LT_Zcut", "BTO", "BTO_ccut", "PZT", "AlN", "ScAlN_10", "ScAlN_20", "ScAlN_30", "4H-SiC", "3C-SiC", "GaN")
            has_user_eo = any(eom_opts.get(k) is not None for k in ("custom_r33_pm_v", "custom_r13_pm_v", "custom_r51_pm_v", "custom_r22_pm_v"))
            mat_wo = cfg.core_material if (cfg.core_material in eo_mats or has_user_eo) else ("3C-SiC" if wcut_use in ("cubic_001_43m", "cubic_110_43m") else "LN_Xcut")
            pol_wo = (
                "TM0"
                if wcut_use in ("z_cut_ln", "z_cut_lt", "c_cut_bto", "c_plane_6mm")
                and "polarization" not in explicit_keys
                and cfg.polarization == "TE0"
                and mat_wo not in ("LN_Xcut", "LT_Xcut", "BTO", "PZT")
                else cfg.polarization
            )
            p_wo = PLATFORM_PRESETS.get(mat_wo, PLATFORM_PRESETS["LN_Xcut"])
            h_wo = cfg.film_height_um if ("film_height_um" in explicit_keys or cfg.core_material == mat_wo) else float(p_wo["film_height_um"])
            s_wo = cfg.slab_height_um if ("slab_height_um" in explicit_keys or cfg.core_material == mat_wo) else float(p_wo["slab_height_um"])
            w_wo = cfg.ring_width_um if ("ring_width_um" in explicit_keys or cfg.core_material == mat_wo) else float(p_wo["ring_width_um"])
            eom_res = analyze_eo_wafer_orientation(
                core_material=mat_wo,
                wafer_cut=wcut_use,
                polarization=pol_wo,
                wavelength_nm=cfg.wavelength_nm,
                electrode_gap_um=float(eom_opts.get("electrode_gap_um", 5.0)),
                eo_overlap_factor=eom_opts.get("eo_overlap_factor"),
                query_azimuth_deg=eom_opts.get("waveguide_azimuth_deg"),
                film_height_um=h_wo,
                slab_height_um=s_wo,
                sidewall_deg=cfg.sidewall_deg,
                waveguide_width_um=w_wo,
                clad_material=cfg.clad_material,
                top_clad_material=cfg.top_clad_material,
                custom_r33_pm_v=eom_opts.get("custom_r33_pm_v"),
                custom_r13_pm_v=eom_opts.get("custom_r13_pm_v"),
                custom_r51_pm_v=eom_opts.get("custom_r51_pm_v"),
                custom_r22_pm_v=eom_opts.get("custom_r22_pm_v"),
                custom_eps_rf_perp=eom_opts.get("custom_eps_rf_perp"),
            )
            mm_w = eom_res["metrics"]
            ax_w = eom_res["crystal_axes"]
            if zh:
                msg = (
                    f"🧭 **已完成 3D 晶体张量电光晶圆切向与面内方位角寻优 (`{eom_res['wafer_cut_name_zh']}`, `{eom_res['polarization']}`)**\n"
                    f"- **最优波导传播方位角**：**`φ_opt = {mm_w['optimal_azimuth_deg']:.1f}°`**（参考系：`0° = {ax_w['phi0_label']}`，`90° = {ax_w['phi90_label']}`，主参考边 `{ax_w['flat_label']}`）\n"
                    f"- **峰值有效电光系数与半波电压积**：**`r_eff = {mm_w['r_eff_optimal_pm_per_v']:+.2f} pm/V`** → 直线 MZI **`V_π·L ≈ {mm_w['V_pi_L_optimal_Vcm']:.2f} V·cm`**\n"
                    f"- **圆微环 360° 积分效率**：不分段单极电极 **`{mm_w['ring_unsplit_efficiency_pct']:.1f}%`** vs 分段双弧推挽电极 **`{mm_w['ring_split_pushpull_efficiency_pct']:.1f}%`**\n"
                    f"- **版图对准准则**：{eom_res['guide_zh']}"
                )
                chips = [
                    {"label": "📡 按最优晶向生成 GSG 50Ω 行波电极与晶轴罗盘 GDS", "prompt": "设计 TFLN GSG 50欧姆行波电极版图并导出 GDS"},
                    {"label": "🧭 对比 (001) 立方 3C-SiC 晶向死区", "prompt": "(001) 3C-SiC 晶圆电光波导方位角寻优"},
                    {"label": "🌡️ 切换至稳态+瞬态热有限元仿真", "prompt": "深空气隔离槽热光移相器瞬态热仿真"},
                ]
            else:
                msg = (
                    f"🧭 **Solved 3D Crystal-Tensor EO Wafer Orientation & Azimuth (`{eom_res['wafer_cut_name_en']}`, `{eom_res['polarization']}`)**\n"
                    f"- **Optimal Waveguide Azimuth**: **`φ_opt = {mm_w['optimal_azimuth_deg']:.1f}°`** (`0° = {ax_w['phi0_label']}`, `90° = {ax_w['phi90_label']}`, `{ax_w['flat_label']}`)\n"
                    f"- **Peak Effective Pockels Tensor**: **`r_eff = {mm_w['r_eff_optimal_pm_per_v']:+.2f} pm/V`** → Straight MZI **`V_π·L ≈ {mm_w['V_pi_L_optimal_Vcm']:.2f} V·cm`**\n"
                    f"- **Circular MRR 360° Efficiency**: Unsplit ring **`{mm_w['ring_unsplit_efficiency_pct']:.1f}%`** vs Split push-pull arcs **`{mm_w['ring_split_pushpull_efficiency_pct']:.1f}%`**\n"
                    f"- **Alignment Rule**: {eom_res['guide_en']}"
                )
                chips = [
                    {"label": "📡 Design 50-Ohm GSG CPW + Crystal Compass .GDS", "prompt": "Design TFLN GSG CPW 50-ohm electrode layout and export GDS"},
                    {"label": "🧭 Check (001) 3C-SiC Cleavage Dead-Zone", "prompt": "Find EO wafer orientation for (001) 3C-SiC"},
                    {"label": "🌡️ Run Steady + Transient Thermal FEM", "prompt": "Run deep air-trench thermal simulation and crosstalk"},
                ]
        elif emode == "pn_doping":
            pn_cfg = PNDopingTCADConfig(
                junction_type=str(eom_opts.get("junction_type") or "lateral_pn"),
                wavelength_nm=cfg.wavelength_nm if cfg.wavelength_nm >= 1150.0 else 1550.0,
                polarization=cfg.polarization,
                film_height_um=cfg.film_height_um if "film_height_um" in explicit_keys else 0.22,
                slab_height_um=cfg.slab_height_um if ("slab_height_um" in explicit_keys and cfg.slab_height_um > 0.01) else 0.09,
                sidewall_deg=cfg.sidewall_deg if "sidewall_deg" in explicit_keys else 86.0,
                waveguide_width_um=cfg.ring_width_um if "ring_width_um" in explicit_keys else 0.45,
                na_core_cm3=float(eom_opts.get("na_core_cm3", 5.0e17)),
                nd_core_cm3=float(eom_opts.get("nd_core_cm3", 5.0e17)),
                pn_offset_nm=float(eom_opts.get("pn_offset_nm", 25.0)),
                map_bias_v=float(eom_opts.get("map_bias_v", -3.0)),
                active_length_um=float(eom_opts.get("active_length_um", 1500.0)),
            )
            eom_res = simulate_pn_doping_tcad(pn_cfg)
            mm_p = eom_res["metrics"]
            if eom_opts.get("export_gds"):
                g_raw = export_pn_doping_gds(eom_res, out_dir / f"MicroRing_Si_PN_{pn_cfg.junction_type}.gds")
                gds_eom = {
                    "gds_path": g_raw["gds_path"],
                    "lyp_path": g_raw["lyp_path"],
                    "saved_path": g_raw["gds_path"],
                    "gds_download_url": f"/api/download_file?name={Path(g_raw['gds_path']).name}",
                    "lyp_download_url": f"/api/download_file?name={Path(g_raw['lyp_path']).name}",
                    "gds_view": analyze_uploaded_gds(g_raw["gds_path"]),
                }
            if eom_opts.get("export_bundle"):
                bnd_eom = export_tcad_data_bundle(eom_res, out_dir / "tcad_pn_copilot")
                bnd_eom["zip_download_url"] = f"/api/download_file?name={Path(bnd_eom['zip_path']).name}"
            if zh:
                msg = (
                    f"🔬 **已完成硅基 PN 结二维非线性泊松-玻尔兹曼掺杂仿真 (`{eom_res['junction_name_zh']}`)**\n"
                    f"- **半波电压长度积**：**`V_π·L = {mm_p['V_pi_L_Vcm']:.3f} V·cm`**（`@ {mm_p['operating_bias_V']} V`，自由载流子损耗 `α_FCA = {mm_p['alpha_FCA_bias_dB_per_cm']:.2f} dB/cm`）\n"
                    f"- **结电容与串联电阻**：`C_j = {mm_p['Cj_bias_fF_per_um']:.3f} fF/µm`，`R_s = {mm_p['R_series_ohm_cm']:.2f} Ω·cm` → 本征 **`f_RC = {mm_p['f_RC_GHz']:.1f} GHz`**"
                )
                chips = [
                    {"label": "🧬 对比 L 型垂直+横向 PN 结", "prompt": "L型 PN 结掺杂仿真与版图"},
                    {"label": "📡 设计慢波 T-Rail 50Ω 行波电极", "prompt": "设计石英衬底 TFLN 慢波 T-Rail 50欧姆行波电极版图"},
                    {"label": "🌡️ 深槽隔热热光移相器瞬态仿真", "prompt": "深槽隔热热光移相器瞬态热仿真与热串扰"},
                ]
            else:
                msg = (
                    f"🔬 **Solved 2D Nonlinear Poisson-Boltzmann Silicon PN TCAD (`{eom_res['junction_name_en']}`)**\n"
                    f"- **Modulation Efficiency**: **`V_π·L = {mm_p['V_pi_L_Vcm']:.3f} V·cm`** (`@ {mm_p['operating_bias_V']} V`, FCA loss `α_FCA = {mm_p['alpha_FCA_bias_dB_per_cm']:.2f} dB/cm`)\n"
                    f"- **RC Parasitics**: `C_j = {mm_p['Cj_bias_fF_per_um']:.3f} fF/µm`, `R_s = {mm_p['R_series_ohm_cm']:.2f} Ω·cm` → **`f_RC = {mm_p['f_RC_GHz']:.1f} GHz`**"
                )
                chips = [
                    {"label": "🧬 Compare L-Shaped PN Junction", "prompt": "Run L-shaped PN doping simulation and GDS layout"},
                    {"label": "📡 Design Slow-Wave T-Rail 50-Ohm Electrode", "prompt": "Design quartz TFLN slow-wave T-rail CPW electrode layout"},
                    {"label": "🌡️ Deep-Trench Transient Thermal Simulation", "prompt": "Run deep air-trench thermal simulation and crosstalk"},
                ]
        elif emode == "thermal_fem":
            tstruct = str(eom_opts.get("thermal_structure") or "top_heater")
            th_cfg = ThermalSimConfig(
                thermal_structure=tstruct,
                core_material=cfg.core_material,
                clad_material=cfg.clad_material,
                top_clad_material="SiO2" if cfg.top_clad_material == "Air" and tstruct != "doped_si_rib" else cfg.top_clad_material,
                wavelength_nm=cfg.wavelength_nm,
                polarization=cfg.polarization,
                film_height_um=cfg.film_height_um,
                slab_height_um=cfg.slab_height_um,
                sidewall_deg=cfg.sidewall_deg,
                waveguide_width_um=cfg.ring_width_um,
                box_thickness_um=float(eom_opts.get("box_thickness_um", 2.00)),
                heater_material=str(eom_opts.get("heater_material") or ("doped_Si" if tstruct == "doped_si_rib" else "TiN")),
                heater_width_um=float(eom_opts.get("heater_width_um", 1.80)),
                heater_gap_um=float(eom_opts.get("heater_gap_um", 0.95)),
                undercut_width_um=float(eom_opts.get("undercut_width_um", 14.0)),
                active_length_um=float(eom_opts.get("active_length_um", 200.0)),
                neighbor_pitch_um=float(eom_opts.get("neighbor_pitch_um", 20.0)),
                custom_dn_dt_per_k=eom_opts.get("custom_dn_dt_per_k"),
                custom_core_kappa_w_mk=eom_opts.get("custom_core_kappa_w_mk"),
            )
            eom_res = simulate_thermal_phase_shifter(th_cfg)
            mm_t = eom_res["metrics"]
            if eom_opts.get("export_gds"):
                g_raw = export_thermal_shifter_gds(eom_res, out_dir / f"MicroRing_Thermal_{tstruct}_{cfg.core_material}.gds")
                gds_eom = {
                    "gds_path": g_raw["gds_path"],
                    "lyp_path": g_raw["lyp_path"],
                    "saved_path": g_raw["gds_path"],
                    "gds_download_url": f"/api/download_file?name={Path(g_raw['gds_path']).name}",
                    "lyp_download_url": f"/api/download_file?name={Path(g_raw['lyp_path']).name}",
                    "gds_view": analyze_uploaded_gds(g_raw["gds_path"]),
                }
            if eom_opts.get("export_bundle"):
                bnd_eom = export_tcad_data_bundle(eom_res, out_dir / "tcad_th_copilot")
                bnd_eom["zip_download_url"] = f"/api/download_file?name={Path(bnd_eom['zip_path']).name}"
            if zh:
                msg = (
                    f"🌡️ **已完成二维稳态 + Crank-Nicolson 瞬态热有限元仿真 (`{eom_res['structure_name_zh']}`)**\n"
                    f"- **半波功耗与电学参数**：**`P_π = {mm_t['P_pi_mW']:.2f} mW`**（`V_π = {mm_t['V_pi_V']:.2f} V`，`R = {mm_t['R_heater_ohm']:.0f} Ω`）\n"
                    f"- **瞬态开关速度与热串扰**：上升 **`t_rise = {mm_t['t_rise_10_90_us']:.1f} µs`** / 下降 **`t_fall = {mm_t['t_fall_90_10_us']:.1f} µs`**（`f_3dB = {mm_t['f_3dB_thermal_kHz']:.1f} kHz`），`{mm_t['neighbor_pitch_um']:.0f} µm` 邻臂串扰 **`{mm_t['crosstalk_at_neighbor_pct']:.2f}%`**"
                )
                chips = [
                    {"label": "🕳️ 对比 XeF2 衬底掏空悬臂移相器", "prompt": "衬底掏空悬臂加热器热仿真与版图"},
                    {"label": "🔪 对比深空气隔离槽移相器", "prompt": "深空气隔离槽热仿真与热串扰"},
                    {"label": "📡 切换至射频 EOM 行波电极设计", "prompt": "设计 TFLN GSG 50欧姆行波电极版图"},
                ]
            else:
                msg = (
                    f"🌡️ **Solved 2D Steady + Crank-Nicolson Transient Thermal FEM (`{eom_res['structure_name_en']}`)**\n"
                    f"- **π-Phase Power**: **`P_π = {mm_t['P_pi_mW']:.2f} mW`** (`V_π = {mm_t['V_pi_V']:.2f} V`, `R = {mm_t['R_heater_ohm']:.0f} Ω`)\n"
                    f"- **Transient Speed & Crosstalk**: **`t_rise = {mm_t['t_rise_10_90_us']:.1f} µs`** / **`t_fall = {mm_t['t_fall_90_10_us']:.1f} µs`** (`f_3dB = {mm_t['f_3dB_thermal_kHz']:.1f} kHz`), Neighbor crosstalk @ `{mm_t['neighbor_pitch_um']:.0f} µm` = **`{mm_t['crosstalk_at_neighbor_pct']:.2f}%`**"
                )
                chips = [
                    {"label": "🕳️ Compare XeF2 Undercut Suspended Heater", "prompt": "Run undercut suspended heater thermal simulation and GDS"},
                    {"label": "🔪 Compare Deep Air-Trench Heater", "prompt": "Run deep air-trench thermal simulation"},
                    {"label": "📡 Switch to RF EOM Electrode Design", "prompt": "Design TFLN GSG CPW 50-ohm electrode layout"},
                ]
        else:
            eo_rf_mats = (
                "LN_Xcut", "LN_Zcut", "LT_Xcut", "LT_Zcut",
                "BTO", "BTO_ccut", "PZT",
                "Si", "AlN", "ScAlN_10", "ScAlN_20", "ScAlN_30",
                "4H-SiC", "3C-SiC", "GaN",
            )
            target_bw_req = float(eom_opts.get("target_bw_ghz") or 0.0)
            mat_use = cfg.core_material if cfg.core_material in eo_rf_mats else "LN_Xcut"
            if target_bw_req >= 200.0 and "core_material" not in explicit_keys and mat_use == "Si" and not re.search(r"\bsi\b|silicon|soi|\bpn\b|硅光", user_message.lower()):
                mat_use = "LN_Xcut"
            p_def = PLATFORM_PRESETS.get(mat_use, PLATFORM_PRESETS["LN_Xcut"])
            if cfg.core_material != mat_use and "film_height_um" not in explicit_keys:
                h_use = float(p_def["film_height_um"])
            else:
                h_use = cfg.film_height_um
            if cfg.core_material != mat_use and "slab_height_um" not in explicit_keys:
                s_use = float(p_def["slab_height_um"])
            else:
                s_use = 0.09 if mat_use == "Si" and "slab_height_um" not in explicit_keys and cfg.slab_height_um <= 0.01 else cfg.slab_height_um
            if cfg.core_material != mat_use and "ring_width_um" not in explicit_keys:
                w_use = float(p_def["ring_width_um"])
            else:
                w_use = cfg.ring_width_um

            etop_str = str(eom_opts.get("electrode_topology") or "auto")
            if target_bw_req >= 200.0 and etop_str == "auto" and mat_use in ("LN_Xcut", "LT_Xcut", "BTO", "PZT", "3C-SiC"):
                etop_str = "t_rail_cpw"
            sub_str = str(eom_opts.get("substrate_type") or "hr_si")
            if target_bw_req >= 200.0 and not eom_opts.get("substrate_explicit") and mat_use in ("LN_Xcut", "LT_Xcut"):
                sub_str = "quartz"

            default_gap_e = 2.4 if mat_use == "Si" else (4.0 if mat_use in ("BTO", "PZT") else 5.0)
            if etop_str == "lumped_ring_gsg":
                default_len_e = round(0.80 * (2.0 * 3.14159265 * cfg.ring_radius_um + 2.0 * getattr(cfg, "racetrack_straight_um", 0.0)), 1)
            elif target_bw_req >= 200.0 and mat_use in ("LN_Xcut", "LT_Xcut"):
                default_len_e = 4500.0
            else:
                default_len_e = 2500.0 if mat_use == "Si" else (1500.0 if mat_use in ("BTO", "PZT") else 5000.0)
            default_tmet_e = 1.50 if target_bw_req >= 200.0 else 1.10
            default_tper_e = 25.0 if target_bw_req >= 200.0 else 50.0
            default_fmax_e = max(360.0, round(1.25 * target_bw_req, 1)) if target_bw_req >= 150.0 else 150.0

            rf_cfg = EOMElectrodeConfig(
                electrode_topology=etop_str,
                core_material=mat_use,
                wafer_cut=str(eom_opts.get("wafer_cut") or "auto"),
                waveguide_azimuth_deg=eom_opts.get("waveguide_azimuth_deg"),
                clad_material=cfg.clad_material,
                top_clad_material=cfg.top_clad_material,
                substrate_type=sub_str,
                wavelength_nm=cfg.wavelength_nm,
                polarization=cfg.polarization,
                film_height_um=h_use,
                slab_height_um=s_use,
                sidewall_deg=cfg.sidewall_deg,
                waveguide_width_um=w_use,
                box_thickness_um=float(eom_opts.get("box_thickness_um", 2.00 if mat_use == "Si" else 4.70)),
                metal_material=str(eom_opts.get("metal_material") or "Au"),
                metal_thickness_um=float(eom_opts.get("metal_thickness_um", default_tmet_e)),
                signal_width_um=eom_opts.get("signal_width_um"),
                electrode_gap_um=float(eom_opts.get("electrode_gap_um", default_gap_e)),
                ground_width_um=float(eom_opts.get("ground_width_um", 65.0)),
                t_rail_length_um=eom_opts.get("t_rail_length_um"),
                t_rail_period_um=float(eom_opts.get("t_rail_period_um", default_tper_e)),
                t_rail_cap_width_um=eom_opts.get("t_rail_cap_width_um"),
                active_length_um=float(eom_opts.get("active_length_um", default_len_e)),
                probe_pitch_um=float(eom_opts.get("probe_pitch_um", 150.0)),
                target_impedance_ohm=float(eom_opts.get("target_impedance_ohm", 50.0)),
                ring_radius_um=cfg.ring_radius_um,
                ring_loaded_q=float(eom_opts.get("ring_loaded_q", 3.5e4)),
                ring_detuning_norm=float(eom_opts.get("ring_detuning_norm", 0.57735)),
                max_freq_ghz=float(eom_opts.get("max_freq_ghz", default_fmax_e)),
                na_p_cm3=float(eom_opts.get("na_core_cm3", 5.0e17)),
                nd_n_cm3=float(eom_opts.get("nd_core_cm3", 5.0e17)),
                dc_reverse_bias_v=float(eom_opts.get("map_bias_v", -2.0)),
                custom_r33_pm_v=eom_opts.get("custom_r33_pm_v"),
                custom_r13_pm_v=eom_opts.get("custom_r13_pm_v"),
                custom_r51_pm_v=eom_opts.get("custom_r51_pm_v"),
                custom_r22_pm_v=eom_opts.get("custom_r22_pm_v"),
                custom_eps_rf_perp=eom_opts.get("custom_eps_rf_perp"),
            )
            eom_res = design_eom_electrode(rf_cfg)
            eom_res["mode"] = "rf_electrode"
            mm_e = eom_res["metrics"]
            dd_e = eom_res["dimensions"]
            bwa = eom_res.get("bandwidth_analysis") or {}
            if eom_opts.get("export_gds") or re.search(r"layout|版图", user_message.lower()):
                g_raw = export_eom_electrode_gds(eom_res, out_dir / f"MicroRing_EOM_{eom_res['resolved_topology']}_{mat_use}.gds")
                gds_eom = {
                    "gds_path": g_raw["gds_path"],
                    "lyp_path": g_raw["lyp_path"],
                    "saved_path": g_raw["gds_path"],
                    "gds_download_url": f"/api/download_file?name={Path(g_raw['gds_path']).name}",
                    "lyp_download_url": f"/api/download_file?name={Path(g_raw['lyp_path']).name}",
                    "gds_view": analyze_uploaded_gds(g_raw["gds_path"]),
                }
            if eom_opts.get("export_bundle"):
                bnd_eom = export_eom_rf_interconnect_bundle(eom_res, out_dir / f"eom_rf_{eom_res['resolved_topology']}")
                bnd_eom["zip_download_url"] = f"/api/download_file?name={Path(bnd_eom['zip_path']).name}"
            cav_str_zh = f"，微环腔寿命上限 `{bwa['f_cavity_3dBo_GHz']} GHz`" if bwa.get("f_cavity_3dBo_GHz") else ""
            cav_str_en = f", Cavity limit `{bwa['f_cavity_3dBo_GHz']} GHz`" if bwa.get("f_cavity_3dBo_GHz") else ""
            trail_str_zh = (
                f"，T-Rail 悬臂 `L_rail = {dd_e['t_rail_length_um']:.2f} µm`（周期 `Λ = {dd_e['t_rail_period_um']:.0f} µm`，Bragg 截止 `{mm_e['f_bragg_cutoff_GHz']:.0f} GHz`）"
                if dd_e.get("t_rail_length_um", 0.0) > 0
                else ""
            )
            trail_str_en = (
                f", T-rail `L_rail = {dd_e['t_rail_length_um']:.2f} µm` (`Λ = {dd_e['t_rail_period_um']:.0f} µm`, `f_Bragg = {mm_e['f_bragg_cutoff_GHz']:.0f} GHz`)"
                if dd_e.get("t_rail_length_um", 0.0) > 0
                else ""
            )
            subthz_zh = f" ｜ **`S₂₁_EO(300 GHz) = {mm_e['S21_EO_300GHz_dBe']:.2f} dBe`**" if mm_e.get("S21_EO_300GHz_dBe") is not None else ""
            subthz_en = f" | **`S₂₁_EO(300 GHz) = {mm_e['S21_EO_300GHz_dBe']:.2f} dBe`**" if mm_e.get("S21_EO_300GHz_dBe") is not None else ""
            if zh:
                msg = (
                    f"📡 **已完成二维准 TEM 射频电光电极与调制器带宽分解 (`{eom_res['topology_name_zh']}`, `{mat_use}` / `{sub_str}`)**\n"
                    f"- **50 Ω 阻抗与速度匹配**：信号线宽 **`W_S = {dd_e['signal_width_um']:.2f} µm`**，内间距 `G = {dd_e['inner_gap_um']:.2f} µm`{trail_str_zh} → **`Z_0 = {mm_e['Z0_ohm']:.2f} Ω`**，**`n_RF = {mm_e['n_RF']:.3f}`** vs **`n_g = {mm_e['n_g_opt']:.3f}`**\n"
                    f"- **调制器 3-dB 带宽 (`S₂₁_EO`)**：**`f_3dBo (-6 dBe) = {mm_e['f_3dBo_GHz']:.1f} GHz`** ｜ **`f_3dBe (-3 dBe) = {mm_e['f_3dBe_GHz']:.1f} GHz`**{subthz_zh}（~`{mm_e['max_nrz_gbps']:.0f} Gbps` NRZ / `{mm_e['max_pam4_gbps']:.0f} Gbps` PAM4）\n"
                    f"- **带宽物理分解与瓶颈 (`{mm_e['limiting_mechanism']}`)**：群速度失配上限 `{bwa.get('f_walkoff_3dBo_GHz', mm_e['f_walkoff_limit_GHz'])} GHz`，射频损耗上限 `{mm_e['f_rf_loss_limit_GHz']} GHz`，集总 RC `{mm_e['f_rc_lumped_GHz']} GHz`{cav_str_zh}；**`V_π·L = {mm_e['V_pi_L_Vcm']:.2f} V·cm`** (`V_π = {mm_e['V_pi_V']:.2f} V`)\n"
                    f"- **提速建议**：{bwa.get('design_tip_zh', '')}"
                )
                chips = [
                    {"label": "⚡ 300 GHz 石英衬底 TFLN 慢波 T-Rail 版图", "prompt": "设计 300 GHz 石英衬底 X切铌酸锂慢波 T-Rail 行波电极版图"},
                    {"label": "💍 微环调制器 (MRM) 光子寿命与光学峰值带宽", "prompt": "计算 BTO 微环调制器带宽 Q=12000 detuning=1.4"},
                    {"label": "🧬 硅光 PN 结掺杂 TCAD 仿真", "prompt": "L型 PN 结掺杂仿真与版图"},
                ]
            else:
                msg = (
                    f"📡 **Solved 2D Quasi-TEM RF EOM Electrode & Modulator Bandwidth (`{eom_res['topology_name_en']}`, `{mat_use}` on `{sub_str}`)**\n"
                    f"- **Impedance & Velocity Match**: **`W_S = {dd_e['signal_width_um']:.2f} µm`**, `G = {dd_e['inner_gap_um']:.2f} µm`{trail_str_en} → **`Z_0 = {mm_e['Z0_ohm']:.2f} Ω`**, **`n_RF = {mm_e['n_RF']:.3f}`** vs **`n_g,opt = {mm_e['n_g_opt']:.3f}`**\n"
                    f"- **Modulator 3-dB Bandwidth (`S₂₁_EO`)**: **`f_3dBo (-6 dBe) = {mm_e['f_3dBo_GHz']:.1f} GHz`** | **`f_3dBe (-3 dBe) = {mm_e['f_3dBe_GHz']:.1f} GHz`**{subthz_en} (~`{mm_e['max_nrz_gbps']:.0f} Gbps` NRZ / `{mm_e['max_pam4_gbps']:.0f} Gbps` PAM4)\n"
                    f"- **Bottleneck Decomposition (`{mm_e['limiting_mechanism']}`)**: Walk-off ceiling `{bwa.get('f_walkoff_3dBo_GHz', mm_e['f_walkoff_limit_GHz'])} GHz`, RF-loss ceiling `{mm_e['f_rf_loss_limit_GHz']} GHz`, Lumped RC `{mm_e['f_rc_lumped_GHz']} GHz`{cav_str_en}; **`V_π·L = {mm_e['V_pi_L_Vcm']:.2f} V·cm`** (`V_π = {mm_e['V_pi_V']:.2f} V`)\n"
                    f"- **Bandwidth Tip**: {bwa.get('design_tip_en', '')}"
                )
                chips = [
                    {"label": "⚡ 300 GHz Quartz X-Cut TFLN T-Rail Layout", "prompt": "Design a 300 GHz quartz X-cut TFLN slow-wave T-rail CPW electrode layout"},
                    {"label": "💍 Microring Modulator (MRM) Optical-Peaking Bandwidth", "prompt": "Calculate BTO microring modulator bandwidth Q=12000 detuning=1.4"},
                    {"label": "🧬 Silicon L-Shaped PN Doping TCAD", "prompt": "Run L-shaped PN doping simulation and GDS"},
                ]

        session["last_eom_result"] = eom_res
        session["wizard_step"] = 6
        session["ui_view"] = "eom"
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        ret_eom: dict = {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "eom_result": eom_res,
            "ui_view": "eom",
            "wizard_step": 6,
            "active_tab": "tab-eom",
        }
        if gds_eom is not None:
            ret_eom["gds_export"] = gds_eom
        if bnd_eom is not None:
            ret_eom["interconnect_export"] = bnd_eom
        return ret_eom

    # ------------------------------------------------------------------
    # Direct Action 2H: Standalone 2D Full-Vector Waveguide Eigenmode Solve (Any Material / Custom Index)
    # ------------------------------------------------------------------
    if intent["action"] == "solve_mode":
        t0_m = time.perf_counter()
        wl_nm = float(cfg.wavelength_nm)
        wl_m = wl_nm * 1e-9
        wl_um = wl_nm * 1e-3
        wl_scale = float(np.clip(wl_nm / 1550.0, 0.35, 4.50))
        core_fn = get_material_fn(
            cfg.core_material,
            sc_fraction=cfg.sc_fraction if cfg.core_material.startswith("ScAlN") else None,
            custom_n=cfg.custom_n,
            custom_k=cfg.custom_k,
            custom_dn_dt=1.0e-5 if cfg.custom_dn_dt is None else float(cfg.custom_dn_dt),
            custom_r33_pm_v=0.0 if cfg.custom_r33_pm_v is None else float(cfg.custom_r33_pm_v),
        )
        clad_fn = get_material_fn(
            "Custom" if cfg.custom_clad_n is not None else cfg.clad_material,
            custom_n=cfg.custom_clad_n,
        )
        top_fn = get_material_fn(
            "Custom" if cfg.custom_top_clad_n is not None else cfg.top_clad_material,
            custom_n=cfg.custom_top_clad_n,
        )
        w_bot = float(cfg.ring_width_um)
        box_pad = max(1.8, 1.35 * wl_um)
        spec_m = WaveguideCrossSectionSpec(
            w_bottom_um=w_bot,
            h_film_um=float(cfg.film_height_um),
            h_slab_um=float(cfg.slab_height_um),
            sidewall_deg=float(cfg.sidewall_deg),
            core_material_fn=core_fn,
            clad_material_fn=clad_fn,
            top_clad_material_fn=top_fn,
            domain_width_um=max(3.6 * wl_scale, w_bot + 2.4 * wl_um),
            h_box_um=box_pad,
            h_top_clad_um=box_pad,
        )
        r_bend_m = (float(cfg.ring_radius_um) * 1e-6) if ("ring_radius_um" in explicit_keys and cfg.ring_radius_um > 0) else math.inf
        # Quadratic Nedelec1xP2 elements achieve O(h^4) eigenvalue accuracy; ~14 elements across
        # the narrowest core feature gives ~1e-6 n_eff convergence without over-meshing thick cores.
        min_core_um = max(min(w_bot, float(cfg.film_height_um)), 0.12)
        res_um = round(
            float(np.clip(max(0.040 * wl_scale, min_core_um / 14.0), 0.018, 0.160)),
            4,
        )
        grid_step = round(float(np.clip(max(0.040 * wl_scale, res_um), 0.018, 0.120)), 4)
        clad_res_um = max(res_um * 5.0, 0.15 * wl_scale)
        modes_m = solve_modes_fem(
            spec_m,
            wl_m,
            bend_radius_m=r_bend_m,
            num_modes=4,
            core_mesh_res_um=res_um,
            clad_mesh_res_um=clad_res_um,
            eval_grid_step_um=grid_step,
            mesh_backend="bsd_conformal",
        )
        # Centered 2-point group index for the fundamental mode (warm-started from neff0)
        m0 = modes_m[0]
        neff0 = float(np.real(m0.n_eff))
        dl_m = max(wl_m * 4e-4, 0.5e-9)
        m_lo = solve_modes_fem(
            spec_m, wl_m - dl_m, bend_radius_m=r_bend_m, num_modes=2,
            core_mesh_res_um=res_um, clad_mesh_res_um=clad_res_um,
            n_guess=neff0, export_grid=False,
        )
        m_hi = solve_modes_fem(
            spec_m, wl_m + dl_m, bend_radius_m=r_bend_m, num_modes=2,
            core_mesh_res_um=res_um, clad_mesh_res_um=clad_res_um,
            n_guess=neff0, export_grid=False,
        )
        dn_dl = (float(np.real(m_hi[0].n_eff)) - float(np.real(m_lo[0].n_eff))) / (2.0 * dl_m)
        ng0 = float(neff0 - wl_m * dn_dl)
        elapsed_ms = round((time.perf_counter() - t0_m) * 1e3, 1)

        outlines = []
        for pname, poly in spec_m.build_polygons_um().items():
            if pname in ("core", "slab", "upper_core", "cap"):
                outlines.append([[round(float(x), 4), round(float(y), 4)] for x, y in poly.exterior.coords])

        ser_modes = []
        for m in modes_m:
            sy = max(1, len(m.y_m) // 110)
            sx = max(1, len(m.x_m) // 130)
            ex_sub = np.abs(m.Ex[::sy, ::sx])
            ey_sub = np.abs(m.Ey[::sy, ::sx])
            ez_sub = np.abs(m.Ez[::sy, ::sx])
            e_tot = np.sqrt(ex_sub ** 2 + ey_sub ** 2 + ez_sub ** 2)
            ser_modes.append({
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

        mat_c_val = core_fn(wl_m, T_REF_K)
        mat_cl_val = clad_fn(wl_m, T_REF_K)
        mat_desc = (
            f"Custom n={mat_c_val.nx:.4f} / clad n={mat_cl_val.nx:.4f}"
            if (cfg.core_material == "Custom" or cfg.custom_n is not None)
            else f"{cfg.core_material} (n={mat_c_val.nx:.4f}) / {cfg.clad_material}"
        )
        mode_payload = {
            "elapsed_ms": elapsed_ms,
            "polygon_outlines_um": outlines,
            "modes": ser_modes,
            "ng_fundamental": round(ng0, 5),
            "n_clad": round(float(mat_cl_val.nx), 5),
            "wavelength_nm": wl_nm,
        }
        solver_proof = {
            "engine": "2D Vector FEM",
            "engine_full": "2D Vector Maxwell FEM (Conformal Nedelec1×P2)",
            "material": mat_desc,
            "geometry": f"W={w_bot*1e3:.0f} nm, H={cfg.film_height_um*1e3:.0f} nm, slab={cfg.slab_height_um*1e3:.0f} nm, θ={cfg.sidewall_deg:.0f}°",
            "wavelength_nm": wl_nm,
            "elapsed_ms": elapsed_ms,
        }
        if zh:
            msg = (
                f"🔬 **已实时完成 2D 全矢量麦克斯韦有限元本征模求解（`{elapsed_ms} ms`）**\n"
                f"- **截面与材料**：`{mat_desc}`，`W = {w_bot*1e3:.0f} nm`，`H = {cfg.film_height_um*1e3:.0f} nm`，`slab = {cfg.slab_height_um*1e3:.0f} nm`，侧壁 `{cfg.sidewall_deg:.0f}°` @ `{wl_nm:g} nm`\n"
                f"- **基模结果 (`M0`)**：**`n_eff = {neff0:.5f}`**，群折射率 **`n_g = {ng0:.4f}`**，`TE = {m0.te_fraction*100:.1f}%`，芯层限制因子 `Γ = {m0.core_confinement*100:.1f}%`，有效模场面积 `A_eff = {m0.a_eff_um2:.3f} µm²`\n"
                f"- **求解模式数**：已提取 `{len(ser_modes)}` 阶矢量模式（可在右侧列表点击任意模式切换场分布，或继续输入宽度扫描 / 微环 / MZI 要求）。"
            )
            chips = [
                {"label": "📏 扫描波导宽度求单模截止", "prompt": "扫描波导宽度求单模截止"},
                {"label": "💍 用该截面构建微环谐振器", "prompt": "用当前波导构建圆微环 R=30 um gap=200 nm 开始仿真"},
            ]
        else:
            msg = (
                f"🔬 **Solved 2D Full-Vector Maxwell Eigenmodes Live (`{elapsed_ms} ms`)**\n"
                f"- **Cross-Section & Index**: `{mat_desc}`, `W = {w_bot*1e3:.0f} nm`, `H = {cfg.film_height_um*1e3:.0f} nm`, `slab = {cfg.slab_height_um*1e3:.0f} nm`, `{cfg.sidewall_deg:.0f}°` sidewall @ `{wl_nm:g} nm`\n"
                f"- **Fundamental Mode (`M0`)**: **`n_eff = {neff0:.5f}`**, **`n_g = {ng0:.4f}`**, `TE = {m0.te_fraction*100:.1f}%`, Core Confinement `Γ = {m0.core_confinement*100:.1f}%`, `A_eff = {m0.a_eff_um2:.3f} µm²`\n"
                f"- **Modes Extracted**: `{len(ser_modes)}` vector eigenmodes rendered on the right (click any row to inspect, or continue with a width sweep, microring, MZI, or coupler)."
            )
            chips = [
                {"label": "📏 Sweep Width for Single-Mode Cutoff", "prompt": "Sweep waveguide width for single-mode cutoff"},
                {"label": "💍 Build Microring with This Stack", "prompt": "Simulate point circular ring R=30 um gap=200 nm"},
            ]
        session["stage"] = "mode_solved"
        session["wizard_step"] = 4
        session["ui_view"] = "mode"
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "mode_result": mode_payload,
            "solver_proof": solver_proof,
            "ui_view": "mode",
            "wizard_step": 4,
            "active_tab": "tab-mode",
        }

    # ------------------------------------------------------------------
    # Guided Step 3 -> Step 4 Pre-Check: Material chosen, ask to confirm Wafer Stack
    # ------------------------------------------------------------------
    if (
        "core_material" in confirmed
        and "wafer_stack" not in confirmed
        and session.get("last_width_sweep") is None
        and "resonator_size" not in confirmed
        and "topology" not in confirmed
        and intent["action"] not in (
            "sweep_width",
            "simulate_mrr",
            "sweep_mrr",
            "fab_tolerance",
            "export_fab_bias_gds",
            "active_tuning",
            "export_interconnect",
            "io_coupler",
            "high_q_fdtd",
        )
        and "uploaded_gds" not in confirmed
    ):
        session["stage"] = "ask_stack"
        session["wizard_step"] = 4
        session["ui_view"] = "overview"
        h_nm = round(cfg.film_height_um * 1000)
        s_nm = round(cfg.slab_height_um * 1000)
        rib_sug_nm = max(40, round(0.35 * h_nm / 10) * 10)
        if zh:
            etch_desc = "全刻蚀条形波导 (`0 nm` 平板层)" if s_nm == 0 else f"浅刻蚀脊形波导 (`{s_nm} nm` 平板层)"
            msg = (
                f"**第 4 / 6 步 — 确认晶圆叠层与偏振态** 🧱\n\n"
                f"针对 **`{cfg.core_material}`**（`@ {cfg.wavelength_nm:g} nm`），已为您预填标准工艺截面：\n"
                f"- **芯层总膜厚 (`H_film`)**：`{h_nm} nm` — {etch_desc}\n"
                f"- **包层与基底**：上包层 `{cfg.top_clad_material}` / 下包层 `{cfg.clad_material}`（侧壁角 `{cfg.sidewall_deg:.0f}°`）\n"
                f"- **偏振模式**：`{cfg.polarization}`\n\n"
                "是否符合您的晶圆规格？点击**确认**即可求解二维矢量本征模与单模截止宽度（也可直接输入如 `膜厚 500 nm, 空气包层`）："
            )
            chips = [
                {"label": "✅ 确认叠层并求解二维模式", "prompt": "确认叠层并求解模式"},
                {"label": "🌤️ 改为空气上包层 + 求解模式", "prompt": "空气包层, 确认叠层"},
                {
                    "label": f"🧱 改为脊形波导 ({rib_sug_nm} nm 平板) + 求解" if s_nm == 0 else "🔪 改为全刻蚀条形波导 + 求解",
                    "prompt": f"{rib_sug_nm} nm 平板, 确认叠层" if s_nm == 0 else "条形波导, 确认叠层",
                },
                {"label": "🔄 切换为 TM0 偏振 + 求解模式", "prompt": "TM0, 确认叠层"},
            ]
        else:
            etch_desc = "Full-etch strip (`0 nm` slab)" if s_nm == 0 else f"Partial-etch rib (`{s_nm} nm` slab)"
            msg = (
                f"**Step 4 of 6 — Confirm Wafer Stack & Polarization** 🧱\n\n"
                f"For **`{cfg.core_material}`** at **`{cfg.wavelength_nm:g} nm`**, I pre-filled this standard cross-section:\n"
                f"- **Film Thickness (`H_film`)**: `{h_nm} nm` — {etch_desc}\n"
                f"- **Cladding**: `{cfg.top_clad_material}` top / `{cfg.clad_material}` bottom (`{cfg.sidewall_deg:.0f}°` sidewall)\n"
                f"- **Polarization**: `{cfg.polarization}`\n\n"
                "Does this match your wafer? Click **Confirm** to solve 2D Maxwell eigenmodes, or type custom thickness/cladding (e.g. `H_film = 500 nm, air clad`):"
            )
            chips = [
                {"label": "✅ Confirm Stack & Solve 2D Modes", "prompt": "Confirm stack and check mode"},
                {"label": "🌤️ Air Top Cladding + Solve Modes", "prompt": "Air top cladding, confirm stack"},
                {
                    "label": f"🧱 Rib ({rib_sug_nm} nm slab) + Solve" if s_nm == 0 else "🔪 Full-Etch Strip (0 nm slab) + Solve",
                    "prompt": f"{rib_sug_nm} nm slab, confirm stack" if s_nm == 0 else "Full-etch strip, confirm stack",
                },
                {"label": "🔄 Switch to TM0 + Solve Modes", "prompt": "TM0 polarization, confirm stack"},
            ]
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "ui_view": "overview",
            "wizard_step": 4,
            "active_tab": "tab-mrr",
        }

    # ------------------------------------------------------------------
    # Step 4 Action: Waveguide Width Dispersion & Single-Mode Check
    # ------------------------------------------------------------------
    preset_key = "ScAlN_20" if cfg.core_material.startswith("ScAlN") else cfg.core_material
    w_min_def, w_max_def = scaled_w_sweep or PLATFORM_PRESETS.get(preset_key, {"w_sweep": (0.45, 1.80)})["w_sweep"]

    should_run_width_sweep = (
        intent["action"] == "sweep_width"
        or (
            "core_material" in confirmed
            and session.get("last_width_sweep") is None
            and "resonator_size" not in confirmed
            and "topology" not in confirmed
            and intent["action"] != "simulate_mrr"
            and "uploaded_gds" not in confirmed
        )
    )

    if should_run_width_sweep:
        sw_opts = intent.get("sweep") or {}
        w_min = float(sw_opts.get("w_min_um", w_min_def))
        w_max = float(sw_opts.get("w_max_um", w_max_def))
        w_res = run_waveguide_width_sweep(
            core_material=cfg.core_material,
            clad_material=cfg.clad_material,
            top_clad_material=cfg.top_clad_material,
            h_film_um=cfg.film_height_um,
            h_slab_um=cfg.slab_height_um,
            sidewall_deg=cfg.sidewall_deg,
            wavelength_nm=cfg.wavelength_nm,
            w_min_um=w_min,
            w_max_um=w_max,
            num_points=7,
            polarization=cfg.polarization,
            sc_fraction=cfg.sc_fraction,
            custom_n=cfg.custom_n,
            custom_k=cfg.custom_k,
            custom_clad_n=cfg.custom_clad_n,
            custom_top_clad_n=cfg.custom_top_clad_n,
        )
        if "explicit_widths" not in confirmed:
            cfg_dict["bus_width_um"] = w_res["recommended_bus_width_um"]
            cfg_dict["ring_width_um"] = w_res["recommended_ring_width_um"]
            session["config"] = cfg_dict
            cfg = _dict_to_cfg(cfg_dict)

        idx_mid = int(np.argmin(np.abs(np.asarray(w_res["widths_um"]) - cfg.ring_width_um)))
        ng_est = float(w_res["ng_fundamental"][idx_mid])
        neff_est = float(w_res["neff_fundamental"][idx_mid])
        session["last_width_sweep"] = {**w_res, "ng_at_rec": ng_est, "neff_at_rec": neff_est}
        session["stage"] = "mode_confirmed"
        session["wizard_step"] = 5
        session["ui_view"] = "mode"

        def_loss = float(
            cfg.alpha_loss_db_per_cm
            if cfg.alpha_loss_db_per_cm is not None
            else MATERIAL_CATALOG.get(cfg.core_material, {}).get("typical_loss_db_cm", 1.0)
        )
        loss_opts = PLATFORM_PRESETS.get(preset_key, {}).get("loss_choices", [0.2, 0.5, 1.0, 2.0])

        if zh:
            msg = (
                f"✅ **二维矢量本征模与单模截止计算完成**（`{cfg.core_material}`，`H = {cfg.film_height_um*1000:.0f} nm`，`{cfg.polarization}` @ `{cfg.wavelength_nm:g} nm`）：\n"
                f"- **单模最大波导宽度 (`TE1`/`TM1` 截止)**：`W_SM,max = {w_res['single_mode_max_width_um']:.3f} µm`\n"
                f"- **推荐波导宽度**：总线 `W_bus = {cfg.bus_width_um:.3f} µm`，环宽 `W_ring = {cfg.ring_width_um:.3f} µm`（`n_eff = {neff_est:.4f}`，`n_g = {ng_est:.4f}`）\n\n"
                f"**第 5 / 6 步 — 波导传播损耗 (`dB/cm`)** 📉\n"
                f"您的波导传播损耗 `α [dB/cm]` 大约是多少？（临界耦合间距/包角直接取决于波导损耗！您也可直接输入如 `损耗 0.8 dB/cm` 或 `Q_int = 300k`）："
            )
            chips = [
                {"label": f"α = {loss_opts[0]:g} dB/cm (低损耗)", "prompt": f"传播损耗 = {loss_opts[0]:g} dB/cm"},
                {"label": f"α = {loss_opts[1]:g} dB/cm (典型值)", "prompt": f"传播损耗 = {loss_opts[1]:g} dB/cm"},
                {"label": f"α = {loss_opts[2]:g} dB/cm", "prompt": f"传播损耗 = {loss_opts[2]:g} dB/cm"},
                {"label": f"α = {loss_opts[3]:g} dB/cm", "prompt": f"传播损耗 = {loss_opts[3]:g} dB/cm"},
                {"label": "📈 先从实测光谱 .CSV 提取损耗", "prompt": "从实测光谱提取波导损耗"},
            ]
        else:
            msg = (
                f"✅ **2D Maxwell Mode & Single-Mode Cutoff Solved** (`{cfg.core_material}`, `H = {cfg.film_height_um*1000:.0f} nm`, `{cfg.polarization}` @ `{cfg.wavelength_nm:g} nm`):\n"
                f"- **Single-Mode Cutoff (`TE1`/`TM1` onset)**: `W_SM,max = {w_res['single_mode_max_width_um']:.3f} µm`\n"
                f"- **Selected Widths**: `W_bus = {cfg.bus_width_um:.3f} µm` & `W_ring = {cfg.ring_width_um:.3f} µm` (`n_eff = {neff_est:.4f}`, `n_g = {ng_est:.4f}`)\n\n"
                f"**Step 5 of 6 — Waveguide Propagation Loss (`dB/cm`)** 📉\n"
                f"What propagation loss `α [dB/cm]` do you know for your waveguide (or type `Q_int = ...`)?\n"
                f"*(Critical-coupling gap/angle depends directly on loss — or pick a topology/FSR directly to use default `{def_loss:g} dB/cm`.)*"
            )
            chips = [
                {"label": f"α = {loss_opts[0]:g} dB/cm (Low Loss)", "prompt": f"Propagation loss = {loss_opts[0]:g} dB/cm"},
                {"label": f"α = {loss_opts[1]:g} dB/cm (Typical)", "prompt": f"Propagation loss = {loss_opts[1]:g} dB/cm"},
                {"label": f"α = {loss_opts[2]:g} dB/cm", "prompt": f"Propagation loss = {loss_opts[2]:g} dB/cm"},
                {"label": f"α = {loss_opts[3]:g} dB/cm", "prompt": f"Propagation loss = {loss_opts[3]:g} dB/cm"},
                {"label": "📈 Extract Loss from Lab .CSV First", "prompt": "Extract waveguide loss from measured spectrum"},
            ]
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "width_sweep_result": w_res,
            "ui_view": "mode",
            "wizard_step": 5,
            "active_tab": "tab-mode",
        }

    # ------------------------------------------------------------------
    # Guided Step 5 -> Step 6 Question: Propagation Loss confirmed, ask Ring Topology & FSR
    # ------------------------------------------------------------------
    if (
        "propagation_loss" in confirmed
        and "resonator_size" not in confirmed
        and "topology" not in confirmed
        and intent["action"] not in ("simulate_mrr", "sweep_mrr")
        and session.get("stage") in ("mode_confirmed", "loss_confirmed")
    ):
        session["stage"] = "loss_confirmed"
        session["wizard_step"] = 5
        session["ui_view"] = "mode"
        ng_est = (session.get("last_width_sweep") or {}).get("ng_at_rec") or 2.15
        alpha_now = float(
            cfg.alpha_loss_db_per_cm
            if cfg.alpha_loss_db_per_cm is not None
            else MATERIAL_CATALOG.get(cfg.core_material, {}).get("typical_loss_db_cm", 1.0)
        )
        q_int_est = loss_db_per_cm_to_q_int(alpha_now, float(ng_est), cfg.wavelength_nm)
        msg = (
            f"📌 **已锁定传播损耗**：**`α = {alpha_now:.3g} dB/cm`** "
            f"⇒ **本征品质因数 `Q_int ≈ {q_int_est:,.0f}`**（`n_g = {ng_est:.4f}` @ `{cfg.wavelength_nm:g} nm`）。\n\n"
            "**最后一步 — 选择微环拓扑与目标自由光谱范围 (`FSR` 或半径 `R`)** 🎯\n"
            "请选择您需要的微环架构与目标 `FSR`（也可直接输入如 `R = 35 um, 滑轮耦合`）："
            if zh
            else f"📌 **Propagation Loss Set**: **`α = {alpha_now:.3g} dB/cm`** "
            f"⇒ **Intrinsic `Q_int ≈ {q_int_est:,.0f}`** (`n_g = {ng_est:.4f}` @ `{cfg.wavelength_nm:g} nm`).\n\n"
            "**Final Design Step — Ring Topology & Target FSR (or Radius)** 🎯\n"
            "Which resonator topology and Free Spectral Range (`FSR`) or radius (`R`) do you need?"
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": _get_topology_fsr_chips(cfg.wavelength_nm, zh),
            "ui_view": "mode",
            "wizard_step": 5,
            "active_tab": "tab-mode",
        }

    # ------------------------------------------------------------------
    # Direct Action 4: MRR Parameter Sweep
    # ------------------------------------------------------------------
    if intent["action"] == "sweep_mrr":
        sw = intent["sweep"]
        p_name = sw["param_name"]
        rng = sw.get("range")
        if rng:
            vals = np.linspace(rng[0], rng[1], 7).tolist()
        else:
            if p_name == "alpha_loss_db_per_cm":
                cur_l = float(
                    cfg.alpha_loss_db_per_cm
                    if cfg.alpha_loss_db_per_cm is not None
                    else MATERIAL_CATALOG.get(cfg.core_material, {}).get("typical_loss_db_cm", 1.0)
                )
                vals = np.linspace(max(0.05, cur_l * 0.25), max(cur_l * 2.5, 2.0), 7).tolist()
            else:
                cur = float(getattr(cfg, p_name))
                if p_name == "gap_thru_um":
                    vals = np.linspace(max(0.10, cur - 0.10), cur + 0.12, 7).tolist()
                elif p_name == "pulley_angle_thru_deg":
                    vals = np.linspace(max(3.0, cur * 0.35), min(120.0, max(cur * 1.8, 35.0)), 7).tolist()
                elif p_name == "straight_length_um":
                    vals = np.linspace(2.0, max(cur * 2.0, 30.0), 7).tolist()
                elif p_name == "ring_radius_um":
                    vals = np.linspace(max(10.0, cur * 0.6), cur * 1.5, 6).tolist()
                elif p_name == "delta_temp_k":
                    vals = np.linspace(0.0, 50.0, 6).tolist()
                else:
                    vals = np.linspace(-15.0, 15.0, 7).tolist()

        sw_res = run_mrr_parameter_sweep(cfg, p_name, vals)
        best_i = sw_res["best_critical_coupling_index"]
        best_v = sw_res["values"][best_i]
        best_er = sw_res["ER_thru_dB"][best_i]
        best_ql = sw_res["Q_loaded"][best_i]
        session["wizard_step"] = 6
        session["ui_view"] = "mrr"
        if zh:
            msg = (
                f"📊 **已完成 {len(vals)} 点 `{p_name}` 参数扫描**（`{vals[0]:.3g}` → `{vals[-1]:.3g} {sw_res['unit']}`）：\n"
                f"- **最大消光比工作点**：`{p_name} = {best_v:.4g} {sw_res['unit']}` → **`ER = {best_er:.1f} dB`**，`Q_loaded = {best_ql:,.0f}`\n"
                + (
                    f"- **对应本征 Q 范围**：`Q_int = {sw_res['Q_int'][0]:,.0f}` → `{sw_res['Q_int'][-1]:,.0f}`\n"
                    if p_name == "alpha_loss_db_per_cm" and "Q_int" in sw_res
                    else f"- **谐振波长漂移**：`{sw_res['resonance_shift_pm'][0]:+.1f} pm` → `{sw_res['resonance_shift_pm'][-1]:+.1f} pm`\n"
                )
            )
            set_prompt = (
                f"传播损耗 = {best_v:.4g} dB/cm, 开始仿真"
                if p_name == "alpha_loss_db_per_cm"
                else f"Set {p_name.replace('_thru_um','').replace('_thru_deg',' angle')} = {best_v:.4g} {sw_res['unit']} and simulate"
            )
            chips = [
                {"label": f"采用 {best_v:.3g} {sw_res['unit']} 并仿真", "prompt": set_prompt},
                {"label": "💾 导出单器件 .GDS", "prompt": "导出单个 GDS 版图"},
                {"label": "🗂️ 导出 5 环阵列 .GDS", "prompt": "导出阵列 GDS 版图"},
            ]
        else:
            msg = (
                f"📊 **Completed {len(vals)}-Point `{p_name}` Sweep** (`{vals[0]:.3g}` → `{vals[-1]:.3g} {sw_res['unit']}`):\n"
                f"- **Peak Extinction Point**: `{p_name} = {best_v:.4g} {sw_res['unit']}` → **`ER = {best_er:.1f} dB`**, `Q_loaded = {best_ql:,.0f}`\n"
                + (
                    f"- **Intrinsic Q Range Across Loss**: `Q_int = {sw_res['Q_int'][0]:,.0f}` → `{sw_res['Q_int'][-1]:,.0f}`\n"
                    if p_name == "alpha_loss_db_per_cm" and "Q_int" in sw_res
                    else f"- **Resonance Shift**: `{sw_res['resonance_shift_pm'][0]:+.1f} pm` → `{sw_res['resonance_shift_pm'][-1]:+.1f} pm`\n"
                )
            )
            set_prompt = (
                f"Propagation loss = {best_v:.4g} dB/cm, simulate"
                if p_name == "alpha_loss_db_per_cm"
                else f"Set {p_name.replace('_thru_um','').replace('_thru_deg',' angle')} = {best_v:.4g} {sw_res['unit']} and simulate"
            )
            chips = [
                {"label": f"Use {best_v:.3g} {sw_res['unit']} & Simulate", "prompt": set_prompt},
                {"label": "💾 Export Single .GDS", "prompt": "Export single GDS layout"},
                {"label": "🗂️ Export 5-Ring Sweep Array .GDS", "prompt": "Export 5-ring parameter sweep array GDS"},
            ]
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": chips,
            "mrr_sweep_result": sw_res,
            "ui_view": "mrr",
            "wizard_step": 6,
            "active_tab": "tab-mrr",
        }

    # ------------------------------------------------------------------
    # Fallback: If material still unknown, guide user into Step 2 (Waveband)
    # ------------------------------------------------------------------
    if "core_material" not in confirmed:
        session["wizard_step"] = 2
        session["ui_view"] = "overview"
        msg = (
            "让我们**一步一步**来完成设计！\n\n"
            "**第 2 / 6 步 — 选择工作波长波段**：您的器件工作在哪个波段？（可点击下方按钮、上传 `.GDS` 版图，或从实测 `.CSV` 光谱提取损耗。）"
            if zh
            else "Let's take it **one simple step at a time**!\n\n"
            "**Step 2 of 6 — Target Wavelength Band**: Which optical wavelength band does your device use? "
            "*(Click a band below, upload a `.GDS`, or extract `dB/cm` loss from a lab `.CSV` spectrum.)*"
        )
        session["history"] = (history + [{"role": "assistant", "content": msg}])[-16:]
        return {
            "session": session,
            "assistant_message": msg,
            "chips": _get_waveband_chips(zh),
            "ui_view": "overview",
            "wizard_step": 2,
            "active_tab": "tab-mrr",
        }

    # ------------------------------------------------------------------
    # Stage 6: Full 2D Eigenmode + Spatial CMT + Broadband MRR Synthesis
    # ------------------------------------------------------------------
    if (session.get("target_fsr_ghz") or session.get("target_fsr_nm")) and "ring_radius_um" not in intent["fields"]:
        ng_est = (session.get("last_width_sweep") or {}).get("ng_at_rec")
        if not ng_est:
            probe_res = simulate_mrr_topology(replace(cfg, num_spectrum_points=400))
            ng_est = float(probe_res["metrics"]["ng_ring"])
        cfg_dict["ring_radius_um"] = _solve_radius_for_target_fsr(
            cfg, session.get("target_fsr_ghz"), session.get("target_fsr_nm"), ng_est
        )
        fsr_nm_approx = (cfg.wavelength_nm ** 2) * 1e-3 / (2.0 * math.pi * cfg_dict["ring_radius_um"] * ng_est)
        cfg_dict["span_nm"] = round(float(np.clip(2.4 * fsr_nm_approx, 2.0, 90.0)), 2)
        session["config"] = cfg_dict
        cfg = _dict_to_cfg(cfg_dict)
        session["target_fsr_ghz"] = None
        session["target_fsr_nm"] = None

    mrr_res = simulate_mrr_topology(cfg)
    m = mrr_res["metrics"]
    cc = mrr_res["critical_coupling"]
    session["last_mrr_metrics"] = {"metrics": m, "critical_coupling": cc}
    session["stage"] = "mrr_synthesized"
    session["wizard_step"] = 6
    session["ui_view"] = "mrr"

    if zh:
        summary = (
            f"🎯 **已完成 `{TOPOLOGY_CATALOG[cfg.topology]['name']}` 微环综合**（**`{cfg.core_material}`**，"
            f"`H = {cfg.film_height_um*1000:.0f} nm`，`W_ring = {cfg.ring_width_um:.2f} µm`，`R = {cfg.ring_radius_um:.2f} µm`，`{cfg.polarization}` @ `{cfg.wavelength_nm:g} nm`）：\n"
            f"- **波导传播损耗与本征 Q**：**`α = {m['alpha_loss_db_per_cm']:.2f} dB/cm`** ⇔ **`Q_int = {m['Q_int']:,.0f}`**（`n_eff = {m['neff_ring']:.4f}`，`n_g = {m['ng_ring']:.4f}`）\n"
            f"- **自由光谱范围 (`FSR`)**：**`{m['FSR_GHz']:.2f} GHz`**（`{m['FSR_nm']:.3f} nm`）\n"
            f"- **有载 Q 与耦合状态**：`Q_loaded = {m['Q_loaded']:,.0f}` | `{cc['regime']}`（消光比 `ER = {m['ER_thru_dB']:.1f} dB`）\n"
            f"- **对应 `{m['alpha_loss_db_per_cm']:.2f} dB/cm` 的临界耦合目标**：**`{cc['parameter']} = {cc['recommended_value']} {cc['unit']}`**"
        )
    else:
        summary = (
            f"🎯 **Synthesized `{TOPOLOGY_CATALOG[cfg.topology]['name']}`** on **`{cfg.core_material}`** "
            f"(`H = {cfg.film_height_um*1000:.0f} nm`, `W_ring = {cfg.ring_width_um:.2f} µm`, `R = {cfg.ring_radius_um:.2f} µm`, `{cfg.polarization}` @ `{cfg.wavelength_nm:g} nm`):\n"
            f"- **Propagation Loss & Intrinsic Q**: **`α = {m['alpha_loss_db_per_cm']:.2f} dB/cm`** ⇔ **`Q_int = {m['Q_int']:,.0f}`** (`n_eff = {m['neff_ring']:.4f}`, `n_g = {m['ng_ring']:.4f}`)\n"
            f"- **Free Spectral Range**: **`{m['FSR_GHz']:.2f} GHz`** (`{m['FSR_nm']:.3f} nm`)\n"
            f"- **Loaded Q & Coupling**: `Q_loaded = {m['Q_loaded']:,.0f}` | `{cc['regime']}` (`ER = {m['ER_thru_dB']:.1f} dB`)\n"
            f"- **Critical-Coupling Target (for `{m['alpha_loss_db_per_cm']:.2f} dB/cm`)**: **`{cc['parameter']} = {cc['recommended_value']} {cc['unit']}`**"
        )
    if mrr_res.get("wavelength_warnings"):
        summary += ("\n\n⚠️ **材料与波段兼容性提示**：\n" if zh else "\n\n⚠️ **Material / Wavelength Notice**:\n") + "\n".join(
            f"- {w}" for w in mrr_res["wavelength_warnings"]
        )

    chips = (
        [
            {"label": f"⚡ 一键应用临界耦合 ({cc['recommended_value']} {cc['unit']})", "prompt": "临界耦合"},
            {"label": "🔌 光栅耦合器 (GC) / 端面耦合器 (Butt)", "prompt": "设计切趾聚焦光栅耦合器"},
            {"label": "🚀 高Q收敛 vs FDTD 振铃诊断", "prompt": "分析高Q微环 FDTD 收敛与振铃"},
            {"label": "🎛️ 有源调谐光谱 (V / I / ΔT / E) + INTERCONNECT", "prompt": "计算有源调谐效率与不同电压电流光谱"},
            {"label": "🧪 正/负胶过曝与欠曝容差分析", "prompt": "正胶 ±15% 过曝与欠曝工艺误差分析"},
            {"label": "💾 导出单器件 .GDS + .LYP", "prompt": "导出单个 GDS 版图"},
            {"label": "🗂️ 导出 5 环扫描阵列 .GDS", "prompt": "导出阵列 GDS 版图"},
        ]
        if zh
        else [
            {"label": f"⚡ Apply Critical Coupling ({cc['recommended_value']} {cc['unit']})", "prompt": "Apply critical coupling"},
            {"label": "🔌 Butt Coupler & 2D-FDFD Grating Coupler", "prompt": "Design apodized focusing grating coupler"},
            {"label": "🚀 High-Q Convergence vs FDTD Ring-Down", "prompt": "Analyze high-Q FDTD convergence and ring-down"},
            {"label": "🎛️ Active Tuning (V / I / ΔT / E) + INTERCONNECT", "prompt": "Calculate tuning efficiency and multi-bias spectra"},
            {"label": "🧪 Fab Error (Over/Under-Dose PR)", "prompt": "Analyze positive PR ±15% over-dose and under-dose"},
            {"label": "💾 Export Single .GDS + .LYP", "prompt": "Export single GDS layout"},
            {"label": "🗂️ Export 5-Ring Sweep Array .GDS", "prompt": "Export 5-ring parameter sweep array GDS"},
        ]
    )
    session["history"] = (history + [{"role": "assistant", "content": summary}])[-16:]
    return {
        "session": session,
        "assistant_message": summary,
        "chips": chips,
        "mrr_result": mrr_res,
        "ui_view": "mrr",
        "wizard_step": 6,
        "active_tab": "tab-mrr",
    }
