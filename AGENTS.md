# AGENTS.md: Token-Minimal Local-Compute Protocol for AI Agents

When helping users design, sweep, fit, or lay out Photonic IC microring resonators, chip I/O couplers (Butt/Edge & Grating Couplers), or High-Q cavities in this repository, **strictly minimize LLM token usage** and **offload 100% of numerical work to local CPU / Apple Silicon AMX / NVIDIA CUDA compute**.

## Golden Token-Saving Rules
1. **Do NOT read `src/microring/*.py` source files** unless the user explicitly asks to modify solver internals.
2. **Do NOT print or inspect raw spectrum/polygon arrays** in stdout. All `microring agent` commands automatically save full `.csv` / `.gds` / `.lyp` artifacts under `outputs/agent_runs/` and return **<150 tokens of single-line scalar JSON** (plus persistent local SSD eigenmode caching in `outputs/.mode_cache/`).
3. Prefer MCP tools (`microring_*` if configured via `.mcp.json`) or the single-command `microring agent` CLI below (`uv run microring agent ...` or `PYTHONPATH=src python -m microring.cli agent ...`).

## One-Command Local-Compute CLI (`<150 tokens` stdout)

| Task | Command |
| :--- | :--- |
| **Probe GPU/AMX/CPU & valid keys** | `uv run microring agent status` |
| **2D FEM single-mode width cutoff** | `uv run microring agent width-cutoff --mat Si3N4 --h 0.40 --wl 1550 --pol TE0 --wmin 0.6 --wmax 2.0` |
| **Synthesize MRR + Critical Couple + GDS** | `uv run microring agent design --top pulley_ap --mat 4H-SiC --h 0.60 --w-ring 1.10 --w-bus 0.82 --fsr 150 --gap 0.24 --cc --gds` |
| **Multi-point parameter sweep (+ MPW GDS)** | `uv run microring agent sweep --top pulley_ap --mat 4H-SiC --param pulley_angle_thru_deg --min 6 --max 24 --n 7 --array-gds` |
| **Extract geometry from `.gds` / `.oas`** | `uv run microring agent inspect-gds path/to/layout.gds` |
| **Fit lab spectrum CSV (`Q_int`, doublet)** | `uv run microring agent fit path/to/trace.csv --model auto --regime under` |
| **Positive/Negative PR dose, SS/FF/SF/FS corners & OPC GDS** | `uv run microring agent fab-tolerance --mat Si --pdk gsip_soi220 --corners` |
| **2D-FEM TO/EO/Si-PN tuning & INTERCONNECT** | `uv run microring agent active-tuning --mat Si --h 0.22 --slab 0.09 --w-ring 0.48 --w-bus 0.44 --r 20 --mech si_pn_depletion --biases "0,-2,-5" --interconnect` |
| **Butt/Edge or 2D-FDFD Grating Coupler** | `uv run microring agent io-coupler --type grating_coupler --mat Si --h 0.22 --etch 0.07 --angle 10 --loopback --interconnect` |
| **High-Q convergence & 0.8 ps FDTD cutout** | `uv run microring agent high-q --mat Si3N4 --top pulley_ap --r 100 --loss 0.08 --gap 0.42 --cutout` |
| **2D-FEM/EME MZI (`DC`/`MMI`/`Y`) & Modulator** | `uv run microring agent mzi --mat Si --h 0.22 --slab 0.09 --splitter mmi_2x2 --l1 1500 --dl 60 --mech si_pn_depletion --gds --interconnect` |
| **EOM RF Electrode / Si PN TCAD / Thermal FEM** | `uv run microring agent eom --mode rf_electrode --topology t_rail_cpw --mat LN_Xcut --substrate quartz --t-metal 1.5 --t-period 25 --l 4500 --fmax 360 --gds --bundle` |
| **Foundry PDK DRC (`.lyrdb`) + 3D LVS + Cutline 2D-FEM** | `uv run microring agent pdk-drc --mode build_pn_heater_ring --pdk gsip_soi220 --r 12 --gap 0.20 --cutline` |
| **PRISM Physics-Closure Audit & Closed-Loop 2D-FEM Optimizer** | `uv run microring agent prism-optimize --mode optimize --problem pn_ring_modulator --iters 8` |
| **Multi-Ch WDM Ring Link, NRZ/PAM4 Eye & PI Heater Relocking** | `uv run microring agent wdm-link --scenario heater_relocked --n-ch 4 --rate 25 --format nrz` |
| **Nonlinear Photonics (2D-FEM D_int, LLE Microcomb, FWM-BS, SHG, Bistability)** | `uv run microring agent nonlinear --analysis lle --mat Si3N4 --h 0.80 --w-ring 1.60 --r 23 --p-mw 80 --raman` |
| **Advanced MRR (CROW/SCISSOR, Euler, Bio/Athermal, TD-CMT, MZI-MRR, Molecule/EP, SFWM, Laser)** | `uv run microring agent advanced --analysis crow --order-n 4 --bw-ghz 40` |
| **SWG Biosensor Ring & Photonic Crystal Ring (PhCR) Mode Splitting** | `uv run microring agent swg-phc --analysis phcr --mat Si3N4 --h 0.50 --w-ring 1.20 --amp-nm 40` |
| **Piezo SAW/Lamb Acousto-Optic MRR & 2D Solid-Mechanics Forward/Backward SBS** | `uv run microring agent saw-sbs --analysis saw --mat AlN --idt-um 2.0` |
| **Nanoantenna / Metasurface TCMT (MIM, Fano/qBIC, SEIRA, EP)** | `uv run microring agent nanoantenna --regime seira_molecular --analyte PMMA` |
| **27-Material 2D vdW Library on MRR (Graphene/BLG, TMDs, Bulk vdW, a-MoO3/h10BN, MXenes, WTe2/Bi2Se3, NbOCl2/FE)** | `uv run microring agent twod-material --mat-2d alpha_MoO3 --wl 10800 --angle 0` *(or `--list`)* |
| **Ge-on-Si Waveguide Photodetector (PIN/MUTC) & O-E-O Photonic Neuron** | `uv run microring agent photodetector --analysis waveguide_pd --arch vertical_pin --len 15 --gds` |
| **Polarization Splitter-Rotator (PSR), PBS & Mode-Division Multiplexer (MDM)** | `uv run microring agent polarization-mdm --analysis mdm_te1 --gap 0.20 --gds` |
| **Non-Volatile PCM (Sb2Se3/GSST/GST/VO2) MRR & Transient SET/RESET Pulse FEM** | `uv run microring agent pcm-photonics --analysis pcm_mrr --pcm Sb2Se3 --gds` |
| **PNN Matrix Engine (N×M MRR Weight Bank & Exact Clements/Reck MZI Mesh)** | `uv run microring agent photonic-computing --analysis clements --n 6 --gds` |
| **Waveguide Bragg Grating (WBG) & Rowland-Circle AWG WDM Demux** | `uv run microring agent wbg-awg --analysis awg --ch 8 --gds` |
| **Native License-Free PIC S-Matrix Circuit Netlist Simulator (+ .sNp)** | `uv run microring agent pic-netlist --preset ramzi_linearized --snp` |
| **2D-FDFD Exact Maxwell Adjoint-Gradient Inverse Shape Optimizer (+ GDS)** | `uv run microring agent inverse-adjoint --len 2.4 --iters 30 --gds` |
| **MRR Exceptional Points (Chiral EP2, Fab-Immune ES, EP3/EP4, Anti-PT, Encircling, Petermann K_P)** | `uv run microring agent mrr-ep --regime pt_ep_n --n 3 --fem-gap --gds` |
| **1D/2D Optical Phased Array & LiDAR (OPA + Minimax-SLSR + GDS)** | `uv run microring agent opa-lidar --n 16 --steer 15 --layout aperiodic --gds` |
| **On-Chip 2D Slab Rowland FPR & Trainable Diffractive PDDNN (Live ASM Backprop)** | `uv run microring agent slab-diffractive --mode diffractive_pddnn --task beam_router --gds` |
| **GeSi FKE / InP QCSE EAM & Traveling-Wave SOA / Er-EDWA Amplifier** | `uv run microring agent eam-soa --analysis eam --eam-type gesi_fke --gds` |
| **Single-Pass GNLSE Supercontinuum & PPLN QPM (SHG/SFG/DFG + Poled GDS)** | `uv run microring agent gnlse-ppln --analysis ppln --process shg --gds` |
| **2D TE-FDFD MMI Waveguide Crossing, Milton-Burns Taper & PIC Auto-Router** | `uv run microring agent routing-crossings --analysis crossing --gds` |
| **Ce:YIG / Spatiotemporal Optical Isolator & Photonic MEMS Pull-In Switch** | `uv run microring agent isolator-mems --analysis isolator --iso-type magneto_optic_ceyig --gds` |
| **EOM RF Packaging ABCD (Pad/Taper/Wirebond/Flip-Chip) + 100G–400G Eye/BER/TDECQ/FFE** | `uv run microring agent eom-rf-eye --launch flip_chip_bump --fmt PAM4 --baud 112 --ffe 5 --s2p` |
| **Vernier Tunable Laser, Self-Injection-Locked (SIL) Laser + TRN & RFOG Optical Gyroscope** | `uv run microring agent vernier-sil-gyro --analysis rfog --gds` |
| **MRR Microwave Photonics (TTD/OBFN, RF Notch, OEO Phase Noise, Optical Diff/Integrator)** | `uv run microring agent mrr-mwp --mode ttd_obfn --gds` |
| **Resonant EO Comb (1R/2R), SFD, Kerr SSB Magnet-Free Isolator & chi(3)/chi(2) MRR OPO** | `uv run microring agent eocomb-opo-ssb --analysis kerr_ssb_isolator --gds` |
| **Angular-Grating OAM Vortex MRR, Cavity Optomechanics/Transducer & Topological SSH/Hafezi** | `uv run microring agent oam-optomech-topo --analysis oam_vortex_mrr --gds` |
| **Silicon MRR Photonic Reservoir (XOR/NARMA-10), N×N Switch, Nanoparticle Sizing & Dual-Comb** | `uv run microring agent reservoir-switch-sensing --analysis photonic_reservoir` |
| **Lab-to-Sim Data Inversion (VNA `.s2p` De-Embed, Shark-Fin `R_th`, Transient BIC, OSA Overlay)** | `uv run microring agent lab-inversion --mode vna_s2p_deembed` |
| **Universal Arbitrary-Layout / `.GDS` 2D Full-Wave TE/TM Maxwell FDFD (+ 2D Field Map)** | `uv run microring agent generic-fdfd --structure mmi_1x2 --pol TE --gds` |
| **Chip-Level MPW Die Floorplan (`127/250 µm` FA + CMP Fill) & Geometric Optical LVS** | `uv run microring agent mpw-floorplan --mode mpw_floorplan --gds` |
| **Cryogenic `4 K/10 mK` Tuning, 2D-FEM Waveguide `SNSPD`, Heterogeneous `III-V` Taper & Quantum Loss/Jitter** | `uv run microring agent cryo-snspd-iiiv --analysis waveguide_snspd --gds` |
| **Active Linearized `RAMZI` (`SFDR3`/`IMD3`/Floquet `S21_EO`), Multi-Ring Box IIR Filter & Large-Signal `PAM4` Link** | `uv run microring agent ramzi-suite --analysis ramzi_linearized_modulator --arch dual_ring_push_pull --gds` |
| **Arbitrary Multi-MRR (`CROW`/`SCISSOR`/`2D Grid`/`Nested`/`Taiji`), `CRIT/EIT`, `3/4R` Vernier/WDM Bank & Disorder Alignment** | `uv run microring agent multi-mrr --analysis coupled_mrr_network --topo grid_2d --gds` |
| **Multiphysics Si-PN/TFLN `RAMZI` EOM, Photonic Molecule `CS-SSB`, `CROW` Slow-Light EOM, `SFDR5` & Coherent `I/Q` `QAM` RAMZI** | `uv run microring agent ramzi-eom --analysis multiphysics_ramzi_eom --platform si_pn_depletion --gds` |
| **Coupled 2-Field `SSFM` `LLE` Microcomb, `CROW` Slow-Light `SHG`/`FWM`, Dichroic `MZI` Cavity, `AMX` Phase Matching & Kerr Diode** | `uv run microring agent coupled-nonlinear --analysis coupled_dual_ring_lle --regime high_eff_pump_recycled --gds` |
| **Multi-Mechanism Frequency Combs ($\chi^{(2)}$ Pockels $f+2f$, `EO+Kerr`/Pulse, `PhCR` Platicon, Turnkey `SIL`, Raman/`SBS`, `Haus` AM/FM MLL)** | `uv run microring agent multi-comb --mode chi2_quadratic_comb --submode pockels_soliton_dual_band --mat LN_Xcut --gds` |
| **Octave `f-2f` + Broadband Pulley Coupler / `OFD` Phase Noise & 9-Platform Multi-Material Comb Benchmark (`3PA`/`PIN`/`PR`)** | `uv run microring agent comb-engineering --mode octave_f2f_pulley_comb --mat Si3N4 --gds` |
| **SWG Nanophotonics Suite (Broadband `SWG` DC/MMI/PBS, `SWG` Edge & Single-Etch Grating I/O, Anti-Bend-Loss Trapezoidal `SWG-MRR`)** | `uv run microring agent swg-suite --mode swg_trapezoidal_bend_mrr --gds` |
| **Photonic Crystal Suite (`1D` Nanobeam Cavity, `2D` PWE Bandgap / `W1` Slow-Light / `L3` Akahane, Valley-Hall Topological Z-Bend)** | `uv run microring agent phc-suite --mode phc_valley_hall_topological --gds` |
| **Vertical/Horizontal `SOH` Slot & `Au` Hybrid Plasmonic FEM, Strict 1D `RCWA` + Hyperbolic Metalens `ASM`, Sagnac Loop Mirror** | `uv run microring agent slot-rcwa --mode slot_plasmonic_fem --geom vertical_slot_soh --gds` |
| **Coherent `DP-QPSK`/`16/64-QAM` `4×4` MMI + BPS DSP, Time-Domain FFT PIC Netlist (`.s2p`) & `DML` Rate-Equation Laser Dynamics** | `uv run microring agent coherent-td-dml --mode coherent_dp_qam_link --fmt dp_16qam` |
| **Foundry Script Codegen (Turnkey `gdsfactory` Python & Ansys Lumerical `.lsf` Export)** | `uv run microring agent export-scripts --device microring --mat Si --r 12 --gap 0.20` |
| **8-Topology On-Chip Photonic `NAF` (B1–B4 Energy) & Multi-Level `PCM` `JMAK`/Drift/Amortization** | `uv run microring agent naf-pcm --mode naf --topo T2_receiverless_pd_mrm --gds` |
| **Bilayer `ScAlN/Si`/`TFLN` `EO+TO` MRR (Dielectric Screening & FE Margin) & Suspended Piezo `AOM-MZM`** | `uv run microring agent bilayer-aom --mode bilayer_mrr --eo-mat ScAlN_20 --pol TM0 --gds` |
| **Exact 2D-Periodic Vector `2D-RCWA` (`q-BIC`/SEIRA/Chiral), Mid-IR Thermal, `s-SNOM` & `6G THz RIM`** | `uv run microring agent meta2d-midir-thz --mode 2d_rcwa --struct si_pillar_array --gds` |
| **Photonic Coherent Ising (`CIM`), Bayesian `PBNN`, Hardware-Aware `PAT` & 3D Hankel Thermal Green Kernel** | `uv run microring agent ising-pbnn-thermal --mode cim` |
| **Selective Pump-Overcoupled Quantum `FWM-BS`, Boson Sampling/`CNOT`/`QFP`/`BHD` & Chirped `PPLN`/`EFISH`/DC Drift** | `uv run microring agent quantum-nl-adv --mode fwm_bs_overcoupling --mat 4H-SiC` |
| **General Bidirectional `EME`, Complex Cylindrical `SC-PML` Bend/Thin-BOX Leakage & Foundry 5-Corner MC Yield** | `uv run microring agent eme-pml-yield --mode general_eme --preset spot_size_converter --gds` |
| **True 2D Time-Domain Yee `FDTD` + Staggered `CPML` (Broadband DFT, Ring-Down `Q`, `1×2` MMI, Kerr `SPM`)** | `uv run microring agent fdtd-2d --structure bragg_cavity_ringdown --gds` |
| **True `3D-BPM` Padé(1,1) Unitary (`Si→Si3N4` Interlayer Escalator, `3D` DC, Spot Taper & 7-Core Lattice)** | `uv run microring agent bpm-3d --mode interlayer_escalator --gds` |
| **On-Chip `EO-Metaline` (`PhC-GT` / Kerker `Huygens` / Zero-Chirp Twin-GT) & Complex-Weight Slab `EO-DPNN`** | `uv run microring agent eo-metaline --mode onchip_eo_metaline --arch balanced_mmi_twin_gt --gds` |
| **`2D-GC` Polarization Splitter, 6-DOF `FAU` & Ball/GRIN Micro-Lens `ABCD` Packaging, & Bessel `LP_lm` Fiber** | `uv run microring agent fiber-2dgc --mode twod_grating_coupler --gds` |
| **Exact TMM `QWS-DFB`/`DBR`/`FP` Laser (`SMSR`), McIntyre `Ge/Si` & `InGaAs` `APD`, & Mid-IR `QCL` Gas Link** | `uv run microring agent laser-apd-midir --mode dfb_dbr_laser --cavity qws_dfb --gds` |
| **Live 2D Vector Plane-Strain Thermo-Mechanical Stress-Optic FEM (`ElementTriP2` Wafer Stress & Birefringence)** | `uv run microring agent stress-optic-fem --mat Si3N4 --dt -800 --s0 800` |
| **Coherent `FMCW` Photonic LiDAR, `1.6T–6.4T` `CPO`/`LPO` Co-Design & 3-Corner Fabrication-Robust Adjoint Inverse** | `uv run microring agent fmcw-cpo-inv --mode cpo_codesign` |
| **Turnkey EDA Compact Model Compiler (`Verilog-A`, `SPICE`, `gdsfactory`, `Lumerical`, `COMSOL`, `Meep`, `Tidy3D`)** | `uv run microring agent eda-compile --name mrr_modulator_cband --export` |

## Valid Keys Quick Reference
- **7 Topologies (`--top`)**: `point_circular_ap`, `point_circular_ad`, `racetrack_ap`, `racetrack_ad`, `pulley_ap`, `pulley_ad`, `vernier_crow_ad`
- **56 Multi-Waveband Bulk Materials (`--mat`, `--clad`, `--top-clad` from `400 nm` Visible to `18 um` Mid-IR/LWIR)**:
  - *Visible / VNIR (`400–950 nm`)*: `TiO2`, `Ta2O5`, `GaN`, `Diamond`, `Al2O3`, `AlN`, `Si3N4`, `4H-SiC`, `LN_Zcut`, `LN_Xcut`, `LT_Zcut`, `LT_Xcut`, `Hydex`, `SiO2_PLC`
  - *O-Band (`1310 nm`), C-Band (`1550 nm`) & SWIR (`2000 nm`)*: `Si`, `a-Si`, `Si3N4`, `SiRich_SiNx`, `4H-SiC`, `3C-SiC`, `AlN`, `ScAlN_10`, `ScAlN_20`, `ScAlN_30`, `LN_Zcut`, `LN_Xcut`, `LT_Zcut`, `LT_Xcut`, `BTO`, `BTO_ccut`, `PZT`, `AlGaAs`, `GaP`, `InP`, `InGaAsP_Q155`, `Sb2Se3_amorphous/crystalline`, `Sb2S3_amorphous/crystalline`, `GST_amorphous/crystalline`, `GSST_amorphous/crystalline`, `VO2_insulating/metallic`, `ITO`, `Au`, `Ag`, `Cu`, `Al`, `TiN`
  - *Mid-IR / LWIR (`3.0–18.0 um`)*: `Ge`, `Diamond`, `Si`, `ChG_As2S3`, `BaF2`, `ZnSe`, `CaF2`, `MgF2`, `SGSST_amorphous/crystalline`, `In3SbTe2_amorphous/crystalline`, `SiO2`, `Air`
