# MicroRing Studio

**License-free Photonic IC & Microring Resonator CAD with 70 MCP tools, 121 live first-principles physics engines (`400 nm – 18 µm`), 56 bulk + 27 2D vdW materials, bidirectional `.GDS` masks, and 7-target EDA compilation — blindly validated within `< 1%` against Ansys Lumerical, COMSOL 6.4, and Ansys HFSS 3D.**

[English](./README.md) | [简体中文](./docs/README_zh-CN.md) | [Commercial Solver Validation](./docs/COMMERCIAL_SOLVER_VALIDATION_REPORT.md) | [369-Paper Ledger (`99.5%`)](./docs/PUBLICATION_VALIDATION_LEDGER.md) | [Verification & Benchmarks](./docs/VERIFICATION_AND_BENCHMARKS.md) | [MCP & AI Agent Guide](./docs/tutorials/ai_agents_codex_claude.md) | [llms.txt](./docs/llms.txt) | [Changelog](./CHANGELOG.md)

[![Release: v4.0.0](https://img.shields.io/badge/release-v4.0.0-10b981.svg)](https://github.com/ZhihaoRenKevin/microring-studio/releases/tag/v4.0.0)
[![70 MCP Tools](https://img.shields.io/badge/MCP_Tools-70_(%3C150_tokens)-8b5cf6.svg)](./docs/tutorials/ai_agents_codex_claude.md)
[![121 Live Solvers](https://img.shields.io/badge/Live_Solvers-121_PDE%2FFEM%2FFDTD%2FBPM-0284c7.svg)](./docs/COMMERCIAL_SOLVER_VALIDATION_REPORT.md)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/05_v400_fdtd_3dbpm_stress_fem_robust_inverse_eda.ipynb)
[![Codespaces](https://img.shields.io/badge/Run_Online-Codespaces-2ea44f?logo=github)](https://codespaces.new/ZhihaoRenKevin/microring-studio?quickstart=1)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](./pyproject.toml)

![MicroRing Studio v4.0.0 Live Workflow](./docs/images/demo_workflow.gif)
*Every curve, field map, and `.GDS` layout is computed live from scratch (`scikit-fem` + `NumPy`/`SciPy`, zero commercial binaries, zero pre-computed lookup tables, zero GPL runtime dependencies).*

---

## Why MicroRing Studio?

Photonic IC researchers and optical interconnect engineers repeatedly hit three bottlenecks:

1. **Multi-Tool Commercial License Lock-In**: Moving from a bent waveguide to a thermal/EO/Si-PN modulator, traveling-wave RF electrode, grating coupler, or soliton microcomb normally requires chaining **Lumerical (`MODE`/`FDTD`/`CHARGE`/`HEAT`/`INTERCONNECT`)**, **COMSOL**, and **HFSS**. MicroRing Studio solves all of them locally in pure MIT/BSD Python and agrees blindly within **`< 1%`** across **COMSOL 6.4 (`ewfd`/`solid`/`es`/`ht`/`PML`)**, **Lumerical 2026 R1 (`MODE`/`3D FDTD` GPU/`CHARGE`/`HEAT`)**, **Ansys HFSS 3D (`10–340 GHz`)**, **NIST `pyLLE`**, and **369 peer-reviewed papers (`367/369 PASS`, `99.5%`)**.
2. **LLMs Hallucinate Photonics Math**: Coding agents like **Claude Code**, **Codex**, and **Cursor** routinely fabricate waveguide effective indices, coupling gaps, or RF phase matching. MicroRing Studio exposes **70 deterministic MCP tools** (`< 150 tokens/call`) that run exact PDE/FEM/FDTD/3D-BPM solvers locally, write `.GDS`/`.CSV`/`.s2p` files to disk, and return compact scalar KPI JSON.
3. **High-Q FDTD Stall & Lab-to-GDS Disconnect**: Simulating a $Q = 3\times 10^6$ ring in 3D FDTD requires `> 8,200` round-trips (`28.6 ns`). MicroRing solves exact steady-state spectra up to $Q > 10^8$ in `~1 s`, inspects uploaded `.GDS`/`.OAS` masks, inverts lab VNA `.s2p`/Shark-Fin/Auto-BIC spectra, runs 3-corner robust adjoint inverse design, and compiles to **7 EDA targets** (`Verilog-A`, `SPICE`, `gdsfactory`, Lumerical `.lsf`/`INTERCONNECT`, COMSOL, Meep, Tidy3D).

---

## 60-Second Quick Start

### 1. Try Zero-Install in Google Colab, Codespaces, or Hugging Face Spaces

| Interactive Notebook | What You Run Live (Zero Local Setup) | Launch |
| :--- | :--- | :--- |
| **01 · MRR & MPW Tape-Out** | `4H-SiC` pulley MRR 2D bent FEM, spectrum plot, `.GDS` export, `127 µm` MPW floorplan & Optical LVS | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/01_mrr_design_and_gds_tapeout.ipynb) |
| **02 · 224G PAM4 EOM RF Packaging** | `X-cut TFLN` `T-Rail` CPW + HFSS-class GSG / Flip-Chip / Wirebond ABCD, `224G PAM4` eye, `BER` & `TDECQ` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/02_eom_rf_packaging_and_224g_pam4_eye.ipynb) |
| **03 · Microcombs, OAM & Topology** | `1R/2R` EO comb (`9.2×` efficiency boost), Kerr `SSB` isolator, `OAM` vortex MRR & `2D Hafezi` chiral lattice | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/03_soliton_microcomb_oam_and_topological_mrr.ipynb) |
| **04 · Lab Inversion, SNSPD & 2D FDFD** | VNA `.s2p` de-embedding, Shark-Fin `R_th`, arbitrary `.GDS` 2D FDFD `1×2 MMI`, `NbN SNSPD` & `III-V` taper | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/04_lab_data_inversion_cryo_snspd_and_2d_fdfd.ipynb) |
| **05 · v4.0.0 Full-Stack Showcase** | True 2D Yee `FDTD`+`CPML`, `3D-BPM` `Si→Si3N4` escalator, Stress-Optic FEM, 3-Corner Inverse, `3.2T CPO` & `Verilog-A` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZhihaoRenKevin/microring-studio/blob/main/notebooks/05_v400_fdtd_3dbpm_stress_fem_robust_inverse_eda.ipynb) |

- **Browser Workbench (Zero Install)**: Click [**GitHub Codespaces**](https://codespaces.new/ZhihaoRenKevin/microring-studio?quickstart=1), or deploy a free public Web UI in 2 minutes using [`deploy/huggingface_space/`](./deploy/huggingface_space/README.md).

### 2. Install Locally (Python 3.11–3.13, macOS / Windows / Linux)

```bash
pip install "git+https://github.com/ZhihaoRenKevin/microring-studio.git@v4.0.0"

# Launch the interactive web/desktop workbench (100% offline on 127.0.0.1:8765):
microring

# Or launch the 70-tool stdio MCP server:
microring mcp
```

### 3. Connect to Claude Code, Codex, Cursor, or Antigravity (3 Lines)

Drop [`.mcp.json`](./.mcp.json) in your workspace (or clone the repo — Claude Code and Codex auto-detect [`AGENTS.md`](./AGENTS.md) and `.mcp.json`):

```json
{
  "mcpServers": {
    "microring": { "command": "uv", "args": ["run", "microring", "mcp"] }
  }
}
```

<details>
<summary><b>More Install Options: <code>uv</code> (CUDA / Apple MLX), Conda, 1-Click Launchers &amp; Standalone Desktop App</b></summary>

```bash
# Developer clone with uv (fastest, supports FP64 CUDA & Apple Silicon MLX):
git clone https://github.com/ZhihaoRenKevin/microring-studio.git
cd microring-studio
uv sync --extra desktop                 # Standard CPU / Laptop
# uv sync --extra desktop --extra cuda  # NVIDIA RTX FP64 CUDA acceleration
# uv sync --extra desktop --extra apple # Apple Silicon AMX / Metal MLX
uv run microring
```

- **1-Click OS Launchers**: Double-click `launchers\MicroRing_Windows.bat` (Windows) or right-click `launchers/MicroRing_macOS.command` → Open (macOS).
- **Standalone Installers (`.dmg` / `.exe`)**: Download pre-built binaries from [**GitHub Releases**](https://github.com/ZhihaoRenKevin/microring-studio/releases/latest), or build locally via `python -m microring.build_standalone --target macos|windows-cpu|windows-cuda`.
- **Verify & Run Examples**: `python tests/test_microring_all.py` (all automated suites) and `python benchmarks/run_publication_validation.py` (369-paper experimental corpus).

</details>

---

## Live Interactive Workbench

![MicroRing Studio v4.0.0 Live Web Workbench](./docs/images/ui_showcase.png)
*Built-in zero-CDN interactive workbench (`microring` / `microring browser`): bilingual 6-step Copilot (`Offline` / `Ollama` / `Claude` / `Codex`), live 2D FEM/FDTD/3D-BPM plots, GDS caliper viewer, and 121 Frontier modes across 8 categories with 1-click `.GDS`, `.CSV`, `.SVG`, and `.s2p` export.*

<details>
<summary><b>View Hero 4-Panel Physics Figure &amp; 18-Panel Commercial Validation Figures (Suites 1–13)</b></summary>

![MicroRing Studio Overview](./docs/images/hero_microring_overview.png)
![Phase-1 Commercial Solver Validation Overview (Suites 1-5)](./docs/images/commercial_validation_overview.png)
![Phase-2 Commercial Solver Validation Overview (Suites 6-11)](./docs/images/commercial_validation_p2_overview.png)
![Phase-3 Low-Q Full-Ring & 3D I/O Validation Overview (Suites 12-13 & Gap Closures)](./docs/images/commercial_validation_p3_overview.png)

</details>

---

## Independent 4-Way Commercial Solver Validation

Every engine is validated blindly from neutral JSON specs against **Ansys Lumerical 2026 R1**, **COMSOL Multiphysics 6.4**, **Ansys HFSS 2026 R1**, **NIST `pyLLE`**, and **369 peer-reviewed papers (`367/369 PASS`, `99.5%`)**.

### Headline Benchmarks

| Domain & Solver Engine | Commercial / Reference Tool | Blind Independent Agreement |
| :--- | :--- | :--- |
| **2D Bent & Straight Vector FEM (`532–4200 nm`)** | COMSOL 6.4 `ewfd`, Lumerical `MODE` | Max $\|\Delta n_{\mathrm{eff}}\| = 1.6\times 10^{-5}$ (COMSOL) / $5.35\times 10^{-4}$ (MODE); $n_g$ within **`0.05%`** |
| **3D Bus-to-Ring & Pulley Couplers (`5` Bands)** | Lumerical `3D FDTD` (RTX 5090 GPU) | SOI `100–250 nm` gap **`0.1%–1.5%`**; `4H-SiC` pulley **`0.97%`**; Mid-IR `Ge` **`2.1%`** |
| **2D Plane-Strain Thermo-Mechanical Stress-Optic FEM** | COMSOL 6.4 `solid` (2D Plane Strain) | `Si3N4` `ΔT=-800 K`: $\sigma_{zz}$ **`0.076%`**, $\sigma_{yy}$ **`0.631%`**, $\sigma_{xx}$ **`1.045%`**, birefringence **`1.274%`** |
| **2D Time-Domain Yee `FDTD` + Staggered `CPML`** | COMSOL 6.4 `ewfd` (`1400–1700 nm`) | Broadband `Si3N4` mean $\|\Delta T\|$ **`0.00072`**, `Si` **`0.00450`**, energy unitarity **`1.0e-6`** |
| **Sub-THz (`10–340 GHz`) `T-Rail` CPW & 3D Packaging** | **Ansys HFSS 3D** & COMSOL 3D | `T-Rail` $Z_0$ **`0.54%`**; Flip-chip `\|S21\|` MAE **`0.026 dB`**; GSG taper **`0.112 dB`**; Wirebond $L_{\mathrm{eff}}$ **`3.90%`** |
| **2D Steady & Transient Thermal FEM + Pockels EO** | COMSOL 6.4 `ht`/`es`, Lumerical `HEAT` | $R_{\mathrm{th}}$ **`0.23%–0.38%`**, transient $t_{\mathrm{rise}}$ **`0.22%–0.77%`**; `TFLN`/`ScAlN` $V_\pi L$ **`0.20%–0.87%`** |
| **2D Silicon `PN` TCAD (`3×3` Junctions + `PIN`)** | Lumerical `CHARGE` + `MODE` | $V_\pi L(-3\text{ V})$ **`2.2%–6.8%`** (`U-Shaped 2.2%`), $C_j$ **`3.1%–6.6%`**, lateral `FCA` **`0.06%`** |
| **Exact `1D`/`2D-RCWA`, `SOH` Slot & Thin-BOX `SC-PML`** | COMSOL 6.4 `ewfd` (`2D`/`3D` + `PML`) | `1D-RCWA` **`2.3e-5`**, `2D-RCWA` **`3.7e-4`**, `SOH` slot **`0.15%`**, thin-BOX leakage **`0.25%–0.96%`** |
| **Piezo `SAW`/Lamb, `2D` `SBS`, `Ge` PD & `Ce:YIG` NRPS** | COMSOL 6.4 (`solid`+`pze`, `ewfd`) | `SAW` $v_{\mathrm{open}}$ **`0.0003%`**, `SBS` **`0.0004%`**, `Ge` PD $\alpha$ **`0.00%`**, `Ce:YIG` `NRPS` **`0.15%`** |
| **Soliton Microcombs, Blind `.GDS` OAM & Adjoint Inverse** | **NIST `pyLLE`**, Lumerical `3D FDTD` | `pyLLE` comb median **`0.11–0.31 dB`** (`50–77×` faster); blind `.GDS` `OAM` **`98.06%`** pure; Adjoint Y-branch **`0.098 dB`** |

<details>
<summary><b>Expand Full 25-Row Independent Validation Ledger (Suites 1–13, LLE, F-C/F-L &amp; V11–V21)</b></summary>

| Suite | Physical Engine | Commercial Reference(s) | Measured Independent Agreement |
| :--- | :--- | :--- | :--- |
| **1** | 2D Bent & Straight Vector FEM (`532–4200 nm`) | Lumerical `MODE`, COMSOL `ewfd` | Max $\|\Delta n_{\mathrm{eff}}\| = 1.6\times 10^{-5}$ (COMSOL) / $5.35\times 10^{-4}$ (MODE); $n_g$ within `0.05%` |
| **2** | 3D Bus-to-Ring Couplers (`5` bands + `100–250 nm` gap) | Lumerical `3D FDTD` (GPU) | SOI `100–250 nm` within `0.1%–1.5%`; `4H-SiC` pulley `0.97%`, Mid-IR `Ge` `2.1%`, `532/780 nm` `3.7%/5.8%` |
| **3** | MZI `2x2` DC, `1x2` MMI/Y-Branch & Uniform GC | Lumerical `MODE`/`FDTD`, COMSOL | DC $L_\pi$ `0.16%` (COMSOL) / `0.36%`; `1x2` MMI `0.242 vs 0.242 dB`, Y-Branch `1.02 vs 1.07 dB`, GC `3.30 vs 3.33 dB` |
| **4** | 2D Steady & Transient Microheaters (`TiN`, Trench, `BOX`) | COMSOL `ht` (`strict`), Lumerical `HEAT` | $R_{\mathrm{th}}$ `0.23%–0.38%` (COMSOL) / `0.51%–1.16%` (`HEAT`), $P_\pi$ `0.26%–0.46%`; $t_{\mathrm{rise}}$ `0.22%–0.77%` |
| **5** | 2D Anisotropic Pockels EO (`X-TFLN`, `ScAlN`) | COMSOL `es`+`ewfd`, Lumerical `MODE` | Single-arm $V_\pi L$ within `0.20%–0.87%` across all 3 devices; `X-TFLN` $C_{\mathrm{line}}$ within `0.26%` |
| **6** | Chip I/O: Butt/Edge Tapers & Apodized `26`-Tooth GC | Lumerical `MODE`/`EME`/`2D FDTD`, COMSOL | Butt facet IL `0.013–0.026 dB`, `1-dB` tol `0.01 µm`; Apodized GC peak `1553.2 vs 1553.4 nm`, IL `2.95 vs 2.91 dB` |
| **7** | `2x2` MMI, Full Ring (`R=5 µm`) & `INTERCONNECT` SPAR | Lumerical `3D FDTD` GPU & `INTERCONNECT` | Full-ring FSR `17.83 vs 18.19 nm`, $Q_L$ `7926 vs 8174` (`3.0%`); `INTERCONNECT` MZI ER `33.35 vs 33.33 dB`, GC `0.015 dB` |
| **8** | Sub-THz (`10–340 GHz`) GSG CPW, 3D `T-Rail` & Bragg | **Ansys HFSS 3D**, COMSOL `es`/`emw`/3D | Uniform CPW $Z_0$ `0.1%–0.8%`, $n_{\mathrm{RF}}$ `0.04%–0.98%`; 3D `T-Rail` $Z_0$ `0.54%`; `220 µm` Bragg HFSS `280 vs 287.6 GHz` (`2.7%`) |
| **9** | Complete 3×3 2D Silicon PN TCAD + Forward `PIN` | Lumerical `CHARGE`+`MODE`, COMSOL `PDE` | $V_\pi L(-3\text{ V})$ `1.46/1.20/1.12` vs `1.56/1.26/1.14 V·cm` (`2.2%–6.8%`), $C_j$ `3.1%–6.6%`, `FCA 0.06%`; Forward `PIN` `-8.9e-5` |
| **10** | Advanced Heaters (`Undercut`, `Doped Rib`, `Co-Int`) | COMSOL `2D & 3D ht`, Lumerical `HEAT` | 2D $R_{\mathrm{th}}$ within `0.54%–0.78%` (`0.58–34.5 K/mW`); confirms `+54.4%` PN contact sinking; 3D end-loss `-2.0%` |
| **11** | Lithography CD & Gap Bias Drift (`±20 nm`, Pos/Neg PR) | Lumerical `MODE`+`3D FDTD`, COMSOL `ewfd` | $\mathrm{d}\lambda/\mathrm{dCD} = 775.79 / 775.97 / 776.36\text{ pm/nm}$ (`0.07%` 3-way spread); $\kappa^2$ within `0.3%–4.8%` |
| **12** | Low-$Q$ Full-Ring `3D FDTD` (`7` topologies), `.GDS` & Auto-BIC | Lumerical `3D FDTD` (GPU) | Racetrack $Q_L$ `0.58%`, Lossy CC `2.3%`, CROW split `5.4%`, `GSST` `6.0%`; blind `.GDS` & Auto-BIC `R^2 = 0.99997` |
| **13** | Optimal `2x2 MMI`, S-Bend `DC`, `RAMZI`, `3D` GC & Butt | Lumerical `3D FDTD` (GPU) | `2x2 MMI` `0.026 dB`, S-Bend `DC` `2.2%`, `RAMZI` `0.09 dB`, `3D` Focusing GC `0.032 dB`, `3D` Butt `0.588 vs 0.777 dB` |
| **LLE** | Generalized SSFM LLE Microcombs (Brasch, Guidry, NIST) | **NIST `usnistgov/pyLLE`** | Peak power `0.58%–1.68%`, FWHM `0.08%–1.00%`, `81–215` lines median `0.11–0.31 dB`, exact DW `+119` (`50–77×` faster) |
| **F-C** | Piezo SAW/Lamb, 2D/3D `Si` SBS & `Graphene` Surface | **COMSOL 6.4** (`solid`+`pze`, `ewfd`) | SAW $v_{\mathrm{open}}$ `0.0003%–0.0005%`, exact $K_{\mathrm{eff}}^2$; SBS `0.0004%` / `0.0044%`; `Graphene` $\alpha$ `0.21%` |
| **F-L** | 3D `SWG` Biosensor, 3D `PhCR` Split & Mid-IR `SEIRA` | **Lumerical `3D FDTD`** (GPU) | `SWG` $S_{\mathrm{bulk}}$ `2.27%`; `PhCR` split `103.21 vs 103.71 GHz` (`0.48%`); `SEIRA PMMA` inverse fit `R^2 = 0.99896` |
| **V11** | `Ge` PD, `PSR`, `Sb2Se3`/`GSST` PCM, `MDM` & Adjoint `.GDS` | **COMSOL 6.4** & **Lumerical `3D FDTD`** | `Ge` PD `0.00%`; `PSR` `0.26%`; `PCM` $\Delta n$ `0.00%–0.03%`; `MDM` `99.04%` (`-35.7 dB` XT); Adjoint Y-branch `97.78%` (`0.098 dB`) |
| **V12** | `OPA`, `GeSi EAM`, `PPLN`, `Ce:YIG`, `MEMS`, `27` 2D vdW, `EP3` | **COMSOL 6.4** & **Lumerical `3D FDTD`** | `OPA` `0.33%`, `EAM` `0.01%`, `PPLN` `0.01%`, `Ce:YIG` `0.15%`, `MEMS` `2.4%`, `MXene` `0.36%`, `EP3` `0.10%`, `MMI` crossing `94.88%` |
| **V13** | 3D GSG Taper, 3D Wirebond, 3D Flip-Chip Bump & `TDECQ` | **Ansys HFSS 2026 R1 (`3D Modal`)** | GSG `\|S21\|` MAE `0.112 dB`, Wirebond $L_{\mathrm{eff}}$ `3.90%`, Flip-chip MAE `0.026 dB`, Zero-ISI `TDECQ = 0.0000 dB` |
| **V14** | ULL/Thick `Si3N4`, Blind `.GDS` `OAM` MRR & 10 MRR Apps | **COMSOL 6.4 (`ewfd`)** & **Lumerical `3D FDTD`** | ULL `0.031%–0.037%`, Thick `0.163%–0.181%`, blind `.GDS` `OAM` `98.06%` pure (`3.000` winding, `-27.9 dB` null) |
| **V15** | Cryo `NbN SNSPD`, `III-V-on-Si`, Generic 2D-FDFD & Lab Fit | **COMSOL 6.4 (`ewfd`)** & **Lumerical `3D FDTD`** | `NbN` `0.20%` (`7.58%` $\alpha$), `III-V` `0.003%–0.025%`, `.GDS` `1×2 MMI` `0.074 dB` diff, VNA `L_wb` `0.09%`, Shark-Fin `1.30%` |
| **V16** | SOI Twin-Core, `TFLN` RAMZI, 3-Ring CROW `.GDS` & Multi-MRR | **COMSOL 6.4 (`ewfd`)** & **Lumerical `3D FDTD`** | Twin-core $\gamma_g$ `0.02%`, `TFLN` `0.001%`, 3-Ring CROW BW `6.06%`, RAMZI `+18.26 dB SFDR3`, Elliptic IIR `1.67e-15` |
| **V17** | Octave `TFLN`/`4H-SiC`, `PN`-RAMZI, `SFDR5`/`QAM` & 2-Field `LLE` | **COMSOL 6.4 (`ewfd`)** & First-Principles | `TFLN`/`SiC` octave `0.000%–0.002%`, `PN`-RAMZI `+29.96 dB SFDR3`, `CS-SSB` `82.51%`, `2`-field `LLE` `32.20%`, Kerr diode `18.86 dB` |
| **V18** | Multi-Material & Multi-Mechanism Combs (`9` Platforms, `6` Mechs) | **COMSOL 6.4 (`ewfd`)** & First-Principles | `AlGaAs`/`GaP`/`LiTaO3`/Octave `Si3N4` Pulley `0.0000%–0.0017%`; $\chi^{(2)}$ $f+2f$, `EO+Kerr` `5.06×`, `PhCR` `26.8%`, `SIL` `180°` |
| **V19** | `SWG`/`PhC`/Valley-Hall, `SOH` Slot, `Au` HPW, 1D `RCWA` & `DP-QAM` | **COMSOL 6.4 (`ewfd` + Periodic Port)** | `SOH` Slot `0.15%–0.19%`, `Au` HPW `0.145%`/`0.164%`, 1D `RCWA` `2.3e-5`, Trap-`SWG-MRR` `5.90×`, `L3` `9.82×`, `DP-16QAM` pass |
| **V20** | Bilayer `ScAlN/Si`, `2D-RCWA`, Thin-BOX/Bend `SC-PML`, `NAF`/`PCM`/Quantum | **COMSOL 6.4 (`ewfd`+`es`+`PML`)** | Bilayer `ScAlN/Si` `0.087%`/`0.64%`, `2D-RCWA` `3.7e-4`, Thin-BOX leakage `0.25%–0.96%`, Bend `R=1.5 µm` `6.80%`, `EME` `1.00000` |
| **V21 (`v4.0`)** | 2D Stress-Optic FEM, 2D Yee `FDTD`+`CPML`, `3D-BPM`, `EO-Metaline`, `2D-GC`/`FAU`/`LP_lm`, `DFB`/`APD`/`QCL`, `FMCW`/`CPO`/Robust Inv/EDA | **COMSOL 6.4 (`solid` + `ewfd`)** & First-Principles | Stress FEM $\sigma_{zz}$ `0.076%` / $\sigma_{xx}$ `1.045%` / $\Delta n$ `1.274%`; 2D Yee `FDTD` `0.00072`; `3D-BPM` `Si→Si3N4` `96.07%`; `3.2T CPO` `3.90 pJ/bit`; `7` EDA targets (`9/9` COMSOL + `17/17` closures) |

</details>

- Full tables, discrepancy analysis, 15 unit-labeled CSVs, and reproducible runners: [**Commercial Solver Validation Report**](./docs/COMMERCIAL_SOLVER_VALIDATION_REPORT.md) · [**369-Paper Ledger**](./docs/PUBLICATION_VALIDATION_LEDGER.md) · [**Verification & Benchmarks**](./docs/VERIFICATION_AND_BENCHMARKS.md).

---

## Full-Stack Capability Matrix (`121` Live Engines · `70` MCP Tools · `56` Bulk + `27` 2D vdW Materials)

| Category | First-Principles Live Solvers & Exports |
| :--- | :--- |
| **1. Waveguides, MRRs, MZIs & I/O** | 2D conformal vector FEM (straight/bent/twin-core/slot/`Au` HPW/cylindrical `SC-PML` bend & thin-BOX leakage), `7` MRR topologies (`Q = 10^4–10^8+`), Payne-Lacey scattering, `MZI` (`DC`/`MMI`/`Y-Branch`), `RAMZI` (`SFDR3`/`SFDR5`/`I/Q QAM`/Elliptic IIR), `CROW`/`SCISSOR`/Vernier/WDM, Butt/Edge, `1D`/`2D` GC, 6-DOF `FAU` & Bessel `LP_lm` fibers |
| **2. Full-Wave FDTD, 3D-BPM, EME & RCWA** | True 2D time-domain Yee `FDTD` + staggered `CPML`, true 3D wide-angle `Padé(1,1)` split-step `BPM` (`Si→Si3N4` escalators, 3D DCs, 7-core lattices), universal arbitrary-`.GDS` 2D TE/TM `FDFD`, general bidirectional `EME`, exact Li-rule `1D` & `2D-RCWA` metasurfaces (`q-BIC`, `SEIRA`, chiral `CD`, hyperbolic metalens `ASM`), `1D/2D` PhC & Valley-Hall topological waveguides |
| **3. Active EOM, RF Packaging & Thermal/Stress** | `100–340 GHz` CPW / slow-wave `T-Rail` RF electrodes, 3D crystal-tensor wafer azimuth, HFSS-class GSG/wirebond/flip-chip ABCD + `100G–400G` `NRZ`/`PAM4` eye/BER/`TDECQ`/`FFE`, 2D Poisson-Boltzmann `Si PN`/`PIN` TCAD, steady+transient thermal FEM, bilayer `ScAlN/Si/TFLN` `EO+TO`, piezo `SAW`/Lamb & suspended `AOM-MZM`, 2D plane-strain thermo-mechanical **Stress-Optic FEM** |
| **4. Nonlinear & Multi-Mechanism Combs** | 9-platform generalized SSFM `LLE` microcombs, dual-envelope $\chi^{(2)}$ $f+2f$, `EO+Kerr` hybrid, `PhCR` Platicon, Turnkey `SIL`, Raman/`SBS`, Haus AM/FM MLL, octave `f-2f` Pulley/`OFD`, 2-field coupled `LLE`, `RK4IP` `GNLSE` supercontinuum, `PPLN`/chirped `PPLN`/`EFISH`, `FWM-BS`, Kerr `SSB` isolators, Shark-Fin bistability |
| **5. Lasers, Detectors, PCM, 2D vdW & Mid-IR** | Exact TMM `DFB`/`DBR`/`FP` lasers (`SMSR`), `DML` rate equations, Vernier/`SIL` lasers + `TRN`, `Ge`-on-`Si` PIN/MUTC PD, McIntyre `Ge/Si` & `InGaAs` `APD`s, `NbN`/`WSi`/`MoSi` cryogenic `SNSPD`, `III-V-on-Si` tapers, multi-level `PCM` (`Sb2Se3`/`GSST`/`GST`/`VO2`) JMAK/RESET FEM, `27` 2D vdW materials (`Graphene`, TMDs, `α-MoO3`, `hBN`, MXene), Mid-IR `QCL`/`HITRAN` gas links, Kirchhoff emitters, `s-SNOM` & `6G THz RIM` |
| **6. Photonic AI, Computing & Quantum PICs** | On-chip `EO-Metaline` (`PhC-GT`, `Twin-GT`) & complex-weight `EO-DPNN`, trainable slab `PDDNN`/`FPR`, `8`-topology on-chip photonic `NAF`, `PNN` MRR weight bank + `Clements`/`Reck` MZI meshes, `CIM` Ising Max-Cut, `PBNN`, `PAT`, 3D Hankel thermal kernels, Si MRR reservoir computing, `SFWM`/selective `FWM-BS`, Boson Sampling, dual-rail `CNOT`/Bell, `QFP`, `BHD`, `OAM` vortex MRRs, `EP2–EP4` & `SSH`/`Hafezi` lattices |
| **7. Optical Systems, Coherent, LiDAR & CPO** | `1.6T–6.4T` `CPO`/`LPO` co-design (`pJ/bit`, `Tbps/mm`), coherent `DP-QPSK`/`16/64-QAM` (`4×4 MMI` + `BPS` DSP), coherent `FMCW` photonic LiDAR & `1D/2D` `OPA`, `WDM` ring links with PI heater relocking, `RFOG` gyroscopes, `MWP` (`TTD`/`OEO`), `N×N` switch matrices, single-nanoparticle sizing & dual-comb spectroscopy |
| **8. Inverse Design, Lab Inversion, PDK & EDA** | 3-corner fabrication-robust minimax adjoint inverse design (`MFS` + `.GDS`), `PRISM` closed-loop optimizer, lab VNA `.s2p`/Shark-Fin/Auto-BIC/OSA inversion, `6` Foundry PDKs, polygon DRC (`.lyrdb`), 3D LVS, MPW floorplan/CMP/Optical LVS, 5-corner Monte-Carlo yield, bidirectional `.GDS`/`.OAS`, and **7-target EDA compiler** (`Verilog-A`, `SPICE`, `gdsfactory`, Lumerical `.lsf`/`INTERCONNECT`, COMSOL, Meep, Tidy3D) |

---

## 10-Line Python API & Agent CLI

```python
from microring import MRRDesignConfig, simulate_mrr_topology, export_mrr_gds

cfg = MRRDesignConfig(
    topology="pulley_ap", core_material="4H-SiC", film_height_um=0.60,
    ring_width_um=1.10, bus_width_um=0.82, ring_radius_um=40.0,
    gap_thru_um=0.26, pulley_angle_thru_deg=14.0, alpha_loss_db_per_cm=0.35,
)
res = simulate_mrr_topology(cfg)
print(res["metrics"])             # FSR_GHz, Q_loaded, Q_int, ER_thru_dB, neff_ring, ng_ring
print(res["critical_coupling"])   # Exact recommended theta_CC [deg]
export_mrr_gds(cfg, "outputs/sic_pulley.gds")
```

```bash
# Compact <150-token CLI equivalents (ideal for scripts & AI coding agents):
uv run microring agent design --top pulley_ap --mat 4H-SiC --h 0.60 --fsr 150 --gap 0.24 --cc --gds
uv run microring agent stress-optic --mat Si3N4 --w 0.80 --h 0.40 --dt -800
uv run microring agent fdtd-2d --structure slab_fresnel --mat Si3N4
uv run microring agent eda-compiler --device mrr_eom --targets verilog_a,spice,gdsfactory,lumerical_lsf
```

---

## Physical Scope, Disclaimer & Citation

- **Physical Scope**: 2D FEM + spatial CMT handles weakly-to-moderately coupled rings up to $Q > 10^8$ in `~1 s`. Ultra-tight sub-`120 nm` 3D transitions, full 3D cavity box RF modes above `250–300 GHz`, and final cleanroom foundry DRC/PDK sign-off still require full-wave 3D verification and your target foundry's official rule deck.
- **Disclaimer**: Material models and default GDS layer maps are compiled from peer-reviewed literature for research, teaching, and pre-tapeout prototyping. Independent open-source project; not affiliated with or endorsed by Ansys, Synopsys, or COMSOL.
- **Author & Citation**: **Zhihao Ren** ([ORCID: 0000-0002-2520-0784](https://orcid.org/0000-0002-2520-0784)) · Cite via GitHub's *"Cite this repository"* button or [`CITATION.cff`](./CITATION.cff) · Released under the [MIT License](./LICENSE).
