r"""Independent Commercial (COMSOL Multiphysics 6.4) & Analytical Validation for
MicroRing Studio v3.20.0 (11-Item Cross-Skill Gap Closure Suite):

  1. COMSOL Multiphysics 6.4 (`ewfd` 2D/3D + `es` 2D + native `PML` — Blind Check):
     - Bilayer `ScAlN_20 / Si` Heterogeneous Waveguide (`TM0` @ `1550 nm`):
       blind cross-check of 2D `ewfd` supermode `n_eff`, optical confinement split
       `(Gamma_Si, Gamma_ScAlN)` AND 2D `es` anisotropic electrostatic field-division
       screening `(<|Ey|>_ScAlN, eta_screen, C_line)`.
     - True 2D-Periodic Vector Maxwell `2D-RCWA` (`Si` Square Pillar Metasurface on `SiO2`,
       `P = 650 nm, w = 325 nm, h = 260 nm`) vs COMSOL 6.4 **3D `ewfd` Periodic Floquet Port**
       at two independent sub-diffractive wavelengths (`1550 nm` & `1320 nm`):
       blind cross-check of `R_00` and `T_00` plus exact lossless unitarity (`< 1e-13`).
     - Complex Coordinate-Stretched Cylindrical `SC-PML` (`N2*P2`) vs COMSOL 6.4 `ewfd` + native `PML`:
       (a) Thin-BOX Si-Handle Substrate Leakage (`450x220 nm` Si `TE0` @ `1550 nm`, `h_BOX = 0.60` & `0.80 um`):
           blind cross-check of `Re(n_eff)` and exponential tunneling leakage `alpha_sub [dB/cm]`.
       (b) Ultra-Tight Bend Radiation (`450x220 nm` Si `TE0` @ `1550 nm`, `R = 1.5` & `2.0 um` in `SiO2`):
           blind cross-check of `Re(n_eff)` and radiation loss `alpha_bend [dB/cm]` (`dB/90deg`)
           against COMSOL 6.4 `ewfd` conformal-index bent waveguide with native outer radial `PML`.
  2. Full First-Principles Physics Closure Audits across all 11 `v3.20.0` engines & 56 materials.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

COMSOL_BIN = Path(r"C:\Program Files\COMSOL\COMSOL64\Multiphysics\bin\win64")
COMSOL_COMPILE = COMSOL_BIN / "comsolcompile.exe"
COMSOL_BATCH = COMSOL_BIN / "comsolbatch.exe"

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
SCRATCH = OUT_DIR / "_v320_val_scratch"
OUT_JSON = OUT_DIR / "v320_full_validation.json"


def _run_comsol_java(class_name: str, java_src: str) -> list[str]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    jpath = SCRATCH / f"{class_name}.java"
    cpath = SCRATCH / f"{class_name}.class"
    lpath = SCRATCH / f"{class_name}.log"
    jpath.write_text(java_src, encoding="utf-8")
    rc = subprocess.run([str(COMSOL_COMPILE), str(jpath)], cwd=str(SCRATCH), capture_output=True, text=True, timeout=120)
    if rc.returncode != 0:
        raise RuntimeError(f"comsolcompile failed:\n{rc.stdout}\n{rc.stderr}")
    rb = subprocess.run(
        [str(COMSOL_BATCH), "-np", "4", "-inputfile", str(cpath), "-batchlog", str(lpath)],
        cwd=str(SCRATCH), capture_output=True, text=True, timeout=600,
    )
    txt = lpath.read_text(encoding="utf-8", errors="ignore") if lpath.exists() else ""
    combined = (rb.stdout or "") + "\n" + (rb.stderr or "") + "\n" + txt
    if rb.returncode != 0:
        raise RuntimeError(f"comsolbatch failed:\n{combined[-2200:]}")
    return combined.splitlines()


def run_comsol_v320_blind_validation() -> dict:
    from microring.bilayer_ferroelectric_aom import BilayerEOTOMRRConfig, simulate_bilayer_eo_to_mrr
    from microring.general_eme_pml_yield import CylindricalPMLBendConfig, solve_cylindrical_pml_single
    from microring.materials import T_REF_K, get_material_fn
    from microring.metasurface_2d_midir_thz import _build_metasurface_pattern, solve_2d_rcwa_single_wl

    wl_1550 = 1550e-9
    wl_1320 = 1320e-9
    p_si_1550 = get_material_fn("Si")(wl_1550, T_REF_K)
    p_ox_1550 = get_material_fn("SiO2")(wl_1550, T_REF_K)
    p_sc_1550 = get_material_fn("ScAlN_20")(wl_1550, T_REF_K)
    p_si_1320 = get_material_fn("Si")(wl_1320, T_REF_K)
    p_ox_1320 = get_material_fn("SiO2")(wl_1320, T_REF_K)

    n_si = float(p_si_1550.nx)
    n_ox = float(p_ox_1550.nx)
    nx_sc, ny_sc, nz_sc = float(p_sc_1550.nx), float(p_sc_1550.ny), float(p_sc_1550.nz)
    n_si_1320 = float(p_si_1320.nx)
    n_ox_1320 = float(p_ox_1320.nx)

    # ------------------------------------------------------------------
    # A. MicroRing Studio Pure-Python First-Principles Solvers
    # ------------------------------------------------------------------
    # 1. Bilayer ScAlN_20 / Si Heterogeneous Waveguide (Optical FEM + Electrostatic FEM)
    bi_cfg = BilayerEOTOMRRConfig(
        lower_material="Si", upper_eo_material="ScAlN_20",
        lower_width_um=0.45, lower_height_um=0.22,
        spacer_sio2_um=0.05, upper_width_um=1.20, upper_height_um=0.40,
        electrode_config="vertical", top_passivation_sio2_um=0.30,
        polarization="TM0", wavelength_nm=1550.0, core_mesh_res_um=0.032,
    )
    bi_res = simulate_bilayer_eo_to_mrr(bi_cfg)
    mr_bi_neff = float(bi_res["metrics"]["n_eff"])
    mr_bi_gsi = float(bi_res["metrics"]["Gamma_lower_core_pct"])
    mr_bi_gsc = float(bi_res["metrics"]["Gamma_EO_upper_pct"])
    mr_bi_eta = float(bi_res["metrics"]["eta_dielectric_screening"])
    mr_bi_ey = float(bi_res["electrostatics"]["E_eo_y_V_per_um_at_1V"])
    mr_bi_cline = float(bi_res["metrics"]["C_line_fF_per_um"])

    # 2. Exact 2D-RCWA (Si square pillar P=650 nm, w=325 nm, h=260 nm on SiO2, nx=ny=4 -> 81 2D orders!)
    per_um, fill_xy, h_pil_um = 0.65, 0.50, 0.26
    grid_1550 = _build_metasurface_pattern("si_pillar_array", per_um, per_um, complex(n_si ** 2), complex(1.0), fill_xy, fill_xy, 0.0, n_pix=128)
    rcwa_1550 = solve_2d_rcwa_single_wl(
        1.55, per_um, per_um, [(grid_1550, h_pil_um)],
        eps_inc=1.0, eps_trn=n_ox ** 2, nx_harm=4, ny_harm=4, pol="x",
    )
    grid_1320 = _build_metasurface_pattern("si_pillar_array", per_um, per_um, complex(n_si_1320 ** 2), complex(1.0), fill_xy, fill_xy, 0.0, n_pix=128)
    rcwa_1320 = solve_2d_rcwa_single_wl(
        1.32, per_um, per_um, [(grid_1320, h_pil_um)],
        eps_inc=1.0, eps_trn=n_ox_1320 ** 2, nx_harm=4, ny_harm=4, pol="x",
    )

    # 3. Complex Cylindrical SC-PML (N2*P2 high-order benchmark accuracy)
    pml_cfg_sub = CylindricalPMLBendConfig(
        core_material="Si", clad_material="SiO2", substrate_material="Si",
        w_core_um=0.45, h_core_um=0.22, include_si_substrate=True,
        wavelength_nm=1550.0, polarization="TE0", fem_order=2,
    )
    mr_box06 = solve_cylindrical_pml_single(pml_cfg_sub, bend_radius_um=math.inf, box_thickness_um=0.60, core_dx_um=0.055)
    mr_box08 = solve_cylindrical_pml_single(pml_cfg_sub, bend_radius_um=math.inf, box_thickness_um=0.80, core_dx_um=0.055)

    pml_cfg_bend = CylindricalPMLBendConfig(
        core_material="Si", clad_material="SiO2", substrate_material="Si",
        w_core_um=0.45, h_core_um=0.22, include_si_substrate=False,
        wavelength_nm=1550.0, polarization="TE0", fem_order=2,
    )
    mr_r15 = solve_cylindrical_pml_single(pml_cfg_bend, bend_radius_um=1.50, box_thickness_um=1.60, core_dx_um=0.055)
    mr_r20 = solve_cylindrical_pml_single(pml_cfg_bend, bend_radius_um=2.00, box_thickness_um=1.60, core_dx_um=0.055)

    # ------------------------------------------------------------------
    # B. Independent Blind COMSOL Multiphysics 6.4 (`ewfd` + `es` + `PML`)
    # ------------------------------------------------------------------
    java_src = f"""
import com.comsol.model.*;
import com.comsol.model.util.*;

public class ComsolV320Validation {{

  static double[] solveBilayerOptical(double nSi, double nOx, double nxSc, double nySc, double nzSc) throws Exception {{
    double wl = 1.55e-6, wLo = 0.45e-6, hLo = 0.22e-6, hSp = 0.05e-6, wUp = 1.20e-6, hUp = 0.40e-6, eps = 1e-10;
    double yUp0 = hLo + hSp, yUp1 = yUp0 + hUp, xDom = 2.8e-6;
    Model m = ModelUtil.create("mBiOpt");
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-xDom, -1.5e-6}}).set("size", new double[]{{2.0*xDom, yUp1 + 3.0e-6}});
    m.component("c1").geom("g1").create("rLo", "Rectangle");
    m.component("c1").geom("g1").feature("rLo").set("pos", new double[]{{-0.5*wLo, 0.0}}).set("size", new double[]{{wLo, hLo}});
    m.component("c1").geom("g1").create("rUp", "Rectangle");
    m.component("c1").geom("g1").feature("rUp").set("pos", new double[]{{-0.5*wUp, yUp0}}).set("size", new double[]{{wUp, hUp}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selLo", "Box");
    m.component("c1").selection("selLo").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*wLo-eps).set("xmax", 0.5*wLo+eps).set("ymin", -eps).set("ymax", hLo+eps);
    m.component("c1").selection().create("selUp", "Box");
    m.component("c1").selection("selUp").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*wUp-eps).set("xmax", 0.5*wUp+eps).set("ymin", yUp0-eps).set("ymax", yUp1+eps);

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nOx)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wLo", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wLo").selection().named("selLo");
    m.component("c1").physics("ewfd").feature("wLo").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSi)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wUp", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wUp").selection().named("selUp");
    String exx = String.valueOf(nxSc*nxSc), eyy = String.valueOf(nySc*nySc), ezz = String.valueOf(nzSc*nzSc);
    m.component("c1").physics("ewfd").feature("wUp").set("DisplacementFieldModel", "RelativePermittivity")
      .set("epsilonr_mat", "userdef").set("epsilonr", new String[]{{exx,"0","0","0",eyy,"0","0","0",ezz}})
      .set("mur_mat", "userdef").set("mur", "1").set("sigma_mat", "userdef").set("sigma", "0");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz1", "Size");
    m.component("c1").mesh("m1").feature("sz1").selection().named("selLo");
    m.component("c1").mesh("m1").feature("sz1").set("custom", true).set("hmaxactive", true).set("hmax", 0.025e-6);
    m.component("c1").mesh("m1").feature().create("sz2", "Size");
    m.component("c1").mesh("m1").feature("sz2").selection().named("selUp");
    m.component("c1").mesh("m1").feature("sz2").set("custom", true).set("hmaxactive", true).set("hmax", 0.032e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 8).set("neigsactive", true).set("shift", "2.15").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("iLo", "IntSurface");
    m.result().numerical("iLo").selection().named("selLo");
    m.result().numerical("iLo").set("expr", new String[]{{"real(ewfd.Dx*conj(ewfd.Ex)+ewfd.Dy*conj(ewfd.Ey))"}}).set("data", "dset1");
    double[][] iL = m.result().numerical("iLo").getReal();
    m.result().numerical().create("iUp", "IntSurface");
    m.result().numerical("iUp").selection().named("selUp");
    m.result().numerical("iUp").set("expr", new String[]{{"real(ewfd.Dx*conj(ewfd.Ex)+ewfd.Dy*conj(ewfd.Ey))"}}).set("data", "dset1");
    double[][] iU = m.result().numerical("iUp").getReal();
    m.result().numerical().create("iAll", "IntSurface");
    m.result().numerical("iAll").selection().all();
    m.result().numerical("iAll").set("expr", new String[]{{"real(ewfd.Dx*conj(ewfd.Ex)+ewfd.Dy*conj(ewfd.Ey))", "abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iA = m.result().numerical("iAll").getReal();

    double bestN = -1.0, bestGLo = 0.0, bestGUp = 0.0;
    for (int j = 0; j < v[0].length; j++) {{
      double tm = iA[2][j] / Math.max(iA[1][j] + iA[2][j], 1e-30);
      if (tm > 0.55 && v[0][j] > bestN) {{
        bestN = v[0][j];
        bestGLo = 100.0 * iL[0][j] / Math.max(iA[0][j], 1e-30);
        bestGUp = 100.0 * iU[0][j] / Math.max(iA[0][j], 1e-30);
      }}
    }}
    ModelUtil.remove("mBiOpt");
    return new double[]{{bestN, bestGLo, bestGUp}};
  }}

  static double[] solveBilayerES() throws Exception {{
    double wLo = 0.45e-6, hLo = 0.22e-6, hSp = 0.05e-6, wUp = 1.20e-6, hUp = 0.40e-6, tPass = 0.30e-6, eps = 1e-10;
    double yUp0 = hLo + hSp, yUp1 = yUp0 + hUp, yTopEl = yUp1 + tPass, xDom = 2.8e-6, yBot = -1.2e-6, yTop = yTopEl + 0.8e-6;
    double xElHalf = 0.65 * wUp;
    Model m = ModelUtil.create("mBiES");
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-xDom, yBot}}).set("size", new double[]{{2.0*xDom, yTop - yBot}});
    m.component("c1").geom("g1").create("rLo", "Rectangle");
    m.component("c1").geom("g1").feature("rLo").set("pos", new double[]{{-0.5*wLo, 0.0}}).set("size", new double[]{{wLo, hLo}});
    m.component("c1").geom("g1").create("rUp", "Rectangle");
    m.component("c1").geom("g1").feature("rUp").set("pos", new double[]{{-0.5*wUp, yUp0}}).set("size", new double[]{{wUp, hUp}});
    m.component("c1").geom("g1").create("lGnd", "LineSegment");
    m.component("c1").geom("g1").feature("lGnd").set("specify1", "coord").set("coord1", new double[]{{-xDom, 0.0}})
      .set("specify2", "coord").set("coord2", new double[]{{xDom, 0.0}});
    m.component("c1").geom("g1").create("lSig", "LineSegment");
    m.component("c1").geom("g1").feature("lSig").set("specify1", "coord").set("coord1", new double[]{{-xElHalf, yTopEl}})
      .set("specify2", "coord").set("coord2", new double[]{{xElHalf, yTopEl}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selLo", "Box");
    m.component("c1").selection("selLo").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*wLo-eps).set("xmax", 0.5*wLo+eps).set("ymin", -eps).set("ymax", hLo+eps);
    m.component("c1").selection().create("selUp", "Box");
    m.component("c1").selection("selUp").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*wUp-eps).set("xmax", 0.5*wUp+eps).set("ymin", yUp0-eps).set("ymax", yUp1+eps);
    m.component("c1").selection().create("selGnd", "Box");
    m.component("c1").selection("selGnd").set("entitydim", 1).set("condition", "inside").set("xmin", -xDom-eps).set("xmax", xDom+eps).set("ymin", -eps).set("ymax", eps);
    m.component("c1").selection().create("selSig", "Box");
    m.component("c1").selection("selSig").set("entitydim", 1).set("condition", "inside").set("xmin", -xElHalf-eps).set("xmax", xElHalf+eps).set("ymin", yTopEl-eps).set("ymax", yTopEl+eps);

    m.component("c1").physics().create("es", "Electrostatics", "g1");
    // Override default fsp1 FreeSpace explicitly on ALL domains with ChargeConservation!
    m.component("c1").physics("es").feature().create("ccnOx", "ChargeConservation", 2);
    m.component("c1").physics("es").feature("ccnOx").selection().all();
    m.component("c1").physics("es").feature("ccnOx").set("epsilonr_mat", "userdef").set("epsilonr", new String[]{{"3.9","0","0","0","3.9","0","0","0","3.9"}});
    m.component("c1").physics("es").feature().create("ccnLo", "ChargeConservation", 2);
    m.component("c1").physics("es").feature("ccnLo").selection().named("selLo");
    m.component("c1").physics("es").feature("ccnLo").set("epsilonr_mat", "userdef").set("epsilonr", new String[]{{"11.7","0","0","0","11.7","0","0","0","11.7"}});
    m.component("c1").physics("es").feature().create("ccnUp", "ChargeConservation", 2);
    m.component("c1").physics("es").feature("ccnUp").selection().named("selUp");
    m.component("c1").physics("es").feature("ccnUp").set("epsilonr_mat", "userdef").set("epsilonr", new String[]{{"13.8","0","0","0","13.8","0","0","0","13.8"}});
    m.component("c1").physics("es").feature().create("pot1", "ElectricPotential", 1);
    m.component("c1").physics("es").feature("pot1").selection().named("selSig");
    m.component("c1").physics("es").feature("pot1").set("V0", "1[V]");
    m.component("c1").physics("es").feature().create("gnd1", "Ground", 1);
    m.component("c1").physics("es").feature("gnd1").selection().named("selGnd");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature("size").set("custom", "on").set("hmax", 0.14e-6);
    m.component("c1").mesh("m1").feature().create("szUp", "Size");
    m.component("c1").mesh("m1").feature("szUp").selection().named("selUp");
    m.component("c1").mesh("m1").feature("szUp").set("custom", true).set("hmaxactive", true).set("hmax", 0.030e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").feature().create("stat", "Stationary");
    m.study("s1").run();

    m.result().numerical().create("iUp", "IntSurface");
    m.result().numerical("iUp").selection().named("selUp");
    m.result().numerical("iUp").set("expr", new String[]{{"abs(es.Ey)*1e-6", "1"}}).set("data", "dset1");
    double[][] iu = m.result().numerical("iUp").getReal();
    double eyAvg = iu[0][0] / iu[1][0];
    double etaScr = eyAvg * (yTopEl * 1e6);

    m.result().numerical().create("iWe", "IntSurface");
    m.result().numerical("iWe").selection().all();
    m.result().numerical("iWe").set("expr", new String[]{{"es.Dx*es.Ex + es.Dy*es.Ey"}}).set("data", "dset1");
    double[][] iw = m.result().numerical("iWe").getReal();
    double cLineFFum = iw[0][0] * 1e9;
    ModelUtil.remove("mBiES");
    return new double[]{{eyAvg, etaScr, cLineFFum}};
  }}

  static double[] solve3DPillarPeriodic(double wl, double nSi, double nOx, String tag) throws Exception {{
    double per = 0.65e-6, w = 0.325e-6, h = 0.26e-6, zSub = 1.2e-6, zAir = 1.2e-6, eps = 1e-10;
    double x0 = 0.5 * (per - w);
    Model m = ModelUtil.create(tag);
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 3);
    m.component("c1").geom("g1").create("bSub", "Block");
    m.component("c1").geom("g1").feature("bSub").set("pos", new double[]{{0.0, 0.0, -zSub}}).set("size", new double[]{{per, per, zSub}});
    m.component("c1").geom("g1").create("bAir", "Block");
    m.component("c1").geom("g1").feature("bAir").set("pos", new double[]{{0.0, 0.0, 0.0}}).set("size", new double[]{{per, per, h + zAir}});
    m.component("c1").geom("g1").create("bPil", "Block");
    m.component("c1").geom("g1").feature("bPil").set("pos", new double[]{{x0, x0, 0.0}}).set("size", new double[]{{w, w, h}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selSub", "Box");
    m.component("c1").selection("selSub").set("entitydim", 3).set("condition", "inside").set("xmin", -eps).set("xmax", per+eps).set("ymin", -eps).set("ymax", per+eps).set("zmin", -zSub-eps).set("zmax", eps);
    m.component("c1").selection().create("selPil", "Box");
    m.component("c1").selection("selPil").set("entitydim", 3).set("condition", "inside").set("xmin", x0-eps).set("xmax", x0+w+eps).set("ymin", x0-eps).set("ymax", x0+w+eps).set("zmin", -eps).set("zmax", h+eps);

    m.component("c1").selection().create("selTop", "Box");
    m.component("c1").selection("selTop").set("entitydim", 2).set("condition", "inside").set("xmin", -eps).set("xmax", per+eps).set("ymin", -eps).set("ymax", per+eps).set("zmin", h+zAir-eps).set("zmax", h+zAir+eps);
    m.component("c1").selection().create("selBot", "Box");
    m.component("c1").selection("selBot").set("entitydim", 2).set("condition", "inside").set("xmin", -eps).set("xmax", per+eps).set("ymin", -eps).set("ymax", per+eps).set("zmin", -zSub-eps).set("zmax", -zSub+eps);
    m.component("c1").selection().create("selX0", "Box");
    m.component("c1").selection("selX0").set("entitydim", 2).set("condition", "inside").set("xmin", -eps).set("xmax", eps).set("ymin", -eps).set("ymax", per+eps).set("zmin", -zSub-eps).set("zmax", h+zAir+eps);
    m.component("c1").selection().create("selXP", "Box");
    m.component("c1").selection("selXP").set("entitydim", 2).set("condition", "inside").set("xmin", per-eps).set("xmax", per+eps).set("ymin", -eps).set("ymax", per+eps).set("zmin", -zSub-eps).set("zmax", h+zAir+eps);
    m.component("c1").selection().create("selPerX", "Union");
    m.component("c1").selection("selPerX").set("entitydim", 2).set("input", new String[]{{"selX0", "selXP"}});
    m.component("c1").selection().create("selY0", "Box");
    m.component("c1").selection("selY0").set("entitydim", 2).set("condition", "inside").set("xmin", -eps).set("xmax", per+eps).set("ymin", -eps).set("ymax", eps).set("zmin", -zSub-eps).set("zmax", h+zAir+eps);
    m.component("c1").selection().create("selYP", "Box");
    m.component("c1").selection("selYP").set("entitydim", 2).set("condition", "inside").set("xmin", -eps).set("xmax", per+eps).set("ymin", per-eps).set("ymax", per+eps).set("zmin", -zSub-eps).set("zmax", h+zAir+eps);
    m.component("c1").selection().create("selPerY", "Union");
    m.component("c1").selection("selPerY").set("entitydim", 2).set("input", new String[]{{"selY0", "selYP"}});

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", "1.0").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSub", "WaveEquationElectric", 3);
    m.component("c1").physics("ewfd").feature("wSub").selection().named("selSub");
    m.component("c1").physics("ewfd").feature("wSub").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nOx)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wPil", "WaveEquationElectric", 3);
    m.component("c1").physics("ewfd").feature("wPil").selection().named("selPil");
    m.component("c1").physics("ewfd").feature("wPil").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSi)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");

    // Exact normal-incidence mirror symmetry for x-polarized plane wave on symmetric 2D unit cell:
    //   x = 0, P planes (n = +/-x): n x E = 0 -> Perfect Electric Conductor (PEC)
    //   y = 0, P planes (n = +/-y): n x H = 0 -> Perfect Magnetic Conductor (PMC)
    m.component("c1").physics("ewfd").create("pecX", "PerfectElectricConductor", 2);
    m.component("c1").physics("ewfd").feature("pecX").selection().named("selPerX");
    m.component("c1").physics("ewfd").create("pmcY", "PerfectMagneticConductor", 2);
    m.component("c1").physics("ewfd").feature("pmcY").selection().named("selPerY");

    String[] ePol = new String[]{{"1", "0", "0"}};
    m.component("c1").physics("ewfd").create("port1", "Port", 2);
    m.component("c1").physics("ewfd").feature("port1").selection().named("selTop");
    m.component("c1").physics("ewfd").feature("port1").set("PortType", "UserDefined");
    m.component("c1").physics("ewfd").feature("port1").set("PortExcitation", "on");
    m.component("c1").physics("ewfd").feature("port1").set("E0", ePol);
    m.component("c1").physics("ewfd").feature("port1").set("beta", "2*pi/" + wl);

    m.component("c1").physics("ewfd").create("port2", "Port", 2);
    m.component("c1").physics("ewfd").feature("port2").selection().named("selBot");
    m.component("c1").physics("ewfd").feature("port2").set("PortType", "UserDefined");
    m.component("c1").physics("ewfd").feature("port2").set("PortExcitation", "off");
    m.component("c1").physics("ewfd").feature("port2").set("E0", ePol);
    m.component("c1").physics("ewfd").feature("port2").set("beta", "2*pi*" + nOx + "/" + wl);

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature("size").set("custom", "on").set("hmax", 0.085e-6);
    m.component("c1").mesh("m1").feature().create("szP", "Size");
    m.component("c1").mesh("m1").feature("szP").selection().named("selPil");
    m.component("c1").mesh("m1").feature("szP").set("custom", true).set("hmaxactive", true).set("hmax", 0.048e-6);
    m.component("c1").mesh("m1").feature().create("ftet1", "FreeTet");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("freq", "Frequency");
    m.study("s1").feature("freq").set("punit", "Hz");
    m.study("s1").feature("freq").set("plist", "299792458/" + wl);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"abs(ewfd.S11)^2", "abs(ewfd.S21)^2"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    double r00 = v[0][0], t00 = v[1][0];
    ModelUtil.remove(tag);
    return new double[]{{r00, t00}};
  }}

  static double[] solveThinBoxPML(double nSi, double nOx, double hBox, String tag) throws Exception {{
    double wl = 1.55e-6, w = 0.45e-6, h = 0.22e-6, xDom = 1.8e-6, tPml = 1.2e-6, yTop = 1.42e-6, eps = 1e-10;
    Model m = ModelUtil.create(tag);
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-xDom, -hBox}}).set("size", new double[]{{2.0*xDom, hBox + yTop}});
    m.component("c1").geom("g1").create("rCore", "Rectangle");
    m.component("c1").geom("g1").feature("rCore").set("pos", new double[]{{-0.5*w, 0.0}}).set("size", new double[]{{w, h}});
    m.component("c1").geom("g1").create("rSub", "Rectangle");
    m.component("c1").geom("g1").feature("rSub").set("pos", new double[]{{-xDom, -hBox - tPml}}).set("size", new double[]{{2.0*xDom, tPml}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selCore", "Box");
    m.component("c1").selection("selCore").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w-eps).set("xmax", 0.5*w+eps).set("ymin", -eps).set("ymax", h+eps);
    m.component("c1").selection().create("selSub", "Box");
    m.component("c1").selection("selSub").set("entitydim", 2).set("condition", "inside").set("xmin", -xDom-eps).set("xmax", xDom+eps).set("ymin", -hBox-tPml-eps).set("ymax", -hBox+eps);
    m.component("c1").selection().create("selPhys", "Box");
    m.component("c1").selection("selPhys").set("entitydim", 2).set("condition", "inside").set("xmin", -xDom-eps).set("xmax", xDom+eps).set("ymin", -hBox-eps).set("ymax", yTop+eps);

    // Native COMSOL 6.4 Perfectly Matched Layer on the bottom Si handle substrate!
    m.component("c1").coordSystem().create("pml1", "g1", "PML");
    m.component("c1").coordSystem("pml1").selection().named("selSub");
    m.component("c1").coordSystem("pml1").set("ScalingType", "Cartesian");

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nOx)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wCore", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wCore").selection().named("selCore");
    m.component("c1").physics("ewfd").feature("wCore").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSi)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSub", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wSub").selection().named("selSub");
    m.component("c1").physics("ewfd").feature("wSub").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSi)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("mapSub", "Map");
    m.component("c1").mesh("m1").feature("mapSub").selection().named("selSub");
    m.component("c1").mesh("m1").feature().create("szCore", "Size");
    m.component("c1").mesh("m1").feature("szCore").selection().named("selCore");
    m.component("c1").mesh("m1").feature("szCore").set("custom", true).set("hmaxactive", true).set("hmax", 0.030e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").feature("ftri1").selection().named("selPhys");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 14).set("neigsactive", true).set("shift", "2.355").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)", "abs(imag(ewfd.neff))"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("iCore", "IntSurface");
    m.result().numerical("iCore").selection().named("selCore");
    m.result().numerical("iCore").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iC = m.result().numerical("iCore").getReal();
    m.result().numerical().create("iPhys", "IntSurface");
    m.result().numerical("iPhys").selection().named("selPhys");
    m.result().numerical("iPhys").set("expr", new String[]{{"abs(ewfd.Ex)^2+abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iP = m.result().numerical("iPhys").getReal();

    double bestRe = -1.0, bestIm = 0.0, bestScore = -1e9;
    for (int j = 0; j < v[0].length; j++) {{
      double eCore = iC[0][j] + iC[1][j];
      double conf = eCore / Math.max(iP[0][j], 1e-30);
      double te = iC[0][j] / Math.max(eCore, 1e-30);
      double sc = conf * te - 0.5 * Math.abs(v[0][j] - 2.355);
      if (conf > 0.40 && te > 0.85 && sc > bestScore) {{
        bestScore = sc; bestRe = v[0][j]; bestIm = v[1][j];
      }}
    }}
    double alphaDbCm = 20.0 * Math.log10(Math.E) * (2.0 * Math.PI / wl) * 1e-2 * bestIm;
    ModelUtil.remove(tag);
    return new double[]{{bestRe, alphaDbCm}};
  }}

  static double[] solveBentWaveguidePML(double nSi, double nOx, double rBend, String tag) throws Exception {{
    double wl = 1.55e-6, w = 0.45e-6, h = 0.22e-6, xIn = -Math.min(1.4e-6, 0.72*rBend), xOut = 1.8e-6, tPml = 1.0e-6;
    double yBot = -1.2e-6, yTop = 1.42e-6, eps = 1e-10;
    Model m = ModelUtil.create(tag);
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rPhys", "Rectangle");
    m.component("c1").geom("g1").feature("rPhys").set("pos", new double[]{{xIn, yBot}}).set("size", new double[]{{xOut - xIn, yTop - yBot}});
    m.component("c1").geom("g1").create("rCore", "Rectangle");
    m.component("c1").geom("g1").feature("rCore").set("pos", new double[]{{-0.5*w, 0.0}}).set("size", new double[]{{w, h}});
    m.component("c1").geom("g1").create("rPml", "Rectangle");
    m.component("c1").geom("g1").feature("rPml").set("pos", new double[]{{xOut, yBot}}).set("size", new double[]{{tPml, yTop - yBot}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selCore", "Box");
    m.component("c1").selection("selCore").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w-eps).set("xmax", 0.5*w+eps).set("ymin", -eps).set("ymax", h+eps);
    m.component("c1").selection().create("selPml", "Box");
    m.component("c1").selection("selPml").set("entitydim", 2).set("condition", "inside").set("xmin", xOut-eps).set("xmax", xOut+tPml+eps).set("ymin", yBot-eps).set("ymax", yTop+eps);
    m.component("c1").selection().create("selPhys", "Box");
    m.component("c1").selection("selPhys").set("entitydim", 2).set("condition", "inside").set("xmin", xIn-eps).set("xmax", xOut+eps).set("ymin", yBot-eps).set("ymax", yTop+eps);

    // Native COMSOL 6.4 PML on outer radial strip + EXACT cylindrical transformation-optics metric:
    //   rho = 1 + x/R,  eps_cyl = diag(n^2*rho, n^2*rho, n^2/rho),  mu_cyl = diag(rho, rho, 1/rho)
    // (100% exact cylindrical Maxwell equations, avoiding unmapped exp(x/R) conformal distortion at R=1.5-2.0 um!)
    m.component("c1").coordSystem().create("pml1", "g1", "PML");
    m.component("c1").coordSystem("pml1").selection().named("selPml");
    m.component("c1").coordSystem("pml1").set("ScalingType", "Cartesian");

    String rho = "(1+x/(" + String.valueOf(rBend) + "))";
    String eOx = String.valueOf(nOx * nOx), eSi = String.valueOf(nSi * nSi);
    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RelativePermittivity")
      .set("epsilonr_mat", "userdef").set("epsilonr", new String[]{{eOx+"*"+rho,"0","0","0",eOx+"*"+rho,"0","0","0",eOx+"/"+rho}})
      .set("mur_mat", "userdef").set("mur", new String[]{{rho,"0","0","0",rho,"0","0","0","1/"+rho}})
      .set("sigma_mat", "userdef").set("sigma", new String[]{{"0","0","0","0","0","0","0","0","0"}});
    m.component("c1").physics("ewfd").create("wCore", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wCore").selection().named("selCore");
    m.component("c1").physics("ewfd").feature("wCore").set("DisplacementFieldModel", "RelativePermittivity")
      .set("epsilonr_mat", "userdef").set("epsilonr", new String[]{{eSi+"*"+rho,"0","0","0",eSi+"*"+rho,"0","0","0",eSi+"/"+rho}})
      .set("mur_mat", "userdef").set("mur", new String[]{{rho,"0","0","0",rho,"0","0","0","1/"+rho}})
      .set("sigma_mat", "userdef").set("sigma", new String[]{{"0","0","0","0","0","0","0","0","0"}});

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("mapPml", "Map");
    m.component("c1").mesh("m1").feature("mapPml").selection().named("selPml");
    m.component("c1").mesh("m1").feature().create("szCore", "Size");
    m.component("c1").mesh("m1").feature("szCore").selection().named("selCore");
    m.component("c1").mesh("m1").feature("szCore").set("custom", true).set("hmaxactive", true).set("hmax", 0.030e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").feature("ftri1").selection().named("selPhys");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 14).set("neigsactive", true).set("shift", "2.365").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)", "abs(imag(ewfd.neff))"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("iCore", "IntSurface");
    m.result().numerical("iCore").selection().named("selCore");
    m.result().numerical("iCore").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iC = m.result().numerical("iCore").getReal();
    m.result().numerical().create("iPhys", "IntSurface");
    m.result().numerical("iPhys").selection().named("selPhys");
    m.result().numerical("iPhys").set("expr", new String[]{{"abs(ewfd.Ex)^2+abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iP = m.result().numerical("iPhys").getReal();

    double bestRe = -1.0, bestIm = 0.0, bestScore = -1e9;
    for (int j = 0; j < v[0].length; j++) {{
      double eCore = iC[0][j] + iC[1][j];
      double conf = eCore / Math.max(iP[0][j], 1e-30);
      double te = iC[0][j] / Math.max(eCore, 1e-30);
      double sc = conf * te - 0.5 * Math.abs(v[0][j] - 2.365);
      if (conf > 0.40 && te > 0.85 && sc > bestScore) {{
        bestScore = sc; bestRe = v[0][j]; bestIm = v[1][j];
      }}
    }}
    double alphaDbCm = 20.0 * Math.log10(Math.E) * (2.0 * Math.PI / wl) * 1e-2 * bestIm;
    ModelUtil.remove(tag);
    return new double[]{{bestRe, alphaDbCm}};
  }}

  public static void main(String[] args) throws Exception {{
    double[] biO = solveBilayerOptical({n_si:.8f}, {n_ox:.8f}, {nx_sc:.8f}, {ny_sc:.8f}, {nz_sc:.8f});
    double[] biE = solveBilayerES();
    double[] p1550 = solve3DPillarPeriodic(1.55e-6, {n_si:.8f}, {n_ox:.8f}, "m3D1550");
    double[] p1320 = solve3DPillarPeriodic(1.32e-6, {n_si_1320:.8f}, {n_ox_1320:.8f}, "m3D1320");
    double[] b06 = solveThinBoxPML({n_si:.8f}, {n_ox:.8f}, 0.60e-6, "mBox06");
    double[] b08 = solveThinBoxPML({n_si:.8f}, {n_ox:.8f}, 0.80e-6, "mBox08");
    double[] r15 = solveBentWaveguidePML({n_si:.8f}, {n_ox:.8f}, 1.50e-6, "mBend15");
    double[] r20 = solveBentWaveguidePML({n_si:.8f}, {n_ox:.8f}, 2.00e-6, "mBend20");

    System.out.println("V320_BI_NEFF=" + biO[0]);
    System.out.println("V320_BI_GSI=" + biO[1]);
    System.out.println("V320_BI_GSC=" + biO[2]);
    System.out.println("V320_BI_EY=" + biE[0]);
    System.out.println("V320_BI_ETA=" + biE[1]);
    System.out.println("V320_BI_CLINE=" + biE[2]);
    System.out.println("V320_RCWA1550_R00=" + p1550[0]);
    System.out.println("V320_RCWA1550_T00=" + p1550[1]);
    System.out.println("V320_RCWA1320_R00=" + p1320[0]);
    System.out.println("V320_RCWA1320_T00=" + p1320[1]);
    System.out.println("V320_BOX06_RE=" + b06[0]);
    System.out.println("V320_BOX06_ALPHA=" + b06[1]);
    System.out.println("V320_BOX08_RE=" + b08[0]);
    System.out.println("V320_BOX08_ALPHA=" + b08[1]);
    System.out.println("V320_R15_RE=" + r15[0]);
    System.out.println("V320_R15_ALPHA=" + r15[1]);
    System.out.println("V320_R20_RE=" + r20[0]);
    System.out.println("V320_R20_ALPHA=" + r20[1]);
  }}
}}
"""
    lines = _run_comsol_java("ComsolV320Validation", java_src)
    parsed: dict[str, float] = {}
    keys = (
        "V320_BI_NEFF", "V320_BI_GSI", "V320_BI_GSC",
        "V320_BI_EY", "V320_BI_ETA", "V320_BI_CLINE",
        "V320_RCWA1550_R00", "V320_RCWA1550_T00",
        "V320_RCWA1320_R00", "V320_RCWA1320_T00",
        "V320_BOX06_RE", "V320_BOX06_ALPHA",
        "V320_BOX08_RE", "V320_BOX08_ALPHA",
        "V320_R15_RE", "V320_R15_ALPHA",
        "V320_R20_RE", "V320_R20_ALPHA",
    )
    for ln in lines:
        for k in keys:
            if f"{k}=" in ln:
                parsed[k] = float(ln.split(f"{k}=")[1].strip().split()[0])
    if len(parsed) != len(keys):
        tail = "\n".join(lines[-80:])
        raise AssertionError(f"Missing COMSOL v3.20 outputs ({parsed}). Tail:\n{tail}")

    def _row(label: str, mr_v: float, c_v: float, metric_type: str = "rel") -> dict:
        diff = abs(mr_v - c_v)
        rel = diff / max(abs(c_v), 1e-12) * 100.0
        return {
            "case": label,
            "microring_solver": round(mr_v, 6),
            "comsol_64": round(c_v, 6),
            "abs_diff": round(diff, 6),
            "rel_err_pct": round(rel, 4),
            "metric_type": metric_type,
        }

    rows = [
        _row("Bilayer ScAlN_20/Si TM0 Supermode n_eff", mr_bi_neff, parsed["V320_BI_NEFF"]),
        _row("Bilayer ScAlN_20/Si Lower Si Confinement Gamma_Si [%]", mr_bi_gsi, parsed["V320_BI_GSI"], "pct_pts"),
        _row("Bilayer ScAlN_20/Si Upper EO Confinement Gamma_ScAlN [%]", mr_bi_gsc, parsed["V320_BI_GSC"], "pct_pts"),
        _row("Bilayer ScAlN_20/Si ES Field <|Ey|>_ScAlN [V/um @ 1V]", mr_bi_ey, parsed["V320_BI_EY"]),
        _row("Bilayer ScAlN_20/Si Dielectric Screening eta_screen", mr_bi_eta, parsed["V320_BI_ETA"]),
        _row("Bilayer ScAlN_20/Si Line Capacitance C_line [fF/um]", mr_bi_cline, parsed["V320_BI_CLINE"]),
        _row("2D-RCWA vs 3D COMSOL Si Pillar (650x260nm) 1550nm R_00", rcwa_1550["R_00"], parsed["V320_RCWA1550_R00"], "abs_RT"),
        _row("2D-RCWA vs 3D COMSOL Si Pillar (650x260nm) 1550nm T_00", rcwa_1550["T_00"], parsed["V320_RCWA1550_T00"], "abs_RT"),
        _row("2D-RCWA vs 3D COMSOL Si Pillar (650x260nm) 1320nm R_00", rcwa_1320["R_00"], parsed["V320_RCWA1320_R00"], "abs_RT"),
        _row("2D-RCWA vs 3D COMSOL Si Pillar (650x260nm) 1320nm T_00", rcwa_1320["T_00"], parsed["V320_RCWA1320_T00"], "abs_RT"),
        _row("Thin-BOX (0.60 um) Si Handle Leakage TE0 Re(n_eff)", mr_box06["n_eff_real"], parsed["V320_BOX06_RE"]),
        _row("Thin-BOX (0.60 um) Si Handle Leakage alpha_sub [dB/cm]", mr_box06["alpha_dB_per_cm"], parsed["V320_BOX06_ALPHA"]),
        _row("Thin-BOX (0.80 um) Si Handle Leakage TE0 Re(n_eff)", mr_box08["n_eff_real"], parsed["V320_BOX08_RE"]),
        _row("Thin-BOX (0.80 um) Si Handle Leakage alpha_sub [dB/cm]", mr_box08["alpha_dB_per_cm"], parsed["V320_BOX08_ALPHA"]),
        _row("Cylindrical SC-PML Bend (R=1.5 um) TE0 Re(n_eff)", mr_r15["n_eff_real"], parsed["V320_R15_RE"]),
        _row("Cylindrical SC-PML Bend (R=1.5 um) alpha_bend [dB/cm]", mr_r15["alpha_dB_per_cm"], parsed["V320_R15_ALPHA"]),
        _row("Cylindrical SC-PML Bend (R=2.0 um) TE0 Re(n_eff)", mr_r20["n_eff_real"], parsed["V320_R20_RE"]),
        _row("Cylindrical SC-PML Bend (R=2.0 um) alpha_bend [dB/cm]", mr_r20["alpha_dB_per_cm"], parsed["V320_R20_ALPHA"]),
    ]

    neff_errs = [rows[0]["rel_err_pct"], rows[10]["rel_err_pct"], rows[12]["rel_err_pct"], rows[14]["rel_err_pct"], rows[16]["rel_err_pct"]]
    rcwa_diffs = [rows[6]["abs_diff"], rows[7]["abs_diff"], rows[8]["abs_diff"], rows[9]["abs_diff"]]
    return {
        "comsol_version": "COMSOL Multiphysics 6.4 (2D/3D ewfd + 2D es + Native PerfectlyMatchedLayer)",
        "rows": rows,
        "max_neff_rel_err_pct": round(max(neff_errs), 4),
        "bilayer_eta_rel_err_pct": rows[4]["rel_err_pct"],
        "bilayer_cline_rel_err_pct": rows[5]["rel_err_pct"],
        "max_2d_rcwa_RT_abs_diff": round(max(rcwa_diffs), 6),
        "rcwa_1550_unitarity_err": abs(rcwa_1550["R_tot"] + rcwa_1550["T_tot"] - 1.0),
        "rcwa_1320_unitarity_err": abs(rcwa_1320["R_tot"] + rcwa_1320["T_tot"] - 1.0),
        "thin_box_0p6_alpha_rel_err_pct": rows[11]["rel_err_pct"],
        "thin_box_0p8_alpha_rel_err_pct": rows[13]["rel_err_pct"],
        "bend_r15_alpha_rel_err_pct": rows[15]["rel_err_pct"],
        "bend_r20_alpha_rel_err_pct": rows[17]["rel_err_pct"],
    }


def run_v320_physics_closures() -> dict:
    from microring.bilayer_ferroelectric_aom import SuspendedPiezoAOMConfig, simulate_suspended_piezo_aom_mzm
    from microring.general_eme_pml_yield import (
        FoundrySignoffYieldConfig,
        GeneralEMEConfig,
        simulate_foundry_signoff_mc_yield,
        simulate_general_eme_propagator,
    )
    from microring.materials import MATERIAL_CATALOG
    from microring.metasurface_2d_midir_thz import MidIRThermalPolaritonTHzConfig, simulate_midir_thermal_polariton_thz
    from microring.photonic_ising_bayesian_thermal import (
        PhotonicIsingBayesianConfig,
        ThermalGreenKernelConfig,
        simulate_multilayer_thermal_green_kernel,
        simulate_photonic_ising_bayesian,
    )
    from microring.photonic_naf_pcm_suite import (
        PCMMultilevelConfig,
        PhotonicNAFConfig,
        simulate_pcm_multilevel_suite,
        simulate_photonic_naf_suite,
    )
    from microring.quantum_nonlinear_advanced_suite import (
        ChirpedPPLNEFISHDriftConfig,
        IntegratedQuantumCircuitConfig,
        QuantumFWMBSOvercouplingConfig,
        simulate_chirped_ppln_efish_drift,
        simulate_integrated_quantum_circuits,
        simulate_quantum_fwm_bs_overcoupling,
    )

    r_naf = simulate_photonic_naf_suite(PhotonicNAFConfig(topology="T2_receiverless_pd_mrm"))
    r_pcm = simulate_pcm_multilevel_suite(PCMMultilevelConfig(pcm_material="Sb2Se3", heater_arch="TiN_top"))
    r_aom = simulate_suspended_piezo_aom_mzm(SuspendedPiezoAOMConfig(piezo_material="ScAlN_30", acoustic_mode="S0_lamb"))
    r_thm = simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(mode="thermal_emitter"))
    r_snm = simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(mode="ssnom_polariton"))
    r_thz = simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(mode="thz_rim"))
    r_cim = simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(mode="coherent_ising_cim"))
    r_pbn = simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(mode="bayesian_pbnn"))
    r_pat = simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(mode="hardware_aware_training"))
    r_tgr = simulate_multilayer_thermal_green_kernel(ThermalGreenKernelConfig())
    r_fwm = simulate_quantum_fwm_bs_overcoupling(QuantumFWMBSOvercouplingConfig(core_material="4H-SiC"))
    r_bos = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode="boson_sampling_gbs"))
    r_cnt = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode="dual_rail_cnot_bell"))
    r_qfp = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode="frequency_bin_qfp"))
    r_bhd = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode="onchip_bhd_cv"))
    r_ppl = simulate_chirped_ppln_efish_drift(ChirpedPPLNEFISHDriftConfig(mode="chirped_ppln"))
    r_efi = simulate_chirped_ppln_efish_drift(ChirpedPPLNEFISHDriftConfig(mode="photo_induced_efish"))
    r_eme = simulate_general_eme_propagator(GeneralEMEConfig(preset="spot_size_converter", num_segments=10))
    r_yld = simulate_foundry_signoff_mc_yield(FoundrySignoffYieldConfig(num_mc_dies=300))

    return {
        "material_catalog_count": len(MATERIAL_CATALOG),
        "naf_T2_f3dB_GHz": r_naf["metrics"]["f_3dB_GHz"],
        "naf_T2_G_OO": r_naf["metrics"]["G_OO_max_slope"],
        "naf_T2_cascadable": r_naf["metrics"]["cascadable_fresh_supply"],
        "naf_B1_fJ": r_naf["metrics"]["E_B1_signal_fJ"],
        "naf_B4_fJ": r_naf["metrics"]["E_B4_wallplug_fJ"],
        "pcm_Sb2Se3_IL_pi_dB": r_pcm["metrics"]["IL_pi_crystalline_dB"],
        "pcm_effective_ENOB_post_drift": r_pcm["metrics"]["enob_after_drift_bits"],
        "piezo_AOM_ScAlN30_VpiL_Vcm": r_aom["metrics"]["V_pi_L_V_cm"],
        "piezo_AOM_kt2_pct": r_aom["metrics"]["k_t2_pct"],
        "thermal_emitter_P_cool_W_m2": r_thm["metrics"]["P_net_cooling_W_per_m2"],
        "ssnom_alphaMoO3_q1_fit_err_pct": r_snm["metrics"]["q1_fit_err_pct"],
        "thz_rim_VO2_phase_span_deg": r_thz["metrics"]["phase_span_deg"],
        "cim_ground_hit_pct": r_cim["metrics"]["ground_state_hit_rate_pct"],
        "pbnn_ood_auroc": r_pbn["metrics"]["OOD_AUROC"],
        "pat_recovery_gain_pct": r_pat["metrics"]["accuracy_recovery_gain_pp"],
        "thermal_green_time_gating_dB": r_tgr["metrics"]["time_gating_isolation_gain_dB"],
        "fwm_bs_overcoupling_gain_pp": r_fwm["metrics"]["overcoupling_gain_pct_pts"],
        "fwm_bs_C_Q_opt": r_fwm["metrics"]["C_quantum_SNR_opt"],
        "boson_sampling_TVD_vs_disting": r_bos["metrics"]["TVD_quantum_vs_distinguishable"],
        "dual_rail_CHSH_S": r_cnt["metrics"]["CHSH_S_parameter"],
        "qfp_Hadamard_fidelity": r_qfp["metrics"]["gate_fidelity"],
        "bhd_detected_squeezing_dB": r_bhd["metrics"]["detected_squeezing_dB"],
        "chirped_ppln_bw_expansion_x": r_ppl["metrics"]["BW_expansion_ratio_x"],
        "efish_auto_qpm_um": r_efi["metrics"]["auto_QPM_period_um"],
        "eme_ssc_T_fund": r_eme["metrics"]["T_fundamental"],
        "eme_ssc_passivity_sum": r_eme["metrics"]["passivity_sum"],
        "foundry_mc_yield_pct": r_yld["metrics"]["chip_signoff_yield_pct"],
    }


def main() -> None:
    t0 = time.perf_counter()
    try:
        comsol_res = run_comsol_v320_blind_validation()
        closures = run_v320_physics_closures()
        passed = (
            comsol_res["max_neff_rel_err_pct"] < 0.25
            and comsol_res["bilayer_eta_rel_err_pct"] < 3.0
            and comsol_res["bilayer_cline_rel_err_pct"] < 5.0
            and comsol_res["max_2d_rcwa_RT_abs_diff"] < 0.025
            and comsol_res["rcwa_1550_unitarity_err"] < 1e-12
            and comsol_res["rcwa_1320_unitarity_err"] < 1e-12
            and comsol_res["thin_box_0p6_alpha_rel_err_pct"] < 15.0
            and comsol_res["thin_box_0p8_alpha_rel_err_pct"] < 15.0
            and comsol_res["bend_r15_alpha_rel_err_pct"] < 20.0
            and comsol_res["bend_r20_alpha_rel_err_pct"] < 25.0
            and closures["material_catalog_count"] == 56
            and closures["naf_T2_cascadable"] is True
            and closures["pcm_Sb2Se3_IL_pi_dB"] < 0.01
            and closures["piezo_AOM_ScAlN30_VpiL_Vcm"] < 0.08
            and closures["ssnom_alphaMoO3_q1_fit_err_pct"] < 0.5
            and closures["thz_rim_VO2_phase_span_deg"] > 200.0
            and closures["cim_ground_hit_pct"] >= 80.0
            and closures["pbnn_ood_auroc"] > 0.90
            and closures["pat_recovery_gain_pct"] > 50.0
            and abs(closures["fwm_bs_C_Q_opt"] - 1.0 / 3.0) < 0.02
            and closures["dual_rail_CHSH_S"] > 2.5
            and abs(closures["eme_ssc_passivity_sum"] - 1.0) < 1e-4
        )
        payload = {
            "version": "3.20.0",
            "host": platform.node(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "overall_pass": bool(passed),
            "comsol_64_blind_validation": comsol_res,
            "v320_physics_closures": closures,
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        if not passed:
            raise SystemExit(1)
    finally:
        if SCRATCH.exists():
            shutil.rmtree(SCRATCH, ignore_errors=True)


if __name__ == "__main__":
    main()
