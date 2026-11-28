"""Independent Commercial & Analytical Validation for MicroRing Studio v3.15.0:
  1. COMSOL Multiphysics 6.4 (`ewfd` 2D Mode Analysis):
     - Waveguide-Integrated `NbN` Hairpin SNSPD (`6 nm` thick, `2 × 100 nm` legs, `10 nm` SiO2 spacer on `220×500 nm` SOI):
       compares exact complex modal attenuation `alpha_SNSPD [dB/um]` & `n_eff`!
     - Heterogeneous `III-V-on-Si` Hybrid Active-Passive Waveguide (`InGaAsP` `210×2000 nm` mesa `n=3.36` bonded with `50 nm` SiO2
       over `220 nm` SOI at narrow `w_Si = 0.25 um` and wide `w_Si = 1.25 um`): compares `n_eff` & `Gamma_IIIV`!
  2. Ansys Lumerical 2026 R1 (`3D FDTD`, RTX 5090 GPU):
     - Blind `.GDS` import of MicroRing Studio's Generic 2D-FDFD `1×2` MMI Splitter (`2.4 × 4.70 um`, `220 nm` SOI):
       compares total 3D transmission & excess loss vs our live 2D TE-FDFD (`2.5D EIM`) engine!
  3. Blind Synthetic-Noise Lab Data Inversion, Optical LVS Fault Injection & Quantum Loss-Chain / Cryo Audits.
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

import gdstk
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

COMSOL_BIN = Path(r"C:\Program Files\COMSOL\COMSOL64\Multiphysics\bin\win64")
COMSOL_COMPILE = COMSOL_BIN / "comsolcompile.exe"
COMSOL_BATCH = COMSOL_BIN / "comsolbatch.exe"
LUMERICAL_PY = r"C:\Program Files\ANSYS Inc\v261\Lumerical\api\python"

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
SCRATCH = OUT_DIR / "_v315_val_scratch"
OUT_JSON = OUT_DIR / "v315_full_validation.json"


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
        cwd=str(SCRATCH), capture_output=True, text=True, timeout=480,
    )
    txt = lpath.read_text(encoding="utf-8", errors="ignore") if lpath.exists() else ""
    combined = (rb.stdout or "") + "\n" + (rb.stderr or "") + "\n" + txt
    if rb.returncode != 0:
        raise RuntimeError(f"comsolbatch failed:\n{combined[-1500:]}")
    return combined.splitlines()


def run_comsol_v315_snspd_and_iiiv() -> dict:
    from microring import (
        CryoSNSPDConfig,
        HeterogeneousIIIVConfig,
        simulate_cryo_photonics_and_snspd,
        simulate_heterogeneous_iiiv_taper,
    )
    from microring.materials import T_REF_K, get_material_fn

    mr_snspd = simulate_cryo_photonics_and_snspd(CryoSNSPDConfig(mode="waveguide_snspd", snspd_material="NbN"))["metrics"]
    mr_iiiv = simulate_heterogeneous_iiiv_taper(HeterogeneousIIIVConfig())["metrics"]

    n_si = float(get_material_fn("Si")(1.55e-6, T_REF_K).nx)
    n_sio2 = float(get_material_fn("SiO2")(1.55e-6, T_REF_K).nx)

    java_src = f"""
import com.comsol.model.*;
import com.comsol.model.util.*;

public class ComsolV315Validation {{

  static double[] solveSNSPD() throws Exception {{
    double wl = 1.55e-6, w = 0.50e-6, h = 0.22e-6, tSp = 0.010e-6, tNw = 0.006e-6, wNw = 0.100e-6, gNw = 0.120e-6, eps = 1e-11;
    double xLeg = 0.5 * (wNw + gNw);
    Model m = ModelUtil.create("snspd");
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-1.8e-6, -1.4e-6}}).set("size", new double[]{{3.6e-6, 3.2e-6}});
    m.component("c1").geom("g1").create("rSi", "Rectangle");
    m.component("c1").geom("g1").feature("rSi").set("pos", new double[]{{-0.5*w, 0.0}}).set("size", new double[]{{w, h}});
    m.component("c1").geom("g1").create("rL", "Rectangle");
    m.component("c1").geom("g1").feature("rL").set("pos", new double[]{{-xLeg - 0.5*wNw, h + tSp}}).set("size", new double[]{{wNw, tNw}});
    m.component("c1").geom("g1").create("rR", "Rectangle");
    m.component("c1").geom("g1").feature("rR").set("pos", new double[]{{+xLeg - 0.5*wNw, h + tSp}}).set("size", new double[]{{wNw, tNw}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selSi", "Box");
    m.component("c1").selection("selSi").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w-eps).set("xmax", 0.5*w+eps).set("ymin", -eps).set("ymax", h+eps);
    m.component("c1").selection().create("selNw", "Box");
    m.component("c1").selection("selNw").set("entitydim", 2).set("condition", "inside").set("xmin", -xLeg-0.5*wNw-eps).set("xmax", xLeg+0.5*wNw+eps).set("ymin", h+tSp-eps).set("ymax", h+tSp+tNw+eps);

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex").set("n_mat", "userdef").set("n", "{n_sio2:.8f}").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSi", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wSi").selection().named("selSi");
    m.component("c1").physics("ewfd").feature("wSi").set("DisplacementFieldModel", "RefractiveIndex").set("n_mat", "userdef").set("n", "{n_si:.8f}").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    // NbN at 1550 nm: n = 5.23, k = 5.82 (COMSOL exp(+iwt) convention uses n - i*k -> positive ki = 5.82!)
    m.component("c1").physics("ewfd").create("wNw", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wNw").selection().named("selNw");
    m.component("c1").physics("ewfd").feature("wNw").set("DisplacementFieldModel", "RefractiveIndex").set("n_mat", "userdef").set("n", "5.23").set("ki_mat", "userdef").set("ki", "5.82").set("mur_mat", "userdef").set("mur", "1");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("szSi", "Size");
    m.component("c1").mesh("m1").feature("szSi").selection().named("selSi");
    m.component("c1").mesh("m1").feature("szSi").set("custom", true).set("hmaxactive", true).set("hmax", 0.025e-6);
    m.component("c1").mesh("m1").feature().create("szNw", "Size");
    m.component("c1").mesh("m1").feature("szNw").selection().named("selNw");
    m.component("c1").mesh("m1").feature("szNw").set("custom", true).set("hmaxactive", true).set("hmax", 0.003e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", "2.48").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)", "abs(imag(ewfd.neff))"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("i1", "IntSurface");
    m.result().numerical("i1").selection().named("selSi");
    m.result().numerical("i1").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iv = m.result().numerical("i1").getReal();

    double bestN = -1.0, bestK = 0.0;
    for (int j = 0; j < v[0].length; j++) {{
      double te = iv[0][j] / Math.max(iv[0][j] + iv[1][j], 1e-30);
      if (te > 0.65 && v[0][j] > 2.0 && v[0][j] < 3.0 && v[0][j] > bestN) {{
        bestN = v[0][j];
        bestK = v[1][j];
      }}
    }}
    double alphaDbUm = (4.0 * Math.PI * bestK / wl) * (10.0 / Math.log(10.0)) * 1e-6;
    ModelUtil.remove("snspd");
    return new double[]{{bestN, alphaDbUm}};
  }}

  static double[] solveIIIV(String tag, double wSiUm) throws Exception {{
    double wl = 1.55e-6, wSi = wSiUm * 1e-6, hSi = 0.22e-6, hOx = 0.050e-6, w35 = 2.00e-6, h35 = 0.21e-6, eps = 1e-10;
    Model m = ModelUtil.create(tag);
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-2.4e-6, -1.5e-6}}).set("size", new double[]{{4.8e-6, 3.5e-6}});
    m.component("c1").geom("g1").create("rSi", "Rectangle");
    m.component("c1").geom("g1").feature("rSi").set("pos", new double[]{{-0.5*wSi, 0.0}}).set("size", new double[]{{wSi, hSi}});
    m.component("c1").geom("g1").create("r35", "Rectangle");
    m.component("c1").geom("g1").feature("r35").set("pos", new double[]{{-0.5*w35, hSi + hOx}}).set("size", new double[]{{w35, h35}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selSi", "Box");
    m.component("c1").selection("selSi").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*wSi-eps).set("xmax", 0.5*wSi+eps).set("ymin", -eps).set("ymax", hSi+eps);
    m.component("c1").selection().create("sel35", "Box");
    m.component("c1").selection("sel35").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w35-eps).set("xmax", 0.5*w35+eps).set("ymin", hSi+hOx-eps).set("ymax", hSi+hOx+h35+eps);

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex").set("n_mat", "userdef").set("n", "{n_sio2:.8f}").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSi", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wSi").selection().named("selSi");
    m.component("c1").physics("ewfd").feature("wSi").set("DisplacementFieldModel", "RefractiveIndex").set("n_mat", "userdef").set("n", "{n_si:.8f}").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("w35", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("w35").selection().named("sel35");
    m.component("c1").physics("ewfd").feature("w35").set("DisplacementFieldModel", "RefractiveIndex").set("n_mat", "userdef").set("n", "3.36").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz", "Size");
    m.component("c1").mesh("m1").feature("sz").selection().named("sel35");
    m.component("c1").mesh("m1").feature("sz").set("custom", true).set("hmaxactive", true).set("hmax", 0.035e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", "3.05").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("iAll", "IntSurface");
    m.result().numerical("iAll").selection().all();
    m.result().numerical("iAll").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2", "abs(ewfd.Ex)^2+abs(ewfd.Ey)^2+abs(ewfd.Ez)^2"}}).set("data", "dset1");
    double[][] iA = m.result().numerical("iAll").getReal();
    m.result().numerical().create("i35", "IntSurface");
    m.result().numerical("i35").selection().named("sel35");
    m.result().numerical("i35").set("expr", new String[]{{"abs(ewfd.Ex)^2+abs(ewfd.Ey)^2+abs(ewfd.Ez)^2"}}).set("data", "dset1");
    double[][] i35 = m.result().numerical("i35").getReal();

    double bestN = -1.0, bestG35 = 0.0;
    for (int j = 0; j < v[0].length; j++) {{
      double te = iA[0][j] / Math.max(iA[0][j] + iA[1][j], 1e-30);
      if (te > 0.65 && v[0][j] > bestN) {{
        bestN = v[0][j];
        bestG35 = 100.0 * i35[0][j] / Math.max(iA[2][j], 1e-30);
      }}
    }}
    ModelUtil.remove(tag);
    return new double[]{{bestN, bestG35}};
  }}

  public static void main(String[] args) throws Exception {{
    double[] sn = solveSNSPD();
    double[] hNar = solveIIIV("hNar", 0.25);
    double[] hWid = solveIIIV("hWid", 1.25);
    System.out.println("JSON_V315:" +
      "{{\\"snspd_neff\\":" + sn[0] + ",\\"snspd_alpha_dB_um\\":" + sn[1] +
      ",\\"iiiv_narrow_neff\\":" + hNar[0] + ",\\"iiiv_narrow_gamma_pct\\":" + hNar[1] +
      ",\\"iiiv_wide_neff\\":" + hWid[0] + ",\\"iiiv_wide_gamma_pct\\":" + hWid[1] + "}}");
  }}
}}
"""
    print("Running COMSOL 6.4 `ewfd` blind validation for NbN Waveguide SNSPD & Heterogeneous III-V-on-Si...")
    lines = _run_comsol_java("ComsolV315Validation", java_src)
    cm = {}
    for ln in lines:
        if "JSON_V315:" in ln:
            cm = json.loads(ln.split("JSON_V315:", 1)[1].strip())
    return {
        "nbn_waveguide_snspd": {
            "comsol_n_eff": round(cm["snspd_neff"], 5),
            "microring_n_eff": mr_snspd["n_eff_hybrid"],
            "comsol_alpha_dB_per_um": round(cm["snspd_alpha_dB_um"], 4),
            "microring_alpha_dB_per_um": mr_snspd["modal_absorption_dB_per_um"],
            "alpha_rel_err_pct": round(abs(mr_snspd["modal_absorption_dB_per_um"] - cm["snspd_alpha_dB_um"]) / max(cm["snspd_alpha_dB_um"], 1e-6) * 100.0, 2),
        },
        "heterogeneous_iiiv_on_si": {
            "narrow_Si_0p25um_comsol_neff": round(cm["iiiv_narrow_neff"], 5),
            "narrow_Si_0p25um_microring_neff": mr_iiiv["n_eff_at_narrow_Si"],
            "narrow_neff_err_pct": round(abs(mr_iiiv["n_eff_at_narrow_Si"] - cm["iiiv_narrow_neff"]) / cm["iiiv_narrow_neff"] * 100.0, 3),
            "narrow_comsol_gamma_IIIV_pct": round(cm["iiiv_narrow_gamma_pct"], 2),
            "narrow_microring_gamma_IIIV_pct": mr_iiiv["max_IIIV_confinement_pct"],
            "wide_Si_1p25um_comsol_neff": round(cm["iiiv_wide_neff"], 5),
            "wide_Si_1p25um_microring_neff": mr_iiiv["n_eff_at_wide_Si"],
            "wide_neff_err_pct": round(abs(mr_iiiv["n_eff_at_wide_Si"] - cm["iiiv_wide_neff"]) / cm["iiiv_wide_neff"] * 100.0, 3),
            "wide_comsol_gamma_IIIV_pct": round(cm["iiiv_wide_gamma_pct"], 2),
        },
    }


def run_lumerical_3d_fdtd_generic_mmi_blind_gds() -> dict:
    """Blind `.GDS` import of MicroRing Studio's Generic 2D-FDFD 1×2 MMI Splitter into Lumerical 2026 R1 3D FDTD (RTX 5090 GPU)."""
    from microring import Generic2DFDFDConfig, simulate_generic_2d_fdfd

    SCRATCH.mkdir(parents=True, exist_ok=True)
    mmi_gds = SCRATCH / "generic_fdfd_mmi_1x2.gds"
    mr_2d = simulate_generic_2d_fdfd(Generic2DFDFDConfig(structure="mmi_1x2", mmi_length_um=4.70, num_wavelengths=1, export_gds_path=str(mmi_gds)))["metrics"]

    sys.path.insert(0, LUMERICAL_PY)
    import lumapi  # type: ignore

    print("\nRunning Ansys Lumerical 2026 R1 3D FDTD (RTX 5090 GPU) blind .GDS validation of Generic 2D-FDFD 1x2 MMI...")
    fdtd = lumapi.FDTD(hide=True)
    try:
        fdtd.newproject()
        fdtd.gdsimport(str(mmi_gds), "FDFD_MMI_1X2", "1:0", "Si (Silicon) - Palik", 0.0, 0.22e-6)
        fdtd.addfdtd()
        fdtd.set("dimension", "3D")
        fdtd.set("x min", -2.2e-6); fdtd.set("x max", 6.9e-6)
        fdtd.set("y", 0.0); fdtd.set("y span", 4.6e-6)
        fdtd.set("z", 0.11e-6); fdtd.set("z span", 1.8e-6)
        fdtd.set("background index", 1.4440)
        fdtd.set("mesh accuracy", 3)
        fdtd.set("simulation time", 400e-15)

        fdtd.addmode()
        fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -1.8e-6); fdtd.set("y", 0.0); fdtd.set("y span", 1.8e-6)
        fdtd.set("z", 0.11e-6); fdtd.set("z span", 1.3e-6)
        fdtd.set("center wavelength", 1.55e-6); fdtd.set("wavelength span", 0.0)
        fdtd.set("mode selection", "fundamental TE mode")

        fdtd.addpower()
        fdtd.set("name", "out_tot")
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", 6.4e-6); fdtd.set("y", 0.0); fdtd.set("y span", 3.6e-6)
        fdtd.set("z", 0.11e-6); fdtd.set("z span", 1.3e-6)

        fsp = SCRATCH / "generic_mmi_3d.fsp"
        fdtd.save(str(fsp))
        fdtd.run("FDTD", "GPU")
        t_3d = float(np.real(fdtd.transmission("out_tot")))
        il_3d_db = -10.0 * math.log10(max(t_3d, 1e-6))
    finally:
        fdtd.close()

    return {
        "microring_2D_TE_FDFD_T_pct": mr_2d["total_transmission_pct"],
        "microring_2D_TE_FDFD_IL_dB": mr_2d["excess_loss_dB"],
        "lumerical_3D_FDTD_T_pct": round(t_3d * 100.0, 2),
        "lumerical_3D_FDTD_IL_dB": round(il_3d_db, 4),
        "IL_diff_dB": round(abs(mr_2d["excess_loss_dB"] - il_3d_db), 4),
    }


def run_lab_lvs_quantum_checks() -> dict:
    from microring import (
        LabInversionConfig,
        MPWFloorplanConfig,
        QuantumLossJitterConfig,
        simulate_chip_floorplan_or_optical_lvs,
        simulate_lab_data_inversion,
        simulate_quantum_loss_chain_and_comb_jitter,
    )
    vna = simulate_lab_data_inversion(LabInversionConfig(mode="vna_s2p_deembed"))
    sf = simulate_lab_data_inversion(LabInversionConfig(mode="sharkfin_fit"))
    tr = simulate_lab_data_inversion(LabInversionConfig(mode="transient_step_fit"))
    ql = simulate_quantum_loss_chain_and_comb_jitter(QuantumLossJitterConfig(mode="quantum_loss_chain"))["metrics"]
    jt = simulate_quantum_loss_chain_and_comb_jitter(QuantumLossJitterConfig(mode="microcomb_timing_jitter"))["metrics"]

    # Optical LVS deliberate fault injection: inject an illegal R = 2.0 um tight ring (< 5.0 um PDK limit)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    clean_gds = SCRATCH / "mpw_clean.gds"
    mpw = simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(mode="mpw_floorplan", export_gds_path=str(clean_gds)))["metrics"]
    lvs_clean = simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(mode="optical_lvs", gds_path=str(clean_gds), min_bend_radius_um=5.0))["metrics"]
    bad_gds = SCRATCH / "mpw_bad_bend.gds"
    lib = gdstk.read_gds(str(clean_gds))
    lib.top_level()[0].add(gdstk.ellipse((250.0, 250.0), 2.225, inner_radius=1.775, tolerance=0.01, layer=1))
    lib.write_gds(str(bad_gds))
    lvs_fault = simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(mode="optical_lvs", gds_path=str(bad_gds), min_bend_radius_um=5.0))["metrics"]

    return {
        "vna_s2p_Lwb_err_pct": round(abs(vna["metrics"]["extracted_L_wirebond_nH"] - 0.22) / 0.22 * 100.0, 2),
        "vna_s2p_Z0_err_pct": round(abs(vna["metrics"]["extracted_Z0_ohm"] - 48.5) / 48.5 * 100.0, 2),
        "sharkfin_Rth_err_pct": round(abs(sf["metrics"]["extracted_R_th_K_per_mW"] - 1.85) / 1.85 * 100.0, 2),
        "transient_tau1_err_pct": round(abs(tr["metrics"]["tau_fast_us"] - 4.5) / 4.5 * 100.0, 2),
        "mpw_post_fill_density_pct": mpw["post_fill_density_pct"],
        "optical_lvs_clean_pass": lvs_clean["optical_lvs_clean"],
        "optical_lvs_fault_caught": (not lvs_fault["optical_lvs_clean"]) and (lvs_fault["bend_radius_violations"] >= 1),
        "quantum_squeezing_measured_dB": ql["measured_squeezing_dB"],
        "microcomb_1MHz_PN_dBc_Hz": jt["phase_noise_1MHz_dBc_Hz"],
    }


def main() -> None:
    t0 = time.perf_counter()
    comsol_res = run_comsol_v315_snspd_and_iiiv()
    lum_res = run_lumerical_3d_fdtd_generic_mmi_blind_gds()
    sys_res = run_lab_lvs_quantum_checks()
    elapsed_s = time.perf_counter() - t0
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": platform.node(),
        "elapsed_s": round(elapsed_s, 1),
        "comsol_6_4": comsol_res,
        "lumerical_3d_fdtd_gpu_mmi_blind_gds": lum_res,
        "lab_lvs_quantum_audits": sys_res,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print("\n=== v3.15.0 INDEPENDENT COMMERCIAL & LAB VALIDATION SUMMARY ===")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
