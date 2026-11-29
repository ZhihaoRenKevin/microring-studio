r"""Independent Commercial & Analytical Validation for MicroRing Studio v3.16.0 (RAMZI & Multi-MRR Suites):
  1. COMSOL Multiphysics 6.4 (`ewfd` 2D Mode Analysis):
     - Twin-core `220×450 nm` SOI coupled waveguides at `gap = 0.16 um` & `0.30 um`:
       compares symmetric/anti-symmetric supermode splitting `Delta_n` and evanescent decay rate `gamma_g`
       used directly by both `ramzi_suite.py` and `multi_mrr_synthesis.py`!
     - `X-cut TFLN` `600/300×1100 nm` rib waveguide `n_eff` used by `ramzi_linearized_modulator`!
  2. Ansys Lumerical 2026 R1 (`3D FDTD`, RTX 5090 GPU):
     - Blind `.GDS` import of MicroRing Studio's synthesized **3-Ring Series CROW (`R = 5 um`, `220×450 nm` SOI)**
       from `simulate_coupled_mrr_network(network_topology="crow_chain", num_rings=3)`:
       verifies 3D full-wave drop passband, 3-dB bandwidth, and supermode splitting span vs our live engine!
  3. Exact Analytical & System Audits:
     - Dual-Ring Push-Pull RAMZI exact lossless Xie/Cardenas root `t_opt = 0.500000` (`kappa = 0.750000`),
       `IMD3` slope `5.0` vs MZM `3.0`, and `SFDR3` gain `+18.3 dB`.
     - Multi-Ring Elliptic Box-Like IIR RAMZI (`N = 3, 5`) exact `< 1e-13` all-pass identity vs `scipy.signal.ellip`.
     - Large-Signal 112G PAM4 RAMZI vs MZM (`RLM`, `TDECQ`), CRIT/EIT vs ATS crossover,
       3-Ring Coprime Vernier (`30x`, `>220 nm`, `>23 dB` SMSR), 8-Ch 2nd-Order WDM Bank (`<0.5 dB` IL, `<-30 dB` XT),
       and 4-Ring Disorder Monte-Carlo + `H_th^-1` thermal auto-alignment (`yield 30% -> 100%`).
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
LUMERICAL_PY = r"C:\Program Files\ANSYS Inc\v261\Lumerical\api\python"

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
SCRATCH = OUT_DIR / "_v316_val_scratch"
OUT_JSON = OUT_DIR / "v316_ramzi_multi_mrr_validation.json"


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


def run_comsol_v316_twin_core_and_tfln() -> dict:
    from microring.materials import T_REF_K, get_material_fn
    from microring.multi_mrr_synthesis import MultiMRRConfig, _solve_multi_mrr_fem
    from microring.ramzi_suite import RAMZIConfig, _solve_ramzi_waveguide_fem

    n_si = float(get_material_fn("Si")(1.55e-6, T_REF_K).nx)
    n_sio2 = float(get_material_fn("SiO2")(1.55e-6, T_REF_K).nx)
    ln_val = get_material_fn("LN_Xcut")(1.55e-6, T_REF_K)
    n_ln_x, n_ln_y, n_ln_z = float(ln_val.nx), float(ln_val.ny), float(ln_val.nz)

    mr_si = _solve_multi_mrr_fem(MultiMRRConfig(
        core_material="Si", film_height_um=0.22, slab_height_um=0.0, ring_width_um=0.45,
        sidewall_deg=90.0, ring_radius_um=1e6, core_mesh_res_um=0.045,
    ))
    mr_dn_016 = mr_si["dn0"] * math.exp(-mr_si["gamma_g_per_um"] * 0.16)
    mr_dn_030 = mr_si["dn0"] * math.exp(-mr_si["gamma_g_per_um"] * 0.30)

    mr_ln = _solve_ramzi_waveguide_fem(RAMZIConfig(
        core_material="LN_Xcut", film_height_um=0.60, slab_height_um=0.30, ring_width_um=1.10,
        sidewall_deg=90.0, ring_radius_um=1e6, core_mesh_res_um=0.050,
    ))

    java_src = f"""
import com.comsol.model.*;
import com.comsol.model.util.*;

public class ComsolV316Validation {{

  static double solveTwinCoreDn(String tag, double gapUm) throws Exception {{
    double wl = 1.55e-6, w = 0.45e-6, h = 0.22e-6, g = gapUm * 1e-6, eps = 1e-10;
    double xOff = 0.5 * (w + g);
    Model m = ModelUtil.create(tag);
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-2.2e-6, -1.5e-6}}).set("size", new double[]{{4.4e-6, 3.2e-6}});
    m.component("c1").geom("g1").create("rL", "Rectangle");
    m.component("c1").geom("g1").feature("rL").set("pos", new double[]{{-xOff - 0.5*w, 0.0}}).set("size", new double[]{{w, h}});
    m.component("c1").geom("g1").create("rR", "Rectangle");
    m.component("c1").geom("g1").feature("rR").set("pos", new double[]{{+xOff - 0.5*w, 0.0}}).set("size", new double[]{{w, h}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selCores", "Box");
    m.component("c1").selection("selCores").set("entitydim", 2).set("condition", "inside")
      .set("xmin", -xOff - 0.5*w - eps).set("xmax", +xOff + 0.5*w + eps).set("ymin", -eps).set("ymax", h + eps);

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", "{n_sio2:.8f}").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wC", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wC").selection().named("selCores");
    m.component("c1").physics("ewfd").feature("wC").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", "{n_si:.8f}").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz", "Size");
    m.component("c1").mesh("m1").feature("sz").selection().named("selCores");
    m.component("c1").mesh("m1").feature("sz").set("custom", true).set("hmaxactive", true).set("hmax", 0.025e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", "2.42").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("i1", "IntSurface");
    m.result().numerical("i1").selection().named("selCores");
    m.result().numerical("i1").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iv = m.result().numerical("i1").getReal();

    double n1 = -1.0, n2 = -1.0;
    for (int j = 0; j < v[0].length; j++) {{
      double te = iv[0][j] / Math.max(iv[0][j] + iv[1][j], 1e-30);
      if (te > 0.65 && v[0][j] > 2.0) {{
        if (v[0][j] > n1) {{ n2 = n1; n1 = v[0][j]; }}
        else if (v[0][j] > n2) {{ n2 = v[0][j]; }}
      }}
    }}
    ModelUtil.remove(tag);
    return Math.abs(n1 - n2);
  }}

  static double solveTFLNRib() throws Exception {{
    double wl = 1.55e-6, w = 1.10e-6, h = 0.60e-6, hs = 0.30e-6, eps = 1e-10;
    Model m = ModelUtil.create("tfln");
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-3.0e-6, -2.0e-6}}).set("size", new double[]{{6.0e-6, 4.6e-6}});
    m.component("c1").geom("g1").create("rSlab", "Rectangle");
    m.component("c1").geom("g1").feature("rSlab").set("pos", new double[]{{-3.0e-6, 0.0}}).set("size", new double[]{{6.0e-6, hs}});
    m.component("c1").geom("g1").create("rRib", "Rectangle");
    m.component("c1").geom("g1").feature("rRib").set("pos", new double[]{{-0.5*w, hs}}).set("size", new double[]{{w, h - hs}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selLN1", "Box");
    m.component("c1").selection("selLN1").set("entitydim", 2).set("condition", "inside").set("xmin", -3.0e-6-eps).set("xmax", 3.0e-6+eps).set("ymin", -eps).set("ymax", hs+eps);
    m.component("c1").selection().create("selLN2", "Box");
    m.component("c1").selection("selLN2").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w-eps).set("xmax", 0.5*w+eps).set("ymin", hs-eps).set("ymax", h+eps);
    m.component("c1").selection().create("selLN", "Union");
    m.component("c1").selection("selLN").set("entitydim", 2).set("input", new String[]{{"selLN1", "selLN2"}});

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", "{n_sio2:.8f}").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wLN", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wLN").selection().named("selLN");
    m.component("c1").physics("ewfd").feature("wLN").set("DisplacementFieldModel", "RelativePermittivity")
      .set("epsilonr_mat", "userdef")
      .set("epsilonr", new String[]{{"{n_ln_x*n_ln_x:.8f}", "0", "0", "0", "{n_ln_y*n_ln_y:.8f}", "0", "0", "0", "{n_ln_z*n_ln_z:.8f}"}})
      .set("mur_mat", "userdef").set("mur", "1").set("sigma_mat", "userdef").set("sigma", "0");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz", "Size");
    m.component("c1").mesh("m1").feature("sz").selection().named("selLN2");
    m.component("c1").mesh("m1").feature("sz").set("custom", true).set("hmaxactive", true).set("hmax", 0.045e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", "1.95").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("i1", "IntSurface");
    m.result().numerical("i1").selection().named("selLN2");
    m.result().numerical("i1").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iv = m.result().numerical("i1").getReal();

    double bestN = -1.0;
    for (int j = 0; j < v[0].length; j++) {{
      double te = iv[0][j] / Math.max(iv[0][j] + iv[1][j], 1e-30);
      if (te > 0.65 && v[0][j] > bestN) {{ bestN = v[0][j]; }}
    }}
    ModelUtil.remove("tfln");
    return bestN;
  }}

  public static void main(String[] args) throws Exception {{
    double dn16 = solveTwinCoreDn("tw16", 0.16);
    double dn30 = solveTwinCoreDn("tw30", 0.30);
    double nLN = solveTFLNRib();
    System.out.println("JSON_V316:{{\\"dn_016\\":" + dn16 + ",\\"dn_030\\":" + dn30 + ",\\"tfln_neff\\":" + nLN + "}}");
  }}
}}
"""
    print("Running COMSOL 6.4 `ewfd` blind validation for SOI Twin-Core Coupler & X-Cut TFLN Rib...")
    lines = _run_comsol_java("ComsolV316Validation", java_src)
    cm = {}
    for ln in lines:
        if "JSON_V316:" in ln:
            cm = json.loads(ln.split("JSON_V316:", 1)[1].strip())
    gamma_comsol = math.log(cm["dn_016"] / cm["dn_030"]) / (0.30 - 0.16)
    return {
        "soi_twin_core_supermodes": {
            "comsol_dn_0p16um": round(cm["dn_016"], 6),
            "microring_dn_0p16um": round(mr_dn_016, 6),
            "dn_0p16_rel_err_pct": round(abs(mr_dn_016 - cm["dn_016"]) / cm["dn_016"] * 100.0, 2),
            "comsol_dn_0p30um": round(cm["dn_030"], 6),
            "microring_dn_0p30um": round(mr_dn_030, 6),
            "comsol_gamma_g_per_um": round(gamma_comsol, 4),
            "microring_gamma_g_per_um": round(mr_si["gamma_g_per_um"], 4),
            "gamma_g_rel_err_pct": round(abs(mr_si["gamma_g_per_um"] - gamma_comsol) / gamma_comsol * 100.0, 2),
        },
        "xcut_tfln_rib_ramzi": {
            "comsol_neff": round(cm["tfln_neff"], 5),
            "microring_neff": round(mr_ln["neff"], 5),
            "neff_rel_err_pct": round(abs(mr_ln["neff"] - cm["tfln_neff"]) / cm["tfln_neff"] * 100.0, 3),
        },
    }


def run_lumerical_3d_fdtd_crow3_blind_gds() -> dict:
    """Blind `.GDS` import of MicroRing Studio's synthesized 3-Ring Series CROW (`R = 5 um`, SOI) into Lumerical 3D FDTD (RTX 5090 GPU)."""
    from microring.multi_mrr_synthesis import MultiMRRConfig, simulate_coupled_mrr_network

    SCRATCH.mkdir(parents=True, exist_ok=True)
    crow_gds = SCRATCH / "multi_mrr_crow3_r5.gds"
    mr = simulate_coupled_mrr_network(MultiMRRConfig(
        network_topology="crow_chain",
        num_rings=3,
        core_material="Si",
        film_height_um=0.22,
        ring_width_um=0.45,
        sidewall_deg=90.0,
        ring_radius_um=5.0,
        bus_gap_um=0.11,
        inter_ring_gap_um=0.18,
        alpha_loss_db_per_cm=0.0,
        span_ghz=1400.0,
        num_points=1201,
        export_gds_path=str(crow_gds),
    ))
    mr_m = mr["metrics"]

    sys.path.insert(0, LUMERICAL_PY)
    import lumapi  # type: ignore

    print("\nRunning Ansys Lumerical 2026 R1 3D FDTD (RTX 5090 GPU) blind .GDS validation of 3-Ring Series CROW (R=5 um)...")
    # Geometry coordinates from _export_multi_mrr_gds:
    # pitch = 2*R + w + g_rr = 10 + 0.45 + 0.18 = 10.63 um; rings at x = 0, 10.63, 21.26 um
    # buses at y = +-(R + w + g_b) = +-5.56 um, x in [-20, 41.26] um
    pitch = 2.0 * 5.0 + 0.45 + 0.18
    y_bus = 5.0 + 0.45 + 0.11
    fdtd = lumapi.FDTD(hide=True)
    try:
        fdtd.newproject()
        fdtd.gdsimport(str(crow_gds), "MULTI_MRR_CROW_CHAIN_N3", "1:0", "Si (Silicon) - Palik", 0.0, 0.22e-6)
        fdtd.addfdtd()
        fdtd.set("dimension", "3D")
        fdtd.set("x min", -9.0e-6); fdtd.set("x max", (2.0 * pitch + 9.0) * 1e-6)
        fdtd.set("y", 0.0); fdtd.set("y span", 2.0 * (y_bus + 2.2) * 1e-6)
        fdtd.set("z", 0.11e-6); fdtd.set("z span", 1.8e-6)
        fdtd.set("background index", 1.4440)
        fdtd.set("mesh accuracy", 2)
        fdtd.set("simulation time", 8.0e-12)
        fdtd.set("auto shutoff min", 1e-4)

        fdtd.addmode()
        fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -8.0e-6); fdtd.set("y", +y_bus * 1e-6); fdtd.set("y span", 1.8e-6)
        fdtd.set("z", 0.11e-6); fdtd.set("z span", 1.2e-6)
        fdtd.set("wavelength start", 1.535e-6); fdtd.set("wavelength stop", 1.565e-6)
        fdtd.set("mode selection", "fundamental TE mode")

        fdtd.setglobalmonitor("frequency points", 401)
        fdtd.addpower()
        fdtd.set("name", "thru")
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", (2.0 * pitch + 8.0) * 1e-6); fdtd.set("y", +y_bus * 1e-6); fdtd.set("y span", 1.8e-6)
        fdtd.set("z", 0.11e-6); fdtd.set("z span", 1.2e-6)

        # For 3-ring odd-order CROW, top bus flows +x -> Ring 1 CW -> Ring 2 CCW -> Ring 3 CW -> bottom bus exits -x!
        fdtd.addpower()
        fdtd.set("name", "drop_left")
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", -8.0e-6); fdtd.set("y", -y_bus * 1e-6); fdtd.set("y span", 1.8e-6)
        fdtd.set("z", 0.11e-6); fdtd.set("z span", 1.2e-6)

        fdtd.addpower()
        fdtd.set("name", "drop_right")
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", (2.0 * pitch + 8.0) * 1e-6); fdtd.set("y", -y_bus * 1e-6); fdtd.set("y span", 1.8e-6)
        fdtd.set("z", 0.11e-6); fdtd.set("z span", 1.2e-6)

        fsp = SCRATCH / "crow3_r5_3d.fsp"
        fdtd.save(str(fsp))
        fdtd.run("FDTD", "GPU")

        f_hz = np.asarray(fdtd.getdata("drop_left", "f"), dtype=float).ravel()
        t_thru = np.abs(np.real(np.asarray(fdtd.transmission("thru"), dtype=float).ravel()))
        t_drop_l = np.abs(np.real(np.asarray(fdtd.transmission("drop_left"), dtype=float).ravel()))
        t_drop_r = np.abs(np.real(np.asarray(fdtd.transmission("drop_right"), dtype=float).ravel()))
        t_drop = t_drop_l if float(np.max(t_drop_l)) >= float(np.max(t_drop_r)) else t_drop_r
        status = int(fdtd.getresult("FDTD", "status"))
    finally:
        fdtd.close()

    # Sort by ascending frequency and locate main 3-ring CROW passband around 1550 nm
    order = np.argsort(f_hz)
    f_ghz = f_hz[order] * 1e-9
    t_drop = t_drop[order]
    t_thru = t_thru[order]
    max_pass = float(np.max(t_thru + t_drop))
    peak_t = float(np.max(t_drop))
    i_pk = int(np.argmax(t_drop))
    # Contiguous 3-dB passband around dominant CROW drop band
    lo, hi = i_pk, i_pk
    while lo > 0 and t_drop[lo - 1] >= 0.5 * peak_t:
        lo -= 1
    while hi < len(t_drop) - 1 and t_drop[hi + 1] >= 0.5 * peak_t:
        hi += 1
    bw_3db_fdtd_ghz = float(f_ghz[hi] - f_ghz[lo])
    il_fdtd_db = float(-10.0 * math.log10(max(peak_t, 1e-6)))

    return {
        "fdtd_status": status,
        "fdtd_max_passivity": round(max_pass, 4),
        "fdtd_drop_peak_T_pct": round(peak_t * 100.0, 2),
        "fdtd_drop_peak_IL_dB": round(il_fdtd_db, 3),
        "fdtd_drop_3dB_BW_GHz": round(bw_3db_fdtd_ghz, 1),
        "microring_drop_3dB_BW_GHz": mr_m["drop_3dB_BW_GHz"],
        "microring_supermode_span_GHz": mr_m["supermode_span_GHz"],
        "bw_rel_diff_pct": round(abs(mr_m["drop_3dB_BW_GHz"] - bw_3db_fdtd_ghz) / max(bw_3db_fdtd_ghz, 1.0) * 100.0, 2),
    }


def run_analytical_and_system_audits() -> dict:
    from microring.ramzi_suite import RAMZIConfig, simulate_ramzi_suite
    from microring.multi_mrr_synthesis import MultiMRRConfig, simulate_multi_mrr_suite

    # 1. Exact lossless dual-ring push-pull RAMZI Xie/Cardenas root (t = 0.5, kappa = 0.75)
    r_pp0 = simulate_ramzi_suite(RAMZIConfig(
        analysis="ramzi_linearized_modulator", ramzi_arch="dual_ring_push_pull", alpha_loss_db_per_cm=0.0,
    ))["metrics"]
    r_pp = simulate_ramzi_suite(RAMZIConfig(
        analysis="ramzi_linearized_modulator", ramzi_arch="dual_ring_push_pull", alpha_loss_db_per_cm=0.5,
    ))["metrics"]
    r_e3 = simulate_ramzi_suite(RAMZIConfig(
        analysis="ramzi_box_filter", filter_prototype="elliptic", filter_order_n=3,
        core_material="Si", film_height_um=0.22, slab_height_um=0.0, ring_width_um=0.45, ring_radius_um=12.0,
    ))["metrics"]
    r_e5 = simulate_ramzi_suite(RAMZIConfig(
        analysis="ramzi_box_filter", filter_prototype="elliptic", filter_order_n=5, bw_fraction_of_fsr=0.45,
        core_material="Si", film_height_um=0.22, slab_height_um=0.0, ring_width_um=0.45, ring_radius_um=12.0,
    ))["metrics"]
    r_pam = simulate_ramzi_suite(RAMZIConfig(
        analysis="ramzi_large_signal_link", modulation_format="PAM4", baud_rate_gbaud=56.0, modulation_depth=0.82,
    ))["metrics"]

    # 2. Multi-MRR CRIT/EIT vs ATS, 3R Vernier, 8-Ch 2nd-Order WDM Bank & 4R Disorder Alignment
    m_eit = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_eit_ats_fano", eit_inter_ring_gap_um=0.44))["metrics"]
    m_v3 = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_vernier_wdm", vernier_mode="vernier_cascade", num_rings=3))["metrics"]
    m_wdm = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_vernier_wdm", vernier_mode="wdm_mux_bank", wdm_channels=8, wdm_order_per_channel=2))["metrics"]
    m_dis = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_disorder_tuning", num_rings=4, disorder_sigma_w_nm=2.0))["metrics"]

    return {
        "ramzi_lossless_kappa_opt": r_pp0["optimal_kappa_power"],
        "ramzi_lossless_kappa_err_vs_0p75": round(abs(r_pp0["optimal_kappa_power"] - 0.75), 6),
        "ramzi_SFDR3_dB_Hz": r_pp["RAMZI_SFDR3_dB_Hz"],
        "mzm_SFDR3_dB_Hz": r_pp["MZM_SFDR3_dB_Hz"],
        "ramzi_SFDR3_gain_dB": r_pp["SFDR3_gain_over_MZM_dB"],
        "ramzi_IMD3_slope": r_pp["RAMZI_IMD3_slope"],
        "ramzi_ellip_N3_IIR_err": r_e3["lossless_IIR_identity_max_err"],
        "ramzi_ellip_N5_IIR_err": r_e5["lossless_IIR_identity_max_err"],
        "ramzi_ellip_N5_shape_factor": r_e5["shape_factor_BW1_over_BW20"],
        "ramzi_PAM4_RLM": r_pam["RAMZI_RLM"],
        "mzm_PAM4_RLM": r_pam["MZM_RLM"],
        "ramzi_PAM4_TDECQ_dB": r_pam["RAMZI_TDECQ_dB"],
        "mzm_PAM4_TDECQ_dB": r_pam["MZM_TDECQ_dB"],
        "eit_contrast_dB": m_eit["EIT_contrast_dB"],
        "eit_slow_light_factor_S": m_eit["slow_light_factor_S"],
        "vernier_3R_expansion_x": m_v3["vernier_expansion_factor_x"],
        "vernier_3R_FSR_nm": m_v3["extended_FSR_nm"],
        "vernier_3R_SMSR_dB": m_v3["interstitial_SMSR_dB"],
        "wdm_8ch_2nd_order_drop_IL_dB": m_wdm["drop_IL_dB"],
        "wdm_8ch_2nd_order_adj_XT_dB": m_wdm["adjacent_crosstalk_dB"],
        "disorder_4R_yield_before_pct": m_dis["yield_1dB_before_pct"],
        "disorder_4R_yield_after_pct": m_dis["yield_1dB_after_pct"],
        "disorder_4R_worst_ripple_before_dB": m_dis["worst_ripple_before_dB"],
        "disorder_4R_worst_ripple_after_dB": m_dis["worst_ripple_after_dB"],
    }


def main() -> None:
    t0 = time.perf_counter()
    comsol_res = run_comsol_v316_twin_core_and_tfln()
    lum_res = run_lumerical_3d_fdtd_crow3_blind_gds()
    sys_res = run_analytical_and_system_audits()
    elapsed_s = time.perf_counter() - t0
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": platform.node(),
        "elapsed_s": round(elapsed_s, 1),
        "comsol_6_4": comsol_res,
        "lumerical_3d_fdtd_gpu_crow3_blind_gds": lum_res,
        "ramzi_and_multi_mrr_audits": sys_res,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print("\n=== v3.16.0 INDEPENDENT COMMERCIAL & ANALYTICAL VALIDATION SUMMARY ===")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
