r"""Independent Commercial & Analytical Validation for MicroRing Studio v3.18.0
(Multi-Material & Multi-Mechanism Integrated Frequency Comb Suite):

  1. COMSOL Multiphysics 6.4 (`ewfd` 2D Vector Mode Analysis — Blind Commercial Cross-Check):
     - `AlGaAsOI` (`400 x 680 nm`, 85 deg sidewall, `SiO2` clad) @ `1550 nm` (ultra-low 35 uW threshold comb)
     - `GaP-on-Insulator` (`350 x 720 nm`, 85 deg sidewall, `SiO2` clad) @ `1550 nm` (high-n2 + chi(2) comb)
     - `X-cut LiTaO3` (`600/250 x 1200 nm`, 85 deg sidewall, anisotropic tensor, `SiO2` clad) @ `1550 nm` (PhCR Platicon & PR-free benchmark)
     - Octave-Spanning `Si3N4` Pulley Coupler (`780 x 1550 nm` ring & `780 x 650 nm` bus, 87 deg sidewall) at BOTH
       `1550 nm` (Pump) AND `1000 nm` (Short Dispersive Wave) verifying exact ring/bus `n_eff` & pulley `Delta_n(lambda)`.
  2. Full First-Principles Physics Closure Audits across all 8 new `v3.18.0` comb engines + GNLSE AlGaAs fix.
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
SCRATCH = OUT_DIR / "_v318_val_scratch"
OUT_JSON = OUT_DIR / "v318_comb_validation.json"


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


def run_comsol_v318_comb_platforms() -> dict:
    from microring.eigenmode_solver import WaveguideCrossSectionSpec, solve_modes_fem
    from microring.materials import T_REF_K, get_material_fn

    def _mr_solve(mat: str, w_um: float, h_um: float, slab_um: float, sw_deg: float, wl_nm: float) -> float:
        cfn = get_material_fn(mat)
        clfn = get_material_fn("SiO2")
        sp = WaveguideCrossSectionSpec(
            w_bottom_um=w_um, h_film_um=h_um, h_slab_um=slab_um, sidewall_deg=sw_deg,
            core_material_fn=cfn, clad_material_fn=clfn, top_clad_material_fn=clfn,
            x_min_um=-max(2.4, 0.5 * w_um + 1.5), x_max_um=+max(2.4, 0.5 * w_um + 1.5),
            h_box_um=1.8, h_top_clad_um=1.8, temperature_k=T_REF_K,
        )
        ms = solve_modes_fem(sp, wl_nm * 1e-9, num_modes=4, core_mesh_res_um=0.045, element_order=2, export_grid=False)
        te = [m for m in ms if m.te_fraction >= 0.60] or list(ms)
        te.sort(key=lambda m: -float(np.real(m.n_eff)))
        return float(np.real(te[0].n_eff))

    # MicroRing Studio P2 2D-FEM solutions across all 7 comb cross-section points
    mr_algaas = _mr_solve("AlGaAs", 0.68, 0.40, 0.0, 85.0, 1550.0)
    mr_gap = _mr_solve("GaP", 0.72, 0.35, 0.0, 85.0, 1550.0)
    mr_lt = _mr_solve("LT_Xcut", 1.20, 0.60, 0.25, 85.0, 1550.0)
    mr_sin_ring_1550 = _mr_solve("Si3N4", 1.55, 0.78, 0.0, 87.0, 1550.0)
    mr_sin_ring_1000 = _mr_solve("Si3N4", 1.55, 0.78, 0.0, 87.0, 1000.0)
    mr_sin_bus_1550 = _mr_solve("Si3N4", 0.65, 0.78, 0.0, 87.0, 1550.0)
    mr_sin_bus_1000 = _mr_solve("Si3N4", 0.65, 0.78, 0.0, 87.0, 1000.0)

    # Exact refractive indices from MicroRing Studio's Sellmeier models for apples-to-apples COMSOL blind check
    sio2_1550 = float(get_material_fn("SiO2")(1.55e-6, T_REF_K).nx)
    sio2_1000 = float(get_material_fn("SiO2")(1.00e-6, T_REF_K).nx)
    algaas_1550 = get_material_fn("AlGaAs")(1.55e-6, T_REF_K)
    gap_1550 = get_material_fn("GaP")(1.55e-6, T_REF_K)
    lt_1550 = get_material_fn("LT_Xcut")(1.55e-6, T_REF_K)
    sin_1550 = get_material_fn("Si3N4")(1.55e-6, T_REF_K)
    sin_1000 = get_material_fn("Si3N4")(1.00e-6, T_REF_K)

    java_src = f"""
import com.comsol.model.*;
import com.comsol.model.util.*;

public class ComsolV318Validation {{

  static double solveStripTrap(String tag, double wBotUm, double hUm, double swDeg, double wlUm, double nClad, double nx, double ny, double nz, double shift) throws Exception {{
    double h = hUm * 1e-6, wl = wlUm * 1e-6, eps = 1e-10;
    double wb = 0.5 * wBotUm * 1e-6;
    double wt = wb - (h / Math.tan(Math.toRadians(swDeg)));
    double xDom = Math.max(2.4e-6, wb + 1.5e-6);
    Model m = ModelUtil.create(tag);
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-xDom, -1.8e-6}}).set("size", new double[]{{2.0*xDom, h + 3.6e-6}});
    m.component("c1").geom("g1").create("pCore", "Polygon");
    m.component("c1").geom("g1").feature("pCore").set("source", "table")
      .set("table", new double[][]{{{{-wb, 0.0}}, {{wb, 0.0}}, {{wt, h}}, {{-wt, h}}}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selC", "Box");
    m.component("c1").selection("selC").set("entitydim", 2).set("condition", "inside").set("xmin", -wb-eps).set("xmax", wb+eps).set("ymin", -eps).set("ymax", h+eps);

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nClad)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wC", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wC").selection().named("selC");
    m.component("c1").physics("ewfd").feature("wC").set("DisplacementFieldModel", "RelativePermittivity")
      .set("epsilonr_mat", "userdef")
      .set("epsilonr", new String[]{{String.valueOf(nx*nx), "0", "0", "0", String.valueOf(ny*ny), "0", "0", "0", String.valueOf(nz*nz)}})
      .set("mur_mat", "userdef").set("mur", "1").set("sigma_mat", "userdef").set("sigma", "0");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz", "Size");
    m.component("c1").mesh("m1").feature("sz").selection().named("selC");
    m.component("c1").mesh("m1").feature("sz").set("custom", true).set("hmaxactive", true).set("hmax", wlUm < 1.2 ? 0.036e-6 : 0.042e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", String.valueOf(shift)).set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("i1", "IntSurface");
    m.result().numerical("i1").selection().named("selC");
    m.result().numerical("i1").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iv = m.result().numerical("i1").getReal();

    double bestN = -1.0;
    for (int j = 0; j < v[0].length; j++) {{
      double te = iv[0][j] / Math.max(iv[0][j] + iv[1][j], 1e-30);
      if (te > 0.60 && v[0][j] > bestN) {{ bestN = v[0][j]; }}
    }}
    ModelUtil.remove(tag);
    return bestN;
  }}

  static double solveRibTrap(String tag, double wBotUm, double hUm, double hsUm, double swDeg, double wlUm, double nClad, double nx, double ny, double nz, double shift) throws Exception {{
    double h = hUm * 1e-6, hs = hsUm * 1e-6, wl = wlUm * 1e-6, eps = 1e-10;
    double wb = 0.5 * wBotUm * 1e-6;
    double wt = wb - ((h - hs) / Math.tan(Math.toRadians(swDeg)));
    double xDom = Math.max(2.4e-6, wb + 1.5e-6);
    Model m = ModelUtil.create(tag);
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-xDom, -1.8e-6}}).set("size", new double[]{{2.0*xDom, h + 3.6e-6}});
    m.component("c1").geom("g1").create("rSlab", "Rectangle");
    m.component("c1").geom("g1").feature("rSlab").set("pos", new double[]{{-xDom, 0.0}}).set("size", new double[]{{2.0*xDom, hs}});
    m.component("c1").geom("g1").create("pRib", "Polygon");
    m.component("c1").geom("g1").feature("pRib").set("source", "table")
      .set("table", new double[][]{{{{-wb, hs}}, {{wb, hs}}, {{wt, h}}, {{-wt, h}}}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selS", "Box");
    m.component("c1").selection("selS").set("entitydim", 2).set("condition", "inside").set("xmin", -xDom-eps).set("xmax", xDom+eps).set("ymin", -eps).set("ymax", hs+eps);
    m.component("c1").selection().create("selR", "Box");
    m.component("c1").selection("selR").set("entitydim", 2).set("condition", "inside").set("xmin", -wb-eps).set("xmax", wb+eps).set("ymin", hs-eps).set("ymax", h+eps);
    m.component("c1").selection().create("selCore", "Union");
    m.component("c1").selection("selCore").set("entitydim", 2).set("input", new String[]{{"selS", "selR"}});

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nClad)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wC", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wC").selection().named("selCore");
    m.component("c1").physics("ewfd").feature("wC").set("DisplacementFieldModel", "RelativePermittivity")
      .set("epsilonr_mat", "userdef")
      .set("epsilonr", new String[]{{String.valueOf(nx*nx), "0", "0", "0", String.valueOf(ny*ny), "0", "0", "0", String.valueOf(nz*nz)}})
      .set("mur_mat", "userdef").set("mur", "1").set("sigma_mat", "userdef").set("sigma", "0");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz", "Size");
    m.component("c1").mesh("m1").feature("sz").selection().named("selR");
    m.component("c1").mesh("m1").feature("sz").set("custom", true).set("hmaxactive", true).set("hmax", 0.042e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", String.valueOf(shift)).set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("i1", "IntSurface");
    m.result().numerical("i1").selection().named("selR");
    m.result().numerical("i1").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iv = m.result().numerical("i1").getReal();

    double bestN = -1.0;
    for (int j = 0; j < v[0].length; j++) {{
      double te = iv[0][j] / Math.max(iv[0][j] + iv[1][j], 1e-30);
      if (te > 0.60 && v[0][j] > bestN) {{ bestN = v[0][j]; }}
    }}
    ModelUtil.remove(tag);
    return bestN;
  }}

  public static void main(String[] args) throws Exception {{
    double nAlGaAs = solveStripTrap("m1", 0.68, 0.40, 85.0, 1.55, {sio2_1550:.8f}, {algaas_1550.nx:.8f}, {algaas_1550.ny:.8f}, {algaas_1550.nz:.8f}, {algaas_1550.nx:.6f});
    double nGaP = solveStripTrap("m2", 0.72, 0.35, 85.0, 1.55, {sio2_1550:.8f}, {gap_1550.nx:.8f}, {gap_1550.ny:.8f}, {gap_1550.nz:.8f}, {gap_1550.nx:.6f});
    double nLT = solveRibTrap("m3", 1.20, 0.60, 0.25, 85.0, 1.55, {sio2_1550:.8f}, {lt_1550.nx:.8f}, {lt_1550.ny:.8f}, {lt_1550.nz:.8f}, {lt_1550.nx:.6f});
    double nSiNR1550 = solveStripTrap("m4", 1.55, 0.78, 87.0, 1.55, {sio2_1550:.8f}, {sin_1550.nx:.8f}, {sin_1550.ny:.8f}, {sin_1550.nz:.8f}, {sin_1550.nx:.6f});
    double nSiNR1000 = solveStripTrap("m5", 1.55, 0.78, 87.0, 1.00, {sio2_1000:.8f}, {sin_1000.nx:.8f}, {sin_1000.ny:.8f}, {sin_1000.nz:.8f}, {sin_1000.nx:.6f});
    double nSiNB1550 = solveStripTrap("m6", 0.65, 0.78, 87.0, 1.55, {sio2_1550:.8f}, {sin_1550.nx:.8f}, {sin_1550.ny:.8f}, {sin_1550.nz:.8f}, {sin_1550.nx:.6f});
    double nSiNB1000 = solveStripTrap("m7", 0.65, 0.78, 87.0, 1.00, {sio2_1000:.8f}, {sin_1000.nx:.8f}, {sin_1000.ny:.8f}, {sin_1000.nz:.8f}, {sin_1000.nx:.6f});
    System.out.println("V318_ALGAAS_1550=" + nAlGaAs);
    System.out.println("V318_GAP_1550=" + nGaP);
    System.out.println("V318_LT_XCUT_1550=" + nLT);
    System.out.println("V318_SIN_RING_1550=" + nSiNR1550);
    System.out.println("V318_SIN_RING_1000=" + nSiNR1000);
    System.out.println("V318_SIN_BUS_1550=" + nSiNB1550);
    System.out.println("V318_SIN_BUS_1000=" + nSiNB1000);
  }}
}}
"""
    lines = _run_comsol_java("ComsolV318Validation", java_src)
    parsed: dict[str, float] = {}
    for ln in lines:
        for k in (
            "V318_ALGAAS_1550", "V318_GAP_1550", "V318_LT_XCUT_1550",
            "V318_SIN_RING_1550", "V318_SIN_RING_1000", "V318_SIN_BUS_1550", "V318_SIN_BUS_1000",
        ):
            if f"{k}=" in ln:
                parsed[k] = float(ln.split(f"{k}=")[1].strip().split()[0])
    assert len(parsed) == 7, f"Missing COMSOL outputs: {parsed}"

    def _entry(label: str, mr_v: float, c_v: float) -> dict:
        err = abs(mr_v - c_v) / max(abs(c_v), 1e-12) * 100.0
        return {"case": label, "microring_2dfem": round(mr_v, 6), "comsol_64_ewfd": round(c_v, 6), "rel_err_pct": round(err, 4)}

    rows = [
        _entry("AlGaAsOI 400x680nm 85deg @ 1550nm", mr_algaas, parsed["V318_ALGAAS_1550"]),
        _entry("GaP-OI 350x720nm 85deg @ 1550nm", mr_gap, parsed["V318_GAP_1550"]),
        _entry("X-Cut LiTaO3 600/250x1200nm 85deg @ 1550nm", mr_lt, parsed["V318_LT_XCUT_1550"]),
        _entry("Octave Si3N4 Ring 780x1550nm 87deg @ 1550nm", mr_sin_ring_1550, parsed["V318_SIN_RING_1550"]),
        _entry("Octave Si3N4 Ring 780x1550nm 87deg @ 1000nm", mr_sin_ring_1000, parsed["V318_SIN_RING_1000"]),
        _entry("Octave Si3N4 Pulley Bus 780x650nm 87deg @ 1550nm", mr_sin_bus_1550, parsed["V318_SIN_BUS_1550"]),
        _entry("Octave Si3N4 Pulley Bus 780x650nm 87deg @ 1000nm", mr_sin_bus_1000, parsed["V318_SIN_BUS_1000"]),
    ]
    dn_1550_mr = mr_sin_ring_1550 - mr_sin_bus_1550
    dn_1550_co = parsed["V318_SIN_RING_1550"] - parsed["V318_SIN_BUS_1550"]
    dn_1000_mr = mr_sin_ring_1000 - mr_sin_bus_1000
    dn_1000_co = parsed["V318_SIN_RING_1000"] - parsed["V318_SIN_BUS_1000"]
    rows.append(_entry("Pulley Ring-Bus Delta_n @ 1550nm", dn_1550_mr, dn_1550_co))
    rows.append(_entry("Pulley Ring-Bus Delta_n @ 1000nm", dn_1000_mr, dn_1000_co))
    max_err = max(r["rel_err_pct"] for r in rows)
    return {"solver": "COMSOL Multiphysics 6.4 (ewfd)", "cases": rows, "max_rel_err_pct": round(max_err, 4), "passed": max_err < 0.20}


def run_v318_physics_closure() -> dict:
    from microring.comb_engineering_suite import CombEngineeringConfig, simulate_comb_engineering_suite
    from microring.multi_mechanism_comb import MultiMechanismCombConfig, simulate_multi_mechanism_comb
    from microring.waveguide_nonlinear_gnlse import GNLSEConfig, simulate_gnlse_supercontinuum

    out = {}
    out["chi2_pockels"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="chi2_quadratic_comb", submode="pockels_soliton_dual_band", core_material="LN_Xcut"))["metrics"]
    out["chi2_cascaded"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="chi2_quadratic_comb", submode="cascaded_chi2_normal_disp", core_material="LN_Xcut"))["metrics"]
    out["eo_kerr_pin"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="eo_kerr_hybrid_comb", submode="eo_pinned_kerr_soliton", core_material="LN_Xcut"))["metrics"]
    out["pulse_sync"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="eo_kerr_hybrid_comb", submode="pulse_pumped_sync_comb", core_material="Si3N4"))["metrics"]
    out["phcr_platicon"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="phcr_bidirectional_comb", core_material="LT_Xcut", phcr_corrugation_nm=6.0))["metrics"]
    out["turnkey_sil"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="turnkey_sil_soliton", core_material="Si3N4"))["metrics"]
    out["raman_sic35"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="raman_brillouin_comb", submode="raman_kerr_competition", core_material="4H-SiC", ring_radius_um=35.0))["metrics"]
    out["sbs_comb"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="raman_brillouin_comb", submode="cascaded_sbs_comb", core_material="Si3N4", q_int=1e7, q_ext=1e7, pump_power_mw=60.0))["metrics"]
    out["mll_am"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="mode_locked_laser_comb", submode="passive_am_mll", mll_gain_platform="InP_MQW"))["metrics"]
    out["mll_fm"] = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="mode_locked_laser_comb", submode="fm_chirped_comb", mll_gain_platform="QD_on_Si"))["metrics"]
    out["octave_f2f"] = simulate_comb_engineering_suite(CombEngineeringConfig(mode="octave_f2f_pulley_comb", core_material="Si3N4"))["metrics"]
    out["bench_pr"] = simulate_comb_engineering_suite(CombEngineeringConfig(mode="material_comb_benchmark", submode="tfln_vs_litao3_pr"))["metrics"]
    out["bench_3pa"] = simulate_comb_engineering_suite(CombEngineeringConfig(mode="material_comb_benchmark", submode="algaas_3pa_thermal"))["metrics"]
    out["bench_pin"] = simulate_comb_engineering_suite(CombEngineeringConfig(mode="material_comb_benchmark", submode="si_pin_sweepout"))["metrics"]
    out["gnlse_algaas"] = simulate_gnlse_supercontinuum(GNLSEConfig(core_material="AlGaAs", film_height_um=0.40, waveguide_width_um=0.70, waveguide_length_mm=3.0, peak_power_w=12.0))["metrics"]
    return out


def main() -> None:
    t0 = time.perf_counter()
    report: dict = {
        "version": "3.18.0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.platform(),
    }
    try:
        if COMSOL_COMPILE.is_file() and COMSOL_BATCH.is_file():
            report["comsol_64_blind_validation"] = run_comsol_v318_comb_platforms()
        else:
            report["comsol_64_blind_validation"] = {"skipped": "COMSOL 6.4 not found"}
        report["v318_physics_closure"] = run_v318_physics_closure()
        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["comsol_64_blind_validation"], indent=2))
        print(f"Saved full validation report to {OUT_JSON} ({report['elapsed_s']} s)")
    finally:
        if SCRATCH.exists():
            shutil.rmtree(SCRATCH, ignore_errors=True)


if __name__ == "__main__":
    main()
