r"""Independent Commercial & Analytical Validation for MicroRing Studio v3.19.0
(SWG, 1D/2D PhC, Slot/Hybrid Plasmonic Waveguides, Strict 1D RCWA/Metalens,
Broadband Sagnac, Coherent DP-QAM, Time-Domain PIC Netlist & DML Laser Suite):

  1. COMSOL Multiphysics 6.4 (`ewfd` 2D Vector Mode Analysis & 2D Periodic Floquet Port — Blind Check):
     - Vertical Dual-Rail SOH Slot Waveguide (`Si 220x220 nm` rails, `100 nm` `n=1.65` slot, `TE0` @ `1550 nm`):
       blind cross-check of `n_eff` AND slot confinement `Gamma_slot (%)`.
     - Horizontal Slot Waveguide (`Si 110 nm / n=1.65 50 nm / Si 110 nm`, `w=450 nm`, `TM0` @ `1550 nm`):
       blind cross-check of `n_eff` AND slot confinement `Gamma_slot (%)`.
     - Au Hybrid Plasmonic Waveguide (`HPW`, Oulton 2008: `Au / 40 nm SiO2 / Si 220x400 nm`, `TM0` @ `1550 nm`):
       blind cross-check of complex `Re(n_eff)` AND `Im(n_eff)` (propagation loss `[dB/um]`) using identical complex `eps_Au`.
     - 1D Si Grating on SiO2 (`period=600 nm, h=220 nm, duty=0.50` @ `1550 nm`, normal incidence):
       blind cross-check of BOTH `TE` and `TM` zeroth-order `R0` and `T0` between MicroRing Studio 1D RCWA
       (Li inverse rule + Redheffer S-Matrix) and COMSOL 6.4 `ewfd` 2D Floquet Periodic Port!
  2. Full First-Principles Physics Closure Audits across all 12 new `v3.19.0` engines.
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
SCRATCH = OUT_DIR / "_v319_val_scratch"
OUT_JSON = OUT_DIR / "v319_nanophotonics_validation.json"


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
        raise RuntimeError(f"comsolbatch failed:\n{combined[-1800:]}")
    return combined.splitlines()


def run_comsol_v319_blind_validation() -> dict:
    from microring.materials import T_REF_K, get_material_fn
    from microring.slot_plasmonic_rcwa import (
        _au_drude_lorentz_eps,
        _make_graded_axis,
        _solve_1d_rcwa_single,
        _solve_multiregion_vector_fem,
    )

    wl_nm = 1550.0
    wl_m = wl_nm * 1e-9
    n_si = float(get_material_fn("Si")(wl_m, T_REF_K).nx)
    n_sio2 = float(get_material_fn("SiO2")(wl_m, T_REF_K).nx)
    n_slot = 1.65
    eps_au = _au_drude_lorentz_eps(wl_nm)  # Re < 0, Im > 0 in exp(-i*w*t) convention
    eps_au_re = float(np.real(eps_au))
    eps_au_im = float(np.imag(eps_au))  # positive!

    # ------------------------------------------------------------------
    # A. MicroRing Studio High-Order P2 (ElementTriN2*P2) Vector FEM
    # ------------------------------------------------------------------
    # 1. Vertical SOH Slot: two 220x220 nm Si rails + 100 nm n=1.65 slot in SiO2
    gap_v = 0.10e-6; wr_v = 0.22e-6; h_v = 0.22e-6
    x_in_v = 0.5 * gap_v; x_out_v = x_in_v + wr_v
    xs_v = _make_graded_axis([-1.8e-6, -x_out_v, -x_in_v, +x_in_v, +x_out_v, +1.8e-6], 0.022e-6, 0.14e-6, -x_out_v, +x_out_v)
    ys_v = _make_graded_axis([-1.4e-6, 0.0, h_v, h_v + 1.4e-6], 0.026e-6, 0.14e-6, 0.0, h_v)

    def _eps_vslot(xc, yc):
        ep = np.full_like(xc, n_sio2 ** 2, dtype=complex)
        iny = (yc >= 0.0) & (yc <= h_v)
        ep[iny & (np.abs(xc) >= x_in_v) & (np.abs(xc) <= x_out_v)] = n_si ** 2
        ep[iny & (np.abs(xc) < x_in_v)] = n_slot ** 2
        return ep

    res_v = _solve_multiregion_vector_fem(xs_v, ys_v, _eps_vslot, wl_m, n_guess=1.95, num_modes=5, want_pol="TE", element_order=2)
    mr_vslot_neff = float(np.real(res_v["n_eff"]))
    m_vslot = (np.abs(res_v["xc"]) < x_in_v) & (res_v["yc"] >= 0.0) & (res_v["yc"] <= h_v)
    w_v = np.real(res_v["eps"]) * res_v["e2"] * res_v["areas"]
    mr_vslot_gamma = 100.0 * float(np.sum(w_v[m_vslot]) / float(np.sum(w_v)))

    # 2. Horizontal Slot: w=450 nm, Si 110 nm / n=1.65 50 nm / Si 110 nm in SiO2 (TM0)
    w_h = 0.45e-6; h_bot = 0.11e-6; gap_h = 0.05e-6; h_tot = 2.0 * h_bot + gap_h
    xs_h = _make_graded_axis([-1.8e-6, -0.5 * w_h, +0.5 * w_h, +1.8e-6], 0.040e-6, 0.16e-6, -0.5 * w_h, +0.5 * w_h)
    ys_h = _make_graded_axis([-1.4e-6, 0.0, h_bot, h_bot + gap_h, h_tot, h_tot + 1.4e-6], 0.025e-6, 0.16e-6, 0.0, h_tot)

    def _eps_hslot(xc, yc):
        ep = np.full_like(xc, n_sio2 ** 2, dtype=complex)
        inx = np.abs(xc) <= 0.5 * w_h
        ep[inx & (((yc >= 0.0) & (yc <= h_bot)) | ((yc > h_bot + gap_h) & (yc <= h_tot)))] = n_si ** 2
        ep[inx & (yc > h_bot) & (yc <= h_bot + gap_h)] = n_slot ** 2
        return ep

    res_h = _solve_multiregion_vector_fem(xs_h, ys_h, _eps_hslot, wl_m, n_guess=1.80, num_modes=5, want_pol="TM", element_order=2)
    mr_hslot_neff = float(np.real(res_h["n_eff"]))
    m_hslot = (np.abs(res_h["xc"]) <= 0.5 * w_h) & (res_h["yc"] > h_bot) & (res_h["yc"] <= h_bot + gap_h)
    w_h_em = np.real(res_h["eps"]) * res_h["e2"] * res_h["areas"]
    mr_hslot_gamma = 100.0 * float(np.sum(w_h_em[m_hslot]) / float(np.sum(w_h_em)))

    # 3. Au Hybrid Plasmonic Waveguide (HPW): Si 400x220 nm / 40 nm SiO2 gap / 100 nm Au cap (TM0)
    w_p = 0.40e-6; h_p = 0.22e-6; gap_p = 0.04e-6; h_au = 0.10e-6
    xs_p = _make_graded_axis([-1.5e-6, -0.5 * w_p, +0.5 * w_p, +1.5e-6], 0.036e-6, 0.15e-6, -0.5 * w_p, +0.5 * w_p)
    ys_p = _make_graded_axis([-1.2e-6, 0.0, h_p, h_p + gap_p, h_p + gap_p + h_au, h_p + gap_p + h_au + 0.6e-6],
                             0.020e-6, 0.15e-6, 0.0, h_p + gap_p + h_au)

    def _eps_hpw(xc, yc):
        ep = np.full_like(xc, n_sio2 ** 2, dtype=complex)
        ep[(np.abs(xc) <= 0.5 * w_p) & (yc >= 0.0) & (yc <= h_p)] = n_si ** 2
        ep[(yc > h_p + gap_p) & (yc <= h_p + gap_p + h_au)] = eps_au
        return ep

    res_p = _solve_multiregion_vector_fem(xs_p, ys_p, _eps_hpw, wl_m, n_guess=2.25, num_modes=6, want_pol="TM", element_order=2)
    mr_hpw_re = float(np.real(res_p["n_eff"]))
    mr_hpw_im = abs(float(np.imag(res_p["n_eff"])))

    # 4. 1D RCWA Si Grating on SiO2 (period=600 nm, h=220 nm, duty=0.50 @ 1550 nm, TE & TM, N=25 orders!)
    rcwa_te = _solve_1d_rcwa_single(wl_m, 0.60e-6, 0.22e-6, 0.50, complex(n_si ** 2, 0.0), complex(1.0, 0.0), 1.0, n_sio2 ** 2, "TE", n_harm=12)
    rcwa_tm = _solve_1d_rcwa_single(wl_m, 0.60e-6, 0.22e-6, 0.50, complex(n_si ** 2, 0.0), complex(1.0, 0.0), 1.0, n_sio2 ** 2, "TM", n_harm=12)

    # ------------------------------------------------------------------
    # B. Independent Blind COMSOL Multiphysics 6.4 (`ewfd`) Java Batch
    # ------------------------------------------------------------------
    java_src = f"""
import com.comsol.model.*;
import com.comsol.model.util.*;

public class ComsolV319Validation {{

  static double[] solveVerticalSlot(double nSi, double nSiO2, double nSlot) throws Exception {{
    double wl = 1.55e-6, gap = 0.10e-6, wr = 0.22e-6, h = 0.22e-6, eps = 1e-10;
    double xIn = 0.5 * gap, xOut = xIn + wr, xDom = 1.8e-6;
    Model m = ModelUtil.create("mVSlot");
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-xDom, -1.4e-6}}).set("size", new double[]{{2.0*xDom, h + 2.8e-6}});
    m.component("c1").geom("g1").create("rL", "Rectangle");
    m.component("c1").geom("g1").feature("rL").set("pos", new double[]{{-xOut, 0.0}}).set("size", new double[]{{wr, h}});
    m.component("c1").geom("g1").create("rR", "Rectangle");
    m.component("c1").geom("g1").feature("rR").set("pos", new double[]{{xIn, 0.0}}).set("size", new double[]{{wr, h}});
    m.component("c1").geom("g1").create("rSlot", "Rectangle");
    m.component("c1").geom("g1").feature("rSlot").set("pos", new double[]{{-xIn, 0.0}}).set("size", new double[]{{gap, h}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selL", "Box");
    m.component("c1").selection("selL").set("entitydim", 2).set("condition", "inside").set("xmin", -xOut-eps).set("xmax", -xIn+eps).set("ymin", -eps).set("ymax", h+eps);
    m.component("c1").selection().create("selR", "Box");
    m.component("c1").selection("selR").set("entitydim", 2).set("condition", "inside").set("xmin", xIn-eps).set("xmax", xOut+eps).set("ymin", -eps).set("ymax", h+eps);
    m.component("c1").selection().create("selRails", "Union");
    m.component("c1").selection("selRails").set("entitydim", 2).set("input", new String[]{{"selL", "selR"}});
    m.component("c1").selection().create("selSlot", "Box");
    m.component("c1").selection("selSlot").set("entitydim", 2).set("condition", "inside").set("xmin", -xIn-eps).set("xmax", xIn+eps).set("ymin", -eps).set("ymax", h+eps);

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSiO2)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSi", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wSi").selection().named("selRails");
    m.component("c1").physics("ewfd").feature("wSi").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSi)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSlot", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wSlot").selection().named("selSlot");
    m.component("c1").physics("ewfd").feature("wSlot").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSlot)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz1", "Size");
    m.component("c1").mesh("m1").feature("sz1").selection().named("selRails");
    m.component("c1").mesh("m1").feature("sz1").set("custom", true).set("hmaxactive", true).set("hmax", 0.028e-6);
    m.component("c1").mesh("m1").feature().create("sz2", "Size");
    m.component("c1").mesh("m1").feature("sz2").selection().named("selSlot");
    m.component("c1").mesh("m1").feature("sz2").set("custom", true).set("hmaxactive", true).set("hmax", 0.020e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", "2.0").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("iSlot", "IntSurface");
    m.result().numerical("iSlot").selection().named("selSlot");
    m.result().numerical("iSlot").set("expr", new String[]{{"real(ewfd.Dx*conj(ewfd.Ex)+ewfd.Dy*conj(ewfd.Ey))", "abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iS = m.result().numerical("iSlot").getReal();
    m.result().numerical().create("iAll", "IntSurface");
    m.result().numerical("iAll").selection().all();
    m.result().numerical("iAll").set("expr", new String[]{{"real(ewfd.Dx*conj(ewfd.Ex)+ewfd.Dy*conj(ewfd.Ey))", "abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iA = m.result().numerical("iAll").getReal();

    double bestN = -1.0, bestG = 0.0;
    for (int j = 0; j < v[0].length; j++) {{
      double te = iA[1][j] / Math.max(iA[1][j] + iA[2][j], 1e-30);
      if (te > 0.60 && v[0][j] > bestN) {{ bestN = v[0][j]; bestG = 100.0 * iS[0][j] / Math.max(iA[0][j], 1e-30); }}
    }}
    ModelUtil.remove("mVSlot");
    return new double[]{{bestN, bestG}};
  }}

  static double[] solveHorizontalSlot(double nSi, double nSiO2, double nSlot) throws Exception {{
    double wl = 1.55e-6, w = 0.45e-6, hb = 0.11e-6, gap = 0.05e-6, ht = 2.0*hb + gap, eps = 1e-10;
    double xDom = 1.8e-6;
    Model m = ModelUtil.create("mHSlot");
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-xDom, -1.4e-6}}).set("size", new double[]{{2.0*xDom, ht + 2.8e-6}});
    m.component("c1").geom("g1").create("rBot", "Rectangle");
    m.component("c1").geom("g1").feature("rBot").set("pos", new double[]{{-0.5*w, 0.0}}).set("size", new double[]{{w, hb}});
    m.component("c1").geom("g1").create("rGap", "Rectangle");
    m.component("c1").geom("g1").feature("rGap").set("pos", new double[]{{-0.5*w, hb}}).set("size", new double[]{{w, gap}});
    m.component("c1").geom("g1").create("rTop", "Rectangle");
    m.component("c1").geom("g1").feature("rTop").set("pos", new double[]{{-0.5*w, hb+gap}}).set("size", new double[]{{w, hb}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selB", "Box");
    m.component("c1").selection("selB").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w-eps).set("xmax", 0.5*w+eps).set("ymin", -eps).set("ymax", hb+eps);
    m.component("c1").selection().create("selT", "Box");
    m.component("c1").selection("selT").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w-eps).set("xmax", 0.5*w+eps).set("ymin", hb+gap-eps).set("ymax", ht+eps);
    m.component("c1").selection().create("selSi", "Union");
    m.component("c1").selection("selSi").set("entitydim", 2).set("input", new String[]{{"selB", "selT"}});
    m.component("c1").selection().create("selGap", "Box");
    m.component("c1").selection("selGap").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w-eps).set("xmax", 0.5*w+eps).set("ymin", hb-eps).set("ymax", hb+gap+eps);

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSiO2)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSi", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wSi").selection().named("selSi");
    m.component("c1").physics("ewfd").feature("wSi").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSi)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wGap", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wGap").selection().named("selGap");
    m.component("c1").physics("ewfd").feature("wGap").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSlot)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz1", "Size");
    m.component("c1").mesh("m1").feature("sz1").selection().named("selSi");
    m.component("c1").mesh("m1").feature("sz1").set("custom", true).set("hmaxactive", true).set("hmax", 0.028e-6);
    m.component("c1").mesh("m1").feature().create("sz2", "Size");
    m.component("c1").mesh("m1").feature("sz2").selection().named("selGap");
    m.component("c1").mesh("m1").feature("sz2").set("custom", true).set("hmaxactive", true).set("hmax", 0.015e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", "1.9").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("iGap", "IntSurface");
    m.result().numerical("iGap").selection().named("selGap");
    m.result().numerical("iGap").set("expr", new String[]{{"real(ewfd.Dx*conj(ewfd.Ex)+ewfd.Dy*conj(ewfd.Ey))"}}).set("data", "dset1");
    double[][] iG = m.result().numerical("iGap").getReal();
    m.result().numerical().create("iAll", "IntSurface");
    m.result().numerical("iAll").selection().all();
    m.result().numerical("iAll").set("expr", new String[]{{"real(ewfd.Dx*conj(ewfd.Ex)+ewfd.Dy*conj(ewfd.Ey))", "abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iA = m.result().numerical("iAll").getReal();

    double bestN = -1.0, bestG = 0.0;
    for (int j = 0; j < v[0].length; j++) {{
      double tm = iA[2][j] / Math.max(iA[1][j] + iA[2][j], 1e-30);
      if (tm > 0.55 && v[0][j] > bestN) {{ bestN = v[0][j]; bestG = 100.0 * iG[0][j] / Math.max(iA[0][j], 1e-30); }}
    }}
    ModelUtil.remove("mHSlot");
    return new double[]{{bestN, bestG}};
  }}

  static double[] solveHPW(double nSi, double nSiO2, double epsAuRe, double epsAuIm) throws Exception {{
    double wl = 1.55e-6, w = 0.40e-6, h = 0.22e-6, gap = 0.04e-6, hAu = 0.10e-6, eps = 1e-10;
    double xDom = 1.5e-6;
    Model m = ModelUtil.create("mHPW");
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rClad", "Rectangle");
    m.component("c1").geom("g1").feature("rClad").set("pos", new double[]{{-xDom, -1.2e-6}}).set("size", new double[]{{2.0*xDom, h + gap + hAu + 1.8e-6}});
    m.component("c1").geom("g1").create("rSi", "Rectangle");
    m.component("c1").geom("g1").feature("rSi").set("pos", new double[]{{-0.5*w, 0.0}}).set("size", new double[]{{w, h}});
    m.component("c1").geom("g1").create("rAu", "Rectangle");
    m.component("c1").geom("g1").feature("rAu").set("pos", new double[]{{-xDom, h + gap}}).set("size", new double[]{{2.0*xDom, hAu}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selSi", "Box");
    m.component("c1").selection("selSi").set("entitydim", 2).set("condition", "inside").set("xmin", -0.5*w-eps).set("xmax", 0.5*w+eps).set("ymin", -eps).set("ymax", h+eps);
    m.component("c1").selection().create("selAu", "Box");
    m.component("c1").selection("selAu").set("entitydim", 2).set("condition", "inside").set("xmin", -xDom-eps).set("xmax", xDom+eps).set("ymin", h+gap-eps).set("ymax", h+gap+hAu+eps);

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSiO2)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSi", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wSi").selection().named("selSi");
    m.component("c1").physics("ewfd").feature("wSi").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSi)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    // COMSOL exp(+j*omega*t): passive lossy metal has eps = epsAuRe - j * abs(epsAuIm)
    String epsAuStr = String.valueOf(epsAuRe) + "-j*" + String.valueOf(Math.abs(epsAuIm));
    m.component("c1").physics("ewfd").create("wAu", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wAu").selection().named("selAu");
    m.component("c1").physics("ewfd").feature("wAu").set("DisplacementFieldModel", "RelativePermittivity")
      .set("epsilonr_mat", "userdef").set("epsilonr", new String[]{{epsAuStr, "0", "0", "0", epsAuStr, "0", "0", "0", epsAuStr}})
      .set("mur_mat", "userdef").set("mur", "1").set("sigma_mat", "userdef").set("sigma", "0");

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature().create("sz1", "Size");
    m.component("c1").mesh("m1").feature("sz1").selection().named("selSi");
    m.component("c1").mesh("m1").feature("sz1").set("custom", true).set("hmaxactive", true).set("hmax", 0.025e-6);
    m.component("c1").mesh("m1").feature().create("sz2", "Size");
    m.component("c1").mesh("m1").feature("sz2").selection().named("selAu");
    m.component("c1").mesh("m1").feature("sz2").set("custom", true).set("hmaxactive", true).set("hmax", 0.030e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("mode", "ModeAnalysis");
    m.study("s1").feature("mode").set("modeFreq", "299792458/" + wl).set("neigs", 6).set("neigsactive", true).set("shift", "2.25").set("shiftactive", true);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"real(ewfd.neff)", "abs(imag(ewfd.neff))"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    m.result().numerical().create("iAll", "IntSurface");
    m.result().numerical("iAll").selection().all();
    m.result().numerical("iAll").set("expr", new String[]{{"abs(ewfd.Ex)^2", "abs(ewfd.Ey)^2"}}).set("data", "dset1");
    double[][] iA = m.result().numerical("iAll").getReal();

    double bestRe = -1.0, bestIm = 0.0;
    for (int j = 0; j < v[0].length; j++) {{
      double tm = iA[1][j] / Math.max(iA[0][j] + iA[1][j], 1e-30);
      if (tm > 0.55 && v[0][j] > bestRe) {{ bestRe = v[0][j]; bestIm = v[1][j]; }}
    }}
    ModelUtil.remove("mHPW");
    return new double[]{{bestRe, bestIm}};
  }}

  static double[] solve1DGratingFloquet(double nSi, double nSiO2, boolean isTE) throws Exception {{
    double wl = 1.55e-6, per = 0.60e-6, h = 0.22e-6, wR = 0.30e-6, hAir = 2.0e-6, hSub = 2.0e-6, eps = 1e-10;
    String tag = isTE ? "mGrTE" : "mGrTM";
    Model m = ModelUtil.create(tag);
    m.component().create("c1", true);
    m.component("c1").geom().create("g1", 2);
    m.component("c1").geom("g1").create("rSub", "Rectangle");
    m.component("c1").geom("g1").feature("rSub").set("pos", new double[]{{0.0, -hSub}}).set("size", new double[]{{per, hSub}});
    m.component("c1").geom("g1").create("rAir", "Rectangle");
    m.component("c1").geom("g1").feature("rAir").set("pos", new double[]{{0.0, 0.0}}).set("size", new double[]{{per, h + hAir}});
    m.component("c1").geom("g1").create("rRidge", "Rectangle");
    m.component("c1").geom("g1").feature("rRidge").set("pos", new double[]{{0.5*(per - wR), 0.0}}).set("size", new double[]{{wR, h}});
    m.component("c1").geom("g1").run();

    m.component("c1").selection().create("selSub", "Box");
    m.component("c1").selection("selSub").set("entitydim", 2).set("condition", "inside").set("xmin", -eps).set("xmax", per+eps).set("ymin", -hSub-eps).set("ymax", eps);
    m.component("c1").selection().create("selRidge", "Box");
    m.component("c1").selection("selRidge").set("entitydim", 2).set("condition", "inside").set("xmin", 0.5*(per-wR)-eps).set("xmax", 0.5*(per+wR)+eps).set("ymin", -eps).set("ymax", h+eps);
    m.component("c1").selection().create("selTop", "Box");
    m.component("c1").selection("selTop").set("entitydim", 1).set("condition", "inside").set("xmin", -eps).set("xmax", per+eps).set("ymin", h+hAir-eps).set("ymax", h+hAir+eps);
    m.component("c1").selection().create("selBot", "Box");
    m.component("c1").selection("selBot").set("entitydim", 1).set("condition", "inside").set("xmin", -eps).set("xmax", per+eps).set("ymin", -hSub-eps).set("ymax", -hSub+eps);
    m.component("c1").selection().create("selLeft", "Box");
    m.component("c1").selection("selLeft").set("entitydim", 1).set("condition", "inside").set("xmin", -eps).set("xmax", eps).set("ymin", -hSub-eps).set("ymax", h+hAir+eps);
    m.component("c1").selection().create("selRight", "Box");
    m.component("c1").selection("selRight").set("entitydim", 1).set("condition", "inside").set("xmin", per-eps).set("xmax", per+eps).set("ymin", -hSub-eps).set("ymax", h+hAir+eps);
    m.component("c1").selection().create("selPer", "Union");
    m.component("c1").selection("selPer").set("entitydim", 1).set("input", new String[]{{"selLeft", "selRight"}});

    m.component("c1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "g1");
    m.component("c1").physics("ewfd").prop("components").set("components", isTE ? "outofplane" : "inplane");
    m.component("c1").physics("ewfd").feature("wee1").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", "1.0").set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wSub", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wSub").selection().named("selSub");
    m.component("c1").physics("ewfd").feature("wSub").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSiO2)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");
    m.component("c1").physics("ewfd").create("wRidge", "WaveEquationElectric", 2);
    m.component("c1").physics("ewfd").feature("wRidge").selection().named("selRidge");
    m.component("c1").physics("ewfd").feature("wRidge").set("DisplacementFieldModel", "RefractiveIndex")
      .set("n_mat", "userdef").set("n", String.valueOf(nSi)).set("ki_mat", "userdef").set("ki", "0").set("mur_mat", "userdef").set("mur", "1");

    // Periodic Continuity BC on left/right (exact Floquet k_x = 0 for normal incidence)
    m.component("c1").physics("ewfd").create("pc1", "PeriodicCondition", 1);
    m.component("c1").physics("ewfd").feature("pc1").selection().named("selPer");
    m.component("c1").physics("ewfd").feature("pc1").set("PeriodicType", "Continuity");

    // Port 1 (Top incidence, air) & Port 2 (Bottom transmission, SiO2)
    String[] ePol = isTE ? new String[]{{"0", "0", "1"}} : new String[]{{"1", "0", "0"}};
    m.component("c1").physics("ewfd").create("port1", "Port", 1);
    m.component("c1").physics("ewfd").feature("port1").selection().named("selTop");
    m.component("c1").physics("ewfd").feature("port1").set("PortType", "Periodic");
    m.component("c1").physics("ewfd").feature("port1").set("PortExcitation", "on");
    m.component("c1").physics("ewfd").feature("port1").set("E0", ePol);

    m.component("c1").physics("ewfd").create("port2", "Port", 1);
    m.component("c1").physics("ewfd").feature("port2").selection().named("selBot");
    m.component("c1").physics("ewfd").feature("port2").set("PortType", "Periodic");
    m.component("c1").physics("ewfd").feature("port2").set("PortExcitation", "off");
    m.component("c1").physics("ewfd").feature("port2").set("E0", ePol);

    m.component("c1").mesh().create("m1", "g1");
    m.component("c1").mesh("m1").feature("size").set("custom", "on").set("hmax", 0.030e-6);
    m.component("c1").mesh("m1").feature().create("sz2", "Size");
    m.component("c1").mesh("m1").feature("sz2").selection().named("selRidge");
    m.component("c1").mesh("m1").feature("sz2").set("custom", true).set("hmaxactive", true).set("hmax", 0.015e-6);
    m.component("c1").mesh("m1").feature().create("ftri1", "FreeTri");
    m.component("c1").mesh("m1").run();

    m.study().create("s1");
    m.study("s1").create("freq", "Frequency");
    m.study("s1").feature("freq").set("punit", "Hz");
    m.study("s1").feature("freq").set("plist", "299792458/" + wl);
    m.study("s1").run();

    m.result().numerical().create("g1", "EvalGlobal");
    m.result().numerical("g1").set("expr", new String[]{{"abs(ewfd.S11)^2", "abs(ewfd.S21)^2"}}).set("data", "dset1");
    double[][] v = m.result().numerical("g1").getReal();
    double r0 = v[0][0], t0 = v[1][0];
    ModelUtil.remove(tag);
    return new double[]{{r0, t0}};
  }}

  public static void main(String[] args) throws Exception {{
    double[] vs = solveVerticalSlot({n_si:.8f}, {n_sio2:.8f}, {n_slot:.6f});
    double[] hs = solveHorizontalSlot({n_si:.8f}, {n_sio2:.8f}, {n_slot:.6f});
    double[] hp = solveHPW({n_si:.8f}, {n_sio2:.8f}, {eps_au_re:.6f}, {eps_au_im:.6f});
    double[] gte = solve1DGratingFloquet({n_si:.8f}, {n_sio2:.8f}, true);
    double[] gtm = solve1DGratingFloquet({n_si:.8f}, {n_sio2:.8f}, false);
    System.out.println("V319_VSLOT_NEFF=" + vs[0]);
    System.out.println("V319_VSLOT_GAMMA=" + vs[1]);
    System.out.println("V319_HSLOT_NEFF=" + hs[0]);
    System.out.println("V319_HSLOT_GAMMA=" + hs[1]);
    System.out.println("V319_HPW_RE=" + hp[0]);
    System.out.println("V319_HPW_IM=" + hp[1]);
    System.out.println("V319_RCWA_TE_R0=" + gte[0]);
    System.out.println("V319_RCWA_TE_T0=" + gte[1]);
    System.out.println("V319_RCWA_TM_R0=" + gtm[0]);
    System.out.println("V319_RCWA_TM_T0=" + gtm[1]);
  }}
}}
"""
    lines = _run_comsol_java("ComsolV319Validation", java_src)
    parsed: dict[str, float] = {}
    keys = (
        "V319_VSLOT_NEFF", "V319_VSLOT_GAMMA",
        "V319_HSLOT_NEFF", "V319_HSLOT_GAMMA",
        "V319_HPW_RE", "V319_HPW_IM",
        "V319_RCWA_TE_R0", "V319_RCWA_TE_T0",
        "V319_RCWA_TM_R0", "V319_RCWA_TM_T0",
    )
    for ln in lines:
        for k in keys:
            if f"{k}=" in ln:
                parsed[k] = float(ln.split(f"{k}=")[1].strip().split()[0])
    if len(parsed) != len(keys):
        tail = "\n".join(lines[-80:])
        raise AssertionError(f"Missing COMSOL v3.19 outputs ({parsed}). COMSOL log tail:\n{tail}")

    def _row(label: str, mr_v: float, c_v: float, metric_type: str = "rel") -> dict:
        diff = abs(mr_v - c_v)
        rel = diff / max(abs(c_v), 1e-12) * 100.0
        return {
            "case": label,
            "microring_solver": round(mr_v, 6),
            "comsol_64_ewfd": round(c_v, 6),
            "abs_diff": round(diff, 6),
            "rel_err_pct": round(rel, 4),
            "metric_type": metric_type,
        }

    rows = [
        _row("Vertical SOH Slot (220/100/220 nm, n=1.65) TE0 n_eff", mr_vslot_neff, parsed["V319_VSLOT_NEFF"]),
        _row("Vertical SOH Slot TE0 Confinement Gamma_slot [%]", mr_vslot_gamma, parsed["V319_VSLOT_GAMMA"], "pct_pts"),
        _row("Horizontal Slot (110/50/110 nm, w=450 nm) TM0 n_eff", mr_hslot_neff, parsed["V319_HSLOT_NEFF"]),
        _row("Horizontal Slot TM0 Confinement Gamma_slot [%]", mr_hslot_gamma, parsed["V319_HSLOT_GAMMA"], "pct_pts"),
        _row("Au Hybrid Plasmonic WG (40 nm SiO2 gap) TM0 Re(n_eff)", mr_hpw_re, parsed["V319_HPW_RE"]),
        _row("Au Hybrid Plasmonic WG (40 nm SiO2 gap) TM0 Im(n_eff)", mr_hpw_im, parsed["V319_HPW_IM"]),
        _row("1D RCWA Si Grating (600x220 nm, f=0.5) TE R0", rcwa_te["R0"], parsed["V319_RCWA_TE_R0"], "abs_RT"),
        _row("1D RCWA Si Grating (600x220 nm, f=0.5) TE T0", rcwa_te["T0"], parsed["V319_RCWA_TE_T0"], "abs_RT"),
        _row("1D RCWA Si Grating (600x220 nm, f=0.5) TM R0", rcwa_tm["R0"], parsed["V319_RCWA_TM_R0"], "abs_RT"),
        _row("1D RCWA Si Grating (600x220 nm, f=0.5) TM T0", rcwa_tm["T0"], parsed["V319_RCWA_TM_T0"], "abs_RT"),
    ]
    neff_errs = [rows[0]["rel_err_pct"], rows[2]["rel_err_pct"], rows[4]["rel_err_pct"]]
    rcwa_diffs = [rows[6]["abs_diff"], rows[7]["abs_diff"], rows[8]["abs_diff"], rows[9]["abs_diff"]]
    return {
        "comsol_version": "COMSOL Multiphysics 6.4 (ewfd 2D Vector Mode + 2D Floquet Periodic Port)",
        "rows": rows,
        "max_neff_rel_err_pct": round(max(neff_errs), 4),
        "hpw_im_rel_err_pct": rows[5]["rel_err_pct"],
        "max_rcwa_RT_abs_diff": round(max(rcwa_diffs), 6),
        "rcwa_te_unitarity_err": abs(rcwa_te["energy_sum"] - 1.0),
        "rcwa_tm_unitarity_err": abs(rcwa_tm["energy_sum"] - 1.0),
        "comsol_te_unitarity_err": abs(parsed["V319_RCWA_TE_R0"] + parsed["V319_RCWA_TE_T0"] - 1.0),
        "comsol_tm_unitarity_err": abs(parsed["V319_RCWA_TM_R0"] + parsed["V319_RCWA_TM_T0"] - 1.0),
    }


def run_v319_physics_closures() -> dict:
    from microring.swg_photonics_suite import SWGSuiteConfig, simulate_swg_photonics_suite
    from microring.phc_nanocavity_suite import PhCNanocavityConfig, simulate_phc_nanocavity_suite
    from microring.slot_plasmonic_rcwa import SlotPlasmonicRCWAConfig, simulate_slot_plasmonic_rcwa
    from microring.coherent_td_dml_suite import CoherentTDDMLConfig, simulate_coherent_td_dml_suite

    r_dc = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_broadband_dc_mmi", submode="swg_dc"))
    r_mmi = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_broadband_dc_mmi", submode="swg_mmi"))
    r_pbs = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_broadband_dc_mmi", submode="swg_pbs"))
    r_tr = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_trapezoidal_bend_mrr"))
    r_1d = simulate_phc_nanocavity_suite(PhCNanocavityConfig(mode="phc_1d_nanobeam_cavity", submode="dielectric_mode"))
    r_2d = simulate_phc_nanocavity_suite(PhCNanocavityConfig(mode="phc_2d_pwe_bands_cavity", submode="l3_purcell_cavity"))
    r_vh = simulate_phc_nanocavity_suite(PhCNanocavityConfig(mode="phc_valley_hall_topological"))
    r_ml = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(mode="rcwa_metasurface_metalens", submode="metalens_design"))
    r_sg = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(mode="sagnac_loop_and_codegen", submode="sagnac_folded_cavity"))
    r_coh = simulate_coherent_td_dml_suite(CoherentTDDMLConfig(mode="coherent_dp_qam_link", submode="dp_16qam"))
    r_td = simulate_coherent_td_dml_suite(CoherentTDDMLConfig(mode="pic_time_domain_netlist", submode="snp_blackbox_import"))
    r_dml = simulate_coherent_td_dml_suite(CoherentTDDMLConfig(mode="dml_laser_dynamics", submode="small_signal_rin"))

    return {
        "swg_dc_bw_gain_x": r_dc["metrics"]["bandwidth_gain_x"],
        "swg_mmi_footprint_cut_x": r_mmi["metrics"]["footprint_compression_x"],
        "swg_mmi_bw_gain_x": r_mmi["metrics"]["bandwidth_gain_x"],
        "swg_pbs_PER_TE_dB": r_pbs["metrics"]["PER_TE_at_1550_dB"],
        "swg_pbs_PER_TM_dB": r_pbs["metrics"]["PER_TM_at_1550_dB"],
        "swg_trapezoidal_loss_cut_x": r_tr["metrics"]["bend_loss_reduction_x"],
        "swg_mrr_Q_boost_x": r_tr["metrics"]["SWG_MRR_Q_boost_x"],
        "phc_1d_Q_rad": r_1d["metrics"]["Q_radiation"],
        "phc_1d_Purcell_Fp": r_1d["metrics"]["Purcell_factor_Fp"],
        "phc_2d_TE_bandgap_pct": r_2d["metrics"]["TE_bandgap_ratio_pct"],
        "phc_2d_L3_Akahane_Q_boost_x": r_2d["metrics"]["Akahane_Q_boost_x"],
        "phc_vh_C6_Dirac_err": r_vh["metrics"]["C6_Dirac_degeneracy_err"],
        "phc_vh_delta_Cv": r_vh["metrics"]["domain_wall_delta_Cv"],
        "phc_vh_Zbeng_gain_dB": r_vh["metrics"]["topological_protection_gain_dB"],
        "metalens_focusing_eff_pct": r_ml["metrics"]["focusing_efficiency_pct"],
        "metalens_Strehl": r_ml["metrics"]["Strehl_ratio"],
        "sagnac_folded_vpi_gain_x": r_sg["metrics"]["v_pi_folding_gain_x"],
        "coherent_dp16qam_SD_FEC_pass": r_coh["metrics"]["passes_SD_FEC_2p0e2"],
        "td_netlist_passivity_sigma": r_td["metrics"]["max_passivity_sigma"],
        "td_netlist_snp_loaded": r_td["metrics"]["snp_blackbox_loaded"],
        "dml_fR_GHz": r_dml["metrics"]["relaxation_osc_fR_GHz"],
        "dml_3dB_BW_GHz": r_dml["metrics"]["small_signal_3dB_BW_GHz"],
        "dml_RIN_low_dBc_Hz": r_dml["metrics"]["RIN_low_freq_dBc_Hz"],
    }


def main() -> None:
    t0 = time.perf_counter()
    try:
        comsol_res = run_comsol_v319_blind_validation()
        closures = run_v319_physics_closures()
        passed = (
            comsol_res["max_neff_rel_err_pct"] < 0.25
            and comsol_res["hpw_im_rel_err_pct"] < 3.0
            and comsol_res["max_rcwa_RT_abs_diff"] < 0.015
            and comsol_res["rcwa_te_unitarity_err"] < 1e-10
            and comsol_res["rcwa_tm_unitarity_err"] < 1e-10
            and closures["swg_dc_bw_gain_x"] > 3.0
            and closures["swg_trapezoidal_loss_cut_x"] > 3.0
            and closures["phc_2d_L3_Akahane_Q_boost_x"] > 5.0
            and closures["phc_vh_delta_Cv"] == 1.0
            and closures["coherent_dp16qam_SD_FEC_pass"]
            and closures["td_netlist_passivity_sigma"] <= 1.0001
            and closures["dml_3dB_BW_GHz"] > 15.0
        )
        payload = {
            "version": "3.19.0",
            "host": platform.node(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "overall_pass": bool(passed),
            "comsol_64_blind_validation": comsol_res,
            "v319_physics_closures": closures,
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
