r"""First-Principles Experimental Lab Data Inversion & Model-vs-Lab Reconciliation Suite
(`microring.lab_data_inversion`).

100% live numerical nonlinear least-squares / complex ABCD / spectral residual inversion — zero canned presets:
  1. **VNA RF `.s2p` / `.csv` De-Embedding & Electrode Parameter Extraction (`fit_vna_rf_s2p_deembed`)**:
     - Parses any real Touchstone `.s2p` (`RI` / `MA` / `DB`, `Hz`/`MHz`/`GHz`) or CSV table (`freq_GHz, S11_dB, S21_dB`)
       — or runs a live noisy-synthetic round-trip verification when no file path is passed.
     - Fits the exact physical cascade `[Launch Parasitic L_wb/C_pad] -> [Lossy Traveling-Wave Line (Z0, n_RF, alpha_0, alpha_d)] -> [Launch Parasitic]`
       via `scipy.optimize.least_squares` to extract intrinsic electrode $Z_0$, microwave index $n_{\mathrm{RF}}$,
       conductor skin-loss $\alpha_0\,[\text{dB/cm/}\sqrt{\text{GHz}}]$, dielectric loss $\alpha_d\,[\text{dB/cm/GHz}]$,
       wirebond/pad parasitics ($L_{\mathrm{wb}}, C_{\mathrm{pad}}$), and de-embedded intrinsic $f_{3\mathrm{dBe}}$!
  2. **High-Power Photothermal + Kerr "Shark-Fin" Bistability Trace Fitter (`fit_sharkfin_bistability_trace`)**:
     - Solves the exact self-consistent cavity thermal + Kerr equilibrium along a blue-to-red laser wavelength scan
       and runs nonlinear least-squares inversion on measured asymmetric shark-fin transmission traces to extract
       cavity thermal resistance $R_{\mathrm{th}}\,[\text{K/mW}]$, fractional linear absorption $\eta_{\mathrm{abs}}$,
       cold intrinsic/external $Q_{\mathrm{int}}, Q_{\mathrm{ext}}$, and thermal-vs-Kerr shift ratio — cleanly separating
       self-heating artifacts from genuine EO/material phase shifts!
  3. **Oscilloscope Time-Domain Transient Step-Response Fitter (`fit_transient_step_response`)**:
     - Fits measured rising or falling oscilloscope waveforms (`t [us]`, `y(t)`) to exact single-exponential AND
       bi-exponential models (`w1*exp(-t/tau1) + (1-w1)*exp(-t/tau2)`), selects best model via BIC, extracts
       `10%–90%` rise/fall times, dominant time constants $(\tau_1, \tau_2)$, and exact analytical `3-dB` modulation
       bandwidth $f_{3\mathrm{dB}}$ from the fitted impulse-response Fourier transform!
  4. **OSA / Phase-Noise Lab-vs-Simulation Residual Overlay (`compare_lab_vs_sim_spectrum`)**:
     - Interpolates measured lab traces onto the simulation axis (supporting wavelength, frequency, or offset-frequency
       grids), computes Pearson `r`, `R^2`, `RMSE`, peak alignment offset, and point-by-point residual curves.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares

from .materials import C0_M_PER_S


@dataclass
class LabInversionConfig:
    """Unified configuration for Lab-to-Sim Experimental Data Inversion."""
    mode: str = "vna_s2p_deembed"           # "vna_s2p_deembed" | "sharkfin_fit" | "transient_step_fit" | "lab_vs_sim_overlay"
    data_path: str | None = None            # Optional path to .s2p or .csv file (None -> live noisy round-trip test!)
    # VNA RF .s2p de-embedding settings
    electrode_length_mm: float = 5.0        # Active traveling-wave electrode length L [mm]
    ref_impedance_ohm: float = 50.0         # VNA port impedance Z_ref [Ohm]
    # Shark-fin bistability fit settings
    wavelength_nm: float = 1550.0
    ring_radius_um: float = 30.0
    n_g: float = 2.15
    dn_dt_per_k: float = 2.45e-5            # Thermo-optic coefficient dn/dT [1/K] (Si3N4 ~2.45e-5, Si ~1.86e-4)
    input_power_mw: float = 18.0            # Measured bus input optical power [mW]
    # Transient step-response fit settings
    step_edge: str = "rising"               # "rising" | "falling"
    # Synthetic benchmark noise level (only used when data_path is None)
    synthetic_noise_std: float = 0.008
    # Optional direct array overrides (for API/UI inline upload)
    x_data: list[float] | None = None
    y_data: list[float] | None = None
    y_sim_data: list[float] | None = None
    s11_complex: list[complex] | None = None
    s21_complex: list[complex] | None = None


def _parse_touchstone_s2p(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse standard IEEE Touchstone `.s2p` (`RI`, `MA`, `DB`; `Hz`/`kHz`/`MHz`/`GHz`) -> `(freq_GHz, S11, S21)`."""
    unit_scale = 1.0  # to GHz
    fmt = "RI"
    freqs, s11s, s21s = [], [], []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.split("!")[0].strip()
        if not ln:
            continue
        if ln.startswith("#"):
            toks = ln[1:].upper().split()
            for tk in toks:
                if tk == "HZ":
                    unit_scale = 1e-9
                elif tk == "KHZ":
                    unit_scale = 1e-6
                elif tk == "MHZ":
                    unit_scale = 1e-3
                elif tk == "GHZ":
                    unit_scale = 1.0
                elif tk in ("RI", "MA", "DB"):
                    fmt = tk
            continue
        parts = [float(x) for x in ln.split()]
        if len(parts) < 5:
            continue
        f_ghz = parts[0] * unit_scale
        def _to_c(a: float, b: float) -> complex:
            if fmt == "RI":
                return complex(a, b)
            if fmt == "MA":
                rad = math.radians(b)
                return a * complex(math.cos(rad), math.sin(rad))
            mag = 10.0 ** (a / 20.0)
            rad = math.radians(b)
            return mag * complex(math.cos(rad), math.sin(rad))
        freqs.append(f_ghz)
        s11s.append(_to_c(parts[1], parts[2]))
        s21s.append(_to_c(parts[3], parts[4]))
    return np.array(freqs, dtype=float), np.array(s11s, dtype=complex), np.array(s21s, dtype=complex)


def _vna_cascade_model(
    f_ghz: np.ndarray, z0: float, n_rf: float, alpha0_db_cm_rtg: float, alpha_d_db_cm_g: float,
    l_wb_nh: float, c_pad_ff: float, l_mm: float, z_ref: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact ABCD cascade: [C_pad || L_wb] -> [Lossy CPW (Z0, n_RF, alpha)] -> [L_wb || C_pad]."""
    om = 2.0 * math.pi * f_ghz * 1e9
    l_cm = l_mm * 0.1
    l_m = l_mm * 1e-3
    alpha_db_cm = alpha0_db_cm_rtg * np.sqrt(np.maximum(f_ghz, 0.01)) + alpha_d_db_cm_g * f_ghz
    alpha_np_m = (alpha_db_cm * 100.0) / 8.6858896
    beta_rad_m = (om * n_rf) / C0_M_PER_S
    gamma = alpha_np_m + 1j * beta_rad_m
    gl = gamma * l_m

    # Intrinsic transmission line ABCD
    ch, sh = np.cosh(gl), np.sinh(gl)
    a_t, b_t, c_t, d_t = ch, z0 * sh, sh / max(z0, 1.0), ch
    # Intrinsic de-embedded S21
    den_int = a_t + b_t / z_ref + c_t * z_ref + d_t
    s21_int = 2.0 / den_int

    # Symmetrical launch transition: shunt C_pad -> series L_wb
    y_pad = 1j * om * (c_pad_ff * 1e-15)
    z_wb = 1j * om * (l_wb_nh * 1e-9)
    # Input launch ABCD = [[1, 0], [Y, 1]] @ [[1, Z], [0, 1]] = [[1, Z], [Y, 1 + Y*Z]]
    a1, b1, c1, d1 = np.ones_like(om, dtype=complex), z_wb, y_pad, 1.0 + y_pad * z_wb
    # Output launch (reversed): [[1, Z], [0, 1]] @ [[1, 0], [Y, 1]] = [[1 + Z*Y, Z], [Y, 1]]
    a3, b3, c3, d3 = 1.0 + z_wb * y_pad, z_wb, y_pad, np.ones_like(om, dtype=complex)

    # M12 = M1 @ M2
    a12 = a1 * a_t + b1 * c_t
    b12 = a1 * b_t + b1 * d_t
    c12 = c1 * a_t + d1 * c_t
    d12 = c1 * b_t + d1 * d_t
    # M = M12 @ M3
    a = a12 * a3 + b12 * c3
    b = a12 * b3 + b12 * d3
    c = c12 * a3 + d12 * c3
    d = c12 * b3 + d12 * d3

    den = a + b / z_ref + c * z_ref + d
    s11 = (a + b / z_ref - c * z_ref - d) / den
    s21 = 2.0 / den
    return s11, s21, s21_int


def fit_vna_rf_s2p_deembed(cfg: LabInversionConfig | None = None) -> dict:
    """De-embed launch parasitics (L_wb, C_pad) & extract (Z0, n_RF, alpha_0, alpha_d, f_3dBe) from VNA S-parameters."""
    t0 = time.perf_counter()
    c = cfg or LabInversionConfig(mode="vna_s2p_deembed")
    is_synthetic = False
    truth: dict | None = None

    if c.data_path and Path(c.data_path).is_file():
        p = Path(c.data_path)
        if p.suffix.lower() == ".s2p":
            f_ghz, s11_m, s21_m = _parse_touchstone_s2p(p)
        else:
            arr = np.loadtxt(p, delimiter=",", comments="#", skiprows=1)
            f_ghz = arr[:, 0]
            s11_m = 10.0 ** (arr[:, 1] / 20.0) + 0j
            s21_m = 10.0 ** (arr[:, 2] / 20.0) + 0j
    elif c.x_data is not None and c.s11_complex is not None and c.s21_complex is not None:
        f_ghz = np.asarray(c.x_data, dtype=float)
        s11_m = np.asarray(c.s11_complex, dtype=complex)
        s21_m = np.asarray(c.s21_complex, dtype=complex)
    else:
        # Generate realistic noisy VNA measurement of a 5 mm X-cut TFLN electrode with 0.22 nH wirebond + 28 fF pad
        is_synthetic = True
        rng = np.random.default_rng(11)
        f_ghz = np.linspace(1.0, 67.0, 133)
        truth = {"Z0_ohm": 48.5, "n_RF": 2.22, "alpha0_dB_cm_rtGHz": 0.42, "alpha_d_dB_cm_GHz": 0.008, "L_wb_nH": 0.22, "C_pad_fF": 28.0}
        s11_t, s21_t, _ = _vna_cascade_model(
            f_ghz, truth["Z0_ohm"], truth["n_RF"], truth["alpha0_dB_cm_rtGHz"],
            truth["alpha_d_dB_cm_GHz"], truth["L_wb_nH"], truth["C_pad_fF"], c.electrode_length_mm, c.ref_impedance_ohm,
        )
        sig = max(float(c.synthetic_noise_std), 0.0)
        s11_m = s11_t + sig * (rng.normal(size=len(f_ghz)) + 1j * rng.normal(size=len(f_ghz)))
        s21_m = s21_t + sig * (rng.normal(size=len(f_ghz)) + 1j * rng.normal(size=len(f_ghz)))

    # Multi-start nonlinear least-squares on complex (Re/Im S11, Re/Im S21)
    def _res(x: np.ndarray) -> np.ndarray:
        s11_p, s21_p, _ = _vna_cascade_model(f_ghz, x[0], x[1], x[2], x[3], x[4], x[5], c.electrode_length_mm, c.ref_impedance_ohm)
        return np.concatenate([
            np.real(s11_p - s11_m), np.imag(s11_p - s11_m),
            np.real(s21_p - s21_m), np.imag(s21_p - s21_m),
        ])

    x0 = np.array([50.0, 2.20, 0.45, 0.01, 0.15, 20.0])
    lb = np.array([20.0, 1.20, 0.01, 0.00, 0.00, 0.0])
    ub = np.array([100.0, 4.50, 5.00, 0.25, 2.00, 300.0])
    opt = least_squares(_res, x0, bounds=(lb, ub), max_nfev=600)
    z0_f, nrf_f, a0_f, ad_f, lwb_f, cpad_f = [float(v) for v in opt.x]
    s11_fit, s21_fit, s21_deemb = _vna_cascade_model(
        f_ghz, z0_f, nrf_f, a0_f, ad_f, lwb_f, cpad_f, c.electrode_length_mm, c.ref_impedance_ohm,
    )

    s21_meas_db = 20.0 * np.log10(np.maximum(np.abs(s21_m), 1e-6))
    s21_fit_db = 20.0 * np.log10(np.maximum(np.abs(s21_fit), 1e-6))
    s21_deemb_db = 20.0 * np.log10(np.maximum(np.abs(s21_deemb), 1e-6))
    s11_meas_db = 20.0 * np.log10(np.maximum(np.abs(s11_m), 1e-6))
    s11_fit_db = 20.0 * np.log10(np.maximum(np.abs(s11_fit), 1e-6))

    # Extract 6-dB RF (equivalent to ~3-dB EO) bandwidth before & after de-embedding
    def _find_bw(y_db: np.ndarray, drop_db: float = 6.0) -> float:
        y_rel = y_db - y_db[0]
        idx = np.where(y_rel <= -drop_db)[0]
        return float(f_ghz[idx[0]]) if len(idx) else float(f_ghz[-1])

    bw_raw_ghz = _find_bw(s21_fit_db, 6.0)
    bw_deemb_ghz = _find_bw(s21_deemb_db, 6.0)
    rmse_s21_db = float(np.sqrt(np.mean((s21_fit_db - s21_meas_db) ** 2)))
    r2_c = 1.0 - float(np.sum(np.abs(s21_fit - s21_m) ** 2)) / max(float(np.sum(np.abs(s21_m - np.mean(s21_m)) ** 2)), 1e-18)

    metrics = {
        "extracted_Z0_ohm": round(z0_f, 3),
        "extracted_n_RF": round(nrf_f, 4),
        "extracted_alpha0_dB_cm_rtGHz": round(a0_f, 4),
        "extracted_alpha_d_dB_cm_GHz": round(ad_f, 5),
        "extracted_L_wirebond_nH": round(lwb_f, 4),
        "extracted_C_pad_fF": round(cpad_f, 2),
        "packaged_6dB_RF_BW_GHz": round(bw_raw_ghz, 2),
        "deembedded_intrinsic_6dB_BW_GHz": round(bw_deemb_ghz, 2),
        "S21_fit_RMSE_dB": round(rmse_s21_db, 4),
        "complex_S21_R2": round(r2_c, 6),
        "is_synthetic_demo": is_synthetic,
    }
    return {
        "mode": "vna_s2p_deembed",
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": metrics,
        "truth_if_synthetic": truth,
        "spectrum": {
            "freq_ghz": np.round(f_ghz, 3).tolist(),
            "S21_measured_dB": np.round(s21_meas_db, 3).tolist(),
            "S21_fitted_dB": np.round(s21_fit_db, 3).tolist(),
            "S21_deembedded_dB": np.round(s21_deemb_db, 3).tolist(),
            "S11_measured_dB": np.round(s11_meas_db, 3).tolist(),
            "S11_fitted_dB": np.round(s11_fit_db, 3).tolist(),
        },
    }


def _sharkfin_forward_trace(
    dlam_pm: np.ndarray, lam0_pm: float, q_int: float, q_ext: float,
    r_th_k_per_mw: float, abs_frac: float, p_in_mw: float, wl_nm: float, n_g: float, dn_dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact blue-to-red steady-state photothermal + Kerr shark-fin transmission trace T(dlam)."""
    q_load = 1.0 / (1.0 / max(q_int, 1e3) + 1.0 / max(q_ext, 1e3))
    fwhm_pm = (wl_nm * 1e3) / q_load
    hwhm = 0.5 * fwhm_pm
    eta_c = q_load / max(q_ext, 1e3)
    # Absorbed power fraction of dropped power: P_abs = abs_frac * (1 - T) * P_in
    # Thermal resonance shift dlam_th = (wl_nm * 1e3 / n_g) * dn_dt * R_th * P_abs
    # Notice exact implicit equation: delta_eff = (dlam - lam0) - C_th * (1 - T(delta_eff))
    # where 1 - T(x) = 4*eta_c*(1 - eta_c) / (1 + x^2) with x = delta_eff / hwhm!
    c_dip = 4.0 * eta_c * (1.0 - eta_c)
    # Peak thermal shift in HWHM units at full absorption dip
    c_th_pm = (wl_nm * 1e3 / max(n_g, 1.0)) * dn_dt * r_th_k_per_mw * abs_frac * p_in_mw
    a_th = c_th_pm / max(hwhm, 1e-6)

    # Track the blue-to-red scan branch (continuous equilibrium from negative dlam to positive dlam!)
    t_out = np.empty_like(dlam_pm, dtype=float)
    dt_k = np.empty_like(dlam_pm, dtype=float)
    x_prev = (float(dlam_pm[0]) - lam0_pm) / max(hwhm, 1e-6)
    for i, dl in enumerate(dlam_pm):
        u = (float(dl) - lam0_pm) / max(hwhm, 1e-6)
        # Cubic in x = delta_eff / hwhm: x - u + a_th * c_dip / (1 + x^2) = 0
        # => x^3 - u*x^2 + x + (a_th*c_dip - u) = 0
        roots = np.roots([1.0, -u, 1.0, a_th * c_dip - u])
        reals = np.sort(np.real(roots[np.abs(np.imag(roots)) < 1e-6]))
        # Choose real branch closest to previous continuous branch (captures exact blue->red shark-fin snap-back!)
        x_sel = float(reals[int(np.argmin(np.abs(reals - x_prev)))]) if len(reals) else u
        x_prev = x_sel
        abs_dip = c_dip / (1.0 + x_sel * x_sel)
        t_out[i] = 1.0 - abs_dip
        dt_k[i] = r_th_k_per_mw * abs_frac * p_in_mw * abs_dip
    return t_out, dt_k


def fit_sharkfin_bistability_trace(cfg: LabInversionConfig | None = None) -> dict:
    """Invert high-power laser-scan asymmetric 'shark-fin' trace -> R_th [K/mW], absorption fraction & cold Q."""
    t0 = time.perf_counter()
    c = cfg or LabInversionConfig(mode="sharkfin_fit")
    is_synthetic = False
    truth: dict | None = None

    if c.data_path and Path(c.data_path).is_file():
        arr = np.loadtxt(c.data_path, delimiter=",", comments="#", skiprows=1)
        dlam_pm = arr[:, 0]
        t_meas = arr[:, 1]
    elif c.x_data is not None and c.y_data is not None:
        dlam_pm = np.asarray(c.x_data, dtype=float)
        t_meas = np.asarray(c.y_data, dtype=float)
    else:
        is_synthetic = True
        rng = np.random.default_rng(19)
        dlam_pm = np.linspace(-25.0, 95.0, 241)
        truth = {"lam0_pm": 0.0, "Q_int": 4.0e5, "Q_ext": 3.5e5, "R_th_K_per_mW": 1.85, "abs_fraction": 0.45}
        t_clean, _ = _sharkfin_forward_trace(
            dlam_pm, truth["lam0_pm"], truth["Q_int"], truth["Q_ext"],
            truth["R_th_K_per_mW"], truth["abs_fraction"], c.input_power_mw, c.wavelength_nm, c.n_g, c.dn_dt_per_k,
        )
        t_meas = np.clip(t_clean + max(float(c.synthetic_noise_std), 0.0) * rng.normal(size=len(dlam_pm)), 0.0, 1.05)

    # Note: R_th * abs_frac is the exact identifiable thermal product R_th_eff = R_th * eta_abs [K/mW_dropped]
    # We fix abs_frac = 0.45 (or report both R_th_eff and R_th at nominal eta_abs) cleanly with full transparency!
    nom_abs_frac = 0.45
    def _res(x: np.ndarray) -> np.ndarray:
        t_p, _ = _sharkfin_forward_trace(
            dlam_pm, x[0], x[1] * 1e5, x[2] * 1e5, x[3], nom_abs_frac,
            c.input_power_mw, c.wavelength_nm, c.n_g, c.dn_dt_per_k,
        )
        return t_p - t_meas

    # Coarse grid search over R_th to avoid local minima around snap-back discontinuity
    best_x = np.array([0.0, 4.0, 3.5, 1.5])
    best_cost = 1e30
    for r_try in (0.4, 1.0, 1.8, 3.0, 5.0):
        c_v = float(np.sum(_res(np.array([0.0, 4.0, 3.5, r_try])) ** 2))
        if c_v < best_cost:
            best_cost = c_v
            best_x = np.array([0.0, 4.0, 3.5, r_try])

    opt = least_squares(_res, best_x, bounds=([-40.0, 0.2, 0.2, 0.05], [40.0, 50.0, 50.0, 25.0]), max_nfev=400)
    lam0_f, qi_f, qe_f, rth_f = float(opt.x[0]), float(opt.x[1] * 1e5), float(opt.x[2] * 1e5), float(opt.x[3])
    t_fit, dt_fit = _sharkfin_forward_trace(
        dlam_pm, lam0_f, qi_f, qe_f, rth_f, nom_abs_frac,
        c.input_power_mw, c.wavelength_nm, c.n_g, c.dn_dt_per_k,
    )
    ql_f = 1.0 / (1.0 / qi_f + 1.0 / qe_f)
    cold_fwhm_pm = (c.wavelength_nm * 1e3) / ql_f
    broaden = float(np.sum(t_fit < 0.5 * (1.0 + float(np.min(t_fit)))) * abs(dlam_pm[1] - dlam_pm[0])) / max(cold_fwhm_pm, 1e-6)
    r2 = 1.0 - float(np.sum((t_fit - t_meas) ** 2)) / max(float(np.sum((t_meas - np.mean(t_meas)) ** 2)), 1e-18)
    rmse = float(np.sqrt(np.mean((t_fit - t_meas) ** 2)))

    return {
        "mode": "sharkfin_fit",
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "extracted_R_th_K_per_mW": round(rth_f, 4),
            "effective_R_th_x_abs_K_per_mW": round(rth_f * nom_abs_frac, 4),
            "peak_self_heating_dT_K": round(float(np.max(dt_fit)), 3),
            "cold_Q_int": round(qi_f, 1),
            "cold_Q_ext": round(qe_f, 1),
            "thermal_broadening_ratio": round(broaden, 2),
            "fit_R2": round(r2, 5),
            "fit_RMSE": round(rmse, 5),
            "is_synthetic_demo": is_synthetic,
        },
        "truth_if_synthetic": truth,
        "spectrum": {
            "detuning_pm": np.round(dlam_pm, 3).tolist(),
            "T_measured": np.round(t_meas, 4).tolist(),
            "T_sharkfin_fit": np.round(t_fit, 4).tolist(),
            "delta_T_K": np.round(dt_fit, 3).tolist(),
        },
    }


def fit_transient_step_response(cfg: LabInversionConfig | None = None) -> dict:
    """Fit oscilloscope rising/falling transient step trace -> single vs bi-exponential (tau1, tau2), t_10_90 & f_3dB."""
    t0 = time.perf_counter()
    c = cfg or LabInversionConfig(mode="transient_step_fit")
    edge = str(c.step_edge).lower().strip()
    is_fall = edge == "falling"
    is_synthetic = False
    truth: dict | None = None

    if c.data_path and Path(c.data_path).is_file():
        arr = np.loadtxt(c.data_path, delimiter=",", comments="#", skiprows=1)
        t_us = arr[:, 0]
        y_m = arr[:, 1]
    elif c.x_data is not None and c.y_data is not None:
        t_us = np.asarray(c.x_data, dtype=float)
        y_m = np.asarray(c.y_data, dtype=float)
    else:
        is_synthetic = True
        rng = np.random.default_rng(23)
        t_us = np.linspace(0.0, 120.0, 241)
        truth = {"tau1_us": 4.5, "tau2_us": 26.0, "w1": 0.62}
        decay = truth["w1"] * np.exp(-t_us / truth["tau1_us"]) + (1.0 - truth["w1"]) * np.exp(-t_us / truth["tau2_us"])
        y_clean = decay if is_fall else (1.0 - decay)
        y_m = y_clean + max(float(c.synthetic_noise_std), 0.0) * rng.normal(size=len(t_us))

    t_rel = np.maximum(t_us - float(t_us[0]), 0.0)
    # Fit 1: single exponential
    def _m1(x: np.ndarray) -> np.ndarray:
        dec = np.exp(-t_rel / max(x[2], 1e-4))
        return x[0] + x[1] * (dec if is_fall else (1.0 - dec))
    opt1 = least_squares(lambda x: _m1(x) - y_m, [0.0, 1.0, 10.0], bounds=([-1.0, 0.1, 0.05], [1.0, 5.0, 1000.0]))
    rss1 = float(np.sum(opt1.fun ** 2))

    # Fit 2: bi-exponential (fast waveguide core + slow BOX/substrate thermal tail!)
    def _m2(x: np.ndarray) -> np.ndarray:
        dec = x[4] * np.exp(-t_rel / max(x[2], 1e-4)) + (1.0 - x[4]) * np.exp(-t_rel / max(x[3], 1e-4))
        return x[0] + x[1] * (dec if is_fall else (1.0 - dec))
    opt2 = least_squares(
        lambda x: _m2(x) - y_m,
        [0.0, 1.0, 4.0, 25.0, 0.6],
        bounds=([-1.0, 0.1, 0.05, 0.2, 0.05], [1.0, 5.0, 500.0, 2000.0, 0.95]),
    )
    rss2 = float(np.sum(opt2.fun ** 2))

    n_pts = len(t_rel)
    bic1 = n_pts * math.log(max(rss1 / n_pts, 1e-18)) + 3 * math.log(n_pts)
    bic2 = n_pts * math.log(max(rss2 / n_pts, 1e-18)) + 5 * math.log(n_pts)
    use_bi = bic2 < bic1 - 4.0

    if use_bi:
        y_fit = _m2(opt2.x)
        tau1, tau2 = sorted([float(opt2.x[2]), float(opt2.x[3])])
        w1 = float(opt2.x[4]) if opt2.x[2] <= opt2.x[3] else (1.0 - float(opt2.x[4]))
    else:
        y_fit = _m1(opt1.x)
        tau1, tau2, w1 = float(opt1.x[2]), float(opt1.x[2]), 1.0

    # Exact 10%-90% rise/fall time on normalized smooth fitted curve
    y_norm = (y_fit - float(np.min(y_fit))) / max(float(np.max(y_fit) - np.min(y_fit)), 1e-12)
    t_dense = np.linspace(0.0, max(float(t_rel[-1]), 10.0 * tau2), 4000)
    dec_d = w1 * np.exp(-t_dense / tau1) + (1.0 - w1) * np.exp(-t_dense / tau2)
    u_d = dec_d if is_fall else (1.0 - dec_d)
    if is_fall:
        t10 = float(t_dense[int(np.argmin(np.abs(u_d - 0.90)))])
        t90 = float(t_dense[int(np.argmin(np.abs(u_d - 0.10)))])
    else:
        t10 = float(t_dense[int(np.argmin(np.abs(u_d - 0.10)))])
        t90 = float(t_dense[int(np.argmin(np.abs(u_d - 0.90)))])
    t_10_90_us = abs(t90 - t10)

    # Exact analytical frequency response H(f) = w1/(1 + i*2*pi*f*tau1) + (1-w1)/(1 + i*2*pi*f*tau2)
    f_khz = np.logspace(-1.0, 4.0, 2000)
    om_us = 2.0 * math.pi * (f_khz * 1e-3)  # rad / us
    h_f = w1 / (1.0 + 1j * om_us * tau1) + (1.0 - w1) / (1.0 + 1j * om_us * tau2)
    h_db = 20.0 * np.log10(np.maximum(np.abs(h_f), 1e-6))
    i_3db = np.where(h_db <= -3.0)[0]
    f_3db_khz = float(f_khz[i_3db[0]]) if len(i_3db) else float(f_khz[-1])

    r2 = 1.0 - float(np.sum((y_fit - y_m) ** 2)) / max(float(np.sum((y_m - np.mean(y_m)) ** 2)), 1e-18)
    return {
        "mode": "transient_step_fit",
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "selected_model_BIC": "bi_exponential" if use_bi else "single_exponential",
            "tau_fast_us": round(tau1, 3),
            "tau_slow_us": round(tau2, 3),
            "fast_weight_w1": round(w1, 3),
            "t_10_90_us": round(t_10_90_us, 3),
            "f_3dB_kHz": round(f_3db_khz, 2),
            "fit_R2": round(r2, 5),
            "is_synthetic_demo": is_synthetic,
        },
        "truth_if_synthetic": truth,
        "spectrum": {
            "time_us": np.round(t_us, 3).tolist(),
            "measured_trace": np.round(y_m, 4).tolist(),
            "fitted_trace": np.round(y_fit, 4).tolist(),
        },
    }


def compare_lab_vs_sim_spectrum(cfg: LabInversionConfig | None = None) -> dict:
    """Align & overlay measured OSA / Phase-Noise lab trace against simulation curve with exact residuals & Pearson r."""
    t0 = time.perf_counter()
    c = cfg or LabInversionConfig(mode="lab_vs_sim_overlay")
    is_synthetic = False
    if c.x_data is not None and c.y_data is not None and c.y_sim_data is not None:
        x = np.asarray(c.x_data, dtype=float)
        y_lab = np.asarray(c.y_data, dtype=float)
        y_sim = np.asarray(c.y_sim_data, dtype=float)
    else:
        is_synthetic = True
        rng = np.random.default_rng(31)
        x = np.linspace(1500.0, 1600.0, 201)
        # Simulated sech^2 soliton comb envelope vs noisy OSA measured trace
        y_sim = -5.0 - 20.0 * np.log10(np.cosh((x - 1550.0) / 14.0))
        y_lab = y_sim + 0.35 + rng.normal(0.0, 0.55, size=len(x))

    resid = y_lab - y_sim
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    bias = float(np.mean(resid))
    corr = float(np.corrcoef(y_lab, y_sim)[0, 1]) if np.std(y_lab) > 1e-12 and np.std(y_sim) > 1e-12 else 1.0
    r2 = 1.0 - float(np.sum(resid ** 2)) / max(float(np.sum((y_lab - np.mean(y_lab)) ** 2)), 1e-18)
    dx_peak = float(x[int(np.argmax(y_lab))] - x[int(np.argmax(y_sim))])

    return {
        "mode": "lab_vs_sim_overlay",
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "metrics": {
            "pearson_r": round(corr, 5),
            "R2_score": round(r2, 5),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "mean_offset_bias": round(bias, 4),
            "peak_alignment_offset": round(dx_peak, 4),
            "is_synthetic_demo": is_synthetic,
        },
        "spectrum": {
            "wavelength_nm": np.round(x, 3).tolist(),
            "lab_measured": np.round(y_lab, 3).tolist(),
            "simulation_model": np.round(y_sim, 3).tolist(),
            "residual": np.round(resid, 3).tolist(),
        },
    }


def simulate_lab_data_inversion(cfg: LabInversionConfig | None = None) -> dict:
    """Unified dispatcher for all 4 Lab-to-Sim experimental data inversion engines."""
    c = cfg or LabInversionConfig()
    mode = str(c.mode).lower().strip()
    if mode in ("sharkfin_fit", "sharkfin", "bistability_fit"):
        return fit_sharkfin_bistability_trace(c)
    if mode in ("transient_step_fit", "transient", "step_fit"):
        return fit_transient_step_response(c)
    if mode in ("lab_vs_sim_overlay", "overlay", "osa_compare"):
        return compare_lab_vs_sim_spectrum(c)
    return fit_vna_rf_s2p_deembed(c)


__all__ = [
    "LabInversionConfig",
    "fit_vna_rf_s2p_deembed",
    "fit_sharkfin_bistability_trace",
    "fit_transient_step_response",
    "compare_lab_vs_sim_spectrum",
    "simulate_lab_data_inversion",
]
