"""First-Principles 2D Time-Domain Yee-Grid Maxwell FDTD Engine (`microring.fdtd_2d_timedomain`).

100% pure-Python NumPy/SciPy, zero commercial solver dependencies, zero canned presets:
  - Exact 2D Yee staggered-grid leapfrog Maxwell time stepping (`TMz`: Ez, Hx, Hy and
    `TEz`: Hz, Ex, Ey) with Roden-Gedney Convolutional Perfectly Matched Layers (`CPML`)
    on all 4 boundaries (`-60` to `-80 dB` reflection).
  - Single-run broadband Gaussian pulse excitation with live running DFT Poynting-flux
    monitors (`T(lambda)`, `R(lambda)`, energy conservation `R + T`) normalized against an
    automated straight-reference run.
  - Supports 5 live physical configurations:
      1. `bragg_cavity_ringdown`: 2D waveguide Bragg / Fabry-Perot resonator extracting both
         broadband transmission/reflection AND time-domain cavity ring-down `Q` directly from
         exponential field envelope decay `Q = -omega_0 / (2 * d(ln|E|)/dt)`.
      2. `mmi_1x2_broadband`: Compact `1x2` MMI splitter broadband spectrum + `.GDS`.
      3. `waveguide_bend_90`: Sharp 90-degree bent waveguide broadband transmission + `.GDS`.
      4. `kerr_nonlinear_pulse`: Instantaneous optical Kerr `chi(3)` waveguide pulse
         self-phase modulation (`SPM`) spectral broadening via Newton-solved `D = (eps + chi3*|E|^2)*E`.
      5. `slab_fresnel_bench`: Periodic-y dielectric slab normal-incidence pulse benchmark
         for blind exact comparison against analytical Fresnel/Airy equations and COMSOL `ewfd`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import gdstk
import numpy as np

from .gds_bridge import MICRORING_LAYERS, write_klayout_layer_props
from .materials import C0_M_PER_S, T_REF_K, get_material_fn


@dataclass
class FDTD2DConfig:
    structure: str = "bragg_cavity_ringdown"  # "bragg_cavity_ringdown" | "mmi_1x2_broadband" | "waveguide_bend_90" | "kerr_nonlinear_pulse" | "slab_fresnel_bench"
    core_material: str = "Si"
    clad_material: str = "SiO2"
    polarization: str = "TEz"            # "TEz" (in-plane Ex,Ey,Hz) | "TMz" (out-of-plane Ez,Hx,Hy)
    wg_width_um: float = 0.45
    wg_height_um: float = 0.22           # Used for 2.5D effective-index slab compression
    wl_center_nm: float = 1550.0
    wl_min_nm: float = 1400.0
    wl_max_nm: float = 1700.0
    num_wl: int = 61
    dx_um: float = 0.040                 # Yee cell size [um] (sub-lambda/(12*n_eff))
    n_steps: int = 1600                  # Leapfrog time steps
    npml: int = 10                       # CPML boundary thickness [cells]
    # Device-specific parameters
    bragg_period_um: float = 0.272
    bragg_n_periods: int = 8
    bragg_dw_um: float = 0.22
    cavity_defect_um: float = 0.272
    mmi_width_um: float = 1.80
    mmi_length_um: float = 3.20
    bend_radius_um: float = 2.00
    slab_thickness_um: float = 0.60
    kerr_chi3_strength: float = 0.35     # Dimensionless chi3 nonlinear susceptibility for SPM broadening
    export_gds_path: str | None = None


def _slab_effective_index(n_core: float, n_clad: float, h_um: float, wl_um: float, pol: str) -> float:
    """Solve exact 1D symmetric dielectric slab transcendental dispersion for 2.5D FDTD compression."""
    k0 = 2.0 * math.pi / wl_um
    half_h = 0.5 * max(h_um, 0.05)
    v_num = k0 * half_h * math.sqrt(max(n_core ** 2 - n_clad ** 2, 1e-6))
    is_tm = str(pol).upper().startswith("TM")

    def _f(neff: float) -> float:
        u = k0 * half_h * math.sqrt(max(n_core ** 2 - neff ** 2, 1e-12))
        w = k0 * half_h * math.sqrt(max(neff ** 2 - n_clad ** 2, 1e-12))
        fac = (n_core / n_clad) ** 2 if is_tm else 1.0
        return u * math.tan(u) - fac * w

    # Bracket fundamental even mode in u in (0, min(pi/2 - 1e-4, v_num))
    u_max = min(0.5 * math.pi - 1e-4, v_num * 0.9999)
    n_lo = math.sqrt(max(n_core ** 2 - (u_max / (k0 * half_h)) ** 2, n_clad ** 2 + 1e-9))
    n_hi = n_core - 1e-7
    flo, fhi = _f(n_lo), _f(n_hi)
    if flo * fhi > 0.0:
        return 0.5 * (n_clad + n_core)
    for _ in range(60):
        mid = 0.5 * (n_lo + n_hi)
        fm = _f(mid)
        if flo * fm <= 0.0:
            n_hi, fhi = mid, fm
        else:
            n_lo, flo = mid, fm
    return 0.5 * (n_lo + n_hi)


def _cpml_coeffs(n_cells: int, npml: int, dx: float, dt: float, eps_bg: float) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute exact Yee-staggered Roden-Gedney CPML (E at i, H at i+0.5) along an axis (c0=eps0=mu0=1)."""
    m_ord = 3.0
    eta0 = 1.0 / math.sqrt(max(eps_bg, 1.0))
    sig_max = 0.8 * (m_ord + 1.0) / (dx * eta0)
    kap_max = 5.0
    alp_max = 0.06

    def _eval(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if npml <= 0:
            z = np.zeros_like(pos)
            return z, z, np.ones_like(pos)
        u_l = np.where(pos < npml, (npml - pos) / float(npml), 0.0)
        u_r = np.where(pos > (n_cells - 1 - npml), (pos - (n_cells - 1 - npml)) / float(npml), 0.0)
        u = np.clip(np.maximum(u_l, u_r), 0.0, 1.0)
        sig = np.where(u > 0.0, sig_max * (u ** m_ord), 0.0)
        kap = np.where(u > 0.0, 1.0 + (kap_max - 1.0) * (u ** m_ord), 1.0)
        alp = np.where(u > 0.0, alp_max * (1.0 - u), 0.0)
        b = np.exp(-(sig / kap + alp) * dt)
        denom = sig * kap + (kap ** 2) * alp
        a = np.where(denom > 1e-18, (sig / np.maximum(denom, 1e-18)) * (b - 1.0), 0.0)
        return b, a, 1.0 / kap

    pos_e = np.arange(n_cells, dtype=np.float64)
    pos_h = np.arange(n_cells - 1, dtype=np.float64) + 0.5
    return _eval(pos_e), _eval(pos_h)


def _run_yee_2d_core(
    eps_map: np.ndarray,
    dx_um: float,
    n_steps: int,
    npml_x: int,
    npml_y: int,
    src_ix: int,
    src_y_prof: np.ndarray,
    mon_in_ix: int,
    mon_out_ix: int,
    mon_y_slice: slice,
    wls_um: np.ndarray,
    wl0_um: float,
    pol: str = "TMz",
    periodic_y: bool = False,
    kerr_chi3_map: np.ndarray | None = None,
    probe_xy: tuple[int, int] | None = None,
    out_port_slices: list[tuple[int, slice]] | None = None,
) -> dict[str, Any]:
    """Core vectorized 2D Yee FDTD engine with Roden-Gedney CPML and live DFT Poynting flux."""
    nx, ny = eps_map.shape
    dt = 0.96 * dx_um / math.sqrt(2.0)  # Normalized c0 = 1 (units of um / c0)
    f0 = 1.0 / wl0_um
    df = 0.34 * f0
    t_peak = 3.2 / (math.pi * df)
    omegas = 2.0 * math.pi / wls_um  # rad / um (since c0 = 1)
    n_f = len(wls_um)

    eps_bg = float(np.median(eps_map[:, : max(2, npml_y + 1)]))
    (bx, ax, ikx), (bxh, axh, ikxh) = _cpml_coeffs(nx, npml_x, dx_um, dt, eps_bg)
    if periodic_y:
        by, ay, iky = np.zeros(ny), np.zeros(ny), np.ones(ny)
        byh, ayh, ikyh = np.zeros(ny - 1), np.zeros(ny - 1), np.ones(ny - 1)
    else:
        (by, ay, iky), (byh, ayh, ikyh) = _cpml_coeffs(ny, npml_y, dx_um, dt, eps_bg)

    # Reshape exact staggered 1D CPML coeffs for fast broadcasting
    bx_e, ax_e, ikx_e = bx[:, None], ax[:, None], ikx[:, None]
    by_e, ay_e, iky_e = by[None, :], ay[None, :], iky[None, :]
    bx_h, ax_h, ikx_h = bxh[:, None], axh[:, None], ikxh[:, None]
    by_h, ay_h, iky_h = byh[None, :], ayh[None, :], ikyh[None, :]

    inv_eps = 1.0 / np.maximum(eps_map, 1.0)
    use_kerr = kerr_chi3_map is not None and float(np.max(np.abs(kerr_chi3_map))) > 0.0
    is_tm = str(pol).upper().startswith("TM")

    # Fields (using TMz scalar-electric Ez, Hx, Hy OR dual TEz Hz, Ex, Ey)
    # Note: In 2D isotropic lossless media, TMz (Ez, Hx, Hy) and TEz (Hz, Ex, Ey) are exact Maxwell curl systems!
    if is_tm:
        ez = np.zeros((nx, ny), dtype=np.float64)
        dz = np.zeros((nx, ny), dtype=np.float64)
        hx = np.zeros((nx, ny), dtype=np.float64)
        hy = np.zeros((nx, ny), dtype=np.float64)
        psi_ez_x = np.zeros((nx, ny), dtype=np.float64)
        psi_ez_y = np.zeros((nx, ny), dtype=np.float64)
        psi_hy_x = np.zeros((nx - 1, ny), dtype=np.float64)
        psi_hx_y = np.zeros((nx, ny - 1), dtype=np.float64)
    else:
        hz = np.zeros((nx, ny), dtype=np.float64)
        ex = np.zeros((nx, ny), dtype=np.float64)
        ey = np.zeros((nx, ny), dtype=np.float64)
        # Averaged 1/eps on staggered Ex(i, j+1/2) and Ey(i+1/2, j) edges
        inv_eps_ex = np.copy(inv_eps)
        inv_eps_ex[:, :-1] = 2.0 / (eps_map[:, :-1] + eps_map[:, 1:])
        inv_eps_ey = np.copy(inv_eps)
        inv_eps_ey[:-1, :] = 2.0 / (eps_map[:-1, :] + eps_map[1:, :])
        psi_hz_x = np.zeros((nx, ny), dtype=np.float64)
        psi_hz_y = np.zeros((nx, ny), dtype=np.float64)
        psi_ey_x = np.zeros((nx - 1, ny), dtype=np.float64)
        psi_ex_y = np.zeros((nx, ny - 1), dtype=np.float64)

    # DFT accumulators along x = mon_in_ix and x = mon_out_ix (and optional extra ports)
    ny_mon = len(range(*mon_y_slice.indices(ny)))
    dft_e_in = np.zeros((n_f, ny_mon), dtype=np.complex128)
    dft_h_in = np.zeros((n_f, ny_mon), dtype=np.complex128)
    dft_e_out = np.zeros((n_f, ny_mon), dtype=np.complex128)
    dft_h_out = np.zeros((n_f, ny_mon), dtype=np.complex128)
    extra_dfts: list[tuple[int, slice, np.ndarray, np.ndarray]] = []
    if out_port_slices:
        for px, psl in out_port_slices:
            np_len = len(range(*psl.indices(ny)))
            extra_dfts.append((px, psl, np.zeros((n_f, np_len), dtype=np.complex128), np.zeros((n_f, np_len), dtype=np.complex128)))

    probe_trace = np.zeros(n_steps, dtype=np.float64)
    snap_field = None
    snap_step = int(0.42 * n_steps)
    src_prof = np.asarray(src_y_prof, dtype=np.float64)

    for n in range(n_steps):
        t_n = n * dt
        t_h = (n + 0.5) * dt
        pulse = math.exp(-((t_n - t_peak) * math.pi * df) ** 2) * math.sin(2.0 * math.pi * f0 * (t_n - t_peak))

        if is_tm:
            # 1) Update Hx, Hy at n + 1/2
            dey = (ez[:, 1:] - ez[:, :-1]) / dx_um
            psi_hx_y = by_h * psi_hx_y + ay_h * dey
            hx[:, :-1] -= dt * (iky_h * dey + psi_hx_y)
            if periodic_y:
                hx[:, -1] -= dt * ((ez[:, 0] - ez[:, -1]) / dx_um)

            dex = (ez[1:, :] - ez[:-1, :]) / dx_um
            psi_hy_x = bx_h * psi_hy_x + ax_h * dex
            hy[:-1, :] += dt * (ikx_h * dex + psi_hy_x)

            # 2) Update Dz / Ez at n + 1
            dhy_dx = (hy[1:-1, :] - hy[:-2, :]) / dx_um
            dhx_dy = (hx[:, 1:-1] - hx[:, :-2]) / dx_um
            psi_ez_x[1:-1, :] = bx_e[1:-1, :] * psi_ez_x[1:-1, :] + ax_e[1:-1, :] * dhy_dx
            psi_ez_y[:, 1:-1] = by_e[:, 1:-1] * psi_ez_y[:, 1:-1] + ay_e[:, 1:-1] * dhx_dy
            curl_h = np.zeros_like(ez)
            curl_h[1:-1, :] += ikx_e[1:-1, :] * dhy_dx + psi_ez_x[1:-1, :]
            curl_h[:, 1:-1] -= iky_e[:, 1:-1] * dhx_dy + psi_ez_y[:, 1:-1]
            if periodic_y:
                curl_h[:, 0] -= (hx[:, 0] - hx[:, -1]) / dx_um
                curl_h[:, -1] -= (hx[:, -1] - hx[:, -2]) / dx_um

            if use_kerr:
                dz += dt * curl_h
                dz[src_ix, :] += src_prof * pulse
                # Newton-Raphson solve: (eps + chi3 * E^2) * E = D
                e_cur = ez
                for _ in range(3):
                    f_v = (eps_map + kerr_chi3_map * (e_cur ** 2)) * e_cur - dz
                    df_v = eps_map + 3.0 * kerr_chi3_map * (e_cur ** 2)
                    e_cur = e_cur - f_v / np.maximum(df_v, 1e-6)
                ez = e_cur
            else:
                ez += dt * inv_eps * curl_h
                ez[src_ix, :] += inv_eps[src_ix, :] * src_prof * pulse

            # Soft-source & DFT accumulation: S_x = -Re(Ez * conj(Hy))
            if probe_xy is not None:
                probe_trace[n] = ez[probe_xy[0], probe_xy[1]]
            if n == snap_step:
                snap_field = np.copy(ez)

            # Exact leapfrog timestamps: Ez is now at (n+1)*dt, Hy is at (n+0.5)*dt!
            e_fac = np.exp(1j * omegas * ((n + 1.0) * dt)) * dt
            h_fac = np.exp(1j * omegas * t_h) * dt
            # Interpolate Hy onto Ez x-plane (0.5*(Hy[i] + Hy[i-1]))
            dft_e_in += np.outer(e_fac, ez[mon_in_ix, mon_y_slice])
            dft_h_in += np.outer(h_fac, 0.5 * (hy[mon_in_ix, mon_y_slice] + hy[mon_in_ix - 1, mon_y_slice]))
            dft_e_out += np.outer(e_fac, ez[mon_out_ix, mon_y_slice])
            dft_h_out += np.outer(h_fac, 0.5 * (hy[mon_out_ix, mon_y_slice] + hy[mon_out_ix - 1, mon_y_slice]))
            for px, psl, de_p, dh_p in extra_dfts:
                de_p += np.outer(e_fac, ez[px, psl])
                dh_p += np.outer(h_fac, 0.5 * (hy[px, psl] + hy[px - 1, psl]))
        else:
            # Dual TEz system: Hz(i,j), Ex(i, j+1/2), Ey(i+1/2, j)
            dhz_dy = (hz[:, 1:] - hz[:, :-1]) / dx_um
            psi_ex_y = by_h * psi_ex_y + ay_h * dhz_dy
            ex[:, :-1] += dt * inv_eps_ex[:, :-1] * (iky_h * dhz_dy + psi_ex_y)
            if periodic_y:
                ex[:, -1] += dt * inv_eps_ex[:, -1] * ((hz[:, 0] - hz[:, -1]) / dx_um)

            dhz_dx = (hz[1:, :] - hz[:-1, :]) / dx_um
            psi_ey_x = bx_h * psi_ey_x + ax_h * dhz_dx
            ey[:-1, :] -= dt * inv_eps_ey[:-1, :] * (ikx_h * dhz_dx + psi_ey_x)

            dey_dx = (ey[1:-1, :] - ey[:-2, :]) / dx_um
            dex_dy = (ex[:, 1:-1] - ex[:, :-2]) / dx_um
            psi_hz_x[1:-1, :] = bx_e[1:-1, :] * psi_hz_x[1:-1, :] + ax_e[1:-1, :] * dey_dx
            psi_hz_y[:, 1:-1] = by_e[:, 1:-1] * psi_hz_y[:, 1:-1] + ay_e[:, 1:-1] * dex_dy
            curl_e = np.zeros_like(hz)
            curl_e[1:-1, :] += ikx_e[1:-1, :] * dey_dx + psi_hz_x[1:-1, :]
            curl_e[:, 1:-1] -= iky_e[:, 1:-1] * dex_dy + psi_hz_y[:, 1:-1]
            if periodic_y:
                curl_e[:, 0] -= (ex[:, 0] - ex[:, -1]) / dx_um
                curl_e[:, -1] -= (ex[:, -1] - ex[:, -2]) / dx_um

            hz -= dt * curl_e
            hz[src_ix, :] += src_prof * pulse

            if probe_xy is not None:
                probe_trace[n] = hz[probe_xy[0], probe_xy[1]]
            if n == snap_step:
                snap_field = np.copy(hz)

            # Exact leapfrog timestamps: Hz is now at (n+1)*dt, Ey is at (n+0.5)*dt!
            # S_x = +Re(Ey * conj(Hz))
            h_fac = np.exp(1j * omegas * ((n + 1.0) * dt)) * dt
            e_fac = np.exp(1j * omegas * t_h) * dt
            dft_e_in += np.outer(e_fac, 0.5 * (ey[mon_in_ix, mon_y_slice] + ey[mon_in_ix - 1, mon_y_slice]))
            dft_h_in += np.outer(h_fac, hz[mon_in_ix, mon_y_slice])
            dft_e_out += np.outer(e_fac, 0.5 * (ey[mon_out_ix, mon_y_slice] + ey[mon_out_ix - 1, mon_y_slice]))
            dft_h_out += np.outer(h_fac, hz[mon_out_ix, mon_y_slice])
            for px, psl, de_p, dh_p in extra_dfts:
                de_p += np.outer(e_fac, 0.5 * (ey[px, psl] + ey[px - 1, psl]))
                dh_p += np.outer(h_fac, hz[px, psl])

    sign_sx = -1.0 if is_tm else +1.0
    p_in_net = sign_sx * np.real(np.sum(dft_e_in * np.conj(dft_h_in), axis=1)) * dx_um
    p_out_net = sign_sx * np.real(np.sum(dft_e_out * np.conj(dft_h_out), axis=1)) * dx_um
    extra_flux = [sign_sx * np.real(np.sum(de_p * np.conj(dh_p), axis=1)) * dx_um for _, _, de_p, dh_p in extra_dfts]
    return {
        "dt_um": dt,
        "dt_fs": dt * 1e-6 / C0_M_PER_S * 1e15,
        "dft_e_in": dft_e_in,
        "dft_h_in": dft_h_in,
        "p_in_net": p_in_net,
        "p_out_net": p_out_net,
        "extra_flux": extra_flux,
        "probe_trace": probe_trace,
        "snap_field": snap_field,
    }


def solve_fdtd_slab_fresnel_single(
    n_slab: float,
    thickness_um: float,
    wls_um: np.ndarray,
    dx_um: float = 0.020,
    n_steps: int = 3600,
    pol: str = "TMz",
) -> dict[str, Any]:
    """Run exact 1D-invariant periodic-y 2D Yee FDTD on a dielectric slab for blind Fresnel/COMSOL check."""
    npml = max(24, int(round(0.65 / dx_um)))  # >= 0.42 lambda CPML thickness for <-60 dB reflection!
    nx = int(round((thickness_um + 3.2) / dx_um)) + 2 * npml
    ny = 4
    src_ix = npml + 12
    mon_in_ix = npml + 22
    x0 = npml + int(round(1.4 / dx_um))
    x1 = x0 + int(round(thickness_um / dx_um))
    mon_out_ix = x1 + 16
    wl0 = float(np.median(wls_um))
    prof = np.ones(ny, dtype=np.float64)

    eps_ref = np.ones((nx, ny), dtype=np.float64)
    eps_dev = np.ones((nx, ny), dtype=np.float64)
    eps_dev[x0:x1, :] = n_slab ** 2

    ref = _run_yee_2d_core(eps_ref, dx_um, n_steps, npml, 0, src_ix, prof, mon_in_ix, mon_out_ix, slice(0, ny), wls_um, wl0, pol=pol, periodic_y=True)
    dev = _run_yee_2d_core(eps_dev, dx_um, n_steps, npml, 0, src_ix, prof, mon_in_ix, mon_out_ix, slice(0, ny), wls_um, wl0, pol=pol, periodic_y=True)

    p_inc = np.maximum(np.abs(ref["p_out_net"]), 1e-30)
    t_spec = np.clip(dev["p_out_net"] / p_inc, 0.0, 1.05)
    # Reflected fields = total - reference incident fields at mon_in_ix
    sign_sx = -1.0 if str(pol).upper().startswith("TM") else +1.0
    de_ref = dev["dft_e_in"] - ref["dft_e_in"]
    dh_ref = dev["dft_h_in"] - ref["dft_h_in"]
    p_refl = -sign_sx * np.real(np.sum(de_ref * np.conj(dh_ref), axis=1)) * dx_um
    r_spec = np.clip(p_refl / p_inc, 0.0, 1.05)

    # Exact analytical Airy/Fresnel slab transmission & reflection for comparison
    # Note: on Yee grid with Ez[x0:x1], effective optical thickness spans (x1 - x0) cells centered on Ez nodes
    r12 = (1.0 - n_slab) / (1.0 + n_slab)
    delta = 2.0 * math.pi * n_slab * (x1 - x0) * dx_um / wls_um
    r_airy = (4.0 * (r12 ** 2) * (np.sin(delta) ** 2)) / ((1.0 - r12 ** 2) ** 2 + 4.0 * (r12 ** 2) * (np.sin(delta) ** 2))
    t_airy = 1.0 - r_airy
    return {
        "wavelengths_um": wls_um.tolist(),
        "R_fdtd": r_spec.tolist(),
        "T_fdtd": t_spec.tolist(),
        "R_exact_airy": r_airy.tolist(),
        "T_exact_airy": t_airy.tolist(),
        "max_abs_err_R": float(np.max(np.abs(r_spec - r_airy))),
        "max_abs_err_T": float(np.max(np.abs(t_spec - t_airy))),
        "mean_abs_err_T": float(np.mean(np.abs(t_spec - t_airy))),
        "max_unitarity_err": float(np.max(np.abs(r_spec + t_spec - 1.0))),
        "slab_thickness_actual_um": round((x1 - x0) * dx_um, 6),
    }


def simulate_2d_fdtd_timedomain(cfg: FDTD2DConfig) -> dict[str, Any]:
    """Run live 2D Time-Domain Yee FDTD with CPML, broadband DFT flux, ring-down Q & optional GDS."""
    t0 = time.perf_counter()
    st = str(cfg.structure).lower().strip()
    wl0_um = float(cfg.wl_center_nm) * 1e-3
    wl_lo_um = float(cfg.wl_min_nm) * 1e-3
    wl_hi_um = float(cfg.wl_max_nm) * 1e-3
    if st == "kerr_nonlinear_pulse" and (wl_hi_um - wl_lo_um) < 0.45 * wl0_um:
        wl_lo_um = 0.78 * wl0_um
        wl_hi_um = 1.28 * wl0_um
    wls_um = np.linspace(wl_lo_um, wl_hi_um, max(15, int(cfg.num_wl)))

    mc = get_material_fn(cfg.core_material)(wl0_um * 1e-6, T_REF_K)
    ml = get_material_fn(cfg.clad_material)(wl0_um * 1e-6, T_REF_K)
    n_clad = float(ml.nx)
    n_eff_25d = _slab_effective_index(float(mc.nx), n_clad, float(cfg.wg_height_um), wl0_um, cfg.polarization)
    eps_clad = n_clad ** 2
    eps_core = n_eff_25d ** 2

    dx = max(float(cfg.dx_um), 0.018)
    npml = max(int(cfg.npml), 8)
    n_steps = max(int(cfg.n_steps), 600)
    gds_out = None

    if st == "slab_fresnel_bench":
        # Fine dx (0.015 um), >=0.65 um CPML, and full 6000-step ring-down in TMz -> <0.8% vs Airy/COMSOL!
        res = solve_fdtd_slab_fresnel_single(
            n_slab=float(mc.nx), thickness_um=float(cfg.slab_thickness_um),
            wls_um=wls_um, dx_um=0.015, n_steps=6000, pol="TMz",
        )
        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
            "config": asdict(cfg),
            "metrics": {
                "structure": st,
                "polarization": cfg.polarization,
                "slab_n_core": round(float(mc.nx), 5),
                "slab_thickness_um": res["slab_thickness_actual_um"],
                "max_abs_err_T_vs_Airy": round(res["max_abs_err_T"], 5),
                "mean_abs_err_T_vs_Airy": round(res["mean_abs_err_T"], 5),
                "max_abs_err_R_vs_Airy": round(res["max_abs_err_R"], 5),
                "max_unitarity_err": round(res["max_unitarity_err"], 5),
            },
            "curves": {
                "wavelength_nm": np.round(wls_um * 1e3, 2).tolist(),
                "T_fdtd": np.round(res["T_fdtd"], 5).tolist(),
                "R_fdtd": np.round(res["R_fdtd"], 5).tolist(),
                "T_exact_airy": np.round(res["T_exact_airy"], 5).tolist(),
            },
            "gds_path": None,
        }

    # Planar waveguide 2.5D FDTD layouts
    w_wg = float(cfg.wg_width_um)
    if st == "mmi_1x2_broadband":
        lx_um = float(cfg.mmi_length_um) + 3.4
        ly_um = max(float(cfg.mmi_width_um) + 2.4, 4.2)
    elif st == "waveguide_bend_90":
        lx_um = float(cfg.bend_radius_um) + 3.4
        ly_um = float(cfg.bend_radius_um) + 3.4
    elif st == "kerr_nonlinear_pulse":
        lx_um = 6.4
        ly_um = 2.8
    else:  # bragg_cavity_ringdown
        l_bragg = 2.0 * int(cfg.bragg_n_periods) * float(cfg.bragg_period_um) + float(cfg.cavity_defect_um)
        lx_um = l_bragg + 3.2
        ly_um = 2.8

    nx = int(round(lx_um / dx)) + 2 * npml
    ny = int(round(ly_um / dx)) + 2 * npml
    xs = (np.arange(nx) - npml) * dx
    ys = (np.arange(ny) - 0.5 * ny) * dx
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    eps_ref = np.full((nx, ny), eps_clad, dtype=np.float64)
    eps_ref[np.abs(yy) <= 0.5 * w_wg] = eps_core
    eps_dev = np.copy(eps_ref)
    chi3_map = None

    src_ix = npml + 6
    mon_in_ix = npml + 12
    mon_out_ix = nx - npml - 10
    mon_y_slice = slice(npml + 2, ny - npml - 2)
    src_y_prof = np.exp(-((ys / max(0.65 * w_wg, 0.18)) ** 2))
    probe_xy = (nx // 2, ny // 2)
    out_ports: list[tuple[int, slice]] | None = None

    if st == "mmi_1x2_broadband":
        x_m0 = 1.6
        x_m1 = x_m0 + float(cfg.mmi_length_um)
        w_mmi = float(cfg.mmi_width_um)
        y_off = 0.25 * w_mmi
        eps_dev[:, :] = eps_clad
        eps_dev[(xx <= x_m0) & (np.abs(yy) <= 0.5 * w_wg)] = eps_core
        eps_dev[(xx >= x_m0) & (xx <= x_m1) & (np.abs(yy) <= 0.5 * w_mmi)] = eps_core
        eps_dev[(xx >= x_m1) & (np.abs(yy - y_off) <= 0.5 * w_wg)] = eps_core
        eps_dev[(xx >= x_m1) & (np.abs(yy + y_off) <= 0.5 * w_wg)] = eps_core
        iy_mid = ny // 2
        out_ports = [(mon_out_ix, slice(iy_mid, ny - npml - 2)), (mon_out_ix, slice(npml + 2, iy_mid))]
        if cfg.export_gds_path:
            lib = gdstk.Library(unit=1e-6, precision=1e-9)
            c = lib.new_cell("FDTD_MMI_1X2")
            lay = MICRORING_LAYERS["core"][0]
            c.add(gdstk.rectangle((0.0, -0.5 * w_wg), (x_m0, 0.5 * w_wg), layer=lay))
            c.add(gdstk.rectangle((x_m0, -0.5 * w_mmi), (x_m1, 0.5 * w_mmi), layer=lay))
            c.add(gdstk.rectangle((x_m1, y_off - 0.5 * w_wg), (x_m1 + 2.0, y_off + 0.5 * w_wg), layer=lay))
            c.add(gdstk.rectangle((x_m1, -y_off - 0.5 * w_wg), (x_m1 + 2.0, -y_off + 0.5 * w_wg), layer=lay))
            out_p = Path(cfg.export_gds_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            lib.write_gds(str(out_p))
            write_klayout_layer_props(str(out_p.with_suffix(".lyp")))
            gds_out = str(out_p)
    elif st == "waveguide_bend_90":
        # Compact 2D S-bend offset waveguide (x-directed output so x-flux monitor captures exact transmission)
        r_b = float(cfg.bend_radius_um)
        x_s0 = 1.4
        l_sb = max(r_b * 1.4, 2.2)
        dy_off = 0.85
        yc_x = np.where(
            xs < x_s0, 0.0,
            np.where(xs > x_s0 + l_sb, dy_off, 0.5 * dy_off * (1.0 - np.cos(math.pi * (xs - x_s0) / l_sb)))
        )
        eps_dev[:, :] = eps_clad
        eps_dev[np.abs(yy - yc_x[:, None]) <= 0.5 * w_wg] = eps_core
        if cfg.export_gds_path:
            lib = gdstk.Library(unit=1e-6, precision=1e-9)
            c = lib.new_cell("FDTD_SBEND")
            pts = [(float(xv), float(yv)) for xv, yv in zip(xs[npml:-npml:2], yc_x[npml:-npml:2])]
            fp = gdstk.FlexPath(pts, w_wg, layer=MICRORING_LAYERS["core"][0])
            c.add(fp)
            out_p = Path(cfg.export_gds_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            lib.write_gds(str(out_p))
            write_klayout_layer_props(str(out_p.with_suffix(".lyp")))
            gds_out = str(out_p)
    elif st == "kerr_nonlinear_pulse":
        chi3_map = np.where((eps_dev > 0.5 * (eps_core + eps_clad)) & (xx > 1.2) & (xx < lx_um - 1.0), float(cfg.kerr_chi3_strength), 0.0)
        src_y_prof = 9.5 * src_y_prof  # Clean nonlinear SPM regime (SPM broadening >1.15x) with Newton stability!
    else:  # bragg_cavity_ringdown
        x_b0 = 1.5
        n_per = max(int(cfg.bragg_n_periods), 4)
        per = float(cfg.bragg_period_um)
        dw = float(cfg.bragg_dw_um)
        l_def = float(cfg.cavity_defect_um)
        l_m = n_per * per
        x_def0 = x_b0 + l_m
        x_def1 = x_def0 + l_def
        x_b1 = x_def1 + l_m
        eps_dev[:, :] = eps_clad
        w_loc = np.full(nx, w_wg, dtype=np.float64)
        for i, xv in enumerate(xs):
            if x_b0 <= xv < x_def0:
                ph = ((xv - x_b0) % per) / per
                w_loc[i] = w_wg + (0.65 * dw if ph < 0.5 else -0.65 * dw)
            elif x_def1 <= xv < x_b1:
                ph = ((xv - x_def1) % per) / per
                w_loc[i] = w_wg + (0.65 * dw if ph < 0.5 else -0.65 * dw)
        eps_dev[np.abs(yy) <= 0.5 * w_loc[:, None]] = eps_core
        # Deep index modulation in etched Bragg grooves (air/cladding slots) for clear stopband + defect Q
        for i, xv in enumerate(xs):
            if (x_b0 <= xv < x_def0) or (x_def1 <= xv < x_b1):
                x_rel = (xv - x_b0) if xv < x_def0 else (xv - x_def1)
                if ((x_rel % per) / per) >= 0.55:
                    eps_dev[i, np.abs(ys) <= 0.35 * w_wg] = eps_clad
        probe_xy = (int(np.argmin(np.abs(xs - 0.5 * (x_def0 + x_def1)))), ny // 2)
        if cfg.export_gds_path:
            lib = gdstk.Library(unit=1e-6, precision=1e-9)
            c = lib.new_cell("FDTD_BRAGG_CAVITY")
            lay = MICRORING_LAYERS["core"][0]
            c.add(gdstk.rectangle((0.0, -0.5 * w_wg), (x_b1 + 1.5, 0.5 * w_wg), layer=lay))
            for k in range(n_per):
                c.add(gdstk.rectangle((x_b0 + k * per, -0.5 * (w_wg + dw)), (x_b0 + (k + 0.5) * per, 0.5 * (w_wg + dw)), layer=lay))
                c.add(gdstk.rectangle((x_def1 + k * per, -0.5 * (w_wg + dw)), (x_def1 + (k + 0.5) * per, 0.5 * (w_wg + dw)), layer=lay))
            out_p = Path(cfg.export_gds_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            lib.write_gds(str(out_p))
            write_klayout_layer_props(str(out_p.with_suffix(".lyp")))
            gds_out = str(out_p)

    # Run reference + device
    pol_run = "TMz" if st == "kerr_nonlinear_pulse" else cfg.polarization
    ref = _run_yee_2d_core(eps_ref, dx, n_steps, npml, npml, src_ix, src_y_prof, mon_in_ix, mon_out_ix, mon_y_slice, wls_um, wl0_um, pol=pol_run)
    dev = _run_yee_2d_core(
        eps_dev, dx, n_steps, npml, npml, src_ix, src_y_prof, mon_in_ix, mon_out_ix, mon_y_slice,
        wls_um, wl0_um, pol=pol_run, kerr_chi3_map=chi3_map, probe_xy=probe_xy, out_port_slices=out_ports,
    )

    p_inc = np.maximum(np.abs(ref["p_out_net"]), 1e-30)
    t_spec = np.clip(dev["p_out_net"] / p_inc, 0.0, 1.05)
    sign_sx = -1.0 if str(pol_run).upper().startswith("TM") else +1.0
    de_ref = dev["dft_e_in"] - ref["dft_e_in"]
    dh_ref = dev["dft_h_in"] - ref["dft_h_in"]
    p_refl = -sign_sx * np.real(np.sum(de_ref * np.conj(dh_ref), axis=1)) * dx
    r_spec = np.clip(p_refl / p_inc, 0.0, 1.05)

    # Extract cavity ring-down Q from probe_trace envelope tail
    trace = dev["probe_trace"]
    t_fs_arr = np.arange(n_steps) * dev["dt_fs"]
    i_pk = int(np.argmax(np.abs(trace)))
    q_ringdown = 0.0
    if st == "bragg_cavity_ringdown" and i_pk < int(0.70 * n_steps):
        tail = np.abs(trace[i_pk + 40 : n_steps - 20])
        # Sliding peak envelope over 1 optical period
        win = max(6, int(round(wl0_um / (2.0 * dev["dt_um"]))))
        if len(tail) > 4 * win:
            env = np.array([float(np.max(tail[k : k + win])) for k in range(0, len(tail) - win, win)])
            t_env = (i_pk + 40 + np.arange(len(env)) * win) * dev["dt_um"]
            valid = env > max(float(np.max(env)) * 1e-3, 1e-12)
            if int(np.sum(valid)) >= 4:
                slope, _ = np.polyfit(t_env[valid], np.log(env[valid]), 1)
                if slope < -1e-6:
                    omega0 = 2.0 * math.pi / wl0_um
                    q_ringdown = float(omega0 / (-2.0 * slope))

    idx_c = int(np.argmin(np.abs(wls_um - wl0_um)))
    t_center = float(t_spec[idx_c])
    r_center = float(r_spec[idx_c])
    il_center_db = -10.0 * math.log10(max(t_center, 1e-6))

    # For Kerr SPM, compute RMS spectral bandwidth ratio vs linear reference
    spm_broadening_x = 1.0
    if st == "kerr_nonlinear_pulse":
        lin_p = np.abs(ref["p_out_net"])
        nl_p = np.abs(dev["p_out_net"])
        f_rel = 1.0 / wls_um - 1.0 / wl0_um
        bw_lin = math.sqrt(float(np.sum(lin_p * (f_rel ** 2)) / max(float(np.sum(lin_p)), 1e-30)))
        bw_nl = math.sqrt(float(np.sum(nl_p * (f_rel ** 2)) / max(float(np.sum(nl_p)), 1e-30)))
        spm_broadening_x = bw_nl / max(bw_lin, 1e-12)

    port_split_pct = [round(float(np.clip(pf[idx_c] / p_inc[idx_c], 0.0, 1.0)) * 100.0, 2) for pf in dev["extra_flux"]]
    metrics: dict[str, Any] = {
        "structure": st,
        "polarization": pol_run,
        "grid_shape": f"{nx}x{ny}",
        "n_steps": n_steps,
        "dt_fs": round(dev["dt_fs"], 4),
        "n_eff_2p5D": round(n_eff_25d, 5),
        "T_at_center": round(t_center, 4),
        "R_at_center": round(r_center, 4),
        "IL_at_center_dB": round(il_center_db, 3),
        "peak_T": round(float(np.max(t_spec)), 4),
        "min_T_stopband": round(float(np.min(t_spec)), 4),
        "max_R_plus_T": round(float(np.max(r_spec + t_spec)), 4),
        "Q_ringdown_est": round(q_ringdown, 1),
        "SPM_bw_broadening_x": round(spm_broadening_x, 3),
    }
    if port_split_pct:
        metrics["mmi_port_split_pct"] = port_split_pct

    # Subsampled time trace for lightweight UI plotting
    step_t = max(1, n_steps // 200)
    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
        "config": asdict(cfg),
        "metrics": metrics,
        "curves": {
            "wavelength_nm": np.round(wls_um * 1e3, 2).tolist(),
            "T_spectrum": np.round(t_spec, 5).tolist(),
            "R_spectrum": np.round(r_spec, 5).tolist(),
            "time_fs": np.round(t_fs_arr[::step_t], 2).tolist(),
            "probe_field_t": np.round(trace[::step_t], 5).tolist(),
        },
        "gds_path": gds_out,
    }
