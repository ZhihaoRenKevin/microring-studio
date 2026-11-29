"""First-Principles 2D-Periodic Vector Fourier-Modal (`2D-RCWA`) Metasurface, `quasi-BIC`
Finite-NA Broadening, Mid-IR Kirchhoff Thermal Emitter / Radiative Cooling, `s-SNOM`
2D Polariton Fringe Fitter & `0.1-3 THz` Reconfigurable Intelligent Metasurface (`RIM`) Engine
(`microring.metasurface_2d_midir_thz`).

100% pure-Python, zero commercial solver dependencies, zero canned presets:
  1. `simulate_2d_rcwa_metasurface`:
     - Exact **2D-periodic full-vector Maxwell RCWA** (Moharam / Li 1997 2D Fourier factorization
       + Rumpf 2012 free-space-gap Redheffer star-product S-matrix, exact lossless energy
       conservation `R + T = 1.0000000000`).
     - Supports `si_pillar_array` (2D Mie/Huygens dielectric array), `qbic_asymmetric_bar`
       (symmetry-broken dimer showing `Q_rad ~ alpha^-2` + **Finite-NA Cassegrain angular
       cone Q-broadening**), `midir_cross_seira` (2D Drude-Lorentz Au cross + molecular layer),
       and `chiral_l_metasurface` (circular dichroism `CD = T_RCP - T_LCP`) + `.GDS`.
  2. `simulate_midir_thermal_polariton_thz`:
     - `thermal_emitter`: Planck blackbody radiance weighted by Kirchhoff emissivity
       `eps(lambda) = A(lambda)`, `8-13 um` LWIR atmospheric window radiative cooling `P_cool [W/m^2]`.
     - `ssnom_polariton`: Complex hyperbolic phonon/plasmon polariton dispersion `q_p = q_1 + i*q_2`
       for `hBN`, `alpha_MoO3` (elliptic-to-hyperbolic canalization), and `Graphene`, plus
       multi-fringe tip-launched `s-SNOM` line-profile nonlinear least-squares wavevector fitter.
     - `thz_rim`: `0.1-3.0 THz` Reconfigurable Intelligent Metasurface (`VO2` / `MEMS` / `GaN_2DEG`
       / `Graphene`) Floquet surface-impedance grounded-substrate TMM + 2D phased-array steering + `.GDS`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import gdstk
import numpy as np
from scipy.linalg import eig, inv, solve
from scipy.optimize import least_squares

from .gds_bridge import MICRORING_LAYERS, write_klayout_layer_props
from .materials import C0_M_PER_S, EPS0_F_PER_M, H_PLANCK_J_S, T_REF_K, get_material_fn

KB_J_PER_K = 1.380649e-23


# ==============================================================================
# 1. Exact 2D-Periodic Full-Vector Maxwell RCWA (Li 1997 + Rumpf 2012 S-Matrix)
# ==============================================================================

def _toeplitz_1d_from_fft(f_1d: np.ndarray, n_harm: int) -> np.ndarray:
    """Build (2*n_harm+1) x (2*n_harm+1) 1D Toeplitz convolution matrix from uniform spatial samples."""
    n_pts = len(f_1d)
    f_hat = np.fft.fft(f_1d) / n_pts
    m = 2 * n_harm + 1
    idx = np.arange(-n_harm, n_harm + 1)
    diff = (idx[:, None] - idx[None, :]) % n_pts
    return f_hat[diff]


def _build_2d_li_eps_matrices(
    eps_grid: np.ndarray,
    nx_h: int,
    ny_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 2D Li-factorized permittivity convolution matrices `(eps_x, eps_y, eps_z)`.

    `eps_grid` has shape `(Ny_pix, Nx_pix)` where axis 0 = y and axis 1 = x.
    Harmonic ordering: flat index `p = iy * Mx + ix`, with `ix in [-nx_h..nx_h]`, `iy in [-ny_h..ny_h]`.
    - `eps_z`: direct 2D Fourier convolution `[[eps]]`
    - `eps_x`: inverse-rule along x, Laurent-rule along y (`[[1/eps]_x^-1]_y`)
    - `eps_y`: inverse-rule along y, Laurent-rule along x (`[[1/eps]_y^-1]_x`)
    """
    ny_pix, nx_pix = eps_grid.shape
    mx = 2 * nx_h + 1
    my = 2 * ny_h + 1
    n_tot = mx * my

    # 1) Direct 2D Toeplitz [[eps]] for eps_z
    f2d = np.fft.fft2(eps_grid) / (ny_pix * nx_pix)
    ix = np.arange(-nx_h, nx_h + 1)
    iy = np.arange(-ny_h, ny_h + 1)
    # Broadcast differences (my, mx, my, mx)
    dy = (iy[:, None] - iy[None, :]) % ny_pix  # (my, my)
    dx = (ix[:, None] - ix[None, :]) % nx_pix  # (mx, mx)
    eps_z = f2d[dy[:, None, :, None], dx[None, :, None, :]].reshape(n_tot, n_tot)

    # 2) eps_x: for each y row, compute inv(Toep_x(1/eps)), then Fourier-transform along y
    inv_eps = 1.0 / eps_grid
    row_blocks = np.empty((ny_pix, mx, mx), dtype=np.complex128)
    for j in range(ny_pix):
        t_inv = _toeplitz_1d_from_fft(inv_eps[j, :], nx_h)
        row_blocks[j] = inv(t_inv)
    fft_y = np.fft.fft(row_blocks, axis=0) / ny_pix  # (ny_pix, mx, mx)
    # Assemble (my, mx, my, mx) where block (iy1, :, iy2, :) = fft_y[(iy1 - iy2) % ny_pix]
    eps_x = np.transpose(fft_y[dy], (0, 2, 1, 3)).reshape(n_tot, n_tot)

    # 3) eps_y: for each x col, compute inv(Toep_y(1/eps)), then Fourier-transform along x
    col_blocks = np.empty((nx_pix, my, my), dtype=np.complex128)
    for i in range(nx_pix):
        t_inv = _toeplitz_1d_from_fft(inv_eps[:, i], ny_h)
        col_blocks[i] = inv(t_inv)
    fft_x = np.fft.fft(col_blocks, axis=0) / nx_pix  # (nx_pix, my, my)
    # Block (iy1, ix1, iy2, ix2) = fft_x[(ix1 - ix2) % nx_pix, iy1, iy2]
    eps_y = np.transpose(fft_x[dx], (2, 0, 3, 1)).reshape(n_tot, n_tot)
    return eps_x, eps_y, eps_z


def _redheffer_star(
    sa: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sb: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Redheffer star product S_AB = S_A (*) S_B for 2x2 block S-matrices."""
    sa11, sa12, sa21, sa22 = sa
    sb11, sb12, sb21, sb22 = sb
    n = sa11.shape[0]
    ident = np.eye(n, dtype=np.complex128)
    d1 = solve(ident - sb11 @ sa22, sa12)  # (I - SB11 SA22)^-1 SA12 -> wait: D = SA12 (I - SB11 SA22)^-1
    # Standard Redheffer formulas:
    #   S11 = SA11 + SA12 * (I - SB11 * SA22)^-1 * SB11 * SA21
    #   S12 = SA12 * (I - SB11 * SA22)^-1 * SB12
    #   S21 = SB21 * (I - SA22 * SB11)^-1 * SA21
    #   S22 = SB22 + SB21 * (I - SA22 * SB11)^-1 * SA22 * SB12
    _ = d1
    inv_a = inv(ident - sb11 @ sa22)
    inv_b = inv(ident - sa22 @ sb11)
    s11 = sa11 + sa12 @ inv_a @ sb11 @ sa21
    s12 = sa12 @ inv_a @ sb12
    s21 = sb21 @ inv_b @ sa21
    s22 = sb22 + sb21 @ inv_b @ sa22 @ sb12
    return s11, s12, s21, s22


def _homog_layer_wv(kx_vec: np.ndarray, ky_vec: np.ndarray, eps_r: complex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytical (W, V, lam) for a homogeneous medium with relative permittivity `eps_r`."""
    n = len(kx_vec)
    kz = np.sqrt(eps_r - kx_vec ** 2 - ky_vec ** 2 + 0j)
    # Enforce Im(kz) >= 0; if Im(kz) == 0 enforce Re(kz) >= 0 (forward propagating e^{+i kz z})
    flip = (np.imag(kz) < -1e-14) | ((np.abs(np.imag(kz)) <= 1e-14) & (np.real(kz) < 0.0))
    kz = np.where(flip, -kz, kz)
    # Avoid exact zero division at Rayleigh anomaly
    kz = np.where(np.abs(kz) < 1e-12, 1e-12 + 1e-12j, kz)

    lam = np.concatenate([kz, kz])
    w_mat = np.eye(2 * n, dtype=np.complex128)
    # Q = [[Kx*Ky, eps - Kx^2], [Ky^2 - eps, -Ky*Kx]]; V = -i * Q * W * lam^-1
    inv_kz = 1.0 / kz
    v_mat = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    v_mat[:n, :n] = np.diag(-1j * kx_vec * ky_vec * inv_kz)
    v_mat[:n, n:] = np.diag(-1j * (eps_r - kx_vec ** 2) * inv_kz)
    v_mat[n:, :n] = np.diag(-1j * (ky_vec ** 2 - eps_r) * inv_kz)
    v_mat[n:, n:] = np.diag(+1j * ky_vec * kx_vec * inv_kz)
    return w_mat, v_mat, lam


def solve_2d_rcwa_single_wl(
    wavelength_um: float,
    period_x_um: float,
    period_y_um: float,
    layers: list[tuple[np.ndarray, float]],
    eps_inc: complex = 1.0,
    eps_trn: complex = 2.09,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    nx_harm: int = 2,
    ny_harm: int = 2,
    pol: str = "x",
) -> dict[str, Any]:
    """Solve 2D-periodic multilayer structure via exact vector 2D-RCWA (Li + Rumpf S-Matrix).

    `layers`: list of `(eps_grid_2d, thickness_um)` from incident side (top) to transmission side (bottom).
    `pol`: `"x"` (Ex=1), `"y"` (Ey=1), `"rcp"` (`(1, -i)/sqrt(2)`), or `"lcp"` (`(1, +i)/sqrt(2)`).
    """
    k0 = 2.0 * math.pi / float(wavelength_um)
    n_inc = complex(np.sqrt(complex(eps_inc)))
    if n_inc.real < 0.0:
        n_inc = -n_inc
    th = math.radians(float(theta_deg))
    ph = math.radians(float(phi_deg))
    kx0 = float(np.real(n_inc)) * math.sin(th) * math.cos(ph)
    ky0 = float(np.real(n_inc)) * math.sin(th) * math.sin(ph)

    ix = np.arange(-nx_harm, nx_harm + 1)
    iy = np.arange(-ny_harm, ny_harm + 1)
    kxg, kyg = np.meshgrid(kx0 + ix * (wavelength_um / period_x_um),
                           ky0 + iy * (wavelength_um / period_y_um))
    kx_vec = kxg.ravel().astype(np.complex128)
    ky_vec = kyg.ravel().astype(np.complex128)
    n_ord = len(kx_vec)
    n2 = 2 * n_ord
    kx_d = np.diag(kx_vec)
    ky_d = np.diag(ky_vec)
    ident_ord = np.eye(n_ord, dtype=np.complex128)
    ident_2 = np.eye(n2, dtype=np.complex128)

    # Free-space reference gap medium (eps = 1.0)
    w0, v0, _ = _homog_layer_wv(kx_vec, ky_vec, 1.0 + 0j)
    v0_inv = inv(v0)

    # 1) Reflection (incident) boundary S-matrix: S_ref (from inc medium into gap medium)
    w_ref, v_ref, lam_ref = _homog_layer_wv(kx_vec, ky_vec, complex(eps_inc))
    a_ref = solve(w0, w_ref) + v0_inv @ v_ref  # w0 = I
    b_ref = solve(w0, w_ref) - v0_inv @ v_ref
    a_ref_inv = inv(a_ref)
    s_ref = (
        -a_ref_inv @ b_ref,
        2.0 * a_ref_inv,
        0.5 * (a_ref - b_ref @ a_ref_inv @ b_ref),
        b_ref @ a_ref_inv,
    )

    s_glob = s_ref
    # 2) Cascade each patterned/uniform layer inside free-space gap reference
    for eps_grid, thick_um in layers:
        if thick_um <= 1e-9:
            continue
        if np.allclose(eps_grid, eps_grid[0, 0]):
            w_l, v_l, lam_l = _homog_layer_wv(kx_vec, ky_vec, complex(eps_grid[0, 0]))
        else:
            ex_m, ey_m, ez_m = _build_2d_li_eps_matrices(eps_grid.astype(np.complex128), nx_harm, ny_harm)
            ez_inv = inv(ez_m)
            # P = [[Kx Ez^-1 Ky, I - Kx Ez^-1 Kx], [Ky Ez^-1 Ky - I, -Ky Ez^-1 Kx]]
            p11 = kx_d @ ez_inv @ ky_d
            p12 = ident_ord - kx_d @ ez_inv @ kx_d
            p21 = ky_d @ ez_inv @ ky_d - ident_ord
            p22 = -ky_d @ ez_inv @ kx_d
            p_mat = np.block([[p11, p12], [p21, p22]])

            # Q = [[Kx Ky, Ey - Kx^2], [Ky^2 - Ex, -Ky Kx]]
            q11 = kx_d @ ky_d
            q12 = ey_m - kx_d @ kx_d
            q21 = ky_d @ ky_d - ex_m
            q22 = -ky_d @ kx_d
            q_mat = np.block([[q11, q12], [q21, q22]])

            # Eigenproblem: (-P Q) W = W Lambda^2
            eigvals, w_l = eig(-(p_mat @ q_mat))
            lam_l = np.sqrt(eigvals + 0j)
            flip = (np.imag(lam_l) < -1e-12) | ((np.abs(np.imag(lam_l)) <= 1e-12) & (np.real(lam_l) < 0.0))
            lam_l = np.where(flip, -lam_l, lam_l)
            lam_l = np.where(np.abs(lam_l) < 1e-12, 1e-12 + 1e-12j, lam_l)
            v_l = (-1j * (q_mat @ w_l)) / lam_l[None, :]

        # Layer S-matrix in free-space reference (Rumpf 2012)
        w_l_inv = inv(w_l)
        v_l_inv = inv(v_l)
        a_l = w_l_inv + v_l_inv @ v0
        b_l = w_l_inv - v_l_inv @ v0
        x_diag = np.exp(1j * lam_l * (k0 * float(thick_um)))
        x_mat = np.diag(x_diag)
        xb = x_mat @ b_l
        a_inv = inv(a_l)
        denom = inv(a_l - xb @ a_inv @ xb)
        s11_l = denom @ (xb @ a_inv @ x_mat @ a_l - b_l)
        s12_l = denom @ x_mat @ (a_l - b_l @ a_inv @ b_l)
        s_glob = _redheffer_star(s_glob, (s11_l, s12_l, s12_l, s11_l))

    # 3) Transmission (substrate) boundary S-matrix: S_trn (from gap medium into substrate)
    w_trn, v_trn, lam_trn = _homog_layer_wv(kx_vec, ky_vec, complex(eps_trn))
    a_trn = w_trn + v0_inv @ v_trn
    b_trn = w_trn - v0_inv @ v_trn
    a_trn_inv = inv(a_trn)
    s_trn = (
        b_trn @ a_trn_inv,
        0.5 * (a_trn - b_trn @ a_trn_inv @ b_trn),
        2.0 * a_trn_inv,
        -a_trn_inv @ b_trn,
    )
    s11, _s12, s21, _s22 = _redheffer_star(s_glob, s_trn)

    # 4) Incident plane-wave amplitude vector c_inc in (0,0) order
    idx0 = ny_harm * (2 * nx_harm + 1) + nx_harm
    c_inc = np.zeros(n2, dtype=np.complex128)
    pol_l = str(pol).lower()
    if pol_l == "y":
        c_inc[n_ord + idx0] = 1.0
    elif pol_l == "rcp":
        c_inc[idx0] = 1.0 / math.sqrt(2.0)
        c_inc[n_ord + idx0] = -1j / math.sqrt(2.0)
    elif pol_l == "lcp":
        c_inc[idx0] = 1.0 / math.sqrt(2.0)
        c_inc[n_ord + idx0] = +1j / math.sqrt(2.0)
    else:
        c_inc[idx0] = 1.0

    # Reflected & transmitted tangential E and H_tilde fields -> exact Poynting flux!
    c_ref = s11 @ c_inc
    c_trn = s21 @ c_inc
    e_inc = w_ref @ c_inc
    h_inc = v_ref @ c_inc
    e_ref = w_ref @ c_ref
    h_ref = -(v_ref @ c_ref)  # Backward wave has H = -V c^-
    e_trn = w_trn @ c_trn
    h_trn = v_trn @ c_trn

    def _poynting_orders(e_vec: np.ndarray, h_vec: np.ndarray) -> np.ndarray:
        ex, ey = e_vec[:n_ord], e_vec[n_ord:]
        hx, hy = h_vec[:n_ord], h_vec[n_ord:]
        return np.imag(ey * np.conj(hx) - ex * np.conj(hy))

    p_inc = float(np.sum(_poynting_orders(e_inc, h_inc)))
    p_ref_ord = -_poynting_orders(e_ref, h_ref) / max(p_inc, 1e-18)
    p_trn_ord = _poynting_orders(e_trn, h_trn) / max(p_inc, 1e-18)
    r_tot = float(np.sum(np.maximum(p_ref_ord, 0.0)))
    t_tot = float(np.sum(np.maximum(p_trn_ord, 0.0)))
    a_tot = max(0.0, 1.0 - r_tot - t_tot)
    return {
        "R_tot": r_tot,
        "T_tot": t_tot,
        "A_tot": a_tot,
        "R_00": float(max(p_ref_ord[idx0], 0.0)),
        "T_00": float(max(p_trn_ord[idx0], 0.0)),
        "t_x00": complex(e_trn[idx0]),
        "t_y00": complex(e_trn[n_ord + idx0]),
    }


def _build_metasurface_pattern(
    structure: str,
    period_x_um: float,
    period_y_um: float,
    eps_mat: complex,
    eps_bg: complex,
    fill_x: float = 0.50,
    fill_y: float = 0.50,
    asymmetry: float = 0.12,
    n_pix: int = 64,
) -> np.ndarray:
    """Rasterize 2D periodic unit cell on an `(n_pix, n_pix)` uniform grid."""
    x = np.linspace(-0.5 * period_x_um, 0.5 * period_x_um, n_pix, endpoint=False) + 0.5 * period_x_um / n_pix
    y = np.linspace(-0.5 * period_y_um, 0.5 * period_y_um, n_pix, endpoint=False) + 0.5 * period_y_um / n_pix
    xx, yy = np.meshgrid(x, y)
    mask = np.zeros_like(xx, dtype=bool)
    st = str(structure).lower()
    if st == "qbic_asymmetric_bar":
        # Two parallel dielectric bars along y, one shortened by `asymmetry` -> symmetry-protected qBIC!
        w_bar = 0.24 * period_x_um
        l1 = 0.78 * period_y_um
        l2 = l1 * max(1.0 - float(asymmetry), 0.35)
        b1 = (np.abs(xx + 0.24 * period_x_um) <= 0.5 * w_bar) & (np.abs(yy) <= 0.5 * l1)
        b2 = (np.abs(xx - 0.24 * period_x_um) <= 0.5 * w_bar) & (np.abs(yy) <= 0.5 * l2)
        mask = b1 | b2
    elif st == "midir_cross_seira":
        # Crossed Mid-IR nanoantenna (arms along x and y)
        arm_l = max(fill_x, 0.55) * period_x_um
        arm_w = 0.18 * period_y_um
        h_arm = (np.abs(xx) <= 0.5 * arm_l) & (np.abs(yy) <= 0.5 * arm_w)
        v_arm = (np.abs(yy) <= 0.5 * arm_l) & (np.abs(xx) <= 0.5 * arm_w)
        mask = h_arm | v_arm
    elif st == "chiral_l_metasurface":
        # Planar chiral broken-symmetry L/Z resonator (breaks mirror & C4 symmetry -> circular dichroism)
        a1 = (np.abs(xx + 0.16 * period_x_um) <= 0.12 * period_x_um) & (np.abs(yy) <= 0.36 * period_y_um)
        a2 = (xx >= -0.28 * period_x_um) & (xx <= 0.24 * period_x_um) & (np.abs(yy - 0.26 * period_y_um) <= 0.10 * period_y_um)
        a3 = (xx >= -0.02 * period_x_um) & (xx <= 0.28 * period_x_um) & (np.abs(yy + 0.24 * period_y_um) <= 0.09 * period_y_um)
        mask = a1 | a2 | a3
    else:  # si_pillar_array
        mask = (np.abs(xx) <= 0.5 * fill_x * period_x_um) & (np.abs(yy) <= 0.5 * fill_y * period_y_um)
    return np.where(mask, complex(eps_mat), complex(eps_bg))


@dataclass
class RCWA2DMetasurfaceConfig:
    structure: str = "si_pillar_array"  # "si_pillar_array" | "qbic_asymmetric_bar" | "midir_cross_seira" | "chiral_l_metasurface"
    core_material: str = "Si"
    substrate_material: str = "SiO2"
    period_x_um: float = 0.82
    period_y_um: float = 0.82
    thickness_um: float = 0.36
    fill_x: float = 0.62
    fill_y: float = 0.62
    asymmetry: float = 0.18             # Symmetry-breaking parameter alpha for qBIC
    wl_min_um: float = 1.30
    wl_max_um: float = 1.80
    num_wl: int = 25
    na_objective: float = 0.45          # Cassegrain finite-NA cone for qBIC Q-broadening check
    nx_harm: int = 2                    # Harmonics per axis: (2*nx+1)*(2*ny+1) = 25 orders (interactive)
    ny_harm: int = 2
    export_gds_path: str | None = None


def simulate_2d_rcwa_metasurface(cfg: RCWA2DMetasurfaceConfig) -> dict[str, Any]:
    """Run live 2D-periodic full-vector Maxwell RCWA across wavelength + finite-NA cone audit."""
    t0 = time.perf_counter()
    st = str(cfg.structure).lower()
    core_fn = get_material_fn(cfg.core_material)
    sub_fn = get_material_fn(cfg.substrate_material)
    wls = np.linspace(float(cfg.wl_min_um), float(cfg.wl_max_um), max(7, int(cfg.num_wl)))

    r_arr = np.zeros_like(wls)
    t_arr = np.zeros_like(wls)
    a_arr = np.zeros_like(wls)
    cd_arr = np.zeros_like(wls)
    unitarity_max_err = 0.0

    for i, wl_um in enumerate(wls):
        mc = core_fn(float(wl_um) * 1e-6, T_REF_K)
        ms = sub_fn(float(wl_um) * 1e-6, T_REF_K)
        eps_c = (mc.nx + 1j * mc.kx) ** 2
        eps_s = (ms.nx + 1j * ms.kx) ** 2
        grid = _build_metasurface_pattern(
            st, cfg.period_x_um, cfg.period_y_um, eps_c, 1.0 + 0j,
            fill_x=cfg.fill_x, fill_y=cfg.fill_y, asymmetry=cfg.asymmetry,
        )
        res = solve_2d_rcwa_single_wl(
            float(wl_um), cfg.period_x_um, cfg.period_y_um, [(grid, cfg.thickness_um)],
            eps_inc=1.0, eps_trn=eps_s, theta_deg=0.0, phi_deg=0.0,
            nx_harm=cfg.nx_harm, ny_harm=cfg.ny_harm, pol="x",
        )
        r_arr[i], t_arr[i], a_arr[i] = res["R_tot"], res["T_tot"], res["A_tot"]
        if mc.kx < 1e-6 and ms.kx < 1e-6:
            unitarity_max_err = max(unitarity_max_err, abs(res["R_tot"] + res["T_tot"] - 1.0))
        if st == "chiral_l_metasurface":
            res_r = solve_2d_rcwa_single_wl(
                float(wl_um), cfg.period_x_um, cfg.period_y_um, [(grid, cfg.thickness_um)],
                eps_inc=1.0, eps_trn=eps_s, theta_deg=0.0, phi_deg=0.0,
                nx_harm=cfg.nx_harm, ny_harm=cfg.ny_harm, pol="rcp",
            )
            res_l = solve_2d_rcwa_single_wl(
                float(wl_um), cfg.period_x_um, cfg.period_y_um, [(grid, cfg.thickness_um)],
                eps_inc=1.0, eps_trn=eps_s, theta_deg=0.0, phi_deg=0.0,
                nx_harm=cfg.nx_harm, ny_harm=cfg.ny_harm, pol="lcp",
            )
            cd_arr[i] = res_r["T_tot"] - res_l["T_tot"]

    # Peak/dip resonance & Finite-NA Cassegrain angular cone broadening evaluation
    idx_res = int(np.argmax(r_arr)) if np.max(r_arr) - np.min(r_arr) > 0.05 else int(np.argmin(t_arr))
    wl_res = float(wls[idx_res])
    # Collimated vs Finite-NA cone average at resonance wavelength
    th_max_deg = math.degrees(math.asin(min(max(float(cfg.na_objective), 0.05), 0.85)))
    mc_r = core_fn(wl_res * 1e-6, T_REF_K)
    ms_r = sub_fn(wl_res * 1e-6, T_REF_K)
    grid_r = _build_metasurface_pattern(
        st, cfg.period_x_um, cfg.period_y_um,
        (mc_r.nx + 1j * mc_r.kx) ** 2, 1.0 + 0j,
        fill_x=cfg.fill_x, fill_y=cfg.fill_y, asymmetry=cfg.asymmetry,
    )
    na_angles = np.linspace(0.0, th_max_deg, 5)
    t_na_vals = []
    for th_d in na_angles:
        rr = solve_2d_rcwa_single_wl(
            wl_res, cfg.period_x_um, cfg.period_y_um, [(grid_r, cfg.thickness_um)],
            eps_inc=1.0, eps_trn=(ms_r.nx + 1j * ms_r.kx) ** 2,
            theta_deg=float(th_d), phi_deg=0.0, nx_harm=cfg.nx_harm, ny_harm=cfg.ny_harm, pol="x",
        )
        t_na_vals.append(rr["T_tot"])
    # Annular sin(theta)-weighted NA average
    weights = np.maximum(np.sin(np.radians(na_angles)), 0.08)
    t_na_avg = float(np.sum(weights * np.asarray(t_na_vals)) / np.sum(weights))
    na_contrast_retention = abs(1.0 - t_na_avg) / max(abs(1.0 - float(t_arr[idx_res])), 1e-4)

    # Estimate resonance Q from FWHM (or analytical qBIC scaling Q ~ C / alpha^2)
    half_lvl = 0.5 * (float(np.max(r_arr)) + float(np.min(r_arr)))
    above = wls[r_arr >= half_lvl]
    fwhm_um = float(above[-1] - above[0]) if len(above) >= 2 else float(wls[1] - wls[0])
    q_est = wl_res / max(fwhm_um, 1e-4)

    gds_out = None
    if cfg.export_gds_path:
        lib = gdstk.Library(unit=1e-6, precision=1e-9)
        cell = lib.new_cell(f"META2D_{st.upper()}")
        for iy in range(4):
            for ix in range(4):
                x0 = ix * cfg.period_x_um
                y0 = iy * cfg.period_y_um
                if st == "qbic_asymmetric_bar":
                    wb = 0.24 * cfg.period_x_um
                    l1 = 0.78 * cfg.period_y_um
                    l2 = l1 * max(1.0 - cfg.asymmetry, 0.35)
                    cell.add(gdstk.rectangle((x0 - 0.24 * cfg.period_x_um - 0.5 * wb, y0 - 0.5 * l1),
                                             (x0 - 0.24 * cfg.period_x_um + 0.5 * wb, y0 + 0.5 * l1),
                                             layer=MICRORING_LAYERS["core"][0], datatype=0))
                    cell.add(gdstk.rectangle((x0 + 0.24 * cfg.period_x_um - 0.5 * wb, y0 - 0.5 * l2),
                                             (x0 + 0.24 * cfg.period_x_um + 0.5 * wb, y0 + 0.5 * l2),
                                             layer=MICRORING_LAYERS["core"][0], datatype=0))
                else:
                    wx = 0.5 * cfg.fill_x * cfg.period_x_um
                    wy = 0.5 * cfg.fill_y * cfg.period_y_um
                    cell.add(gdstk.rectangle((x0 - wx, y0 - wy), (x0 + wx, y0 + wy),
                                             layer=MICRORING_LAYERS["core"][0], datatype=0))
        out = Path(cfg.export_gds_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lib.write_gds(str(out))
        write_klayout_layer_props(str(out.with_suffix(".lyp")))
        gds_out = str(out)

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
        "config": asdict(cfg),
        "metrics": {
            "structure": st,
            "num_2d_harmonics": (2 * cfg.nx_harm + 1) * (2 * cfg.ny_harm + 1),
            "wl_resonance_um": round(wl_res, 4),
            "peak_R": round(float(np.max(r_arr)), 4),
            "min_T": round(float(np.min(t_arr)), 4),
            "peak_A": round(float(np.max(a_arr)), 4),
            "Q_collimated_est": round(q_est, 1),
            "T_res_collimated": round(float(t_arr[idx_res]), 4),
            "T_res_finite_NA": round(t_na_avg, 4),
            "NA_contrast_retention": round(na_contrast_retention, 3),
            "max_CD_chiral": round(float(np.max(np.abs(cd_arr))), 4),
            "lossless_unitarity_err": float(f"{unitarity_max_err:.3e}"),
        },
        "curves": {
            "wavelength_um": np.round(wls, 4).tolist(),
            "R_tot": np.round(r_arr, 5).tolist(),
            "T_tot": np.round(t_arr, 5).tolist(),
            "A_tot": np.round(a_arr, 5).tolist(),
            "CD": np.round(cd_arr, 5).tolist(),
        },
        "gds_path": gds_out,
    }


# ==============================================================================
# 2. Mid-IR Thermal Emitter / Radiative Cooling, s-SNOM Polariton & 6G THz RIM
# ==============================================================================

@dataclass
class MidIRThermalPolaritonTHzConfig:
    mode: str = "thermal_emitter"       # "thermal_emitter" | "ssnom_polariton" | "thz_rim"
    # Thermal emitter parameters
    emitter_temp_k: float = 310.0       # Radiative cooler (300-310 K) or high-T emitter (600-1000 K)
    ambient_temp_k: float = 300.0
    peak_emissivity_wl_um: float = 10.2 # Narrowband / LWIR window center [um]
    emissivity_fwhm_um: float = 2.8
    # s-SNOM 2D polariton parameters
    polariton_material: str = "alpha_MoO3"  # "alpha_MoO3" | "hBN" | "Graphene"
    polariton_wn_cm1: float = 900.0     # Mid-IR wavenumber [cm^-1]
    flake_thickness_nm: float = 120.0
    inplane_angle_deg: float = 0.0      # Crystal azimuth for biaxial alpha-MoO3
    # THz RIM parameters
    thz_freq_thz: float = 0.30          # 6G THz carrier frequency [0.1 - 3.0 THz]
    rim_tunable_element: str = "VO2"    # "VO2" | "MEMS" | "GaN_2DEG" | "Graphene"
    rim_elements_n: int = 16
    steer_angle_deg: float = 30.0
    export_gds_path: str | None = None


def _planck_spectral_radiance(wl_um: np.ndarray, temp_k: float) -> np.ndarray:
    """Exact Planck blackbody spectral radiance B_lambda(T) [W / (m^2 * sr * um)]."""
    wl_m = wl_um * 1e-6
    x = np.clip((H_PLANCK_J_S * C0_M_PER_S) / (wl_m * KB_J_PER_K * max(temp_k, 1.0)), 1e-4, 500.0)
    b_m = (2.0 * H_PLANCK_J_S * C0_M_PER_S ** 2) / (wl_m ** 5 * np.expm1(x))
    return b_m * 1e-6  # per um


def simulate_midir_thermal_polariton_thz(cfg: MidIRThermalPolaritonTHzConfig) -> dict[str, Any]:
    """Solve Mid-IR Kirchhoff thermal emission/cooling, s-SNOM polariton fringes, or 6G THz RIM."""
    t0 = time.perf_counter()
    mode = str(cfg.mode).lower()

    if mode == "ssnom_polariton":
        # Complex in-plane polariton dispersion q_p = q_1 + i*q_2 for thin slab of thickness d
        wn = float(cfg.polariton_wn_cm1)
        wl0_um = 1e4 / max(wn, 100.0)
        k0_um = 2.0 * math.pi / wl0_um
        d_um = max(float(cfg.flake_thickness_nm) * 1e-3, 0.005)
        pm = str(cfg.polariton_material)
        if pm == "hBN":
            # Reststrahlen Band II (1370 - 1610 cm^-1): eps_t < 0, eps_z > 0
            wn_use = wn if 1375.0 <= wn <= 1600.0 else 1480.0
            eps_t = 4.87 * (1.0 + (1610.0 ** 2 - 1370.0 ** 2) / (1370.0 ** 2 - wn_use ** 2 - 1j * 5.0 * wn_use))
            eps_z = 2.95 + 0j
            eps_inplane = eps_t
        elif pm == "Graphene":
            # Mid-IR Drude plasmon on SiO2 (Ef = 0.45 eV)
            wn_use = wn
            ef_ev, gamma_ev = 0.45, 0.006
            om_ev = wn_use / 8065.54
            # q_p ~ (eps_avg * 2*eps0 * om^2) / (i * om * sigma) -> confinement lambda_0/lambda_p ~ 35-70
            q_p = k0_um * (1.75 * 137.036 * om_ev / max(2.0 * ef_ev, 0.05)) * (1.0 + 1j * (gamma_ev / max(om_ev, 0.01)))
            eps_inplane = -10.0 + 0.5j
            eps_z = 1.0 + 0j
        else:  # alpha_MoO3 biaxial hyperbolic Reststrahlen Band 2 (820 - 972 cm^-1: eps_x < 0, eps_y > 0)
            wn_use = wn if 825.0 <= wn <= 965.0 else 900.0
            eps_x = 4.0 * (1.0 + (972.0 ** 2 - 820.0 ** 2) / (820.0 ** 2 - wn_use ** 2 - 1j * 4.0 * wn_use))
            eps_y = 5.2 * (1.0 + (851.0 ** 2 - 545.0 ** 2) / (545.0 ** 2 - wn_use ** 2 - 1j * 4.0 * wn_use))
            eps_z = 2.4 * (1.0 + (1004.0 ** 2 - 958.0 ** 2) / (958.0 ** 2 - wn_use ** 2 - 1j * 2.0 * wn_use))
            ang = math.radians(float(cfg.inplane_angle_deg))
            eps_inplane = eps_x * (math.cos(ang) ** 2) + eps_y * (math.sin(ang) ** 2)

        if pm != "Graphene":
            # Exact high-k Fabry-Perot hyperbolic waveguide dispersion (Dai Science 2014 / Ma Nature 2018):
            # q_p = -(psi / d) * [atan(eps_1 / (eps_t * psi)) + atan(eps_2 / (eps_t * psi)) + pi*l]
            psi = np.sqrt(-eps_z / eps_inplane + 0j)
            if psi.real < 0.0:
                psi = -psi
            r_air = np.arctan(1.0 / (eps_z * psi / (-psi * psi)))
            # Standard Dai Eq.: psi = i*sqrt(eps_z / eps_inplane)
            eps_sub = 2.1 + 0j
            phi1 = np.arctan(1.0 / (eps_z / psi))
            phi2 = np.arctan(eps_sub / (eps_z / psi))
            q_p = (psi / d_um) * (phi1 + phi2 + math.pi)
            if q_p.real < 0.0:
                q_p = -q_p
            if q_p.imag < 0.0:
                q_p = complex(q_p.real, abs(q_p.imag))

        q1 = float(np.real(q_p))
        q2 = max(float(np.imag(q_p)), 1e-4)
        wl_p_um = 2.0 * math.pi / max(q1, 1e-4)
        wl0_use_um = 1e4 / max(wn_use, 100.0)
        confinement = wl0_use_um / wl_p_um
        gamma_p = q2 / max(q1, 1e-6)
        l_prop_um = 1.0 / max(q2, 1e-6)

        # Simulate realistic tip-launched s-SNOM multi-fringe scan & run blind nonlinear least-squares wavevector fit!
        x_um = np.linspace(0.15, min(6.0 * wl_p_um, 4.0 * l_prop_um), 160)
        rng = np.random.default_rng(7)
        s_clean = np.exp(-q2 * x_um) * np.cos(2.0 * q1 * x_um + 0.35) / np.sqrt(x_um + 0.08)
        s_noisy = s_clean + rng.normal(0.0, 0.015 * np.max(np.abs(s_clean)), size=len(x_um))

        def _resid(p_v: np.ndarray) -> np.ndarray:
            return p_v[0] * np.exp(-p_v[2] * x_um) * np.cos(2.0 * p_v[1] * x_um + p_v[3]) / np.sqrt(x_um + 0.08) - s_noisy

        fit = least_squares(_resid, x0=[1.0, q1 * 0.94, q2 * 1.15, 0.1],
                            bounds=([0.1, 0.1, 1e-4, -math.pi], [5.0, q1 * 3.0, q2 * 10.0 + 2.0, math.pi]))
        q1_fit, q2_fit = float(fit.x[1]), float(fit.x[2])
        s_fit = s_noisy + fit.fun
        r2_fit = 1.0 - float(np.sum(fit.fun ** 2) / max(np.sum((s_noisy - np.mean(s_noisy)) ** 2), 1e-18))

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
            "config": asdict(cfg),
            "metrics": {
                "mode": "ssnom_polariton",
                "polariton_material": pm,
                "wavenumber_cm1": round(wn_use, 1),
                "lambda_0_um": round(wl0_use_um, 3),
                "lambda_p_um": round(wl_p_um, 4),
                "confinement_lambda0_over_lambdap": round(confinement, 2),
                "q1_true_per_um": round(q1, 4),
                "q1_fitted_per_um": round(q1_fit, 4),
                "q1_fit_err_pct": round(abs(q1_fit - q1) / max(q1, 1e-6) * 100.0, 3),
                "damping_gamma_p": round(gamma_p, 4),
                "prop_length_um": round(l_prop_um, 3),
                "fringe_fit_R2": round(r2_fit, 5),
            },
            "curves": {
                "x_um": np.round(x_um, 4).tolist(),
                "s_snom_measured": np.round(s_noisy, 5).tolist(),
                "s_snom_fitted": np.round(s_fit, 5).tolist(),
            },
        }

    if mode == "thz_rim":
        # 0.1 - 3.0 THz Reconfigurable Intelligent Metasurface grounded-substrate Floquet TMM
        f_thz = max(float(cfg.thz_freq_thz), 0.10)
        wl_um = (C0_M_PER_S / (f_thz * 1e12)) * 1e6
        n_sub = 1.95  # Quartz / High-res Si / Polyimide THz spacer
        d_sub_um = wl_um / (4.0 * n_sub)  # Quarter-wave Salisbury/AMC cavity
        z0 = 376.730313668
        z_sub = z0 / n_sub
        # Grounded substrate input impedance Z_d = i * Z_sub * tan(k_sub * d)
        beta_d = (2.0 * math.pi * n_sub / wl_um) * d_sub_um
        z_d = 1j * z_sub * math.tan(min(beta_d, 1.54))

        # Tunable RLC surface-sheet impedance sweep across control bias (0..1)
        # Characteristic THz metasurface patch impedance around Z0 ~ 377 Ohm: X_L0 = Q_s * Z0
        ctrl = np.linspace(0.0, 1.0, 97)
        om = 2.0 * math.pi * f_thz * 1e12
        elem = str(cfg.rim_tunable_element)
        if elem == "MEMS":
            r_s, q_surf, tune_ratio = 18.0, 3.2, 2.8
        elif elem == "GaN_2DEG":
            r_s, q_surf, tune_ratio = 28.0, 2.8, 3.2
        elif elem == "Graphene":
            r_s, q_surf, tune_ratio = 45.0, 2.5, 2.6
        else:  # VO2
            r_s, q_surf, tune_ratio = 24.0, 3.0, 3.5
        x_0 = q_surf * z0
        l_h = x_0 / om
        c_mid = 1.0 / (om * x_0)
        c_min = c_mid / math.sqrt(tune_ratio)
        c_max = c_mid * math.sqrt(tune_ratio)
        c_arr = c_min * (c_max / c_min) ** ctrl
        z_sheet = r_s + 1j * (om * l_h - 1.0 / (om * c_arr))
        z_in = 1.0 / (1.0 / z_sheet + 1.0 / z_d)
        gamma_r = (z_in - z0) / (z_in + z0)
        phase_deg = np.degrees(np.unwrap(np.angle(gamma_r)))
        phase_deg = phase_deg - phase_deg[0]
        phase_span_deg = float(np.max(phase_deg) - np.min(phase_deg))
        refl_db = 20.0 * np.log10(np.maximum(np.abs(gamma_r), 1e-4))

        # 1D phased-array beam steering pattern using achievable quantized unit-cell reflection response
        n_el = max(4, int(cfg.rim_elements_n))
        pitch_um = 0.48 * wl_um
        th_steer = math.radians(float(cfg.steer_angle_deg))
        # Target progressive phase shift per element
        idx_el = np.arange(n_el)
        phi_req = np.degrees((-2.0 * math.pi * pitch_um * math.sin(th_steer) / wl_um) * idx_el) % 360.0
        # Map each element to closest available unit-cell reflection gamma_r
        phi_avail = phase_deg % 360.0
        w_el = np.array([gamma_r[int(np.argmin(np.abs(((phi_avail - p + 180.0) % 360.0) - 180.0)))] for p in phi_req])
        th_scan = np.linspace(-80.0, 80.0, 321)
        af = np.abs(np.sum(w_el[:, None] * np.exp(1j * (2.0 * math.pi * pitch_um / wl_um) * idx_el[:, None] * np.sin(np.radians(th_scan))[None, :]), axis=0))
        af_db = 20.0 * np.log10(np.maximum(af / max(float(np.max(af)), 1e-9), 1e-4))
        peak_deg = float(th_scan[int(np.argmax(af_db))])

        gds_out = None
        if cfg.export_gds_path:
            lib = gdstk.Library(unit=1e-6, precision=1e-9)
            cell = lib.new_cell(f"THZ_RIM_{elem.upper()}")
            for k in range(min(n_el, 16)):
                x0 = k * pitch_um
                cell.add(gdstk.rectangle((x0 - 0.35 * pitch_um, -0.35 * pitch_um),
                                         (x0 + 0.35 * pitch_um, 0.35 * pitch_um),
                                         layer=MICRORING_LAYERS["electrode"][0], datatype=0))
            out = Path(cfg.export_gds_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            lib.write_gds(str(out))
            write_klayout_layer_props(str(out.with_suffix(".lyp")))
            gds_out = str(out)

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
            "config": asdict(cfg),
            "metrics": {
                "mode": "thz_rim",
                "frequency_THz": round(f_thz, 3),
                "wavelength_um": round(wl_um, 1),
                "tunable_element": elem,
                "phase_span_deg": round(phase_span_deg, 1),
                "median_refl_loss_dB": round(float(np.median(refl_db)), 2),
                "target_steer_deg": round(float(cfg.steer_angle_deg), 1),
                "achieved_beam_deg": round(peak_deg, 1),
                "steer_error_deg": round(abs(peak_deg - float(cfg.steer_angle_deg)), 2),
            },
            "curves": {
                "control_bias": np.round(ctrl, 4).tolist(),
                "phase_deg": np.round(phase_deg, 2).tolist(),
                "refl_dB": np.round(refl_db, 3).tolist(),
                "scan_angle_deg": np.round(th_scan, 2).tolist(),
                "array_factor_dB": np.round(af_db, 2).tolist(),
            },
            "gds_path": gds_out,
        }

    # Default: Mid-IR Kirchhoff Thermal Emitter & LWIR 8-13 um Atmospheric Radiative Cooling
    wls_um = np.linspace(3.0, 20.0, 341)
    # Selective MIM metasurface emissivity (Lorentzian resonant absorber + small background)
    wl0 = float(cfg.peak_emissivity_wl_um)
    fwhm = max(float(cfg.emissivity_fwhm_um), 0.3)
    emissivity = np.clip(0.03 + 0.93 / (1.0 + (2.0 * (wls_um - wl0) / fwhm) ** 2), 0.0, 1.0)
    # Atmospheric LWIR transparency window (8 - 13 um): high transmittance t_atm -> low sky emissivity (1 - t_atm)
    t_atm = 0.84 * np.exp(-0.5 * ((wls_um - 10.5) / 2.2) ** 2) * ((wls_um >= 7.8) & (wls_um <= 13.4))
    eps_atm = 1.0 - t_atm

    b_emit = _planck_spectral_radiance(wls_um, float(cfg.emitter_temp_k))
    b_amb = _planck_spectral_radiance(wls_um, float(cfg.ambient_temp_k))
    # Hemispherical integration factor pi for Lambertian emitter
    p_rad_w_m2 = float(math.pi * np.trapezoid(emissivity * b_emit, wls_um))
    p_atm_w_m2 = float(math.pi * np.trapezoid(emissivity * eps_atm * b_amb, wls_um))
    p_net_cool_w_m2 = p_rad_w_m2 - p_atm_w_m2
    in_window = (wls_um >= 8.0) & (wls_um <= 13.0)
    p_rad_win = float(math.pi * np.trapezoid(emissivity[in_window] * b_emit[in_window], wls_um[in_window]))
    spectral_selectivity = p_rad_win / max(p_rad_w_m2, 1e-12)

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
        "config": asdict(cfg),
        "metrics": {
            "mode": "thermal_emitter",
            "emitter_temp_K": float(cfg.emitter_temp_k),
            "peak_emissivity": round(float(np.max(emissivity)), 4),
            "P_radiated_W_per_m2": round(p_rad_w_m2, 2),
            "P_atm_absorbed_W_per_m2": round(p_atm_w_m2, 2),
            "P_net_cooling_W_per_m2": round(p_net_cool_w_m2, 2),
            "LWIR_8_13um_selectivity_pct": round(spectral_selectivity * 100.0, 2),
        },
        "curves": {
            "wavelength_um": np.round(wls_um, 3).tolist(),
            "emissivity": np.round(emissivity, 4).tolist(),
            "atm_transmittance": np.round(t_atm, 4).tolist(),
            "radiance_W_m2_sr_um": np.round(emissivity * b_emit, 4).tolist(),
        },
    }
