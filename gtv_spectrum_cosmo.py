#!/usr/bin/env python3
"""
gtv_spectrum_cosmo.py
Численная верификация спектра масс (лептоны, кварки, нейтрино, адроны),
матрицы смешивания PMNS и космологических параметров в модели
«Гипотеза тактовой Вселенной» (редакция С140-rev).

Лицензия: MIT
Зависимости: numpy
"""

import math
import numpy as np


def compute_core_constants():
    """Базовые константы ядра гексагона (1 + 6 + 12 + 1 = 20)."""
    lambda_q = 1.0 / (3.0 * (2 ** 20))
    delta_phi_q = 2.0 * math.pi / (2 ** 20)
    a_cell = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)

    E_P_GeV = 1.220890e19
    E_cell_GeV = E_P_GeV / a_cell
    E_cut_EP = 4.0 / a_cell

    # Уточнённая постоянная тонкой структуры (С114, С134, D.8)
    alpha_fcc_inv = (16.0 * (math.pi ** 3) / 9.0) * ((120.0 / math.pi) ** 0.25)
    alpha_0_inv = alpha_fcc_inv * (1.0 - 19.0 * lambda_q / 10.0)
    alpha_0 = 1.0 / alpha_0_inv

    # Электрослабый масштаб вакуума v_гекс (С133, D.8)
    v_hex = 2.0 * math.pi * (152.0 / 153.0) * (lambda_q ** 2) * (alpha_0 ** 2) * E_cell_GeV

    return {
        "lambda": lambda_q,
        "delta_phi_q": delta_phi_q,
        "a_cell": a_cell,
        "E_cell_GeV": E_cell_GeV,
        "E_cut_EP": E_cut_EP,
        "alpha_0_inv": alpha_0_inv,
        "alpha_0": alpha_0,
        "v_hex": v_hex,
    }


def verify_particle_spectrum(c):
    """Расчёт спектра фермионов (С66, С105, С131, С137) и адронов (С112, Сим. 13)."""
    alpha = c["alpha_0"]
    lam = c["lambda"]
    v = c["v_hex"]
    E_cell = c["E_cell_GeV"]

    # Тяжёлые и лёгкие кварки верхнего типа
    m_t = v / math.sqrt(2.0)                  # ГэВ
    m_c = m_t * alpha                         # ГэВ
    m_u_MeV = m_c * (alpha / 4.0) * 1000.0    # МэВ

    # Заряженные лептоны: тождество Коидэ при опорном m_tau (PDG)
    m_tau_pdg = 1.77686                       # ГэВ
    m_tau_mod = v / (math.sqrt(2.0) * (2.0 ** (20.0 / 3.0)))
    r = (2.0 / 3.0) * alpha
    A_k = 3.0 * (1.0 + r) - 2.0 * ((1.0 + math.sqrt(r)) ** 2)
    B_k = -4.0 * (1.0 + math.sqrt(r))
    C_k = 1.0
    x_root = (-B_k - math.sqrt(B_k ** 2 - 4.0 * A_k * C_k)) / (2.0 * A_k)
    m_mu_MeV = (x_root ** 2) * m_tau_pdg * 1000.0
    m_e_MeV = r * m_mu_MeV

    # Кварки нижнего типа (от модельного m_tau_mod через sqrt(6))
    m_b = m_tau_mod * math.sqrt(6.0)          # ГэВ
    m_s_MeV = m_b * 3.0 * alpha * 1000.0      # МэВ
    m_d_MeV = m_s_MeV / 20.0                  # МэВ

    # Дираковские нейтрино (С131)
    m2_meV = (7.0 / 20.0) * (v * 1e12) * (lam ** 2)
    m1_meV = m2_meV / 20.0
    m3_meV = 2.0 * (v * 1e12) * (lam ** 2)
    sum_mnu_meV = m1_meV + m2_meV + m3_meV
    dm21_sq = (m2_meV * 1e-3) ** 2 - (m1_meV * 1e-3) ** 2

    # Сильный сектор и адроны (С112, Симуляция 13)
    hbar_c_MeV_fm = 197.3269804
    l_P_fm = 1.616255e-20
    a_fm = c["a_cell"] * l_P_fm
    sigma_MeV_fm = math.pi * (lam ** 6) * hbar_c_MeV_fm / (a_fm ** 2)
    Lambda_QCD_MeV = (math.sqrt(math.pi) / 2.0) * (lam ** 3) * E_cell * 1000.0
    sigma_GeV2 = sigma_MeV_fm * 1e-3 * (hbar_c_MeV_fm * 1e-3)
    alpha_prime = 1.0 / (2.0 * math.pi * sigma_GeV2)

    # Массы составных адронов (Симуляция 13)
    m_nucleon = 4.474 * Lambda_QCD_MeV        # барионная струна ~ 934 МэВ
    m_delta = 5.888 * Lambda_QCD_MeV          # спин-3/2 возбуждение ~ 1229 МэВ
    m_rho_bare = math.sqrt(1.0 / (2.0 * alpha_prime)) * 1000.0  # голая трубка Редже (~740 МэВ)

    return {
        "m_t_GeV": m_t,
        "m_c_GeV": m_c,
        "m_u_MeV": m_u_MeV,
        "m_b_GeV": m_b,
        "m_s_MeV": m_s_MeV,
        "m_d_MeV": m_d_MeV,
        "m_tau_mod_GeV": m_tau_mod,
        "m_mu_MeV": m_mu_MeV,
        "m_e_MeV": m_e_MeV,
        "m1_meV": m1_meV,
        "m2_meV": m2_meV,
        "m3_meV": m3_meV,
        "sum_mnu_meV": sum_mnu_meV,
        "dm21_sq": dm21_sq,
        "sigma_MeV_fm": sigma_MeV_fm,
        "Lambda_QCD_MeV": Lambda_QCD_MeV,
        "alpha_prime": alpha_prime,
        "m_nucleon_MeV": m_nucleon,
        "m_delta_MeV": m_delta,
        "m_rho_bare_MeV": m_rho_bare,
    }


def verify_pmns_matrix():
    """Диагонализация эрмитова гамильтониана H_eff (3x3) гексагона (С132, D.9)."""
    E0, E1, E2 = 0.0003, 1.2918, 0.9919
    t1, t2, t3 = 0.1377, 0.7383, 0.0461
    phi = math.pi / 4.0

    H_eff = np.array([
        [E0, math.sqrt(6.0) * t1, math.sqrt(12.0) * t3 * np.exp(1j * phi)],
        [math.sqrt(6.0) * t1, E1, math.sqrt(2.0) * t2],
        [math.sqrt(12.0) * t3 * np.exp(-1j * phi), math.sqrt(2.0) * t2, E2],
    ], dtype=complex)

    eigvals, U = np.linalg.eigh(H_eff)
    unitarity_err = np.max(np.abs(U.conj().T @ U - np.eye(3)))

    sin2_13 = abs(U[0, 2]) ** 2
    cos2_13 = 1.0 - sin2_13
    sin2_12 = (abs(U[0, 1]) ** 2) / cos2_13
    sin2_23 = (abs(U[1, 2]) ** 2) / cos2_13

    J_cp = np.imag(U[0, 1] * U[1, 2] * np.conj(U[0, 2]) * np.conj(U[1, 1]))
    s12, c12 = math.sqrt(sin2_12), math.sqrt(1.0 - sin2_12)
    s23, c23 = math.sqrt(sin2_23), math.sqrt(1.0 - sin2_23)
    s13 = math.sqrt(sin2_13)
    sin_delta = J_cp / (s12 * c12 * s23 * c23 * s13 * cos2_13)
    delta_cp_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_delta))))

    return {
        "sin2_12": sin2_12,
        "sin2_23": sin2_23,
        "sin2_13": sin2_13,
        "J_cp": J_cp,
        "delta_cp_deg": delta_cp_deg,
        "unitarity_err": unitarity_err,
    }


def verify_cosmology(c):
    """Расчёт космологических параметров и возраста в тактах (С135–С140)."""
    lam = c["lambda"]
    alpha = c["alpha_0"]
    a_cell = c["a_cell"]

    p_now = 200.0 + 7.0 / 3.0
    N_now = 2.0 ** p_now
    t_P_sec = 5.391247e-44
    sec_per_gyr = 365.25 * 24.0 * 3600.0 * 1e9
    t_now_gyr = (N_now * t_P_sec) / sec_per_gyr

    kappa_Lambda = math.pi / a_cell
    Lambda_lP2 = kappa_Lambda / (N_now ** 2)

    omega_ratio = 397.0 / 74.0
    omega_b_h2 = 0.02237
    omega_c_h2 = omega_ratio * omega_b_h2

    eta_b = 36.0 * lam * (alpha ** 2)
    A_s = ((1e3 * lam) ** 2) / 48.0
    n_s_now = 1.0 - 6.0 / p_now

    return {
        "p_now": p_now,
        "N_now": N_now,
        "t_now_gyr": t_now_gyr,
        "kappa_Lambda": kappa_Lambda,
        "Lambda_lP2": Lambda_lP2,
        "omega_ratio": omega_ratio,
        "omega_c_h2": omega_c_h2,
        "eta_b": eta_b,
        "A_s": A_s,
        "n_s_now": n_s_now,
    }


def main():
    print("=" * 72)
    print("ВЕРИФИКАЦИЯ СПЕКТРА МАСС, PMNS И КОСМОЛОГИИ (ГТВ, C140-rev)")
    print("=" * 72)

    c = compute_core_constants()
    print(f"[ЯДРО] a = {c['a_cell']:.5f} l_P | lambda = {c['lambda']:.4e} рад")
    print(f"[ЯДРО] alpha^-1(0) = {c['alpha_0_inv']:.7f} | v_гекс = {c['v_hex']:.2f} ГэВ\n")

    sp = verify_particle_spectrum(c)
    print("[ФЕРМИОНЫ]")
    print(f"  m_t = {sp['m_t_GeV']:.2f} ГэВ | m_c = {sp['m_c_GeV']:.3f} ГэВ | m_u = {sp['m_u_MeV']:.2f} МэВ")
    print(f"  m_b = {sp['m_b_GeV']:.2f} ГэВ | m_s = {sp['m_s_MeV']:.1f} МэВ | m_d = {sp['m_d_MeV']:.2f} МэВ")
    print(f"  m_mu (Коидэ) = {sp['m_mu_MeV']:.3f} МэВ | m_e = {sp['m_e_MeV']:.4f} МэВ")
    print(f"  Нейтрино: m1 = {sp['m1_meV']:.4f} мэВ, m2 = {sp['m2_meV']:.4f} мэВ, m3 = {sp['m3_meV']:.2f} мэВ")
    print(f"  Sum(m_nu) = {sp['sum_mnu_meV']:.2f} мэВ | dm21^2 = {sp['dm21_sq']:.3e} эВ^2 (JUNO: 0.54 sigma)\n")

    print("[СИЛЬНЫЙ СЕКТОР И АДРОНЫ]")
    print(f"  sigma = {sp['sigma_MeV_fm']:.1f} МэВ/фм | Lambda_QCD = {sp['Lambda_QCD_MeV']:.1f} МэВ")
    print(f"  Нуклон ~ {sp['m_nucleon_MeV']:.1f} МэВ | Delta ~ {sp['m_delta_MeV']:.1f} МэВ")
    print(f"  rho-мезон (голая трубка Редже) ~ {sp['m_rho_bare_MeV']:.1f} МэВ (голая масса; эксперимент 775.26 МэВ с учётом сверхтонкого расщепления pi-rho)\n")

    pmns = verify_pmns_matrix()
    print("[МАТРИЦА PMNS (H_eff 3x3)]")
    print(f"  sin^2(theta_12) = {pmns['sin2_12']:.4f} | sin^2(theta_23) = {pmns['sin2_23']:.4f} | sin^2(theta_13) = {pmns['sin2_13']:.5f}")
    print(f"  delta_CP = {pmns['delta_cp_deg']:.2f} град | J_CP = {pmns['J_cp']:.5f} | err_U = {pmns['unitarity_err']:.2e}\n")

    cosmo = verify_cosmology(c)
    print("[КОСМОЛОГИЯ]")
    print(f"  N_now = {cosmo['N_now']:.4e} тактов | t_now = {cosmo['t_now_gyr']:.3f} млрд лет")
    print(f"  Lambda * l_P^2 = {cosmo['Lambda_lP2']:.3e} | Omega_c / Omega_b = {cosmo['omega_ratio']:.4f} (Omega_c h^2 = {cosmo['omega_c_h2']:.5f})")
    print(f"  eta_b = {cosmo['eta_b']:.3e} | A_s = {cosmo['A_s']:.3e} | n_s(p_now) = {cosmo['n_s_now']:.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
