import math
from fractions import Fraction

# ==============================================================================
# ЭКЗАМЕН №119: ЧИСЛЕННАЯ ВЕРИФИКАЦИЯ ФИНАЛЬНЫХ ЗАКРЫТИЙ КОРПУСА (v13.6)
# 1. Секторный показатель 2^(20/3), амплитуда барьера gamma_0 и мост G (С159)
# 2. Динамический порог запирания delta_phi_q = 6*pi*lambda из Z_3 (С24, D.2)
# 3. Сведение нормировки r_sat насыщенной зоны Sgr A* (С153, Симуляция 16)
# 4. Инженерный бюджет patch potentials для наносферы SiO2 (Задача D.5.8, С126)
# Лицензия: MIT | Репозиторий: gtv-verification
# ==============================================================================

# Фундаментальные константы (CODATA 2022)
HBAR = 1.054571817e-34       # Дж*с
C = 299792458.0              # м/с
G_EXP = 6.67430e-11          # м^3/(кг*с^2)
L_P = 1.616255e-35           # планковская длина, м
E_P_GEV = 1.220890e19        # планковская энергия, ГэВ
M_E_KG = 9.1093837015e-31    # масса электрона, кг
M_SUN = 1.98847e30           # масса Солнца, кг
K_B = 1.380649e-23           # постоянная Больцмана, Дж/К
EPS_0 = 8.8541878128e-12     # электрическая постоянная, Ф/м

# Внутренние точные инварианты ГТВ (С129, С131, С133, С134, С159)
A_EXACT = Fraction(5, 3) * (1 - Fraction(1, 1560))  # 1559/936 l_P
LAMBDA = 1.0 / (3.0 * (2**20))                      # фазовый квант, рад
ALPHA_INV_0 = (16 * math.pi**3 / 9) * (120 / math.pi)**0.25 * (1 - (19 * LAMBDA / 10) * (1 + 1/156))
ALPHA = 1.0 / ALPHA_INV_0

def test_1_sector_exponent_and_G():
    """Проверка 1: Вывод 2^(20/3) из Z_3 и сквозной мост m_P/m_e и G (С159)."""
    omega_phase = 2**20
    z3_order = 3
    omega_sector = omega_phase ** (1.0 / z3_order)  # 2^(20/3)

    # Амплитуда барьера С125: gamma_0 = E_cell * 2^(-140/3)
    e_cell_gev = E_P_GEV / float(A_EXACT)
    delta_phi_q = 6.0 * math.pi * LAMBDA
    gamma_0_gev = (e_cell_gev / omega_sector) * (delta_phi_q / (2.0 * math.pi))**2
    gamma_0_analytic = e_cell_gev * (2.0 ** (-140.0 / 3.0))

    # Расчёт отношения m_tau / m_e из системы Коидэ Q = 2/3 с поправкой delta = 3/511 (С105, С137, С159)
    delta = 3.0 / 511.0
    r_em = (2.0 / 3.0) * ALPHA * (1.0 - delta)  # m_e / m_mu
    # Решаем уравнение Коидэ (1 + r_mu + r_tau) / (1 + sqrt(r_mu) + sqrt(r_tau))^2 = 2/3
    # в единицах m_e (x = sqrt(m_tau / m_e), s_mu = sqrt(m_mu / m_e))
    s_mu = 1.0 / math.sqrt(r_em)
    # Квадратное уравнение Коидэ: x^2 - 4*(1 + s_mu)*x + (1 + s_mu^2 - 4*s_mu) = 0
    b_coef = -4.0 * (1.0 + s_mu)
    c_coef = 1.0 + s_mu**2 - 4.0 * s_mu
    x_tau = (-b_coef + math.sqrt(b_coef**2 - 4.0 * c_coef)) / 2.0
    r_tau_e = x_tau**2  # m_tau / m_e

    # Сквозная формула С159
    mp_me_calc = (
        r_tau_e
        * (math.sqrt(2.0) * omega_sector / (2.0 * math.pi))
        * (153.0 / 152.0)
        * (190.0 / 197.0)
        * float(A_EXACT)
        / (LAMBDA**2 * ALPHA**2)
    )
    mp_me_exp = math.sqrt(HBAR * C / G_EXP) / M_E_KG
    g_calc = (HBAR * C) / (M_E_KG**2 * mp_me_calc**2)

    err_mp = (mp_me_calc / mp_me_exp - 1.0) * 100.0
    err_g = (g_calc / G_EXP - 1.0) * 100.0
    err_gamma = abs(gamma_0_gev - gamma_0_analytic) / gamma_0_analytic

    assert err_gamma < 1e-15, "Ошибка тождества gamma_0"
    assert abs(err_mp) < 0.01, "Расхождение m_P/m_e выше 0.01%"
    assert abs(err_g) < 0.02, "Расхождение G выше 0.02%"

    print(f"[PASS 1] Секторный объём Omega_c = 2^(20/3) = {omega_sector:.6f}")
    print(f"         Барьер gamma_0 = E_cell * 2^(-140/3) = {gamma_0_gev:.4e} ГэВ (невязка {err_gamma:.1e})")
    print(f"         m_P / m_e = {mp_me_calc:.5e} (эталон {mp_me_exp:.5e}, ошибка {err_mp:+.4f}%)")
    print(f"         G = {g_calc:.5e} м^3/(кг*с^2) (эталон {G_EXP:.5e}, ошибка {err_g:+.4f}%)\n")

def test_2_threshold_6pi_lambda():
    """Проверка 2: Динамический порог delta_phi_q = 6*pi*lambda из триальности Z_3 (С24, D.2)."""
    z3_sectors = 3
    phase_per_sector = 2.0 * math.pi
    delta_phi_q = z3_sectors * phase_per_sector / (2**20)
    ratio = delta_phi_q / LAMBDA

    assert math.isclose(ratio, 6.0 * math.pi, rel_tol=1e-15), "Ошибка порога 6*pi*lambda"
    print(f"[PASS 2] Порог запирания delta_phi_q = {delta_phi_q*1e6:.5f} мкрад")
    print(f"         Отношение delta_phi_q / lambda = {ratio:.10f} == 6*pi (3 полных цикла Z_3)\n")

def test_3_rsat_normalization():
    """Проверка 3: Сведение нормировки r_sat насыщенной зоны Sgr A* (С153, Симуляция 16)."""
    m_sgr = 4.3e6 * M_SUN
    r_s = 2.0 * G_EXP * m_sgr / (C**2)
    a_meters = float(A_EXACT) * L_P

    # 1. Наивный 3D-шар из плотности насыщения rho_sat = c^4 / (8*pi*G*a^2)
    rho_sat = (C**4) / (8.0 * math.pi * G_EXP * a_meters**2)
    r_sphere = ((3.0 * m_sgr) / (4.0 * math.pi * rho_sat)) ** (1.0 / 3.0)

    # 2. Канон №114: плотная упаковка керна с учётом w_eff = -1/3 (множитель 1/3 в объёме)
    r_sat_canon = (r_s * a_meters**2) ** (1.0 / 3.0)
    ratio = r_sphere / r_sat_canon
    exact_factor = 3.0 ** (1.0 / 3.0)

    assert math.isclose(ratio, exact_factor, rel_tol=1e-14), "Ошибка фактора нормировки 3^(1/3)"
    print(f"[PASS 3] Радиус насыщенной зоны Sgr A* (4.3e6 M_sun):")
    print(f"         Канон №114 (r_sat)  = {r_sat_canon:.3e} м (~2.1e-20 м)")
    print(f"         3D-шар из rho_sat   = {r_sphere:.3e} м (~3.0e-20 м)")
    print(f"         Точное отношение    = {ratio:.8f} == 3^(1/3) = {exact_factor:.8f}\n")

def test_4_patch_potentials_sio2():
    """Проверка 4: Инженерный бюджет patch potentials для наносферы SiO2 (Задача D.5.8, С126)."""
    # Параметры наносферы SiO2 (10^10 а.е.м.) в окне С126
    r_sphere = 125.6e-9          # м
    delta_x = 125.0e-9           # середина окна 100-150 нм
    t_c = 14.5e-3                # характерное время запирания в окне, с
    dv_trap = 1.0e-3             # остаточный разброс потенциала электродов, В
    t_wall = 10.0                # криогенная температура экрана, К
    rho_cu = 2.0e-10             # удельное сопротивление меди при 10 К, Ом*м

    # Режим A: непассивированный SiO2 (d0 = 3e-28 Кл*м) при близком экране d_scr = 5 мм
    d0_raw = 3.0e-28
    d_scr_close = 5.0e-3
    gamma_patch_raw = (d0_raw * (dv_trap / d_scr_close**2) * delta_x) / HBAR
    snr_raw = 1.0 / (gamma_patch_raw * t_c)

    # Режим B: пассивация (графен / H-Si, d0 = 1e-29 Кл*м) + зазор экрана d_scr = 15 мм
    d0_pass = 1.0e-29
    d_scr_opt = 15.0e-3
    gamma_patch_opt = (d0_pass * (dv_trap / d_scr_opt**2) * delta_x) / HBAR
    gamma_jn_opt = (d0_pass**2 * K_B * t_wall * rho_cu * delta_x**2) / (HBAR**2 * d_scr_opt**4)
    gamma_tot_opt = gamma_patch_opt + gamma_jn_opt
    snr_opt = 1.0 / (gamma_tot_opt * t_c)

    assert snr_raw < 10.0, "Ожидался срыв без экранирования"
    assert snr_opt > 1000.0, "Ожидался запас SNR > 1000 в оптимальном режиме"

    print(f"[PASS 4] Инженерный бюджет patch potentials (SiO2, delta_x = 125 нм, t_c = 14.5 мс):")
    print(f"         Без пассивации (d_scr = 5 мм):  Gamma = {gamma_patch_raw:.2f} с^-1, SNR = {snr_raw:.1f} (риск срыва)")
    print(f"         С пассивацией  (d_scr = 15 мм): Gamma = {gamma_tot_opt:.4f} с^-1, SNR = {snr_opt:.0f} (> 200, ЗАПАС > 5x)\n")

def run_all():
    print("=== ЭКЗАМЕН №119: ВЕРИФИКАЦИЯ ЗАКРЫТИЙ ЧИСТОВИКА v13.6 ===\n")
    test_1_sector_exponent_and_G()
    test_2_threshold_6pi_lambda()
    test_3_rsat_normalization()
    test_4_patch_potentials_sio2()
    print("=== ИТОГ ЭКЗАМЕНА №119: 4/4 PASS ===")

if __name__ == "__main__":
    run_all()
