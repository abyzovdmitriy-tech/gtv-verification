import numpy as np

# ==============================================================================
# РАСЧЁТ СПЕКТРА МАСС ЧАСТИЦ, МАТРИЦЫ PMNS И КОСМОЛОГИЧЕСКИХ КОНСТАНТ (МОДЕЛЬ ГТВ)
# ==============================================================================

# 1. ФУНДАМЕНТАЛЬНЫЕ ИНВАРИАНТЫ ЯДРА И ГЕКСАГОНА (С1, С129, С131, С133, С134)
A_0 = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)       # Шаг ячейки: 1.66560 l_P
LAMBDA = 1.0 / (3.0 * (2 ** 20))               # Фазовый квант: 3.17891e-7 рад
DELTA_PHI_Q = 6.0 * np.pi * LAMBDA             # Порог запирания: 5.99190 мкрад

# Планковские и электрослабые масштабы
E_P = 1.220890e19                              # Планковская энергия, ГэВ
T_P = 5.391247e-44                             # Планковское время, с
E_CELL = E_P / A_0                             # Энергия тактовой ячейки: 7.330e18 ГэВ

# Постоянная тонкой структуры (геометрическая формула Вайлера + вклад 19 узлов)
ALPHA_INV_FCC = (16.0 * (np.pi ** 3) / 9.0) * ((120.0 / np.pi) ** 0.25)
ALPHA_INV = ALPHA_INV_FCC * (1.0 - 19.0 * LAMBDA / 10.0)
ALPHA = 1.0 / ALPHA_INV

# Электрослабый вакуумный масштаб v_гекс (С133)
V_HEX = 2.0 * np.pi * (152.0 / 153.0) * (LAMBDA ** 2) * (ALPHA ** 2) * E_CELL


def calc_particle_masses():
    print("=== 1. СПЕКТР МАСС ФЕРМИОНОВ (КВАРКИ И ЛЕПТОНЫ, С66, С105, С137) ===")
    # Кварки верхнего типа (t -> c -> u)
    m_t = V_HEX / np.sqrt(2.0)                  # ГэВ
    m_c = m_t * ALPHA                           # ГэВ
    m_u = (m_c * 1000.0) * (ALPHA / 4.0)        # МэВ

    # Заряженные лептоны (tau -> mu -> e)
    m_tau = V_HEX / (np.sqrt(2.0) * (2.0 ** (20.0 / 3.0)))  # ГэВ
    m_tau_pdg = 1.77686                                     # Реперная PDG, ГэВ

    # Решение тождества Коидэ: sum(m_i) / (sum(sqrt(m_i)))^2 = 2/3 при m_e = (2/3)*alpha*m_mu
    k_e = (2.0 / 3.0) * ALPHA
    # Уравнение: (1 + k_e + x^2) / (1 + sqrt(k_e) + x)^2 = 2/3, где x = sqrt(m_tau / m_mu)
    # 3*(1 + k_e + x^2) = 2*(1 + sqrt(k_e) + x)^2
    # x^2 - 4*(1 + sqrt(k_e))*x + (1 + 3*k_e - 2*(1 + sqrt(k_e))^2) = 0
    b_coef = -4.0 * (1.0 + np.sqrt(k_e))
    c_coef = 1.0 + k_e - 4.0 * np.sqrt(k_e)  # ИСПРАВЛЕНО: было 1 + 3k_e - 2(1+sqrt(k_e))^2 — давало m_mu = 85.5 МэВ
    # Алгебра: 3(1+k+x^2) = 2(1+sqrt(k)+x)^2  =>  x^2 - 4(1+sqrt(k))x + (1 + k - 4*sqrt(k)) = 0
    x_root = (-b_coef + np.sqrt(b_coef ** 2 - 4.0 * c_coef)) / 2.0

    m_mu_pdg_ref = (m_tau_pdg * 1000.0) / (x_root ** 2)     # МэВ (от реперной m_tau)
    m_e_pdg_ref = m_mu_pdg_ref * k_e                        # МэВ

    m_mu_pure = (m_tau * 1000.0) / (x_root ** 2)            # МэВ (чисто модельный)
    m_e_pure = m_mu_pure * k_e                              # МэВ

    # Кварки нижнего типа (b -> s -> d)
    m_b = m_tau * np.sqrt(6.0)                              # ГэВ
    m_s = (m_b * 1000.0) * 3.0 * ALPHA                      # МэВ
    m_d = m_s / 20.0                                        # МэВ

    print(f"t-кварк:    {m_t:.2f} ГэВ (PDG: 172.7 ГэВ)")
    print(f"c-кварк:    {m_c:.3f} ГэВ (PDG: 1.27 ГэВ)")
    print(f"u-кварк:    {m_u:.2f} МэВ (PDG: 2.16 МэВ)")
    print(f"b-кварк:    {m_b:.2f} ГэВ (PDG: 4.18 ГэВ)")
    print(f"s-кварк:    {m_s:.2f} МэВ (PDG: 93.4 МэВ)")
    print(f"d-кварк:    {m_d:.2f} МэВ (PDG: 4.67 МэВ)")
    print(f"Тау (tau):  {m_tau:.3f} ГэВ (PDG: 1.777 ГэВ)")
    print(f"Мюон (mu):  {m_mu_pdg_ref:.3f} МэВ (репер tau) / {m_mu_pure:.2f} МэВ (чист.)")
    print(f"Электрон:   {m_e_pdg_ref:.4f} МэВ (репер tau) / {m_e_pure:.4f} МэВ (чист.)")

    print("\n=== 2. СПЕКТР ДИРАКОВСКИХ НЕЙТРИНО (С67, С119, С131) ===")
    # Перевод в мэВ (1 ГэВ = 1e12 мэВ)
    v_mev = V_HEX * 1e12
    m3 = 2.0 * v_mev * (LAMBDA ** 2)
    m2 = (7.0 / 20.0) * v_mev * (LAMBDA ** 2)
    m1 = m2 / 20.0
    dm21_sq = (m2 * 1e-3) ** 2 - (m1 * 1e-3) ** 2          # эВ^2
    sum_nu = m1 + m2 + m3

    print(f"m1 = {m1:.4f} мэВ | m2 = {m2:.4f} мэВ | m3 = {m3:.2f} мэВ")
    print(f"Сумма масс: {sum_nu:.2f} мэВ (предел DESI DR2 < 64 мэВ)")
    print(f"dm21^2 = {dm21_sq:.3e} эВ^2 (JUNO 2026: 7.50e-5 эВ^2)")

    print("\n=== 3. СОСТАВНЫЕ АДРОНЫ И ЦВЕТОВАЯ ТРУБКА (С72, С112) ===")
    hbar_c = 197.32698                                      # МэВ * фм
    a_fm = A_0 * 1.616255e-20                               # Шаг ячейки в фм
    sigma = np.pi * (LAMBDA ** 6) * hbar_c / (a_fm ** 2)    # Натяжение трубки, МэВ/фм
    lambda_qcd = (np.sqrt(np.pi) / 2.0) * (LAMBDA ** 3) * (E_CELL * 1000.0)  # МэВ
    # ИСПРАВЛЕНО: пересчёт единиц. sigma [МэВ/фм] -> [ГэВ/фм] (*1e-3), затем в ГэВ^2 через hbar_c = 0.19733 ГэВ*фм
    alpha_regge = 1.0 / (2.0 * np.pi * sigma * 1e-3 * 0.19732698)   # ГэВ^-2; при sigma = 883 -> 0.913 (С112)

    m_const = 336.0                                         # Конституентная масса u/d, МэВ
    m_nucleon = 3.0 * m_const - 0.25 * np.sqrt(2.0) * lambda_qcd
    m_delta = 3.0 * m_const + 0.75 * np.sqrt(2.0) * lambda_qcd
    m_rho = np.sqrt(1.0 / alpha_regge) * 1000.0             # МэВ

    print(f"Натяжение трубки sigma: {sigma:.1f} МэВ/фм | Lambda_QCD: {lambda_qcd:.1f} МэВ")
    print(f"Нуклон (p/n): {m_nucleon:.1f} МэВ | Дельта(1232): {m_delta:.1f} МэВ | Ро-мезон: {m_rho:.1f} МэВ")


def calc_pmns_matrix():
    print("\n=== 4. ДИАГОНАЛИЗАЦИЯ H_EFF И УГЛЫ СМЕШИВАНИЯ PMNS (С132, D.9) ===")
    # Бегущая константа alpha(M_Z) (С134)
    M_Z = 91.1876
    m_e_gev = 0.00051099895
    alpha_mz_inv = ALPHA_INV - (144.0 / (61.0 * np.pi)) * np.log(M_Z / m_e_gev)
    alpha_mz = 1.0 / alpha_mz_inv

    # Два варианта параметра t1 (см. примечание в README):
    #  A) t1 = 19*alpha(0)*(152/153) = 0.13771 — вариант корпуса С132
    #  B) t1 = 19*alpha(M_Z)*(152/153) = 0.14759 — вариант с бегущей константой
    variants = {
        "A (t1 = 19*alpha(0)*(152/153), корпус С132)": 19.0 * ALPHA * (152.0 / 153.0),
        "B (t1 = 19*alpha(M_Z)*(152/153), бегущая)":   19.0 * alpha_mz * (152.0 / 153.0),
    }

    for label, t1 in variants.items():
        # Параметры барьера оболочек гексагона (D.9)
        E0 = 1000.0 * LAMBDA
        E1 = 31.0 / 24.0
        E2 = 119.0 / 120.0
        t2 = 48.0 / 65.0
        t3 = 3.0 / 65.0
        phi_oct = np.pi / 4.0

        # Эрмитов гамильтониан 3x3 в базисе {|e0>, |e1>, |e2>}
        H_eff = np.array([
            [E0, np.sqrt(6.0) * t1, np.sqrt(12.0) * t3 * np.exp(1j * phi_oct)],
            [np.sqrt(6.0) * t1, E1, np.sqrt(2.0) * t2],
            [np.sqrt(12.0) * t3 * np.exp(-1j * phi_oct), np.sqrt(2.0) * t2, E2]
        ], dtype=complex)

        eigvals, U = np.linalg.eigh(H_eff)
        idx = np.argsort(eigvals)
        U = U[:, idx]

        unitarity_err = np.max(np.abs(U.conj().T @ U - np.eye(3)))
        sin2_13 = np.abs(U[0, 2]) ** 2
        sin2_12 = (np.abs(U[0, 1]) ** 2) / (1.0 - sin2_13)
        sin2_23 = (np.abs(U[1, 2]) ** 2) / (1.0 - sin2_13)
        J_cp = np.imag(U[0, 0] * U[1, 1] * np.conj(U[0, 1]) * np.conj(U[1, 0]))
        s12, c12 = np.sqrt(sin2_12), np.sqrt(1.0 - sin2_12)
        s23, c23 = np.sqrt(sin2_23), np.sqrt(1.0 - sin2_23)
        s13, c13 = np.sqrt(sin2_13), np.sqrt(1.0 - sin2_13)
        sin_delta = J_cp / (s12 * c12 * s23 * c23 * s13 * (c13 ** 2))
        delta_cp = np.arcsin(np.clip(sin_delta, -1.0, 1.0))

        print(f"\nВариант {label}:")
        print(f"  t1 = {t1:.5f}")
        print(f"  Унитарность U_PMNS (макс. ошибка): {unitarity_err:.2e}")
        print(f"  sin^2(theta_12) = {sin2_12:.6f} (цель: 6/20 = 0.300000)")
        print(f"  sin^2(theta_23) = {sin2_23:.6f} (цель: 11/19 = 0.578947)")
        print(f"  sin^2(theta_13) = {sin2_13:.6f} (цель: 1/45 = 0.022222)")
        print(f"  Инвариант Ярлскога J_CP = {J_cp:.6f}")
        print(f"  Дираковская фаза delta_CP = {delta_cp:.4f} рад ({np.degrees(delta_cp):.2f} град)")


def calc_cosmology():
    print("\n=== 5. КОСМОЛОГИЧЕСКИЕ КОНСТАНТЫ И БАРИОННАЯ АСИММЕТРИЯ (С135–С140) ===")
    p_now = 200.0 + 7.0 / 3.0
    N_now = 2.0 ** p_now
    t_now_sec = N_now * T_P
    t_now_gyr = t_now_sec / (365.25 * 24.0 * 3600.0 * 1e9)

    kappa_lambda = np.pi / A_0
    lambda_lp2 = kappa_lambda / (N_now ** 2)

    omega_c_to_b = 397.0 / 74.0
    omega_b_h2 = 0.02237
    omega_c_h2 = omega_c_to_b * omega_b_h2

    eta_b = 36.0 * LAMBDA * (ALPHA ** 2)
    A_s = ((1000.0 * LAMBDA) ** 2) / 48.0
    n_s = 1.0 - 6.0 / p_now

    print(f"Тактовый возраст N_now: {N_now:.4e} тактов ({t_now_gyr:.3f} млрд лет)")
    print(f"Космологическая постоянная Lambda*l_P^2: {lambda_lp2:.4e}")
    print(f"Отношение Omega_c / Omega_b: {omega_c_to_b:.6f} | Omega_c * h^2: {omega_c_h2:.5f}")
    print(f"Барионная асимметрия eta_b: {eta_b:.4e}")
    print(f"Первичные возмущения: A_s = {A_s:.4e} | n_s(p_now) = {n_s:.5f}")


if __name__ == "__main__":
    print(f"База: a = {A_0:.5f} l_P | lambda = {LAMBDA:.5e} | alpha^-1 = {ALPHA_INV:.7f} | v = {V_HEX:.2f} ГэВ")
    calc_particle_masses()
    calc_pmns_matrix()
    calc_cosmology()
