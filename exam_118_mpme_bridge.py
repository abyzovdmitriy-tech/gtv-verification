import math


def run_exam_118_mpme_bridge():
    print("=" * 72)
    print("ЭКЗАМЕН №118: МОСТ ФАЗА <-> МАССА (m_P / m_e и G) БЕЗ ОКРУГЛЕНИЙ")
    print("=" * 72)

    # 1. Точные инварианты ядра гексагона (1 + 6 + 12 + 1 = 20)
    lam = 1.0 / (3.0 * (2**20))
    a_ratio = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)  # 1559 / 936

    # 2. Калибровочный сектор: ветвь eps = 1/156 (С114, С134)
    alpha_fcc_inv = (16.0 * (math.pi**3) / 9.0) * ((120.0 / math.pi) ** 0.25)
    eps = 1.0 / 156.0
    alpha_inv = alpha_fcc_inv * (1.0 - (19.0 * lam / 10.0) * (1.0 + eps))
    alpha = 1.0 / alpha_inv

    # 3. Отношение масштаба вакуума к планковской массе v_hex / m_P (С133)
    # E_cell / E_P = 1 / a_ratio
    v_to_mp = 2.0 * math.pi * (152.0 / 153.0) * (lam**2) * (alpha**2) / a_ratio

    # 4. Отношение массы тау-лептона к вакууму m_tau / v_hex (С137, v42)
    # Структурный кандидат 197/190 = 1 + 7/190 (сердцевина 7 узлов на полуцикле 19*10)
    mtau_to_v = (197.0 / 190.0) / (math.sqrt(2.0) * (2.0 ** (20.0 / 3.0)))

    # 5. Лептонная лестница: тождество Коидэ (Q = 2/3) + оператор окна delta = 3/511 (С105, С137)
    delta = 3.0 / (2**9 - 1)  # 3 / 511
    k_em = (2.0 / 3.0) * alpha * (1.0 - delta)  # отношение m_e / m_mu

    # Решаем уравнение Коидэ: (m_e + m_mu + m_tau) / (sqrt(m_e) + sqrt(m_mu) + sqrt(m_tau))^2 = 2/3
    # Обозначим x = sqrt(m_mu / m_tau). Тогда sqrt(m_e / m_tau) = sqrt(k_em) * x
    # Уравнение сводится к квадратному: A*x^2 + B*x + C = 0
    s_k = math.sqrt(k_em)
    A = 1.0 + k_em - 2.0 * ((1.0 + s_k) ** 2)
    B = -4.0 * (1.0 + s_k)
    C = 1.0 - 2.0
    disc = B**2 - 4.0 * A * C
    # Выбираем физический корень (0 < x < 1)
    x1 = (-B + math.sqrt(disc)) / (2.0 * A)
    x2 = (-B - math.sqrt(disc)) / (2.0 * A)
    x = x1 if 0.0 < x1 < 1.0 else x2

    mmu_to_mtau = x**2
    me_to_mtau = k_em * mmu_to_mtau

    # 6. Итоговое отношение m_P / m_e и расчёт гравитационной постоянной G
    mp_to_me_gtv = 1.0 / (v_to_mp * mtau_to_v * me_to_mtau)

    # Эталоны CODATA 2022/2024 для проверки
    hbar = 1.054571817e-34
    c = 299792458.0
    me_kg = 9.1093837139e-31
    G_codata = 6.67430e-11
    mp_to_me_codata = math.sqrt(hbar * c / G_codata) / me_kg

    G_gtv = (hbar * c) / ((me_kg**2) * (mp_to_me_gtv**2))

    # Проверка промежуточных масс (при точном v_codata = 246.21965 ГэВ для сверки с PDG)
    v_pdg_mev = 246219.65
    mtau_mev = mtau_to_v * v_pdg_mev
    mmu_mev = mmu_to_mtau * mtau_mev

    err_mp_me = (mp_to_me_gtv - mp_to_me_codata) / mp_to_me_codata * 100.0
    err_G = (G_gtv - G_codata) / G_codata * 100.0

    print(f"1. Точный шаг ячейки a / l_P     : {a_ratio:.12f} (1559/936)")
    print(f"2. Обратная константа alpha^-1   : {alpha_inv:.8f}")
    print(f"3. Масса тау (кандидат 197/190)  : {mtau_mev:.3f} МэВ (PDG: 1776.860 МэВ)")
    print(f"4. Масса мюона (Коидэ + 3/511)   : {mmu_mev:.4f} МэВ (PDG: 105.6584 МэВ)")
    print("-" * 72)
    print(f"Отношение m_P / m_e (ГТВ)        : {mp_to_me_gtv:.6e}")
    print(f"Отношение m_P / m_e (CODATA)     : {mp_to_me_codata:.6e}")
    print(f"Невязка m_P / m_e                : {err_mp_me:+.4f}%")
    print("-" * 72)
    print(f"Гравитационная пост. G (ГТВ)     : {G_gtv:.5e} м^3/(кг*с^2)")
    print(f"Гравитационная пост. G (CODATA)  : {G_codata:.5e} м^3/(кг*с^2)")
    print(f"Невязка G                        : {err_G:+.4f}%")
    print("=" * 72)

    passed = abs(err_mp_me) < 0.02 and abs(err_G) < 0.03
    print(f"ВЕРДИКТ ЭКЗАМЕНА №118            : {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    run_exam_118_mpme_bridge()
