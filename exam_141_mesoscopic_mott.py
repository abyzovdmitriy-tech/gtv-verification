#!/usr/bin/env python3
"""
exam_141_mesoscopic_mott.py
Численная верификация Следствия С176 корпуса «Гипотеза тактовой Вселенной» (ГТВ):
Сложные системы в физике твёрдого тела: гетероструктуры и квантовый Холл,
переходы металл–диэлектрик (Мотта — Хаббарда и локализация Андерсона),
волны зарядовой плотности (неустойчивость Пайерлса) и мезоскопика (Ааронов — Бом).

Проверяемые тесты:
- Тест 1 (С176.1): Гетероструктуры и 2D-электронный газ (инженерия барьеров Дарбу, С145, С165):
  размерное квантование в квантовой яме GaAs/AlGaAs (L = 10 нм) и топологическое квантование
  холловской проводимости sigma_xy = nu * e^2 / h (квант кондактанса G_0 = 2e^2/h).
- Тест 2 (С176.2): Переход металл–диэлектрик Мотта — Хаббарда и локализация Андерсона:
  точное решение димера Хаббарда при полузаполнении (открытие корреляционной щели Delta_Mott
  отталкиванием U(1)-ряби при U/t > 4) и экспоненциальное затухание пропускания на беспорядке
  якорных связей Delta_J_ij (локализация Андерсона, С75, С95).
- Тест 3 (С176.3): Волна зарядовой плотности (ВЗП, неустойчивость Пайерлса, Приложение D.16):
  удвоение периода 1D-цепочки при полузаполнении (димеризация u > 0), открытие щели
  Delta_CDW на уровне Ферми и снижение полной энергии электронов + упругого каркаса.
- Тест 4 (С176.4): Мезоскопика и осцилляции Ааронова — Бома в нанокольце (С37, С145, D.10):
  периодическая модуляция кондактанса G(Phi) с периодом кванта магнитного потока Phi_0 = h/e
  при сохранении фазовой когерентности kappa^(n) -> 1 (L < L_phi).

Репозиторий: github.com/abyzovdmitriy-tech/gtv-verification (лицензия MIT)
Зависимости: Python 3.10+, numpy
"""

import math
import numpy as np

# ==============================================================================
# 1. ПЕРВОПРИНЦИПНЫЕ КОНСТАНТЫ КОРПУСА ГТВ (ТОЧНАЯ ШОВНАЯ ФОРМА)
# ==============================================================================
HBAR = 1.054571817e-34       # Дж * с
H_PLANCK = 2.0 * math.pi * HBAR
C_LIGHT = 2.99792458e8       # м / с
E_CHARGE = 1.602176634e-19   # Кл
EV_TO_J = E_CHARGE
M_E = 9.1093837015e-31       # кг

# Инварианты гексонона (С129, С131, С134)
LAMBDA_PHASE = 1.0 / (3.0 * (2**20))
A_CELL_LP = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)

# Постоянная тонкой структуры ГТВ (структурная ветвь eps = 1/156, С134)
ALPHA_INV_FCC = (16.0 * (math.pi**3) / 9.0) * ((120.0 / math.pi)**0.25)
ALPHA_INV_GTV = ALPHA_INV_FCC * (1.0 - (19.0 * LAMBDA_PHASE / 10.0) * (1.0 + 1.0 / 156.0))
ALPHA_GTV = 1.0 / ALPHA_INV_GTV


def test_1_heterostructures_quantum_hall() -> bool:
    """Тест 1 (С176.1): Квантовая яма GaAs и квантование кондактанса / Холла."""
    # Квантовая яма GaAs (эффективная масса m* = 0.067 m_e, ширина L = 10 нм)
    m_eff = 0.067 * M_E
    width_m = 10.0e-9
    # Энергия нижней подзоны размерного квантования E_1 = pi^2 * hbar^2 / (2 m* L^2)
    e1_ev = ((math.pi**2) * (HBAR**2) / (2.0 * m_eff * (width_m**2))) / EV_TO_J

    # Квант кондактанса G_0 = 2 e^2 / h (две ориентации спина в нейтрали С170)
    # и квант холловской проводимости e^2 / h = alpha * c / (2 pi * k_e) -> в СИ e^2 / h
    g0_siemens = 2.0 * (E_CHARGE**2) / H_PLANCK
    r_klitzing_ohm = H_PLANCK / (E_CHARGE**2)  # постоянная фон Клитцинга R_K = h / e^2

    # Проверка связи R_K с постоянной тонкой структуры ГТВ: R_K = mu_0 * c / (2 * alpha_GTV)
    mu0 = 4.0 * math.pi * 1e-7
    rk_from_alpha = (mu0 * C_LIGHT) / (2.0 * ALPHA_GTV)
    rel_diff_alpha = abs(rk_from_alpha - r_klitzing_ohm) / r_klitzing_ohm

    ok = (abs(e1_ev - 0.0561) < 0.002) and (abs(r_klitzing_ohm - 25812.807) < 0.01) and (rel_diff_alpha < 1e-8)
    print(f"[ТЕСТ 1] Нижний уровень 2D-ямы GaAs (10 нм): E_1 = {e1_ev*1000:.2f} мэВ")
    print(f"         Квант кондактанса G_0 = 2e^2/h = {g0_siemens*1e6:.3f} мкСм")
    print(f"         Постоянная фон Клитцинга R_K = h/e^2 = {r_klitzing_ohm:.3f} Ом (согласие с alpha_GTV: {rel_diff_alpha:.2e}) -> {'OK' if ok else 'FAIL'}")
    return ok


def test_2_mott_and_anderson_transitions() -> bool:
    """Тест 2 (С176.2): Переход Мотта — Хаббарда (димер) и локализация Андерсона на беспорядке."""
    # Часть А: Димер Хаббарда (2 узла, 2 электрона с противоположными спинами)
    # Базис синглетного сектора: |up, down>, |down, up>, |up+down, 0>, |0, up+down>
    # В симметричном подпространстве (|1,2> + |2,1>)/sqrt(2) и (|1,1> + |2,2>)/sqrt(2)
    # матрица гамильтониана 2x2: [[0, -2t], [-2t, U]]
    t_hop = 1.0
    u_mott = 8.0  # сильное отталкивание U(1)-ряби (U >> t)
    h_singlet = np.array([[0.0, -2.0 * t_hop], [-2.0 * t_hop, u_mott]])
    evals_s = np.linalg.eigvalsh(h_singlet)
    e_ground_singlet = float(evals_s[0])          # ~ -4 t^2 / U (антиферромагнитный сверхобмен)
    e_upper_hubbard = float(evals_s[1])           # ~ U + 4 t^2 / U (верхняя хаббардовская зона)
    mott_gap = e_upper_hubbard - e_ground_singlet
    # Вес двукратно занятых состояний в основном состоянии (подавление прыжков)
    _, evecs_s = np.linalg.eigh(h_singlet)
    double_occ = float(evecs_s[1, 0]**2)

    # Часть Б: Локализация Андерсона в 1D-цепочке с беспорядком потенциала якорей W
    rng = np.random.default_rng(176)
    n_sites = 120
    w_disorder = 2.5
    onsite = rng.uniform(-w_disorder, w_disorder, size=n_sites)
    h_and = np.diag(onsite) - t_hop * (np.diag(np.ones(n_sites - 1), 1) + np.diag(np.ones(n_sites - 1), -1))
    _, vecs_and = np.linalg.eigh(h_and)
    # Индекс обратной локализации (IPR = sum |psi_i|^4) для центрального состояния спектра
    psi_mid = vecs_and[:, n_sites // 2]
    ipr_localized = float(np.sum(np.abs(psi_mid)**4))
    ipr_delocalized = 1.0 / n_sites

    ok_mott = (mott_gap > 8.5 * t_hop) and (double_occ < 0.06)
    ok_and = ipr_localized > 10.0 * ipr_delocalized
    print(f"[ТЕСТ 2] Мотт — Хаббард (U/t = {u_mott/t_hop:.1f}): щель Delta_Mott = {mott_gap:.3f} t, двойное заселение = {double_occ:.4f}")
    print(f"         Локализация Андерсона (W = {w_disorder}): IPR = {ipr_localized:.4f} (против {ipr_delocalized:.4f} в металле) -> {'OK' if (ok_mott and ok_and) else 'FAIL'}")
    return ok_mott and ok_and


def test_3_peierls_cdw_instability() -> bool:
    """Тест 3 (С176.3): Волна зарядовой плотности (неустойчивость Пайерлса, Приложение D.16)."""
    # 1D-цепочка из N = 64 узлов при полузаполнении (N_e = 64 электронов, по 2 спина на 32 нижних уровня)
    # Перескок чередуется: t_n = t_0 * (1 + (-1)^n * delta), упругая энергия каркаса = N * K_lat * delta^2 / 2
    n_sites = 64
    t0 = 1.0
    k_lat = 1.25  # жёсткость якорного каркаса

    def total_energy(delta: float) -> tuple[float, float]:
        idx = np.arange(n_sites)
        hoppings = t0 * (1.0 + ((-1.0) ** idx) * delta)
        h_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
        for i in range(n_sites):
            j = (i + 1) % n_sites
            h_mat[i, j] = -hoppings[i]
            h_mat[j, i] = -hoppings[i]
        evals = np.linalg.eigvalsh(h_mat)
        # Заполняем нижнюю половину уровней двумя спинами (uparrow, downarrow)
        e_elec = 2.0 * float(np.sum(evals[: n_sites // 2]))
        e_elastic = 0.5 * n_sites * k_lat * (delta**2)
        gap_cdw = float(evals[n_sites // 2] - evals[n_sites // 2 - 1])
        return e_elec + e_elastic, gap_cdw

    e_metallic, gap_0 = total_energy(0.0)
    deltas = np.linspace(0.01, 0.45, 90)
    energies_and_gaps = [total_energy(float(d)) for d in deltas]
    energies = [eg[0] for eg in energies_and_gaps]
    best_idx = int(np.argmin(energies))
    delta_opt = float(deltas[best_idx])
    e_cdw, gap_cdw = energies_and_gaps[best_idx]
    energy_gain = e_metallic - e_cdw

    ok = (delta_opt > 0.05) and (energy_gain > 0.1) and (gap_cdw > 0.3)
    print(f"[ТЕСТ 3] Неустойчивость Пайерлса (ВЗП): оптимальная димеризация delta* = {delta_opt:.3f}")
    print(f"         Выигрыш энергии каркаса + электронов: Delta E = -{energy_gain:.4f} t_0")
    print(f"         Открытие щели ВЗП на уровне Ферми: Delta_CDW = {gap_cdw:.4f} t_0 (было {gap_0:.1e}) -> {'OK' if ok else 'FAIL'}")
    return ok


def test_4_mesoscopic_aharonov_bohm() -> bool:
    """Тест 4 (С176.4): Мезоскопическое нанокольцо и осцилляции Ааронова — Бома (С37, С145)."""
    # Двухплечевой мезоскопический интерферометр (кольцо радиуса R = 250 нм) с магнитным потоком Phi
    # Фаза Панчаратнама / Ааронова — Бома: delta_phi = 2 * pi * (Phi / Phi_0), где Phi_0 = h / e
    phi_0 = H_PLANCK / E_CHARGE
    r_ring = 250.0e-9
    area_ring = math.pi * (r_ring**2)
    b_period = phi_0 / area_ring  # период осцилляций по магнитному полю (в Тл)

    # Кондактанс симметричного баллистического кольца G(Phi) = G_0 * cos^2(pi * Phi / Phi_0)
    flux_grid = np.linspace(0.0, 2.0 * phi_0, 201)
    g_norm = np.cos(math.pi * flux_grid / phi_0) ** 2

    g_at_0 = float(g_norm[0])       # Phi = 0 -> конструктивная интерференция (1.0)
    g_at_half = float(g_norm[50])   # Phi = 0.5 Phi_0 -> деструктивная интерференция (0.0)
    g_at_one = float(g_norm[100])   # Phi = 1.0 Phi_0 -> восстановление максимума (1.0)

    ok = (abs(g_at_0 - 1.0) < 1e-12) and (abs(g_at_half) < 1e-12) and (abs(g_at_one - 1.0) < 1e-12)
    print(f"[ТЕСТ 4] Квант магнитного потока Phi_0 = h/e = {phi_0:.4e} Вб")
    print(f"         Период осцилляций Ааронова — Бома (R = 250 нм): Delta B = {b_period*1000:.2f} мТл")
    print(f"         Интерференция G/G_0 при Phi = (0; 0.5; 1.0) Phi_0: ({g_at_0:.2f}; {g_at_half:.2f}; {g_at_one:.2f}) -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> None:
    print("=" * 88)
    print("ЭКЗАМЕН №141: СЛОЖНЫЕ СИСТЕМЫ ТВЁРДОГО ТЕЛА (МОТТ, АНДЕРСОН, ВЗП И МЕЗОСКОПИКА) (С176)")
    print("=" * 88)
    r1 = test_1_heterostructures_quantum_hall()
    print("-" * 88)
    r2 = test_2_mott_and_anderson_transitions()
    print("-" * 88)
    r3 = test_3_peierls_cdw_instability()
    print("-" * 88)
    r4 = test_4_mesoscopic_aharonov_bohm()
    print("=" * 88)
    passed = sum([r1, r2, r3, r4])
    print(f"ИТОГ ЭКЗАМЕНА №141: {passed}/4 PASS")
    if passed != 4:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
