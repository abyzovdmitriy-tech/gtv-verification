import numpy as np
from scipy.special import erfcinv


def run_exam_137():
    # Первопринципные константы корпуса ГТВ
    lam = 1.0 / (3.0 * (2**20))               # С129: фазовый квант
    dphi_q = 6.0 * np.pi * lam                # С24, D.2: порог различимости 5.99211 мкрад
    hbar = 1.054571817e-34
    G = 6.67430e-11
    amu = 1.66053906660e-27

    # Параметры наносферы SiO2 (рабочее окно С126: 10^10 а.е.м., R = 125.6 нм, dx = 100 нм)
    M = 1e10 * amu
    R = 125.6e-9
    dx = 100e-9
    alpha_ov = dx / R                         # Перекрытие сфер (alpha_ov < 2)

    # Полином перекрытия сфер С126
    dE_G = (G * M**2 / (2.0 * R)) * (alpha_ov**2 - (3.0/8.0)*alpha_ov**3 + (1.0/80.0)*alpha_ov**5)
    Omega_0 = dE_G / hbar
    t_c_theory = dphi_q / Omega_0             # 19.2254 мс

    # Параметры пошаговой симуляции в реальном времени (крупнозернистый такт dt)
    eps = 0.05                                # Относительная дисперсия фоновой ряби (С110)
    n_traj = 50000                            # Ансамбль траекторий на графе
    n_steps = 400
    t_max = 1.4 * t_c_theory
    dt = t_max / n_steps
    times = np.linspace(0.0, t_max, n_steps)

    # Начальная суперпозиция: |c1|^2 = 0.36, |c2|^2 = 0.64 (якорь Симуляции 3)
    p1_init = 0.36
    rng = np.random.default_rng(42)

    # Интегрирование накопления фазы с фоновой рябью и симплектической бифуркацией на сепаратрисе
    omega_traj = rng.normal(loc=Omega_0, scale=eps * Omega_0, size=n_traj)
    phi = np.zeros(n_traj)
    locked = np.zeros(n_traj, dtype=bool)
    outcome_branch1 = np.zeros(n_traj, dtype=bool)
    visibility = np.zeros(n_steps)

    sigma_martingale = 0.15
    p_branch = np.full(n_traj, p1_init)

    for step in range(n_steps):
        # Видность определяется долей ещё не запертых когерентных траекторий
        visibility[step] = np.mean(~locked)

        # Шаг фазового дрейфа с микроскопической стохастической рябью
        noise_step = rng.normal(0.0, 1e-4 * dphi_q / np.sqrt(n_steps), size=n_traj)
        phi += omega_traj * dt + noise_step

        # Проверка выхода на сепаратрису V_запир (phi >= dphi_q)
        newly_hit = (~locked) & (phi >= dphi_q)
        if np.any(newly_hit):
            # Антисимметричный мартингал на сепаратрисе (С125)
            idx = np.where(newly_hit)[0]
            p_sub = p_branch[idx]
            active = np.ones(len(idx), dtype=bool)
            while np.any(active):
                ai = np.where(active)[0]
                xi = rng.choice([-1.0, 1.0], size=len(ai))
                pa = p_sub[ai]
                pa = pa + sigma_martingale * pa * (1.0 - pa) * xi
                pa = np.clip(pa, 0.0, 1.0)
                p_sub[ai] = pa
                active[ai] = (pa > 1e-4) & (pa < 1.0 - 1e-4)

            outcome_branch1[idx] = p_sub > 0.5
            locked[idx] = True

    # Измерение t_c (уровень V = 0.5) и ширины ступеньки (V: 0.9 -> 0.1)
    t_50 = np.interp(0.5, visibility[::-1], times[::-1])
    t_90 = np.interp(0.9, visibility[::-1], times[::-1])
    t_10 = np.interp(0.1, visibility[::-1], times[::-1])
    dt_sim = t_10 - t_90
    dt_analyt = 2.0 * np.sqrt(2.0) * erfcinv(0.2) * eps * t_c_theory

    p1_born = np.mean(outcome_branch1[locked])

    print(f"t_c (theory C126)    = {t_c_theory*1e3:.4f} ms")
    print(f"t_c (realtime sim)   = {t_50*1e3:.4f} ms (err = {abs(t_50-t_c_theory)/t_c_theory:.3%})")
    print(f"Step width (C110)    = {dt_analyt*1e3:.4f} ms")
    print(f"Step width (sim)     = {dt_sim*1e3:.4f} ms (err = {abs(dt_sim-dt_analyt)/dt_analyt:.3%})")
    print(f"Born P1 (target)     = {p1_init:.4f}")
    print(f"Born P1 (sim)        = {p1_born:.4f} (err = {abs(p1_born-p1_init):.4f})")

    assert abs(t_50 - t_c_theory) / t_c_theory < 0.01
    assert abs(dt_sim - dt_analyt) / dt_analyt < 0.02
    assert abs(p1_born - p1_init) < 0.005
    print("EXAM 137 STATUS: PASS (3/3)")


if __name__ == "__main__":
    run_exam_137()
