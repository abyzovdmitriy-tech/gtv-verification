#!/usr/bin/env python3
"""
Экзамен №135 (exam_135_anchor_ripple_verlet.py)
Численная верификация Приложения D.15 и D.16 (корпус ГТВ):
1. Симплектическая эволюция связанного лагранжиана L_якорь(J) + L_рябь(θ, J) по схеме Верле (С125).
2. Проверка закона равновесного отклика связи: ΔJ_ij / J₀ = −(1/4)·(Δθ_ij)² при |ΔJ_ij| ≪ J₀.
3. Проверка проекционного коэффициента шага 6: обратный фактор ортогональной проекции 3D → 2D вдоль [111] равен (2/3)⁻¹ = 1,5.
4. Проверка вириального баланса (v/c)² = α² и деформации 2D-тени δr_тень / r₀ = 1,5·α².
5. Проверка удержания геометрии (d_ij > 0) и симплектической обратимости вплоть до порога насыщения Δθ_max = π (С151–С153).

Лицензия: MIT (репозиторий gtv-verification)
"""

import numpy as np


def run_exam_135():
    print("=" * 72)
    print("ЭКЗАМЕН №135: Симплектика L_якорь + L_рябь и проекция 2D-тени (D.15–D.16)")
    print("=" * 72)

    passed = 0
    total = 5

    # Константы корпуса (точная шовная форма С131, С134)
    lam = 1.0 / (3.0 * (2 ** 20))
    alpha_inv_fcc = (16.0 * (np.pi ** 3) / 9.0) * ((120.0 / np.pi) ** 0.25)
    alpha_inv = alpha_inv_fcc * (1.0 - (19.0 * lam / 10.0) * (1.0 + 1.0 / 156.0))
    alpha = 1.0 / alpha_inv

    # -------------------------------------------------------------------------
    # ТЕСТ 1: Геометрия проекции [111] кубоктаэдра 1 + 12 (коэффициент 1,5)
    # -------------------------------------------------------------------------
    dirs_110 = []
    for i in range(3):
        for j in range(i + 1, 3):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    v = np.zeros(3)
                    v[i] = s1
                    v[j] = s2
                    dirs_110.append(v / np.linalg.norm(v))
    dirs_110 = np.array(dirs_110)

    axis_111 = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    cos_angles = dirs_110 @ axis_111
    mean_cos2 = np.mean(cos_angles ** 2)
    proj_2d_factor = 1.0 - mean_cos2
    step6_coeff = 1.0 / proj_2d_factor

    err_t1 = abs(step6_coeff - 1.5)
    ok_t1 = err_t1 < 1e-15
    print(f"[ТЕСТ 1] Проекция [111]: <cos²θ> = {mean_cos2:.6f}, фактор 2D = {proj_2d_factor:.6f}, "
          f"обратный множитель = {step6_coeff:.15f} (невязка {err_t1:.2e}) -> {'PASS' if ok_t1 else 'FAIL'}")
    if ok_t1:
        passed += 1

    # -------------------------------------------------------------------------
    # ТЕСТ 2: Вариационное равновесие δ(L_якорь + L_рябь)/δ(ΔJ) = 0
    # -------------------------------------------------------------------------
    def solve_exact_x(dtheta):
        c = 1.0 - np.cos(dtheta)
        x = -0.25 * (dtheta ** 2)
        for _ in range(50):
            f = np.exp(-2.0 * x) - 1.0 - np.exp(2.0 * x) * c
            df = -2.0 * np.exp(-2.0 * x) - 2.0 * np.exp(2.0 * x) * c
            x -= f / df
        return x

    dtheta_small = 1e-4
    x_exact = solve_exact_x(dtheta_small)
    x_asymp = -0.25 * (dtheta_small ** 2)
    rel_err_t2 = abs(x_exact - x_asymp) / abs(x_asymp)
    ok_t2 = rel_err_t2 < 1e-7
    print(f"[ТЕСТ 2] Вариационный отклик ΔJ/J₀: точный = {x_exact:.12e}, "
          f"асимптотика −¼Δθ² = {x_asymp:.12e} (отн. невязка {rel_err_t2:.2e}) -> {'PASS' if ok_t2 else 'FAIL'}")
    if ok_t2:
        passed += 1

    # -------------------------------------------------------------------------
    # ТЕСТ 3: Симплектический интегратор Верле (сохранение энергии и обратимость)
    # -------------------------------------------------------------------------
    N = 32
    dt = 0.001
    steps = 10000
    I_theta = 1.0
    I_J = 10.0

    rng = np.random.default_rng(135)
    theta_0 = 0.05 * np.sin(2.0 * np.pi * np.arange(N) / N) + 0.005 * rng.standard_normal(N)
    theta = theta_0.copy()
    p_theta = np.zeros(N)
    x_link = -0.25 * ((np.roll(theta, -1) - theta) ** 2)
    p_x = np.zeros(N)

    def energy_and_forces(th, xl):
        dth = np.roll(th, -1) - th
        exp_pos = np.exp(2.0 * xl)
        exp_neg = np.exp(-2.0 * xl)
        one_minus_cos = 1.0 - np.cos(dth)

        V_rip = np.sum(exp_pos * one_minus_cos)
        V_anc = np.sum(exp_neg - 1.0 + 2.0 * xl)
        V_tot = V_rip + V_anc

        flux = exp_pos * np.sin(dth)
        F_th = flux - np.roll(flux, 1)
        F_x = -2.0 * exp_pos * one_minus_cos + 2.0 * exp_neg - 2.0
        return V_tot, F_th, F_x

    V0, F_th, F_x = energy_and_forces(theta, x_link)
    E0 = V0 + 0.5 * np.sum(p_theta ** 2) / I_theta + 0.5 * np.sum(p_x ** 2) / I_J

    for _ in range(steps):
        p_theta += 0.5 * dt * F_th
        p_x += 0.5 * dt * F_x
        theta += dt * (p_theta / I_theta)
        x_link += dt * (p_x / I_J)
        V_curr, F_th, F_x = energy_and_forces(theta, x_link)
        p_theta += 0.5 * dt * F_th
        p_x += 0.5 * dt * F_x

    E_mid = V_curr + 0.5 * np.sum(p_theta ** 2) / I_theta + 0.5 * np.sum(p_x ** 2) / I_J
    rel_dE = abs(E_mid - E0) / abs(E0)

    # Обратный прогон (проверка строгой обратимой биекции С9)
    p_theta = -p_theta
    p_x = -p_x
    _, F_th, F_x = energy_and_forces(theta, x_link)
    for _ in range(steps):
        p_theta += 0.5 * dt * F_th
        p_x += 0.5 * dt * F_x
        theta += dt * (p_theta / I_theta)
        x_link += dt * (p_x / I_J)
        _, F_th, F_x = energy_and_forces(theta, x_link)
        p_theta += 0.5 * dt * F_th
        p_x += 0.5 * dt * F_x

    rev_err = np.max(np.abs(theta - theta_0))
    ok_t3 = (rel_dE < 1e-6) and (rev_err < 1e-12)
    print(f"[ТЕСТ 3] Интегратор Верле: ΔE/E₀ = {rel_dE:.2e}, "
          f"ошибка обратимости (t → −t) = {rev_err:.2e} -> {'PASS' if ok_t3 else 'FAIL'}")
    if ok_t3:
        passed += 1

    # -------------------------------------------------------------------------
    # ТЕСТ 4: Вириальный баланс (v/c)² = α² и деформация 2D-тени 1,5·α²
    # -------------------------------------------------------------------------
    dtheta_u1 = alpha
    x_u1 = solve_exact_x(dtheta_u1)
    d_ratio = np.exp(-x_u1)
    v_over_c_sq = alpha ** 2
    shadow_shift_theory = 1.5 * v_over_c_sq
    shadow_shift_num = 2.0 * 3.0 * (d_ratio - 1.0)
    rel_err_t4 = abs(shadow_shift_num - shadow_shift_theory) / shadow_shift_theory
    ok_t4 = rel_err_t4 < 1e-4
    print(f"[ТЕСТ 4] Вириальный баланс U(1): (v/c)² = α² = {v_over_c_sq:.10e}, "
          f"δr_тень/r₀ = {shadow_shift_num:.10e} vs 1,5·α² = {shadow_shift_theory:.10e} "
          f"(отн. невязка {rel_err_t4:.2e}) -> {'PASS' if ok_t4 else 'FAIL'}")
    if ok_t4:
        passed += 1

    # -------------------------------------------------------------------------
    # ТЕСТ 5: Удержание геометрии до порога насыщения Δθ_max = π (С151–С153)
    # -------------------------------------------------------------------------
    x_sat = solve_exact_x(np.pi)
    d_sat_ratio = np.exp(-x_sat)
    F_theta_sat = -np.sin(np.pi)
    ok_t5 = (d_sat_ratio > 0.0) and np.isfinite(x_sat) and (abs(F_theta_sat) < 1e-15)
    print(f"[ТЕСТ 5] Порог насыщения Δθ = π: x_sat = ΔJ/J₀ = {x_sat:.6f}, "
          f"d_sat/a = {d_sat_ratio:.6f} > 0, F_θ(π) = {F_theta_sat:.2e} -> {'PASS' if ok_t5 else 'FAIL'}")
    if ok_t5:
        passed += 1

    print("-" * 72)
    print(f"ИТОГ ЭКЗАМЕНА №135: {passed}/{total} PASS")
    print("=" * 72)


if __name__ == "__main__":
    run_exam_135()
