# -*- coding: utf-8 -*-
"""
gtv_spin_orbit_step1.py — Шаг 1: минимальный оператор решёточной динамики намотки.

Опора корпуса (ГТВ 5.7.0): С153 (E = J0[1-cos dth], F = -J0 sin dth),
D.11 (dth_max = pi), С77 (E_керн/J0 = 4.5/4.0/3.0 для L=3/4/6),
С144 (Ф = 2пи(1+a_e) за цикл — намотка поля одинарная, g=2 — репер Дарбу, С113),
С125 (запир V = g0[1-cos(2пи*dphi/dphi_q)], кандидат).

Модель: u_i — малые фазовые отклонения на L звеньях контура,
dth_i = 2пи/L + u_{i+1} - u_i; квадратичное расширение даёт
K = k_eff * D^T D, k_eff = J0*cos(2пи/L), спектр eps_n = 4sin^2(pi n/L).

Критерий устойчивости: все моды, кроме нулевой (n=0), СТРОГО положительны
(нулевые моды с n>=1 — маргинальные точки, восстановление отсутствует).
"""
import numpy as np

def difference_ring(L):
    D = np.zeros((L, L))
    for i in range(L):
        D[i, i] = -1.0
        D[i, (i + 1) % L] = 1.0
    return D

def stiffness(L):
    dt0 = 2.0 * np.pi / L
    D = difference_ring(L)
    k_eff = np.cos(dt0)
    return k_eff * (D.T @ D), k_eff, dt0

def theory_spectrum(L):
    return np.array([4.0 * np.sin(np.pi * n / L) ** 2 for n in range(L)])

def main():
    print("Шаг 1: оператор намотки на кольце; сверка с корпусом")
    for L in (3, 4, 6):
        K, k_eff, dt0 = stiffness(L)
        w = np.sort(np.linalg.eigvalsh(K))
        t = np.sort(k_eff * theory_spectrum(L))
        ok = np.allclose(w, t, atol=1e-12)
        # устойчивость: моды n>=1 строго положительны
        stable = "ДА" if np.all(w[1:] > 1e-12) else "НЕТ"
        if stable != "ДА":
            kind = ("неустойчива (отрицат. кривизна)" if w[1] < -1e-12
                    else "маргинальна (нулевая жёсткость)")
        else:
            kind = "устойчива"
        print(f"L={L}: dth0={dt0:.4f}, k_eff/J0={k_eff:+.3f}, "
              f"спектр=[{' '.join(f'{x:7.3f}' for x in w)}], "
              f"теория={ok}, устойч.={stable} — {kind}")
        print(f"      E_керн/J0 = {L*(1-np.cos(dt0)):.2f} "
              f"(С77: {[4.5, 4.0, 3.0][(3, 4, 6).index(L)]:.2f})")

if __name__ == "__main__":
    main()
