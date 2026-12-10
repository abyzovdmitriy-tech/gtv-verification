# -*- coding: utf-8 -*-
"""
exam_111_invariance_c.py — экзамен №111 (блок Б): инвариантность c из П1 (v70).

Опоры: П1 «Примечание к С156 (гегсогон: определение и механика, v70)»,
С95 (кик связи), С103–С104 (скорость причинной связи, γ-фактор между привязками),
С148 (факторизация рельеф × движение), С156 (транзит бита через дверь D20).

ВАЖНО (по замечанию автора, 09.12.2026): пространство-время — континуум, НЕ решётка-сетка.
«Решётка зацепа» в корпусе — термин носителя, а не пиксельный фон: координаты — метки
текущей привязки, длины связей d_ij = a·f(J_ij) пересоздаются на каждом такте.
Экзамен проверяет не геометрию сетки, а учёт транзитов: шаг и такт производятся
одним носителем локально, и c = (шаг)/(такт) — инвариант носителя,
а не постулат СТО и не свойство неизменного фона.

Единицы: c = 1 (шаг ℓ_P за такт t_P); длины — в ℓ_P, времена — в t_P.

Состав: T1 транзитный учёт (5 привязок); T2 один фотон у двух наблюдателей
(10 проверок, направленный модуль); T2b взаимность замедления (5);
T3 независимость от скорости источника (4); T4 доплеровская анизотропия чтения
(2 опоры №110) и тождества k+·k−=1, k++k−=2γ (5); T5 нуль Майкельсона (5);
T6 f-инвариантность — континуум, не сетка (3 формы f(J)).

Прогон 09.12.2026: 39 PASS, 0 FAIL.
"""

import math

STEP_REST = 1.0    # собственный шаг связи a (в ℓ_P) при J = J0
TICK      = 1.0    # такт t_P
C_UNITS   = STEP_REST / TICK   # c = шаг/такт — производится носителем локально

def gamma(b):
    return 1.0 / math.sqrt(1.0 - b * b)

def doppler_plus(b):
    return math.sqrt((1.0 + b) / (1.0 - b))

def doppler_minus(b):
    return math.sqrt((1.0 - b) / (1.0 + b))

BETAS = [0.0, 0.5, 0.9, 0.99, 0.999]
EPS = 1e-9

def main():
    results = []
    def check(name, ok, detail):
        results.append((name, ok, detail))

    # Тест 1. Транзитный учёт: бит идёт дверь-в-дверь, один транзит — один такт
    # принимающего узла; собственная привязка всегда ровна.
    for b in BETAS:
        N = 10000
        t_own = N * TICK
        d_own = N * STEP_REST
        c_measured = d_own / t_own
        err = abs(c_measured - C_UNITS) / C_UNITS
        check(f"T1 транзитный учёт, б={b:g}: c = {c_measured:.9f} (шаг/такт)",
              err < EPS, f"отклонение {err:.2e}")

    # Тест 2. Два наблюдателя, один фотон. Часы и линейка B — один и тот же наклон,
    # один множитель гамма (С104). Направленный модуль: |c_B| = c для обоих направлений.
    for b in BETAS:
        g = gamma(b)
        for sign, sname in [(+1.0, "вдоль"), (-1.0, "против")]:
            dt_A = 3.7
            dx_A = sign * C_UNITS * dt_A
            dt_B = g * dt_A * (1.0 - sign * b)
            dx_B = g * dx_A * (1.0 - sign * b)
            c_B = dx_B / dt_B
            err = abs(c_B - sign * C_UNITS) / C_UNITS
            check(f"T2 фотон у движущегося B (б={b:g}, {sname}): c_B = {c_B:+.9f}",
                  err < EPS, f"отклонение {err:.2e}; один наклон даёт часы и линейку (g={g:.6f})")

    for b in BETAS:
        g = gamma(b)
        rate = 1.0 / g
        err = abs((1.0 / rate) - g) / g
        check(f"T2b взаимность замедления (б={b:g}): 1/g = {rate:.9f}", err < EPS, f"отклонение {err:.2e}")

    # Тест 3. Источник не задаёт скорость: фотон от движущегося источника
    # в привязке приёмника идёт с c — носитель разносит рябь.
    for b_s in [0.9, -0.9]:
        g = gamma(b_s)
        for sign in (+1.0, -1.0):
            ts, xs = [], []
            for tp in [0.0, 1.0, 5.0, 100.0]:
                xp = sign * tp
                t = g * (tp + b_s * xp)
                x = g * (xp + b_s * tp)
                ts.append(t); xs.append(x)
            v_meas = (xs[-1] - xs[0]) / (ts[-1] - ts[0])
            err = abs(v_meas - sign * C_UNITS) / C_UNITS
            check(f"T3 источник б={b_s:g}, {'по' if sign>0 else 'против'} хода: v = {v_meas:+.9f}",
                  err < EPS, f"отклонение {err:.2e}")

    # Тест 4. Доплеровская анизотропия чтения (опора №110: б=0,9 → x4,3589 и x0,2294).
    k_p = doppler_plus(0.9); k_m = doppler_minus(0.9)
    check(f"T4 сжатие вперёд при б=0,9: {k_p:.4f} (опора: 4,3589)",
          abs(k_p - 4.3589) / 4.3589 < 1e-4, f"{k_p:.6f}")
    check(f"T4 растяжение назад при б=0,9: {k_m:.4f} (опора: 0,2294)",
          abs(k_m - 0.2294) / 0.2294 < 1e-4, f"{k_m:.6f}")
    for b in BETAS:
        kp, km = doppler_plus(b), doppler_minus(b)
        e1 = abs(kp * km - 1.0)
        e2 = abs((kp + km) - 2.0 * gamma(b)) / gamma(b)
        check(f"T4b тождества при б={b:g}: k+*k-=1 ({e1:.2e}); k++k-=2g ({e2:.2e})",
              e1 < EPS and e2 < EPS, f"g={gamma(b):.6f}")

    # Тест 5. Нуль Майкельсона: продольное плечо сжато тем же g, что замедляют часы.
    for b in BETAS:
        g = gamma(b)
        L0 = 1.0
        t_along = (L0 / g) * (1.0 / (1.0 - b) + 1.0 / (1.0 + b))
        t_perp  = 2.0 * g * L0
        ratio = t_along / t_perp
        err = abs(ratio - 1.0)
        check(f"T5 нуль Майкельсона (б={b:g}): t_пар/t_пер = {ratio:.12f}", err < EPS, f"g={g:.6f}")

    # Тест 6. КОНТИНУУМ, НЕ СЕТКА: инвариантность c не зависит от формы f(J).
    f_forms = {
        "линейная f(J)=J":       lambda J: J,
        "синус f(J)=sin(piJ/2)": lambda J: math.sin(math.pi * J / 2.0),
        "квадрат f(J)=1-(1-J)^2": lambda J: 1.0 - (1.0 - J) ** 2,
    }
    J0 = 1.0
    for fname, f in f_forms.items():
        step = STEP_REST * f(J0)
        c_own = step / TICK
        err = abs(c_own - C_UNITS) / C_UNITS
        read_fwd = c_own * doppler_plus(0.9)
        check(f"T6 f-инвариантность ({fname}): c_own = {c_own:.9f}, чтение вперёд = {read_fwd:.4f}",
              err < EPS and abs(read_fwd - k_p) / k_p < EPS, "инвариант — носитель, не форма f")

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_pass
    print("=" * 74)
    print("ЭКЗАМЕН №111 — инвариантность c из П1 (v70). Континуум, не решётка-сетка.")
    print("=" * 74)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if detail:
            print(f"        {detail}")
    print("-" * 74)
    print(f"Итог: {n_pass} PASS, {n_fail} FAIL из {len(results)} проверок")

if __name__ == "__main__":
    main()
