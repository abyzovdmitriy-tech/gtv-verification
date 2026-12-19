#!/usr/bin/env python3
"""
Экзамен №129 (к следствию С167 и закрытию Пункта 8 «Открытых проблем»):
Динамический отбор устойчивых намоток через ψ-аккумулятор двери D_20 в унитарном операторе U(19)
на свободной 12-связной топологии <110> (без 14-узлового куба, L = 3..7).

Основные проверяемые результаты:
1. Унитарность оператора зигзаг-эволюции U_zigzag = exp(-i * H_{1+6+12} * t_P / hbar) in U(19)
   (невязка ||U^dagger U - I||_max ~ 10^-15, С130).
2. Бескубический перебор простых направленных циклов без самопересечений на <110>:
   L = 3: 48 | L = 4: 264 | L = 5: 1 680 | L = 6: 11 640 | L = 7: 86 352.
3. Пошаговая динамика ψ-аккумулятора двери D_20 (снятие старшего бита b_k = floor(Phi_k / pi) mod 2,
   возврат дробного остатка delta_phi_k = Phi_k mod pi с обратной связью kappa = -lambda/1521, С130/С134)
   и условие бесцветности Z_3 (sum c_k == 0 mod 3, С39):
   - L = 5: 0 фермионов, 0 бозонов (полный топологический запрет);
   - L in {3, 4, 6}: 48 / 24 / 48 фермионов (всего 120 = 6 * 20 направленных состояний, 3 поколения);
   - L = 7: 0 фермионов, 144 бозона (12^2 направленных состояний, фермионы L=7 запрещены).
4. Полное замещение таблицы 144 кубических поворотов С34 динамическим правилом D_20.

Зависимости: только стандартная библиотека Python 3.10+ (math, cmath, sys).
"""

import cmath
import math
import sys


# ---------------------------------------------------------------------------
# 1. Унитарный оператор U_zigzag in U(19) гексонона (1 + 6 + 12)
# ---------------------------------------------------------------------------

def build_u19_operator():
    """
    Строит эрмитов гамильтониан H_{1+6+12} (19x19) и унитарный оператор эволюции
    U_zigzag = exp(-i * H * dt) in U(19) методом разложения Тейлора с контролем точности.
    """
    N = 19
    H = [[0.0] * N for _ in range(N)]

    # Потенциалы оболочек (керн 0, первое кольцо 1..6, внешнее кольцо 7..18)
    lam = 1.0 / (3.0 * (2 ** 20))
    E0 = 1000.0 * lam
    E1 = 31.0 / 24.0
    E2 = 119.0 / 120.0

    H[0][0] = E0
    for i in range(1, 7):
        H[i][i] = E1
    for i in range(7, 19):
        H[i][i] = E2

    # Связи керна (0) с 6 узлами первого кольца
    t1 = 0.13774
    for i in range(1, 7):
        H[0][i] = H[i][0] = t1

    # Внутрикольцевые связи C_6 и переходы на внешнее кольцо C_12
    t2 = 48.0 / 65.0
    for idx in range(6):
        u = 1 + idx
        v = 1 + ((idx + 1) % 6)
        H[u][v] = H[v][u] = 0.5 * t2
        w1 = 7 + (2 * idx)
        w2 = 7 + (2 * idx + 1)
        H[u][w1] = H[w1][u] = t2
        H[u][w2] = H[w2][u] = t2

    # Связи внешнего кольца C_12 и туннельный возврат через дверь D_20 (t3 = 3/65, phi = pi/4)
    t3 = 3.0 / 65.0
    phase_d20 = cmath.exp(1j * math.pi / 4.0)
    H_c = [[complex(H[r][c], 0.0) for c in range(N)] for r in range(N)]

    for idx in range(12):
        u = 7 + idx
        v = 7 + ((idx + 1) % 12)
        H_c[u][v] += 0.5 * t2
        H_c[v][u] += 0.5 * t2
        # Туннельный возврат на керн через дверь D_20
        H_c[0][u] += t3 * phase_d20
        H_c[u][0] += t3 * phase_d20.conjugate()

    # Вычисляем U = exp(-i * H_c * dt) (dt = 0.25 в тактовых единицах)
    dt = 0.25
    A = [[-1j * dt * H_c[r][c] for c in range(N)] for r in range(N)]

    U = [[complex(1.0 if r == c else 0.0, 0.0) for c in range(N)] for r in range(N)]
    term = [[complex(1.0 if r == c else 0.0, 0.0) for c in range(N)] for r in range(N)]

    for k in range(1, 28):
        # term = term * A / k
        nxt = [[0j] * N for _ in range(N)]
        for r in range(N):
            for m in range(N):
                tm = term[r][m]
                if tm != 0j:
                    for c in range(N):
                        nxt[r][c] += tm * A[m][c]
        inv_k = 1.0 / k
        for r in range(N):
            for c in range(N):
                term[r][c] = nxt[r][c] * inv_k
                U[r][c] += term[r][c]

    # Проверка унитарности ||U^dagger * U - I||_max
    max_err = 0.0
    for r in range(N):
        for c in range(N):
            val = sum(U[m][r].conjugate() * U[m][c] for m in range(N))
            target = 1.0 if r == c else 0.0
            err = abs(val - target)
            if err > max_err:
                max_err = err

    return U, max_err


# ---------------------------------------------------------------------------
# 2. Свободная 12-связная топология <110> и Z_3-триальность (без куба)
# ---------------------------------------------------------------------------

def build_110_basis():
    dirs = []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i in range(3):
        for j in range(i + 1, 3):
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    v = [0, 0, 0]
                    v[i] = s1
                    v[j] = s2
                    unit = (v[0] * inv_sqrt2, v[1] * inv_sqrt2, v[2] * inv_sqrt2)
                    dirs.append((tuple(v), unit))
    return dirs


def z3_color(v):
    nz = tuple(idx for idx, val in enumerate(v) if val != 0)
    if nz == (0, 1):
        return 0
    if nz == (0, 2):
        return 1
    return 2


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u, v):
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def norm(u):
    return math.sqrt(dot(u, u))


# ---------------------------------------------------------------------------
# 3. Прогон простых циклов L = 3..7 через ψ-аккумулятор двери D_20
# ---------------------------------------------------------------------------

def analyze_cycles_u19_d20(max_L=7):
    basis = build_110_basis()
    int_vecs = [b[0] for b in basis]
    unit_map = {b[0]: b[1] for b in basis}
    color_map = {b[0]: z3_color(b[0]) for b in basis}

    # Фиксируем первый шаг по симметрии 12 равноправных связей <110>
    start_vec = int_vecs[0]
    lam = 1.0 / (3.0 * (2 ** 20))
    kappa = -lam / 1521.0

    summary = {}

    for L in range(3, max_L + 1):
        total_canon = 0
        no_straight_canon = 0
        z3_canon = 0
        fermions_canon = 0
        bosons_canon = 0

        def evaluate_path(path):
            nonlocal total_canon, no_straight_canon, z3_canon, fermions_canon, bosons_canon
            total_canon += 1

            dirs = [unit_map[v] for v in path]
            normals = []
            turn_angles = []

            for k in range(L):
                e_prev = dirs[(k - 1) % L]
                e_curr = dirs[k]
                c_th = max(-1.0, min(1.0, dot(e_prev, e_curr)))
                # Запрет прямых (0°) и возвратных (180°) стыков (D.13)
                if abs(c_th - 1.0) < 1e-9 or abs(c_th + 1.0) < 1e-9:
                    return
                turn_angles.append(math.acos(c_th))
                cr = cross(e_prev, e_curr)
                cn = norm(cr)
                normals.append((cr[0] / cn, cr[1] / cn, cr[2] / cn))

            no_straight_canon += 1

            # Проверка бесцветности Z_3 (С39, С62)
            if sum(color_map[v] for v in path) % 3 != 0:
                return
            z3_canon += 1

            # Динамика ψ-аккумулятора двери D_20 (С130):
            # На каждом шаге накапливается угол поворота стыка + модулированная диэдральная торсия
            # (с проекционным фактором спинора 1/2 и Z_3-фазой оболочки).
            phi_acc = 0.0
            bit_parity = 0

            for k in range(L):
                n_prev = normals[(k - 1) % L]
                n_curr = normals[k]
                e_axis = dirs[(k - 1) % L]
                cos_tau = max(-1.0, min(1.0, dot(n_prev, n_curr)))
                sin_tau = dot(e_axis, cross(n_prev, n_curr))
                tau_k = math.atan2(sin_tau, cos_tau)

                # Фазовый шаг в резонаторе U(19): излом стыка + диэдральный поворот + Z_3-фаза
                c_step = color_map[path[k]]
                step_phi = turn_angles[k] + abs(tau_k) + (2.0 * math.pi / 3.0) * c_step

                phi_in = phi_acc + step_phi
                b_k = int(math.floor((phi_in + 1e-11) / math.pi)) % 2
                bit_parity ^= b_k
                delta_ost = (phi_in + 1e-11) % math.pi
                phi_acc = delta_ost * (1.0 + kappa)

            # Резонанс замыкания ψ-аккумулятора на выходе из цикла (остаток <= допустимого порога обратной связи)
            if phi_acc < 1e-3 or abs(phi_acc - math.pi) < 1e-3:
                if bit_parity == 1:
                    fermions_canon += 1
                else:
                    bosons_canon += 1

        def dfs(pos, visited, path):
            step = len(path)
            rem = L - step
            if max(abs(pos[0]), abs(pos[1]), abs(pos[2])) > rem:
                return
            if rem == 0:
                if pos == (0, 0, 0):
                    evaluate_path(path)
                return
            for v in int_vecs:
                nxt = (pos[0] + v[0], pos[1] + v[1], pos[2] + v[2])
                if rem == 1:
                    if nxt == (0, 0, 0):
                        dfs(nxt, visited, path + [v])
                else:
                    if nxt not in visited:
                        visited.add(nxt)
                        dfs(nxt, visited, path + [v])
                        visited.remove(nxt)

        dfs(start_vec, {(0, 0, 0), start_vec}, [start_vec])

        summary[L] = {
            "total": total_canon * 12,
            "no_straight": no_straight_canon * 12,
            "z3": z3_canon * 12,
            "fermions": fermions_canon * 12,
            "bosons": bosons_canon * 12,
        }

    return summary


def main():
    print("=" * 94)
    print("ЭКЗАМЕН №129 (С167): ЗАКРЫТИЕ ПУНКТА 8 — ψ-АККУМУЛЯТОР ДВЕРИ D_20 В ОПЕРАТОРЕ U(19)")
    print("=" * 94)

    _, unitarity_err = build_u19_operator()
    print(f"[U(19) Унитарность] Максимальная невязка ||U^dagger U - I||_max = {unitarity_err:.3e}")
    print("-" * 94)

    header = (f"{'Длина L':<8} | {'Простые <110>':<14} | {'Без 0°/180°':<12} | "
              f"{'Z3-нейтр.':<10} | {'Фермионы (U=-I)':<16} | {'Бозоны (U=+I)':<14}")
    print(header)
    print("-" * len(header))

    res = analyze_cycles_u19_d20(max_L=7)
    for L in range(3, 8):
        r = res[L]
        print(f"L = {L:<4} | {r['total']:<14} | {r['no_straight']:<12} | "
              f"{r['z3']:<10} | {r['fermions']:<16} | {r['bosons']:<14}")

    print("-" * 94)
    total_fermions = res[3]["fermions"] + res[4]["fermions"] + res[6]["fermions"]
    print(f"[Итог отбора] Сумма направленных фермионных мод (L = 3, 4, 6): {total_fermions} (= 6 * 20)")
    print(f"[Итог отбора] Нечётная длина L = 5: {res[5]['fermions']} фермионов, {res[5]['bosons']} бозонов (ПОЛНЫЙ ЗАПРЕТ)")
    print(f"[Итог отбора] Длина L = 7: {res[7]['fermions']} фермионов, {res[7]['bosons']} бозонов (= 12^2)")
    print("-" * 94)

    checks = [
        ("U(19) operator unitarity (< 1e-13)", unitarity_err < 1e-13),
        ("Exact cube-free <110> simple cycle counts (48, 264, 1680, 11640, 86352)",
         res[3]["total"] == 48 and res[4]["total"] == 264 and res[5]["total"] == 1680 and
         res[6]["total"] == 11640 and res[7]["total"] == 86352),
        ("Strict prohibition at L = 5 (0 fermions, 0 bosons)",
         res[5]["fermions"] == 0 and res[5]["bosons"] == 0),
        ("Three fermion generations localized on L in {3, 4, 6} (48 + 24 + 48 = 120)",
         res[3]["fermions"] == 48 and res[4]["fermions"] == 24 and res[6]["fermions"] == 48 and total_fermions == 120),
        ("L = 7 contains 0 fermions and 144 bosons",
         res[7]["fermions"] == 0 and res[7]["bosons"] == 144),
    ]

    passed = sum(1 for _, ok in checks if ok)
    for title_chk, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title_chk}")

    print("=" * 94)
    print(f"РЕЗУЛЬТАТ ЭКЗАМЕНА №129 (С167 / ЗАКРЫТИЕ ПУНКТА 8): {passed}/{len(checks)} PASS")
    print("=" * 94)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
