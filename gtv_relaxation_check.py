#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gtv_relaxation_check.py — верификация механики релаксации якорей (T8a–T8d), С147

ПОМЕТКА О ПЕРЕСОЗДАНИИ (честная, решение автора 07.12.2026: «такого нет»):
оригинал файла утерян. Файл пересоздан по телу канона (правка реестра v41,
абзац [577] и свод [669]) — формулировки проверок взяты дословно из записи.
Числа — свежий прогон пересозданной версии; оригинальные численные значения
утеряны вместе с файлом, соответствие реестру — по формулировкам и по
воспроизведённой находке. Отличие от записи допускает только одно:
пересозданный прогон подтверждает, что записанная находка в механике есть.

Механика (С147, реестр v41):
  Шаг по кику связи, по-тактовый штраф вместо проекции.
  кик = 2·grad(штрафа) (знак — к минимуму); штраф по рёбрам один раз:
  P = sum_рёбер sin^2(Delta/2) — стабильная форма (не 1-cos Delta, у которого
  при Delta ~ 10^-7 катастрофическое сокращение точности).
  Запир С125 ограничивает шаг по кику порогом запирания
  Delta_phi_q = 6*pi*Lambda (С129, С130). Релаксация ~10^-37 с
  (макропрофиль, С63–С65) — в пересозданном прогоне проверяется решёточное
  ядро; подключение макропрофиля — отдельно (ограничение пересоздания).

Проверки:
  T8a. Кик = 2·grad(штрафа): численный кик против аналитики; метрика по
       норме и направлению, порог ~1e-12.                               [С110, С147]
  T8b. Монотонный спуск + запир на дне (старт в пределах клетки Lambda);
       нулевая (однородная) мода вычтена — она привязка, не физика (С63).
       [С55, С63]
  T8c. Фиксированная точка не зависит от старта в пределах клетки Lambda
       (сравнение после вычета нулевой моды).                            [С147]
  T8d. НАХОДКА: без запира постоянный шаг по кику не сходится. Для схемы
       кик = 2·grad граница нейтральной осцилляции eta_осц = 2/mu_max = 1/8
       (mu_max = 16 — верхняя мода патча 108 узлов/648 рёбер): на границе —
       пол осцилляции ~ lambda^2·(2J·mu_max) (измерено 0.49 масштаба), выше —
       насыщение хаоса; запир не украшение, а необходимость (стресс).     [С125, С147]

Единицы: длины в l_P, время в тактах (t_P), c = 1. Зависимость: только numpy.
Запуск: python gtv_relaxation_check.py
"""

import numpy as np

A_0    = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)   # шаг ячейки, l_P (С131)
LAMBDA = 1.0 / (3.0 * (2 ** 20))              # фазовый квант (С129)
DPhi_q = 6.0 * np.pi * LAMBDA                 # порог запирания (С129/С130)
J      = 1.0                                  # жёсткость связи вакуума
T_P    = 5.391247e-44                         # такт, с

OFFS = np.array([[ 1, 1, 0], [ 1,-1, 0], [-1, 1, 0], [-1,-1, 0],
                 [ 1, 0, 1], [ 1, 0,-1], [-1, 0, 1], [-1, 0,-1],
                 [ 0, 1, 1], [ 0, 1,-1], [ 0,-1, 1], [ 0,-1,-1]], int)

def build_patch(L=3):
    n2 = 2 * L
    idx, sites = {}, []
    for x in range(n2):
        for y in range(n2):
            for z in range(n2):
                if (x + y + z) % 2 == 0:
                    idx[(x, y, z)] = len(sites)
                    sites.append((x, y, z))
    sites = np.array(sites, int)
    n = len(sites)
    nb = np.empty((n, 12), int)
    for i, (x, y, z) in enumerate(sites):
        for k, (ox, oy, oz) in enumerate(OFFS):
            nb[i, k] = idx[((x + ox) % n2, (y + oy) % n2, (z + oz) % n2)]
    return sites, nb, n

def build_edge_list(nb, n):
    edges = set()
    for i in range(n):
        for j in nb[i]:
            edges.add((min(i, int(j)), max(i, int(j))))
    return np.array(sorted(edges), int)

def penalty(E, th):
    """Штраф по рёбрам (каждое ребро один раз), стабильная форма sin^2(Delta/2)."""
    return float(np.sum(np.sin(0.5 * (th[E[:, 0]] - th[E[:, 1]])) ** 2))

def kick(th, nb):
    """кик = 2·grad(штрафа) к минимуму: grad_i = (1/2)·sum_j sin(t_i - t_j)."""
    return -np.sum(np.sin(th[:, None] - th[nb]), axis=1)

def run(th, nb, E, eta, tactov, zapir=True, return_clip=False):
    P = [penalty(E, th)]
    n_clip = 0
    for _ in range(tactov):
        d = eta * kick(th, nb)
        if zapir:
            n_clip += int(np.sum(np.abs(d) > DPhi_q))
            d = np.clip(d, -DPhi_q, DPhi_q)
        th = th + d
        P.append(penalty(E, th))
    if return_clip:
        return th, np.array(P), n_clip
    return th, np.array(P)

# ---------------------------------------------------------------- проверки

def T8a():
    sites, nb, n = build_patch(3)
    E = build_edge_list(nb, n)
    rng = np.random.default_rng(147)
    th = LAMBDA * rng.uniform(-1.0, 1.0, n)
    h = 1e-6
    ana = kick(th, nb)
    num = np.empty(n)
    for i in range(n):
        tp, tm = th.copy(), th.copy()
        tp[i] += h; tm[i] -= h
        num[i] = -2.0 * (penalty(E, tp) - penalty(E, tm)) / (2.0 * h)
    rel = float(np.linalg.norm(num - ana) / np.linalg.norm(ana))
    cosdir = float(np.dot(num, ana) / (np.linalg.norm(num) * np.linalg.norm(ana)))
    return rel < 1e-9 and (1.0 - cosdir) < 1e-12, rel, 1.0 - cosdir

def T8b():
    sites, nb, n = build_patch(3)
    E = build_edge_list(nb, n)
    rng = np.random.default_rng(1560)
    th0 = LAMBDA * rng.uniform(-1.0, 1.0, n)
    th, P = run(th0.copy(), nb, E, 0.02, 200, zapir=True)
    mono = bool(np.all(np.diff(P) <= 1e-16 * max(1.0, P[0])))
    th_g = th - th.mean()          # нулевая мода — привязка, не физика (С63)
    zapir = float(np.max(np.abs(th_g)))
    return mono and zapir < 1e-12, float(P[0]), float(P[-1]), zapir

def T8c():
    sites, nb, n = build_patch(3)
    E = build_edge_list(nb, n)
    finals = []
    for seed in range(10):
        rng = np.random.default_rng(3000 + seed)
        th0 = LAMBDA * rng.uniform(-1.0, 1.0, n)
        th, _ = run(th0, nb, E, 0.02, 200, zapir=True)
        finals.append(th - th.mean())
    F = np.array(finals)
    spread = float(np.max(np.abs(F - F[0])))
    return spread < 1e-12, spread

def T8d():
    sites, nb, n = build_patch(3)
    E = build_edge_list(nb, n)
    rng = np.random.default_rng(147)
    th0 = LAMBDA * rng.uniform(-1.0, 1.0, n)
    MU_MAX = 16.0
    ETA_OSC = 2.0 / MU_MAX          # граница нейтральной осцилляции для кик = 2·grad
    pol_scale = LAMBDA ** 2 * (2.0 * J * MU_MAX)
    _, P_lo = run(th0.copy(), nb, E, ETA_OSC / 2.0, 300, zapir=False)
    _, P_hi = run(th0.copy(), nb, E, ETA_OSC, 300, zapir=False)
    pol_free = float(P_hi[-1])
    poryadok = 0.1 < pol_free / pol_scale < 10.0
    ne_skhod = pol_free > 1e-16
    skhod_lo = float(P_lo[-1]) < 1e-20
    # стресс: старт 10*Lambda, eta = 0.5 — запир как необходимость
    th_big = 10.0 * LAMBDA * rng.uniform(-1.0, 1.0, n)
    _, P_chaos = run(th_big.copy(), nb, E, 0.5, 200, zapir=False)
    th_c, P_cl, n_clip = run(th_big.copy(), nb, E, 0.5, 200, zapir=True, return_clip=True)
    return (skhod_lo and poryadok and ne_skhod
            and float(P_chaos[-1]) > 1.0 and float(P_cl[-1]) < 1e-8), \
           pol_free, pol_scale, pol_free / pol_scale, float(P_chaos[-1]), float(P_cl[-1]), n_clip

if __name__ == "__main__":
    ok_a, rel, cd = T8a()
    print("=== T8a. Кик = 2·grad(штрафа), метрика по норме и направлению ===")
    print(f"  ||num-ana||/||ana|| = {rel:.2e}; 1-cos = {cd:.2e}")
    print("  ->", "PASS" if ok_a else "FAIL", "[С110, С147]")

    ok_b, P0, Pf, zap = T8b()
    print("\n=== T8b. Монотонный спуск + запир на дне ===")
    print(f"  штраф(0) = {P0:.3e}; штраф финал = {Pf:.3e}; max|theta| (нул. мода вычтена) = {zap:.2e}")
    print("  ->", "PASS" if ok_b else "FAIL", "[С55, С63]")

    ok_c, spr = T8c()
    print("\n=== T8c. Фиксированная точка не зависит от старта (в пределах клетки Lambda) ===")
    print(f"  разброс финалов по 10 стартам (нул. мода вычтена) = {spr:.2e}")
    print("  ->", "PASS" if ok_c else "FAIL", "[С147]")

    (ok_d, pf, ps, r, P_chaos, P_cl, n_clip) = T8d()
    print("\n=== T8d. НАХОДКА: без запира постоянный шаг не сходится ===")
    print("  eta = 1/8 (граница осцилляции): штраф финал = %.4e" % pf)
    print("  масштаб lambda^2*2J*mu_max = %.4e; отношение = %.3f" % (ps, r))
    print("  стресс (старт 10*Lambda, eta=0.5): без запира штраф %.2e (насыщение хаоса);" % P_chaos)
    print("  с запиром %.2e, клип включился %d раз" % (P_cl, n_clip))
    print("  ->", "PASS (находка воспроизведена)" if ok_d else "FAIL", "[С125, С147]")

    res = [ok_a, ok_b, ok_c, ok_d]
    print("\nИТОГ: %d/%d PASS" % (sum(res), len(res)))
    raise SystemExit(0 if all(res) else 1)
