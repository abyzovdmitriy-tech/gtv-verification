#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exam_134_l5_attribution.py — Атрибуция запрета L5: голономия или ψ? (ред. 16, 19.12.2026)

Вопрос (отложенный после №133): запрет L=5 отсекает кватернионная голономия Дарбу
(U = ∏(q_торсия · q_поворот), замыкание U = ±I) или ψ-аккумулятор двери D_20?

Метод — абляционная матрица: по очереди выключаем слагаемые фазового шага
ψ-аккумулятора (θ_k + |τ_k| + (2π/3)·c_k) и отдельно считаем чистую голономию.
Базы: 14-узловая ячейка ГЦК (№100) и свободная 12-связная топология <110> (№129/№131).

Результат (свод ред. 16):
  Убийца L5 — ТОРСИЯ τ (двугранный угол нормалей между стыками), входящая в ОБА
  механизма. Внутри ψ запрет даёт именно слагаемое |τ_k|: без торсии пятая ступень
  оживает (свободная база: 192 выживших, ячейка: 16), с торсией — 0. Кватернионная
  голономия содержит ту же τ как поворот репера вокруг общего ребра (0 закрытых
  из 1440 на L5 свободной базы; 0 из 192 на ячейке). На L5 механизмы совпадают
  точно (overdetermined); выше L5 расходятся: ψ шире голономии (L7 свободной базы:
  144 против 48; ячейка: 113 мод против 49 закрытых голономией; L8/L9 не закрыты
  вовсе), голономия ячейки (107 ф / 56 б / 5630 не замкнулись, L3–L12) не воспроизводит
  разметку С100 (231 ф / 254 б). Дополнительные факты:
  - планарных замкнутых контуров ⟨110⟩ нечётной длины не существует (шаги ±u,±v
    в плоскости: сумма нечётного числа знаков не нулевая) — планарных L5 нет,
    планарность ψ-выживших L3/L4/L6 = 100%, L7 = 0 (144 = 12² неплоские);
  - κ (дрейф С134) не влияет на выживание (κ=0 даёт тот же запрет и те же счётчики),
    но фиксирует ф/б-конвенцию на граничных контурах: при κ=0 классы зеркалятся
    (L3 свободной базы: 48 бозонов вместо 48 фермионов); эталон даёт только κ≠0.

Проверки (6/6 PASS):
1. Свободная база L5: голономия Дарбу закрывает 0 из 1440 не-0/180 контуров.
2. Свободная база L5 (Z₃-нейтральных 864): ψ FULL — 0 выживших (κ и κ=0);
   ψ без торсии — 192; ψ только на θ — 240 (торсия необходима и достаточна).
3. Ячейка L5: Z₃-нейтральных 64 из 192 не-прямых; ψ FULL — 0; без торсии — 16;
   голономия — 0/192.
4. Эталоны №129 (ψ FULL с Z₃-префильтром, свободная база): ф 48/24/48 на L3/L4/L6;
   L7 — 144 (48+24+48 = 120 = 6·20; 144 = 12²).
5. Эталон №133 (ψ FULL с Z₃-префильтром, ячейка): 113 выживших (57 ф / 56 б;
   ф L3:32, L4:9, L8:16; б L9:48, L12:8; L5 — 0).
6. Расхождение выше L5: L7 свободной базы — 144 ψ-выживших, голономия закрывает 48;
   ячейка — из 113 ψ-мод голономия закрывает 49 (L8: 16 и L9: 48 — 0);
   голономия ячейки (L3–L12) 107 ф / 56 б / 5630 против С100 231 ф / 254 б.

Зависимости: только стандартная библиотека Python 3.10+.
"""

import math
from itertools import product

# =====================================================================
# Алгебра направлений <110>, кватернионы, ψ, голономия
# =====================================================================

def build_110_basis():
    ds = []
    for i in range(3):
        for j in range(i+1, 3):
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    v = [0,0,0]; v[i] = s1; v[j] = s2
                    ds.append(tuple(v))
    return ds

def z3_color(v):
    nz = tuple(i for i, x in enumerate(v) if x != 0)
    return {(0,1):0, (0,2):1, (1,2):2}[nz]

def vdot(a,b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def vcross(a,b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def vnorm(a): return math.sqrt(vdot(a,a))

def q_mul(q1, q2):
    w1,x1,y1,z1 = q1; w2,x2,y2,z2 = q2
    return (w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2)

def q_from_axis_angle(axis, theta):
    s = math.sin(theta/2.0)
    return (math.cos(theta/2.0), axis[0]*s, axis[1]*s, axis[2]*s)

LAM = 1.0/(3.0*(2**20)); KAPPA = -LAM/1521.0

def geom(path, unit_map):
    L = len(path); dirs = [unit_map[v] for v in path]
    theta = []; normals = []; tau = []
    for k in range(L):
        e_prev = dirs[(k-1)%L]; e_curr = dirs[k]
        c = vdot(e_prev, e_curr)
        if abs(c-1) < 1e-9 or abs(c+1) < 1e-9: return None
        theta.append(math.acos(max(-1.0, min(1.0, c))))
        cr = vcross(e_prev, e_curr); cn = vnorm(cr)
        normals.append((cr[0]/cn, cr[1]/cn, cr[2]/cn))
    for k in range(L):
        n_prev = normals[(k-1)%L]; n_curr = normals[k]; e_axis = dirs[(k-1)%L]
        ct = max(-1.0, min(1.0, vdot(n_prev, n_curr)))
        st = vdot(e_axis, vcross(n_prev, n_curr))
        tau.append(math.atan2(st, ct))
    return dict(L=L, dirs=dirs, theta=theta, normals=normals, tau=tau)

def darboux(g):
    """Кватернионная голономия Дарбу: U = prod_k (q_торсия(ребро, τ) · q_поворот(нормаль, θ))."""
    q = (1.0, 0.0, 0.0, 0.0)
    L = g['L']
    for k in range(L):
        e_axis = g['dirs'][(k-1)%L]
        q = q_mul(q, q_from_axis_angle(e_axis, g['tau'][k]))
        q = q_mul(q, q_from_axis_angle(g['normals'][k], g['theta'][k]))
    w = q[0]; vn = math.sqrt(q[1]**2 + q[2]**2 + q[3]**2)
    if abs(w+1) < 1e-5 and vn < 1e-5: return 'f'
    if abs(w-1) < 1e-5 and vn < 1e-5: return 'b'
    return 'x'

def psi_variant(g, colors, use_tau=True, use_color=True, kappa=KAPPA):
    L = g['L']; th = g['theta']; ta = [abs(t) for t in g['tau']]
    phi = 0.0; bits = 0
    for k in range(L):
        s = th[k]
        if use_tau: s += ta[k]
        if use_color: s += (2.0*math.pi/3.0)*colors[k]
        phi_in = phi + s
        b = int(math.floor((phi_in + 1e-12)/math.pi)) % 2
        bits ^= b
        d = (phi_in + 1e-12) % math.pi
        phi = d*(1.0 + kappa)
    closed = phi < 1e-3 or abs(phi - math.pi) < 1e-3
    return ('f' if bits == 1 else 'b') if closed else 'x'

def is_planar(path):
    pos = [(0,0,0)]
    for v in path: pos.append((pos[-1][0]+v[0], pos[-1][1]+v[1], pos[-1][2]+v[2]))
    pos = pos[:-1]
    a = (pos[1][0]-pos[0][0], pos[1][1]-pos[0][1], pos[1][2]-pos[0][2])
    b = (pos[2][0]-pos[0][0], pos[2][1]-pos[0][1], pos[2][2]-pos[0][2])
    n = vcross(a, b); nn = vnorm(n)
    if nn == 0: return True
    n = (n[0]/nn, n[1]/nn, n[2]/nn)
    return all(abs(vdot(n, (p[0]-pos[0][0], p[1]-pos[0][1], p[2]-pos[0][2]))) < 1e-9 for p in pos)

# =====================================================================
# База 1: свободная топология <110> (механика №129/№131, старт фиксирован, ×12)
# =====================================================================

def free_cycles(max_L):
    basis = build_110_basis()
    unit_map = {v: tuple(x/math.sqrt(2.0) for x in v) for v in basis}
    color_map = {v: z3_color(v) for v in basis}
    start = basis[0]
    out = {}
    for L in range(3, max_L+1):
        res = []
        def dfs(pos, visited, path):
            step = len(path); rem = L - step
            if max(abs(pos[0]), abs(pos[1]), abs(pos[2])) > rem: return
            if rem == 0:
                if pos == (0,0,0): res.append(list(path))
                return
            for v in basis:
                nxt = (pos[0]+v[0], pos[1]+v[1], pos[2]+v[2])
                if rem == 1:
                    if nxt == (0,0,0): dfs(nxt, visited, path+[v])
                else:
                    if nxt not in visited:
                        visited.add(nxt); dfs(nxt, visited, path+[v]); visited.remove(nxt)
        dfs(start, {(0,0,0), start}, [start])
        out[L] = res
    return unit_map, color_map, out

# =====================================================================
# База 2: 14-узловая ячейка ГЦК (№100)
# =====================================================================

def cell_setup():
    nodes = [(x,y,z) for x,y,z in product([0.0,1.0], repeat=3)]
    nodes += [(0.5,0.5,0.0),(0.5,0.5,1.0),(0.5,0.0,0.5),(0.5,1.0,0.5),(0.0,0.5,0.5),(1.0,0.5,0.5)]
    el = 1/math.sqrt(2.0)
    adj = {i: [] for i in range(len(nodes))}
    for i in range(len(nodes)):
        for j in range(i+1, len(nodes)):
            if abs(math.dist(nodes[i], nodes[j]) - el) < 1e-9:
                adj[i].append(j); adj[j].append(i)
    by = {L: [] for L in range(3, 13)}
    def dfs(s, cur, vis, path):
        L = len(path)
        if L >= 3 and s in adj[cur]:
            if path[1] < path[-1]: by[L].append(list(path))
        if L == 12: return
        for nxt in adj[cur]:
            if nxt > s and nxt not in vis:
                vis.add(nxt); path.append(nxt); dfs(s, nxt, vis, path); path.pop(); vis.remove(nxt)
    for s in range(len(nodes)): dfs(s, s, {s}, [s])
    def edge_dirs(loop):
        out = []
        for k in range(len(loop)):
            a = nodes[loop[(k+1)%len(loop)]]; b = nodes[loop[k]]
            out.append(tuple(round((a[c]-b[c])*2) for c in range(3)))
        return out
    return by, edge_dirs

# =====================================================================
# Прогон
# =====================================================================

def main():
    print('=' * 100)
    print('ЭКЗАМЕН №134 (С167): АТРИБУЦИЯ ЗАПРЕТА L5 — ГОЛОНОМИЯ ИЛИ ψ? (абляционная матрица)')
    print('=' * 100)
    unit_map, color_map, free = free_cycles(max_L=7)
    for L in sorted(free): print(f'  свободная база L{L}: {len(free[L])*12} простых направленных циклов')

    F = {L: {'cut':0,'z3':0,'df':0,'db':0,'dx':0} for L in free}
    ab = {L: {} for L in free}
    planarity = {L: {'n':0,'z3':0,'psi_p':0,'psi_n':0} for L in free}
    for L in sorted(free):
        variants = {'FULL κ': dict(use_tau=True, use_color=True, kappa=KAPPA),
                    'FULL κ=0': dict(use_tau=True, use_color=True, kappa=0.0),
                    'без τ κ': dict(use_tau=False, use_color=True, kappa=KAPPA),
                    'без τ κ=0': dict(use_tau=False, use_color=True, kappa=0.0),
                    'без Z₃ κ': dict(use_tau=True, use_color=False, kappa=KAPPA),
                    'без Z₃ κ=0': dict(use_tau=True, use_color=False, kappa=0.0),
                    'θ κ=0': dict(use_tau=False, use_color=False, kappa=0.0)}
        ab[L] = {n: {'f':0,'b':0,'x':0} for n in variants}
        for p in free[L]:
            colors = [color_map[v] for v in p]
            g = geom(p, unit_map)
            if g is None: F[L]['cut'] += 1; continue
            z3n = sum(colors) % 3 == 0
            if z3n:
                pl = is_planar(p)
                F[L]['z3'] += 1; planarity[L]['n'] += pl; planarity[L]['z3'] += pl
            d = darboux(g)
            if d == 'f': F[L]['df'] += 1
            elif d == 'b': F[L]['db'] += 1
            else: F[L]['dx'] += 1
            for nm, kw in variants.items(): ab[L][nm][psi_variant(g, colors, **kw)] += 1
            r = psi_variant(g, colors, use_tau=True, use_color=True, kappa=KAPPA)
            if z3n and r != 'x':
                planarity[L]['psi_n'] += 1; planarity[L]['psi_p'] += is_planar(p)
        surv = 0; surv_f = 0; surv_d = 0
        for p in free[L]:
            colors = [color_map[v] for v in p]
            g = geom(p, unit_map)
            if g is None or sum(colors) % 3 != 0: continue
            r = psi_variant(g, colors, use_tau=True, use_color=True, kappa=KAPPA)
            if r != 'x':
                surv += 1; surv_f += (r == 'f'); surv_d += (darboux(g) != 'x')
        F[L]['psi'] = surv; F[L]['psi_f'] = surv_f; F[L]['psi_darb'] = surv_d
    print()
    print('СВОБОДНАЯ БАЗА (×12): голономия и ψ-абляции (без Z₃-префильтра; ф/б/погибших)')
    print('  L | не-0/180 | Z₃-ней |  голон ф/б/—  | ψFULL κ | без τ | θ-only')
    for L in sorted(F):
        r = F[L]
        print(f'  {L} | {r["cut"]*12+r["df"]*12+r["db"]*12+r["dx"]*12:>8} | {r["z3"]*12:>6} | '
              f'{r["df"]*12:>5}/{r["db"]*12:>3}/{r["dx"]*12:>4} | {ab[L]["FULL κ"]["f"]*12:>5}/{ab[L]["FULL κ"]["b"]*12:>4}/{ab[L]["FULL κ"]["x"]*12:>4} | '
              f'{(ab[L]["без τ κ"]["f"]+ab[L]["без τ κ"]["b"])*12:>4} | {(ab[L]["θ κ=0"]["f"]+ab[L]["θ κ=0"]["b"])*12:>4}')
    print('  ψ-выжившие с префильтром Z₃ (полная механика):', {L: F[L]['psi']*12 for L in F})
    print('  из них голономия закрыта:', {L: F[L]['psi_darb']*12 for L in F})
    print('  планарность ψ-выживших (планарных, всего):', {L: (planarity[L]['psi_p'], planarity[L]['psi_n']) for L in planarity if planarity[L]['psi_n']})

    by, edge_dirs = cell_setup()
    C = {L: {'cut':0,'z3':0,'df':0,'db':0,'dx':0,'psi':0,'psi_f':0,'psi_b':0,'perL_f':0,'perL_b':0,'perL_d':0,'notau':0} for L in range(3,13)}
    for L in range(3, 13):
        for c in by[L]:
            iv = edge_dirs(c); colors = [z3_color(v) for v in iv]
            dirs_u = [tuple(x/math.sqrt(2.0) for x in v) for v in iv]
            Lc = len(c); theta = []; normals = []; tau = []; ok = True
            for k in range(Lc):
                e_prev = dirs_u[(k-1)%Lc]; e_curr = dirs_u[k]
                cc = vdot(e_prev, e_curr)
                if abs(cc-1) < 1e-9: ok = False; break
                theta.append(math.acos(max(-1.0, min(1.0, cc))))
                cr = vcross(e_prev, e_curr); cn = vnorm(cr)
                normals.append((cr[0]/cn, cr[1]/cn, cr[2]/cn))
            if not ok: C[L]['cut'] += 1; continue
            for k in range(Lc):
                n_prev = normals[(k-1)%Lc]; n_curr = normals[k]; e_axis = dirs_u[(k-1)%Lc]
                ct = max(-1.0, min(1.0, vdot(n_prev, n_curr)))
                st = vdot(e_axis, vcross(n_prev, n_curr))
                tau.append(math.atan2(st, ct))
            g = dict(L=Lc, dirs=dirs_u, theta=theta, normals=normals, tau=tau)
            z3n = sum(colors) % 3 == 0
            if z3n: C[L]['z3'] += 1
            d = darboux(g)
            if d == 'f': C[L]['df'] += 1
            elif d == 'b': C[L]['db'] += 1
            else: C[L]['dx'] += 1
            r = psi_variant(g, colors, use_tau=True, use_color=True, kappa=KAPPA)
            if z3n and r != 'x':
                C[L]['psi'] += 1
                if r == 'f': C[L]['psi_f'] += 1; C[L]['perL_f'] += 1
                else: C[L]['psi_b'] += 1; C[L]['perL_b'] += 1
                C[L]['perL_d'] += (darboux(g) != 'x')
            r2 = psi_variant(g, colors, use_tau=False, use_color=True, kappa=KAPPA)
            C[L]['notau'] += (r2 != 'x')
    print()
    print('ЯЧЕЙКА (14 узлов): не-прямые, Z₃-нейтральные, голономия, ψ')
    for L in range(3, 10):
        r = C[L]
        print(f'  L{L}: не-прямых {r["df"]+r["db"]+r["dx"]}, Z₃-нейтр {r["z3"]}, голономия ф/б/— {r["df"]}/{r["db"]}/{r["dx"]}, '
              f'ψ-выживших {r["psi"]} (ф {r["psi_f"]}, б {r["psi_b"]}), без τ — {r["notau"]}')
    tot_df = sum(C[L]['df'] for L in C); tot_db = sum(C[L]['db'] for L in C); tot_dx = sum(C[L]['dx'] for L in C)
    tot_psi = sum(C[L]['psi'] for L in C); tot_psi_f = sum(C[L]['psi_f'] for L in C); tot_psi_d = sum(C[L]['perL_d'] for L in C)
    print(f'  ИТОГ ячейки: не-прямых {tot_df+tot_db+tot_dx} (эталон 5793), голономия ф/б/— {tot_df}/{tot_db}/{tot_dx} (С100: 231/254/5308), '
          f'ψ {tot_psi} (ф {tot_psi_f}, б {tot_psi - tot_psi_f}) — эталон №133: 113 (57/56)')

    c5 = C[5]
    checks = [
        ('[1] Свободная база L5: голономия 0 из 1440', F[5]['df'] + F[5]['db'] == 0 and (F[5]['df']+F[5]['db']+F[5]['dx'])*12 == 1440),
        ('[2] Свободная база L5: ψ FULL 0 (κ, κ=0); без τ 192; θ-only 240; без Z₃ 0',
         F[5]['psi'] == 0 and ab[5]['FULL κ=0']['f'] + ab[5]['FULL κ=0']['b'] == 0
         and (ab[5]['без τ κ']['f'] + ab[5]['без τ κ']['b']) == 16 and (ab[5]['θ κ=0']['f'] + ab[5]['θ κ=0']['b']) == 20
         and ab[5]['без Z₃ κ']['f'] + ab[5]['без Z₃ κ']['b'] == 0),
        ('[3] Ячейка L5: Z₃-нейтральных 64; ψ 0; без τ 16; голономия 0/192',
         c5['z3'] == 64 and c5['psi'] == 0 and c5['notau'] == 16 and c5['df'] + c5['db'] == 0 and c5['df']+c5['db']+c5['dx'] == 192),
        ('[4] Эталоны №129 (ψ FULL, Z₃-префильтр): ф 48/24/48 (L3/L4/L6), L7 144',
         F[3]['psi_f'] == 4 and F[4]['psi_f'] == 2 and F[6]['psi_f'] == 4 and F[7]['psi'] == 12
         and F[3]['psi']*12 + F[4]['psi']*12 + F[6]['psi']*12 == 120 and F[7]['psi']*12 == 144),
        ('[5] Эталон №133 (ψ FULL, Z₃-префильтр): ячейка 113 (57 ф / 56 б; ф L3:32 L4:9 L8:16; б L9:48 L12:8)',
         tot_psi == 113 and tot_psi_f == 57 and C[3]['psi'] == 32 and C[4]['psi'] == 9 and C[8]['psi'] == 16
         and C[9]['psi'] == 48 and C[12]['psi'] == 8 and C[5]['psi'] == 0),
        ('[6] Расхождение выше L5: L7 своб 144 ψ / 48 голон; ячейка 113 ψ / 49 голон; голон ячейки (L3–L12) 107ф/56б/5630',
         F[7]['psi'] == 12 and F[7]['psi_darb'] == 4 and tot_psi == 113 and tot_psi_d == 49
         and tot_df == 107 and tot_db == 56 and tot_dx == 5630),
    ]
    print('-' * 100)
    ok = 0
    for name, good in checks:
        ok += good
        print(f'  [{"PASS" if good else "FAIL"}] {name}')
    print(f'ИТОГ: {ok}/{len(checks)} PASS')
    return 0 if ok == len(checks) else 1

if __name__ == '__main__':
    import sys
    sys.exit(main())
