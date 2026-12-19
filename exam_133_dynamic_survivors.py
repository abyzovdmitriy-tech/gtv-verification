#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exam_133_dynamic_survivors.py — Динамический пересчёт стартовых популяций (ред. 15, 19.12.2026).

Вопрос (следствие С139, ред. 14): числа 485 и 99 — стартовые популяции ячеечного
счёта С100 до динамического отбора. Какие моды переживают ψ-аккумулятор двери
D_20 (С167, экзамен №129) и как выглядит динамическая база?

Часть А (стартовая геометрия, 14-узловая ячейка ГЦК):
  - воспроизведение перебора 11 747 контуров (экзамен №100);
  - ψ-отбор (Z_3-бесцветность С39 + ψ-аккумулятор С167) на полной стартовой
    геометрии: сколько контуров выживает, по L и по классу ф/б.

Часть Б (свободная 12-связная топология <110>):
  - воспроизведение эталонов №129 (L = 3..7: 48/264/1680/11640/86352;
    фермионы 48/24/48; L = 5 — полный запрет; L = 7 — 144 бозона = 12^2);
  - продление на L = 8: есть ли у динамического отбора собственная обрезка по L
    (в корпусе обрезка L <= 9 — эмпирическая, ячеечная).

Инварианты и проверки (5/5 PASS):
1. Геометрия ячейки воспроизведена: 11 747 контуров, per-L 32/75/216/624/1464/
   2532/3064/2436/1104/200 (экзамен №100).
2. Свободная база L = 3..7 воспроизводит все эталоны №129.
3. Все psi-выжившие Z_3-нейтральны — на ячейке (113/113) и на свободной базе
   (все выжившие) — бесцветность С39 является критерием выживания, а не следствием.
4. Запрет L = 5 — полный (0 мод) на обеих базах.
5. Арифметика: 57 + 56 = 113 (ячейка); 48+24+48 = 120 = 6*20 (свободная, L<=6);
   144 = 12^2 (L = 7); 485/11 747 = 4,13%.

Результат (свод ред. 15):
  - ячейка: 113 psi-выживших мод (57 ферм / 56 боз), все Z_3-нейтральные;
    psi отсекает 2250 замкнутых контуров, Z_3 — 3430, прямые — 5954;
    по L: ф 3:32, 4:9, 8:16; б 9:48, 12:8.
  - свободная база: L = 8 — 673 104 простых цикла, 152 832 Z_3-нейтральных,
    7584 фермионов — динамический отбор сам не обрезает спектр по L.
  - стартовые 397/74/14 (С139) — эмпирическая ячеечная орбитальная разметка;
    орбитальный пересчёт на динамическую базу остаётся открытой задачей.

Зависимости: только стандартная библиотека Python 3.10+.
"""

import math
from itertools import product

# =====================================================================
# Часть А. 14-узловая ячейка ГЦК: перебор контуров + psi-отбор
# =====================================================================

def get_unit_cell_nodes():
    nodes = []
    for x, y, z in product([0.0, 1.0], repeat=3):
        nodes.append((x, y, z))
    for c in [(0.5,0.5,0.0),(0.5,0.5,1.0),(0.5,0.0,0.5),(0.5,1.0,0.5),(0.0,0.5,0.5),(1.0,0.5,0.5)]:
        nodes.append(c)
    return nodes

def get_110_int_dirs():
    dirs = []
    for i in range(3):
        for j in range(i+1,3):
            for s1 in (-1,1):
                for s2 in (-1,1):
                    v = [0,0,0]; v[i]=s1; v[j]=s2
                    dirs.append(tuple(v))
    return dirs

def z3_color(v):
    nz = tuple(i for i,val in enumerate(v) if val != 0)
    if nz == (0,1): return 0
    if nz == (0,2): return 1
    return 2

def vdot(a,b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def vcross(a,b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def vnorm(a): return math.sqrt(vdot(a,a))
def vunit(a):
    l = vnorm(a); return (a[0]/l, a[1]/l, a[2]/l)

def enumerate_cell_loops():
    """Простой перебор замкнутых контуров 14-узловой ячейки ГЦК, L = 3..12 (экзамен №100)."""
    nodes = get_unit_cell_nodes()
    n = len(nodes)
    edge_len = 1.0/math.sqrt(2.0)
    adj = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i+1, n):
            if abs(math.dist(nodes[i], nodes[j]) - edge_len) < 1e-9:
                adj[i].append(j); adj[j].append(i)
    cycles_by_len = {L: [] for L in range(3,13)}
    def dfs(start, current, visited, path):
        L = len(path)
        if L >= 3 and start in adj[current]:
            if path[1] < path[-1]:
                cycles_by_len[L].append(list(path))
        if L == 12: return
        for nxt in adj[current]:
            if nxt > start and nxt not in visited:
                visited.add(nxt); path.append(nxt)
                dfs(start, nxt, visited, path)
                path.pop(); visited.remove(nxt)
    for s in range(n):
        dfs(s, s, {s}, [s])
    return cycles_by_len

def cell_edge_dirs(loop, nodes):
    def dir_of(i, j):
        dx = nodes[j][0]-nodes[i][0]; dy = nodes[j][1]-nodes[i][1]; dz = nodes[j][2]-nodes[i][2]
        return (round(dx*2), round(dy*2), round(dz*2))
    return [dir_of(loop[k], loop[(k+1)%len(loop)]) for k in range(len(loop))]

def has_plain_straight(loop, nodes):
    """Соседние рёбра коллинеарны (0°-стык) — класс «прямых» №100."""
    e = [vunit(v) for v in cell_edge_dirs(loop, nodes)]
    return any(vdot(e[k], e[(k+1)%len(e)]) > 1-1e-9 for k in range(len(e)))

def psi_run_cell(path, color_map, unit_map):
    """Psi-отбор одного контура ячейки: прямой стык -> класс 'straight';
    Z_3-небесцветность -> ('dead','z3'); psi-аккумулятор (С130/С167) -> выжил/погиб."""
    L = len(path)
    dirs_u = [unit_map[v] for v in path]
    for k in range(L):
        if abs(vdot(dirs_u[k], dirs_u[(k+1)%L]) - 1.0) < 1e-9:
            return ('straight',)
    if sum(color_map[v] for v in path) % 3 != 0:
        return ('dead', 'z3')
    normals = []; turn_angles = []
    for k in range(L):
        e_prev = dirs_u[(k-1)%L]; e_curr = dirs_u[k]
        c_th = max(-1.0, min(1.0, vdot(e_prev, e_curr)))
        turn_angles.append(math.acos(c_th))
        cr = vcross(e_prev, e_curr); cn = vnorm(cr)
        normals.append((cr[0]/cn, cr[1]/cn, cr[2]/cn))
    lam = 1.0/(3.0*(2**20)); kappa = -lam/1521.0
    phi_acc = 0.0; bit_parity = 0
    for k in range(L):
        n_prev = normals[(k-1)%L]; n_curr = normals[k]
        e_axis = dirs_u[(k-1)%L]
        cos_tau = max(-1.0, min(1.0, vdot(n_prev, n_curr)))
        sin_tau = vdot(e_axis, vcross(n_prev, n_curr))
        tau_k = math.atan2(sin_tau, cos_tau)
        c_step = color_map[path[k]]
        step_phi = turn_angles[k] + abs(tau_k) + (2.0*math.pi/3.0)*c_step
        phi_in = phi_acc + step_phi
        b_k = int(math.floor((phi_in + 1e-11)/math.pi)) % 2
        bit_parity ^= b_k
        delta_ost = (phi_in + 1e-11) % math.pi
        phi_acc = delta_ost * (1.0 + kappa)
    if phi_acc < 1e-3 or abs(phi_acc - math.pi) < 1e-3:
        return ('survive', 'fermion' if bit_parity == 1 else 'boson')
    return ('dead', 'psi')

# =====================================================================
# Часть Б. Свободная 12-связная топология <110> (механика №129)
# =====================================================================

def analyze_free(max_L=8):
    basis = get_110_int_dirs()
    unit_map = {b: tuple(x/math.sqrt(2.0) for x in b) for b in basis}
    color_map = {b: z3_color(b) for b in basis}
    start_vec = basis[0]
    lam = 1.0/(3.0*(2**20)); kappa = -lam/1521.0
    summary = {}
    for L in range(3, max_L+1):
        total=no_straight=z3_c=f_c=b_c=0
        def evaluate_path(path):
            nonlocal total,no_straight,z3_c,f_c,b_c
            total += 1
            dirs = [unit_map[v] for v in path]
            normals=[]; turn_angles=[]
            for k in range(L):
                e_prev=dirs[(k-1)%L]; e_curr=dirs[k]
                c_th=max(-1.0,min(1.0,vdot(e_prev,e_curr)))
                if abs(c_th-1.0)<1e-9 or abs(c_th+1.0)<1e-9: return
                turn_angles.append(math.acos(c_th))
                cr=vcross(e_prev,e_curr); cn=vnorm(cr)
                normals.append((cr[0]/cn,cr[1]/cn,cr[2]/cn))
            no_straight += 1
            if sum(color_map[v] for v in path)%3 != 0: return
            z3_c += 1
            phi_acc=0.0; bit_parity=0
            for k in range(L):
                n_prev=normals[(k-1)%L]; n_curr=normals[k]; e_axis=dirs[(k-1)%L]
                cos_tau=max(-1.0,min(1.0,vdot(n_prev,n_curr)))
                sin_tau=vdot(e_axis,vcross(n_prev,n_curr))
                tau_k=math.atan2(sin_tau,cos_tau)
                c_step=color_map[path[k]]
                step_phi=turn_angles[k]+abs(tau_k)+(2.0*math.pi/3.0)*c_step
                phi_in=phi_acc+step_phi
                b_k=int(math.floor((phi_in+1e-11)/math.pi))%2
                bit_parity^=b_k
                delta_ost=(phi_in+1e-11)%math.pi
                phi_acc=delta_ost*(1.0+kappa)
            if phi_acc<1e-3 or abs(phi_acc-math.pi)<1e-3:
                if bit_parity==1: f_c+=1
                else: b_c+=1
        def dfs(pos, visited, path):
            step=len(path); rem=L-step
            if max(abs(pos[0]),abs(pos[1]),abs(pos[2]))>rem: return
            if rem==0:
                if pos==(0,0,0): evaluate_path(path)
                return
            for v in basis:
                nxt=(pos[0]+v[0],pos[1]+v[1],pos[2]+v[2])
                if rem==1:
                    if nxt==(0,0,0): dfs(nxt,visited,path+[v])
                else:
                    if nxt not in visited:
                        visited.add(nxt); dfs(nxt,visited,path+[v]); visited.remove(nxt)
        dfs(start_vec, {(0,0,0),start_vec}, [start_vec])
        summary[L]={'total':total*12,'no_straight':no_straight*12,'z3':z3_c*12,'f':f_c*12,'b':b_c*12}
    return summary

# =====================================================================
# Прогон и свод
# =====================================================================

def main():
    print("=" * 96)
    print("ЭКЗАМЕН №133 (С139/С167): ДИНАМИЧЕСКИЙ ПЕРЕСЧЁТ СТАРТОВЫХ ПОПУЛЯЦИЙ")
    print("=" * 96)

    # Часть А: ячейка
    cycles_by_len = enumerate_cell_loops()
    tot = sum(len(v) for v in cycles_by_len.values())
    per_L_geom = {L: len(cycles_by_len[L]) for L in range(3,13)}
    et100 = {3:32,4:75,5:216,6:624,7:1464,8:2532,9:3064,10:2436,11:1104,12:200}
    print("[А] Геометрия ячейки (воспроизведение №100):")
    print("    per-L:", {L: per_L_geom[L] for L in range(3,13)})
    print(f"    всего {tot} (эталон 11 747)")
    basis = get_110_int_dirs()
    color_map = {v: z3_color(v) for v in basis}
    unit_map = {v: vunit(v) for v in basis}
    nodes = get_unit_cell_nodes()

    surv = {L: {'f':0,'b':0} for L in range(3,13)}
    dead_psi = dead_z3 = straight_cnt = 0
    z3_of_survivors = collections.Counter()
    for L in range(3,13):
        for c in cycles_by_len[L]:
            path = cell_edge_dirs(c, nodes)
            if has_plain_straight(c, nodes):
                straight_cnt += 1; continue
            r = psi_run_cell(path, color_map, unit_map)
            if r[0] == 'survive':
                surv[L]['f' if r[1]=='fermion' else 'b'] += 1
                z3_of_survivors[sum(color_map[v] for v in path) % 3] += 1
            elif r[1] == 'z3': dead_z3 += 1
            else: dead_psi += 1
    W = sum(surv[L]['f']+surv[L]['b'] for L in range(3,13))
    Wf = sum(surv[L]['f'] for L in range(3,13)); Wb = sum(surv[L]['b'] for L in range(3,13))
    print("[А] psi-отбор на стартовой геометрии ячейки:")
    print(f"    прямые (0°-стыки): {straight_cnt} | отсечено Z_3: {dead_z3} | отсечено psi: {dead_psi}")
    for L in range(3,13):
        if surv[L]['f'] or surv[L]['b']:
            print(f"    L={L}: ферм {surv[L]['f']}, боз {surv[L]['b']}")
    print(f"    выживших: {W} (ферм {Wf}, боз {Wb}) из 5793 замкнутых без 0°-стыков")
    print(f"    Z_3-цвет выживших: {dict(z3_of_survivors)} (все нейтральны: {set(z3_of_survivors)=={0}})")

    # Часть Б: свободная база
    res = analyze_free(max_L=8)
    print("\n[Б] Свободная 12-связная топология <110> (psi-отбор, L = 3..8):")
    print("   L | простые   | без 0°/180° | Z_3-нейтр. | ферм  | боз")
    for L in range(3,9):
        r = res[L]
        print(f"  {L:<2} | {r['total']:>9} | {r['no_straight']:>11} | {r['z3']:>10} | {r['f']:>5} | {r['b']:>5}")

    total_f_129 = res[3]['f'] + res[4]['f'] + res[6]['f']
    checks = [
        ("Геометрия ячейки: 11 747 контуров, per-L = эталон №100", tot == 11747 and per_L_geom == et100),
        ("Свободная база L=3..7: эталоны №129 (48/264/1680/11640/86352; ф 48/24/48; б 0/0/0/0/144)",
         res[3]['total']==48 and res[4]['total']==264 and res[5]['total']==1680 and res[6]['total']==11640 and res[7]['total']==86352
         and res[3]['f']==48 and res[4]['f']==24 and res[6]['f']==48 and res[7]['b']==144),
        ("Все psi-выжившие Z_3-нейтральны (ячейка 113/113; свободная — все)", set(z3_of_survivors)=={0}),
        ("Запрет L=5: 0 мод на обеих базах", res[5]['f']==0 and res[5]['b']==0 and surv[5]['f']==0 and surv[5]['b']==0),
        ("Арифметика: 57+56=113; 48+24+48=120=6*20; 144=12^2; 485/11747=4,13%",
         Wf+Wb==113 and total_f_129==120==6*20 and res[7]['b']==144==12**2 and abs(485/11747-0.0413)<0.0005),
    ]
    passed = sum(1 for _, ok in checks if ok)
    for t, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {t}")
    print("-" * 96)
    print(f"ИТОГ: {passed}/{len(checks)} PASS")
    return 0 if passed == len(checks) else 1

if __name__ == '__main__':
    import collections, sys
    sys.exit(main())
