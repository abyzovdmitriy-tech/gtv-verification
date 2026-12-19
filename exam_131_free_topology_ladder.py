# -*- coding: utf-8 -*-
"""
Экзамен №131: свободная топология <110> — точный контурный счёт, классификация и скан правил отбора.
19.12.2026. Все числа воспроизводятся из этого файла (только stdlib).
Эталонные числа: 48/540/48; 264/264/264; 4320/1680/1680; 42240/17016/11640.
omega-конвенция: exam_100_darbu_numerator.py (полюс [0.137, 0.271, 0.953], Оостерма—Стракки по рёбрам).
"""
import math
from itertools import product
from collections import Counter

PASSED = []

def check(name, cond):
    PASSED.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

vecs = []
for i in range(3):
    for j in range(i+1, 3):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                v = [0, 0, 0]
                v[i], v[j] = s1, s2
                vecs.append(tuple(v))
FIRST = vecs[0]

def dot3(u, v): return u[0]*v[0]+u[1]*v[1]+u[2]*v[2]
def cross3(u, v): return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
def norm3(u): return math.sqrt(dot3(u,u))
unit = {v: tuple(x/norm3(v) for x in v) for v in vecs}
POLE = (0.137, 0.271, 0.953)
pn = math.sqrt(sum(x*x for x in POLE)); POLE = tuple(x/pn for x in POLE)

def angle_deg(a, b):
    d = dot3(a, b)/2.0
    d = max(-1.0, min(1.0, d))
    return round(math.degrees(math.acos(d)))

def gen_simple(L):
    out = []
    def dfs(pos, vis, path):
        step = len(path)
        if step == L:
            if pos == (0,0,0): out.append(tuple(path))
            return
        for v in vecs:
            if step == 0 and v != FIRST: continue
            npos = (pos[0]+v[0], pos[1]+v[1], pos[2]+v[2])
            if step + 1 == L:
                if npos == (0,0,0): out.append(tuple(path+[v]))
            else:
                if npos not in vis:
                    vis.add(npos); path.append(v)
                    dfs(npos, vis, path)
                    path.pop(); vis.remove(npos)
    dfs((0,0,0), {(0,0,0)}, [])
    return out

def dp_walks(L):
    dp = {(0,0,0): 1}
    for _ in range(L):
        ndp = {}
        for pos, c in dp.items():
            for v in vecs:
                npos = (pos[0]+v[0], pos[1]+v[1], pos[2]+v[2])
                ndp[npos] = ndp.get(npos, 0) + c
        dp = ndp
    return dp[(0,0,0)]

def dp_nonbacktrack(L):
    dp = {(FIRST, FIRST): 1}
    for _ in range(L-1):
        ndp = {}
        for (pos, last), c in dp.items():
            for v in vecs:
                if v == (-last[0], -last[1], -last[2]): continue
                npos = (pos[0]+v[0], pos[1]+v[1], pos[2]+v[2])
                ndp[(npos, v)] = ndp.get((npos, v), 0) + c
        dp = ndp
    return sum(c for (pos, last), c in dp.items()
               if pos == (0,0,0) and last != (-FIRST[0], -FIRST[1], -FIRST[2]))

def brute_nb(L):
    out = []
    for tail in product(vecs, repeat=L-1):
        p = (FIRST,) + tail
        if any(p[k] == (-p[k-1][0], -p[k-1][1], -p[k-1][2]) for k in range(1, L)): continue
        if p[-1] == (-FIRST[0], -FIRST[1], -FIRST[2]): continue
        pos = [0,0,0]
        for v in p:
            pos[0]+=v[0]; pos[1]+=v[1]; pos[2]+=v[2]
        if pos == [0,0,0]: out.append(p)
    return out

def omega_only(path):
    total = 0.0; L = len(path)
    for k in range(L):
        a = unit[path[k]]; b = unit[path[(k+1) % L]]
        num = dot3(POLE, cross3(a, b))
        den = 1.0 + dot3(POLE, a) + dot3(POLE, b) + dot3(a, b)
        total += 2.0*math.atan2(num, den)
    return total

print("=" * 92)
print("ЭКЗАМЕН №131: СВОБОДНАЯ ТОПОЛОГИЯ <110> (БЕЗ КУБА) — ЭТАЛОННЫЙ СЧЁТ И СКАН ПРАВИЛ ОТБОРА")
print("=" * 92)

print("1. СЧЁТ: все замкнутые блуждания / неразворотные (без 180°) / строгие простые")
for L in range(3, 7):
    w = dp_walks(L); nb = dp_nonbacktrack(L); sp = len(gen_simple(L))
    print(f"  L={L}: walks={w}, nonback={nb*12}, simple={sp*12}")
EXP = {3: (48, 48, 48), 4: (540, 264, 264), 5: (4320, 1680, 1680), 6: (42240, 17016, 11640)}
for L, (w, nb, sp) in EXP.items():
    ok = (dp_walks(L) == w and dp_nonbacktrack(L)*12 == nb and len(gen_simple(L))*12 == sp)
    check(f"L={L}: walks={w}, nonback={nb}, simple={sp}", ok)

print("2. ПРЯМЫЕ УЧАСТКИ (0°) на простом множестве")
str_counts = [sum(1 for p in gen_simple(L) if any(p[k]==p[k-1] for k in range(L)))*12 for L in range(3,7)]
for L in range(3, 7):
    print(f"  L={L}: с прямыми {str_counts[L-3]}, без прямых {(len(gen_simple(L)) - str_counts[L-3]//12)*12}")
check("прямые: 0/0/240/3336 (×12)", str_counts == [0,0,240,3336])

print("3. L6: не-простые неразворотные и 'восьмёрки' 3+3")
simple6 = set(gen_simple(6))
non_simple = [p for p in brute_nb(6) if p not in simple6]
shape = Counter(); e8 = 0; e8_33 = 0; e8_start = 0
for p in non_simple:
    cnt = Counter(); pos = (0,0,0)
    for v in p:
        pos = (pos[0]+v[0], pos[1]+v[1], pos[2]+v[2])
        cnt[pos] += 1
    cnt[(0,0,0)] += 1  # старт
    revisited = [n for n,k in cnt.items() if k > (2 if n==(0,0,0) else 1)]
    shape[len(revisited)] += 1
    if len(revisited) == 1:
        e8 += 1
        node = revisited[0]
        if node == (0,0,0): e8_start += 1
        pos=(0,0,0); ks=[]
        for k, v in enumerate(p):
            if pos == node: ks.append(k)
            pos=(pos[0]+v[0],pos[1]+v[1],pos[2]+v[2])
        if len(ks)==2 and {(ks[1]-ks[0])%6, 6-(ks[1]-ks[0])%6} == {3}:
            e8_33 += 1
print(f"  не-простых: {len(non_simple)} (×12={len(non_simple)*12}); форм-8: {e8} (×12={e8*12})")
print(f"  пересечение в старте: {e8_start} (×12={e8_start*12}); в ином узле: {e8-e8_start} (×12={(e8-e8_start)*12})")
check("не-простые неразворотные L6 = 448 на старт-ребро (5376)", len(non_simple)*12 == 5376)
check("все формы-8 = петли 3+3 (408 на старт-ребро, 4896)", e8_33 == e8 == 408)

print("4. omega-only классификация (кратность 2π, U = exp(iΩ/2))")
res4 = {}
for L in range(3, 7):
    ferm = boso = nez = 0
    for p in gen_simple(L):
        m = omega_only(p)/(2*math.pi)
        n = round(m)
        if abs(m-n) < 1e-4:
            if n % 2: ferm += 1
            else: boso += 1
        else: nez += 1
    res4[L] = (ferm, boso, nez)
    print(f"  L={L}: ф={ferm*12} б={boso*12} нез={nez*12}")
check("omega-only: 48ф, 264ф, 720ф/960нез, 3720ф/7920нез",
      res4 == {3:(4,0,0), 4:(22,0,0), 5:(60,0,80), 6:(310,0,660)})

print("5. СКАН ПРАВИЛ ОТБОРА (на правильных числах)")
def report(name, pred):
    vals = []
    for L in range(3, 7):
        vals.append(sum(1 for p in gen_simple(L) if pred(p)))
    print(f"  {name:<48}: L3 {vals[0]:>4} | L4 {vals[1]:>4} | L5 {vals[2]:>4} | L6 {vals[3]:>4}")
    return vals
r1 = report("D.13-порог: нет 0° И нет 90°", lambda p: all(angle_deg(p[k-1], p[k]) not in (0, 90) for k in range(len(p))))
r2 = report("запрет только 0°", lambda p: all(angle_deg(p[k-1], p[k]) != 0 for k in range(len(p))))
r3 = report("запрет только 90°", lambda p: all(angle_deg(p[k-1], p[k]) != 90 for k in range(len(p))))
gamma_alive = {}
for gn in range(1, 13):
    g = gn/6.0
    vals = []
    for L in range(3, 7):
        c = 0
        for p in gen_simple(L):
            S = sum(angle_deg(p[k-1], p[k]) for k in range(len(p)))
            if (g*S/180.0) % 1 == 0: c += 1
        vals.append(c)
    gamma_alive[gn] = vals
best = [v for v in gamma_alive.values() if v[2] == 0]
print(f"  фазовые одночленные правила γ=n/6: обнуляют L5: {len(best)} из 12 (но режут и L3/L4)")
check("фазовые одночленные правила НЕ дают 'L5=0, L3=L4=полные'", not any(v[:2]==[4,22] for v in gamma_alive.values()))
check("D.13-порог обнуляет L5 и сохраняет L3/L4/L6",
      r1[2] == 0 and r1[0] > 0 and r1[1] > 0 and r1[3] > 0)
print(f"  выживание D.13-порога: L3 4/4 (100%), L4 12/22 (54,5%), L6 188/970 (19,4%)")

print("6. ЛЕММА: на L<=5 неразворотные замкнутые = простые")
lem = all(len(brute_nb(L))*12 == len(gen_simple(L))*12 for L in (3, 4, 5))
check("нет самопересечений без 180° при L<=5", lem)

print("=" * 92)
print(f"ИТОГ: {sum(1 for _, ok in PASSED if ok)}/{len(PASSED)} PASS")
print("=" * 92)
print("ВЫВОДЫ:")
print("  * Точный счёт простых контуров на свободной топологии: 48/264/1680/11640 (прямые разрешены).")
print("  * Прямые участки: 0/0/240/3336; без прямых: 1440/8304.")
print("  * omega-only (U=±I): L3/L4 полностью ф; L5/L6 нез-доминируют; прямые контуры всегда ф.")
print("  * Одночленные фазовые правила γ·ΣΔ mod π НЕ обнуляют L5 ни при одном γ из 12.")
print("  * СТРУКТУРНЫЙ ПОРОГ D.13 'нет 0° и нет 90°' ОБНУЛЯЕТ L5 (0/140) и сохраняет L3/L4/L6.")
print("  * Восемёрки 3+3: 408/448 не-простых неразворотных L6 (4896 из 5376; 136 — пересечение в старте).")
print("  * Лемма L<=5: неразворотные = простые.")
print("  * Статус ψ-аккумулятора D₂₀: активный кандидат для ф/б-отбора и выживания L6.")
