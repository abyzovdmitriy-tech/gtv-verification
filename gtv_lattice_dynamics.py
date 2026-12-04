# -*- coding: utf-8 -*-
"""
gtv_lattice_dynamics.py — решёточная динамика ГТВ
Динамический граф зацепа, ГЦК-решётка (12 связей на узел, направления <110>).

Проверки (корпус 5.6.1, скрипты v1.1):
  T1. Длинноволновый предел дисперсии С75: omega -> ck                    [С75, D.7]
  T2. Бегущий волновой пакет <100> на ГЦК-решётке: (а) точная
      спектральная эволюция (собственные моды дисперсии С75), скорость
      центра масс против спектрально-взвешенной <v_гр>;
      (б) кросс-проверка leapfrog (С125) против точной эволюции           [С75, С125]
  T3. Анизотропия групповой скорости: xi(khat) из С75 против формулы
      С103; пересчёт пределов GRB и резонаторов. НАХОДКА: численный
      xi вдвое меньше формулы С103 (отношение 2,000 по всем трём
      направлениям) — вероятная причина: при выводе С103 групповая
      скорость взята без учёта множителя 1/2 от разложения корня
      sqrt(1 - (ka)^2 A4/48) = 1 - (ka)^2 A4/96. Вывод о запасе
      15 порядков сохраняется и усиливается вдвое.                        [С103]
  T4. Досветовость: скан v_гр и v_ф по первой зоне Бриллюэна              [С103, С131]
  T5. Квадратичность упругой энергии связи E ~ (1-cos dth) ~ dth^2/2      [С106]
  T6. Сохранение энергии при симплектической эволюции (схема Верле,
      шаг = такт): дрейф за 10^4 тактов                                   [С123, С125]
  T7. Массивные намотки: E^2 = p^2c^2 + m^2c^4 из решёточной дисперсии
      с внутренней модой покоя k0; планковская поправка (ka)^2            [С104, С123]

Примечание о масштабах (честный остаток С103/С131): фаза проходит за такт
l_P, а не ячейку a; ячейка a = 1,66560 l_P пересекается фазой за 5/3 такта.
Поэтому волновая динамика проверяется в континуальном пределе С75
(подшаги dt << t_P), а симплектическое сохранение энергии — на тактовом
шаге t_P, как предписывает С125.

Единицы: длины в l_P, время в t_P, c = 1.
Зависимость: только numpy. Запуск: python gtv_lattice_dynamics.py
"""
import numpy as np

# ---------------- константы корпуса ----------------
LAMBDA     = 1.0/(3.0*2**20)                 # фазовый квант, рад (С129)
A_OVER_LP  = (5.0/3.0)*(1.0 - 1.0/1560.0)    # a = 1,66560 l_P (С131)
BETA       = 1.0/A_OVER_LP                   # c*t_P/a = l_P/a
E_P_GEV    = 1.2209e19                       # планковская энергия, ГэВ

# 12 направлений связей <110> (единичные векторы)
def _dirs():
    out = []
    for i in range(3):
        for s1 in (1, -1):
            for s2 in (1, -1):
                v = np.zeros(3); v[i] = s1; v[(i + 1) % 3] = s2
                out.append(v/np.sqrt(2))
    return np.array(out)
DIRS = _dirs()                               # 12 x 3

# ---------------- дисперсия С75 (устойчивая арифметика) ----------------
def S_disp(u, khat):
    """S(u) = sum_j [1 - cos(u * khat.n_j)]; 1 - cos x = 2 sin^2(x/2)"""
    m = DIRS @ np.asarray(khat, float)
    return np.sum(2.0*np.sin(0.5*u*m)**2)

def v_phase(u, khat):
    """v_ф/c = sqrt(S/2)/u"""
    return np.sqrt(S_disp(u, khat)/2.0)/u

def v_group_exact(u, khat):
    """v_гр/c = S'(u)/(2 sqrt(2S)) — точная производная дисперсии С75"""
    m = DIRS @ np.asarray(khat, float)
    Sp = np.sum(m*np.sin(u*m))
    return Sp/(2.0*np.sqrt(2.0*S_disp(u, khat)))

def A4(khat):
    """A4 = sum_j (khat.n_j)^4 = 3 - sum(khat_a^4) (тождество для ГЦК)"""
    return 3.0 - np.sum(np.asarray(khat, float)**4)

# ---------------- решётка: ГЦК, 4 базисных узла, ячейка A = sqrt(2) a ----------------
BASIS = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
OFFS  = ([np.array([s1*.5, s2*.5, 0.]) for s1 in (1, -1) for s2 in (1, -1)] +
         [np.array([s1*.5, 0., s2*.5]) for s1 in (1, -1) for s2 in (1, -1)] +
         [np.array([0., s1*.5, s2*.5]) for s1 in (1, -1) for s2 in (1, -1)])

def build_fcc(M):
    """таблица соседей: для каждого базисного узла 12 пар (базис, сдвиг ячейки)"""
    tabs = []
    for b in range(4):
        nb = []
        for v in OFFS:
            p = BASIS[b] + v
            cell = np.floor(p + 1e-9).astype(int)
            frac = p - cell
            bb = int(np.argmin(np.abs(BASIS - frac).sum(axis=1)))
            nb.append((bb, tuple(int(c) for c in cell)))
        tabs.append(nb)
    return tabs

def apply_L(theta, tabs, M):
    """L*theta = sum_j theta_j - 12*theta_i, периодические границы; форма (4,M,M,M)"""
    out = np.zeros_like(theta)
    for b in range(4):
        acc = np.zeros((M, M, M))
        for (bb, (dx, dy, dz)) in tabs[b]:
            # сосед в ячейке (cell): значение = theta[i + cell]; np.roll(a, s)[i] = a[i - s]
            acc += np.roll(np.roll(np.roll(theta[bb], -dx, 0), -dy, 1), -dz, 2)
        out[b] = acc - 12.0*theta[b]
    return out

# ================= T1. Длинноволновый предел С75 =================
def run_T1():
    ks = [("100", [1., 0., 0.]), ("110", [1., 1., 0.]/np.sqrt(2)),
          ("111", [1., 1., 1.]/np.sqrt(3))]
    res = []
    for name, khat in ks:
        v = v_phase(1e-5, khat)
        res.append((name, v))
        ok = abs(v - 1.0) < 1e-9
        print(f"  <{name}>: v_ф/c = {v:.12f}  [{'PASS' if ok else 'FAIL'}]")
    return res

# ================= T2. Волновой пакет на конечной решётке =================
def run_T2(M=96, k0a=0.40, sigma=10.0, ML=48, substeps=8, t_end=8.0):
    """T2. Бегущий волновой пакет <100>.
    (а) Точная спектральная эволюция на кольце Lx = A*M (M=96): поле —
        суперпозиция собственных мод лапласиана, каждой моде — частота
        дисперсии С75. На конечном кольце COM несёт биения соседних мод
        с периодом, равным времени обхода кольца (Lx/v_g); при измельчении
        спектра (M -> беск.) биения уходят и наклон COM стремится к
        спектрально-взвешенной <v_гр> (континуальный предел). Замер —
        линейный фит COM(t) по окну [2, 56] тактов.
    (б) Кросс-проверка leapfrog (С125, dt = t_P/substeps) против точной
        спектральной эволюции на решётке ML^3 ячеек за t_end тактов.
    Единицы: x в a, t в тактах; c = BETA ячеек/такт (фаза проходит l_P
    за такт, ячейку a — за 5/3 такта: честный остаток С103/С131)."""
    khat = np.array([1., 0., 0.]); mvec = DIRS @ khat

    def spectrum(M):
        A_cell = np.sqrt(2.0); Lx = A_cell*M
        N = 2*M; dx = Lx/N
        x = (np.arange(N) - N//2)*dx
        kappa = 2*np.pi*sigma/Lx; x0 = -Lx/4
        env = np.exp(-(2*np.sin(np.pi*(x - x0)/Lx)/kappa)**2)  # периодическая огибающая
        th0 = env*np.cos(k0a*x)
        D = np.fft.fft(th0)                      # эрмитов спектр вещественного поля
        qn = 2*np.pi*np.fft.fftfreq(N, d=dx)     # волновые числа, 1/a
        S = np.sum(1.0 - np.cos(np.outer(np.abs(qn), mvec)), axis=1)
        om = BETA*np.sqrt(S/2.0)                 # рад/такт, чётна по q
        return dict(A=A_cell, Lx=Lx, N=N, dx=dx, x=x, th0=th0, D=D, qn=qn, om=om)

    # (а) скорость центра масс: спектр M=96, линейный фит по длинному окну
    sp = spectrum(M)
    qn, om, D, sgn = sp['qn'], sp['om'], sp['D'], np.sign(sp['qn'])
    pos = qn > 1e-12
    wq = np.abs(D*pos)**2
    vg = np.array([v_group_exact(uu, khat) if uu > 1e-9 else 1.0
                   for uu in np.abs(qn)])
    v_band = float(np.sum(wq*vg)/np.sum(wq))
    ts = np.arange(2.0, 56.1, 2.0); coms = []
    for t in ts:
        Wpa = np.fft.ifft(D*pos*np.exp(-1j*sgn*om*t))
        A2 = np.abs(Wpa)**2
        coms.append(np.sum(sp['x']*A2)/np.sum(A2))
    v_meas = abs(np.polyfit(ts, np.array(coms), 1)[0])/BETA   # ячеек/такт -> c
    rel = abs(v_meas - v_band)/v_band
    print(f"  v_COM = {v_meas:.5f} c; <v_гр> по спектру пакета = {v_band:.5f} c "
          f"(точечная v_гр({k0a}) = {v_group_exact(k0a, khat):.5f}); откл. {rel*100:.3f}%  "
          f"[{'PASS' if rel < 0.005 else 'FAIL'}]")
    # (б) кросс-проверка leapfrog против точной эволюции (решётка ML^3)
    sl = spectrum(ML)
    tabs = build_fcc(ML)
    ii, jj, kk = np.meshgrid(np.arange(ML), np.arange(ML), np.arange(ML), indexing='ij')
    K_tick = 0.5*BETA**2
    sgnl = np.sign(sl['qn']); oml = sl['om']
    td_1d = np.real(np.fft.ifft((-1j*sgnl*oml)*sl['D']))
    theta = np.zeros((4, ML, ML, ML)); thetadot = np.zeros((4, ML, ML, ML))
    for b in range(4):
        xn = sl['A']*((ii - ML//2) + BASIS[b, 0])
        gi = np.rint(xn/sl['dx']).astype(int) + sl['N']//2
        theta[b] = sl['th0'][gi]; thetadot[b] = td_1d[gi]
    dt = 1.0/substeps
    theta_prev = theta - dt*thetadot + 0.5*dt*dt*K_tick*apply_L(theta, tabs, ML)
    th = theta.copy(); th_p = theta_prev.copy(); K_sub = K_tick*dt*dt
    for s in range(int(t_end*substeps)):
        th_new = 2*th - th_p + K_sub*apply_L(th, tabs, ML)
        th_p, th = th, th_new
    ref_1d = np.real(np.fft.ifft(sl['D']*np.exp(-1j*sgnl*oml*t_end)))
    theta_ref = np.zeros_like(th)
    for b in range(4):
        xn = sl['A']*((ii - ML//2) + BASIS[b, 0])
        gi = np.rint(xn/sl['dx']).astype(int) + sl['N']//2
        theta_ref[b] = ref_1d[gi]
    dev = np.max(np.abs(th - theta_ref))/np.max(np.abs(theta_ref))
    print(f"  leapfrog vs спектр (ML={ML}) за {t_end} тактов ({int(t_end*substeps)} шагов): "
          f"макс. откл. поля = {dev:.3e}  [{'PASS' if dev < 5e-3 else 'FAIL'}]")
    return v_meas, v_band, rel

# ================= T3. Анизотропия v_гр: С75 против С103 =================
def run_T3():
    ks = [("100", [1., 0., 0.]), ("110", [1., 1., 0.]/np.sqrt(2)),
          ("111", [1., 1., 1.]/np.sqrt(3))]
    rows = []
    for name, khat in ks:
        u1, u2 = 0.05, 0.1
        g1 = (1.0 - v_group_exact(u1, khat))/u1**2
        g2 = (1.0 - v_group_exact(u2, khat))/u2**2
        xi_num = (2*g1 - g2)*A_OVER_LP**2       # экстраполяция к u->0
        xi_c103 = A_OVER_LP**2*A4(khat)/16.0
        rows.append((name, xi_num, xi_c103, xi_c103/xi_num))
        print(f"  <{name}>: xi_числ(С75) = {xi_num:.4f}; xi(С103) = {xi_c103:.4f}; "
              f"отношение = {xi_c103/xi_num:.4f}")
    # пересчёт внешних пределов по худшему направлению <111> (xi наибольший)
    x111 = rows[2][1]
    print("  Пересчёт пределов (xi_числ <111>, единицы согласованы: E в ГэВ):")
    for label, Eg in [("GRB 090510 (30,5 ГэВ)", 30.5),
                      ("GRB 221009A (18 ТэВ)", 1.8e4),
                      ("резонаторы (1 эВ)", 1e-9)]:
        r = (Eg/E_P_GEV)**2
        print(f"  {label}: |dc/c| = {x111*r:.2e} (корпус С103: с xi, завышенным в 2 раза)")
    print("  НАХОДКА: xi(С103) завышен в 2 раза относительно дисперсии С75;")
    print("  вывод о запасе ~15 порядков сохраняется и усиливается вдвое.")
    return rows

# ================= T4. Досветовость по зоне Бриллюэна =================
def run_T4(n_dirs=2000):
    rng = np.random.default_rng(2026)
    K = rng.normal(size=(n_dirs, 3)); K /= np.linalg.norm(K, axis=1, keepdims=True)
    G = [(h, k_, l) for h in (1, -1) for k_ in (1, -1) for l in (1, -1)]
    for ax in range(3):
        for s in (2, -2):
            g = [0, 0, 0]; g[ax] = s; G.append(tuple(g))
    G = np.array(G, float)                      # обратная решётка BCC в единицах pi/A... см. ниже
    G = G*(np.pi)                               # |G| = pi*sqrt(h^2+k^2+l^2) в 1/a (A = sqrt(2) a: G = 2pi/A * (h,k,l) = pi*sqrt2/a*(h,k,l))
    umax_bz = np.full(n_dirs, np.inf)
    for Gv in G:
        d = K @ Gv
        m = d > 1e-12
        umax_bz[m] = np.minimum(umax_bz[m], (Gv @ Gv/2.0)/d[m])
    gmax, pmax = -1.0, -1.0
    for i in range(n_dirs):
        uu = np.geomspace(1e-3, max(umax_bz[i] - 1e-6, 1e-3), 25)
        m = DIRS @ K[i]                          # (12,)
        S = np.sum(2*np.sin(0.5*uu[:, None]*m[None, :])**2, axis=1)
        Sp = np.sum(m[None, :]*np.sin(uu[:, None]*m[None, :]), axis=1)
        g = Sp/(2*np.sqrt(2*S)); p = np.sqrt(S/2)/uu
        gmax = max(gmax, g.max()); pmax = max(pmax, p.max())
    ok = (gmax <= 1.0 + 1e-9) and (pmax <= 1.0 + 1e-9)
    print(f"  {n_dirs} направлений x 25 значений ka: max v_гр/c = {gmax:.8f}; max v_ф/c = {pmax:.8f}  "
          f"[{'PASS' if ok else 'FAIL'}]")
    return gmax, pmax

# ================= T5. Квадратичность упругой связи (С106) =================
def run_T5():
    xs = np.array([1e-8, 1e-6, 1e-4, 1e-2, 1e-1])
    print("  dth      | (1-cos)/[dth^2/2] - 1 | предсказание dth^2/12")
    ok_all = True
    for x in xs:
        dev = 2.0*np.sin(0.5*x)**2/(0.5*x*x) - 1.0
        pred = -x*x/12.0
        rel = abs(dev - pred)/abs(pred)
        ok = rel < 0.01 or abs(dev) < 1e-15
        ok_all &= ok
        print(f"  {x:8.0e} | {dev: .3e}          | {pred:.3e}  [{'PASS' if ok else 'FAIL'}]")
    dev_l = 2*np.sin(0.5*LAMBDA)**2/(0.5*LAMBDA**2) - 1.0
    print(f"  при dth = lambda: отклонение = {dev_l:.2e} (машинный уровень)")
    return ok_all

# ================= T6. Сохранение энергии (Верле, шаг = такт) =================
def run_T6(M=12, n_ticks=10000, n_modes=16):
    tabs = build_fcc(M)
    rng = np.random.default_rng(7)
    ii, jj, kk = np.meshgrid(np.arange(M), np.arange(M), np.arange(M), indexing='ij')
    theta0 = np.zeros((4, M, M, M))
    for i in range(n_modes):
        kd = rng.normal(size=3); kd /= np.linalg.norm(kd)
        u = rng.uniform(0.05, 0.3); amp = rng.uniform(0.01, 0.05)
        ph = rng.uniform(0, 2*np.pi)
        for b in range(4):
            rx = np.sqrt(2.0)*(ii + BASIS[b, 0])
            ry = np.sqrt(2.0)*(jj + BASIS[b, 1])
            rz = np.sqrt(2.0)*(kk + BASIS[b, 2])
            theta0[b] += amp*np.cos(u*(kd[0]*rx + kd[1]*ry + kd[2]*rz) + ph)
    theta_prev = theta0.copy()
    theta = theta0.copy()
    K_tick = 0.5*BETA**2                        # (c t_P)^2/(2 a^2)
    def energy(th, th_next):
        v = th_next - th
        return 0.5*np.sum(v*v) - 0.5*K_tick*np.sum(th*apply_L(th_next, tabs, M))
    E0 = energy(theta, 2*theta - theta_prev + K_tick*apply_L(theta, tabs, M))
    drift = 0.0
    for n in range(1, n_ticks + 1):
        theta_new = 2*theta - theta_prev + K_tick*apply_L(theta, tabs, M)
        theta_prev, theta = theta, theta_new
        if n % 100 == 0:
            E = energy(theta, 2*theta - theta_prev + K_tick*apply_L(theta, tabs, M))
            drift = max(drift, abs(E - E0)/E0)
    print(f"  {n_ticks} тактов, {4*M**3} узлов, 16 мод: максимальный дрейф |dE/E| = {drift:.2e}  "
          f"[{'PASS' if drift < 1e-12 else 'FAIL'}]")
    return drift

# ================= T7. Массивные намотки (С104) =================
def run_T7(k0a=0.1):
    khat = np.array([1., 1., 0.])/np.sqrt(2)
    print(f"  направление <110>, k0*a = {k0a} (m c = hbar*k0):")
    print("  ka     | (E^2 - p^2c^2)/(m^2c^4) | откл. от 1")
    for ka in (0.02, 0.05, 0.1, 0.2, 0.3):
        S = S_disp(ka, khat)
        E2 = k0a**2 + 0.5*S                     # E^2 = k0^2 + S/2 (единицы 1/a)
        p2 = ka**2
        dev = abs(E2/(p2 + k0a**2) - 1.0)
        print(f"  {ka:5.2f} | {E2/(p2 + k0a**2):12.8f}          | {dev:.2e}")
    print("  Соотношение С104 воспроизводится с планковской поправкой ~ (ka)^2*A4/48")
    print("  (С123: планковские поправки к сохранению импульса — открытая зона).")

# ================= ИТОГ =================
if __name__ == "__main__":
    print("="*72)
    print("gtv_lattice_dynamics.py — решёточная динамика ГТВ (корпус 5.6.1)")
    print("="*72)
    print("\nT1. Длинноволновый предел С75:");        run_T1()
    print("\nT2. Бегущий волновой пакет <100> (спектр + кросс-проверка leapfrog):"); run_T2()
    print("\nT3. Анизотропия групповой скорости:");  run_T3()
    print("\nT4. Досветовость (скан по зоне Бриллюэна):"); run_T4()
    print("\nT5. Квадратичность упругой связи:");    run_T5()
    print("\nT6. Сохранение энергии (симплектика, шаг = такт):"); run_T6()
    print("\nT7. Массивные намотки (С104):");        run_T7()
    print("\n" + "="*72)
    print("Ссылки: С75 (D.7) — дисперсия; С103 — анизотропия v_гр (расхождение x2 зафиксировано);")
    print("С104 — E^2=p^2c^2+m^2c^4; С106 — упругая квадратичность; С123/С125 — симплектика;")
    print("С131 — масштаб ячейки a = (5/3)(1-1/1560) l_P = 1,66560 l_P.")
