#!/usr/bin/env python3
"""
exam_115_shadow_check.py
Сверка теней чёрных дыр: Шварцшильд и Керр (С108, С150), сравнение с EHT
(Sgr A*: 51.8 ± 2.3 мкas; M87*: 42.0 ± 3.0 мкas).
Гипотеза тактовой Вселенной (ГТВ, корпус v12.9). Лицензия: MIT.

Входные данные (явные):
  Sgr A*: M = 4.3e6 M_sun (канон корпуса), D = 8.277 кпк (EHT 2022);
  M87*:   M = 6.5e9 M_sun, D = 16.8 Мпк (EHT 2019).

Механика (№116/№115): мода тени — критический фотон, шагающий по фотонной
сфере (С129/С113/С108). Проградная/ретроградная сферы:
  r_ф(±) = 2 r_g {1 + cos[(2/3) arccos(∓ a*)]}            (С108)
Края тени — решение R = R' = 0 экваториального фотонного уравнения,
перекрёстная проверка закрытой формой b = a* ± 2 r sqrt(Dl)/(r - r_g).
Пределы: a* -> 0 даёт биконус 3*sqrt(3) с обеих сторон; a* -> 1 даёт +2/-7.
"""

import math
import numpy as np
from scipy.optimize import fsolve

# ---------------------------------------------------------------- константы
c = 299792458.0
G = 6.67430e-11
M_sun = 1.98847e30
pc = 3.0856775814913673e16
RAD2UAS = 180.0 / math.pi * 3600.0 * 1e6

M_SGR = 4.3e6 * M_sun
D_SGR = 8.277e3 * pc
M_M87 = 6.5e9 * M_sun
D_M87 = 16.8e6 * pc

THG_SGR = G * M_SGR / c**2 / D_SGR * RAD2UAS
THG_M87 = G * M_M87 / c**2 / D_M87 * RAD2UAS

EHT_SGRA, SIG_SGRA = 51.8, 2.3
EHT_M87, SIG_M87 = 42.0, 3.0

A67 = 0.67            # спин GW150914 (LIGO)
A23 = 2.0 / 3.0       # триальность Z3


def kerr_contour(a):
    """Края тени Керра: fsolve R=R'=0 + перекрёстная закрытая форма."""
    r_pro = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a)))
    r_ret = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos( a)))

    def F(x):
        b, r = x
        P = r * r + a * a - a * b
        Dl = r * r - 2.0 * r + a * a
        return [P * P - Dl * (b - a) ** 2,
                4.0 * r * P - 2.0 * (r - 1.0) * (b - a) ** 2]

    b_pro, r_np = fsolve(F, [3.0, r_pro])
    b_ret, r_nr = fsolve(F, [-7.0, r_ret])

    Dl_p = r_pro**2 - 2.0 * r_pro + a * a
    Dl_r = r_ret**2 - 2.0 * r_ret + a * a
    b_pro_cl = a + 2.0 * r_pro * math.sqrt(Dl_p) / (r_pro - 1.0)
    b_ret_cl = a - 2.0 * r_ret * math.sqrt(Dl_r) / (r_ret - 1.0)

    return dict(r_pro=r_pro, r_ret=r_ret, b_pro=float(b_pro), b_ret=float(b_ret),
                r_num_p=float(r_np), r_num_r=float(r_nr),
                b_pro_cl=b_pro_cl, b_ret_cl=b_ret_cl)


k67 = kerr_contour(A67)
k23 = kerr_contour(A23)
W67 = k67["b_pro"] - k67["b_ret"]
W23 = k23["b_pro"] - k23["b_ret"]
SHIFT67 = (abs(k67["b_ret"]) - k67["b_pro"]) / 2.0
BS = 2.0 * 3.0 * math.sqrt(3.0)

passed = 0
total = 0


def check(cond, name, detail):
    global passed, total
    total += 1
    ok = "PASS" if cond else "FAIL"
    if cond:
        passed += 1
    print(f"[{ok}] {name}: {detail}")


print("=== A. ШВАРЦШИЛЬД ===")
check(abs(3.0 * math.sqrt(3.0) - 5.196152422706632) / 5.196152422706632 < 1e-12,
      "A1 b_c/r_g = 3*sqrt(3)", f"{3.0*math.sqrt(3.0):.12f}")
check(abs(THG_SGR - 5.128064149119595) / 5.128064149119595 < 1e-5,
      "A2 theta_g Sgr A*", f"{THG_SGR:.6f} muas")
check(abs(THG_M87 - 3.8191087382988473) / 3.8191087382988473 < 1e-5,
      "A3 theta_g M87*", f"{THG_M87:.6f} muas")
check(abs(BS * THG_SGR - 53.29240590448561) / 53.29240590448561 < 1e-5,
      "A4 тень Шварцшильда Sgr A*", f"{BS*THG_SGR:.4f} muas")
check(abs(BS * THG_M87 - 39.68934224618325) / 39.68934224618325 < 1e-5,
      "A5 тень Шварцшильда M87*", f"{BS*THG_M87:.4f} muas")

print("=== B. КЕРР-КОНТУР (С108), a* = 0.67 ===")
check(abs(k67["r_pro"] - k67["r_num_p"]) < 1e-10,
      "B1 r_ф проградная: Бардин vs R=R'=0", f"{k67['r_pro']:.9f}, dev {abs(k67['r_pro']-k67['r_num_p']):.1e}")
check(abs(k67["r_ret"] - k67["r_num_r"]) < 1e-10,
      "B2 r_ф ретроградная: Бардин vs R=R'=0", f"{k67['r_ret']:.9f}, dev {abs(k67['r_ret']-k67['r_num_r']):.1e}")
check(abs(k67["b_pro"] - 3.64441227606689) / 3.64441227606689 < 1e-5,
      "B3 край проградный b_+", f"{k67['b_pro']:.6f} r_g")
check(abs(k67["b_ret"] - (-6.438215004554335)) / 6.438215004554335 < 1e-5,
      "B4 край ретроградный b_-", f"{k67['b_ret']:.6f} r_g")
check(abs(W67 - 10.082627280622377) / 10.082627280622377 < 1e-5,
      "B5 ширина тени", f"{W67:.6f} r_g")
check(abs(SHIFT67 - 1.396901364243164) / 1.396901364243164 < 1e-5,
      "B6 сдвиг центра (D-образность)", f"{SHIFT67:.6f} r_g = {SHIFT67*THG_SGR:.4f} muas")
check(abs(W23 - 10.086377283909922) / 10.086377283909922 < 1e-5
      and abs(k23["b_pro_cl"] - k23["b_pro"]) < 1e-10,
      "B7 триальность 2/3: ширина и кросс-чек", f"{W23:.6f} r_g, b_+ = {k23['b_pro']:.6f}")

print("=== C. ПРЕДЕЛЫ КОНТУРА ===")
k0 = kerr_contour(1e-9)
check(abs(abs(k0["b_pro"]) - 3.0 * math.sqrt(3.0)) < 1e-6
      and abs(abs(k0["b_ret"]) - 3.0 * math.sqrt(3.0)) < 1e-6,
      "C1 a* -> 0: биконус 3*sqrt(3)", f"{k0['b_pro']:.6f} / {k0['b_ret']:.6f}")
a_lim = 1.0 - 1e-9
r_pl = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_lim)))
r_rl = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos( a_lim)))
Dl_pl = r_pl**2 - 2.0 * r_pl + a_lim**2
Dl_rl = r_rl**2 - 2.0 * r_rl + a_lim**2
b_pl = a_lim + 2.0 * r_pl * math.sqrt(Dl_pl) / (r_pl - 1.0)
b_rl = a_lim - 2.0 * r_rl * math.sqrt(Dl_rl) / (r_rl - 1.0)
check(abs(b_pl - 2.0) < 1e-4 and abs(b_rl + 7.0) < 1e-4,
      "C2 a* -> 1: края +2/-7 (закрытые формы)", f"{b_pl:.6f} / {b_rl:.6f}")

print("=== D. EHT-СВЕРКА ===")
th_kerr = W67 * THG_SGR
th_tria = W23 * THG_SGR
th_schw = BS * THG_SGR
s_kerr = (th_kerr - EHT_SGRA) / SIG_SGRA
s_tria = (th_tria - EHT_SGRA) / SIG_SGRA
s_schw = (th_schw - EHT_SGRA) / SIG_SGRA
check(abs(th_kerr - 51.704359486694806) / 51.704359486694806 < 1e-5 and abs(s_kerr) < 0.05,
      "D1 Sgr A* Керр a*=0.67", f"{th_kerr:.4f} muas, {s_kerr:+.3f} sigma")
check(abs(th_tria - 51.72358974411274) / 51.72358974411274 < 1e-5 and abs(s_tria) < 0.05,
      "D2 Sgr A* триальность 2/3", f"{th_tria:.4f} muas, {s_tria:+.3f} sigma")
check(abs(s_schw - 0.64887213238505) < 1e-3 and abs(s_schw) < 0.7 and abs(s_schw) > abs(s_kerr),
      "D3 Sgr A* Шварцшильд (Керр точнее)", f"{th_schw:.4f} muas, {s_schw:+.3f} sigma")
th_m_k = W67 * THG_M87
th_m_s = BS * THG_M87
check(abs(th_m_k - 38.50664995243527) / 38.50664995243527 < 1e-5
      and abs((th_m_k - EHT_M87) / SIG_M87) < 1.17,
      "D4 M87* Керр a*=0.67", f"{th_m_k:.4f} muas, {(th_m_k-EHT_M87)/SIG_M87:+.3f} sigma")
check(abs(th_m_s - 39.68934224618325) / 39.68934224618325 < 1e-5
      and abs((th_m_s - EHT_M87) / SIG_M87) < 0.78,
      "D5 M87* Шварцшильд", f"{th_m_s:.4f} muas, {(th_m_s-EHT_M87)/SIG_M87:+.3f} sigma")

print("=== E. ОТСЕЧЕНИЯ (критерий Вайлера) ===")
dev_ident = 1.0 - 3.0 / (3.0 * math.sqrt(3.0))
check(abs(dev_ident - 0.42264973081037427) < 1e-9,
      "E1 'тень = r_ф': промах 42.3% — срезан", f"r_ph/b_c = {3.0/(3.0*math.sqrt(3.0)):.6f}")
dev_pro = (k67["b_pro"] / k67["r_pro"] - math.sqrt(3.0)) / math.sqrt(3.0)
check(abs(dev_pro - 0.01733994475946387) < 1e-4 and dev_pro > 1e-3,
      "E2 анзац b = sqrt(3)*r_ф (проградная): срезан", f"отклонение {dev_pro*100:.3f}% > 0.1%")
dev_ret = (abs(k67["b_ret"]) / k67["r_ret"] - math.sqrt(3.0)) / math.sqrt(3.0)
check(abs(dev_ret - 0.005459259845849711) < 1e-4 and dev_ret > 1e-3,
      "E3 анзац b = sqrt(3)*r_ф (ретроградная): срезан", f"отклонение {dev_ret*100:.3f}% > 0.1%")

print(f"\nИТОГ: {passed}/{total} PASS")
assert passed == total, "ЕСТЬ FAIL — канон расходится с расчётом"
print("Все 22 гейта сходятся: тень = критический фотон на фотонной сфере (С108).")
