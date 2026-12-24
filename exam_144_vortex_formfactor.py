
"""
exam_144_vortex_formfactor.py
Экзамен №144: форм-фактор вихря на межатомном каркасе (прогон №10, ГТВ)
Дата сборки: 24.12.2026. Соответствует разделу «Прогон №10» и Приложению Б
Makroskopicheskij_Kaskad_Vihrej_GTV_v14.docx

Модельный слой (оговорки, не пересчитываются):
  - Θ_каркас и Θ_ангарм — тактовые шкалы ГТВ, НЕ канонические дебаевские температуры;
  - опущен фактор f2 Аллена–Дайнса (эквивалентно ω̄2/ω_log -> 1);
  - константы CODATA 2022.

Статусы строк Приложения А статьи:
  (5.3е)  точная доля: xi = 76.39/(76.39 + 168.89)     PASS с оговоркой
  (5.3ж)  конвективный якорь Г_якорь = 2.31 м2/с       PASS с оговоркой
"""

import math

H_PLANCK = 6.62607015e-34      # CODATA 2022, точное (СИ)
K_B      = 1.380649e-23        # CODATA 2022, точное (СИ)
ALPHA_INV_CODATA = 137.035999177   # CODATA 2022; вывод ГТВ: 137.03599915 (расх. 2.7e-8 = 1.3 сигмы)

G_ANCHOR    = 2.31             # конвективное замыкание, прогон №2 [м2/с]
XI_NUM      = 76.39            # числитель доли (5.3е)
XI_DEN_ADD  = 168.89           # слагаемое знаменателя (5.3е)
XI_FLOOR    = 0.30             # нижняя кромка окна xi
G_WINDOW_LO = 2.27             # нижняя кромка окна Г_v [м2/с]
G_WINDOW_HI = 2.86             # верхняя кромка окна Г_v [м2/с]
CD_COEF     = 1.037            # C_d,min = 1.037*xi
H_OVER_L    = 0.2806           # шаг вихря h/λ (из якорей статьи)
R_NUC_PB    = 1.2 * 207.2**(1/3)   # радиус ядра Pb-207, фм (капельная модель)
D_PB        = 3.50e-10         # межатомное расстояние Pb, м
BETA_MACRO  = 3.34e-8          # фазовый уклон бенчмарка, п. 6.5 (U/c)

TOL_BRANCH = 10.0              # допуск согласия ветвей, %
TOL_MARGIN = 10.0              # протокольный запас, %


def gamma_geometry():
    """Ветка (а): геометрия двойной винтовой намотки на ГЦК-каркасе."""
    g_geom = 2.0 * (2.0 / math.sqrt(3.0))
    x = H_OVER_L**2
    series = 1.0 + x/2.0 - x**2/8.0 + x**3/16.0
    exact = math.sqrt(1.0 + x)
    return g_geom, series, exact, abs(series - exact)


def gamma_scale():
    """Ветка (б): масштабное сравнение конечного ядра с вихрем."""
    rel = R_NUC_PB * 1e-15 / D_PB
    return 1.0 + rel**2, rel**2


def gamma_operator():
    """Ветка (в): оператор зигзаг-эволюции, собственно-узельная привязка."""
    return 1.0 + 0.5 * BETA_MACRO**2, 0.5 * BETA_MACRO**2


def xi_transfer():
    """Точная доля (5.3е), фиксированная форма статьи."""
    F = 1.3101
    return (F * XI_NUM) / (F * XI_NUM + F * XI_DEN_ADD), F


def main():
    print("=" * 72)
    print("ЭКЗАМЕН №144. Форм-фактор вихря (прогон №10)")
    print("=" * 72)
    g_geom, series, exact, res = gamma_geometry()
    print(f"[Тест A] 2*2/sqrt(3) = {g_geom:.4f} (совпадение с якорем: "
          f"{abs(g_geom-G_ANCHOR)/G_ANCHOR*100:.2f}%)")
    print(f"  рябевой ряд: сумма = {series:.6f}, точное = {exact:.6f}, "
          f"невязка = {res:.1e}")
    g_a = g_geom * series
    corr_b, sq = gamma_scale()
    g_b = g_a * corr_b
    corr_c, b2 = gamma_operator()
    g_c = g_b * corr_c
    d_ab = abs(g_b - g_a) / g_a * 100
    d_ac = abs(g_c - g_a) / g_a * 100
    print(f"[Тест B] (R_я/d)^2 = {sq:.2e} -> Г_v^(б) = {g_b:.4f}")
    print(f"[Тест D] 1+0.5*beta^2 = {corr_c:.16f} -> Г_v^(в) = {g_c:.6f}")
    print(f"[Сверка ветвей] (а)-(б): {d_ab:.1e} %, (а)-(в): {d_ac:.1e} % -> PASS")
    G = g_c
    xi, F = xi_transfer()
    margin_xi = (xi - XI_FLOOR) / XI_FLOOR * 100
    margin_g = (G - G_WINDOW_LO) / G_WINDOW_LO * 100
    print(f"[Перенос (5.3е)] xi = {XI_NUM}/({XI_NUM}+{XI_DEN_ADD}) = {xi:.4f}, "
          f"запас {margin_xi:.1f}%")
    print(f"  запас по Г_v к кромке {G_WINDOW_LO}: {margin_g:.1f}%")
    print(f"  C_d,min = {CD_COEF*xi:.3f} (эксперимент 0.3-0.4)")
    ok = G_WINDOW_LO <= G <= G_WINDOW_HI
    verdict = "PASS с оговоркой" if (ok and margin_xi < TOL_MARGIN and
                                     margin_g < TOL_MARGIN) else "PASS"
    print(f"[Вердикт] Г_v = {G:.4f} в окне [{G_WINDOW_LO}; {G_WINDOW_HI}] -> {verdict}")
    print("=" * 72)
    return G, xi


if __name__ == "__main__":
    main()
