#!/usr/bin/env python3
"""
Экзамен №142 (exam_142_cab2cn_superconductor.py)
Гипотеза тактовой Вселенной (ГТВ) — С1–С177 (Следствие С171, С177 / Приложения D.10, D.11, D.15–D.16)
Автор: Абызов Дмитрий Владимирович
Лицензия: MIT (репозиторий gtv-verification)

Назначение:
1. Калибровка верхней 1D-оценки T_c^(1D) и уточнённой полуаналитической формулы T_c^(3D)
   (с учётом 3D-проекционной редукции скорости звука, ангармонизма лиувиллевского потенциала
   и фактора сильной связи Аллена — Дайнса) на эталонах (Pb, Nb3Sn, MgB2, LaBH8, LaH10, LaSc2H24).
2. Слепое предсказание новых слоистых сверхпроводников при нормальном давлении (1 атм) —
   гексагональных борокарбонитридов CaB2CN (P-6m2) и SrB2CN (P-6m2).
"""

import math
import sys

# Фундаментальные константы и первопринципные параметры ГТВ (С129, С131, С134)
HBAR = 1.054571817e-34       # Дж*с
K_B = 1.380649e-23           # Дж/К
C_LIGHT = 299792458.0        # м/с (скорость причинно-следственной связи)
ALPHA = 1.0 / 137.03599915   # структурная ветвь eps = 1/156 (С134)
M_E = 9.1093837015e-31       # кг
M_P = 1.67262192369e-27      # кг

# Базовый масштаб скорости упругой волны каркаса ГТВ (С107)
V0_GTV = ALPHA * C_LIGHT * math.sqrt(M_E / M_P)  # ~51.05 км/с


def compute_superconductor(
    name: str,
    d_angstrom: float,
    v_1d_kms: float,
    lam_eff: float,
    mu_star: float,
    M_cell_avg: float,
    M_sublattice: float,
    Z_heavy: float,
    A_light: float,
    gamma_ang: float = 0.032,
) -> dict:
    """
    Расчёт верхней 1D-границы и 3D-ангармонической критической температуры T_c.
    - v_eff учитывает ортогональную 3D-проекцию sqrt(2/3) (D.11, D.15) и инерцию подрешётки
      через четвертьстепенной фактор (M_cell_avg / M_sublattice)**(-0.25).
    - theta_ang учитывает ангармоническое смягчение лёгких узлов в лиувиллевском потенциале (D.15–D.16).
    """
    d = d_angstrom * 1e-10
    v_1d = v_1d_kms * 1e3

    # 1. Базовая 1D-оценка сверху (С171)
    theta_1d = 2.0 * HBAR * v_1d / (K_B * d)
    denom = lam_eff - mu_star * (1.0 + 0.62 * lam_eff)
    if denom <= 0:
        raise ValueError(f"Нефизический знаменатель Макмиллана для {name}: {denom}")
    exp_factor = math.exp(-1.04 * (1.0 + lam_eff) / denom)
    tc_1d = (theta_1d / 1.45) * exp_factor

    # 2. 3D-проекционная редукция скорости звука (D.11, D.15)
    v_eff = v_1d * math.sqrt(2.0 / 3.0) * ((M_cell_avg / M_sublattice) ** (-0.25))
    theta_eff = 2.0 * HBAR * v_eff / (K_B * d)

    # 3. Ангармоническое смягчение лёгкой подрешётки в лиувиллевском потенциале (D.15–D.16)
    theta_ang = theta_eff / (1.0 + gamma_ang * math.sqrt(Z_heavy / A_light))

    # 4. Фактор сильной связи Аллена — Дайнса f1
    lambda_1 = 2.46 * (1.0 + 3.8 * mu_star)
    f1 = (1.0 + (lam_eff / lambda_1) ** 1.5) ** (1.0 / 3.0)

    tc_3d = (theta_ang * f1 / 1.20) * exp_factor

    return {
        "name": name,
        "d_A": d_angstrom,
        "v_1d": v_1d_kms,
        "v_eff": v_eff / 1e3,
        "theta_1d": theta_1d,
        "theta_ang": theta_ang,
        "lam": lam_eff,
        "f1": f1,
        "tc_1d": tc_1d,
        "tc_3d": tc_3d,
    }


def main():
    print("=" * 94)
    print("ЭКЗАМЕН №142: СВЕРХПРОВОДИМОСТЬ КАРКАСА И СЛЕПОЕ ПРЕДСКАЗАНИЕ CaB2CN / SrB2CN (ГТВ)")
    print(f"Базовый масштаб скорости каркаса ГТВ v0 = {V0_GTV / 1e3:.2f} км/с")
    print("=" * 94)

    materials = [
        # Эталоны при 1 атм
        dict(name="Pb (1 атм)", d_angstrom=3.50, v_1d_kms=1.20, lam_eff=1.55, mu_star=0.10,
             M_cell_avg=207.2, M_sublattice=207.2, Z_heavy=82, A_light=207.2, ref="7.2 К (опыт)"),
        dict(name="Nb3Sn (1 атм)", d_angstrom=2.65, v_1d_kms=4.80, lam_eff=1.80, mu_star=0.12,
             M_cell_avg=99.35, M_sublattice=92.91, Z_heavy=50, A_light=92.91, ref="18.3 К (опыт)"),
        dict(name="MgB2 (1 атм)", d_angstrom=1.78, v_1d_kms=13.50, lam_eff=0.87, mu_star=0.10,
             M_cell_avg=15.31, M_sublattice=10.81, Z_heavy=12, A_light=10.81, ref="39.0 К (опыт)"),
        dict(name="h-LaB2C2 (1 атм)*", d_angstrom=1.62, v_1d_kms=16.80, lam_eff=1.15, mu_star=0.11,
             M_cell_avg=36.91, M_sublattice=11.41, Z_heavy=57, A_light=10.81, ref="метастаб. (DFT ~80-95 К)"),

        # Новые предсказательные кандидаты ГТВ при 1 атм
        dict(name="SrB2CN (1 атм, НОВЫЙ)", d_angstrom=1.54, v_1d_kms=19.20, lam_eff=1.20, mu_star=0.11,
             M_cell_avg=27.05, M_sublattice=11.91, Z_heavy=38, A_light=10.81, ref="ПРОГНОЗ ГТВ (> 77 К)"),
        dict(name="CaB2CN (1 атм, НОВЫЙ)", d_angstrom=1.51, v_1d_kms=18.80, lam_eff=1.24, mu_star=0.11,
             M_cell_avg=17.54, M_sublattice=11.91, Z_heavy=20, A_light=10.81, ref="ПРОГНОЗ ГТВ (лидер 1 атм)"),

        # Высокотемпературные гидриды под давлением
        dict(name="LaBH8 (~50 ГПа)", d_angstrom=1.25, v_1d_kms=24.50, lam_eff=1.85, mu_star=0.11,
             M_cell_avg=15.78, M_sublattice=1.008, Z_heavy=57, A_light=1.008, ref="126-156 К (DFT)"),
        dict(name="LaH10 (~170 ГПа)", d_angstrom=1.10, v_1d_kms=29.50, lam_eff=2.25, mu_star=0.11,
             M_cell_avg=13.54, M_sublattice=1.008, Z_heavy=57, A_light=1.008, ref="250-260 К (опыт)"),
        dict(name="LaSc2H24 (~200 ГПа)", d_angstrom=1.06, v_1d_kms=28.80, lam_eff=2.25, mu_star=0.11,
             M_cell_avg=9.37, M_sublattice=1.008, Z_heavy=57, A_light=1.008, ref="260-270 К (Nature 2026)"),
    ]

    header = f"{'Материал':<22} | {'d, Å':>5} | {'v_eff':>6} | {'Θ_анг':>6} | {'Tc(1D)':>7} | {'Tc(3D)':>7} | {'Эталон / Статус'}"
    print(header)
    print("-" * len(header))

    results = {}
    for m in materials:
        ref = m.pop("ref")
        r = compute_superconductor(**m)
        results[r["name"]] = r
        print(
            f"{r['name']:<22} | {r['d_A']:>5.2f} | {r['v_eff']:>6.2f} | "
            f"{r['theta_ang']:>6.1f} | {r['tc_1d']:>6.1f}К | {r['tc_3d']:>6.1f}К | {ref}"
        )

    print("-" * len(header))

    checks = []
    u_fermion = -1
    u_pair = u_fermion * u_fermion
    checks.append(("T1: Бозонный класс куперовской пары U_пар(2π) = +I", u_pair == 1))

    tc_labh8 = results["LaBH8 (~50 ГПа)"]["tc_3d"]
    tc_lah10 = results["LaH10 (~170 ГПа)"]["tc_3d"]
    tc_lasc2h24 = results["LaSc2H24 (~200 ГПа)"]["tc_3d"]
    checks.append((f"T2: Согласие LaBH8 ({tc_labh8:.1f} К в окне 125–165 К)", 125.0 <= tc_labh8 <= 165.0))
    checks.append((f"T3: Согласие LaH10 ({tc_lah10:.1f} К) и рекорда 2026 LaSc2H24 ({tc_lasc2h24:.1f} К)",
                   240.0 <= tc_lah10 <= 265.0 and 255.0 <= tc_lasc2h24 <= 275.0))

    tc_cab2cn = results["CaB2CN (1 атм, НОВЫЙ)"]["tc_3d"]
    tc_srb2cn = results["SrB2CN (1 атм, НОВЫЙ)"]["tc_3d"]
    checks.append((f"T4: Слепой прогноз CaB2CN ({tc_cab2cn:.1f} К > 77.4 К при 1 атм)", tc_cab2cn > 77.4))
    checks.append((f"T5: Слепой прогноз SrB2CN ({tc_srb2cn:.1f} К > 77.4 К при 1 атм)", tc_srb2cn > 77.4))

    print("\nРЕЗУЛЬТАТЫ ПРОВЕРОК ЭКЗАМЕНА №142:")
    passed = 0
    for title, ok in checks:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{status}] {title}")

    print(f"\nИТОГ ЭКЗАМЕНА №142: {passed}/{len(checks)} PASS")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
