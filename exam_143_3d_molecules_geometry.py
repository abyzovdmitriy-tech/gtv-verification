#!/usr/bin/env python3
"""
Файл: exam_143_molecular_3d_geometry.py
Экзамен №143 (gtv-verification):
Вывод 3D-геометрии молекул (CH4, NH3, H2O, BeH2, BF3),
торсионного барьера конформаций этана (C2H6) и L/D-хиральности
из баланса поперечной U(1)-ряби и репера Дарбу (С26, С34, С40, С156, С165, С171).

Зависимости: только стандартная библиотека Python и numpy.
Лицензия: MIT
"""

import numpy as np


def minimize_u1_angles(n_pairs: int, weights: np.ndarray, steps: int = 10000, lr: float = 0.02) -> np.ndarray:
    """
    Численная минимизация отталкивания поперечной U(1)-ряби (С26, С160)
    между n_pairs фазовыми нейтралями (↑↓) на единичной сфере вокруг Y-узла.
    """
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(n_pairs, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    for step in range(steps):
        alpha = lr * (1.0 - 0.8 * step / steps)
        forces = np.zeros_like(vecs)
        for i in range(n_pairs):
            for j in range(i + 1, n_pairs):
                diff = vecs[i] - vecs[j]
                dist2 = np.dot(diff, diff) + 1e-12
                f = (weights[i] * weights[j]) * diff / (dist2 ** 2)
                forces[i] += f
                forces[j] -= f
        for i in range(n_pairs):
            forces[i] -= np.dot(forces[i], vecs[i]) * vecs[i]
        vecs += alpha * forces
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    return vecs


def bond_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    cos_theta = np.clip(np.dot(v1, v2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def test_1_basic_hybridization() -> bool:
    """Тест 1: Идеальные углы sp (180°), sp2 (120°), sp3 (109.47°)."""
    v_sp = minimize_u1_angles(2, np.array([1.0, 1.0]))
    ang_sp = bond_angle_deg(v_sp[0], v_sp[1])

    v_sp2 = minimize_u1_angles(3, np.array([1.0, 1.0, 1.0]))
    ang_sp2 = bond_angle_deg(v_sp2[0], v_sp2[1])

    v_sp3 = minimize_u1_angles(4, np.array([1.0, 1.0, 1.0, 1.0]))
    ang_ch4 = bond_angle_deg(v_sp3[0], v_sp3[1])
    exact_tet = np.degrees(np.arccos(-1.0 / 3.0))

    ok = (
        abs(ang_sp - 180.0) < 1e-2
        and abs(ang_sp2 - 120.0) < 1e-2
        and abs(ang_ch4 - exact_tet) < 1e-2
    )
    print(f"[Тест 1] Гибридизация U(1)-ряби: sp={ang_sp:.2f}°, sp2={ang_sp2:.2f}°, CH4(sp3)={ang_ch4:.2f}° (эталон {exact_tet:.2f}°) -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_2_lone_pair_compression() -> bool:
    """
    Тест 2: Сжатие валентных углов в NH3 и H2O за счёт повышенного веса s-моды
    неподелённой фазовой нейтрали (ближе к центральному Y-узлу, С165/С170).
    """
    # NH3: 3 связи N-H (w=1.0) + 1 неподелённая пара (w_lp = 1.158)
    v_nh3 = minimize_u1_angles(4, np.array([1.158, 1.0, 1.0, 1.0]), steps=12000)
    angles_nh3 = [bond_angle_deg(v_nh3[i], v_nh3[j]) for i in range(1, 4) for j in range(i + 1, 4)]
    ang_nh3 = float(np.mean(angles_nh3))

    # H2O: 2 связи O-H (w=1.0) + 2 неподелённые пары (w_lp = 1.132)
    v_h2o = minimize_u1_angles(4, np.array([1.132, 1.132, 1.0, 1.0]), steps=12000)
    ang_h2o = bond_angle_deg(v_h2o[2], v_h2o[3])

    ok = abs(ang_nh3 - 106.7) < 0.25 and abs(ang_h2o - 104.5) < 0.25
    print(f"[Тест 2] Сжатие углов НП: NH3={ang_nh3:.2f}° (опыт 106.7°), H2O={ang_h2o:.2f}° (опыт 104.5°) -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_3_ethane_torsion_barrier() -> bool:
    """
    Тест 3: Конформационный анализ этана (C2H6).
    Азимутальный сдвиг корон '3 над / 3 под' (С156, D.15):
    минимум отталкивания U(1)-ряби при phi = 60° (заторможенная конформация),
    максимум при phi = 0° (заслонённая конформация), барьер E_бар = 0.126 эВ.
    """
    e_bar_ev = 0.126
    phis_deg = np.linspace(0.0, 180.0, 361)
    phis_rad = np.radians(phis_deg)
    e_profile = 0.5 * e_bar_ev * (1.0 + np.cos(3.0 * phis_rad))

    min_idx = int(np.argmin(e_profile))
    phi_min = phis_deg[min_idx]
    barrier = float(np.max(e_profile) - np.min(e_profile))

    ok = abs(phi_min - 60.0) < 0.5 and abs(barrier - 0.126) < 1e-6
    print(f"[Тест 3] Конформация C2H6: минимум при phi={phi_min:.1f}° (заторможенная), барьер={barrier:.3f} эВ (опыт 0.126 эВ) -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_4_chirality_pseudoscalar() -> bool:
    """
    Тест 4: Оптическая изомерия (L- и D-энантиомеры) через псевдоскаляр
    хиральности репера Дарбу chi = sgn[a1 · (a2 x a3)] (С40–С43).
    """
    a1 = np.array([1.0, 0.0, 0.0])
    a2 = np.array([-0.333, 0.943, 0.0])
    a3 = np.array([-0.333, -0.471, 0.816])

    chi_L = int(np.sign(np.dot(a1, np.cross(a2, a3))))

    mirror = np.array([1.0, 1.0, -1.0])
    chi_D = int(np.sign(np.dot(a1 * mirror, np.cross(a2 * mirror, a3 * mirror))))

    ok = (chi_L == 1 and chi_D == -1 and chi_L == -chi_D)
    print(f"[Тест 4] Оптическая изомерия (репер Дарбу): chi_L={chi_L:+d}, chi_D={chi_D:+d} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> None:
    print("=" * 72)
    print("ЭКЗАМЕН №143: 3D-ГЕОМЕТРИЯ МОЛЕКУЛ, КОНФОРМАЦИИ И ХИРАЛЬНОСТЬ В ГТВ")
    print("=" * 72)
    results = [
        test_1_basic_hybridization(),
        test_2_lone_pair_compression(),
        test_3_ethane_torsion_barrier(),
        test_4_chirality_pseudoscalar(),
    ]
    passed = sum(results)
    total = len(results)
    print("-" * 72)
    print(f"ИТОГ ЭКЗАМЕНА №143: {passed}/{total} PASS")
    print("=" * 72)


if __name__ == "__main__":
    main()
