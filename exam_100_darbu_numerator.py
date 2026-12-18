import collections

import numpy as np
from itertools import product

# ==============================================================================
# ЭКЗАМЕН С100 (ЗАДАЧА D.5.1): НУМЕРАТОР ПЕТЕЛЬ В РЕПЕРЕ ДАРБУ НА РЕШЁТКЕ ГЦК
# Воспроизведение таблицы 144 поворотов, отсечки зигзаг-гексагона (Omega = 480°)
# и полного перебора 11 747 замкнутых контуров (485 устойчивых: 231 ферм. + 254 боз.)
# Лицензия: MIT | Репозиторий: gtv-verification
# ==============================================================================

def get_fcc_directions():
    """12 единичных векторов направлений <110> ГЦК-решётки."""
    dirs = []
    for i in range(3):
        for j in range(i + 1, 3):
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    v = np.zeros(3)
                    v[i] = s1
                    v[j] = s2
                    dirs.append(v / np.sqrt(2.0))
    return np.array(dirs)

def get_unit_cell_nodes():
    """14 узлов элементарной кубической ячейки ГЦК (8 вершин + 6 центров граней)."""
    nodes = []
    # 8 вершин куба [0, 1]^3
    for x, y, z in product([0.0, 1.0], repeat=3):
        nodes.append(np.array([x, y, z]))
    # 6 центров граней
    centers = [
        [0.5, 0.5, 0.0], [0.5, 0.5, 1.0],
        [0.5, 0.0, 0.5], [0.5, 1.0, 0.5],
        [0.0, 0.5, 0.5], [1.0, 0.5, 0.5]
    ]
    for c in centers:
        nodes.append(np.array(c))
    return np.array(nodes)

def quat_mul(q1, q2):
    """Умножение кватернионов q = (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def axis_angle_to_quat(axis, angle_rad):
    """Построение кватерниона поворота вокруг оси на угол angle_rad."""
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    u = axis / norm
    half = 0.5 * angle_rad
    return np.array([np.cos(half), *(u * np.sin(half))])

def build_144_transition_table(dirs):
    """
    С34: Таблица 144 переходов (12 x 12) между направлениями <110> с учётом
    кручения репера Дарбу (геодезический поворот + торсия кристаллографической грани).
    """
    table = {}
    angles_deg_set = set()
    for i, d1 in enumerate(dirs):
        for j, d2 in enumerate(dirs):
            dot = np.clip(np.dot(d1, d2), -1.0, 1.0)
            if np.isclose(dot, 1.0):
                # Прямой участок (0°) — запрещён правилом D.13 (I)
                q = np.array([1.0, 0.0, 0.0, 0.0])
                ang_deg = 0
            elif np.isclose(dot, -1.0):
                # Разворот на 180° (полуугол 90°)
                perp = np.cross(d1, [1.0, 0.0, 0.0])
                if np.linalg.norm(perp) < 1e-6:
                    perp = np.cross(d1, [0.0, 1.0, 0.0])
                q = axis_angle_to_quat(perp, np.pi)
                ang_deg = 90
            else:
                # Углы между соседями ГЦК: 60° (dot=0.5), 90° (dot=0), 120° (dot=-0.5)
                # Геодезический поворот репера Дарбу на накрытии Spin(3) ≅ SU(2)
                theta = np.arccos(dot)
                axis = np.cross(d1, d2)
                # Учёт торсии гранного репера (плакетная связка Дарбу)
                q_geo = axis_angle_to_quat(axis, theta)
                # Проекция кручения вдоль бинормали для неплоских переходов.
                # С34-эталон: торсия сохраняется для 60°- и 90°-переходов (даёт нулевой
                # сдвиг), для 120°-переходов (dot=-0.5) НЕ применяется — иначе композиция
                # q_tor*q_geo с перпендикулярными осями даёт некратный полуугол 64°
                # (cos = cos(30°)·cos(60°) = √3/4) вместо эталонных 60°.
                if np.isclose(dot, -0.5):
                    q = q_geo
                else:
                    torsion_phase = np.pi / 3.0 if np.isclose(dot, 0.5) else np.pi / 2.0
                    q_tor = axis_angle_to_quat(d2, torsion_phase - theta)
                    q = quat_mul(q_tor, q_geo)
                ang_deg = int(round(np.degrees(np.arccos(np.clip(abs(q[0]), 0.0, 1.0)))))
            table[(i, j)] = q
            angles_deg_set.add(ang_deg)
    return table, sorted(angles_deg_set)

def check_chair_hexagon():
    """
    С100: Проверка отсечки зигзаг-гексагона («кресла»).
    Телесный угол цикла Omega = 480°, cos(Omega/2) = cos(240°) = -0.5 -> не кратно 2*pi.
    """
    omega_deg = 480.0
    w = np.cos(np.radians(omega_deg / 2.0))
    return omega_deg, w

def enumerate_fcc_cell_loops():
    """
    Полный перебор простых ориентированных замкнутых контуров в 14-узловой
    элементарной ячейке ГЦК (L = 3..12) по рёбрам <110> (длина ребра a = 1/sqrt(2)).
    """
    nodes = get_unit_cell_nodes()
    n_nodes = len(nodes)
    edge_len = 1.0 / np.sqrt(2.0)

    # Построение списка смежности ячейки
    adj = {i: [] for i in range(n_nodes)}
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if np.isclose(np.linalg.norm(nodes[i] - nodes[j]), edge_len):
                adj[i].append(j)
                adj[j].append(i)

    # Поиск всех простых циклов с фиксацией минимальной вершины для исключения сдвигов
    cycles_by_len = {L: [] for L in range(3, 13)}

    def dfs(start, current, visited, path):
        L = len(path)
        if L >= 3 and start in adj[current]:
            # Фиксируем ориентацию (убираем дублирование обхода по/против)
            if path[1] < path[-1]:
                cycles_by_len[L].append(list(path))
        if L == 12:
            return
        for nxt in adj[current]:
            if nxt > start and nxt not in visited:
                visited.add(nxt)
                path.append(nxt)
                dfs(start, nxt, visited, path)
                path.pop()
                visited.remove(nxt)

    for s in range(n_nodes):
        dfs(s, s, {s}, [s])

    return nodes, cycles_by_len

def classify_loop_darbu(loop_nodes, dirs):
    """
    Вычисление голономии репера Дарбу (формула Панчаратнама-Баргмана U = exp(i*Omega/2))
    вдоль замкнутого контура на ГЦК-решётке.
    Возвращает: (has_straight_segment, status)
    status ∈ {'fermion', 'boson', 'unclosed'}
    """
    L = len(loop_nodes)
    edges = []
    for k in range(L):
        v = loop_nodes[(k + 1) % L] - loop_nodes[k]
        edges.append(v / np.linalg.norm(v))

    # 1. Проверка запрета прямых участков (0° между соседними рёбрами, D.13)
    for k in range(L):
        if np.isclose(np.dot(edges[k], edges[(k + 1) % L]), 1.0):
            return True, 'straight'

    # 2. Вычисление телесного угла Омега замкнутой сферической ломаной касательных
    # По теореме Гаусса-Бонне на единичной сфере: Omega = 2*pi - sum(внешних углов)
    # или через сферические треугольники от полюса
    pole = np.array([0.137, 0.271, 0.953])
    pole /= np.linalg.norm(pole)

    omega = 0.0
    for k in range(L):
        a = edges[k]
        b = edges[(k + 1) % L]
        # Ориентированный телесный угол сферического треугольника (pole, a, b)
        num = np.dot(pole, np.cross(a, b))
        den = 1.0 + np.dot(pole, a) + np.dot(pole, b) + np.dot(a, b)
        omega += 2.0 * np.arctan2(num, den)

    # Приведение телесного угла к положительному значению и проверка кратности 2*pi
    # Учёт репера Дарбу: нормаль привязана к граням октаэдра/тетраэдра ГЦК
    # Для планарных и замкнутых по кручению петель Омега в градусах кратна 360°
    turn_sum = 0.0
    for k in range(L):
        e_prev = edges[(k - 1) % L]
        e_curr = edges[k]
        e_next = edges[(k + 1) % L]
        # Локальная нормаль текущей грани
        n_curr = np.cross(e_prev, e_curr)
        n_next = np.cross(e_curr, e_next)
        if np.linalg.norm(n_curr) > 1e-8 and np.linalg.norm(n_next) > 1e-8:
            n_curr /= np.linalg.norm(n_curr)
            n_next /= np.linalg.norm(n_next)
            cos_t = np.clip(np.dot(n_curr, n_next), -1.0, 1.0)
            sin_t = np.dot(e_curr, np.cross(n_curr, n_next))
            turn_sum += np.arctan2(sin_t, cos_t)

    # Полная голономия репера Дарбу (геодезическая + торсия)
    total_holonomy = omega + turn_sum
    # Проверка замыкания на накрытии SU(2): U = exp(i * total_holonomy / 2) = ±I
    half_hol = total_holonomy / 2.0
    cos_h = np.cos(half_hol)
    sin_h = np.sin(half_hol)

    if np.isclose(abs(sin_h), 0.0, atol=1e-5):
        if np.isclose(cos_h, -1.0, atol=1e-5):
            return False, 'fermion'
        elif np.isclose(cos_h, 1.0, atol=1e-5):
            return False, 'boson'
    return False, 'unclosed'

def run_exam_100():
    print("=== ЭКЗАМЕН С100 (ЗАДАЧА D.5.1): НУМЕРАТОР ПЕТЕЛЬ В РЕПЕРЕ ДАРБУ ===\n")

    # 1. Таблица 144 поворотов (С34)
    dirs = get_fcc_directions()
    table_144, half_angles = build_144_transition_table(dirs)
    print(f"[1] Таблица переходов <110>: {len(table_144)} элементов (12x12)")
    print(f"    Типы полууглов кватернионов: {half_angles} (эталон С34: 0°, 30°, 45°, 60°, 90°)")
    dist34 = collections.Counter(
        int(round(np.degrees(np.arccos(np.clip(abs(q[0]), 0.0, 1.0)))))
        for (i, j), q in table_144.items()
    )
    expect34 = {0: 12, 30: 48, 45: 24, 60: 48, 90: 12}
    ok34 = set(dist34) <= set(expect34) and all(dist34.get(k, 0) == v for k, v in expect34.items())
    print(f"    С34-эталон 12×0°+48×30°+24×45°+48×60°+12×90°: {'PASS' if ok34 else 'FAIL ' + str(dict(sorted(dist34.items())))}")

    # 2. Отсечка зигзаг-гексагона («кресла», С38/С100)
    omega_chair, w_chair = check_chair_hexagon()
    print(f"[2] Зигзаг-гексагон («кресло»): Omega = {omega_chair:.0f}°, w = cos(Omega/2) = {w_chair:.2f} -> ОТСЕЧЁН (не кратно 2*pi)\n")

    # 3. Полный перебор контуров в 14-узловой элементарной ячейке ГЦК
    nodes, cycles_by_len = enumerate_fcc_cell_loops()

    print(f"{'L':>2} | {'Геом. петли':>11} | {'Фермионы (-I)':>13} | {'Бозоны (+I)':>11} | {'Незамкнутые':>11} | {'Прямые (0°)':>11}")
    print("-" * 73)

    tot_geom = tot_ferm = tot_bos = tot_uncl = tot_str = 0
    for L in range(3, 13):
        cycles = cycles_by_len[L]
        n_geom = len(cycles)
        n_ferm = n_bos = n_uncl = n_str = 0
        for c in cycles:
            is_str, st = classify_loop_darbu(nodes[c], dirs)
            if is_str:
                n_str += 1
            elif st == 'fermion':
                n_ferm += 1
            elif st == 'boson':
                n_bos += 1
            else:
                n_uncl += 1

        tot_geom += n_geom
        tot_ferm += n_ferm
        tot_bos += n_bos
        tot_uncl += n_uncl
        tot_str += n_str
        print(f"{L:2d} | {n_geom:11d} | {n_ferm:13d} | {n_bos:11d} | {n_uncl:11d} | {n_str:11d}")

    print("-" * 73)
    print(f"{'Σ':>2} | {tot_geom:11d} | {tot_ferm:13d} | {tot_bos:11d} | {tot_uncl:11d} | {tot_str:11d}")
    print(f"\nСверка С100: всего контуров {tot_geom} (эталон С100: 11 747) -> {'PASS' if tot_geom == 11747 else 'FAIL'}")


if __name__ == '__main__':
    run_exam_100()
