# -*- coding: utf-8 -*-
"""
gtv_selfattraction_35.py — верификация реестра v68 (примечание к С24; экзамен №107).
Происхождение фактора 6/5 (3/5): континуальный предел решёточной самосвязи зацепа.
Протокол без свободных параметров:
  - решётка: FCC = целочисленные узлы с чётной суммой координат (плотность 1/2 на куб,
    расстояние между соседями sqrt(2), кубические единицы);
  - самосвязь кластера: U = sum_{i<j} 1/r_ij (кулоновское ядро, куб. ед.);
  - нормировка по второму моменту: R = r_rms * sqrt(5/3)
    (для однородной сферы r_rms^2 = (3/5)R^2, радиус восстанавливается однозначно);
  - форма-фактор: f = U * R / M^2.
Континуальные цели: сфера f -> 3/5 = 0.6; диск f -> 8/(3*pi) = 0.848826.
Корпусные числа: f(13) = 0.4502; f(19) = 0.4873; f(1061) = 0.5917.
34-е отсечение: кандидат "3/5 = 12/20" срезан (0.4873 против 0.6000, промах 18.8%).
"""
import numpy as np

def fcc_nodes(R):
    n = int(np.ceil(R)); pts = []
    for x in range(-n, n+1):
        for y in range(-n, n+1):
            for z in range(-n, n+1):
                if (x+y+z) % 2: continue
                if x*x + y*y + z*z <= R*R: pts.append((x, y, z))
    return np.array(pts, float)

def hex_nodes(R):
    n = int(np.ceil(R)); pts = []
    for x in range(-n, n+1):
        for y in range(-n, n+1):
            X, Y = x + 0.5*y, (np.sqrt(3)/2)*y
            if X*X + Y*Y <= R*R: pts.append((X, Y))
    return np.array(pts, float)

def coulomb_U(P):
    d2 = ((P[:, None, :] - P[None, :, :])**2).sum(-1)
    iu = np.triu_indices(len(P), 1)
    return float((1.0/np.sqrt(d2[iu])).sum())

def shape_factor(P):
    M = len(P); U = coulomb_U(P)
    rrms = np.sqrt(((P**2).sum(1)).mean())
    if P.shape[1] == 2: R = rrms*np.sqrt(2.0)      # диск: r_rms^2 = R^2/2
    else:               R = rrms*np.sqrt(5.0/3.0)  # сфера: r_rms^2 = (3/5)R^2
    return U*R/M**2, M, U

if __name__ == "__main__":
    print("3D: ГЦК-кластеры, нормировка по второму моменту (цель 3/5 = 0.6)")
    for Rmax in [1.9, 2.1, 2.5, 3.05, 4.05, 6.05, 8.05]:
        f, M, U = shape_factor(fcc_nodes(Rmax))
        print(f"  R={Rmax:5.2f}  N={M:5d}  U={U:11.4f}  f={f:.4f}")
    print("2D: гексагональные кластеры, R = r_rms*sqrt(2) (цель 8/(3pi) = %.6f)" % (8/(3*np.pi)))
    for Rmax in [1.2, 2.2, 3.2, 4.2, 5.2, 7.2]:
        f, M, U = shape_factor(hex_nodes(Rmax))
        print(f"  R={Rmax:5.2f}  N={M:5d}  f={f:.4f}")
    f19, _, _ = shape_factor(fcc_nodes(2.1))
    print(f"\n34-е отсечение: f(19) = {f19:.4f} против кандидата 12/20 = 0.6000 "
          f"(промах {abs(0.6-f19)/0.6*100:.1f}%) -> срезано")
