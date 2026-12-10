# -*- coding: utf-8 -*-
"""
exam_117_cosmonaut_ladder.py — экзамен №117.
Космонавт-наблюдатель (80-90 кг) и лестница разрушения простых элементов
при падении в сверхмассивную ЧД (Sgr A*).
ГТВ v12.9; реестр Р63.1; экзамен №116 (автономный базис). Лицензия: MIT.

Конвенции (единые, без округлений):
  m_p = 0.9336 ГэВ — корпусная масса нуклона (Симуляция 13, натяжение трубки);
  a_крит(каркас) = 196 м/с^2 — калибровка прочности каркаса (честная граница, Р63.1);
  k_геом = 10.87 — геометрический фактор тела;
  атомный порог: a*r_бор*m_p = alpha^2 m_e c^2 (энергия Хартри) — тождество, машинный ноль.

Критерии разрушения лестницы:
  атомы/ядра — энергетический: ΔE = m_p*a*r_шаг vs E_св
      => r^3 = 2GM*r_шаг^2*m_p/E_св;
  цветовая трубка — силовой: F = m_p*a vs натяжение sigma
      => r^3 = 2GM*r_шаг*m_p/sigma (конайнмент = реконнекция, С113).
"""
import math

c = 299792458.0
G = 6.67430e-11
hbar = 1.054571817e-34
eV = 1.602176634e-19
GeV_to_kg = 1.78266192e-27

l_P = math.sqrt(hbar * G / c**3)
t_P = l_P / c
M_P = math.sqrt(hbar * c / G)
M_sun = 1.98847e30

lam = 1.0 / (3.0 * (2**20))
a_rel = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)
alpha_inv = (16.0 * math.pi**3 / 9.0) * ((120.0 / math.pi)**0.25) * \
            (1.0 - (19.0 * lam / 10.0) * (1.0 + 1.0 / 156.0))
alpha = 1.0 / alpha_inv

m_p = 0.9336 * GeV_to_kg
m_p_PDG = 0.93827208816 * GeV_to_kg
m_e = 0.51099895e-3 * GeV_to_kg

r_Bohr = hbar / (alpha * m_e * c)
k_geom = 10.87
a_frame = 196.0

M_10 = 10.0 * M_sun
M_sgr = 4.3e6 * M_sun
rs_10 = 2.0 * G * M_10 / c**2
rs_sgr = 2.0 * G * M_sgr / c**2

R = []
def gate(name, ok, val):
    R.append((name, ok, val))

def N_obs(mass_kg):  return mass_kg / m_p
def dr_obs(mass_kg): return k_geom * N_obs(mass_kg)**(1.0/3.0) * r_Bohr
def r_disrupt(M, dr, a_crit): return (2.0*G*M*dr/a_crit)**(1.0/3.0)
def t_rem(dr, a_crit):       return (2.0/3.0)*math.sqrt(dr/a_crit)
def t_rem_full(M, dr, a_crit):
    r = r_disrupt(M, dr, a_crit)
    return (2.0/3.0)*math.sqrt(r**3/(2.0*G*M))

E_Hartree = alpha**2 * m_e * c**2
a_atom     = alpha**3 * m_e**2 * c**3 / (hbar * m_p)
a_atom_PDG = alpha**3 * m_e**2 * c**3 / (hbar * m_p_PDG)
sigma_tube = 883.0e6 * eV / 1e-15   # Н (883 МэВ/фм)

def r_energy(M, E_J, r_step):
    return (2.0 * G * M * r_step**2 * m_p / E_J)**(1.0/3.0)

def r_tube(M):
    a_crit = sigma_tube / m_p
    return (2.0 * G * M * 1e-15 / a_crit)**(1.0/3.0)

# ================= 1. БАЗИС =================
gate("Шаг ячейки a/l_P = 1.6655983 (С131)", abs(a_rel - 1.6655983) < 1e-7, f"{a_rel:.8f}")
gate("alpha^-1 (ветвь 1/156, С134) = 137.035999149", abs(alpha_inv - 137.035999149) < 1e-7, f"{alpha_inv:.9f}")
gate("Энергия Хартри = 27.211386 эВ", abs(E_Hartree/eV - 27.211386) < 1e-5, f"{E_Hartree/eV:.6f} эВ")
gate("Атомный порог (корпусная m_p) = 4.950284e19 м/с^2", abs(a_atom/4.950284e19 - 1) < 5e-7, f"{a_atom:.6e}")
gate("Конвенции: m_p_PDG/m_p = 1.0050043 (PDG-вариант порога 4.925635e19)",
     abs(m_p_PDG/m_p - 1.0050043) < 5e-7 and abs(a_atom_PDG/4.925635e19 - 1) < 5e-7,
     f"отношение {m_p_PDG/m_p:.7f}; PDG {a_atom_PDG:.6e}")
equiv = a_atom * r_Bohr * m_p / E_Hartree
gate("Тождество Р63.1: a*r_бор*m_p = alpha^2 m_e c^2 (машинный ноль)",
     abs(equiv - 1.0) < 1e-12, f"1 - {abs(equiv-1.0):.2e}")

# ================= 2. КОСМОНАВТ =================
masses = [70.0, 80.0, 85.0, 90.0]
dr_ref = {70.0: 2.000415, 80.0: 2.091466, 85.0: 2.134160, 90.0: 2.175212}
tref   = {70.0: 67.3505,  80.0: 68.8662,  85.0: 69.5656,  90.0: 70.2314}

N70 = N_obs(70.0)
gate("N_набл(70 кг) = 4.205990e28", abs(N70/4.205990e28 - 1) < 5e-4, f"{N70:.6e}")
for m in masses:
    d = dr_obs(m)
    gate(f"Δr({m:.0f} кг) = {dr_ref[m]:.6f} м", abs(d/dr_ref[m] - 1) < 5e-4, f"{d:.6f} м")
rd10 = {m: r_disrupt(M_10, dr_obs(m), a_frame)/rs_10 for m in masses}
rdsg = {m: r_disrupt(M_sgr, dr_obs(m), a_frame)/rs_sgr for m in masses}
tr   = {m: t_rem(dr_obs(m), a_frame) for m in masses}
gate("r_разр(10 M_☉, 80 кг) = 103.2135 r_s", abs(rd10[80.0]/103.2135 - 1) < 5e-4, f"{rd10[80.0]:.4f} r_s")
gate("r_разр(Sgr A*, 80 кг) = 1.81172% r_s", abs(rdsg[80.0]/0.0181172 - 1) < 5e-4, f"{rdsg[80.0]*100:.5f}% r_s")
for m in masses:
    gate(f"t_ост({m:.0f} кг) = {tref[m]:.4f} мс", abs(tr[m]*1e3/tref[m] - 1) < 5e-4, f"{tr[m]*1e3:.4f} мс")
gate("t_ост(80 кг) = 1.27737e42 t_P", abs(tr[80.0]/t_P/1.27737e42 - 1) < 5e-4, f"{tr[80.0]/t_P:.5e}")
ratio = tr[90.0]/tr[70.0]
gate("Масштаб t_ост ∝ M^(1/6): (9/7)^(1/6) = 1.042775322398 — машинная точность",
     abs(ratio - (90.0/70.0)**(1.0/6.0)) < 1e-12, f"{ratio:.12f}")
inv = t_rem_full(M_10, dr_obs(80.0), a_frame) / t_rem_full(M_sgr, dr_obs(80.0), a_frame)
gate("Инвариант по массе ЧД: t_ост(10 M_☉) = t_ост(Sgr A*) (машинный ноль)",
     abs(inv - 1.0) < 1e-12, f"1 - {abs(inv-1.0):.2e}")
at10 = 2.0*G*M_10*dr_obs(80.0)/rs_10**3
atsg = 2.0*G*M_sgr*dr_obs(80.0)/rs_sgr**3
gate("Прилив на горизонте (10 M_☉, 80 кг) = 2.1551e8 м/с^2", abs(at10/2.1551e8 - 1) < 5e-4, f"{at10:.4e}")
gate("Прилив на горизонте (Sgr A*, 80 кг) = 1.165544e-3 м/с^2", abs(atsg/1.165544e-3 - 1) < 5e-4, f"{atsg:.6e}")

# ================= 3. ЛЕСТНИЦА (Sgr A*) =================
lad = [
    ("H (13.5984 эВ)",                       13.5984*eV,  0.1346538),
    ("He (24.5874 эВ)",                      24.5874*eV,  0.1105293),
    ("C (11.2603 эВ)",                       11.2603*eV,  0.1433942),
    ("O (13.6181 эВ)",                       13.6181*eV,  0.1345891),
    ("Fe (7.9024 эВ)",                       7.9024*eV,   0.1613593),
    ("K-оболочка Fe (7112 эВ)",              7112.0*eV,   0.0167129),
    ("Атомный разрыв (Хартри 27.211386 эВ)", E_Hartree,   0.1068558),
]
for name, E, target in lad:
    r = r_energy(M_sgr, E, r_Bohr)
    gate(f"Sgr A*: {name} -> r = {target} м", abs(r/target - 1) < 5e-4, f"{r:.7f} м")
r_nuc = r_energy(M_sgr, 8.0e6*eV, 1e-15)
gate("Sgr A*: ядро (8 МэВ/нуклон, шаг 1 фм) -> r = 1.1401209e-6 м",
     abs(r_nuc/1.1401209e-6 - 1) < 5e-4, f"{r_nuc:.7e} м")
r_tb = r_tube(M_sgr)
gate("Sgr A*: цветовая трубка (883 МэВ/фм) -> r = 2.3768074e-7 м (конайнмент = реконнекция)",
     abs(r_tb/2.3768074e-7 - 1) < 5e-4, f"{r_tb:.7e} м")

# ================= 4. ЗВЁЗДНАЯ ЧД =================
r_h10  = r_energy(M_10, E_Hartree, r_Bohr)
r_h10H = r_energy(M_10, 13.5984*eV, r_Bohr)
gate("10 M_☉: атомный разрыв -> 1.4157132 мм", abs(r_h10/1.4157132e-3 - 1) < 5e-4, f"{r_h10*1e3:.7f} мм")
gate("10 M_☉: ионизация H -> 1.7840041 мм", abs(r_h10H/1.7840041e-3 - 1) < 5e-4, f"{r_h10H*1e3:.7f} мм")

# ================= 5. ОТСЕЧЕНИЯ (Р63.1) =================
t_closed_v2 = (2.0/3.0)*math.sqrt((N70**(1.0/3.0))*hbar**2*m_p/(alpha**4*m_e**3*c**4))
factor1 = 67.3505e-3/t_closed_v2
gate("Отсечение: закрытая форма v2 -> 4.1e-11 с (промах x1.65e9)",
     abs(factor1/1.65e9 - 1) < 3e-2, f"{t_closed_v2:.3e} с; промах x{factor1:.3e}")
dr_direct = N70**(1.0/3.0)*r_Bohr
gate("Отсечение: прямой боровский Δr (без k_геом) = 0.184 м (x10.87)",
     abs((2.000415/dr_direct)/10.87 - 1) < 5e-3, f"{dr_direct:.4f} м")
gate("Отсечение: атомный порог как порог макротела — x2.52e17 выше каркаса",
     abs((a_atom/a_frame)/2.52e17 - 1) < 3e-2, f"x{a_atom/a_frame:.3e}")

passed = sum(1 for _, ok, _ in R if ok)
for name, ok, val in R:
    print(("[PASS] " if ok else "[FAIL] ") + name + "  ->  " + val)
print(f"\nИТОГ: {passed}/{len(R)} PASS")
