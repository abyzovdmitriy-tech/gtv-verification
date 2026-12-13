import numpy as np
from scipy import integrate

a_lP = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)
lam = 1.0 / (3.0 * (2**20))
alpha_inv_fcc = (16.0 * np.pi**3 / 9.0) * (120.0 / np.pi)**0.25
alpha_inv = alpha_inv_fcc * (1.0 - (19.0 * lam / 10.0) * (1.0 + 1.0 / 156.0))
alpha = 1.0 / alpha_inv

E_P = 1.220890e19
E_cell = E_P / a_lP
a_GeV_inv = a_lP / E_P
m_e = 0.00051099895
E_cut = (4.0 / a_lP) * E_P

rng = np.random.default_rng(42)
p_test = rng.uniform(-np.pi / a_GeV_inv, np.pi / a_GeV_inv, size=(100, 4))
pp_test = rng.uniform(-np.pi / a_GeV_inv, np.pi / a_GeV_inv, size=(100, 4))

lhs_vec = (2.0 / a_GeV_inv) * np.sin((p_test - pp_test) * a_GeV_inv / 2.0) * np.cos((p_test + pp_test) * a_GeV_inv / 2.0)
rhs_vec = (1.0 / a_GeV_inv) * (np.sin(p_test * a_GeV_inv) - np.sin(pp_test * a_GeV_inv))
err_vec = np.max(np.abs(lhs_vec - rhs_vec)) / np.max(np.abs(rhs_vec))

lhs_wilson = np.sum((2.0 / a_GeV_inv) * np.sin((p_test - pp_test) * a_GeV_inv / 2.0) * np.sin((p_test + pp_test) * a_GeV_inv / 2.0), axis=1)
rhs_wilson = np.sum((1.0 / a_GeV_inv) * ((1.0 - np.cos(p_test * a_GeV_inv)) - (1.0 - np.cos(pp_test * a_GeV_inv))), axis=1)
err_wilson = np.max(np.abs(lhs_wilson - rhs_wilson)) / np.max(np.abs(rhs_wilson))

def schwinger_lattice_log(ratio_ma):
    def inner(w):
        if w < 1e-12:
            return 0.0
        M_a = ratio_ma * w
        t_min = np.log(M_a) - 25.0
        t_max = np.log(np.pi)
        def log_integrand(t):
            u = np.exp(t)
            u_lat2 = 4.0 * np.sin(u / 2.0)**2
            return 4.0 * (M_a**2) * (u**4) * (np.cos(u / 2.0)**2) / ((u_lat2 + M_a**2)**3)
        val, _ = integrate.quad(log_integrand, t_min, t_max, epsabs=1e-14, epsrel=1e-12, limit=200)
        return 2.0 * (1.0 - w) * val
    res, _ = integrate.quad(inner, 0.0, 1.0, epsabs=1e-14, epsrel=1e-12, limit=200)
    return res

f_phys = schwinger_lattice_log(m_e * a_GeV_inv)
a_e_gtv = (alpha / (2.0 * np.pi)) * f_phys
a_e_qed = alpha / (2.0 * np.pi)

def sigma_kn_ratio(x):
    t1 = ((1.0 + x) / x**3) * (2.0 * x * (1.0 + x) / (1.0 + 2.0 * x) - np.log(1.0 + 2.0 * x))
    t2 = np.log(1.0 + 2.0 * x) / (2.0 * x)
    t3 = -(1.0 + 3.0 * x) / ((1.0 + 2.0 * x)**2)
    return 0.75 * (t1 + t2 + t3)

print(f"WT-тождество (вектор / Вильсон): {err_vec:.2e} / {err_wilson:.2e}")
print(f"1-петля a_e: ГТВ = {a_e_gtv:.15e}, КЭД = {a_e_qed:.15e}")
for E_gam in [1e-3, 1e4, 0.1 * E_cut]:
    supp = np.cos(E_gam * a_GeV_inv / 2.0)**4 - 1.0
    print(f"Комптон E={E_gam:.2e} ГэВ: sigma/sigma_T={sigma_kn_ratio(E_gam/m_e):.6e}, поправка ГТВ={supp:.3e}")
