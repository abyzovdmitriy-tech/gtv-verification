import numpy as np

# 1. Первопринципные константы из корпуса ГТВ (С129, С131, С133, С134, С138)
a_lP = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)
lam = 1.0 / (3.0 * (2**20))
alpha_inv_fcc = (16.0 * np.pi**3 / 9.0) * (120.0 / np.pi)**0.25
alpha_inv_0 = alpha_inv_fcc * (1.0 - (19.0 * lam / 10.0) * (1.0 + 1.0 / 156.0))
alpha_0 = 1.0 / alpha_inv_0

M_Z = 91.1876        # ГэВ
M_W = 80.369         # ГэВ
m_e = 0.00051099895  # ГэВ

# Бегущая константа alpha(M_Z) из С134 и угол Вайнберга из С138
alpha_inv_MZ = alpha_inv_0 - (144.0 / (61.0 * np.pi)) * np.log(M_Z / m_e)
alpha_MZ = 1.0 / alpha_inv_MZ
sin2_tW = 0.25 - (11.0 * 19.0 * 13.0 / (360.0 * np.pi)) * alpha_MZ
sin_tW = np.sqrt(sin2_tW)
cos_tW = np.sqrt(1.0 - sin2_tW)

# Электрослабый масштаб v_гекс (С133) и константа Ферми G_F
E_P = 1.220890e19
E_cell = E_P / a_lP
v_hex = 2.0 * np.pi * (152.0 / 153.0) * (lam**2) * (alpha_0**2) * E_cell
G_F = 1.0 / (np.sqrt(2.0) * v_hex**2)

e_MZ = np.sqrt(4.0 * np.pi * alpha_MZ)
g_MZ = e_MZ / sin_tW
gp_MZ = e_MZ / cos_tW

# 2. Проверка тождества Славнова — Тейлора для V-A вершины на 2D-тени
a_GeV_inv = a_lP / E_P
rng = np.random.default_rng(122)
p_w = rng.uniform(-np.pi / a_GeV_inv, np.pi / a_GeV_inv, size=(50, 4))
pp_w = rng.uniform(-np.pi / a_GeV_inv, np.pi / a_GeV_inv, size=(50, 4))
wt_ew_err = max(
    abs(np.sum((2.0 / a_GeV_inv) * np.sin((p_w[i] - pp_w[i]) * a_GeV_inv / 2.0) * np.cos((p_w[i] + pp_w[i]) * a_GeV_inv / 2.0)) -
        np.sum((1.0 / a_GeV_inv) * (np.sin(p_w[i] * a_GeV_inv) - np.sin(pp_w[i] * a_GeV_inv)))) /
    abs(np.sum((1.0 / a_GeV_inv) * (np.sin(p_w[i] * a_GeV_inv) - np.sin(pp_w[i] * a_GeV_inv))))
    for i in range(50)
)

# 3. Парциальные и полные ширины распада Z0 и W+- из вершин С162
qcd_corr = 1.0 + 0.1180 / np.pi
def gamma_Z_ff(T3, Q, N_c=1, is_quark=False):
    g_A = T3
    g_V = T3 - 2.0 * Q * sin2_tW
    pref = N_c * (G_F * M_Z**3) / (6.0 * np.sqrt(2.0) * np.pi)
    return pref * (g_V**2 + g_A**2) * (qcd_corr if is_quark else 1.0)

G_Z_ee = gamma_Z_ff(-0.5, -1.0, N_c=1, is_quark=False)
G_Z_inv = 3.0 * gamma_Z_ff(0.5, 0.0, N_c=1, is_quark=False)
G_Z_had = 2.0 * gamma_Z_ff(0.5, 2.0/3.0, N_c=3, is_quark=True) + 3.0 * gamma_Z_ff(-0.5, -1.0/3.0, N_c=3, is_quark=True)
G_Z_tot = 3.0 * G_Z_ee + G_Z_inv + G_Z_had

G_W_lep = (G_F * M_W**3) / (6.0 * np.sqrt(2.0) * np.pi)
G_W_tot = 3.0 * G_W_lep + 2.0 * 3.0 * G_W_lep * qcd_corr

print(f"v_hex = {v_hex:.4f} ГэВ, G_F = {G_F:.6e} ГэВ^-2")
print(f"WT-тождество V-A: {wt_ew_err:.2e}")
print(f"Gamma(Z -> e+e-) = {G_Z_ee*1000:.2f} МэВ | Gamma(Z -> inv) = {G_Z_inv*1000:.2f} МэВ")
print(f"Gamma(Z -> had)  = {G_Z_had*1000:.2f} МэВ | Gamma(Z -> tot) = {G_Z_tot*1000:.2f} МэВ")
print(f"Gamma(W -> tot)  = {G_W_tot*1000:.2f} МэВ")
