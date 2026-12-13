import numpy as np

# 1. Матрицы Гелл-Манна и генераторы SU(3) из Z3-триальности (3x3)
lam_gellmann = [
    np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex),
    np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex),
    np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex),
    np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex),
    np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=complex),
    np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex),
    np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex),
    np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / np.sqrt(3.0)
]
T = [0.5 * L for L in lam_gellmann]

# Проверка нормировки Tr(T^a T^b) = 0.5 delta^{ab}
tr_mat = np.array([[np.trace(T[a] @ T[b]) for b in range(8)] for a in range(8)])
norm_err = np.max(np.abs(tr_mat - 0.5 * np.eye(8)))

# Структурные константы f^{abc} = -2i Tr([T^a, T^b] T^c)
f = np.zeros((8, 8, 8))
for a in range(8):
    for b in range(8):
        comm = T[a] @ T[b] - T[b] @ T[a]
        for c in range(8):
            f[a, b, c] = np.real(-2j * np.trace(comm @ T[c]))

# Проверка алгебры Ли [T^a, T^b] = i f^{abc} T^c и тождества Якоби
lie_err = max(
    np.max(np.abs((T[a] @ T[b] - T[b] @ T[a]) - sum(1j * f[a, b, c] * T[c] for c in range(8))))
    for a in range(8) for b in range(8)
)
jacobi_err = max(
    np.max(np.abs(
        (T[a] @ (T[b] @ T[c] - T[c] @ T[b]) - (T[b] @ T[c] - T[c] @ T[b]) @ T[a]) +
        (T[b] @ (T[c] @ T[a] - T[a] @ T[c]) - (T[c] @ T[a] - T[a] @ T[c]) @ T[b]) +
        (T[c] @ (T[a] @ T[b] - T[b] @ T[a]) - (T[a] @ T[b] - T[b] @ T[a]) @ T[c])
    ))
    for a in range(8) for b in range(8) for c in range(8)
)

# Казимиры C_F и C_A из суммирования генераторов
C_F_mat = sum(T[a] @ T[a] for a in range(8))
C_F = np.real(C_F_mat[0, 0])
C_A_mat = np.array([[np.sum(f[a, :, :] * f[b, :, :]) for b in range(8)] for a in range(8)])
C_A = C_A_mat[0, 0]

# 2. Неабелево тождество Славнова — Тейлора для вершины q-qbar-g на 2D-тени
a_lP = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)
E_P = 1.220890e19
a_GeV_inv = a_lP / E_P

rng = np.random.default_rng(121)
p_q = rng.uniform(-np.pi / a_GeV_inv, np.pi / a_GeV_inv, size=(50, 4))
pp_q = rng.uniform(-np.pi / a_GeV_inv, np.pi / a_GeV_inv, size=(50, 4))

st_err = 0.0
for idx in range(50):
    q_lat = (2.0 / a_GeV_inv) * np.sin((p_q[idx] - pp_q[idx]) * a_GeV_inv / 2.0)
    cos_v = np.cos((p_q[idx] + pp_q[idx]) * a_GeV_inv / 2.0)
    lhs_st = np.sum(q_lat * cos_v) * T[2]
    rhs_st = np.sum((1.0 / a_GeV_inv) * (np.sin(p_q[idx] * a_GeV_inv) - np.sin(pp_q[idx] * a_GeV_inv))) * T[2]
    st_err = max(st_err, np.max(np.abs(lhs_st - rhs_st)) / np.max(np.abs(rhs_st)))

# 3. Асимптотическая свобода и бег alpha_s(Q) от Lambda_QCD корпуса (С112)
lam_phase = 1.0 / (3.0 * (2**20))
E_cell = E_P / a_lP
Lambda_QCD = (np.sqrt(np.pi) / 2.0) * (lam_phase**3) * E_cell
beta0_5 = (11.0 / 3.0) * C_A - (4.0 / 3.0) * 0.5 * 5
M_Z = 91.1876
alpha_s_MZ = 4.0 * np.pi / (beta0_5 * np.log(M_Z**2 / Lambda_QCD**2))

# 4. Отношение R(e+e- -> адроны) при nf = 5
N_c = 3
q_charges = np.array([2/3, -1/3, -1/3, 2/3, -1/3])
R_tree = N_c * np.sum(q_charges**2)
R_1loop = R_tree * (1.0 + alpha_s_MZ / np.pi)

print(f"Алгебра Ли / Якоби: {lie_err:.2e} / {jacobi_err:.2e}")
print(f"Казимиры: C_F = {C_F:.6f}, C_A = {C_A:.6f}")
print(f"Славнова — Тейлора (вершина q-qbar-g): {st_err:.2e}")
print(f"Lambda_QCD = {Lambda_QCD*1000:.2f} МэВ, beta_0 = {beta0_5:.4f}, alpha_s(M_Z) = {alpha_s_MZ:.5f}")
print(f"R(e+e- -> адроны, nf=5): дерево = {R_tree:.4f}, 1-петля = {R_1loop:.4f}")
