import numpy as np

# ==============================================================================
# БЛОК 0. ФУНДАМЕНТАЛЬНЫЕ ИНВАРИАНТЫ ЯДРА (С1, С129, С131, С133, С134)
# ==============================================================================
A_0 = (5.0 / 3.0) * (1.0 - 1.0 / 1560.0)  # 1.66560 l_P (равновесный шаг ячейки)
LAMBDA = 1.0 / (3.0 * (2 ** 20))          # 3.1789e-7 рад (фазовый квант)
DELTA_PHI_Q = 6.0 * np.pi * LAMBDA        # 5.992 мкрад (порог запирания)
J_0 = 1.0                                 # Базовая жёсткость связи вакуума

ALPHA_INV_FCC = (16.0 * (np.pi ** 3) / 9.0) * ((120.0 / np.pi) ** 0.25)
ALPHA_INV = ALPHA_INV_FCC * (1.0 - 19.0 * LAMBDA / 10.0)  # 137.0359997
ALPHA = 1.0 / ALPHA_INV

E_PLANCK_GEV = 1.22089e19
E_CELL_GEV = E_PLANCK_GEV / A_0           # ~7.330e18 ГэВ
V_HEX_GEV = 2.0 * np.pi * (152.0 / 153.0) * (LAMBDA ** 2) * (ALPHA ** 2) * E_CELL_GEV  # 246.22 ГэВ


# ==============================================================================
# БЛОК 1. ПОСТРОЕНИЕ 3D-КЛАСТЕРА ГЦК (8x8x8 ЯЧЕЕК = 2048 УЗЛОВ, 12288 СВЯЗЕЙ)
# ==============================================================================
def build_fcc_lattice(L=8):
    basis = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5]
    ])
    coords = []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for b in basis:
                    coords.append([x + b[0], y + b[1], z + b[2]])
    coords = np.array(coords)

    nn_shifts = np.array([
        [0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, 0.5, 0.0], [-0.5, -0.5, 0.0],
        [0.5, 0.0, 0.5], [0.5, 0.0, -0.5], [-0.5, 0.0, 0.5], [-0.5, 0.0, -0.5],
        [0.0, 0.5, 0.5], [0.0, 0.5, -0.5], [0.0, -0.5, 0.5], [0.0, -0.5, -0.5]
    ])

    coord_to_idx = {tuple(np.round(c * 2).astype(int)): i for i, c in enumerate(coords)}
    edges = []

    for i, c in enumerate(coords):
        for shift in nn_shifts:
            neighbor_c = (c + shift) % L
            key = tuple(np.round(neighbor_c * 2).astype(int))
            j = coord_to_idx[key]
            if i < j:
                edges.append((i, j))

    return coords, np.array(edges)


# ==============================================================================
# БЛОК 2. 3D-МЕХАНИКА ЯКОРЕЙ: КОЛОДЕЦ, ЛИНЗИРОВАНИЕ И ПРИТЯЖЕНИЕ НАМОТОК (С1-С4, С125)
# ==============================================================================
def run_3d_anchor_simulation(L=8, ticks=400, dt=0.05):
    coords, edges = build_fcc_lattice(L)
    num_nodes = len(coords)
    num_edges = len(edges)
    center = np.array([L / 2.0, L / 2.0, L / 2.0])

    diff = coords - center
    diff = diff - L * np.round(diff / L)
    r_nodes = np.linalg.norm(diff, axis=1)

    rng = np.random.default_rng(42)
    theta = rng.normal(0.0, 0.02, num_nodes)
    omega = np.zeros(num_nodes)

    # Центральная намотка вещества
    core_mask = r_nodes < 0.8
    shell1_mask = (r_nodes >= 0.8) & (r_nodes < 1.5)
    theta[core_mask] = np.pi
    theta[shell1_mask] = np.pi / 2.0

    J = np.full(num_edges, J_0)
    p_J = np.zeros(num_edges)
    alpha_coupling = 0.015
    k_stiff = 2.5

    idx_i, idx_j = edges[:, 0], edges[:, 1]
    J_history = []

    def compute_forces(th, J_curr):
        d_theta = th[idx_i] - th[idx_j]
        f_edge = J_curr * np.sin(d_theta)
        f_theta = np.zeros(num_nodes)
        np.add.at(f_theta, idx_i, -f_edge)
        np.add.at(f_theta, idx_j, f_edge)
        f_theta[core_mask] = 0.0

        grad_energy = 1.0 - np.cos(d_theta)
        f_J = alpha_coupling * grad_energy - k_stiff * (J_curr - J_0)
        return f_theta, f_J

    f_theta, f_J = compute_forces(theta, J)

    for n in range(ticks):
        omega += 0.5 * dt * f_theta
        p_J += 0.5 * dt * f_J
        theta += dt * omega
        J += dt * p_J
        f_theta, f_J = compute_forces(theta, J)
        omega += 0.5 * dt * f_theta
        p_J += 0.5 * dt * f_J

        if n >= ticks // 2:
            J_history.append(J.copy())

    J_avg = np.mean(J_history, axis=0)
    delta_J = J_avg - J_0
    d_ij = A_0 * np.exp(-delta_J / J_0)

    edge_mid = 0.5 * (coords[idx_i] + coords[idx_j])
    e_diff = edge_mid - center
    e_diff = e_diff - L * np.round(e_diff / L)
    r_edges = np.linalg.norm(e_diff, axis=1)

    return r_edges, delta_J, d_ij


# ==============================================================================
# БЛОК 3. МАРТИНГАЛЬНЫЙ ВЫВОД ПРАВИЛА БОРНА НА ПОРОГЕ DELTA_PHI_Q (С125)
# ==============================================================================
def run_born_martingale(p0=0.70, trials=2000, sigma=0.05):
    rng = np.random.default_rng(123)
    wins_1 = 0
    for _ in range(trials):
        p = p0
        while 1e-4 < p < 1.0 - 1e-4:
            xi = rng.choice([-1.0, 1.0])
            p += sigma * p * (1.0 - p) * xi
            p = np.clip(p, 0.0, 1.0)
        if p >= 0.5:
            wins_1 += 1
    return wins_1 / trials


# ==============================================================================
# БЛОК 4. СУБПЛАНКОВСКИЙ РЕЗОНАТОР U(19) И ОБРАТИМАЯ ДВЕРЬ D_20 (С130)
# ==============================================================================
def run_hexagon_door_d20(ticks=200):
    H = np.zeros((19, 19), dtype=complex)
    for k in range(1, 7):
        H[0, k] = H[k, 0] = 1.0
        H[k, 1 + (k % 6)] = H[1 + (k % 6), k] = 0.8
        H[k, 7 + 2 * (k - 1)] = H[7 + 2 * (k - 1), k] = 0.6
    for m in range(7, 19):
        nxt = 7 + ((m - 7 + 1) % 12)
        H[m, nxt] = H[nxt, m] = 0.5

    eigvals, eigvecs = np.linalg.eigh(H)
    U_zigzag = eigvecs @ np.diag(np.exp(-1j * eigvals * 0.15)) @ eigvecs.conj().T

    psi = np.ones(19, dtype=complex) / np.sqrt(19.0)
    bits = []
    max_norm_err = 0.0

    for _ in range(ticks):
        psi = U_zigzag @ psi
        phi_ext = np.angle(np.sum(psi[7:19])) + np.pi
        bits.append(int(np.floor(phi_ext / np.pi)) % 2)
        phi_rem = phi_ext % np.pi
        psi[7:19] *= np.exp(1j * (phi_rem - phi_ext) / 12.0)
        max_norm_err = max(max_norm_err, abs(np.linalg.norm(psi) - 1.0))

    return np.mean(bits), max_norm_err


# ==============================================================================
# БЛОК 5. СПЕКТР МАСС, МАТРИЦА PMNS И КОСМОЛОГИЯ (С105, С131-С140)
# ==============================================================================
def run_masses_pmns_cosmology():
    # Массы кварков и лептонов
    m_t = V_HEX_GEV / np.sqrt(2.0)
    m_c = m_t * ALPHA
    m_u = m_c * (ALPHA / 4.0) * 1000.0  # МэВ

    m_tau_pdg = 1.77686
    m_b = m_tau_pdg * np.sqrt(6.0)
    m_s = m_b * 3.0 * ALPHA * 1000.0    # МэВ
    m_d = m_s / 20.0                    # МэВ

    # Нейтрино (мэВ)
    m_3 = 2.0 * V_HEX_GEV * (LAMBDA ** 2) * 1e12
    m_2 = (7.0 / 20.0) * V_HEX_GEV * (LAMBDA ** 2) * 1e12
    m_1 = m_2 / 20.0

    # Матрица смешивания H_eff (3x3)
    E0 = 1e3 * LAMBDA
    E1 = 31.0 / 24.0
    E2 = 119.0 / 120.0
    t1 = 19.0 * ALPHA * (152.0 / 153.0)
    t2 = 48.0 / 65.0
    t3 = 3.0 / 65.0
    phase = np.exp(1j * np.pi / 4.0)

    H_eff = np.array([
        [E0, np.sqrt(6.0) * t1, np.sqrt(12.0) * t3 * phase],
        [np.sqrt(6.0) * t1, E1, np.sqrt(2.0) * t2],
        [np.sqrt(12.0) * t3 * np.conj(phase), np.sqrt(2.0) * t2, E2]
    ], dtype=complex)

    evals, U = np.linalg.eigh(H_eff)
    # Упорядочивание по массам и приведение к стандартной параметризации PMNS
    sin2_13 = abs(U[0, 2]) ** 2
    sin2_12 = (abs(U[0, 1]) ** 2) / (1.0 - sin2_13)
    sin2_23 = (abs(U[1, 2]) ** 2) / (1.0 - sin2_13)
    J_cp = np.imag(U[0, 1] * U[1, 2] * np.conj(U[0, 2]) * np.conj(U[1, 1]))

    # Космологические константы
    p_now = 200.0 + 7.0 / 3.0
    N_now = 2.0 ** p_now
    kappa_lambda = np.pi / A_0
    lambda_lP2 = kappa_lambda / (N_now ** 2)
    omega_c_over_b = 397.0 / 74.0
    eta_b = 36.0 * LAMBDA * (ALPHA ** 2)
    A_s = ((1e3 * LAMBDA) ** 2) / 48.0

    return {
        "m_t_GeV": m_t, "m_c_GeV": m_c, "m_u_MeV": m_u,
        "m_b_GeV": m_b, "m_s_MeV": m_s, "m_d_MeV": m_d,
        "m_nu_meV": (m_1, m_2, m_3),
        "PMNS": (sin2_12, sin2_23, sin2_13, J_cp),
        "Cosmo": (N_now, lambda_lP2, omega_c_over_b, eta_b, A_s)
    }


if __name__ == "__main__":
    print("=== 1. 3D-КЛАСТЕР ГЦК: ГРАВИТАЦИОННЫЙ КОЛОДЕЦ ===")
    r_edges, delta_J, d_ij = run_3d_anchor_simulation()
    for r_min, r_max in [(0.5, 1.8), (1.8, 3.0), (3.0, 4.2), (4.2, 5.5)]:
        mask = (r_edges >= r_min) & (r_edges < r_max)
        print(f"r = {np.mean(r_edges[mask]):.2f} l_P | dJ = +{np.mean(delta_J[mask]):.6f} | "
              f"dd = {np.mean(d_ij[mask] - A_0):.6f} l_P")

    print("\n=== 2. ПРАВИЛО БОРНА (МАРТИНГАЛ НА ПОРОГЕ) ===")
    freq_1 = run_born_martingale(p0=0.70, trials=2000)
    print(f"Теория |c_1|^2 = 0.7000 | Симуляция = {freq_1:.4f}")

    print("\n=== 3. РЕЗОНАТОР U(19) И ДВЕРЬ D_20 ===")
    bit_rate, norm_err = run_hexagon_door_d20()
    print(f"Доля единиц: {bit_rate:.4f} | Отклонение унитарности: {norm_err:.2e}")

    print("\n=== 4. СПЕКТР МАСС, PMNS И КОСМОЛОГИЯ ===")
    res = run_masses_pmns_cosmology()
    print(f"Кварки: t={res['m_t_GeV']:.2f} ГэВ, c={res['m_c_GeV']:.3f} ГэВ, u={res['m_u_MeV']:.2f} МэВ | "
          f"b={res['m_b_GeV']:.2f} ГэВ, s={res['m_s_MeV']:.2f} МэВ, d={res['m_d_MeV']:.2f} МэВ")
    print(f"Нейтрино (мэВ): m1={res['m_nu_meV'][0]:.4f}, m2={res['m_nu_meV'][1]:.4f}, m3={res['m_nu_meV'][2]:.2f}")
    print(f"PMNS: sin2_12={res['PMNS'][0]:.4f}, sin2_23={res['PMNS'][1]:.4f}, "
          f"sin2_13={res['PMNS'][2]:.5f}, J_CP={res['PMNS'][3]:.5f}")
    print(f"Космология: N_now={res['Cosmo'][0]:.4e}, Lambda*lP^2={res['Cosmo'][1]:.3e}, "
          f"Omega_c/Omega_b={res['Cosmo'][2]:.4f}, eta_b={res['Cosmo'][3]:.3e}, A_s={res['Cosmo'][4]:.3e}")
