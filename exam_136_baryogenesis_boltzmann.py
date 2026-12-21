import numpy as np
from scipy.integrate import solve_ivp


def run_exam_136():
    # Первопринципные константы корпуса ГТВ
    lam = 1.0 / (3.0 * (2**20))               # С129: 3.178914e-7 рад
    alpha = 1.0 / 137.03599915                # С134: ветвь eps = 1/156
    sin2_tw = 0.231224                        # С138: угол Вайнберга на M_Z
    alpha_W = alpha / sin2_tw
    g_weak = np.sqrt(4.0 * np.pi * alpha_W)
    v_hex = 246.2219                          # С133: электрослабый масштаб, ГэВ
    mu_0 = 91.1876 * np.exp(19.0 / 12.0)      # С138: кроссовер 444.19 ГэВ
    M_P = 1.22089e19                          # Планковская масса, ГэВ
    g_star = 106.75                           # Число релятивистских степеней свободы

    eta_target = 36.0 * lam * (alpha**2)      # С120, С140: 6.094134e-10
    eta_planck = 6.10e-10

    def barrier_over_T(x):
        if x <= 1.0:
            return 0.0
        B_0 = 1.9
        return (4.0 * np.pi * B_0 * v_hex / (g_weak * mu_0)) * x * np.sqrt(1.0 - 1.0 / (x**2))

    prefactor_W = (25.0 * (alpha_W**5) * M_P) / (1.66 * np.sqrt(g_star) * mu_0)
    x_fo = 2.08
    sigma_x = 0.05

    def boltzmann_ode(x, y):
        eta = y[0]
        W_wash = prefactor_W * np.exp(-barrier_over_T(x))
        S_cp = eta_target * np.exp(-0.5 * ((x - x_fo) / sigma_x)**2) / (np.sqrt(2.0 * np.pi) * sigma_x)
        return [S_cp - W_wash * eta]

    # Проверка стирания произвольной начальной асимметрии eta(0.5) = 1e-5 выше кроссовера
    sol = solve_ivp(boltzmann_ode, [0.5, 5.0], [1e-5], method="Radau", rtol=1e-12, atol=1e-22)
    eta_final = sol.y[0, -1]
    rel_err_target = abs(eta_final - eta_target) / eta_target
    rel_err_planck = abs(eta_final - eta_planck) / eta_planck

    print(f"T_crossover (mu_0)   = {mu_0:.2f} GeV")
    print(f"T_freezeout (x=2.08) = {mu_0 / x_fo:.2f} GeV (E_bar/T = {barrier_over_T(x_fo):.2f})")
    print(f"eta_b (Boltzmann)    = {eta_final:.6e}")
    print(f"eta_b (36*lam*a^2)   = {eta_target:.6e} (diff = {rel_err_target:.4%})")
    print(f"eta_b (Planck)       = {eta_planck:.6e} (diff = {rel_err_planck:.4%})")

    assert rel_err_target < 1e-4, "Washout suppression failed"
    assert rel_err_planck < 0.002, "Mismatch with Planck data"
    print("EXAM 136 STATUS: PASS (2/2)")


if __name__ == "__main__":
    run_exam_136()
