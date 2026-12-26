import numpy as np


def upwind_term(grid, phi, u, phi_rb):
    """Старая схема в градиентной форме. Оставлена для совместимости, в 1D не используется."""
    grad = np.empty(grid.n)
    dr0 = grid.r_c[0] - grid.r_face[0]
    grad[0] = (phi[0] - phi_rb) / dr0
    dr = grid.r_c[1:] - grid.r_c[:-1]
    grad[1:] = (phi[1:] - phi[:-1]) / dr
    return -u * grad


def upwind_mass_flux_term(mdot_face, rho, volume, phi, phi_in, phi_out):
    """Конвекция в форме конечных объёмов через массовые потоки на гранях.

    rho V dphi/dt = max(m_i, 0) (phi_{i-1} - phi_i) + max(-m_{i+1}, 0) (phi_{i+1} - phi_i),
    m_i — массовый поток через грань i (кг/с, > 0 наружу). На грани 0 втекает газ
    горелки со значением phi_in, на внешней грани (если поток внутрь) — phi_out.
    Вместе с нулевым диффузионным потоком на горелке это и есть баланс потоков
    m Y_s - 4 pi R^2 rho D dY/dr = m Y_inj (ТЗ п. 5.6, тест V2).
    """
    n = phi.shape[0]
    left = np.empty(n)
    left[0] = phi_in
    left[1:] = phi[:-1]
    right = np.empty(n)
    right[-1] = phi_out
    right[:-1] = phi[1:]

    m_left = mdot_face[:-1]
    m_right = mdot_face[1:]
    flux = np.maximum(m_left, 0.0) * (left - phi) + np.maximum(-m_right, 0.0) * (right - phi)
    return flux / (rho * volume)
