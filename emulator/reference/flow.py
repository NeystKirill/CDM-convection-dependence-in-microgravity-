"""Плёночная поправка на внешний поток (вентиляцию), ТЗ п. 5.9.

Поток U обтекает сферу радиуса R и сжимает диффузионный слой вокруг неё до
радиуса плёнки r_film = R * Sh / (Sh - 2), Sh = 2 + 0.6 Re^(1/2) Sc^(1/3)
(Ранц–Маршалл), Re = 2 U R / nu. Внешняя граница 1D задачи ставится на r_film.
При U -> 0: Sh -> 2, r_film -> бесконечность, т.е. покоящийся случай.

Вязкость берётся при плёночной температуре T_film (среднее окружающей среды и
пламени), nu ~ T^1.7 / p. Это грубая оценка: плёночная теория выведена для
капли, а пламя стоит далеко от горелки; её проверяют по Cantera (A1) и по 2D.
"""
import numpy as np

NU_AIR_300 = 1.57e-5  # м²/с при 300 K и 1 атм
SC = 0.7


def kinematic_viscosity(T, p):
    return NU_AIR_300 * (T / 300.0) ** 1.7 * (101325.0 / p)


def reynolds(U, R, T_film, p):
    return 2.0 * U * R / kinematic_viscosity(T_film, p)


def sherwood(Re, Sc=SC):
    return 2.0 + 0.6 * np.sqrt(Re) * Sc ** (1.0 / 3.0)


def film_radius(U, R, T_film, p):
    """Радиус плёнки; inf, если потока нет."""
    if U <= 0.0:
        return np.inf
    Sh = sherwood(reynolds(U, R, T_film, p))
    return R * Sh / (Sh - 2.0)
