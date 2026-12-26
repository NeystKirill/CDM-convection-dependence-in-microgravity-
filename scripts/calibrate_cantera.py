"""Калибровка уровня 1 по Cantera (ТЗ §9 A1, §5.4).

Генерирует:
  chem/thermo_nasa.py     — коэффициенты NASA-7 (M1, этот запуск)
  chem/kinetics2step.py   — константы 2-шаговой кинетики (M6, появится позже)

Cantera — только dev-зависимость калибровки, решатель во время прогона её не
импортирует (см. docs/CALIBRATION.md).

Запуск: python scripts/calibrate_cantera.py --thermo
"""
import argparse
import datetime
from pathlib import Path

import cantera as ct

SPECIES = ["CH4", "C2H4", "O2", "CO", "CO2", "H2O", "N2"]
REPO_ROOT = Path(__file__).resolve().parent.parent


def export_thermo_nasa(out_path: Path) -> None:
    """NASA-7 (low/high T, переключение на T_mid) + молярные массы, из GRI-Mech 3.0."""
    gas = ct.Solution("gri30.yaml")

    lines = [
        '"""NASA-7 коэффициенты термодинамики (cp, h) для уровня 1.',
        "",
        f"Сгенерировано {datetime.date.today().isoformat()} скриптом",
        "scripts/calibrate_cantera.py --thermo из gri30.yaml (GRI-Mech 3.0, Cantera).",
        "Стандартная форма NASA-7:",
        "  cp/R = a1 + a2 T + a3 T^2 + a4 T^3 + a5 T^4",
        "  h/(RT) = a1 + a2 T/2 + a3 T^2/3 + a4 T^3/4 + a5 T^4/5 + a6/T",
        "cp_k(T), h_k(T) ниже возвращают массовые величины (Дж/(кг*К), Дж/кг).",
        "Регенерировать: python scripts/calibrate_cantera.py --thermo",
        '"""',
        "import numpy as np",
        "",
        "R_GAS = 8.314462618  # Дж/(моль*К)",
        "",
        "# M, T_mid, coeffs_low (7), coeffs_high (7)",
        "NASA7 = {",
    ]
    for sp in SPECIES:
        s = gas.species(sp)
        th = s.thermo
        t_mid = float(th.coeffs[0])
        high = tuple(float(x) for x in th.coeffs[1:8])
        low = tuple(float(x) for x in th.coeffs[8:15])
        lines.append(f'    "{sp}": dict(')
        lines.append(f"        M={s.molecular_weight / 1000.0!r},  # кг/моль")
        lines.append(f"        T_mid={t_mid!r},")
        lines.append(f"        low={low!r},")
        lines.append(f"        high={high!r},")
        lines.append("    ),")
    lines.append("}")
    lines.append("")
    lines.append("")
    lines.append("def _poly(T, a):")
    lines.append("    return a[0] + a[1] * T + a[2] * T**2 + a[3] * T**3 + a[4] * T**4")
    lines.append("")
    lines.append("")
    lines.append("def cp_k(species, T):")
    lines.append('    """Дж/(кг*К). T — скаляр или numpy-массив."""')
    lines.append("    d = NASA7[species]")
    lines.append("    T = np.asarray(T, dtype=float)")
    lines.append("    cp_molar = np.where(T >= d['T_mid'], _poly(T, d['high']), _poly(T, d['low']))")
    lines.append("    return R_GAS * cp_molar / d['M']")
    lines.append("")
    lines.append("")
    lines.append("def h_k(species, T):")
    lines.append('    """Дж/кг. T — скаляр или numpy-массив."""')
    lines.append("    d = NASA7[species]")
    lines.append("    T = np.asarray(T, dtype=float)")
    lines.append("    a_lo, a_hi = d['low'], d['high']")
    lines.append("    h_lo = a_lo[0] + a_lo[1] * T / 2.0 + a_lo[2] * T**2 / 3.0 + a_lo[3] * T**3 / 4.0 + a_lo[4] * T**4 / 5.0 + a_lo[5] / T")
    lines.append("    h_hi = a_hi[0] + a_hi[1] * T / 2.0 + a_hi[2] * T**2 / 3.0 + a_hi[3] * T**3 / 4.0 + a_hi[4] * T**4 / 5.0 + a_hi[5] / T")
    lines.append("    h_molar = np.where(T >= d['T_mid'], h_hi, h_lo)")
    lines.append("    return R_GAS * T * h_molar / d['M']")
    lines.append("")
    lines.append("")
    lines.append("def cp_mix(Y, T):")
    lines.append('    """Дж/(кг*К). Y — dict {species: mass_fraction (скаляр или массив)}."""')
    lines.append("    total = 0.0")
    lines.append("    for sp, y in Y.items():")
    lines.append("        total = total + y * cp_k(sp, T)")
    lines.append("    return total")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {out_path}")


def export_thermo_cpp(out_path: Path) -> None:
    """То же самое, что export_thermo_nasa, но для C++ (emulator/src/thermo.hpp)."""
    gas = ct.Solution("gri30.yaml")

    lines = [
        "#pragma once",
        "#include <algorithm>",
        "#include <array>",
        "#include <string>",
        "#include <unordered_map>",
        "",
        "// NASA-7 коэффициенты термодинамики (cp, h) для уровня 1.",
        f"// Сгенерировано {datetime.date.today().isoformat()} скриптом",
        "// scripts/calibrate_cantera.py --thermo-cpp из gri30.yaml (GRI-Mech 3.0, Cantera).",
        "// Те же числа, что в chem/thermo_nasa.py (python) — держать в синхроне, не",
        "// редактировать руками, перегенерировать оба файла вместе.",
        "",
        "namespace ff1d {",
        "",
        "constexpr double R_GAS_THERMO = 8.314462618;",
        "",
        "struct Nasa7 {",
        "    double M;",
        "    double T_mid;",
        "    std::array<double, 7> low;",
        "    std::array<double, 7> high;",
        "};",
        "",
        "inline const std::unordered_map<std::string, Nasa7>& nasa7_table() {",
        "    static const std::unordered_map<std::string, Nasa7> table = {",
    ]
    for sp in SPECIES:
        s = gas.species(sp)
        th = s.thermo
        t_mid = float(th.coeffs[0])
        high = tuple(float(x) for x in th.coeffs[1:8])
        low = tuple(float(x) for x in th.coeffs[8:15])

        def arr(vals):
            return "{" + ", ".join(repr(v) for v in vals) + "}"

        lines.append(
            f'        {{"{sp}", Nasa7{{{s.molecular_weight / 1000.0!r}, {t_mid!r}, '
            f"{arr(low)}, {arr(high)}}}}},"
        )
    lines += [
        "    };",
        "    return table;",
        "}",
        "",
        "inline double nasa7_poly(double T, const std::array<double, 7>& a) {",
        "    return a[0] + a[1] * T + a[2] * T * T + a[3] * T * T * T + a[4] * T * T * T * T;",
        "}",
        "",
        "// Горячий путь: без хеш-поиска по имени, Nasa7 берётся один раз при инициализации Params.",
        "// Дж/(кг*К)",
        "inline double cp_k(const Nasa7& d, double T) {",
        "    double cp_molar = nasa7_poly(T, T >= d.T_mid ? d.high : d.low);",
        "    return R_GAS_THERMO * cp_molar / d.M;",
        "}",
        "",
        "// Дж/кг",
        "inline double h_k(const Nasa7& d, double T) {",
        "    const std::array<double, 7>& a = T >= d.T_mid ? d.high : d.low;",
        "    double h_molar = a[0] + a[1] * T / 2.0 + a[2] * T * T / 3.0",
        "                     + a[3] * T * T * T / 4.0 + a[4] * T * T * T * T / 5.0 + a[5] / T;",
        "    return R_GAS_THERMO * T * h_molar / d.M;",
        "}",
        "",
        "// Поиск по имени — для редких вызовов (тесты, калибровка), не в горячем пути.",
        "inline double cp_k(const std::string& species, double T) {",
        "    return cp_k(nasa7_table().at(species), T);",
        "}",
        "",
        "inline double h_k(const std::string& species, double T) {",
        "    return h_k(nasa7_table().at(species), T);",
        "}",
        "",
        "}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"written: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thermo", action="store_true", help="сгенерировать chem/thermo_nasa.py")
    ap.add_argument("--thermo-cpp", action="store_true", help="сгенерировать emulator/src/thermo.hpp")
    args = ap.parse_args()

    if args.thermo:
        export_thermo_nasa(REPO_ROOT / "chem" / "thermo_nasa.py")
    if args.thermo_cpp:
        export_thermo_cpp(REPO_ROOT / "emulator" / "src" / "thermo.hpp")


if __name__ == "__main__":
    main()
