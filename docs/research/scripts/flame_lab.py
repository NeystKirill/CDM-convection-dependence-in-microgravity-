import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.linalg import LinearOperator, eigs

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from emulator import _ffcore as ff
from emulator.reference import Params, Solver
from emulator.reference.flow import film_radius

KEYS = ("n Rb stretch p mdot YF_inj XO2_inf T_inf Tb Tign tign ignition_kernel_Rb rad_enabled rad_mult a_p_ref "
        "lam_ref lam_exponent cp Le_fuel Le_o2 Le_product Mo Mn2 Mp B Ta Qcp s Mf cfl t_end n_iter U dt_max "
        "Y_co2_p Y_h2o_p Mco M_co2 M_h2o fuel cp_constant").split()

ISS_FLAMES = {
    "A": (.202, 1., 2.53), "B": (.206, .476, 2.76), "C": (.201, 1., 2.53), "D": (.205, .476, 2.76),
    "E": (.206, .476, 2.76), "F": (.208, 1., 1.64), "G": (.208, 1., 1.64), "H": (.204, .288, 2.28),
    "I": (.207, .288, 4.57), "J": (.209, 1., 1.64), "K": (.203, .288, 2.06), "L": (.285, .132, 4.51),
    "M": (.379, 1., 2.53), "N": (.376, 1., 2.53), "O": (.372, 1., 2.53), "P": (.205, 1., .66),
    "Q": (.351, .168, 4.88)}

RB_REAL = 3.2e-3
STATE = ("T", "Yf", "Yo", "Yco2", "Yh2o")
SCALE = np.array([1000., 1., 1., 1., 1.])
CASES = {"CH4 21% O2, rad x0.5, 1.6 mg/s": ("ch4", .21, 1.6, .5), "C2H4 30% O2, rad x1, 1.6 mg/s": ("c2h4", .30, 1.6, 1.)}


def config(fuel):
    return Params.from_yaml(str(ROOT / "configs" / f"sflame_{fuel}.yaml"))


def core_solver(fuel, **override):
    params = config(fuel)
    values = {key: getattr(params, key) for key in KEYS}
    values.update(override)
    return ff.Solver(ff.Params(**values))


def iss_run(job):
    name, rb, rad, override = job
    x_o2, x_fuel, mdot = ISS_FLAMES[name]
    y_fuel = x_fuel * 28.05 / (x_fuel * 28.05 + (1 - x_fuel) * 28.01)
    values = dict(Rb=rb, Rout=.19, n=160, YF_inj=y_fuel, XO2_inf=x_o2, mdot=mdot * 1e-6, Tb=300., T_inf=298.,
                  t_end=60., dt_max=2e-3, ignition_kernel_Rb=2 * 6.35e-3 / rb, rad_mult=rad)
    values.update(override)
    solver = core_solver("c2h4", **values)
    peak, onset, t_ext, regime, hottest = 0., None, None, "", 0.
    while solver.t < 60. - 1e-6:
        solver.run(min(solver.t + .02, 60.))
        q = solver.qoi()
        hottest = max(hottest, q["T_max"])
        if solver.t > values.get("tign", .3) + .02:
            peak = max(peak, q["Q_chem"])
        if peak and q["Q_chem"] > .5 * peak:
            state = solver.state()
            onset = (q["T_max"], state["r"][int(np.argmax(state["T"]))] * 1e3, q["Q_rad"] / q["Q_chem"])
        t_ext, regime = q["t_ext"], q["regime"]
        if t_ext is not None:
            break
    return name, t_ext, onset, regime, hottest


def reference_solver(case, rout_mm, n=60):
    fuel, x_o2, mdot, rad, *pressure = case
    params = config(fuel)
    params.p = pressure[0] if pressure else params.p
    params.XO2_inf, params.rad_mult, params.mdot, params.Rb, params.n = x_o2, rad, mdot * 1e-6, RB_REAL, n
    params.Rout, params.Rout_domain, params.U = rout_mm * 1e-3, None, 0.
    params.Tb, params.T_inf, params.t_end, params.dt_max, params.cfl = 300., 298., 1e9, 3e-3, .8
    params.ignition_kernel_Rb = min(4., .6 * (rout_mm - 3.2) / 3.2)
    params.__post_init__()
    return Solver(params)


def pack(solver):
    return np.concatenate([getattr(solver, f) / c for f, c in zip(STATE, SCALE)])


def unpack(solver, y):
    n = solver.params.n
    for k, (f, c) in enumerate(zip(STATE, SCALE)):
        setattr(solver, f, y[k * n:(k + 1) * n] * c)
    solver.rho_prev = solver._density()
    solver.t, solver.dt = 1., None


def stable_step(solver, y, period, limit=2e-3):
    unpack(solver, y)
    rho = solver._density()
    speed = np.max(np.abs(solver._face_mass_flow(rho)[1:]) / (rho * solver.grid.area[1:]))
    return period / np.ceil(period / min(limit, .6 * np.min(np.diff(solver.grid.r_face)) / speed))


def advance(solver, y, duration, h):
    unpack(solver, y)
    solver._adaptive_dt = lambda u: h
    trace = []
    for _ in range(int(round(duration / h))):
        solver.step()
        q = solver.qoi_tracker
        trace.append((q.Q_chem, q.Q_rad, solver.T.max()))
        if trace[-1][2] < 700:
            break
    del solver._adaptive_dt
    return pack(solver), np.array(trace)


def ignite(case, rout_mm, n=60, duration=25.):
    solver = reference_solver(case, rout_mm, n)
    params = solver.params
    values = {key: getattr(params, key) for key in KEYS}
    values.update(Rout=rout_mm * 1e-3, t_end=duration)
    core = ff.Solver(ff.Params(**values))
    while core.t < duration - 1e-6:
        core.run(min(core.t + .5, duration))
        q = core.qoi()
        if q["t_ext"] is not None:
            return solver, None, f"{q['regime']} at {q['t_ext']:.2f} s"
    state = core.state()
    return solver, np.concatenate([np.asarray(state[f]) / c for f, c in zip(STATE, SCALE)]), ""


def remap(y, source, target):
    n = source.params.n
    unit = lambda r: (r - r[0]) / (r[-1] - r[0])
    return np.concatenate([np.interp(unit(target.grid.r_c), unit(source.grid.r_c), y[k * n:(k + 1) * n]) for k in range(5)])


def spectrum(solver, y, period=.04, count=4):
    h = stable_step(solver, y, period)
    flow = lambda v: advance(solver, v, period, h)[0]
    base, eps, n = flow(y), 1e-5, solver.params.n

    def tangent(v):
        v = np.ravel(v)
        size = np.linalg.norm(v)
        return v * 0 if size == 0 else (flow(y + eps * v / size) - base) * size / eps

    start = np.zeros(y.size)
    start[:n] = np.exp(-((solver.grid.r_c - solver.grid.r_c[np.argmax(y[:n])]) / 2e-3) ** 2)
    mu = eigs(LinearOperator((y.size,) * 2, matvec=tangent, dtype=float), k=count, ncv=24, which="LM",
              return_eigenvectors=False, tol=1e-3, v0=start)
    rates = np.log(mu.astype(complex)) / period
    return rates[np.argsort(-rates.real)]


def oscillating(rates):
    pair = [r for r in rates if abs(r.imag) / 2 / np.pi > .5]
    return max(pair, key=lambda r: r.real) if pair else None


def follow_branch(job):
    label, case, radii, n, lewis, budget = job
    started, out, y, previous = time.time(), [], None, None
    for rout in radii:
        if time.time() - started > budget:
            break
        if y is None:
            solver, y, note = ignite(case, rout, n)
            if y is None:
                out.append((rout, note))
                break
        else:
            solver = reference_solver(case, rout, n)
            y = remap(y, previous, solver)
        if lewis:
            solver.params.Le_fuel, solver.params.Le_o2, solver.params.Le_product = lewis
        previous = solver
        h = stable_step(solver, y, .04)
        y, trace = advance(solver, y, 5., h)
        if trace[-1, 2] < 750:
            out.append((rout, f"extinct after {len(trace) * h:.1f} s"))
            break
        out.append((rout, (spectrum(solver, y), trace[-1, 2], float(np.ptp(trace[-int(1.5 / h):, 2])))))
    return label, out


def damped(p, t):
    return p[0] + np.exp(-abs(p[1]) * t) * (p[2] * np.cos(p[3] * t) + p[4] * np.sin(p[3] * t))


def fit_ringdown(t, signal):
    best = None
    for rate in (.3, 1., 3., 12.):
        for omega in (0., 5., 9., 20.):
            guess = [signal[-1], rate, signal[0] - signal[-1], omega, 0.]
            found = least_squares(lambda p: damped(p, t) - signal, guess, method="lm", max_nfev=300)
            if best is None or found.cost < best.cost:
                best = found
    return abs(best.x[1]), abs(best.x[3]) / 2 / np.pi


def settle_time(t, signal, fraction=.1):
    deviation = np.abs(signal - signal[-1])
    late = np.nonzero(deviation > fraction * deviation.max())[0]
    return float(t[late[-1]])


def pulse(job):
    case, rout, squeeze = job
    solver, y, note = ignite(case, rout)
    if y is None:
        return rout, None, note
    y, trace = advance(solver, y, 5., stable_step(solver, y, .04))
    if trace[-1, 2] < 750:
        return rout, None, "extinct while settling"
    rates = spectrum(solver, y)
    squeezed = reference_solver(case, rout * (1 - squeeze))
    h = stable_step(solver, y, .01)
    y_pulse, _ = advance(squeezed, remap(y, solver, squeezed), .2, h)
    _, trace = advance(solver, remap(y_pulse, squeezed, solver), 4., h)
    if trace[-1, 2] < 750:
        return rout, None, f"the pulse itself extinguished the flame ({text(rates, 4)})"
    stride = max(1, int(round(.01 / h)))
    return rout, (rates, trace[::stride], stride * h, len(trace) * h), ""


def fan_off(job):
    case, speed = job
    probe = reference_solver(case, 190.)
    rout = film_radius(speed, RB_REAL, probe.params.T_film, probe.params.p) * 1e3
    solver, y, note = ignite(case, rout, duration=6.)
    if y is None:
        return case, speed, rout, None, note
    still, inner, n = reference_solver(case, 190., 110), solver.grid.r_c, solver.params.n
    ambient = (still.params.T_inf / 1000., 0., still.params.Yo_inf, 0., 0.)
    wide = np.concatenate([np.interp(still.grid.r_c, np.append(inner, rout * 1e-3), np.append(y[k * n:(k + 1) * n], ambient[k]))
                           for k in range(5)])
    h = stable_step(still, wide, .01)
    _, trace = advance(still, wide, 20., h)
    t, heat = np.arange(1, len(trace) + 1) * h, trace[:, 0]
    alive = heat > .02 * heat[0]
    extinct = None if alive[-1] else float(t[np.nonzero(alive)[0][-1]])
    return case, speed, rout, extinct, f"T {y[:n].max() * 1000:.0f} -> {trace[-1, 2]:.0f} K"


def text(rates, count=3):
    return "  ".join(f"{r.real:+.2f}" + (f" ({abs(r.imag) / 2 / np.pi:.2f} Hz)" if abs(r.imag) > 1e-2 else "") for r in rates[:count])


def report_iss(pool):
    for rb, rad in ((6.35e-3, 1.), (3.2e-3, 1.), (3.2e-3, .5), (3.2e-3, .25)):
        print(f"\nRb = {rb * 1e3:.2f} mm, radiation x{rad}")
        for name, t_ext, onset, regime, hottest in pool.imap(iss_run, [(f, rb, rad, {}) for f in ISS_FLAMES]):
            shown = "    -" if t_ext is None else f"{t_ext:5.2f}"
            print(f"  {name}: t_ext={shown} s  T={onset[0]:.0f} K  r={onset[1]:.1f} mm  Qrad/Qchem={onset[2]:.2f}  Tpeak={hottest:.0f}  {regime}", flush=True)


def report_sensitivity(pool):
    variants = {"base": {}, "n=320": dict(n=320), "dt=1 ms": dict(dt_max=1e-3), "Rout=0.10": dict(Rout=.10), "B x4": dict(B=3.2e8),
                "B x16": dict(B=1.28e9), "Ta=12000": dict(Ta=12000.), "lambda x1.3": dict(lam_ref=.0263 * 1.3), "Le=1": dict(Le_o2=1., Le_product=1.)}
    jobs = [(f, 3.2e-3, 1., o) for f in "AP" for o in variants.values()]
    for (label, _), r in zip([v for _ in "AP" for v in variants.items()], pool.imap(iss_run, jobs)):
        shown = "    -" if r[1] is None else f"{r[1]:5.2f}"
        print(f"  {r[0]} {label:12s} t_ext={shown} s  T={r[2][0]:.0f} K  r={r[2][1]:.1f} mm", flush=True)


def report_stability(pool):
    methane, ethylene = CASES.values()
    jobs = [("CH4 radiative side", methane, (24, 27, 28.5, 29.5, 30.5, 31.5, 33), 60, None, 50),
            ("CH4 radiative side, n=100", methane, (24, 27, 29, 31), 100, None, 50),
            ("CH4 radiative side, all Le=1", methane, (24, 27, 30, 33, 36), 60, (1., 1., 1.), 50),
            ("CH4 kinetic side", methane, (9.5, 9.1, 8.9, 8.7, 8.5), 60, None, 50),
            ("C2H4 radiative side", ethylene, (22, 24, 25, 26, 27), 60, None, 50),
            ("C2H4 kinetic side", ethylene, (12, 11, 10.6, 10.2, 9.8, 9.4), 60, None, 50)]
    for label, out in pool.imap(follow_branch, jobs):
        print("\n" + label)
        for rout, v in out:
            print(f"  film radius {rout:<5} mm  " + (v if isinstance(v, str) else f"T={v[1]:.0f} K  residual swing={v[2]:.2f} K | {text(v[0])}"), flush=True)


def report_pulse(pool):
    methane, ethylene = CASES.values()
    plans = {methane: (9.1, 10, 12, 16, 20, 24, 26, 27, 28, 28.8), ethylene: (12, 14, 18, 22, 24, 25)}
    rng = np.random.default_rng(1)
    for label, case in CASES.items():
        print("\n" + label)
        for rout, data, note in pool.imap(pulse, [(case, r, .05) for r in plans[case]]):
            if data is None:
                print(f"  film radius {rout:<5} mm  {note}", flush=True)
                continue
            rates, trace, dt, survived = data
            t, signal = np.arange(len(trace)) * dt, trace[:, 1]
            skip = int(.03 / dt)
            swing = 100 * (signal[np.argmax(np.abs(signal - signal[-1]))] / signal[-1] - 1)
            line = f"  film radius {rout:<5} mm  T={trace[-1, 2]:.0f} K  eig {text(rates, 4)} | radiometer swing {swing:+.1f} %, settles {settle_time(t, signal):.2f} s"
            for noise in (0., .005, .02):
                fits = np.array([fit_ringdown(t[skip:], (signal * (1 + noise * rng.standard_normal(signal.size)))[skip:]) for _ in range(1 if noise == 0 else 5)])
                line += f" | noise {noise * 100:.1f}%: rate {np.median(fits[:, 0]):.2f} [{fits[:, 0].min():.1f}-{fits[:, 0].max():.1f}], f {np.median(fits[:, 1]):.2f} Hz"
            print(line, flush=True)


def report_fan(pool):
    air, gateway, lander = (.21, 101325.), (.265, 73500.), (.34, 56500.)
    jobs = [(("ch4", x, mdot, rad, p), speed) for speed in (.1,) for x, p in (air, gateway, lander) for mdot in (.7, 1.6, 4.) for rad in (1., .25)]
    for case, speed, rout, extinct, note in pool.imap(fan_off, jobs, chunksize=1):
        fate = "no steady flame with the fan on" if "extinction" in note else ("alive after 20 s" if extinct is None else f"out after {extinct:.1f} s")
        print(f"  O2 {case[1] * 100:.1f}% at {case[4] / 1e3:.1f} kPa, {case[2]} mg/s, radiation x{case[3]}, U={speed} m/s (film {rout:.1f} mm): {fate} | {note}", flush=True)


if __name__ == "__main__":
    reports = dict(fan=report_fan, iss=report_iss, sensitivity=report_sensitivity, stability=report_stability, pulse=report_pulse)
    started = time.time()
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as workers:
        reports[sys.argv[1]](workers)
    print("wall", round(time.time() - started, 1), "s")
