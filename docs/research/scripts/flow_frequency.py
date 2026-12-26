import sys
import time
from multiprocessing import Pool

import numpy as np

import flame_lab as lab
from flame_lab import KEYS, SCALE, STATE, ff
from iss_records import MOLAR_VOLUME, ROOT, Params, Solver

MOLAR = {"C2H4": .02805, "CH4": .01604}
MIXTURES = {"C2H4 25 % in air": ("C2H4", .25, .21), "CH4 30 % in 30 % O2": ("CH4", .30, .30)}
FLOWS = 2., 3., 5., 8., 14.
CHECKS = 11
SLOWEST = .1


def prepare(label, flow, rad, activation, n=100):
    fuel, share, oxygen = MIXTURES[label]
    mean = share * MOLAR[fuel] + (1 - share) * .02801
    p = Params.from_yaml(str(ROOT / "configs" / f"sflame_{fuel.lower()}.yaml"))
    p.YF_inj, p.XO2_inf, p.rad_mult, p.n = share * MOLAR[fuel] / mean, oxygen, rad, n
    p.Tb, p.T_inf, p.U, p.Rout_domain, p.Rout = 300., 298., 0., None, .19
    p.mdot, p.t_end, p.dt_max, p.cfl = flow * 1e-6 / MOLAR_VOLUME * mean, 60., 2e-3, .8
    if activation:
        p.B *= np.exp((activation - p.Ta) / 1500.)
        p.Ta = activation
    p.__post_init__()
    return p


def slow_mode(rates):
    pair = [r for r in rates if abs(r.imag) / 2 / np.pi > SLOWEST]
    return max(pair, key=lambda r: r.real) if pair else None


def burn(job):
    label, flow, rad, activation = job
    started, params = time.time(), prepare(label, flow, rad, activation)
    core = ff.Solver(ff.Params(Rout=.19, **{key: getattr(params, key) for key in KEYS}))
    saved = []
    while core.t < 60 and time.time() - started < 30:
        core.run(core.t + .1)
        state = core.state()
        saved.append((core.t, np.concatenate([np.asarray(state[f]) / c for f, c in zip(STATE, SCALE)]), float(np.max(state["T"])), core.qoi()["Q_chem"]))
        if core.t > .6 and saved[-1][2] < 700:
            break
    if saved[-1][2] >= 700:
        return label, flow, core.t, [], saved[-1][2]
    heat = np.array([s[3] for s in saved])
    level = np.median(heat[5:15])
    end = saved[int(np.nonzero(heat > .05 * level)[0][-1])][0]
    solver, seen = Solver(params), []
    if end < 2.5:
        return label, flow, end, None, "too short"
    for back in np.geomspace(.4, end - 1.2, CHECKS):
        t, y, hottest, _ = min(saved, key=lambda x: abs(x[0] - (end - back)))
        if time.time() - started > 45:
            return label, flow, end, None, "out of time"
        mode = slow_mode(lab.spectrum(solver, y))
        radius = solver.grid.r_c[int(np.argmax(y[:params.n]))] * 1e3
        now = (end - t, radius, hottest, abs(mode.imag) / 2 / np.pi, mode.real) if mode is not None else None
        if now and now[-1] < 0:
            later = seen[-1] if seen and seen[-1] else None
            if not later:
                return label, flow, end, now, "decaying swings, no growth stage seen"
            share = -now[-1] / (later[-1] - now[-1])
            return label, flow, end, tuple(p + share * (q - p) for p, q in zip(now, later)), "onset"
        seen.append(now)
    return label, flow, end, None, "no onset"


if __name__ == "__main__":
    rad, activation, workers = float(sys.argv[1]), float(sys.argv[2]) or None, int(sys.argv[3])
    rows = {}
    with Pool(workers) as pool:
        for label, flow, end, point, note in pool.imap(burn, [(m, q, rad, activation) for m in MIXTURES for q in FLOWS]):
            text = "{:.1f} s before the end, flame {:.0f} mm, {:.0f} K, {:.2f} Hz".format(*point[:4]) if point else ""
            print(f"{label} flow {flow:4.1f} heat until {end:5.1f} s | {note} | {text}", flush=True)
            if note == "onset":
                rows.setdefault(label, []).append((flow, point[1], point[3]))
    for label, points in rows.items():
        if len(points) > 2:
            q, r, hz = np.log(np.array(points)).T
            print(f"{label}, n {q.size}: frequency ~ flow^{np.polyfit(q, hz, 1)[0]:.2f}, radius ~ flow^{np.polyfit(q, r, 1)[0]:.2f}, frequency ~ radius^{np.polyfit(r, hz, 1)[0]:.2f}")
