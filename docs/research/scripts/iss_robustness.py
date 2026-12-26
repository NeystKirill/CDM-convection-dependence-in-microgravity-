import csv
from multiprocessing import Pool

import numpy as np

from iss_atlas import dark_level
from iss_prediction import FAINT_DAYS, SEEN, exponent
from iss_records import ROOT, load


def spectral_frequency(row):
    t, d = load(row["id"])
    ready = t[np.nonzero(d["PMT3"] < 3)[0][0]]
    radiometer = d["RadiometerCenter"]
    ignition = t[np.nonzero((radiometer > np.median(radiometer[:200]) + .15) & (t > ready))[0][0]]
    end = ignition + float(row["burn_s"])
    window = np.clip(1.2 * int(row["swings_in_row"]) / float(row["frequency_hz"]), 4, 12)
    grid = np.arange(max(ignition + 2, end - window), end - .15, .02)
    found = []
    for name in ("PMT1", "PMT2", "PMT3"):
        _, dark, noise = dark_level(t, d[name], ready)
        if grid.size < 100 or np.median(np.interp(grid, t, d[name])) - dark < 6 * noise:
            continue
        light = np.log(np.maximum(np.interp(grid, t, np.convolve(d[name] - dark, np.ones(13) / 13, "same")), 3 * noise))
        u = np.linspace(-1, 1, grid.size)
        power = np.abs(np.fft.rfft((light - np.polyval(np.polyfit(u, light, 2), u)) * np.hanning(grid.size), 16384))
        frequency = np.fft.rfftfreq(16384, .02)
        band = (frequency > .3) & (frequency < 4)
        found.append(frequency[band][np.argmax(power[band])])
    return float(np.median(found)) if found else np.nan


def common(title, rows, frequency=lambda r: float(r["frequency_hz"]), against=lambda r: float(r["flow_at_end_ccs"]), key=lambda r: (r["fuel"], r["o2_percent"])):
    groups = {}
    for r in rows:
        if np.isfinite(frequency(r)):
            groups.setdefault(key(r), []).append((np.log(against(r)), np.log(frequency(r))))
    parts = [np.array(g) for g in groups.values() if len(g) >= 3]
    rng = np.random.default_rng(0)
    boot = [exponent([g[rng.integers(0, len(g), len(g))] for g in parts]) for _ in range(3000)]
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    print(f"{title:42s} n {sum(map(len, parts)):3d} exponent {exponent(parts):.2f} ({low:.2f} .. {high:.2f})")


def flow_and_age(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["fuel"], r["o2_percent"]), []).append([np.log(float(r[k])) for k in ("flow_at_end_ccs", "burn_s", "frequency_hz")])
    parts = [np.array(g) for g in groups.values() if len(g) >= 3]

    def fit(sample):
        centred = np.vstack([g - g.mean(0) for g in sample])
        return np.linalg.lstsq(centred[:, :2], centred[:, 2], rcond=None)[0]

    rng = np.random.default_rng(0)
    low, high = np.percentile([fit([g[rng.integers(0, len(g), len(g))] for g in parts]) for _ in range(4000)], [2.5, 97.5], 0)
    for name, value, a, b in zip(("flow", "burn time"), fit(parts), low, high):
        print(f"both together, {name:27s} n {sum(map(len, parts)):3d} exponent {value:.2f} ({a:.2f} .. {b:.2f})")


if __name__ == "__main__":
    with open(ROOT / "docs" / "research" / "iss_atlas.csv") as handle:
        table = list(csv.DictReader(handle))
    new = [r for r in table if r["diluent"] == "N2" and r["id"] not in SEEN and r["ended_by"] == "went out" and r["frequency_hz"] and r["id"][:5] not in FAINT_DAYS]
    steady = lambda r: abs(float(r["flow_ccs"]) - float(r["flow_at_end_ccs"])) < .1 * float(r["flow_ccs"])
    common("as registered", new)
    common("constant flow only", [r for r in new if steady(r)])
    common("changing flow only", [r for r in new if not steady(r)])
    common("same dilution inside a group", new, key=lambda r: (r["fuel"], r["fuel_percent"], r["o2_percent"]))
    common("flow above 3 ccs", [r for r in new if float(r["flow_at_end_ccs"]) > 3])
    common("against burn time instead of flow", new, against=lambda r: float(r["burn_s"]))
    flow_and_age(new)
    with Pool(4) as pool:
        spectral = dict(zip([r["id"] for r in new], pool.map(spectral_frequency, new)))
    common("independent spectral method", new, frequency=lambda r: spectral[r["id"]])
