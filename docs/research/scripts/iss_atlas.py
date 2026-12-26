import csv
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from iss_records import DATA, ROOT, flows, fuel_shut_off, last_cycles, load, steady_run

MIXTURES = {
    "19254": ("C2H4", None, "N2"), "19256": ("C2H4", None, "N2"), "19304": ("CH4", None, "N2"), "19352": ("H2", None, "N2"),
    "20013": ("30% H2 + 15% CH4", 45, "N2"), "20024": ("H2", None, "N2"),
    "19308": ("CH4", None, "N2"), "20006": ("20% H2 + 25% CH4", 45, "N2"), "20029": ("C2H4", None, "N2"),
    "20132": ("25% H2 + 20% CH4", 45, "He"), "20136": ("20% H2 + 25% CH4", 45, "He"), "20142": ("30% H2 + 15% CH4", 45, "He"),
    "20155": ("H2", 45, "He"), "20160": ("CH4", 45, "He"), "20164": ("C2H4", 20, "He"),
    "20170": ("C2H4", 25, "He"), "20176": ("C2H4", 30, "He"), "20190": ("H2", 45, "He")}
AMBIENT_C = 25
TYPE_K_VOLTS_PER_KELVIN = 41e-6
BOTTLE = {"19254": 50, "19256": 50, "19304": 45, "19308": 45, "19352": 100, "20024": 100, "20029": 50}
OXYGEN = {"19254": [(0, 21)], "19256": [(0, 21)], "19304": [(0, 21)], "19352": [(0, 21)], "20013": [(0, 21)], "20024": [(0, 21)], "19308": [(0, 30)], "20006": [(0, 21)], "20029": [(0, 21)], "20132": [(0, 21)], "20136": [(0, 21)], "20142": [(0, 30)],
          "20155": [(0, 30), (20.8, 21)], "20160": [(0, 30), (22, 21)], "20164": [(0, 30)], "20170": [(0, 30), (20.5, 21)],
          "20176": [(0, 30), (22, 21)], "20190": [(0, 30), (16.3, 21), (21.5, 17.5)]}
FIELDS = ("id fuel fuel_percent diluent o2_percent o2_source flow_ccs flow_at_end_ccs burn_s ended_by fuel_off_minus_dark_s burner_max_c channel saturated_fraction "
          "swings swings_in_row frequency_hz period_scatter growth_per_s strongest_swing first_swing_before_end_s").split()


def started_at(name):
    with open(DATA / f"{name}_data.csv", errors="replace") as handle:
        clock = [int(x) for x in handle.readline().split(",")[0].split()[2].split(":")]
    return clock[0] + clock[1] / 60


def oxygen(name):
    day, hour = name[:5], started_at(name)
    levels = OXYGEN[day]
    if len(levels) > 1 and hour < 9:
        hour += 24
    return [level for since, level in levels if hour >= since][-1], "report" if len(levels) == 1 else "inferred from pauses"


def burner_celsius(d):
    volts = d["TCBurner"]
    return AMBIENT_C + (volts - np.median(volts[:300])) / TYPE_K_VOLTS_PER_KELVIN


def dark_level(t, light, ready):
    calm = median_filter(light, 25)
    noise = 1.48 * np.median(np.abs(np.diff(light[t > t[-1] - 1]))) / np.sqrt(2)
    return calm, float(calm[t > ready + .4].min()), max(float(noise), 5e-4)


def last_light(t, light, ignition, ready):
    calm, dark, noise = dark_level(t, light, ready)
    lit = (t > ignition) & (calm - dark > 3 * noise + .006)
    return float(t[np.nonzero(lit)[0][-1]]) if lit.any() else float(ignition)


def pick_channel(t, d, ignition, end, ready):
    best = None
    for name in ("PMT3", "PMT2", "PMT1"):
        _, dark, spread = dark_level(t, d[name], ready)
        late = (t > max(ignition + 2, end - 16)) & (t < end)
        if not late.any() or np.median(d[name][late]) - dark < 6 * spread:
            continue
        saturated = float(np.mean(d[name][late] > 4.4))
        candidate = (name, d[name] - dark, spread, saturated)
        if saturated < .02:
            return candidate
        if best is None or saturated < best[-1]:
            best = candidate
    return best


def merge_double_peaks(cycles):
    kept = []
    for cycle in cycles:
        if kept and kept[-1][0] - cycle[0] < .3:
            kept[-1] = max(kept[-1], cycle, key=lambda c: c[1])
        else:
            kept.append(cycle)
    return kept


def analyse(name):
    t, d = load(name)
    day = name[:5]
    radiometer = d["RadiometerCenter"]
    off = np.nonzero(d["PMT3"] < 3)[0]
    ready = t[off[0]] if off.size else 0.
    hot = np.nonzero((radiometer > np.median(radiometer[:200]) + .15) & (t > ready))[0]
    o2, source = oxygen(name)
    fuel, percent, diluent = MIXTURES[day]
    row = dict(id=name, fuel=fuel, fuel_percent=percent, diluent=diluent, o2_percent=o2, o2_source=source)
    if not hot.size:
        return {**row, "ended_by": "no ignition"}
    ignition = t[hot[0]]
    fuel_flow, nitrogen = flows(name, d)
    total = fuel_flow + nitrogen
    dark_from = max(last_light(t, d[c], ignition, ready) for c in ("PMT1", "PMT2", "PMT3"))
    shut = fuel_shut_off(t, fuel_flow, ignition)
    cut = shut < dark_from + .5
    end = min(dark_from, shut)
    burn = float(end - ignition)
    near = t[(t > ignition - 1) & (t < end + 1)]
    if np.diff(near).max(initial=0.) > .5:
        return {**row, "ended_by": "damaged record"}
    early = (t > ignition + min(1.5, burn / 2)) & (t < ignition + 3) & (t <= end)
    if percent is None:
        row["fuel_percent"] = 5 * round(BOTTLE[day] * float(np.median((fuel_flow / np.maximum(total, 1e-6))[early])) / 5)
    temperature = burner_celsius(d)
    row.update(burn_s=round(burn, 2), flow_ccs=round(float(np.median(total[early])), 1) if early.any() else None,
               burner_max_c=round(float(temperature[(t > ignition) & (t < end + 1)].max())),
               fuel_off_minus_dark_s=round(shut - dark_from, 2) if np.isfinite(shut) else None)
    if not -3 < shut - dark_from < 3.5:
        return {**row, "ended_by": "unclear, light too weak"}
    if burn < 2.5:
        return {**row, "ended_by": "short, under 2.5 s"}
    before = (t > end - 1.) & (t < end - .4)
    reason = "burner limit" if cut and temperature[t < shut + .1].max() > 240 else "fuel shut off" if cut else "went out"
    row.update(flow_at_end_ccs=round(float(np.median(total[before])), 1), ended_by=reason)
    channel = pick_channel(t, d, ignition, end, ready)
    if channel is None:
        return row
    label, light, spread, saturated = channel
    row.update(channel=label, saturated_fraction=round(saturated, 3))
    smooth = np.maximum(savgol_filter(light, 31, 2), 3 * spread)
    cycles = merge_double_peaks([c for c in last_cycles(t, smooth, end, spread, 60.) if end - c[0] > ignition + 2])
    run = steady_run(cycles) if cycles else []
    row.update(swings=len(cycles), swings_in_row=len(run))
    if cycles:
        row.update(strongest_swing=min(100., round(1 + max(c[1] for c in cycles), 2)), first_swing_before_end_s=round(cycles[0][0], 2))
    if len(run) > 1:
        gaps = np.diff([-c[0] for c in run])
        row.update(frequency_hz=round(1 / float(np.mean(gaps)), 2), period_scatter=round(float(np.std(gaps) / np.mean(gaps)), 2) if len(run) > 2 else None)
    if len(run) > 2:
        row["growth_per_s"] = round(float(np.polyfit([-c[0] for c in run], [np.log(c[1]) for c in run], 1)[0]), 2)
    return row


if __name__ == "__main__":
    begun = time.time()
    names = sorted(p.name[:-9] for p in DATA.glob("*_data.csv") if len(sys.argv) < 3 or p.name.startswith(sys.argv[2]))
    with Pool(int(sys.argv[1])) as pool:
        rows = pool.map(analyse, names, chunksize=4)
    if len(sys.argv) < 3:
        with open(ROOT / "docs" / "research" / "iss_atlas.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    for r in rows:
        print(" ".join(str(r.get(k, "") if r.get(k) is not None else "-") or "." for k in FIELDS if k != "o2_source"))
    print("wall", round(time.time() - begun, 1), "s,", len(rows), "records")
