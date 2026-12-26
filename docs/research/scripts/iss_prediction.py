import csv
import sys

import numpy as np

from iss_records import ROOT

SEEN = ("19308C1 19308D1 19308F1 19308G1 20006B1 20006C1 20029A1 20029D1 20029F1 20029H1 20029J1 20029K1 20029L1 20029M1 "
        "20029Q1 20029R1 20029S1 20029T1").split()
FAINT_DAYS = ("19352", "20024")
LOWEST, HIGHEST, ENOUGH = -.7, -.3, 10


def gather(rows, least, days):
    groups = {}
    for r in rows:
        if r["diluent"] != "N2" or r["id"] in SEEN or r["ended_by"] != "went out" or not r["frequency_hz"]:
            continue
        if int(r["swings_in_row"]) < least or not days(r["id"][:5]):
            continue
        groups.setdefault((r["fuel"], r["o2_percent"]), []).append((np.log(float(r["flow_at_end_ccs"])), np.log(float(r["frequency_hz"]))))
    return {k: np.array(v) for k, v in groups.items() if len(v) >= 3}


def exponent(groups):
    x = np.concatenate([g[:, 0] - g[:, 0].mean() for g in groups])
    y = np.concatenate([g[:, 1] - g[:, 1].mean() for g in groups])
    return float(x @ y / (x @ x)) if x @ x > 1e-9 else np.nan


def report(title, groups):
    print(title)
    for key, g in sorted(groups.items()):
        print("   ", *key, "| flames", len(g), "| exponent", round(exponent([g]), 2), "| flow", np.exp(g[:, 0].min()).round(1), "-", np.exp(g[:, 0].max()).round(1), "| Hz", np.exp(g[:, 1].min()).round(2), "-", np.exp(g[:, 1].max()).round(2))
    parts = list(groups.values())
    total = sum(map(len, parts))
    if total < ENOUGH:
        print("    flames", total, "| verdict: not enough data")
        return
    rng, found = np.random.default_rng(0), exponent(parts)
    boot = [exponent([g[rng.integers(0, len(g), len(g))] for g in parts]) for _ in range(5000)]
    shuffled = [exponent([np.column_stack([g[:, 0], rng.permutation(g[:, 1])]) for g in parts]) for _ in range(5000)]
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    chance = (1 + sum(s <= found for s in shuffled)) / 5001
    verdict = "confirmed" if LOWEST <= found <= HIGHEST and high < 0 and chance < .05 else "direction only" if high < 0 and chance < .05 else "not confirmed"
    print(f"    flames {total} | common exponent {found:.2f} ({low:.2f} .. {high:.2f}) | chance {chance:.2g} | verdict: {verdict}")


if __name__ == "__main__":
    with open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs" / "research" / "iss_atlas.csv") as handle:
        table = list(csv.DictReader(handle))
    bright, faint = (lambda d: d not in FAINT_DAYS), (lambda d: d in FAINT_DAYS)
    report("PRIMARY, two or more swings", gather(table, 2, bright))
    report("secondary, three or more swings", gather(table, 3, bright))
    report("secondary, pure hydrogen days", gather(table, 2, faint))
