"""Paired frame bootstrap of (EKF - comparator), preserving 10 users per frame."""
import argparse
from pathlib import Path
import csv
import numpy as np

parser = argparse.ArgumentParser(description="Paired frame bootstrap of (EKF - comparator)")
parser.add_argument("--mode", choices=["quick", "full"], default=None)
args = parser.parse_args()
t_root = Path(__file__).resolve().parents[1] / "results" / "transition"
if args.mode is not None:
    base = t_root / f"{args.mode}_openntn_cdl_seed42"
else:
    base = t_root / "full_openntn_cdl_seed42"
    if not (base / "frames.npz").exists():
        base = t_root / "quick_openntn_cdl_seed42"
a = np.load(base / "frames.npz")
methods = [str(m) for m in a["methods"]]
n = len(a["energy"])
rng = np.random.default_rng(20261012)
draws = 5000
weights = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
assert methods[-1] == "EKF"
metrics = [
    ("frame_nmse", 0, a["energy"]),
    ("ber", 1, np.full(n, int(a["users"] * a["data"] * a["bps"]))),
    ("data_prior_nmse", 3, a["denergy"]),
]
rows = []
for metric, k, energy in metrics:
    denom = weights @ energy
    for i, snr in enumerate(a["snrs"]):
        for j, name in enumerate(methods[:-1]):
            values = a["stats"][i, [j, -1], :, k]
            if not np.isfinite(values).all():
                continue
            delta = values[1] - values[0]
            lower, upper = ("", "")
            if np.any(delta):
                lower, upper = np.percentile((weights @ delta) / denom, [2.5, 97.5])
            baseline, proposed = values.sum(1) / energy.sum()
            rows.append([
                snr, metric, name, baseline, proposed, proposed - baseline, lower, upper,
                100 * (1 - proposed / baseline) if baseline else "",
            ])
with (base / "paired.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow([
        "snr_db", "metric", "reference", "reference_score", "ekf_score", "ekf_minus_reference",
        "delta_lower_95", "delta_upper_95", "reduction_percent",
    ])
    w.writerows(sorted(rows, key=lambda r: r[0]))
