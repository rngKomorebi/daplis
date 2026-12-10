# Compare a run of 'baseline_run.py' after the rewrite (out_dir set to 'after_dir') with
# the baseline. Exact equality is expected for unpacking and the sensor population;
# timestamp differences may move by float rounding, so they are also compared sorted
# with a tolerance.

import glob
import json
import os

import numpy as np
import pyarrow.feather as ft

base_dir = r"c:\Users\bruce\Documents\GitHub\daplis\audit\baseline-2026-12-10"
after_dir = r"c:\Users\bruce\Documents\GitHub\daplis\audit\after-rewrite"

with open(os.path.join(base_dir, "baseline.json")) as f:
    base = json.load(f)
with open(os.path.join(after_dir, "baseline.json")) as f:
    after = json.load(f)

print("errors before:", base["errors"])
print("errors after: ", after["errors"])


# Unpacking: every file's arrays must hash the same
unpack_changed = {
    label: [
        b["file"]
        for b, a in zip(base["unpack"][label], after["unpack"].get(label, []))
        if b != a
    ]
    for label in base["unpack"]
}
print("files whose unpacked data changed:", {k: len(v) for k, v in unpack_changed.items()})

counts_base = np.load(os.path.join(base_dir, "unpack_counts.npz"))
counts_after = np.load(os.path.join(after_dir, "unpack_counts.npz"))
counts_equal = {k: np.array_equal(counts_base[k], counts_after[k]) for k in counts_base}
print("valid counts per pixel equal:", counts_equal)


# Timestamp differences: per saved table and column, count and the largest shift
tol_ps = 0.01
feather_report = {}
for path_base in sorted(glob.glob(os.path.join(base_dir, "*.feather"))):
    name = os.path.basename(path_base)
    path_after = os.path.join(after_dir, name)
    if not os.path.isfile(path_after):
        feather_report[name] = "missing after"
        continue
    tb, ta = ft.read_table(path_base), ft.read_table(path_after)
    for column in tb.column_names:
        vb = tb[column].to_numpy(zero_copy_only=False).astype(float)
        vb = np.sort(vb[~np.isnan(vb)])
        if column not in ta.column_names:
            feather_report[f"{name} {column}"] = "column missing after"
            continue
        va = ta[column].to_numpy(zero_copy_only=False).astype(float)
        va = np.sort(va[~np.isnan(va)])
        if vb.size != va.size:
            feather_report[f"{name} {column}"] = f"n {vb.size} -> {va.size}"
        else:
            shift = float(np.max(np.abs(vb - va))) if vb.size else 0.0
            feather_report[f"{name} {column}"] = (
                "identical" if shift == 0 else f"max shift {shift:.3g} ps"
                + ("" if shift <= tol_ps else "  <-- beyond tolerance")
            )
for key, value in feather_report.items():
    if value != "identical":
        print(key, ":", value)
print(
    sum(v == "identical" for v in feather_report.values()),
    "of",
    len(feather_report),
    "difference columns identical",
)


# Sensor population
pop_base = np.load(os.path.join(base_dir, "sensor_population.npz"))
pop_after = np.load(os.path.join(after_dir, "sensor_population.npz"))
pop_equal = {k: np.array_equal(pop_base[k], pop_after[k]) for k in pop_base}
print("sensor population equal:", pop_equal)


# Fits and full-sensor summaries: kept as dictionaries to look at side by side
fits_base = {k: base.get(k) for k in ("single_fits", "full_fits")}
fits_after = {k: after.get(k) for k in ("single_fits", "full_fits")}
summary_base = {k: base.get(k) for k in ("full_alt_clean_summary", "full_alt_summary")}
summary_after = {k: after.get(k) for k in ("full_alt_clean_summary", "full_alt_summary")}
print("fit results identical:", fits_base == fits_after)
print("full-sensor summaries identical:", summary_base == summary_after)


# Speed
speed = {
    step: (base["timing_s"][step], after["timing_s"].get(step))
    for step in base["timing_s"]
}
for step, (before, now) in speed.items():
    if now:
        print(f"{step}: {before:.1f} s -> {now:.1f} s ({before / now:.1f}x)")
