# Baseline of the current daplis on real NL11 data, to compare against after the rewrite.
# Every number and saved table goes to 'out_dir'; the run itself works on copies of the
# data, because daplis writes 'delta_ts_data', 'results' and 'senpop_data' next to it.
# Cross-talk is left out on purpose.

import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
import pyarrow.feather as ft
from matplotlib import pyplot as plt

import daplis
from daplis.functions import delta_t, fits, sensor_plot, unpack

out_dir = r"c:\Users\bruce\Documents\GitHub\daplis\audit\baseline-2026-12-10"
# out_dir = r"c:\Users\bruce\Documents\GitHub\daplis\audit\after-rewrite"

single_raw = r"D:\LinoSPAD2\Data\NL11\2026.08.31\#33_only\#33_only\#33"
full_raw = r"D:\LinoSPAD2\Data\NL11\2026.08.28"

# Working copies: single-board files are copied, the full-sensor board folders are
# linked (directory junctions), so outputs land in 'work' and the data stay untouched
work = r"C:\Users\bruce\AppData\Local\Temp\claude\s\180431250561\scratchpad\real"
single_path = os.path.join(work, "single", "#33")
full_path = os.path.join(work, "full")

db = "NL11"
fw = "2212b"
mb_single = "#33"
mb1, mb2 = "#33", "#21"  # board order as in the archive scripts: #21 is the one on side '23'
ts_single = 100  # 26 008 000 B = 1000 cycles x (65 x 100 + 2) words
ts_full = 300  # 78 008 000 B = 1000 cycles x (65 x 300 + 2) words

# Pixels the existing results in the data folders were made with
pix_single = [83, 219]
pix_single_group = [[82, 83, 84], [218, 219, 220]]
pix_full = [83, 338]
pix_full_group = [[82, 83, 84], [337, 338, 339]]

os.makedirs(out_dir, exist_ok=True)
baseline = {"timing_s": {}, "errors": {}}


os.makedirs(single_path, exist_ok=True)
for file in sorted(glob.glob(os.path.join(single_raw, "*.dat"))):
    target = os.path.join(single_path, os.path.basename(file))
    if not os.path.isfile(target):
        shutil.copy2(file, target)
os.makedirs(full_path, exist_ok=True)
for board in ("#21", "#33"):
    link = os.path.join(full_path, board)
    if not os.path.exists(link):
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", link, os.path.join(full_raw, board)],
            check=True,
        )


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def to_json(obj):
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="split")
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def keep_feather(folder, name):
    # Copy the combined '.feather' a run produced into 'out_dir' and summarise it
    files = sorted(glob.glob(os.path.join(folder, "delta_ts_data", "*.feather")))
    combined = [f for f in files if not f.rsplit("_", 1)[-1][:-8].isdigit()]
    source = max(combined, key=os.path.getmtime)
    shutil.copy2(source, os.path.join(out_dir, f"{name}.feather"))
    table = ft.read_table(source)
    summary = {"source": os.path.basename(source), "columns": {}}
    for column in table.column_names:
        values = table[column].to_numpy(zero_copy_only=False).astype(np.float64)
        values = values[~np.isnan(values)]
        summary["columns"][column] = {
            "n": int(values.size),
            "sum": float(values.sum()),
            "mean": float(values.mean()) if values.size else None,
            "std": float(values.std()) if values.size else None,
            "sha_sorted": sha(np.sort(values)),
        }
    return summary


def senpop(folder):
    files = sorted(glob.glob(os.path.join(folder, "senpop_data", "*_senpop.npy")))
    data = np.load(max(files, key=os.path.getmtime), allow_pickle=True).item()
    return data


baseline["provenance"] = {
    "daplis_file": daplis.__file__,
    "daplis_version": getattr(daplis, "__version__", None),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "python": platform.python_version(),
    "machine": platform.platform(),
    "processor": platform.processor(),
    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
}


# Unpacking: per file, hashes of the unpacked arrays and valid counts per pixel position
unpack_counts = {}
unpack_hashes = {}
for label, folder, mb, ts in [
    ("single", single_path, mb_single, ts_single),
    ("full#21", os.path.join(full_path, "#21"), "#21", ts_full),
    ("full#33", os.path.join(full_path, "#33"), "#33", ts_full),
]:
    files = sorted(glob.glob(os.path.join(folder, "*.dat")))
    counts = np.zeros((len(files), 256), dtype=np.int64)
    hashes = []
    t0 = time.perf_counter()
    for k, file in enumerate(files):
        pixels, timestamps, absolute = unpack.unpack_binary_data_with_absolute_timestamps(
            file, db, mb, fw, ts
        )
        valid = timestamps >= 0
        tdc = np.broadcast_to(np.arange(pixels.shape[0])[:, None], pixels.shape)
        counts[k] = np.bincount((tdc * 4 + pixels)[valid].astype(np.int64), minlength=256)
        hashes.append(
            {
                "file": os.path.basename(file),
                "shape": list(timestamps.shape),
                "pixels": sha(pixels),
                "timestamps": sha(timestamps),
                "absolute": sha(absolute),
                "absolute_first_last": [int(absolute[0]), int(absolute[-1])],
            }
        )
    baseline["timing_s"][f"unpack_{label}_{len(files)}_files"] = time.perf_counter() - t0
    unpack_counts[label] = counts
    unpack_hashes[label] = hashes
baseline["unpack"] = unpack_hashes
np.savez_compressed(os.path.join(out_dir, "unpack_counts.npz"), **unpack_counts)


# Single board: timestamp differences, as the existing 83,219 result was made
t0 = time.perf_counter()
delta_t.calculate_and_save_timestamp_differences(
    single_path,
    pixels=pix_single,
    rewrite=True,
    daughterboard_number=db,
    motherboard_number=mb_single,
    firmware_version=fw,
    timestamps=ts_single,
    delta_window=50e3,
    absolute_timestamps=True,
)
baseline["timing_s"]["single_delta_t_83_219"] = time.perf_counter() - t0
baseline["single_delta_t_83_219"] = keep_feather(single_path, "single_delta_t_83_219")

existing = ft.read_table(os.path.join(single_raw, "delta_ts_data", "0000350000-0000350099.feather"))
mine = ft.read_table(os.path.join(out_dir, "single_delta_t_83_219.feather"))
# The existing result was made on 2026-08-31 with the code of that day
baseline["single_delta_t_83_219"]["existing_result_in_data_folder_n"] = existing.num_rows
baseline["single_delta_t_83_219"]["matches_existing_result_in_data_folder"] = bool(
    existing.num_rows == mine.num_rows
    and np.allclose(
        np.sort(existing["83,219"].to_numpy()), np.sort(mine["83,219"].to_numpy())
    )
)


t0 = time.perf_counter()
delta_t.calculate_and_save_timestamp_differences(
    single_path,
    pixels=pix_single_group,
    rewrite=True,
    daughterboard_number=db,
    motherboard_number=mb_single,
    firmware_version=fw,
    timestamps=ts_single,
    delta_window=50e3,
    absolute_timestamps=True,
)
baseline["timing_s"]["single_delta_t_group"] = time.perf_counter() - t0
baseline["single_delta_t_group"] = keep_feather(single_path, "single_delta_t_group")


t0 = time.perf_counter()
delta_t.calculate_and_save_timestamp_differences_1v1(
    single_path,
    pixels=[[pix_single[0]], [pix_single[1]]],
    rewrite=True,
    daughterboard_number=db,
    motherboard_number=mb_single,
    firmware_version=fw,
    timestamps=ts_single,
    delta_window=50e3,
    absolute_timestamps=True,
)
baseline["timing_s"]["single_delta_t_1v1_83_219"] = time.perf_counter() - t0
baseline["single_delta_t_1v1_83_219"] = keep_feather(single_path, "single_delta_t_1v1_83_219")


# Single board: fits on the saved 83,219 differences
ft_83_219 = os.path.join(out_dir, "single_delta_t_83_219.feather")
ft_group = os.path.join(out_dir, "single_delta_t_group.feather")
single_fits = {}

t0 = time.perf_counter()
single_fits["fit_with_gaussian"] = fits.fit_with_gaussian(
    single_path, pixels=pix_single, ft_file=ft_83_219, return_fit_params=True
)
baseline["timing_s"]["fit_with_gaussian"] = time.perf_counter() - t0
plt.close("all")
baseline["single_fits"] = to_json(single_fits)


# Crashes on this data at baseline: lmfit returns stderr=None (audit, section 1c)
single_fits["fit_with_gaussian_lmfit"] = fits.fit_with_gaussian_lmfit(
    single_path, pixels=pix_single, ft_file=ft_83_219, return_fit_params=True
)
plt.close("all")
baseline["single_fits"] = to_json(single_fits)


single_fits["fit_with_gaussian_lmfit_with_stats"] = fits.fit_with_gaussian_lmfit_with_stats(
    single_path, pixels=pix_single, ft_file=ft_83_219, return_fit_params=True
)
plt.close("all")
baseline["single_fits"] = to_json(single_fits)


single_fits["fit_with_gaussian_combine"] = fits.fit_with_gaussian_combine(
    single_path, pixels=pix_single_group, ft_file=ft_group, return_fit_params=True
)
plt.close("all")
baseline["single_fits"] = to_json(single_fits)


single_fits["fit_with_gaussian_all"] = fits.fit_with_gaussian_all(
    single_path, pixels=pix_single_group, ft_file=ft_group, return_fit_params=True
)
plt.close("all")
baseline["single_fits"] = to_json(single_fits)


# Single board: sensor population, all files and the first file only
t0 = time.perf_counter()
sensor_plot.plot_sensor_population(
    single_path,
    daughterboard_number=db,
    motherboard_number=mb_single,
    firmware_version=fw,
    timestamps=ts_single,
    absolute_timestamps=True,
    rewrite=True,
)
baseline["timing_s"]["single_sensor_population"] = time.perf_counter() - t0
plt.close("all")
single_senpop = senpop(single_path)

sensor_plot.plot_sensor_population(
    single_path,
    daughterboard_number=db,
    motherboard_number=mb_single,
    firmware_version=fw,
    timestamps=ts_single,
    absolute_timestamps=True,
    max_files=1,
    rewrite=True,
)
plt.close("all")
single_senpop_1 = senpop(single_path)
baseline["single_senpop_metadata"] = to_json(single_senpop["metadata"])


# Full sensor: board-to-board differences ('_alt' is being removed, so only '_alt_clean')
t0 = time.perf_counter()
full_summary_clean = delta_t.calculate_and_save_timestamp_differences_full_sensor_alt_clean(
    full_path,
    pixels=pix_full_group,
    rewrite=True,
    daughterboard_number=db,
    motherboard_number1=mb1,
    motherboard_number2=mb2,
    firmware_version=fw,
    timestamps=ts_full,  # the file size also fits 6 timestamps, so it must be given
    delta_window=100e3,
)
baseline["timing_s"]["full_alt_clean"] = time.perf_counter() - t0
baseline["full_alt_clean_summary"] = to_json(full_summary_clean)
baseline["full_alt_clean"] = keep_feather(full_path, "full_alt_clean")


# The peak is not where the board offset puts it, so the fit window (+-5 ns) is centred
# on the tallest 100 ps bin of the saved differences
ft_full = os.path.join(out_dir, "full_alt_clean.feather")
full_table = ft.read_table(ft_full)


def peak_centre(values, bin_ps=100.0):
    values = values[~np.isnan(values)]
    counts, edges = np.histogram(values, bins=np.arange(-100e3, 100e3 + bin_ps, bin_ps))
    return float(edges[np.argmax(counts)] + bin_ps / 2)


centre_pair = peak_centre(
    full_table[f"{pix_full[0]},{pix_full[1]}"].to_numpy(zero_copy_only=False)
)
centre_group = peak_centre(
    np.concatenate(
        [
            full_table[c].to_numpy(zero_copy_only=False)
            for c in full_table.column_names
            if "," in c
        ]
    )
)
baseline["full_fit_centres_ps"] = {"pair": centre_pair, "group_combined": centre_group}
print(f"peak of {pix_full}: {centre_pair:.0f} ps, of the group: {centre_group:.0f} ps")


full_fits = {}
t0 = time.perf_counter()
full_fits["pair"] = fits.fit_with_gaussian_full_sensor(
    full_path,
    pix_pair=pix_full,
    ft_file=ft_full,
    center=centre_pair,
    range_left=-5e3,
    range_right=5e3,
    return_fit_params=True,
)
baseline["timing_s"]["fit_with_gaussian_full_sensor"] = time.perf_counter() - t0
plt.close("all")
baseline["full_fits"] = to_json(full_fits)


full_fits["group_combined"] = fits.fit_with_gaussian_full_sensor(
    full_path,
    pix_pair=pix_full_group,
    ft_file=ft_full,
    center=centre_group,
    range_left=-5e3,
    range_right=5e3,
    combine=True,
    return_fit_params=True,
)
plt.close("all")
baseline["full_fits"] = to_json(full_fits)


# Full sensor: population of both halves
t0 = time.perf_counter()
sensor_plot.plot_sensor_population_full_sensor(
    full_path,
    daughterboard_number=db,
    motherboard_number1=mb1,
    motherboard_number2=mb2,
    firmware_version=fw,
    timestamps=ts_full,
    rewrite=True,
)
baseline["timing_s"]["full_sensor_population"] = time.perf_counter() - t0
plt.close("all")
full_senpop = senpop(full_path)
baseline["full_senpop_metadata"] = to_json(full_senpop["metadata"])


np.savez_compressed(
    os.path.join(out_dir, "sensor_population.npz"),
    single_counts=single_senpop["timestamps_per_pixel"],
    single_rates=single_senpop["rates"],
    single_first_file_counts=single_senpop_1["timestamps_per_pixel"],
    single_first_file_rates=single_senpop_1["rates"],
    full_counts=full_senpop["timestamps_per_pixel"],
    full_rates=full_senpop["rates"],
)
baseline["provenance"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
with open(os.path.join(out_dir, "baseline.json"), "w") as f:
    json.dump(to_json(baseline), f, indent=1)


# Remove the two junctions again ('rmdir' removes only the link): a recursive delete of
# 'work' that followed them would reach the real data
for board in ("#21", "#33"):
    link = os.path.join(full_path, board)
    if os.path.isdir(link):
        subprocess.run(["cmd", "/c", "rmdir", link], check=True)
