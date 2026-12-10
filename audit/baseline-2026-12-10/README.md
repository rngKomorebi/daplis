# daplis baseline on real data, 2026-12-10

The numbers below come from the code as it stood before the rewrite. After the rewrite,
run the same steps again and compare.

**Code used:** commit `e89c185` on `full-sensor_and_audit-update`: `develop` at `30148ca` plus the
work that was uncommitted on 2026-12-10, including the calibration files. The run used
Python 3.11.5, numpy 2.4.3 and pandas 3.0.1 on Windows 10 (16 threads, SSD).

**Data:**

| Set | Location | Files | Timestamps per cycle | Cycles per file |
|---|---|---|---|---|
| Single board, NL11 #33, 2212b | `D:\LinoSPAD2\Data\NL11\2026.08.31\#33_only\#33_only\#33` | 100 | 100 | 1000 |
| Full sensor, NL11 #33 + #21, 2212b | `D:\LinoSPAD2\Data\NL11\2026.08.28` | 104 + 107 | **300** | 1000 |

Both sets carry absolute timestamps. The full-sensor run used board #33 as
`motherboard_number1` and #21 as `motherboard_number2`, the order the archive scripts use.
The full-sensor data are a single acquisition, as confirmed by the person who took them.

## Files

| File | Contents |
|---|---|
| `baseline_run.py` | The run: unpacking, differences, fits, sensor population, full sensor. It works on copies of the data in the scratchpad, so nothing is written next to the data. |
| `baseline_compare.py` | Compares a later run (set `out_dir` in `baseline_run.py` to `after-rewrite`) with this one. |
| `baseline.json` | Every number: per-file hashes of the unpacked arrays, counts and hashes of the differences, fit parameters, full-sensor offset summaries, timings, and the calls that raised. |
| `unpack_counts.npz` | Valid timestamps per pixel position, per file (single, full #21, full #33). |
| `sensor_population.npz` | Sensor-population counts and rates: single board (all files and file 1 only), full sensor (512 pixels). |
| `*.feather` | The saved timestamp differences of each run, so they can be compared value by value. |

## Results at baseline

**Single board, pair 83,219, ±50 ns window:**
- 1,975 differences. The existing result in the data folder (made 2026-08-31) has 1,957, so the code has changed since then.
- `fit_with_gaussian`: centre −3703.1 ± 0.6 ps, σ 60.3 ± 0.6 ps. These errors are likely too small (audit, section 1c).
- The 1v1 function gives the same 1,975 differences.

**Single board, group 82–84 × 218–220:**
- 9 pairs, from 513 to 1,975 differences each.
- `fit_with_gaussian_combine`: centre −2555.5 ± 4.8 ps, σ 36.7 ± 4.8 ps.

**Full sensor, `_alt_clean`, group 82–84 × 337–339, ±100 ns:**
- Δ_epoch = −578.548996482 s.
- The peak was found 19.288 ns from the located offset (σ 116 ps, 82σ).
- 3,733 differences saved (83,338: 750).
- `_alt` is not in the baseline: it is being removed.

**One known fault in this result.** The comparison after it is fixed should show
exactly this change.
- **The run is split into three acquisitions; it is really one.** Files 0014, 0015, 0058 and 0059 (stretch 1) and 0061 (stretch 3) are left out on each board. The split comes from the file-time check in `_acquisition_segments` (`delta_t.py:3835-3845`). For example, file 0014 was written 18.7 s after file 0013 while its counter advanced only 8.2 s. That is more than the allowed 10% + 5 s, so the file is put into a new stretch. The counters are continuous and increasing across the run. After the fix, all 104/107 files should be used.

**Each pair keeps its own peak position, which is expected here.** The run uses
`include_offset=False`, so every pixel pair keeps its own delay. The search centres on
the tallest peak of all pairs pooled together; that peak comes from 82,339 and 83,337,
which land at 0. Pair 83,338 sits at −5.9 ns. With `_alt` the same pair sat at
−25.25 ns, which is your −25110 ps.

**Fits on the full sensor (`_alt_clean` data):**
- The window is ±5 ns around the tallest 100 ps bin (−5850 ps), because the board offset moves the peak.
- Pair 83,338: centre −5843.1 ± 2.1 ps, σ 114.5 ± 2.1 ps.
- Combined group: centre −5843.1 ± 8.2 ps, σ 105.6 ± 8.3 ps.

**Calls that raise at baseline:**
- `fit_with_gaussian_lmfit` and `fit_with_gaussian_lmfit_with_stats`: `TypeError`, because lmfit returns `stderr=None`.
- `fit_with_gaussian_all` on the group: `RuntimeError` (maxfev reached).

**Timings:**

| Step | Time (s) |
|---|---|
| Unpack 100 single-board files (2.6 GB) | 31.5 |
| Unpack 107 + 104 full-sensor files (16 GB) | 188 |
| Single-board differences, 1 pair | 27.6 |
| Single-board differences, 9 pairs | 35.3 |
| Single-board sensor population | 21.3 |
| Full sensor, `_alt_clean` | 247 |
| Full-sensor population | 97 |

The unpacking times include hashing every array.
