# daplis code audit — 2026-12-10

Audited: branch `develop` at `30148ca` (setuptools_scm version 1.4.5 locally), **plus the uncommitted working tree** (17 modified and 5 untracked paths, including +4,270 lines in `delta_t.py`). This is the code as it sits on disk today, not the last commit. The audit was read-only.

## Verdict

The core pipeline decodes correctly: unpack → calibrate → pairwise differences. On the real test file, the per-pair differences were reproduced exactly by an independent implementation.

The problems sit around that core:
- **Re-runs silently double-count.** A run that was interrupted and then re-run counts part of the data twice (B1).
- **Wrong results with no error.** Two analysis paths produce wrong numbers without complaint: cross-talk collection (B2) and the full-sensor hot-pixel mask (B3).
- **Code that cannot run.** Three modules can no longer run at all (B36, B37).
- **Fit uncertainties are understated.** Errors on high-contrast peaks come out 3–5× too small, and the lmfit default biases σ and contrast (B25, B26).
- **Tests do not check values.** The suite (83 tests, all green) checks that files exist, not that numbers are right: 5 of 6 deliberate corruptions of the core went unnoticed.

**Rewrite?** No. The only slow kernel (`calc_diff`) is slow because it is a Python loop, not because of the language. A 30-line numpy version is 8–12× faster and gives identical output. After that fix, the run is bound by I/O and saving, which another language would not speed up.

## How this was checked

- **Read in full by the lead:** `unpack.py`, `calc_diff.py`, `utils.py`, `calibrate.py`, `delta_t.py` lines 1–900 (single-board and 1-to-1 pipelines). Also packaging, CI workflows, `__init__.py`, `.gitignore`.
- **Read in full by five independent reviewers**, each given only the code and the facts above:
  - (1) `delta_t.py` 894–3475 (legacy full-sensor function and `_alt`)
  - (2) `delta_t.py` 3475–6044 (`_alt_clean`, plotting)
  - (3) `fits.py`
  - (4) `sensor_plot.py`, `cross_talk.py`, `data_quality.py`, `compact_share.py`, `mp_analysis.py`
  - (5) tests, documentation, CHANGELOG, example notebooks, packaging and CI
  - Several reviewers ran probes on synthetic two-board `.dat` files and on the bundled test data.
- **Run by the lead** on a scratch copy of the working tree, never in the repository:
  - Python 3.11.5, numpy 2.4.3, pandas 3.0.1, pyarrow 23.0.1, from the `daplis` venv. pytest 9.1.1 was borrowed from a sibling venv's files, because the `daplis` venv has no pytest.
  - The full test suite.
  - `ruff 0.17.6`, with the project config and with bug/security/complexity rules (`F,E9,B,S,C90,PLE,PERF`).
  - A hot-path benchmark with a same-language fast version.
  - Edge-case probes: interrupted run, re-calibration, truncated, empty and mis-set files, failed lookups.
  - Three mutation checks; the tests reviewer ran three more.
- **Verification:** every High finding, and every finding that drives a recommendation, was re-checked by re-reading the cited lines or re-running. Findings marked *(reviewer)* were measured by a reviewer and the cited code was re-read, but the measurement was not repeated. Findings marked *(reviewer, not re-checked)* rest on the reviewer alone.
- **Not done:**
  - No real LinoSPAD2 hardware data beyond the 23 MB test file, and no real two-board acquisition. Full-sensor findings rest on synthetic data and on the code's own statements about the hardware (e.g. "a cycle is an odd number of ticks").
  - No Linux/macOS run, and no Python other than 3.11.
  - No package build (sdist contents are inferred).
  - No dependency vulnerability scan (no scanner installed).
  - No docs build.
  - `gh` was not used, so CI history was not checked.
  - Example notebooks were checked for stale calls, not executed.
- **Severity:** **High** = wrong results or lost work in normal use. **Medium** = wrong in a plausible situation, or a real cost. **Low** = cosmetic, latent or rare.

## 1. Bugs

### 1a. Single-board pipeline, calibration, utilities

| # | Sev. | Where | Problem (and fix) |
|---|---|---|---|
| B1 | **High** | `delta_t.py:369-378, 533-552` (same at 694-703, 853-872) | **An interrupted run is double-counted on re-run, even with `rewrite=True`.** The run appends each data file to `delta_ts_data/<name>_0.feather`. `rewrite` deletes only the combined `<name>.feather`, so a numbered file left by a crash, `KeyboardInterrupt` or bad file (B8) is appended to again. *Measured:* 2 files gave 30 differences; interrupting at file 2 and re-running gave **45**, because file 1 was counted twice. No warning is printed. **Fix:** at start, delete `<name>_<digits>.feather` (as `_alt_clean` does at 4234, but with a digits-only pattern, see B20). |
| B2 | **High** | `cross_talk.py:1266-1279, 1286-1299` vs signature `:53-67` | **`zero_to_cross_talk_collect` passes arguments to `_collect_cross_talk` by position, one slot off**, because `cycle_length` is skipped. *(reviewer, binding verified by lead.)* Effects: <ul><li>`include_offset` lands in `cycle_length`, so every cycle offset becomes 0 and all cycles are stacked on one 4 ms time base. That breaks the sorted-input assumption of `calc_diff`.</li><li>`apply_calibration=True` arrives as `include_offset`, and `absolute_timestamps` arrives as `apply_calibration=False`, so no TDC calibration is applied.</li></ul>*Measured:* 9,919 saved differences against 387 with the intended arguments; 17 of 20 pairs wrong. Every cross-talk probability from this path is wrong. **Fix:** call with keywords. When doing so, remove one of the two pixel-address corrections (1232-1237 and inside `_collect_cross_talk` 137-142), or pixel *c* becomes 127−*c*. |
| B3 | **High** | `sensor_plot.py:155-166`, called with `correct_pix_address=True` at `:1390` | **Full-sensor population masks the wrong pixels on board 2.** The pixel order is reversed (155-160) *before* the hot-pixel mask is applied (163-165). The mask files are in raw numbering, as `delta_t.py:399-410` assumes. *(reviewer measured; lead verified order.)* On the test file, NL11 #33, 11 ordinary pixels were zeroed. The real hot pixels (85,698 / 40,035 / 25,738 counts against a median of 568) stayed and are reported as beam "peaks". This is new in the uncommitted work for the full-sensor plot; `plot_sensor_population(correct_pix_address=True)` already had it at HEAD. The wrong array is also cached (B39). **Fix:** apply the mask before reordering. |
| B4 | Medium | `calibrate.py:278-298` | **TDC calibration averages whatever `*.csv` is in the folder, and never removes its own numbered files.** <ul><li>The clean-up pattern is split over two lines (294-295), so the second f-string is a no-op and `glob("TDC_db_mb")` matches nothing. *Measured:* `TDC_NL11_#33_2212b_0.csv` remains after each run.</li><li>Averaging uses `glob("*.csv")` (278). A second calibration in the same folder therefore averages the previous result and stale numbered files into the new one. Any unrelated CSV crashes it (*measured:* `ValueError: Unable to coerce to DataFrame`).</li></ul>**Fix:** join the pattern, and average only this run's `TDC_<db>_<mb>_<fw>_<digits>.csv`. |
| B5 | Medium | `delta_t.py:583, 623-624` | **`calculate_and_save_timestamp_differences_1v1` accepts `apply_mask` and ignores it.** *Measured:* with `apply_mask=True`, a pair containing masked pixel 15 is computed and saved (277 rows). **Fix:** honour it (drop a pair if either pixel is masked) or remove the parameter. |
| B6 | Medium | `utils.py:78-88`, `calibrate.py:892-926`, and every public function that calls `os.chdir(path)` | **The working directory is changed and not restored.** On a failed lookup it is left *inside the installed package*. *Measured:* after a missing mask or calibration, cwd is `src/daplis/params/masks` or `…/calibration_data`, so later relative writes from a notebook land inside the package. Plain success also leaves cwd in the data folder. That is why relative `path` arguments break (B21) and why tests pass only in order (T4). **Fix:** build absolute paths, and do not `chdir`; at minimum use `try/finally`. |
| B7 | Low | `utils.py:86` | `apply_mask` globs `*{db}_{mb}*`, so `"#2"` matches both `mask_B7d_#28` and `#29`. *Measured:* it returns one of them depending on directory order. **Fix:** match the exact file name. |
| B8 | Medium | `unpack.py:92-104, 172-205` | **A truncated or half-written file aborts the whole run.** *Measured:* `ValueError: cannot reshape array of size 5849750 into shape (299,65,300)`. The data files already processed sit in numbered files, which B1 then double-counts. A wrong `timestamps` gives the same opaque reshape error. **Fix:** drop the incomplete last cycle with a warning (as `calibrate._read_raw_data` does), and say "timestamps setting does not match file size" when nothing fits. |
| B9 | Low | `delta_t.py:436-437, 751-752` | `cycle_length=None` is estimated once, from the first file's largest **uncalibrated** timestamp. Cycles are then joined back to back, so a photon at the end of cycle *k* and one at the start of *k+1* can be paired as a coincidence. These pairs are only a background contribution of order window/cycle, but they are not physical. An empty first file makes `np.max` raise. *(read.)* |
| B10 | Low | `utils.py:373`, `delta_t.py:395-397, 719-721`, `sensor_plot.py:116`, `cross_talk.py:1226` | A library function calls `sys.exit()` (existing file with `rewrite=False`, unknown firmware). In Jupyter this raises `SystemExit`, and an unknown firmware prints a line instead of raising `ValueError`. |

### 1b. Full-sensor (two-board) pipelines in `delta_t.py`

| # | Sev. | Where | Problem (and fix) |
|---|---|---|---|
| B12 | **High** | `delta_t.py:2688-2689` (`_alt`) | **The half-cycle grid is rounded down** (`step = increment // 2`). With an odd per-cycle tick increment, which the `_alt_clean` comment at 4515 says real cycles have, the board-to-board phase drifts by 0.5 tick (3.75 ns) per half-cycle of start delay. *(reviewer ran it; lead verified the line and the fixed sibling.)* *Measured on synthetic data:* <ul><li>increment 533,333 with a 0.4 s start delay: "No significant coincidence offset", then `RuntimeError`.</li><li>increment 533,334: offset exact.</li><li>Odd increment with a short delay: the peak is saved at −15 ns instead of 0.</li></ul>**Fix:** `increment / 2.0`, as in `_alt_clean`. |
| B13 | Medium | `delta_t.py:2799-2824, 3238-3282` (`_alt`) | **`_alt` never passes `tick_ref`**, so photon times carry the full counter age, in float64 ps. Float64 spacing is 0.5 ps after 1 h of counter age, 4 ps after 10 h and 64 ps after 100 h (lead-computed). *(reviewer ran it, 7-day-old counter:)* differences collapsed onto ~125 ps steps and the peak width grew from 100 to 112 ps. `_alt_clean` passes it (4600, 4614). **Fix:** pass `tick_ref` as `_alt_clean` does. |
| B14 | Medium | `delta_t.py:4461-4468` vs docstring `:4065-4071` | **`_alt_clean` caps the offset search at `delta_window`**, although its docstring says `delta_window` "no longer has any part in finding the offset". *(reviewer ran it:)* a 30 ns cable delay with `delta_window=20e3` raised `RuntimeError` with nothing saved; with 50e3 the offset came out to 1 ps. A typical ±5 ns HBT window therefore fails on any setup with more than 5 ns of skew. **Fix:** drop the cap when `centre_on_peak=True`, or correct the docstring. |
| B15 | Medium | `delta_t.py:3475-3514` with `_peak_shape` `3611ff` | **The peak test's false-alarm rate is about 10× its nominal 1e-3 at low counts.** The threshold is a Gaussian tail, but the statistic `(max−median)/√median` is applied to Poisson counts of 1–5 per bin. *(reviewer measured on pure background:)* 10.5% acceptance at λ=2 over 1,000 bins, and 8–13% over 20,000 bins. The rate is also per test, while up to ~50 tests run per search. A noise spike accepted as "coincidence peak" is then centred at 0 by `centre_on_peak`. **Fix:** use a Poisson tail (`scipy.stats.poisson.sf`) and count all tests. The CHANGELOG's description of this test is also wrong (D2). |
| B16 | Medium | `delta_t.py:2606-2612` (`_alt`), `4421-4427` (`_alt_clean`) | Stretches of the two boards are paired **by list position** (`zip`). One extra stretch on one board, for example a short test acquisition or a gap in file numbers, shifts every later pairing onto unrelated data. Only a warning is printed. *(reviewer ran the segment logic; not re-checked.)* **Fix:** pair by overlap of absolute-tick spans. |
| B17 | Medium | `delta_t.py:1516-1547` (`_timeline_segments`, shared) | A counter restart is detected only when the new counter is *below* the previous stretch's last tick. Reconfiguring and recording 2 minutes later merges two acquisitions into one stretch with one offset. *(reviewer ran it on synthetic ticks; not re-checked.)* |
| B18 | Medium | `delta_t.py:2418` (`_alt`), `2860`/`3087`, `4586-4652` (`_alt_clean`) | **A late failure in a long full-sensor run loses everything.** `rewrite=True` deletes the old result before any validation, so a bad pixel number (≥256 on the left board is never checked), a missing calibration, or a failed offset search leaves nothing. Separately, one stretch with no photons in a requested pixel raises inside the stretch loop and discards all earlier stretches. *(reviewer, read.)* **Fix:** validate first; delete the old result only on success; skip a dark stretch with a warning. |
| B19 | Medium | `delta_t.py:5506, 5797, 5806` vs writers `:363, 2395, 4204` | The plotting functions rebuild the `.feather` name from files sorted by **modification time**; the writers sort by **name**. *(reviewer ran it:)* reversed mtimes, or a restarted GUI file counter, raise `FileNotFoundError`. **Fix:** share one helper for the output name. |
| B20 | Medium | `delta_t.py:4234-4243` | `_alt_clean` silently deletes `delta_ts_data/<name>_*.feather`, so a user's `<name>_old.feather` or `<name>_centred.feather` is removed at the next run, even with `rewrite=False`. **Fix:** match `_<digits>.feather` only. |
| B21 | Medium | `delta_t.py:5503-5512, 5574-5588, 5620-5625, 5700-5703, 5974-5978` | Plotting functions (*reviewer ran each*): <ul><li>An absolute `ft_file` writes the PNG into `delta_ts_data/`, not `results/`; a relative one crashes; `rewrite` is ignored with `ft_file`.</li><li>A relative `path` crashes after the first subplot.</li><li>A pair given in reverse order (`[20,10]`) is skipped silently and "Plot is saved" is still printed.</li><li>`savefig` runs inside the pair loop: 28 saves took 63 s, against 2.3 s for one.</li><li>Figures are never closed.</li><li>Bins start at `min(data)`, which on uncalibrated data gives one doubled bin.</li></ul> |
| B22 | Low | `delta_t.py:5936-5966`, `compact_share.py:426-431, 466-467` | "Peak in 2 ns window" sums ±5 bins, about ±90 ps. *Measured:* the title showed 1,679 where 5,000 lay within ±1 ns. The two-pixel title computes `256+255−p`, which is wrong for `_alt` / `_alt_clean` keys ("100,300" is titled "100,211"). In `compact_share`, `np.delete` on an (N,1) array also deletes element 0. *(reviewer.)* |
| B23 | Low | `delta_t.py:894-1243, 1660-1754` | The legacy `calculate_and_save_timestamp_differences_full_sensor` raises `TypeError` on the first file: 7 arguments to a 5-parameter unpacker, and a 3-tuple unpacked into 2 names (1065-1075, 1097-1107). It does so *after* deleting the old result (1044). `_collect_board_timeline` is unused. **Fix:** delete both, or make the function raise "removed, use `_alt_clean`". |
| B24 | Low | `delta_t.py:5539-5544, 5663-5674, 6028-6044, 3541-3608` | <ul><li>`correct_pix_address` modifies the caller's list in place, so re-running a cell double-corrects it.</li><li>`same_y` has no effect.</li><li>`unpickle_plot` raises `UnboundLocalError` on a figure without axes.</li><li>`timestamps=None` inference is ambiguous for 128/200/300 and can match a wrong value for files without absolute timestamps.</li></ul>*(reviewer.)* |

### 1c. Fitting (`fits.py`)

| # | Sev. | Where | Problem (and fix) |
|---|---|---|---|
| B25 | **High** | `utils.py:207-210`, used at `fits.py:545, 557, 868, 878, 1216, 1223, 1695, 1732` | **Reported μ and σ errors are 3–5× too small for high-contrast (cross-talk-like) peaks.** `curve_fit` is called without `sigma=`, so `pcov` is scaled by the residual variance of the many background bins, not by the variance of the peak bins. *(reviewer Monte Carlo; lead verified that no weights are passed.)* At background 5/bin, height 300, σ=100 ps: reported σ error 0.51 ps against a true scatter of 1.72 ps. Low-contrast HBT peaks and the contrast error are fine. **Fix:** pass `sigma=np.sqrt(np.maximum(y, 1))` with `absolute_sigma=True`, or fit a Poisson likelihood. |
| B26 | **High** | `fits.py:2106-2112, 2517-2523` (lmfit), `534, 545` (all paths) | **σ and contrast are biased by the bin width; the lmfit default makes it severe.** The model is evaluated at bin centres, so σ_fit² ≈ σ² + w²/12. *(reviewer ran it:)* <ul><li>With `multiplier=7` (125 ps bins, the notebooks' value): σ is +6.5% and contrast −6%.</li><li>The lmfit default `multiplier=None` picks the bin width by Scott's rule over the whole ±5 ns window, which is dominated by flat background. That gave 250 ps bins: σ 128.8 instead of 100 ps (+29%), contrast 773% instead of 1000%.</li><li>The Scott width is also reused for every later pair.</li><li>It becomes 0 for large N, so the function returns `{}`, and it crashes lmfit for sparse pairs.</li></ul>**Fix:** default to a fixed multiple of 7 TDC bins (125 ps), and integrate the Gaussian over the bin (erf difference). |
| B27 | Medium | `fits.py:523-527, 1117-1121, 1662-1666, 2115-2119` | **Comb artefact.** Saved differences are integer ps, and bins of 17.857·k ps hold alternately 17 or 18 integers. *Measured on `test.feather`:* a 7% bin-to-bin modulation against 3.8% Poisson noise. χ²/ndf rises from 1.0 to about 1.7 at multipliers 1–2, so the lmfit_with_stats diagnostics flag good fits as bad. Only multiples of 7 are clean. *(reviewer.)* |
| B28 | Medium | `utils.py:197-204`; `fits.py:581, 613, 902, 1238, 2137-2139` | The initial guess takes μ from the single highest bin, and σ is reported signed. *(reviewer Monte Carlo, ~4σ HBT peak:)* 53% of fits lock more than 3σ away from the true peak, and 20% return a negative σ that is printed as-is. On a flat pair with no peak, `fit_with_gaussian` reported "Peak at −1520 ps, contrast 38.7%" with no warning. **Fix:** report `abs(σ)`, seed μ from a smoothed histogram or the expected position, and add the significance check `full_sensor` already has. |
| B29 | Medium | `fits.py:2209-2234` (and 2631-2651) | When lmfit returns `stderr=None`, which happens on sparse pairs, `error_propagation_division(None, …)` raises `TypeError` *before* the `try` at 2235. The `except TypeError: continue` cannot catch it, and the loop over pairs ends. *(reviewer ran it; lead verified the order.)* |
| B30 | Medium | `fits.py:1132-1174, 1216, 1235, 1250` | `fit_with_gaussian_all`: <ul><li>`find_peaks(height=1.2·median)` finds every noise maximum: 47 on a flat pair, then `labels[k]` raises `IndexError` after 7.</li><li>On the real `test.feather` one physical peak was found three times, and the result columns collide.</li><li>There is no handling for a failed fit.</li></ul>*(reviewer.)* |
| B31 | Medium | `fits.py:2917-2920` | `unpickle_fit` applies its regex to the dict **keys** ("Histogram", "Fit_1"), not to the legend labels, so it never returns fit parameters, despite its docstring. *(reviewer ran it; lead verified the line.)* |
| B32 | Medium | `fits.py:481-495, 852-868` | A pair that has data, but none inside `[range_left, range_right]`, reaches `np.min(empty)` and raises `ValueError`, which aborts all remaining pairs. `_combine` has no checks at all. *(reviewer ran it.)* |
| B33 | Medium | `fits.py:2150, 2540` | The lmfit weights `1/√max(N,1)` (Neyman χ²) pull the background down at low counts. *(reviewer ran it:)* at background 2/bin, intercept −32% and contrast 1481% against a true 1000%. **Fix:** Poisson likelihood, or weights from the model. |
| B34 | Medium | `fits.py:1864-1873` | The `full_sensor` scan always has a window edge at 0 ps, so a peak at Δt≈0 is split between [−100,0] and [0,100] ns. *Measured:* μ stuck at the 89 ps bound. That covers every same-board peak and every offset-calibrated cross-board peak. *(reviewer.)* |
| B35 | Low | `fits.py:2080-2101, 2166-2172, 2213-2217, 2576-2584, 1684-1697`; `utils.py:413-422` | *(reviewer)* <ul><li>The lmfit SNR divides by background noise taken with ~50 ps bins, whatever the signal bin width (1.6× too high at multiplier 7).</li><li>The plotted curve and the contrast ignore the fitted slope.</li><li>The `_with_stats` reliability check flags every centred peak.</li><li>Windows narrower than ±85 ps fail with "initial guess outside bounds".</li><li>`error_propagation_division` subtracts the covariance term with the wrong sign. That is latent, because no caller passes `rho_xy`.</li></ul> |

### 1d. Other analysis modules

| # | Sev. | Where | Problem (and fix) |
|---|---|---|---|
| B36 | **High** | `mp_analysis.py:509-534, 370-376, 463, 348` | **`MpWizard` produces an empty result and reports success.** It builds the old 3-D array and calls `cd.calculate_differences(data_all, self.pixels, self.pix_coor)` against the current dict-based signature. The `IndexError` is caught by `except Exception` and printed, and then "finished … combined into `combined.feather`" is printed. *(reviewer measured a (0,0) output; lead verified the call.)* Also: <ul><li>The hot-pixel mask is computed and discarded.</li><li>The calibration always uses the 2212b mapping.</li><li>The path is Windows-only.</li><li>`delta_window` is unused, and no cycle offsets are applied.</li></ul>**Fix:** rebuild it on `delta_t`'s per-file function, or remove it. |
| B37 | **High** | `data_quality.py:150-169, 306-324, 425-433`; `compact_share.py:166-184` | **The main functions of `data_quality` and `compact_share` crash at once**, with `TypeError: unpack_binary_data() takes from 4 to 5 positional arguments but 7 were given` (verified). The code after the call also assumes the old data layout: `-2` cycle markers, the old `calc_diff` signature, a hard-coded 2,200 cycles. **Fix:** port or remove these modules; they are not tested (T2). |
| B38 | Medium | `sensor_plot.py:282-306` | `plot_single_pix_hist` bins in ps (up to 4e9) but plots raw TDC codes, which are 17.857× smaller. All data falls in the first 13 of 223 bins, and the "Time (ps)" axis is wrong by 17.857×. This is the same at HEAD. Figures are never closed in the files × pixels loop. *(reviewer.)* |
| B39 | Medium | `sensor_plot.py:507-524, 860-871, 1328-1339` | **A stale sensor-population cache is replotted.** The `.npy` cache is keyed only by the file range. A parameter mismatch prints a warning and then plots the saved numbers anyway (*measured:* `apply_hot_pixel_mask=False` replotted the masked data; `timestamps=512` on 300-timestamp data "succeeded"). Re-acquired data under the same names are replotted silently. **Fix:** recollect on mismatch; include file sizes and mtimes in the metadata. *(reviewer.)* |
| B40 | Medium | `cross_talk.py:1361-1364, 448, 451-476, 506` | <ul><li>`zero_to_cross_talk_plot` normalises by `glob("*.txt")[0]`, i.e. whichever sensor population sorts first, not this dataset's. After a 10-file and a 20-file collection, CT can come out about 2× too high.</li><li>The peak window (μ±2σ) and background window (μ+1 ns ±2σ) overlap when σ>250 ps.</li><li>A negative fitted σ empties both windows and records CT=0.</li><li>`senpop=None` raises `NameError`.</li></ul>*(reviewer, read; not re-checked.)* |
| B41 | Low | `cross_talk.py:788-792`; `compact_share.py:303`; `sensor_plot.py:174-183` | <ul><li>The "DCR without hot pixels" average counts masked pixels as 0 cps (4.3% low on #33).</li><li>`compact_share.plot_shared(app_mask=True)` builds `…/compact_share.py/../..`, which fails on POSIX.</li><li>Rates use the last file's cycle count for every file, and become inf when a file has no valid timestamps.</li></ul>*(reviewer.)* |

**Checked and clean:**
- Bit decoding and the 2212b/2212s TDC→pixel maps are correct everywhere except `mp_analysis` (B36).
- Calibration indexing and the per-cycle `offsets[mask]` alignment are correct in `delta_t` and `cross_talk`.
- The moving-window kernel returns exactly the pairs a brute-force search finds, in the same order (lead, on real data and synthetic data up to 5×10⁵ photons per pixel).
- Pixel timestamps are sorted after offsets are added (0 descending steps on the test file).
- Column keys follow t_b − t_a with a<b; the offset signs in `delta_t`, `fits` and the full-sensor code agree.
- The full-sensor pixel remap matches `correct_pixels_address`.
- `_alt_clean` recovered an injected board offset to within 1 ps on synthetic data.
- Symmetric pairs are not double-counted.
- No int32 overflow paths were found.

## 2. Security

| # | Sev. | Where | Problem (and fix) |
|---|---|---|---|
| S1 | Medium | `.github/workflows/documentation.yml:3-4, 9, 13, 25` | The workflow-level `permissions: contents: write` applies on every push and same-repo pull request, and the checkout persists that token while `pip install -e ".[docs]"` runs third-party build code. Only the deploy step needs write access. The actions are old Node16-era `@v3`. **Fix:** default to `contents: read` and grant write to the deploy job only; update the actions. |
| S2 | Low | all workflows | Actions are pinned by tag, and `pypa/gh-action-pypi-publish@release/v1` is a branch. `tests.yml` sets no default `permissions`. The publish job itself is sound: OIDC trusted publishing in a `pypi` environment, gated on tests and a CHANGELOG check. **Fix:** pin by SHA (Dependabot can maintain them). |
| S3 | Low | `delta_t.py:6018`, `fits.py:2879`, `sensor_plot.py:1491`, `cross_talk.py:852, 1484`, `utils.py:137` | Six `unpickle_*` helpers call `pickle.load` on a user-given path, which runs arbitrary code if someone opens a `.pkl` they were sent. They are meant for the user's own output; add a docstring warning. |
| S4 | Low | `cross_talk.py:1031, 1118` | `eval(key)` parses keys such as `"(195, 196)"` read back from saved results. Use `ast.literal_eval`. |

No secrets, shell or subprocess calls, network code, or `exec` were found in `src/`. `__init__.py:38-46` swallows every exception from `komorebi_mpl`; this is harmless but hides a broken style dependency.

## 3. Speed, and whether to rewrite

Measured on a scratch copy: Windows 10, Python 3.11.5, numpy 2.4.3, 16 logical cores, using the bundled 23.4 MB 2212b file (300 cycles × 300 timestamps).

| Step | Measured | Note |
|---|---|---|
| `unpack_binary_data`, 23.4 MB | 88 ms | |
| `unpack_binary_data`, 187 MB | 822 ms; peak memory **5.0× file size** | int64 timestamps + int8 pixels + intermediates |
| Select and calibrate 12 pixels | 11 ms | |
| `calc_diff.calculate_differences`, 66 pairs (12 busiest pixels, incl. hot ones) | **1.38 s** | pure-Python loop |
| Same, numpy `searchsorted` version (30 lines, throwaway) | **0.115 s**, output **identical** | 12× |
| One pair, synthetic, 2×10⁴ / 10⁵ / 5×10⁵ photons per pixel | 13 / 63 / 324 ms → 1.2 / 6.8 / 41 ms | 8–11×, identical every time |
| Saving: append by read-concat-rewrite until 100 MB | **122 ms per data file**, against 6 ms for a plain write | 20× |
| `collect_and_plot_timestamp_differences`, 8 pixels (28 pairs) | 63 s, against 2.3 s with one `savefig` at the end *(reviewer)* | `savefig` inside the loop |
| `fits.*` figures never closed | +5.4 MB per figure; 4.6 MB `.pkl` each *(reviewer)* | grows with the number of pairs |
| `_alt` offset search | every file unpacked 2–4× *(reviewer, read)* | retries restart from file 0 |

**Per data file**, single-board path with the test file's 66 pairs: about 1.5 s today (unpack 0.09 + select 0.01 + `calc_diff` 1.38 + save 0.06). With the numpy kernel this falls to about 0.3 s. *(This is a sum of measured parts, not a measured end-to-end run.)* `calc_diff` time grows linearly with the number of pairs, so wide pixel groups (hundreds of pairs) are where today's code spends almost all its time.

**Findings:**
- **P1 (Medium).** `calc_diff.py:225-251, 313-332`: the moving window is a Python loop that indexes `data[f"{pix}"]` per element. Replace it with `lo = searchsorted(t2, t1-w, "left")`, `hi = searchsorted(t2, t1+w, "right")` and a `repeat`/`arange` expansion. This reproduces the current output bit for bit. The unused `cycle_length` parameter can go.
- **P2 (Medium).** `delta_t.py:533-552, 853-872`: append-by-rewrite of up to 100 MB costs 20× a plain write. That cost grows with the run, and a crash mid-rewrite loses the file. Write each data file's table as its own numbered file, which the combiner already streams; this also removes the cause of B1.
- **P3 (Low).** `unpack.py:83-87, 184-185`: the int64 timestamp copy and `np.delete` (absolute-timestamp path) make peak memory 5× the file. Reshape and slice as `calibrate._read_raw_data:101-105` already does, and keep int32 until calibration.
- **P4 (Medium).** Plotting (B21) and fits (B25-area figures): save once and close each figure (`plt.close(fig)`).

**Recommendation: fix in place; do not port.**
1. The only compute-bound step is slow because of a Python loop over elements. The numpy version is 8–12× faster with identical output.
2. After that, each cycle is dominated by reading the file (I/O and memory bandwidth in `np.fromfile` and the masks) and by saving and plotting. Another language does not change those; the changes in P2–P4 do.
3. A compiled extension (e.g. numba) is worth considering only if, after P1, a profile of a real wide-group run (thousands of pairs per file) still shows `calc_diff` dominating. *That speed-up is not measured and not expected to matter.*

**Staged plan:**
- (a) First pin behaviour: add a golden-value test of `calculate_differences` on the test file (T1).
- (b) Swap in the `searchsorted` kernel behind the same signature, and check the test passes unchanged.
- (c) Switch saving to one numbered file per data file.
- (d) Re-measure a real multi-file run. Stop if unpack + save is now ≥50% of the wall time.

## 4. Tests

The suite passed: **83 passed, 0 skipped, 0 failed in 57 s** (Python 3.11.5, scratch copy). There are no skip guards, no network access and no machine-wide writes.

**Surviving mutations** (deliberate bugs the suite did not catch):

| Mutation | Result |
|---|---|
| `calc_diff`: sign of every difference flipped (t_a − t_b) | **survived**: 28/28 delta-t and cross-talk tests pass (lead) |
| `delta_t`: calibration row of pixel 0 used for every pixel | **survived**: 28/28 (lead) |
| `unpack`: timestamp mask `0xFFFFFFF` → `0xFFF` | **survived** *(reviewer)* |
| `calc_diff` 1v1: every difference set to 0 | **survived** *(reviewer)* |
| `utils.gaussian` returns a flat line | **survived**: fit tests pass *(reviewer)* |
| `delta_t`: per-cycle offsets dropped | caught (1 failure) (lead) |

| # | Sev. | Problem |
|---|---|---|
| T1 | **High** | Nothing asserts a decoded timestamp, a time difference, a calibrated value, a fitted μ/σ, or a pixel count against a known value. `test_unpack.py:38-41` checks shape and dtype only; `test_delta_t.py:417-457` checks that the file exists and its column names; every fit test checks only that a PNG or PKL exists. **Fix:** <ul><li>a 3-cycle synthetic `.dat` with hand-placed words (decode test);</li><li>a two-pixel known-offset case (difference test with sign);</li><li>golden values (number and mean of differences per pair) on the bundled file;</li><li>a synthetic Gaussian+flat fit with known parameters.</li></ul> |
| T2 | Medium | Untested public code: `unpack_binary_data_with_absolute_timestamps` (the 64-bit counter rebuild, which had a bug fixed in 1.5.0), `calibrate_and_save_TDC_data`, all full-sensor public functions, `fit_with_gaussian_full_sensor`, `fit_with_gaussian_lmfit_with_stats`, and all of `data_quality`, `compact_share` and `mp_analysis`. That is why B36/B37 went unnoticed. `test_delta_t_clean.py` is value-based and good, but covers only `_alt_clean`'s private helpers. |
| T3 | Medium | Tests that pass for the wrong reason: <ul><li>The 1v1 mis-pairing fix (`preserve_pairs=True`) has no regression test: `test_delta_t.py:401` uses an already sorted, unique list.</li><li>`test_b_deltas_save_negative` (77-96) claims to test an invalid firmware, but hits the `rewrite` type check.</li><li>`test_cross_talk.py:23` runs 2212b data as `"2212s"`.</li></ul> |
| T4 | Medium | Tests write into `tests/test_data` in the source tree and depend on each other's order and on the cwd the code leaves behind (B6). <ul><li>`tearDownClass` lacks `@classmethod` and runs `rmtree` without `ignore_errors`. Running one fit test alone ERRORs in teardown and leaves `results/fits/*.png`.</li><li>The untracked `tests/test_data/tests/test_data/senpop_data/` is an orphan from an earlier version of `plot_sensor_population` (the current code no longer creates it).</li></ul>**Fix:** pytest `tmp_path` fixtures with a copied `.dat`. |

## 5. Documentation

| # | Sev. | Problem |
|---|---|---|
| D1 | Medium | **All six example notebooks call functions or arguments that no longer exist**, so they fail on the first real cell: `calculate_and_save_timestamp_differences_fast`, `fit_with_gaussian_fancy`, `window=`, `show_fig=`, `fit_peaks=`, `threshold_multiplier=`, `app_mask=`, and `unpickle_fit(...)` used as a dict although it returns a tuple. *(reviewer, read code cells.)* |
| D2 | Medium | The CHANGELOG [Unreleased] section: <ul><li>It says the peak threshold is `5 + √(2 ln bins)` σ, "stricter than the flat 5σ". The code uses a Bonferroni Gaussian tail: 4.26σ at 100 bins, 5.33σ at 20,000, so it is looser than 5σ on the common rungs.</li><li>It says `_full_sensor_alt` is "unchanged", but it gained `offset_files`, `known_offset_ps` and a new return value.</li><li>It does not mention `calibrate_and_save_TDC_data(absolute_timestamps=)`, `preserve_pairs`, the replaced `mask_B7d_#29.txt` (all 12 pixels changed), or the re-made `TDC_NL11_#21_2212b.csv`. These change results for users of those boards.</li></ul> |
| D3 | Medium | `README.md` installs with `pip install -r requirements.txt`, which pins `numpy==1.25.2` and `pandas==2.0.3` (no wheels for Python 3.12/3.13) and `pyarrow==17.0.0` (none for 3.13), although `pyproject.toml` claims 3.9–3.13. The file also omits `seaborn` and lists `setuptools`. *(Wheel availability is from release metadata, not run.)* **Fix:** README → `pip install daplis` / `pip install -e .`; drop or regenerate `requirements.txt`. |
| D4 | Medium | API docs: <ul><li>`docs/daplis.rst` lists a `plot_tmsp` module that does not exist (its stub documents `sensor_plot`).</li><li>`data_quality`, `compact_share`, `mp_analysis` and `utils` are not documented.</li><li>`docs/index.rst:20` references a missing `examples` page.</li><li>`docs/modules.rst` lists `setup` and `tests`.</li><li>The `sphinx-apidoc -o docs src/daplis/functions/` step in CI names modules `functions.*` and overwrites `modules.rst` with output nobody includes. *(Plausible from sphinx-apidoc behaviour; docs build not run.)*</li></ul> |
| D5 | Low | Module docstrings list removed or renamed functions: <ul><li>`calibrate.py:17-33`: `calibrate_and_save_TDC_calibration` and three commented-out functions.</li><li>`sensor_plot.py:21-24`.</li><li>`utils.py:25`: `_correct_pix_address`, whose real name is `__correct_pix_address`.</li></ul>They also omit `_full_sensor_alt_clean`, `fit_with_gaussian_lmfit_with_stats` and `unpickle_cross_talk`. `delta_t.py:29-34` still says the broken legacy full-sensor function "works with 2208, 2212s and 2212b" (B23). |
| D6 | Low | <ul><li>`docs/installation.md`: `ENVIRONMENTScripts/activate` (missing separator).</li><li>The README says delta_t saves `.csv` (it saves `.feather`).</li><li>`docs/intro.md` says "3D matrix" (two 2D arrays).</li><li>CHANGELOG: `unpickle_sensor_plot` and `unpack_calibration_data` do not exist; one broken bullet at line 254; missing link definitions for 1.0.0 and 0.9.9.</li><li>README badges point at the old repo name `LinoSPAD2`.</li></ul> |

Checked and correct: the README release procedure matches `publish.yml` and `tools/changelog.py`; the "40 MB" fixture size (41.9 MB) and "six tests read test.feather" claims hold; most [Unreleased] entries for `sensor_plot`, `unpack` and `_alt_clean` match the code.

## 6. Structure and repository hygiene

| # | Sev. | Problem |
|---|---|---|
| H1 | **High** | **The CI lint job fails on the current working tree** (verified: `ruff check` with the project config gives 10 errors). They are B007 at `delta_t.py:2886`, D205/D209 in the untracked `tests/test_delta_t_clean.py`, and UP032 in `test_plot_tmsp.py` / `test_unpack.py`. Committing as-is blocks both `tests.yml` and the release gate in `publish.yml`. CI installs ruff unpinned (`ruff>=0.6`), so a new ruff release can block a release on its own. **Fix:** `ruff check --fix` plus two manual edits; pin ruff. |
| H2 | Medium | Untracked files that change what ships: <ul><li>`Offset_B7d_#29_2212b.npy`, `Offset_NL11_#21_2212b.npy` and `TDC_B7d_#29_2212b.csv` match the package-data globs, so a wheel built locally includes them and a CI/tag build does not. B7d #29 users would get "No .csv file with the calibration data" from PyPI.</li><li>`tests/test_delta_t_clean.py` should be committed (after H1).</li><li>`tests/test_data/tests/` should not be.</li><li>`.gitignore` ignores only `*.png` among test outputs, so `.pkl`, `.feather` and `.npy` leftovers show up in `git status`.</li></ul> |
| H3 | Medium | **`delta_t.py` is 6,044 lines** with three full-sensor pipelines: legacy (broken, B23), `_alt` and `_alt_clean` (ruff C901 complexity 78 and 84). Fixes have landed in one copy only (B12, B13). The read-select-calibrate block is copied four times (`delta_t` ×2, `cross_talk`, `mp_analysis`), and the copies have drifted (B2, B36). **Fix:** <ul><li>one `_select_pixel_timestamps()` helper;</li><li>one output-naming helper (B19);</li><li>retire `_alt` once `_alt_clean` is accepted;</li><li>delete the legacy function.</li></ul> |
| H4 | Medium | `tests.yml:49-53` says the tests run against "what actually ships", but the job uses `pip install -e`, which reads `params/` from the source tree, so a broken package-data glob would pass. **Fix:** build the wheel and install it in one job. |
| H5 | Low | About 1,280 lines of commented-out code ship in the package: `calibrate.py:301-858`, `fits.py:59-342`, `mp_analysis.py:26-299`, `sensor_plot.py:963-1144`, `calc_diff.py:29-168`. Git history already keeps it. |
| H6 | Low | 18 invalid escape sequences: 17 in `fits.py` (e.g. `"$\sigma$"` at 2240, 2823) and 1 in `compact_share.py`. They raise `DeprecationWarning` today (seen in the test run) and `SyntaxWarning` on 3.12+. Ruff's `select` omits `W`, so CI never reports them. **Fix:** raw strings; add `W605`. |
| H7 | Low | Repository weight: <ul><li>40 MB of test fixtures, cloned with full history by all 10 matrix jobs; a 3-cycle synthetic `.dat` would serve most tests.</li><li>`archive/` (51 files, 3.2 MB) is imported by nothing (grep-verified).</li><li>setuptools_scm adds every tracked file to the sdist, so `archive/`, `examples/` (4.7 MB) and `docs/` probably ship in it. *(Plausible; no build was run.)*</li></ul> |
| H8 | Low | Config leftovers: <ul><li>`.gitignore` hides `*.ini` (a local `tox.ini` with Python 3.8 and the old pins) and lists `calibration_data/older/…` paths that do not exist.</li><li>`.pre-commit-config.yaml` runs black and isort, not ruff, so passing pre-commit does not mean passing CI.</li><li>A manual `workflow_dispatch` of `publish.yml` always fails at the tag regex, so the "manual run" branch at line 132 is unreachable.</li></ul> |
| H9 | Low | Arguments accepted and ignored: <ul><li>`unpack.*`: board numbers and firmware;</li><li>`calc_diff.*`: `cycle_length`;</li><li>`fit_with_gaussian_all`: `color_f`;</li><li>`MpWizard`: `delta_window`.</li></ul>Each misleads callers into thinking the value matters. |

The package metadata declares every third-party import and nothing unused; no 3.10+ syntax was found (3.9 support looks right); masks and calibration data are covered by both the package-data and the MANIFEST.

## 7. Suggested order of work

1. **Stop silent wrong results:** B1 (clear numbered files at start; this also follows from P2), B2 (keyword call, single address correction), B3 (mask before reordering), B5.
2. **Make the tests able to catch these:** T1 golden-value and synthetic tests for unpack, calibration, `calc_diff` sign, and one fit. Then T3, then T4 (tmp folders), which also removes the order and cwd dependence.
3. **Unblock CI and release:** H1 (lint + pin ruff), H2 (decide on the untracked calibration files and `test_delta_t_clean.py`), D2 (CHANGELOG accuracy before the next tag).
4. **Fit uncertainties and biases:** B25, B26 (weights, bin-integrated model, fixed 125 ps default), then B27-B29, B31-B33.
5. **Full-sensor:** B12 and B13 in `_alt` (or retire `_alt` per H3), then B14, B15, B16, B18, B19, B20.
6. **Speed:** P1 (numpy kernel, after T1 pins its output), P2 (one file per data file), P4 (figures).
7. **Remove or repair dead code:** B36, B37, B23, then D1 (notebooks), D3-D5, H5-H8.
8. **Robustness:** B6 (no `chdir`), B8 (truncated files), B4 (calibration clean-up), B39 (cache), S1-S4.

## Side effects of this audit

- **Repository:** the only file added is this report, `audit/CODE-AUDIT-2026-12-10.md`, in a newly created `audit/` folder. It is untracked and not committed. No other file was created, changed or deleted. No branch switch, stash or any other git state change was made. `git status` still shows the same 17 modified and 5 untracked paths as at the start (the report's `audit/` folder is the only new entry).
- **Scratchpad** (`C:\Users\bruce\AppData\Local\Temp\claude\s\180431250561\scratchpad`):
  - two copies of the working tree (`wt`, `wt_tests`; about 55 MB each);
  - pytest's pure-Python packages copied from the `daplis-rtp` venv into `pytestlib` (nothing installed into any environment);
  - matplotlib cache folders and temp folders;
  - the throwaway scripts `work/bench.py`, `work/scale.py`, `work/app.py`, `work/probe.py`, and `work/delta_t_HEAD.py` (a `git show HEAD:` copy, for linting the last commit).
  - The repository's existing `__pycache__` folders were checked after the audit: every file predates today, so no bytecode was written into the repo.
  - The probe and benchmark data folders were deleted by the scripts. The mutation edits on `wt_tests` were reverted and diff-checked against `wt`.
  - The five reviewers each worked in `rev1`–`rev5` inside the scratchpad and report deleting their contents. One reviewer's copy of the tree was mutated and then deleted.
- **Machine-wide:** nothing was written outside the scratchpad. `MPLCONFIGDIR`, `TEMP` and `TMP` were redirected into it for every run. `komorebi_mpl`, imported by `daplis`, was checked and writes no files.

## Corrections after the real-data check

Added after the audit, when the findings were checked against real NL11 data (single
board #33, 2026-08-31; full sensor #33 + #21, 2026-08-28). See `audit/baseline-2026-12-10/`.

- **B3 is wrong; the code was right.** The mask file of a board on side '23' is in the
  *corrected* pixel numbering, so applying it after the address correction is correct.
  On the #21 data, the pixels at the mask's numbers hold 4-12 million counts once
  corrected, against a few hundred thousand elsewhere. Applying the mask first, as B3
  proposed, unmasked them. The reviewer tested the correction on board #33, which does
  not need it.
- **A finding the audit missed:** `_alt_clean` split a single acquisition into three
  wherever a data file was written late (up to 44 s on that run), and left those files
  out. This is fixed in `03a3754`.
- **Another finding the audit missed:** `calibrate_and_save_TDC_data` averaged every
  `.csv` in the data folder, an earlier result included, and never removed its numbered
  per-file `.csv` files: the clean-up pattern was split over two lines, so its second
  half was a separate statement and the pattern had no wildcard. Each run therefore
  averaged in the files of the run before.
- **B15 was understated.** On pure Poisson noise the Gaussian-tail peak test fired in
  43 % of trials at 1 count per bin, 20 % at 2 and 7 % at 5 (the audit measured about
  10 % at 2 counts per bin over 1,000 bins).
- **B17 no longer applies.** The code it describes (`_timeline_segments`) was removed
  with `_alt`. The stretch finder of `_alt_clean` cuts a stretch where the file times
  move against the counter by more than 120 s, and never across a break in the file
  numbering, so the case it describes is split there.
