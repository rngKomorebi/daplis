# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased] - branch `full_sensor_update`

Work in progress on the full-sensor reduction; what was learned from the
B7d #28/#29 lamp runs of December 2026 is in `docs/full_sensor_notes.md`.

### Changed

- `calculate_and_save_timestamp_differences_full_sensor_alt_clean` locates
  the board-to-board offset per block of constant half-cycle grid residue
  instead of per stretch. On real data the two boards' places on the grid do
  not wander but jump, by 23 or 25 ticks after a pause, and the coincidence
  peak jumps with them (by the jump minus one 2.5 ns step). With one offset
  per stretch the peak of the files on the minority grid landed 170 ns away:
  on 2026-12-21 stretch 2 that made a full-contrast peak look like 12 %.
  Every block now has its own offset, search and entry in `segments`, with
  `stretch`, `block`, `grid_residue1_ticks` and `grid_residue2_ticks`.
  A stretch with a steady grid is one block, as before.

### Added

- `expected_delays_ps` and `expected_delay_tolerance_ps`: test a few known
  peak positions first (relative to the grid offset), at the most populated
  half-cycle lags, before the blind search. The threshold is that of a few
  tens of bins, not tens of thousands, so a weak lamp peak that the blind
  search left unconfirmed (z 4-13 at its known delay) is confirmed; such
  blocks report `offset_from` "expected delay". On B7d #28/#29 the peak has
  sat at -47.4, -44.8 and -42.3 ns.
- Every run writes `<name>_offsets.json` next to the `.feather` (the path is
  `offsets_file` in the result): per block the files, grid residues, offset
  and peak. `offsets_file=` takes it back, so further pixel sets of the same
  run skip the search and use the offsets the strongest line found.
- Per block, from the absolute timestamps alone: how many files of the first
  board acquired in the same half of the cycle as the second board
  (`files_same_half`, `files_opposite_half`, `files_without_partner`,
  `acquiring_together`). Each board picks its half-cycle anew at every file
  start, and files in opposite halves hold no coincidences.
  `skip_opposite_files=True` skips them without unpacking.
- `docs/full_sensor_notes.md`: working notes on the full-sensor analysis -
  offset model, grid jumps, the three values of the residual delay, peak width
  against one board, acquisition timing and the PC, how to run the reduction,
  open questions.


## [2.0.0] - 2026-12-16

### Added

- `utils.load_figure`: loads a pickled figure exactly as it was saved, every
  element editable, so a font size, colour or axis limit is changed without
  replotting. All unpickling functions (`sensor_plot.unpickle_plot`,
  `delta_t.unpickle_plot`, `fits.unpickle_fit`,
  `cross_talk.unpickle_cross_talk`, `utils.unpickle_plot`) now go through it.

  - A figure built without pyplot (the fits made with `show=False`) comes
    back registered with pyplot, so `plt.show()` and the interactive windows
    display it.
  - A figure saved with a style package that is not installed (the
    komorebi_mpl layout engine, say) still loads; the missing layout engine
    is dropped and the axes stay where they were saved.

- `utils.restyle_figure`: changes the legend, axis-label, tick and title font
  sizes, the line widths and the figure size of a finished figure in one call.

- `utils.legend_outside`: moves a legend that covers the data out of the axes,
  right of the frame or below it, keeping its entries, font size and title. The
  figure grows by the space the legend needs, so the plot frame keeps its size
  (`keep_frame=False` keeps the figure size and shrinks the frame instead).

- `examples/sensor_plot_restyle.ipynb`: restyling a pickled sensor population
  plot - legend, line colours, axis labels and their size, legend outside.

- `cross_talk.unpickle_cross_talk(..., return_fig=True)` returns the figure as
  well, first: `(fig, x, y, yerr)`.

- `calculate_and_save_timestamp_differences_full_sensor_alt_clean`: the
  full-sensor reduction with the offset search made independent of the window
  the caller wants saved, and with the saved differences centred on the
  coincidence peak. It replaces `..._full_sensor_alt`, which is removed.

  - The search tolerance is no longer `min(scan_window, delta_window)` but a
    ladder of its own - 5, 20, 50, 200 and 1000 ns, tightest first, the first
    rung with a confirmed peak winning - overridable with `scan_window`, and
    capped at `delta_window` only when `centre_on_peak` is False, since only
    then does the saved window have to hold the peak where it was found. Asking for a wider histogram used to widen
    the search and let it settle on a noise lag.

  - The peak test bins at a fixed width in ps (`peak_bin_ps`, default 100)
    instead of cutting the window into 200 bins, so the bin no longer follows
    the window: 500 ps at +-50 ns but 5 ns at +-500 ns diluted a 200 ps peak by
    a factor of three in significance. The threshold it must pass allows for
    how many bins were searched and how many candidates the whole search may
    test, so the false-alarm probability of the search is 1e-3; and it comes
    from the Poisson tail of the background, not the Gaussian one, which at one
    to five counts per bin let through ten to forty times as many noise spikes
    as it should (measured on pure noise: 43 % of searches at 1 count per bin,
    20 % at 2, 7 % at 5; now none in 2000).

  - A candidate offset must also show a peak of *measurable width*.
    `_peak_shape` returns nan for a structure that fills the window instead of
    sitting inside it, and significance alone would accept one: on a 10 MHz
    pulsed laser the tightest rung of the ladder found such a rise at 989 sigma
    and took it, saving a window with no peak in it while the real 202 ps peak
    sat at another lag.

  - Every stretch of a run is located before any of it is saved. A stretch
    whose offset came from the pair density rather than from a peak has its
    differences centred on a guess; on its own that is a null measurement and
    worth keeping, but in the same `.feather` as a stretch that does have a
    peak it is only dilution, and nothing can separate them afterwards. Those
    stretches are therefore left out whenever at least one other stretch was
    confirmed, with a message saying which and why.

  - Pooling for the offset search is bounded by the memory ceiling alone. The
    lag search is kept inside its own budget by trimming the pool afterwards,
    and confirming a candidate costs far less per photon than the lag search
    does - it looks at one lag rather than all of them - so stopping the pool
    early for the search's sake was throwing away the confirmation's
    sensitivity.

  - `centre_on_peak` (default True) saves the differences relative to the
    coincidence peak rather than to the located offset, so the peak lands at
    zero whatever window was asked for, no window can clip it, and the
    stretches of a run - which each have their own counter epoch, and so their
    own peak position - can be histogrammed together. The offset itself comes
    back as `refined_epoch_ps`.

  - Every photon time is worked out relative to the first cycle of its own
    stretch. The absolute-timestamp counter runs from the moment the FPGA was
    configured, so a run started an hour into that sits at 5e15 ps, where a
    float64 holds whole picoseconds and no more; measured runs are already at
    1-2 ps of quantisation, and it grows with the FPGA's uptime.

  - `timestamps` is optional: a file taken with `acqTimestamps` holds
    `cycles * (65 * timestamps + 2)` words, which fixes it. A value that does
    not fit the file size is refused instead of unpacking the data into
    nonsense.

  - `known_offset_ps` is gone. The counters restart whenever an FPGA is
    configured, so an offset measured in one acquisition cannot be used in
    another, and nothing in the data says whether it belongs.

  - Stretches of a run are found by interval partition rather than by walking
    the files in the order they are given: a counter cannot emit the same tick
    twice, so files whose tick ranges overlap are separate acquisitions. The
    file names carry a counter that the GUI restarts, so sorting by name is not
    sorting by time - a measured run has its three acquisitions named B, A, C.
    The file times are used as an independent check where they are acquisition
    times at all, and a break in the file numbering is never crossed.

  - The half-cycle grid uses `increment / 2` rather than `increment // 2`. The
    cycle is an odd 1066667 ticks, so the half-cycle is a half-integer and
    truncating it smeared the acquisition-start remainder by half a tick for
    every half-cycle the two acquisitions drift apart.

  - Every stretch's result is returned in `segments`, each with
    `peak_sigma_ps`, `peak_significance`, `peak_counts`, `search_window_ps`,
    `saved_centre_ps`, `centred_on_peak` and `differences_saved`. The
    top-level summary is the stretch that saved the most differences rather
    than the one with the most files.

- `tick_ref` keyword on the private `_unpack_board_file`, defaulting to the
  previous behaviour.

- `tests/test_delta_t_clean.py`: unit tests for the new helpers
  (`_peak_shape`, `_timestamps_from_file_size`, `_resolve_timestamps`,
  `_name_blocks`, `_acquisition_segments`). No data files needed.

- `fit_with_gaussian_full_sensor` takes several pixels of each sensor half,
  as `[[left, ...], [right, ...]]`, and not just a single pair. Every left
  pixel is taken against every right one and each pair is fitted and plotted
  on its own, the way `fit_with_gaussian` does it, and the fit parameters come
  back as a dictionary keyed by pair. The old `[left, right]` input and its
  figure names are unchanged.

- `combine` in `fit_with_gaussian_full_sensor` (default False): merge the
  differences of all the requested pairs into a single peak and fit it once,
  instead of fitting every pair on its own. The board-to-board skew is one
  constant shared by every pair, so the pairs stack up and a peak too weak to
  fit pair by pair can still be measured; the per-pixel delays do not cancel,
  so the merged peak is wider unless the offset calibration was applied when
  the differences were calculated.

- `plot_sensor_population` saves what it collected. Every fresh run writes
  `senpop_data/<file range>_senpop.npy` - the number of timestamps per pixel,
  the photon rates, and metadata describing the acquisition (files unpacked,
  board and firmware, `timestamps`, masking, `daplis` version). Every later
  call for the same range of files replots from that `.npy` without unpacking
  the data files again, so retrying `y_scale`, `look_for_peaks` or
  `peak_threshold` is instant on a large dataset. Modelled on how `dapkel`
  splits computing a hitmap from plotting it.

- `plot_sensor_population_full_sensor` saves and replots the same way, under
  the same `senpop_data/<file range>_senpop.npy` name in the folder holding
  the two board folders. The two halves are stored already concatenated into
  one `(512,)` array, and the metadata carries both boards' file lists and
  motherboard numbers plus whether every file of the run actually had the
  absolute timestamps. It takes `rewrite` too.

- `rewrite` in `plot_sensor_population` and
  `plot_sensor_population_full_sensor` (default False): unpack the data files
  again and overwrite the saved `.npy`. Needed after the data files change -
  without it an existing `.npy` for the same range of files is replotted as it
  is. A replot whose saved acquisition parameters differ from the requested
  ones says so and names the differences.

- `unpack.has_absolute_timestamps` tells, from the file size alone, whether a
  data file carries the absolute timestamps: with `acqTimestamps` enabled each
  acquisition cycle is a two-word counter header plus 65 TDC rows, so whole
  cycles of that shape mean the file has them. Nothing is read. A truncated
  file matches neither layout and reads as not having them, which is the case
  worth looking at either way.

- `unpack.warn_if_no_absolute_timestamps` warns about the data files of a
  full-sensor run that were acquired without them, naming the files and
  pointing at `acqTimestamps` in the LinoSPAD2 GUI. Not fatal on its own - the
  photons are there and counting them per pixel does not need the counter -
  but nothing downstream can synchronize the two halves, so it is said when
  the files are first looked at rather than several steps later. The two
  copies of the same size check inside `delta_t` now share
  `has_absolute_timestamps` and one message.

### Changed

- **No function changes the working directory any more**, except the legacy
  `calculate_and_save_timestamp_differences_full_sensor`. Paths are built
  absolute, results go to `<path>/results/...` and `<path>/delta_ts_data`
  whatever the current folder is, and a relative `path` works throughout. Tests
  that relied on the old side effect look in the data folder instead.
- The output name of a run (`first-last` file) is made by one helper,
  `utils.output_name` (`utils.full_sensor_output_name` for two boards), from
  the data files sorted by name, and the readers find the file with
  `utils.find_feather_file`. The plot functions used to sort by modification
  time and could look for a file that was never written.
- **Figures are closed after they are saved**, in the `delta_t`, `fits`,
  `sensor_plot`, `compact_share` and `data_quality` functions; the functions
  that return a figure still return it, and it can be displayed or saved again.
  `plt.ion()` is no longer switched on by the fits.
- `collect_and_plot_timestamp_differences` and its full-sensor version save
  once, after all pairs are drawn (28 pairs took 63 s against 2.3 s), return
  the figure, report the pairs with no data, and raise `ValueError` when none
  has. A pair given in reverse order is found under the order it was stored
  in. Bins are centred on the TDC grid and start at `range_left`. `same_y`
  works. The full-sensor version takes `ft_file`, `motherboard_numbers` and
  `pickle_figure`.
- The unpacking converts the words a block of cycles at a time from a view of
  the file: identical output, 1.65x faster, and peak memory 3.3x the file
  instead of 5x.
- Single-board functions load the calibration once instead of once per file;
  the unpack-select-calibrate step is one helper shared by the single-board
  functions, `MpWizard` and `compact_share`.
- The single-board functions leave a gap of twice `delta_window` between the
  cycles they lay end to end, so a photon at the end of one cycle is no longer
  paired with one at the start of the next: the cycles were not recorded back
  to back. On the NL11 test runs no difference changed: with 4 ms cycles
  and a 50 ns window such pairs are rare.
- `calculate_and_save_timestamp_differences_full_sensor_alt_clean` pairs the
  stretches of the two boards by the time their files were written, not by
  their position in the list, so one extra stretch on one board no longer
  shifts every later pairing onto unrelated data.
- `fit_with_gaussian_all` uses `color_f` for the fitted peaks.
- CI has a job that builds the wheel, installs it, and runs the tests against
  it, so a mask or calibration file missing from the package data fails there.
- `archive/` is pruned from the sdist.
- About 1,300 lines of commented-out code are removed from `calibrate`,
  `fits`, `mp_analysis` and `sensor_plot`; git history keeps them.
- The example notebooks call the current functions and arguments
  (`calculate_and_save_timestamp_differences`, `fit_with_gaussian_lmfit`,
  `range_left`/`range_right`, `look_for_peaks`, `peak_threshold`, `y_scale`,
  `apply_hot_pixel_mask`, and the current names of the pickled figures). Their
  saved outputs are from the old runs.

- **Breaking:** `calc_diff.calculate_differences` and
  `calculate_differences_1v1` find the pairs with a vectorized moving window
  (`numpy.searchsorted`) instead of a Python loop: the same differences in the
  same order, about 14 times faster on real data. They now return float64
  arrays rather than lists;
  `cycle_length` is accepted and ignored, as before.

- The single-board functions (`calculate_and_save_timestamp_differences` and
  its `_1v1` variant) write each data file's differences into a numbered
  `.feather` of its own and combine them at the end, instead of re-reading and
  rewriting one growing file per data file (twenty times the cost). The
  combined file no longer carries the `__index_level_0__` column pandas added.

- **Breaking:** library functions raise instead of calling `sys.exit()`:
  `FileExistsError` when a result exists and `rewrite=False`, `ValueError` for
  an unknown firmware version. In Jupyter, `sys.exit()` raised `SystemExit`.

- Hot-pixel masks and calibration files are found by their exact names
  (`mask_<db>_<mb>.txt`, `TDC_<db>_<mb>_<fw>.csv`, `Offset_<db>_<mb>_<fw>.npy`),
  without changing the working directory; a missing one raises
  `FileNotFoundError` naming the file.

- The sensor-population plots collect the data anew when the saved `.npy` was
  taken with other parameters or files, instead of replotting it with a
  warning. Pixel counts are taken in one pass per data file.

- Ruff is pinned to 0.17.6 in CI and the dev extras, and also checks for
  invalid escape sequences (W605). The docs workflow is read-only except for
  the publishing job, and no longer regenerates the module pages.

- **Breaking:** `absolute_timestamps` is gone from the full-sensor functions -
  `plot_sensor_population_full_sensor` and
  `calculate_and_save_timestamp_differences_full_sensor`. Each sensor half is
  read out by its own FPGA and the two are related only through each board's
  free-running absolute-timestamp counter, so the absolute timestamps are what
  makes the halves comparable at all, not something to switch on: they are now
  unpacked by default. The single-board functions
  (`calculate_and_save_timestamp_differences`, its `_1v1` variant,
  `collect_data_and_apply_mask`, `plot_sensor_population`) keep the parameter -
  one board needs no synchronizing.

- **Breaking:** `single_file` is replaced by `max_files` in
  `plot_sensor_population` and `plot_sensor_population_full_sensor`, matching
  `dapkel`. `max_files` takes the number of data files to analyze, oldest
  first - `max_files=1` is the old `single_file=True`, `max_files=10` unpacks
  the first ten files, and the default None analyzes every file in the folder.
  Figure names are unchanged.

- `plot_sensor_population` and `plot_sensor_population_full_sensor` raise
  `FileNotFoundError` when a folder holds no `.dat` files, instead of failing
  on an empty file list, and `ValueError` on a non-positive `max_files`.

- `plot_sensor_population_full_sensor` draws both figures through the same
  helpers as `plot_sensor_population`, replacing its own copies of the
  rate-scaling and peak-legend code.

- `calculate_and_save_timestamp_differences_full_sensor` is marked legacy in
  its docstring. It still expects the pre-2212 unpacking layout - one array
  per board with `-2` cycle markers, calibration applied inside the unpacker -
  and does not run against the current `unpack` module;
  `calculate_and_save_timestamp_differences_full_sensor_alt_clean` is the
  maintained full-sensor path.

### Fixed

- `unpickle_cross_talk` raised a NameError on a plot without error bars; it
  now returns zeros for `yerr`.

- Re-running a single-board reduction after an interrupted run counted the
  data of the interrupted run twice, even with `rewrite=True`: the numbered
  `.feather` it left behind was appended to. Leftover numbered files are now
  removed at the start. Only `<name>_<digits>.feather` counts as one, here and
  in `_alt_clean`, so a file such as `<name>_old.feather` is never removed.

- `calculate_and_save_timestamp_differences_full_sensor_alt_clean` split a
  single acquisition into several wherever a data file was written late, and
  left those files out. File times are now compared with the counter over the
  whole stretch, allowing a file to be written up to 120 s late.

- `calculate_and_save_timestamp_differences_1v1` ignored `apply_mask`; a pair
  with a masked pixel is now left out.

- Photon rates in `collect_data_and_apply_mask` used the last file's number of
  cycles for every file.

- Fits: the initial peak position comes from the histogram smoothed over five
  bins rather than its single highest bin, and sigma is reported as a positive
  number. `fit_with_gaussian`, `_combine` and `_all` warn when there is no
  significant peak, as `_full_sensor` did. A pair with no differences inside
  the fit window is skipped instead of ending the loop over pairs.

- `fit_with_gaussian_all` found every noise maximum as a peak, then failed
  after seven; peaks must now stand out of the background noise and lie 3 ns
  apart, the seven most prominent are fitted, and a failed fit is skipped.

- `fit_with_gaussian_lmfit` and `_with_stats` crashed with `TypeError` when
  lmfit could not estimate an uncertainty; it is now reported as nan.

- `unpickle_fit` searched the dictionary keys rather than the legend labels,
  so it never returned fit parameters.

- The `fit_with_gaussian_full_sensor` scan always had a window edge at 0 ps,
  cutting a peak there in two; its windows now overlap by half.

- `error_propagation_division` subtracted the covariance term instead of
  adding it (latent: no caller passes a correlation).

- Invalid escape sequences in plot labels, a `SyntaxWarning` on Python 3.12+.
- **`MpWizard` saved nothing and reported success**: it called the old
  `calculate_differences` signature and the error was caught and printed. It is
  rebuilt on the single-board pipeline, gives output identical to
  `calculate_and_save_timestamp_differences` (checked on 100 real files, 4
  cores), writes the same `.feather` name, applies the mask, uses the firmware's
  pixel table, the cycle offsets and `delta_window`, raises the first error, and
  takes `rewrite`.
- **`compact_share` and `data_quality` crashed at once** on the old unpacker
  signature and data layout (`-2` cycle markers, 2200 cycles hard-coded). They
  are ported: `compact_share_feather` gives the same differences as the
  single-board function and the same population as `sensor_plot`;
  `sensor_population_by_cycle` returns the per-cycle population (it summed to
  the file total), `pixel_population_by_cycle` and `get_time_ratios` return
  their numbers; `sensor_population_by_cycle` no longer fails with
  `app_mask=False`.
- `calibrate_and_save_TDC_data` averaged every `.csv` in the folder, an earlier
  result included, and never removed its numbered files (the pattern was split
  over two lines, so the second half was a separate statement and the pattern
  had no wildcard) - so each run averaged in the last. It now averages this
  run's matrices in memory and writes one file.
- A file cut short no longer stops a run: the unpacker drops the incomplete
  last cycle with a warning, which names a wrong `timestamps` as the other
  possible cause; a file with less than one cycle raises a `ValueError` that
  says so.
- `calculate_and_save_timestamp_differences_full_sensor_alt_clean`:
  - an existing result is kept until the new one is written, instead of being
    deleted before anything was checked;
  - pixel numbers are checked first (left 0..255, right 256..511);
  - a stretch with no photons in the requested pixels is skipped with a
    message instead of failing the whole run;
  - the offset search may look past `delta_window` when the differences are
    centred on the peak; a 30 ns cable delay with a 20 ns window used to fail.
- `plot_single_pix_hist` binned in ps but plotted TDC codes, so all data fell
  in the first bins and the time axis was 17.857x off.
- `fit_with_gaussian_lmfit` and `_with_stats`: the plotted curve and the
  contrast now include the fitted slope (the contrast is taken against the
  background under the peak), and the background noise in the SNR is taken in
  bins as wide as the signal's rather than in 200 bins of the background range.
- `fit_with_gaussian_lmfit` and `_with_stats` could miss the peak entirely.
  By default they picked the bin width by Scott's rule over the whole window,
  which the flat background dominates (464 ps for a 60 ps peak), and started
  from lmfit's own guess, whose width falls back to ~1.5 ns when the peak is
  only one or two bins wide. On a real pair this put the centre on a
  background bump 2.2 ns from the peak, with no uncertainties. They now
  default to `multiplier=1` (17.857 ps), like the other fit functions, and
  start from the same guess as `fit_with_gaussian`
  (`utils.initial_gaussian_guess`), so every bin width converges. A coarse
  width is still available through `multiplier`.
- `delta_t.unpickle_plot` no longer fails on a figure without axes;
  `utils.unpickle_plot` finds the figures the functions save (`.pkl` and
  `.pickle`, all of them) and returns them.
- The "peak in 2 ns window" in the full-sensor plot titles counted +-5 bins,
  about +-90 ps; it now counts the differences within 1 ns of the peak. The
  two-pixel title showed a wrong right-hand pixel.
- `correct_pix_address` in `collect_and_plot_timestamp_differences` changed
  the caller's list in place, so running a cell twice corrected it twice.
- `utils.combine_feather_files` read the folder it had changed into.

### Removed

- **Breaking:** `calculate_and_save_timestamp_differences_full_sensor_alt`,
  with the private helpers only it used (`_timeline_segments`,
  `_peak_significance`, `_refine_peak_position`). Use
  `calculate_and_save_timestamp_differences_full_sensor_alt_clean`.
- `docs/daplis.functions.plot_tmsp.rst` and `docs/modules.rst`, stale API
  pages.

## [1.5.0] - 2026-08-31

### Added

- `scan_window` in `calculate_and_save_timestamp_differences_full_sensor_alt`
  (default 1e6, i.e. +-1 us): half-width of the window used while locating the
  coarse board-to-board offset. It is separate from `delta_window`, which now
  only sets how much is kept around the located offset.

- The located cross-board alignment is reported back. The function returns a
  dictionary with `feather` (path to the saved file), `cycle_lag_N`,
  `delta_epoch_ps`, `delta_epoch_s` and `pair_counts` (differences saved per
  pixel pair), and prints the lag it settled on together with the coincidence
  count and its significance.

- Guards that fail loudly instead of quietly saving an empty table:
  `RuntimeError` if the absolute-timestamp counters are not monotonic across
  the run (a board power-cycled mid-run), if the requested pixels hold no
  photons, or if no coincidence peak reaches 5 sigma above the baseline of the
  neighbouring lags. A warning is printed when the sub-cycle phase between the
  boards is not constant.

- `calculate_differences_1v1` and
  `calculate_and_save_timestamp_differences_1v1` raise `TypeError` when given a
  flat list of pixels. A flat list means "all combinations" and cannot be split
  into explicit 1-to-1 pairs, which used to fail further in with a much less
  obvious message.

### Changed

- The tests run on matplotlib's headless `Agg` backend, set in
  `tests/conftest.py`. Unpickling a saved figure builds a canvas for whatever
  backend is current; on Windows matplotlib picks `TkAgg`, and the Tcl/Tk
  shipped with the hosted CI runners is incomplete - Python 3.13 there fails
  with "Can't find a usable tk.tcl". Linux has no display and had been falling
  back to `Agg` on its own, which is why only the Windows jobs were affected.

- The lint gate is clean: 220 ruff violations across the package are fixed.
  Beyond the bugs listed under Fixed, this is `typing.List`/`Union` replaced by
  PEP 585/604 built-in generics, f-strings for `.format` calls, unused imports
  dropped, numpydoc section formatting corrected, and docstrings added for the
  two packages and `MpWizard`. `archive/` and the example notebooks are
  excluded, and the unittest-based suite is exempt from the docstring rules.
  Computations that are deliberately kept but unused carry `# noqa: F841` with
  a reason rather than being deleted.

- CI runs the test suite with pytest directly instead of through tox. `*.ini`
  in `.gitignore` had kept `tox.ini` out of the repository, so `tox -r` found
  no configuration, ran nothing and still exited 0 - every "Test with tox" job
  had been passing without executing a single test.

- `tests/test_data/test.feather` is tracked. The six `fit_with_gaussian_*`
  tests read it, and it cannot be rebuilt from the other test data - pixel pair
  82,116 has no coincidences in `test_data_2212b.dat`, which yields about 700
  across all pairs put together. Leaving it untracked meant those six could
  never run on a fresh checkout, so the whole suite now runs in CI.

- `MANIFEST.in` prunes `tests/test_data` from the sdist. The two fixtures come
  to 40 MB, and shipping them to everyone who installs from PyPI serves no
  purpose - the sdist gets smaller than it was before the fixture was added.

- **`calculate_and_save_timestamp_differences_full_sensor_alt` is
  rewritten around a single global board-to-board offset.** The two boards are
  taken to share an external clock but no trigger (CLK_IN/J11 only), so each
  FPGA's free-running 133.333 MHz absolute-timestamp counter (7.5 ns per tick)
  starts at its own power-up moment and the two are related by one constant,
  Delta_epoch. Every requested pixel's photons are pooled onto each board's
  continuous timeline, the integer cycle lag that maximizes coincidences within
  `scan_window` fixes Delta_epoch, and all differences within `delta_window` of
  it are then kept per pixel pair. This replaces the old per-cycle scheme,
  which looked for the first cycle above `threshold` on each board, paired
  cycles by index from there, corrected each cycle from its own absolute
  timestamps, and estimated the epoch offset from a histogram of whichever
  pixel pair happened to have data first.

- `threshold`, `apply_mask` and `epoch_offset_ps` are gone and `scan_window` is
  new (see Removed), and it returns the alignment dictionary described above
  instead of the epoch offset as a float. Only firmware versions "2212s" and
  "2212b" are offered in the error message now; "2208" was never supported
  here.

- `pixels` accepts two lists of any length, `[[left, ...], [right, ...]]`,
  rather than one pixel per sensor half; a plain `[left, right]` still works.
  Right-half pixels are given as full-sensor indices (256..511) and remapped to
  raw pixels on the second board by the new `_remap_full_sensor_pixel` helper.

- Each data file is unpacked once instead of once per pixel pair, and the
  differences are gathered with `numpy.searchsorted` in blocks instead of a
  Python loop over cycles and timestamps.

- Data files are collected without `os.chdir` and sorted by name instead of
  modification time. File names are timestamped, so this matches acquisition
  order and agrees with the '.feather' name the fit functions reconstruct.
  Results go into one '.feather' file written at the end, instead of numbered
  per-file chunks concatenated and deleted afterwards.

- `collect_and_plot_timestamp_differences` no longer forces `figsize=(16, 10)`
  on the single-pair figure, so the house style's figure size applies there
  too.

- **The package version now comes from the git tag**, via `setuptools_scm`.
  `pyproject.toml` no longer carries a `version = "..."` line, so creating the
  release tag *is* the version bump. `daplis.__version__` reads it back from
  the installed distribution, and the Sphinx docs take their `release` from the
  same place instead of a hardcoded string.

- **Releases are cut by publishing a GitHub Release**, not by pushing to
  `main`. The auto-tagging `release.yml` is gone; `publish.yml` now gates the
  whole pipeline on the tag having a matching `CHANGELOG.md` section, lints and
  tests before building, verifies the built version matches the tag, and fills
  the release body from the changelog. See "Versioning and releases" in the
  README.

- Ruff replaces ad-hoc style checking as the lint gate: `[tool.ruff]` in
  `pyproject.toml` configures it (pycodestyle, pyflakes, isort, pyupgrade,
  bugbear and numpy-convention pydocstyle), and CI runs `ruff check .` on every
  push as well as before a release.

- The bundled `daplis.mplstyle` now lives in
  [komorebi_mpl](https://github.com/rngKomorebi/komorebi_mpl) as the registered
  `daplis` style, so it shares one source of truth with the other house styles.
  `komorebi_mpl>=0.0.5` is now a dependency.

- The style is applied on import via `komorebi_mpl.apply_default("daplis")`
  instead of an unconditional `plt.style.use`. An explicit
  `komorebi_mpl.use(...)` in your own script now wins, whatever the import
  order. `daplis.style_path` still works and points at the bundled sheet.

- Following that move, daplis plots pick up the house treatment: outward-facing
  ticks with minor ticks, a grid, and the shared typography scale. The
  colorblind-accessible eight-colour cycle is unchanged.

### Fixed

- `delta_t.unpickle_plot`, `fits.unpickle_fit` and `sensor_plot.unpickle_plot` caught
  `FileNotFoundError`, printed it, and then went on to use the figure, so a
  missing pickle surfaced as `UnboundLocalError: cannot access local variable
  'fig'` several lines later rather than naming the file. They now raise
  `FileNotFoundError` with the path, which is what their docstrings already
  promised.

- `fit_with_gaussian_full_sensor` used `bins_coarse` two lines before it was
  assigned, so the function raised `NameError` on every call. The offending
  pair of lines was a leftover duplicate of the coarse-histogram block that
  follows them, and the surviving block also runs after the "too few
  differences" guard rather than before it.

- `collect_and_plot_timestamp_differences_shared_feather` raised `NameError`
  for more than two pixels: the multi-pixel branch passed `chosen_color` to
  `hist`, where the parameter is called `color`.

- Three `except FileNotFoundError` branches in `fits.py` did `raise ("...")`,
  which raises a `str`. Python turned that into `TypeError: exceptions must
  derive from BaseException`, hiding the missing 'delta_ts_data' folder behind
  an unrelated error. They now raise `FileNotFoundError`, and every re-raise in
  the package chains its cause with `raise ... from exc`.

- `calibrate_and_save_TDC_data` averaged the TDC calibration csv files by dividing
  by `i + 1`, reading the loop variable after the loop. It now divides by
  `len(files_csv)`, which is also defined when the folder holds no csv files.

- `MpWizard` used a mutable default argument (`pixels: list = []`), shared
  across every instance that did not pass `pixels`.

- `calculate_differences` dropped every pixel pair whose right-hand index was
  not greater than the left-hand one (`if w <= q: continue`). A full-sensor
  call whose right list holds lower indices than its left therefore returned
  nothing at all for those pairs. Pairs are now skipped only when both pixels
  are the same, each pair is emitted once under a canonical key - `"a,b"`
  always means `t_b - t_a` with `a < b` - and pairs repeated by overlapping
  input lists are de-duplicated.

### Removed

- `threshold` and `apply_mask` from
  `calculate_and_save_timestamp_differences_full_sensor_alt`. The global
  alignment needs no threshold to pick a reference cycle, and `apply_mask` was
  accepted and documented but never used - it only ever sat next to a "TODO add
  check for masked/noisy pixels".

- `epoch_offset_ps` from the same function. The offset is always measured from
  the data now, so there is nothing to pass in or to carry over from a previous
  run; the value that was used comes back in the returned dictionary instead.

## [1.4.5] - 2026-07-10

Working on full sensor function, trying to synchronize the two boards.

### Changed

- How the absolute timestamps are handled, using them for calibrating the offset between the two LinoSPAD2 motherboards.

- Fixing how full_sensor in unpack, sensor_plot, delta_t, fits are working.

## [1.4.4] - 2026-06-03

New tests, fixing tests, cleaning up, fixing 1v1 functions

### Added

- New functions in fits module, fit_with_gaussian_lmfit_with_stats. Fits the histogram of coincidences with a Gaussian function using lmfit but also returns, chi2red, residuals for checking fit quality.

- New tests for delta_t, sensor_plot, cross_talk modules, covering the functions checks for which were missing, updating old ones based on the new functionality.

### Changed

- In the unpack module, removed the old version of the unpacking function, rewrote the unpack_binary_data_with_absolute_timestamps function using the same new logic as for the normal function.

- the plot_sensor_population_full_sensor function in the sensor_plot module now saves two figures: one with the number of photons, one with the photon rate. Added functionality for looking for peaks above threshold.

- How 1v1 (calc_diff, delta_t) functions operate: they now use the same logic as normal functions, also updated so that they work with new unpack/calibrate routine.

- fit_with_gaussian function to handle unsuccessful fits.

- fit_with_gaussian_combine now works more reliably and saves the plot in a cleaner format.

- Updated the offset calibration for B7d, #28, 2212b combination.

## [1.4.3] - 2026-04-01

Fixed tests, dropped python-3.8 support

## [1.4.2] - 2026-03-27

More tests, flexible mpl style

### Added

- More tests

- daplis mpl style - keeps the design as before but without hardcoded colors and styles

## [1.4.1] - 2026-03-26

New example, functionality; cleaning up

### Added

- New jupyter notebook with SNR analysis estimating time to expected SNR for HBT peak; plus how long to collect to see HBT

- Plotting both rates and # of photons by default for plot_sensor_population

## [1.4.0] - 2025-12-01

Faster functions, cleaner implementation.

### Added

- New function in calc_diff with a new algorithm for coincidence calculation that works on a moving window instead of merging two lists, sorting, and taking a difference between neighbors; the new one is much faster. The old one is commented out for now, plan to remove.

- New function in delta_t that works with the new algorithm. The old one is commented out for now, plan to remove.

- A new function to the archive/tools that normalizes HBT coincidence histogram to median of the whole histogram and separately to the average background and compares the two.

### Changed

- The unpacking function which does not apply calibration now at all and does not merge the pixel and timestamp data into a single matrix - faster, cleaner, easier to work with. Calibration is then applied where needed: cross_talk function, delta_t, etc. sensor_plot function do not require calibration so it's an added overhead when plotting sensor population plots.

- Docstrings, some parameters' names for consistency and readability.

- Tests that work with the new function.

## [1.3.1] - 2025-10-20

Better plots, more control over fitting functions.

### Added

- Normalization to each fitting function.

### Changed

- Font size for all single plots (so except for the delta_t plot which can be a grid of plots) from 27 to 30 for better readability.

- The 'window' parameter to 'range_left' and 'range_right' to all fitting functions for more control over the window where the fit is done.

- Cleaned up the 'fancy' lmfit fitting function for better readability and contrast without normalization which makes sense.

### Removed

- Redundant parameters from some of the plotting functions, like 'show_fig' which sometimes brakes how the plots are shown after running the plotting functions.


## [1.3.0] - 2025-09-14

Now compatible with python-3.9, new sensor_plot function.

### Added

- New function in the sensor_plot that returns rates on the y-axis.

### Changed

- Updated the mask for the B7d-#28 boards combination: new hot pixel added.


## [1.2.0] - 2025-06-14

Added offset calibration, removed deprecated functions, updated doscstrings, added error workarounds.

### Added

- Function to the 'fits' module for combining the '.feather' files for the requested pixels before doing a fit.

- Option for including the offset calibration post-factum during the fitting via the 'fits' module or plotting the coincidence histogram using the 'delta_t' module. Can be useful when timestamp differences were calculated without the offset calibration but it is available and can be utilized.

### Fixed

- Error handling for the fitting functions when no data was available for the requested pixels.

### Changed

- Commented out the offset calibration functions from the 'calibrate' module. Those were found to be not working properly and outdated.

### Removed

- Deprecated functions from the 'calc_diff' and 'delta_t' modules.

- Function for plotting sensor population from SPDC data as the usual function can be used for that as well.

- Test for plotting the sensor population plot for the SPDC data.

- Jypyter notebook with the example of offset calibration using cross-talk data. This will be reworked and will return later.

## [1.1.2] - 2025-03-16

Bug fixing, offset calibration for FW2212s.

### Added

- Example on how to do offset calibration using cross-talk data and 
an offset calibration file for the 2212s firmware version.

### Fixed

- A bug in the unpack version, where only the TDC calibration for the 2212b firmware version was applied.

### Changed

- "_mod" function versions in the delta_t and calc_diff modules are a part 
of the main roster of function, renamed to "_1v1" and can be used for 
calculating timestamp differences for diagonal pixels (1-1, 2-2, etc.).

## [1.1.1] - 2025-01-15

Updated the documentation, cleaned up the code, removed the repetitions of pieces of code in some of the functions which appeared most probably due to an incorrect merge.

### Fixed

- As a security update, changed the requirement on the version of the tqdm package.

- Code style and strings in the documentation and comments.

### Changed

- Closer window for the background relative to the signal in cross-talk calculation. The previous shift was too far away from the peak and could cause incorrect cross-talk numbers due to data at high photon rates.

### Removed

- Old functions from mp_analysis.py which became incompatible with the latest version of the package and due to numerous bottlenecks in the code operation.

## [1.1.0] - 2024-12-04

Added new examples, improved the documentation. Updated and corrected tests. Updated security with requirements on more fresh versions of some of the packages.

### Added

- More examples on how to use the main functions of the package.

- Function for unpacking the pickled cross-talk plots. Can be used to
change the plot or extract the data and replot it completely.

### Changed

- As a security update, changes the requirement for the version of the setuptools: now it should be above 70.0.

- Updated documentation, mainly the instruction on how to install the library.

- Updated tests to also run on the Python 3.12 and 3.13.

## [1.0.0] - 2024-11-24

Creation of DAPLIS - Data Analysis Package for LinoSpad2. Plus the long-awaited merge
of the develop branch with the main one, adding more features and faster functions to the release version of the package.

## [1.0.1] - 2024-11-20

Prepared the current version of the develop branch for merging with the main one.
After that, the changes introduced to the main branch will become incompatible with
the previous version of the main branch. That would mark the second major
release of the package. However, since the proper version numbering came much later after the first release, the version will become 1.0.0.

### Added

- This changelog.

- 'pickle_figure' boolean to the collect_and_plot_timestamp_differences and unpickle_delta_t_plot in the 'delta_t' module for more control over the plots.

- Two jupyter books with examples on cross-talk and dark count rate analysis.

### Fixed

- Fixed gitignore that covered two files with the calibration data for the
B7d LinoSPAD2 daughterboard.

- Code style and format to follow the 72 elements per line for comments and 79 for code.

### Changed

- Function 'combine_feather_files' from the utils module was generalized
to combine all '.feather' files found in the given folder. The previous
version was moved to the delta_t module and renamed to '_combine_intermediate_feather_files', as it was used only inside that module.

- Updated the documentation for the package as a whole.

### Removed

- Unused jupyter books with examples.

- Examples from the documentation, since there are much more detailed jupyter books.

## [0.9.9] - 2024-11-11

### Added

- fits_examples.ipynb --- jupyter notebook with examples on how to use
the functions from the fits module, showcasing different parameters and
use cases.



### Fixed

- Bugs in cross_talk module as unused parameters and mix-up in parameter
names.

- Histogram binning in the cross_talk module to include more numbers
after the decimal point for better precision.

- Moved firmware version check up the pipeline so that it performed at
the start of the function call and before the inital data unpacking.

### Removed

- Unused "mask_NL11_all.txt".
- Unused masks in "params/masks/old".
- Test leftovers in "tests/test_data/results".

[Unreleased]: https://github.com/rngKomorebi/daplis/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/rngKomorebi/daplis/compare/v1.5.0...v2.0.0
[1.5.0]: https://github.com/rngKomorebi/daplis/compare/v1.4.5...v1.5.0
[1.4.5]: https://github.com/rngKomorebi/daplis/compare/v1.4.4...v1.4.5
[1.4.4]: https://github.com/rngKomorebi/daplis/compare/v1.4.3...v1.4.4
[1.4.3]: https://github.com/rngKomorebi/daplis/compare/v1.4.2...v1.4.3
[1.4.2]: https://github.com/rngKomorebi/daplis/compare/v1.4.1...v1.4.2
[1.4.1]: https://github.com/rngKomorebi/daplis/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/rngKomorebi/daplis/compare/v1.3.1...v1.4.0
[1.3.1]: https://github.com/rngKomorebi/daplis/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/rngKomorebi/daplis/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/rngKomorebi/daplis/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/rngKomorebi/daplis/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/rngKomorebi/daplis/compare/v1.0.1...v1.1.1
[1.0.1]: https://github.com/rngKomorebi/daplis/compare/v0.9.0...v1.0.1
[0.9.0]: https://github.com/rngKomorebi/daplis/releases/tag/v0.9.0
