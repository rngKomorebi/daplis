"""Unit tests for the helpers of the cleaned-up full-sensor reduction.

Everything tested here is pure: no data files are read except small ones
written into a temporary folder, so the tests run anywhere.
"""

import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from daplis.functions.delta_t import (
    _acquisition_segments,
    _name_blocks,
    _peak_shape,
    _resolve_timestamps,
    _significance_needed,
    _timestamps_from_file_size,
)

_ABS_TICK_PS = 7500
_CYCLE_TICKS = 1066667


class TestPeakShape(unittest.TestCase):
    """A narrow peak must be found the same way at any window width."""

    def setUp(self):
        self.rng = np.random.default_rng(20260909)

    def _sample(self, centre, sigma, in_peak, flat, window):
        return np.concatenate(
            [
                self.rng.normal(centre, sigma, in_peak),
                self.rng.uniform(-window, window, flat),
            ]
        )

    def test_position_is_independent_of_the_window(self):
        found = []
        for window in (50e3, 200e3, 500e3, 1e6):
            data = self._sample(-25e3, 200.0, 400, 4000, window)
            position, _, _, _, _ = _peak_shape(data, window)
            found.append(position)
            self.assertAlmostEqual(position, -25e3, delta=150.0)
        # and they agree with one another, not only with the truth
        self.assertLess(np.ptp(found), 300.0)

    def test_significance_does_not_fall_off_with_the_window(self):
        # The defect this replaces: 200 bins across the window made the
        # bin width follow the window and diluted the peak.
        stands_out = []
        for window in (50e3, 500e3):
            data = self._sample(0.0, 200.0, 400, int(40000 * window / 500e3),
                                window)
            stands_out.append(_peak_shape(data, window)[2])
        self.assertGreater(min(stands_out), 20.0)
        self.assertLess(abs(stands_out[0] - stands_out[1]),
                        0.5 * max(stands_out))

    def test_width_is_measured(self):
        for sigma in (80.0, 200.0, 500.0):
            data = self._sample(0.0, sigma, 2000, 4000, 50e3)
            measured = _peak_shape(data, 50e3)[1]
            self.assertAlmostEqual(measured / sigma, 1.0, delta=0.2)

    def test_flat_data_do_not_make_a_peak(self):
        data = self.rng.uniform(-50e3, 50e3, 40000)
        position, sigma, stands_out, height, in_peak = _peak_shape(
            data, 50e3
        )
        # 1000 bins of 40 counts each: the tallest is a few sigma up by
        # chance, and must stay under the threshold the search uses
        self.assertLess(stands_out, _significance_needed(1000))

    def test_a_broad_rise_has_no_measurable_width(self):
        # What the pulsed-laser data looked like: a structure filling the
        # window rather than sitting inside it. The tallest bin still
        # stands far above the median, so the search must not accept it
        # on significance alone - the width is what tells them apart.
        window = 5e3
        ramp = window * (np.sqrt(self.rng.random(200000)) - 0.5) * 2
        position, sigma, stands_out, height, in_peak = _peak_shape(
            ramp, window
        )
        self.assertGreater(stands_out, 10.0)
        self.assertTrue(np.isnan(sigma))

    def test_a_narrow_peak_has_a_measurable_width(self):
        data = self._sample(0.0, 200.0, 4000, 40000, 5e3)
        position, sigma, stands_out, height, in_peak = _peak_shape(data, 5e3)
        self.assertGreater(stands_out, 10.0)
        self.assertTrue(np.isfinite(sigma))
        self.assertAlmostEqual(sigma / 200.0, 1.0, delta=0.2)

    def test_empty_input(self):
        position, sigma, stands_out, height, in_peak = _peak_shape(
            np.array([]), 50e3
        )
        self.assertTrue(np.isnan(position))
        self.assertEqual(height, 0)
        self.assertEqual(stands_out, 0.0)


class TestSignificanceNeeded(unittest.TestCase):
    """The threshold fixes the false-alarm rate of the whole test.

    Not the tail of one bin.
    """

    def test_grows_with_the_number_of_bins(self):
        values = [_significance_needed(b) for b in (100, 1000, 20000)]
        self.assertEqual(values, sorted(values))

    def test_matches_the_gaussian_tail(self):
        import math
        for bins in (8, 100, 1000, 20000):
            s = _significance_needed(bins, 1e-3)
            per_bin = 0.5 * math.erfc(s / math.sqrt(2.0))
            self.assertAlmostEqual(bins * per_bin, 1e-3, delta=1e-5)

    def test_stays_near_the_flat_five_sigma_it_replaces(self):
        for bins in (100, 20000):
            self.assertGreater(_significance_needed(bins), 4.0)
            self.assertLess(_significance_needed(bins), 6.0)

    def test_the_tallest_of_many_bins_of_noise_stays_below_it(self):
        rng = np.random.default_rng(11)
        bins = 1000
        over = 0
        for _ in range(200):
            counts = rng.poisson(40.0, bins)
            top = counts.max()
            background = float(np.median(counts))
            stands_out = (top - background) / np.sqrt(background)
            over += stands_out >= _significance_needed(bins)
        # a 1e-3 false-alarm rate over the whole test: none of 200 tries
        self.assertLessEqual(over, 1)


class TestTimestampsFromFileSize(unittest.TestCase):
    """'timestamps' is fixed by the size of a file with absolute timestamps.

    A wrong value must be refused rather than used.
    """

    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def _write(self, name, timestamps, cycles):
        path = os.path.join(self.folder, name)
        words = cycles * (65 * timestamps + 2)
        with open(path, "wb") as handle:
            handle.write(b"\0" * (words * 4))
        return path

    def test_reads_the_real_values_of_the_campaigns(self):
        for timestamps in (100, 150, 1000, 1536):
            path = self._write(f"t{timestamps}.dat", timestamps, 1000)
            self.assertIn(
                (timestamps, 1000), _timestamps_from_file_size(path)
            )

    def test_resolves_when_not_given(self):
        one = self._write("a.dat", 150, 1000)
        two = self._write("b.dat", 150, 1000)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(_resolve_timestamps([one], [two], None), 150)

    def test_refuses_a_value_that_does_not_fit(self):
        one = self._write("a.dat", 1536, 1000)
        two = self._write("b.dat", 1536, 1000)
        with self.assertRaises(ValueError):
            _resolve_timestamps([one], [two], 100)

    def test_accepts_the_value_that_fits(self):
        one = self._write("a.dat", 1536, 1000)
        two = self._write("b.dat", 1536, 1000)
        self.assertEqual(_resolve_timestamps([one], [two], 1536), 1536)

    def test_a_truncated_file_fits_nothing(self):
        path = os.path.join(self.folder, "short.dat")
        with open(path, "wb") as handle:
            handle.write(b"\0" * (13 * 4))
        with self.assertRaises(ValueError):
            _resolve_timestamps([path], [path], None)


class TestNameBlocks(unittest.TestCase):
    """The GUI restarts the file-name counter, and that break is a boundary.

    A few missing numbers are not.
    """

    def test_one_block_when_the_numbers_run_on(self):
        files = [f"{n:010d}.dat" for n in range(350100, 350200)]
        self.assertEqual(_name_blocks(files).max(), 0)

    def test_a_restart_starts_a_block(self):
        # the HBT run: names sort as B(0..399), A(350300..350399),
        # C(350400..351399), so there is one break
        files = (
            [f"{n:010d}.dat" for n in range(0, 400)]
            + [f"{n:010d}.dat" for n in range(350300, 351400)]
        )
        blocks = _name_blocks(files)
        self.assertEqual(blocks.max(), 1)
        self.assertEqual(list(np.bincount(blocks)), [400, 1100])

    def test_a_small_gap_is_not_a_break(self):
        files = [f"{n:010d}.dat" for n in [10, 11, 13, 14, 20, 21]]
        self.assertEqual(_name_blocks(files).max(), 0)


class TestAcquisitionSegments(unittest.TestCase):
    """Files whose tick ranges overlap cannot share one counter."""

    def _run(self, starts, files_each=10, per_file=1000):
        """Tick ranges for acquisitions starting at the given ticks."""
        first, last, mtimes = [], [], []
        clock = 1000.0
        for start in starts:
            for number in range(files_each):
                begin = start + number * per_file * _CYCLE_TICKS
                first.append(begin)
                last.append(begin + (per_file - 1) * _CYCLE_TICKS)
                clock += per_file * _CYCLE_TICKS * _ABS_TICK_PS / 1e12
                mtimes.append(clock)
        return (
            np.array(first, dtype=np.int64),
            np.array(last, dtype=np.int64),
            [None] * len(first),
            np.array(mtimes),
        )

    def test_one_acquisition_is_one_stretch(self):
        first, last, reasons, mtimes = self._run([10**11])
        segments, left_out = _acquisition_segments(
            first, last, reasons, mtimes
        )
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].size, first.size)
        self.assertEqual(left_out.size, 0)

    def test_a_restart_splits_the_run(self):
        # a second acquisition whose ticks fall inside the first one's
        # range: the counter cannot have produced both
        first, last, reasons, mtimes = self._run([10**11, 10**11 + 10**9])
        segments, _ = _acquisition_segments(first, last, reasons, mtimes)
        self.assertEqual(len(segments), 2)
        self.assertEqual(sorted(p.size for p in segments), [10, 10])

    def test_a_corrupted_file_is_left_out(self):
        first, last, reasons, mtimes = self._run([10**11])
        reasons = list(reasons)
        reasons[4] = "its own timestamps do not increase"
        segments, left_out = _acquisition_segments(
            first, last, reasons, mtimes
        )
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].size, first.size - 1)
        self.assertEqual(list(left_out), [4])

    def test_file_times_split_what_the_ticks_cannot(self):
        # a short acquisition run after a long one has lower ticks
        # throughout, so the ranges are disjoint and only the clock says
        # the counter restarted
        # two files per acquisition, each holding 9e8 ticks = 6.75 s
        first = np.array(
            [10**11, 10**11 + 10**9, 10**6, 10**6 + 10**9],
            dtype=np.int64,
        )
        last = first + 9 * 10**8
        # the clock agrees with the ticks inside each acquisition, and
        # says nothing like 750 s passed between them
        mtimes = np.array([17.5, 25.0, 0.0, 7.5])
        reasons = [None] * 4
        segments, _ = _acquisition_segments(first, last, reasons, mtimes)
        self.assertEqual(len(segments), 2)

    def test_a_file_written_late_does_not_split_the_run(self):
        # as on the NL11 run of 2026-08-28: one file written 44 s late,
        # the next one on time again
        first, last, reasons, mtimes = self._run([10**11])
        mtimes = mtimes.copy()
        mtimes[4] += 44.0
        segments, left_out = _acquisition_segments(
            first, last, reasons, mtimes
        )
        self.assertEqual(len(segments), 1)
        self.assertEqual(left_out.size, 0)

    def test_name_blocks_are_never_merged(self):
        first = np.array([0, 10**9, 2 * 10**9, 3 * 10**9], dtype=np.int64)
        last = first + 10**8
        reasons = [None] * 4
        groups = np.array([0, 0, 1, 1])
        segments, _ = _acquisition_segments(
            first, last, reasons, None, groups
        )
        self.assertEqual(len(segments), 2)

    def test_no_usable_file(self):
        first = np.array([-1, -1], dtype=np.int64)
        last = np.array([-1, -1], dtype=np.int64)
        segments, left_out = _acquisition_segments(
            first, last, ["truncated", "truncated"]
        )
        self.assertEqual(segments, [])
        self.assertEqual(list(left_out), [0, 1])


if __name__ == "__main__":
    unittest.main()
