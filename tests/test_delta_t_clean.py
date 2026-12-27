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
    _grid_blocks,
    _grid_keys,
    _half_cycle_agreement,
    _name_blocks,
    _peak_at_expected_delays,
    _peak_shape,
    _resolve_timestamps,
    _significance_needed,
    _timestamps_from_file_size,
    calculate_and_save_timestamp_differences_full_sensor_alt_clean,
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


class TestGridBlocks(unittest.TestCase):
    """A stretch is cut where either board's half-cycle grid moves.

    On 2026-12-21 the grid of #29 jumped by 23 ticks after a pause and
    the coincidence peak moved with it; one offset for the whole stretch
    split the peak in two.
    """

    def test_an_odd_cycle_does_not_look_like_a_jump(self):
        # a half-cycle of 1000.5 ticks: starts alternate 1000 and 1001
        # ticks apart, which is one grid
        ticks = np.array([0, 1000, 2001, 3001, 4002], dtype=np.int64)
        keys = _grid_keys(ticks, 2001)
        times = ticks * 7500.0
        blocks = _grid_blocks(times, keys, times, keys, 2001)
        self.assertEqual(len(blocks), 1)

    def test_a_jump_of_one_board_cuts_both(self):
        increment = 2000
        starts = np.arange(10, dtype=np.int64) * 260 * increment
        keys1 = _grid_keys(starts + 100, increment)
        jumped = starts + 421 + np.where(np.arange(10) >= 6, 23, 0)
        keys2 = _grid_keys(jumped, increment)
        times = starts * 7500.0
        blocks = _grid_blocks(times, keys1, times + 2e6, keys2, increment)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(list(blocks[0][0]), list(range(6)))
        self.assertEqual(list(blocks[1][0]), list(range(6, 10)))
        self.assertEqual(list(blocks[1][1]), list(range(6, 10)))

    def test_both_boards_jumping_together_make_one_cut(self):
        increment = 2000
        starts = np.arange(10, dtype=np.int64) * 260 * increment
        shift = np.where(np.arange(10) >= 4, 25, 0)
        keys1 = _grid_keys(starts + shift, increment)
        keys2 = _grid_keys(starts + 7 + 2 * shift, increment)
        times = starts * 7500.0
        file_ps = 200 * increment * 7500.0
        # the two acquisitions started 1 ms apart
        blocks = _grid_blocks(
            times, keys1, times + 1e9, keys2, increment, merge_ps=file_ps / 2
        )
        self.assertEqual(len(blocks), 2)

    def test_a_one_tick_wobble_is_not_a_jump(self):
        increment = 2000
        starts = np.arange(6, dtype=np.int64) * 260 * increment
        wobble = np.array([0, 1, 0, 1, 1, 0])
        keys = _grid_keys(starts + wobble, increment)
        times = starts * 7500.0
        self.assertEqual(len(_grid_blocks(times, keys, times, keys,
                                          increment)), 1)


class TestPeakAtExpectedDelays(unittest.TestCase):
    """A peak is looked for within a tolerance of a few known delays."""

    def setUp(self):
        self.rng = np.random.default_rng(20261222)
        self.expected = (-47.4e3, -44.8e3, -42.3e3)

    def _flat(self, count):
        return self.rng.uniform(-60e3, -30e3, count)

    def test_finds_a_weak_peak_at_an_expected_delay(self):
        data = np.concatenate(
            [self._flat(30000), self.rng.normal(-44.83e3, 150.0, 250)]
        )
        found = _peak_at_expected_delays(data, self.expected, 1e3)
        self.assertTrue(found["found"])
        self.assertAlmostEqual(found["position"], -44.83e3, delta=60.0)
        self.assertAlmostEqual(found["sigma"] / 150.0, 1.0, delta=0.35)

    def test_flat_data_find_nothing(self):
        fired = 0
        for _ in range(50):
            fired += _peak_at_expected_delays(
                self._flat(30000), self.expected, 1e3, tests=5
            )["found"]
        self.assertLessEqual(fired, 1)

    def test_a_peak_elsewhere_is_not_taken(self):
        data = np.concatenate(
            [self._flat(30000), self.rng.normal(-35e3, 150.0, 2000)]
        )
        self.assertFalse(
            _peak_at_expected_delays(data, self.expected, 1e3)["found"]
        )


class TestHalfCycleAgreement(unittest.TestCase):
    """Whether two boards acquire in the same half of their cycles."""

    def test_same_and_opposite_halves(self):
        cycles = np.arange(100, dtype=np.int64) * 2000
        same, opposite = _half_cycle_agreement(cycles, cycles + 7, -7.0,
                                               2000)
        self.assertEqual((same, opposite), (1.0, 0.0))
        same, opposite = _half_cycle_agreement(
            cycles, cycles + 1000, 0.0, 2000
        )
        self.assertEqual((same, opposite), (0.0, 1.0))

    def test_no_partner(self):
        cycles = np.arange(10, dtype=np.int64) * 2000
        same, opposite = _half_cycle_agreement(
            cycles, cycles + 10**7, 0.0, 2000
        )
        self.assertEqual((same, opposite), (0.0, 0.0))


class TestFullSensorGridJump(unittest.TestCase):
    """The whole reduction on synthetic two-board files with a grid jump.

    Board 2's grid moves by 23 ticks halfway through the run and its
    photon times by 23 ticks minus one 2.5 ns step, as on 2026-12-21.
    Each block must be located on its own grid, with the peak at its own
    delay.
    """

    INCREMENT = 2000          # ticks per cycle: 15 us
    HALF = 1000               # acquisition window: the first half-cycle
    CYCLES = 200              # cycles per file
    GAP = 60                  # cycles of dead time between files
    FILES = 24
    JUMP_AT = 12              # first board-2 file on the moved grid
    JUMP = 23                 # ticks
    TIMESTAMPS = 8
    D_TICKS = 7_654_321       # board-2 counter minus board-1 counter
    TAU = -44.8e3             # delay of the peak before the jump (ps)
    LEFT, RIGHT = 0, 300      # full-sensor pixels; 300 is raw 172

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        rng = np.random.default_rng(1222)
        bin_ps = 2500 / 140
        window_ps = cls.HALF * _ABS_TICK_PS
        os.makedirs(os.path.join(cls.folder, "#28"))
        os.makedirs(os.path.join(cls.folder, "#29"))
        cycle_words = 2 + 65 * cls.TIMESTAMPS
        for number in range(cls.FILES):
            after = number >= cls.JUMP_AT
            tau = cls.TAU - 2500.0 if after else cls.TAU
            start = 10**10 + number * (cls.CYCLES + cls.GAP) * cls.INCREMENT
            words = {
                "#28": np.zeros((cls.CYCLES, cycle_words), dtype=np.uint32),
                "#29": np.zeros((cls.CYCLES, cycle_words), dtype=np.uint32),
            }
            for cycle in range(cls.CYCLES):
                tick1 = start + cycle * cls.INCREMENT
                tick2 = tick1 + cls.D_TICKS + (cls.JUMP if after else 0)
                pairs = rng.uniform(100e3, window_ps - 100e3, rng.poisson(0.4))
                fine1 = np.concatenate(
                    [pairs, rng.uniform(0, window_ps, rng.poisson(1.0))]
                )
                fine2 = np.concatenate(
                    [
                        pairs + tau + rng.normal(0, 100.0, pairs.size),
                        rng.uniform(0, window_ps, rng.poisson(1.0)),
                    ]
                )
                # board 1: pixel 0 is TDC 0, column 0; board 2: raw
                # pixel 172 is TDC 43, column 0
                for board, tick, fine, tdc in (
                    ("#28", tick1, fine1, 0),
                    ("#29", tick2, fine2, 43),
                ):
                    row = words[board][cycle]
                    row[0] = tick & 0xFFFFFFFF
                    row[1] = tick >> 32
                    codes = np.rint(np.sort(fine) / bin_ps).astype(np.uint32)
                    codes = codes[: cls.TIMESTAMPS]
                    first = 2 + tdc * cls.TIMESTAMPS
                    row[first : first + codes.size] = codes | 0x80000000
            for board, array in words.items():
                array.tofile(
                    os.path.join(cls.folder, board, f"{number:010d}.dat")
                )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)

    def _run(self, **options):
        with redirect_stdout(io.StringIO()):
            return calculate_and_save_timestamp_differences_full_sensor_alt_clean(
                self.folder,
                pixels=[self.LEFT, self.RIGHT],
                rewrite=True,
                daughterboard_number="B7d",
                motherboard_number1="#28",
                motherboard_number2="#29",
                firmware_version="2212b",
                timestamps=self.TIMESTAMPS,
                apply_calibration=False,
                **options,
            )

    def _check_blocks(self, result):
        blocks = result["segments"]
        self.assertEqual([part["block"] for part in blocks], [1, 2])
        self.assertEqual(
            blocks[1]["grid_residue2_ticks"] - blocks[0]["grid_residue2_ticks"],
            self.JUMP,
        )
        self.assertEqual(
            blocks[0]["grid_residue1_ticks"], blocks[1]["grid_residue1_ticks"]
        )
        # each peak at its own delay from its own grid ...
        self.assertAlmostEqual(blocks[0]["peak_offset_ps"], self.TAU,
                               delta=100.0)
        self.assertAlmostEqual(blocks[1]["peak_offset_ps"], self.TAU - 2500.0,
                               delta=100.0)
        # ... so the two offsets differ by the jump minus one step
        self.assertAlmostEqual(
            blocks[1]["refined_epoch_ps"] - blocks[0]["refined_epoch_ps"],
            self.JUMP * _ABS_TICK_PS - 2500.0,
            delta=100.0,
        )
        for part in blocks:
            self.assertEqual(part["files_same_half"], self.JUMP_AT)
            self.assertGreater(part["acquiring_together"], 0.9)

    def test_blind_search_locates_each_block(self):
        result = self._run()
        self._check_blocks(result)
        for part in result["segments"]:
            self.assertEqual(part["offset_from"], "coincidence peak")

    def test_expected_delays_and_reuse(self):
        expected = (-47.4e3, -44.8e3, -42.3e3)
        first = self._run(expected_delays_ps=expected)
        self._check_blocks(first)
        for part in first["segments"]:
            self.assertEqual(part["offset_from"], "expected delay")
        self.assertTrue(os.path.isfile(first["offsets_file"]))

        # the offsets file of the first run takes the search's place
        saved = os.path.join(self.folder, "offsets_line.json")
        shutil.copy(first["offsets_file"], saved)
        again = self._run(offsets_file=saved)
        self._check_blocks(again)
        for before, after in zip(first["segments"], again["segments"]):
            self.assertTrue(after["offset_from"].startswith("expected delay"))
            self.assertIn("reused", after["offset_from"])
            self.assertEqual(before["refined_epoch_ps"],
                             after["refined_epoch_ps"])


if __name__ == "__main__":
    unittest.main()
