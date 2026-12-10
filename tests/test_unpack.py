import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from daplis.functions.unpack import (
    has_absolute_timestamps,
    unpack_binary_data,
    warn_if_no_absolute_timestamps,
)


class TestUnpackBin(unittest.TestCase):
    def test_valid_input(self):
        # Positive test case with valid inputs
        work_dir = r"{}".format(
            os.path.dirname(os.path.realpath(__file__)) + "/.."
        )
        os.chdir(work_dir)
        file = r"tests/test_data/test_data_2212b.dat"
        daughterboard_number = "NL11"
        motherboard_number = "#33"
        timestamps = 300
        firmware_version = "2212b"

        data_pixels, data_timestamps = unpack_binary_data(
            file,
            daughterboard_number,
            motherboard_number,
            firmware_version,
            timestamps,
        )

        # Assert the shape of the output data
        self.assertEqual(data_timestamps.shape, (64, 300 * 300))
        # Assert the data type of the output data
        self.assertEqual(data_timestamps.dtype, np.longlong)


class TestAbsoluteTimestampsCheck(unittest.TestCase):
    """The layout check the full-sensor functions warn from."""

    timestamps = 8
    cycles = 3

    def setUp(self):
        # A file with absolute timestamps carries a 2-word header plus 65
        # TDC rows per cycle; one without carries only the 65 rows
        self.tmp = tempfile.mkdtemp()
        self.with_abs = os.path.join(self.tmp, "with_abs.dat")
        self.without_abs = os.path.join(self.tmp, "without_abs.dat")
        self.truncated = os.path.join(self.tmp, "truncated.dat")
        words = self.timestamps * 65
        np.zeros(self.cycles * (words + 2), dtype=np.uint32).tofile(
            self.with_abs
        )
        np.zeros(self.cycles * words, dtype=np.uint32).tofile(
            self.without_abs
        )
        np.zeros(self.cycles * words + 7, dtype=np.uint32).tofile(
            self.truncated
        )

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_detects_both_layouts(self):
        self.assertTrue(
            has_absolute_timestamps(self.with_abs, self.timestamps)
        )
        self.assertFalse(
            has_absolute_timestamps(self.without_abs, self.timestamps)
        )

    def test_truncated_file_reads_as_missing(self):
        # A file matching neither layout is reported as not having them,
        # which is the case worth looking at either way
        self.assertFalse(
            has_absolute_timestamps(self.truncated, self.timestamps)
        )

    def test_real_fixture_has_no_absolute_timestamps(self):
        # The bundled fixture is 300 cycles of 65 rows of 300 timestamps,
        # acquired without 'acqTimestamps'
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        os.chdir(r"{}".format(work_dir))
        self.assertFalse(
            has_absolute_timestamps(
                "tests/test_data/test_data_2212b.dat", 300
            )
        )

    def test_warning_names_the_offending_files(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            without = warn_if_no_absolute_timestamps(
                [self.with_abs, self.without_abs, self.with_abs],
                self.timestamps,
            )
        self.assertEqual(without, [self.without_abs])

        printed = buffer.getvalue()
        self.assertIn("1 of 3 data file(s)", printed)
        self.assertIn("without_abs.dat", printed)
        self.assertIn("acqTimestamps", printed)

    def test_no_warning_when_all_files_have_them(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            without = warn_if_no_absolute_timestamps(
                [self.with_abs, self.with_abs], self.timestamps
            )
        self.assertEqual(without, [])
        self.assertEqual(buffer.getvalue(), "")

    def test_accepts_a_bare_file_name(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            without = warn_if_no_absolute_timestamps(
                self.without_abs, self.timestamps
            )
        self.assertEqual(without, [self.without_abs])


if __name__ == "__main__":
    unittest.main()
