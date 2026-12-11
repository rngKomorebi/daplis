import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from daplis.functions.sensor_plot import (
    collect_data_and_apply_mask,
    plot_sensor_population,
    plot_sensor_population_full_sensor,
    plot_single_pix_hist,
    unpickle_plot,
)


class TestPlotScripts(unittest.TestCase):
    def setUp(self):
        self.path = "tests/test_data"
        self.pix = 15
        self.daughterboard_number = "NL11"
        self.motherboard_number = "#33"
        self.firmware_version = "2212b"
        self.timestamps = 300

    def test_a_neg_firmware_type_raises(self):
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        path = os.path.join(work_dir, self.path)
        with self.assertRaises(TypeError):
            plot_single_pix_hist(
                path, self.pix, self.daughterboard_number,
                self.motherboard_number, firmware_version=12345,
            )

    def test_a_neg_daughterboard_type_raises(self):
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        path = os.path.join(work_dir, self.path)
        with self.assertRaises(TypeError):
            plot_single_pix_hist(
                path, self.pix, daughterboard_number=99,
                motherboard_number=self.motherboard_number,
                firmware_version=self.firmware_version,
            )

    def test_a_neg_motherboard_type_raises(self):
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        path = os.path.join(work_dir, self.path)
        with self.assertRaises(TypeError):
            plot_single_pix_hist(
                path, self.pix, self.daughterboard_number,
                motherboard_number=99,
                firmware_version=self.firmware_version,
            )

    def test_a_plot_pixel_hist(self):
        # Positive test case
        os.chdir(
            r"{}".format(os.path.dirname(os.path.realpath(__file__)) + "/..")
        )

        plot_single_pix_hist(
            self.path,
            self.pix,
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
        )
        self.assertTrue(
            os.path.exists(
                os.path.join(
                    self.path,
                    "results/single pixel histograms/"
                    "test_data_2212b.dat, pixel 15.png",
                )
            )
        )

    def test_b_neg_firmware_type_raises(self):
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        path = os.path.join(work_dir, self.path)
        with self.assertRaises(TypeError):
            plot_sensor_population(
                path, self.daughterboard_number,
                self.motherboard_number, firmware_version=12345,
            )

    def test_b_neg_daughterboard_type_raises(self):
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        path = os.path.join(work_dir, self.path)
        with self.assertRaises(TypeError):
            plot_sensor_population(
                path, daughterboard_number=99,
                motherboard_number=self.motherboard_number,
                firmware_version=self.firmware_version,
            )

    def test_b_neg_motherboard_type_raises(self):
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        path = os.path.join(work_dir, self.path)
        with self.assertRaises(TypeError):
            plot_sensor_population(
                path, self.daughterboard_number,
                motherboard_number=99,
                firmware_version=self.firmware_version,
            )

    def test_b_neg_max_files_raises(self):
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        path = os.path.join(work_dir, self.path)
        with self.assertRaises(ValueError):
            plot_sensor_population(
                path, self.daughterboard_number,
                self.motherboard_number, self.firmware_version,
                max_files=0,
            )

    def test_b_plot_sen_pop(self):
        # Positive test case
        os.chdir(
            r"{}".format(os.path.dirname(os.path.realpath(__file__)) + "/..")
        )
        plot_sensor_population(
            self.path,
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
        )
        self.assertTrue(
            os.path.isfile(
                os.path.join(
                    self.path,
                    "results/sensor_population/"
                    "test_data_2212b-test_data_2212b_rates.png",
                )
            )
        )

    def test_c_plot_sen_pop_pickle(self):
        # Test that plot_sensor_population creates pickle files when requested
        os.chdir(
            r"{}".format(os.path.dirname(os.path.realpath(__file__)) + "/..")
        )
        plot_sensor_population(
            self.path,
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
            pickle_fig=True,
        )
        self.assertTrue(
            os.path.isfile(
                os.path.join(
                    self.path,
                    "results/sensor_population/"
                    "test_data_2212b-test_data_2212b_rates.pickle",
                )
            )
        )

    def test_d_unpickle_sensor_plot(self):
        # Test that unpickle_plot returns valid figure and data
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        pkl_file = os.path.join(
            work_dir,
            self.path,
            "results/sensor_population/test_data_2212b-test_data_2212b_rates.pickle",
        )
        result = unpickle_plot(pkl_file)
        self.assertIsNotNone(result)

    def test_e_senpop_data_saved(self):
        # The collected numbers are saved to 'senpop_data' together with
        # the metadata describing the acquisition; written by the
        # earlier plot_sensor_population calls
        os.chdir(
            r"{}".format(os.path.dirname(os.path.realpath(__file__)) + "/..")
        )
        npy_file = os.path.join(
            self.path,
            "senpop_data",
            "test_data_2212b-test_data_2212b_senpop.npy",
        )
        self.assertTrue(os.path.isfile(npy_file))

        saved = np.load(npy_file, allow_pickle=True).item()
        self.assertEqual(saved["timestamps_per_pixel"].shape, (256,))
        self.assertEqual(saved["rates"].shape, (256,))

        metadata = saved["metadata"]
        self.assertEqual(metadata["number_of_files"], 1)
        self.assertEqual(metadata["files"], ["test_data_2212b.dat"])
        self.assertEqual(metadata["firmware_version"], self.firmware_version)
        self.assertEqual(metadata["timestamps"], self.timestamps)
        self.assertIsNone(metadata["max_files"])

    def test_f_replot_uses_saved_data(self):
        # Without 'rewrite', the plot comes from the saved '.npy' and the
        # data files are not unpacked again: marked numbers on disk are
        # the numbers that get plotted
        os.chdir(
            r"{}".format(os.path.dirname(os.path.realpath(__file__)) + "/..")
        )
        npy_file = os.path.join(
            self.path,
            "senpop_data",
            "test_data_2212b-test_data_2212b_senpop.npy",
        )
        marked = np.arange(256, dtype=float)
        saved = np.load(npy_file, allow_pickle=True).item()
        saved["timestamps_per_pixel"] = marked
        np.save(npy_file, saved, allow_pickle=True)

        _, fig_photons = plot_sensor_population(
            self.path,
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
            look_for_peaks=False,
        )
        _, plotted = fig_photons.axes[0].lines[0].get_data()
        np.testing.assert_array_equal(plotted, marked)

    def test_g_rewrite_collects_data_anew(self):
        # 'rewrite' unpacks the data files again and overwrites the
        # marked numbers test_f left on disk
        os.chdir(
            r"{}".format(os.path.dirname(os.path.realpath(__file__)) + "/..")
        )
        npy_file = os.path.join(
            self.path,
            "senpop_data",
            "test_data_2212b-test_data_2212b_senpop.npy",
        )
        marked = np.arange(256, dtype=float)

        plot_sensor_population(
            self.path,
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
            rewrite=True,
        )
        os.chdir(
            r"{}".format(os.path.dirname(os.path.realpath(__file__)) + "/..")
        )
        saved = np.load(npy_file, allow_pickle=True).item()
        self.assertFalse(
            np.array_equal(saved["timestamps_per_pixel"], marked)
        )

    def test_h_max_files_single_file(self):
        # 'max_files=1' analyzes the first file only and names both the
        # figures and the '.npy' after that file alone
        os.chdir(
            r"{}".format(os.path.dirname(os.path.realpath(__file__)) + "/..")
        )
        plot_sensor_population(
            self.path,
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
            max_files=1,
        )
        self.assertTrue(
            os.path.isfile(
                os.path.join(
                    self.path,
                    "results/sensor_population/"
                    "test_data_2212b_rates_single_file.png",
                )
            )
        )
        npy_file = os.path.join(
            self.path, "senpop_data/test_data_2212b_senpop.npy"
        )
        self.assertTrue(os.path.isfile(npy_file))

        saved = np.load(npy_file, allow_pickle=True).item()
        self.assertEqual(saved["metadata"]["max_files"], 1)
        self.assertEqual(saved["metadata"]["number_of_files"], 1)

    def tearDownClass():
        # Clean up after tests
        os.chdir(rf"{os.path.dirname(os.path.realpath(__file__))}")
        shutil.rmtree("test_data/results")
        shutil.rmtree("test_data/senpop_data")


class TestPlotSenPopFullSensor(unittest.TestCase):
    """The two-halves plot and the '.npy' it replots from."""

    def setUp(self):
        # A full-sensor folder is two board folders side by side; the
        # bundled fixture stands in for both halves
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        os.chdir(rf"{work_dir}")
        fixture = os.path.join("tests", "test_data", "test_data_2212b.dat")

        self.root = tempfile.mkdtemp()
        for board in ("#28", "#29"):
            os.makedirs(os.path.join(self.root, board))
            shutil.copy(
                fixture, os.path.join(self.root, board, "0000000001.dat")
            )

        self.npy_file = os.path.join(
            self.root, "senpop_data", "0000000001-0000000001_senpop.npy"
        )
        self.kwargs = dict(
            daughterboard_number="B7d",
            motherboard_number1="#28",
            motherboard_number2="#29",
            firmware_version="2212b",
            timestamps=300,
            apply_hot_pixel_mask=False,
        )
        self.work_dir = work_dir

    def tearDown(self):
        os.chdir(rf"{self.work_dir}")
        shutil.rmtree(self.root, ignore_errors=True)

    def test_a_saves_both_halves(self):
        plot_sensor_population_full_sensor(self.root, **self.kwargs)
        self.assertTrue(os.path.isfile(self.npy_file))

        saved = np.load(self.npy_file, allow_pickle=True).item()
        # Both halves, concatenated
        self.assertEqual(saved["timestamps_per_pixel"].shape, (512,))
        self.assertEqual(saved["rates"].shape, (512,))

        metadata = saved["metadata"]
        self.assertTrue(metadata["full_sensor"])
        self.assertEqual(metadata["motherboard_number1"], "#28")
        self.assertEqual(metadata["motherboard_number2"], "#29")
        self.assertEqual(metadata["number_of_files"], 2)
        # The fixture was acquired without 'acqTimestamps'
        self.assertFalse(metadata["absolute_timestamps"])

    def test_b_replots_the_saved_data(self):
        plot_sensor_population_full_sensor(self.root, **self.kwargs)

        # Mark the numbers on disk: a replot has to plot these
        marked = np.arange(512, dtype=float)
        saved = np.load(self.npy_file, allow_pickle=True).item()
        saved["timestamps_per_pixel"] = marked
        np.save(self.npy_file, saved, allow_pickle=True)

        _, fig_photons = plot_sensor_population_full_sensor(
            self.root, look_for_peaks=False, **self.kwargs
        )
        _, plotted = fig_photons.axes[0].lines[0].get_data()
        np.testing.assert_array_equal(plotted, marked)

    def test_c_replot_reports_no_false_mismatch(self):
        buffer = io.StringIO()
        plot_sensor_population_full_sensor(self.root, **self.kwargs)
        with redirect_stdout(buffer):
            plot_sensor_population_full_sensor(self.root, **self.kwargs)
        self.assertNotIn("parameters other than", buffer.getvalue())

    def test_d_rewrite_collects_anew(self):
        plot_sensor_population_full_sensor(self.root, **self.kwargs)

        marked = np.arange(512, dtype=float)
        saved = np.load(self.npy_file, allow_pickle=True).item()
        saved["timestamps_per_pixel"] = marked
        np.save(self.npy_file, saved, allow_pickle=True)

        plot_sensor_population_full_sensor(
            self.root, rewrite=True, **self.kwargs
        )
        saved = np.load(self.npy_file, allow_pickle=True).item()
        self.assertFalse(
            np.array_equal(saved["timestamps_per_pixel"], marked)
        )

    def test_e_neg_max_files_raises(self):
        with self.assertRaises(ValueError):
            plot_sensor_population_full_sensor(
                self.root, max_files=0, **self.kwargs
            )


class TestCollectData(unittest.TestCase):
    def setUp(self):
        work_dir = os.path.dirname(os.path.realpath(__file__)) + "/.."
        self.files = [
            os.path.join(work_dir, "tests/test_data/test_data_2212b.dat")
        ]
        self.daughterboard_number = "NL11"
        self.motherboard_number = "#33"
        self.firmware_version = "2212b"
        self.timestamps = 300

    def test_a_returns_array_of_256(self):
        result = collect_data_and_apply_mask(
            self.files,
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
            apply_hot_pixel_mask=False,
        )
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, (256,))

    def test_b_calculate_rates_returns_tuple(self):
        result = collect_data_and_apply_mask(
            self.files,
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
            apply_hot_pixel_mask=False,
            calculate_rates=True,
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        timestamps_per_pixel, rates = result
        self.assertEqual(timestamps_per_pixel.shape, (256,))
        self.assertEqual(rates.shape, (256,))

    def test_c_single_file_as_string(self):
        # Function should accept a bare string path, not just a list
        result = collect_data_and_apply_mask(
            self.files[0],
            self.daughterboard_number,
            self.motherboard_number,
            self.firmware_version,
            self.timestamps,
            apply_hot_pixel_mask=False,
        )
        self.assertEqual(result.shape, (256,))


if __name__ == "__main__":
    unittest.main()
