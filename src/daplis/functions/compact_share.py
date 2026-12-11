"""Module with scripts for sharing (and plotting) data in a compact form.

The module provides a simple and memory-friendly way of sharing data -
that is processed '.dat' data in a form of a '.txt' file with number of
timestamps collected by each pixel and a '.feather' file with timestamp
differences. Additionally, function for plotting both the sensor
population plot and the delta t histograms are provided.

This file can also be imported as a module and contains the following
functions:

    * compact_share_feather - unpacks all '.dat' files in the given folder,
    collects the number of timestamps in each pixel and packs it into a
    '.txt' file, calculates timestamp differences and packs them into a
    '.feather' file.

    * plot_shared - plots the sensor population plot from the '.txt'
    file.

    * collect_and_plot_timestamp_differences_shared_feather - plots the
    delta t histograms from the '.feather' file used for sharing data.

"""

from __future__ import annotations

import glob
import os
import re
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from matplotlib import pyplot as plt
from pyarrow import feather as ft
from tqdm import tqdm

from daplis.functions import calc_diff as cd
from daplis.functions import delta_t as dt
from daplis.functions import unpack as f_up
from daplis.functions import utils

#: Sub-folder of the data folder the shared files are written to
SHARE_DIR = "compact_share"


def compact_share_feather(
    path: str,
    pixels: list,
    rewrite: bool,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int,
    delta_window: float = 50e3,
    include_offset: bool = True,
    apply_calibration: bool = True,
    absolute_timestamps: bool = False,
    cycle_length: float | None = None,
):
    """Collect timestamp differences and sensor population, then zip them.

    Unpacks data in the given folder, calculates timestamp differences
    and sensor population for the specified pixels, saving the timestamp
    differences to a '.feather' file and the sensor population to a '.txt'
    file, in the 'compact_share' folder. Both files are then zipped for
    compact output ready to share. Every file is unpacked once, for
    both.

    Parameters
    ----------
    path : str
        Path to data files.
    pixels : list
        List of pixel numbers for which the timestamp differences should
        be calculated and saved, or list of two lists with pixel numbers
        for peak vs. peak calculations.
    rewrite : bool
        Switch for rewriting the '.feather' file if it already exists.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the "#".
    firmware_version: str
        LinoSPAD2 firmware version. Versions "2212s" (skip) and "2212b"
        (block) are recognized.
    timestamps : int
        Number of timestamps per acquisition cycle per pixel.
    delta_window : float, optional
        Size of a window to which timestamp differences are compared.
        Differences in that window are saved. The default is 50e3 (50 ns).
    include_offset : bool, optional
        Switch for applying offset calibration. The default is True.
    apply_calibration : bool, optional
        Switch for applying TDC and offset calibration. If set to 'True'
        while include_offset is set to 'False', only the TDC calibration is
        applied. The default is True.
    absolute_timestamps : bool, optional
        Indicator for data with absolute timestamps. The default is
        False.
    cycle_length : float, optional
        Length of one acquisition cycle (ps). The default is None, in
        which case it is taken from the first file with photons.

    Raises
    ------
    TypeError
        Only boolean values of 'rewrite' and string values of
        'firmware_version' are accepted. The first error is raised so
        that the files are not accidentally overwritten in the case of
        unclear input.
    FileExistsError
        If the shared files exist and 'rewrite' is False.

    Returns
    -------
    str
        The '.zip' file.
    """
    # parameter type check
    if isinstance(pixels, list) is False:
        raise TypeError(
            "'pixels' should be a list of integers or a list of two lists"
        )
    if isinstance(firmware_version, str) is False:
        raise TypeError(
            "'firmware_version' should be string, '2212s' or '2212b'"
        )
    if isinstance(rewrite, bool) is False:
        raise TypeError("'rewrite' should be boolean")
    if isinstance(daughterboard_number, str) is False:
        raise TypeError(
            "'daughterboard_number' should be string, either 'NL11' or 'A5'"
        )
    if isinstance(motherboard_number, str) is False:
        raise TypeError("'motherboard_number' should be string")

    path = os.path.abspath(path)
    files_all = utils.data_files(path)
    out_file_name = utils.output_name(path)
    share_path = os.path.join(path, SHARE_DIR)
    feather_file = os.path.join(share_path, f"{out_file_name}.feather")
    txt_file = os.path.join(share_path, f"sen_pop_{out_file_name}.txt")
    zip_file = os.path.join(share_path, f"{out_file_name}.zip")
    if os.path.isfile(feather_file) and not rewrite:
        raise FileExistsError(
            f"{feather_file} already exists and 'rewrite' is False."
        )
    os.makedirs(share_path, exist_ok=True)
    dt._remove_numbered_feather_files(share_path, out_file_name)

    pixel_coordinates = dt._pixel_coordinates(firmware_version)
    pixels = utils.pixel_list_transform(pixels)
    pixels_to_collect = sorted({p for group in pixels for p in group})
    calibration = None
    if apply_calibration:
        calibration = dt._single_board_calibration(
            daughterboard_number,
            motherboard_number,
            firmware_version,
            include_offset,
        )

    print(
        "\n> > > Collecting data for delta t plot for the requested "
        "pixels and saving it to .feather in a cycle < < <\n"
    )

    valid_per_pixel = np.zeros(256, dtype=np.int64)
    for file_index, file in enumerate(
        tqdm(files_all, desc="Collecting data")
    ):
        if absolute_timestamps:
            data_pixels, data_timestamps, _ = (
                f_up.unpack_binary_data_with_absolute_timestamps(
                    file,
                    daughterboard_number,
                    motherboard_number,
                    firmware_version,
                    timestamps,
                )
            )
        else:
            data_pixels, data_timestamps = f_up.unpack_binary_data(
                file,
                daughterboard_number,
                motherboard_number,
                firmware_version,
                timestamps,
            )

        # Sensor population: valid timestamps per pixel
        valid = data_timestamps >= 0
        tdc_of = np.broadcast_to(
            np.arange(data_timestamps.shape[0])[:, None],
            data_timestamps.shape,
        )
        valid_per_pixel += np.bincount(
            pixel_coordinates[tdc_of[valid], data_pixels[valid]],
            minlength=256,
        )

        if cycle_length is None:
            if not valid.any():
                continue
            cycle_length = int(np.max(data_timestamps[valid]) * 2500 / 140)

        selected = dt._select_pixel_timestamps(
            data_pixels,
            data_timestamps,
            pixels_to_collect,
            pixel_coordinates,
            timestamps,
            cycle_length + 2 * delta_window,
            calibration,
        )
        deltas = cd.calculate_differences(selected, pixels, delta_window)
        ft.write_feather(
            dt._wide_feather_table(deltas),
            os.path.join(share_path, f"{out_file_name}_{file_index}.feather"),
        )

    dt._combine_intermediate_feather_files(
        path, out_file_name=out_file_name, folder=SHARE_DIR
    )
    np.savetxt(txt_file, valid_per_pixel, fmt="%d", delimiter="\t")

    with ZipFile(zip_file, "w", compression=ZIP_DEFLATED) as zip_object:
        zip_object.write(feather_file, arcname=os.path.basename(feather_file))
        zip_object.write(txt_file, arcname=os.path.basename(txt_file))

    print(
        f"\n> > > Timestamp differences are saved as {out_file_name}.feather "
        f"and sensor population as {os.path.basename(txt_file)} in "
        f"{share_path}, both zipped into {os.path.basename(zip_file)} < < <"
    )
    return zip_file


def plot_shared(
    path,
    daughterboard_number: str,
    motherboard_number: str,
    show_fig: bool = False,
    app_mask: bool = True,
    color: str | None = None,
):
    """Plot sensor population from a '.txt' file.

    Plots the sensor population plot from a '.txt' file saved by
    'compact_share_feather'. Plot is saved in the
    'results/sensor_population' folder under 'path', which is created
    in the case it does not exist.

    Parameters
    ----------
    path : str
        Path to the folder with the '.txt' file with precompiled data.
    daughterboard_number : str
        The LinoSPAD2 daughterboard number.
    motherboard_number : str
        The LinoSPAD2 motherboard number.
    show_fig : bool, optional
        Keep the figure open after saving, for display. The default is
        False, in which case it is closed.
    app_mask : bool, optional
        Switch for applying the mask on warm/hot pixels. The default is
        True.
    color : str, optional
        Color for the plot. The default is None, the colour cycle's.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.

    Raises
    ------
    FileNotFoundError
        If no '.txt' file is in the folder.
    """
    path = os.path.abspath(path)
    found = sorted(
        glob.glob(os.path.join(utils.glob_escape(path), "sen_pop_*.txt"))
    ) or sorted(glob.glob(os.path.join(utils.glob_escape(path), "*.txt")))
    if not found:
        raise FileNotFoundError(f".txt file not found in {path}")
    file = found[0]
    file_name = os.path.splitext(os.path.basename(file))[0]

    data = np.genfromtxt(file, delimiter="")

    # Apply mask if requested
    if app_mask is True:
        data[utils.apply_mask(daughterboard_number, motherboard_number)] = 0

    fig = plt.figure()
    plt.xlabel("Pixel (-)")
    plt.ylabel("Photons (-)")
    plt.plot(data, "o-", color=color)

    folder = utils.results_folder(path, "sensor_population")
    fig.savefig(os.path.join(folder, f"{file_name}.png"))
    if not show_fig:
        plt.close(fig)
    return fig


def collect_and_plot_timestamp_differences_shared_feather(
    path,
    pixels,
    rewrite: bool,
    range_left: int = -10e3,
    range_right: int = 10e3,
    step: int = 1,
    same_y: bool = False,
    color: str | None = None,
):
    """Collect and plot timestamp differences from a '.feather' file.

    Plots timestamp differences from a shared '.feather' file as a grid
    of histograms (one histogram for two pixels), with the number of
    differences within 1 ns of the peak in each title. The plot is
    saved in the 'results/delta_t' folder under 'path' and closed.

    Parameters
    ----------
    path : str
        Path to the folder with the shared '.feather' file.
    pixels : list
        List of pixel numbers for which the timestamp differences
        should be plotted.
    rewrite : bool
        Switch for rewriting the plot if it already exists.
    range_left : int, optional
        Lower limit for timestamp differences, lower values are not used.
        The default is -10e3.
    range_right : int, optional
        Upper limit for timestamp differences, higher values are not used.
        The default is 10e3.
    step : int, optional
        Histogram binning multiplier. The default is 1.
    same_y : bool, optional
        Switch for plotting the histograms with the same y-axis.
        The default is False.
    color : str, optional
        Color for the plot. The default is None, the colour cycle's.

    Raises
    ------
    TypeError
        Only boolean values of 'rewrite' are accepted. The error is
        raised so that the plot does not accidentally gets rewritten.
    FileNotFoundError
        If no '.feather' file is in the folder.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, already saved and closed.
    """
    # parameter type check
    if isinstance(rewrite, bool) is not True:
        raise TypeError("'rewrite' should be boolean")
    path = os.path.abspath(path)

    # the shared file, not a numbered intermediate one of an aborted run
    found = [
        file
        for file in sorted(
            glob.glob(os.path.join(utils.glob_escape(path), "*.feather"))
        )
        if not re.fullmatch(r".*_\d+\.feather", os.path.basename(file))
    ]
    if not found:
        raise FileNotFoundError(f"No '.feather' file found in {path}")
    feather_file = found[0]
    plot_name = os.path.splitext(os.path.basename(feather_file))[0]
    dt._check_plot_rewrite(path, plot_name, rewrite)

    print(
        "\n> > > Plotting timestamps differences as a grid of histograms < < <"
    )
    fig, plotted, missing = dt._plot_delta_t_grid(
        feather_file,
        dt._flatten(pixels),
        range_left,
        range_right,
        step,
        same_y,
        color,
        peak_in_title=True,
        single_figsize=(14, 14),
    )
    dt._save_delta_t_grid(fig, path, plot_name, rewrite, False, plotted, missing)
    return fig
