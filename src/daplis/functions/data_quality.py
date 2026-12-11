"""Module for checking quality of data from LinoSPAD2.

The functions implemented in this module can be used to check data
quality, i.e., to study more closely how sensor population changes
between cycles or how the total number of timestamps in the given pixel
changes over time (cycles).

This file can also be imported as a module and contains the following
functions:

    * sensor_population_by_cycle - unpack data from the chosen file,
    collect number of timestamps in each pixel and cycle and plot the
    sensor population for either chosen cycles or for the starting
    cycle and 3 cycles on each side. The starting cycle can be found
    based on the given threshold, e.g., 0 for any positive signal or
    15 for a signal stronger than 3.5 kHz per pixel. The plots
    are then saved.

    * pixel_population_by_cycle - unpack data for all files in the given
    folder, collect number of timestamps accross all cycles for the
    given pixel and plot them against the cycle number. For clearer
    picture how the signal oscilates, also plot a moving average in a
    window of 100 cycles. The plot is then saved.

    * get_time_ratios - unpack data for all files in given folder,
    calculate the data collection time as the number of cycles in one
    file * the length of one cycle,  calculate the total acquisition
    time as the difference between the modification times of two
    subsequent files, calculate the ratios of these times and calculates
    the average with error.

    * save_file_times - save the modification and creation times of data
    files into a feather file for future use.

    * load_data_from_feather - load the modification and creation time
    of data files from the feather file.

    * sigma_of_count_spread_to_average - get timestamp differences from
    a '.feather' file, plot a histogram of background where no useful
    signal is, plot a jointplot of background signal including spread
    of the counts, plot and fit the spread using Gaussian.

    * sigma_of_count_spread_to_average_from_ft_file - get timestamp
    differences from a '.feather' file, plot a histogram of background
    where no useful signal is, plot a jointplot of background signal
    including spread of the counts, plot and fit the spread using
    Gaussian. Takes the feather file name directly and no raw data is
    required.

"""

from __future__ import annotations

import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.feather as ft
import seaborn as sns
from matplotlib import pyplot as plt
from tqdm import tqdm

from daplis.functions import unpack as f_up
from daplis.functions import utils
from daplis.functions.delta_t import _pixel_coordinates


def _unpack(
    file,
    daughterboard_number,
    motherboard_number,
    firmware_version,
    timestamps,
    absolute_timestamps,
):
    """Unpack one data file, with or without absolute timestamps."""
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
        return data_pixels, data_timestamps
    return f_up.unpack_binary_data(
        file,
        daughterboard_number,
        motherboard_number,
        firmware_version,
        timestamps,
    )


def _population_per_cycle(data_pixels, data_timestamps, pix_coor, timestamps):
    """Count the valid timestamps of every pixel in every cycle.

    Returns an array of shape (256, cycles).
    """
    cycles = data_timestamps.shape[1] // timestamps
    valid = data_timestamps >= 0
    pixel = pix_coor[
        np.arange(data_timestamps.shape[0])[:, None], data_pixels
    ]
    cycle = np.broadcast_to(
        np.arange(data_timestamps.shape[1]) // timestamps,
        data_timestamps.shape,
    )
    return np.bincount(
        pixel[valid] * cycles + cycle[valid], minlength=256 * cycles
    ).reshape(256, cycles)


def sensor_population_by_cycle(
    path: str,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 512,
    app_mask: bool = True,
    include_offset: bool = False,
    apply_calibration: bool = True,
    absolute_timestamps: bool = False,
    correct_pixel_addressing: bool = False,
    cycle_range: list = None,
    threshold: int = 0,
    chosen_file: int = 0,
):
    """
    Collect sensor population data by acquisition cycle.

    Counts the valid timestamps of every pixel in every acquisition
    cycle of one data file and plots the sensor population of the
    chosen cycles. The plots are saved in
    'results/data_quality/senpop_cycle' under 'path' and closed.

    Parameters
    ----------
    path : str
        Path to the data files.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the "#".
    firmware_version : str
        LinoSPAD2 firmware version. Versions '2212s' (skip) and '2212b'
        (block) are recognized.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel. The default
        is 512.
    app_mask : bool, optional
        Switch for applying pixel mask. The default is True.
    include_offset : bool, optional
        Not used: counting photons needs no calibration. Kept so that
        existing calls keep working. The default is False.
    apply_calibration : bool, optional
        Not used, as 'include_offset'. The default is True.
    absolute_timestamps : bool, optional
        Indicator for data with absolute timestamps. The default is
        False.
    correct_pixel_addressing : bool, optional
        Switch for correcting pixel addressing. The default is False.
    cycle_range : list, optional
        List of specific acquisition cycles to plot. The default is None.
    threshold : int, optional
        Threshold for finding the starting cycle: 0 for the first
        cycle where any signal appears. This parameter should be changed
        only in the case no cycles to plot were given manually. The
        default is 0.
    chosen_file : int, optional
        Index of the chosen file, in the order of the file names. The
        default is 0.

    Returns
    -------
    numpy.ndarray
        Valid timestamps of every pixel in every cycle, shape
        (256, cycles).
    """
    path = os.path.abspath(path)
    files_all = utils.data_files(path)
    if not files_all:
        raise FileNotFoundError(f"No '.dat' files found in {path}")
    pix_coor = _pixel_coordinates(firmware_version)
    file = files_all[chosen_file]

    data_pixels, data_timestamps = _unpack(
        file,
        daughterboard_number,
        motherboard_number,
        firmware_version,
        timestamps,
        absolute_timestamps,
    )
    sensor_population = _population_per_cycle(
        data_pixels, data_timestamps, pix_coor, timestamps
    )

    if correct_pixel_addressing:
        sensor_population = np.concatenate(
            (sensor_population[128:], np.flip(sensor_population[:128], 0))
        )
    # The mask is in the corrected numbering for a board on side '23',
    # so it is applied after the correction
    if app_mask is True:
        sensor_population[
            utils.apply_mask(daughterboard_number, motherboard_number)
        ] = 0

    folder = utils.results_folder(path, "data_quality", "senpop_cycle")

    # If cycles are not manually given, find the starting cycle
    if cycle_range is None:
        # Find the pixel where a peak is
        pix_peak = np.argmax(sensor_population[:, -1])
        # First cycle where the peak is above the threshold, which can
        # be set to 15 for signal above 3.5 kHz
        above = np.nonzero(sensor_population[pix_peak, :] > threshold)[0]
        if not above.size:
            raise ValueError(
                f"No cycle has more than {threshold} timestamps in pixel "
                f"{pix_peak}; lower 'threshold' or give 'cycle_range'."
            )
        cycle_start = int(above.min())
        cycle_range = [
            x
            for x in range(cycle_start - 3, cycle_start + 3)
            if 0 <= x < sensor_population.shape[1]
        ]

    stem = os.path.splitext(os.path.basename(file))[0]
    for cycle in cycle_range:
        fig = plt.figure()
        plt.plot(sensor_population[:, cycle], "-.")
        plt.xlabel("Pixel index (-)")
        plt.ylabel("Sensor population (-)")
        plt.title(f"Cycle {cycle}")
        plt.tight_layout()
        fig.savefig(os.path.join(folder, f"{stem}_cycle_{cycle}.png"))
        plt.close(fig)

    return sensor_population


def pixel_population_by_cycle(
    path,
    pix_to_plot,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 512,
    include_offset: bool = False,
    apply_calibration: bool = True,
    absolute_timestamps: bool = False,
    color: str | None = None,
):
    """
    Collect and plot pixel population data by acquisition cycle.

    Counts the valid timestamps of one pixel in every acquisition cycle
    of every data file, and plots them with their moving average over
    100 cycles. The plot is saved in 'results/data_quality/pixpop_cycle'
    under 'path' and closed.

    Parameters
    ----------
    path : str
        Path to the data files.
    pix_to_plot : int
        Pixel number to plot.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the "#".
    firmware_version : str
        LinoSPAD2 firmware version. Versions "2212s" (skip) and "2212b"
        (block) are recognized.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel. The default
        is 512.
    include_offset : bool, optional
        Not used: counting photons needs no calibration. Kept so that
        existing calls keep working. The default is False.
    apply_calibration : bool, optional
        Not used, as 'include_offset'. The default is True.
    absolute_timestamps : bool, optional
        Indicator for data with absolute timestamps. The default is
        False.
    color : str, optional
        Color for the plot. The default is None, the colour cycle's.

    Returns
    -------
    numpy.ndarray
        Valid timestamps of the pixel in every cycle of the run.
    """
    path = os.path.abspath(path)
    files_all = utils.data_files(path)
    if not files_all:
        raise FileNotFoundError(f"No '.dat' files found in {path}")
    pix_coor = _pixel_coordinates(firmware_version)
    tdc, pix_c = np.argwhere(pix_coor == pix_to_plot)[0]

    pixel_pop = []
    for file in tqdm(files_all, desc="Collecting data"):
        data_pixels, data_timestamps = _unpack(
            file,
            daughterboard_number,
            motherboard_number,
            firmware_version,
            timestamps,
            absolute_timestamps,
        )
        hits = (data_pixels[tdc] == pix_c) & (data_timestamps[tdc] >= 0)
        pixel_pop.append(hits.reshape(-1, timestamps).sum(axis=1))
    pixel_pop = np.concatenate(pixel_pop)

    # Moving average of number of timestamps per 100 cycles, aligned
    # with the cycles it averages
    moving_average = np.convolve(pixel_pop, np.ones(100) / 100, mode="valid")
    offset = (100 - 1) // 2

    fig = plt.figure()
    plt.plot(pixel_pop, "-.", color=color, label="Pixel population")
    plt.plot(
        range(offset, len(moving_average) + offset),
        moving_average,
        label="Average in 100 cycles",
    )
    plt.xlabel("Acquisition cycle (-)")
    plt.ylabel("# of timestamps (-)")
    plt.legend()
    plt.title(f"Pixel {pix_to_plot}")

    folder = utils.results_folder(path, "data_quality", "pixpop_cycle")
    fig.savefig(
        os.path.join(folder, f"{utils.output_name(path)}_{pix_to_plot}.png")
    )
    plt.close(fig)
    return pixel_pop


def get_time_ratios(
    path: str,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int,
    include_offset: bool = False,
    apply_calibration: bool = True,
    absolute_timestamps: bool = False,
):
    """Calculate the ratio of data-collection time to file-saving time.

    Compares the time of actual data collection - the cycles in a file
    times the length of one cycle - with the time between the writing
    of that file and the next one.

    Parameters
    ----------
    path : str
        Path to the folder with the data files.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the "#".
    firmware_version : str
        LinoSPAD2 firmware version. Either '2212s' (skip) or '2212b' (block).
    timestamps : int
        Number of timestamps per cycle per TDC per acquisition cycle.
    include_offset : bool, optional
        Not used: the ratio needs no calibration. Kept so that existing
        calls keep working. The default is False.
    apply_calibration : bool, optional
        Not used, as 'include_offset'. The default is True.
    absolute_timestamps : bool, optional
        Indicator for data with absolute timestamps. The default is
        False.

    Returns
    -------
    tuple of float
        The average ratio and its standard error.
    """
    path = os.path.abspath(path)
    # In the order they were written: the time between two files is what
    # is measured here
    files = sorted(utils.data_files(path), key=os.path.getmtime)
    if len(files) < 2:
        raise ValueError("At least two data files are needed.")

    number_of_cycles = []
    collecting_times = []
    tmsp_maxes = []

    for i in range(len(files) - 1):
        _, data_timestamps = _unpack(
            files[i],
            daughterboard_number,
            motherboard_number,
            firmware_version,
            timestamps,
            absolute_timestamps,
        )
        valid = data_timestamps[data_timestamps >= 0]
        if valid.size:
            tmsp_maxes.append(np.max(valid) * 2500 / 140)
        number_of_cycles.append(data_timestamps.shape[1] // timestamps)
        collecting_times.append(
            os.path.getmtime(files[i + 1]) - os.path.getmtime(files[i])
        )

    if not tmsp_maxes:
        raise ValueError("No data file holds a single photon.")
    # Length of one cycle, from the latest timestamp seen (s)
    tp_max = max(tmsp_maxes) / 1e12

    ratios = [
        cycles * tp_max / collecting
        for cycles, collecting in zip(number_of_cycles, collecting_times)
        if collecting > 0
    ]

    ratio_average = float(np.mean(ratios))
    error = float(np.std(ratios) / np.sqrt(len(ratios)))

    print("Number of cycles:", number_of_cycles[0])
    print("Ratio average: ", ratio_average)
    print("Ratio error: ", error)
    return ratio_average, error


def save_file_times(path):
    """
    Save creation and modification times of data files into a .feather file.

    Parameters
    ----------
    path : str
        Path to the data files.

    """
    file_list = glob.glob(os.path.join(path, "*.dat*"))
    files_data = []

    file_list.sort()

    first_file_name = os.path.basename(file_list[0])[:-4]
    last_file_name = os.path.basename(file_list[-1])[:-4]

    for file_path in file_list:
        file_name = os.path.basename(file_path)
        creation_time = os.path.getctime(file_path)
        modification_time = os.path.getmtime(file_path)
        files_data.append(
            (
                file_name,
                datetime.fromtimestamp(creation_time),
                datetime.fromtimestamp(modification_time),
            )
        )

    df = pd.DataFrame(
        files_data, columns=["File Name", "Creation Time", "Modification Time"]
    )

    feather_filename = f"{first_file_name}_-_{last_file_name}.feather"
    ft.write_feather(df, os.path.join(path, feather_filename))

    return df


def load_data_from_feather(path):
    """Load the creation and modification time from a feather file.

    Parameters
    ----------
    path : str
        Path to the data files.

    """
    feather_files = glob.glob(os.path.join(path, "*.feather"))
    if feather_files:
        df_loaded = ft.read_feather(feather_files[0])
        return df_loaded
    else:
        print("No feather files found.")
        return None


def _extend_spread_range(spread_bins, spread_counts, extension: int):
    """Extend the background spread bins and counts.

    Can be used to extend the background histogram to both sides while
    keeping the same bin size and assigning zero counts to the newly
    added bins. Should improve the fit and, therefore, the sigma value.

    Parameters
    ----------
    spread_bins : array-like
        Original bins of the background spread histogram.
    spread_counts : array-like
        Original counts of the background spread histogram.
    extension : int
        Number of elements to add to the original bins and counts from
        each side.

    Returns
    -------
    array-like, array-like
        Extended bins and counts of the background spread histogram.
    """
    # Calculate the step size between elements
    step_size = spread_bins[1] - spread_bins[0]

    # Create arrays to add on both sides
    left_extension = np.arange(
        spread_bins[0] - extension * step_size,
        spread_bins[0],
        step_size,
    )
    right_extension = np.arange(
        spread_bins[-1] + step_size,
        spread_bins[-1] + (extension + 1) * step_size,
        step_size,
    )

    # Concatenate arrays
    extended_array = np.concatenate(
        (left_extension, spread_bins, right_extension)
    )
    extended_counts = np.concatenate(
        (np.zeros(extension), spread_counts, np.zeros(extension))
    )

    return extended_array, extended_counts


def _background_spread(data_cut, folder, name, step, bins_sigma, extend):
    """Plot the background histogram and fit the spread of its counts.

    Saves three figures in 'folder', named after 'name', and closes
    them.

    Returns
    -------
    tuple
        The fit parameters of the spread and their covariance.
    """
    data_cut = np.asarray(data_cut, dtype=float)
    data_cut = data_cut[np.isfinite(data_cut)]
    if data_cut.size < 2:
        raise ValueError("Not enough timestamp differences in the range.")

    # Bins in units of 17.857 ps of the average LinoSPAD2 TDC bin width
    width = 2.5 / 140 * 1e3 * step
    bins = np.arange(np.min(data_cut), np.max(data_cut), width)
    counts, bin_edges = np.histogram(data_cut, bins=bins)
    bin_centers = (bin_edges - width / 2)[1:]

    # Background histogram
    fig = plt.figure()
    plt.step(bin_centers, counts, color="tomato")
    plt.title(f"Histogram of delta ts\nBin size is {bins[1] - bins[0]:.2f} ps")
    plt.xlabel(r"$\Delta$t (ps)")
    plt.ylabel("# of coincidences (-)")
    fig.savefig(os.path.join(folder, f"{name}_bckg_hist.png"))
    plt.close(fig)

    # Seaborn join histograms of background including the spread
    grid = sns.jointplot(
        x=bin_centers, y=counts, height=10, marginal_kws=dict(bins=bins_sigma)
    )
    grid.figure.suptitle("Histogram of delta ts with histograms of spread")
    grid.set_axis_labels(r"$\Delta$t (ps)", "# of coincidences (-)")
    grid.figure.savefig(os.path.join(folder, f"{name}_bckg_hist_joint.png"))
    plt.close(grid.figure)

    # Histogram of the spread plus Gaussian fit
    counts_spread, bin_edges_spread = np.histogram(counts, bins=bins_sigma)
    bin_centers_spread = (
        bin_edges_spread - (bin_edges_spread[1] - bin_edges_spread[0]) / 2
    )[1:]

    # Extend the range (if required) for the background spread for a
    # better fit
    if extend > 0:
        bin_centers_spread, counts_spread = _extend_spread_range(
            bin_centers_spread, counts_spread, extend
        )

    pars, covs = utils.fit_gaussian(bin_centers_spread, counts_spread)

    fig, ax = plt.subplots()
    ax.step(
        bin_centers_spread,
        counts_spread,
        label="Spread of counts",
        color="darkorchid",
    )
    ax.plot(
        bin_centers_spread,
        utils.gaussian(bin_centers_spread, *pars),
        label="Fit",
        color="#cc8c32",
    )
    ax.set_title(
        f"Ratio of spread to average: {pars[2] / np.mean(counts) * 100:.1f} %"
    )
    ax.set_xlabel("Spread (-)")
    ax.set_ylabel("Counts (-)")
    ax.text(
        0.07,
        0.9,
        f"σ={pars[2]:.2f}±{np.sqrt(covs[2, 2]):.2f}",
        transform=ax.transAxes,
        fontsize="small",
        bbox=dict(
            facecolor="white", edgecolor="black", boxstyle="round,pad=0.5"
        ),
    )
    fig.savefig(os.path.join(folder, f"{name}_bckg_spread_hist_.png"))
    plt.close(fig)
    return pars, covs


def sigma_of_count_spread_to_average(
    path: str,
    pixels: list,
    range_left: float = 20e3,
    range_right: float = 40e3,
    step: int = 10,
    bins_sigma: int = 20,
    extend: int = 0,
):
    """Plot and fit background spread from the feather file.

    Collect timestamp differences for the requested pixels from the
    '.feather' file of the data in 'path', plot histogram of the
    background signal, plot a jointplot of the background with the
    spread of the background, fit the spread and calculate the ratio of
    the sigma of that spread to average background signal. The plots
    are saved in 'results/bckg_spread' under 'path' and closed.

    Parameters
    ----------
    path : str
        Path to the data files. The '.feather' file is the one the
        'delta_t' functions saved for them in 'delta_ts_data'; if there
        is none, the first '.feather' file in 'path' itself is used.
    pixels : list
        Pixels which should be used for analysis.
    range_left : int, optional
        Lower limit for timestamp differences, lower values are not used.
        The default is 20e3.
    range_right : int, optional
        Upper limit for timestamp differences, higher values are not used.
        The default is 40e3.
    step : int, optional
        Multiplier of the average LinoSPAD2 TDC width of 17.857 ps that
        is used for histograms. The default is 10.
    bins_sigma : int, optional
        Number of bins used for plotting the histogram of the background
        spread. The default 20.
    extend: int, optional
        Number of elements to add to the background spread histogram
        for a better fit. The default is 0, when no elements are added.

    Returns
    -------
    tuple
        The fit parameters of the spread and their covariance.
    """
    path = os.path.abspath(path)
    try:
        ft_file = utils.find_feather_file(path)
    except FileNotFoundError:
        found = sorted(
            glob.glob(os.path.join(utils.glob_escape(path), "*.feather"))
        )
        if not found:
            raise
        ft_file = found[0]
    return sigma_of_count_spread_to_average_from_ft_file(
        path,
        ft_file,
        pixels,
        range_left=range_left,
        range_right=range_right,
        step=step,
        bins_sigma=bins_sigma,
        extend=extend,
    )


def sigma_of_count_spread_to_average_from_ft_file(
    path: str,
    ft_file: str,
    pixel_pair: list,
    range_left: float = 20e3,
    range_right: float = 40e3,
    step: int = 10,
    bins_sigma: int = 20,
    extend: int = 0,
):
    """Plot and fit background spread from the feather file.

    Collect timestamp differences for the requested pixels from the
    given feather file, plot histogram of the background signal,
    plot a jointplot of the background with the spread of the
    background, fit the spread and calculate the ratio of the sigma of
    that spread to average background signal. Only the feather file
    is required without the raw data and the feather file is chosen
    directly. The plots are saved in 'results/bckg_spread' under 'path'
    and closed.

    Parameters
    ----------
    path : str
        Path to where the feather file is.
    ft_file : str
        Feather file with timestamp differences; a relative name is
        looked for in the current folder, then in 'path'.
    pixel_pair : list
        Two pixels which should be used for analysis.
    range_left : int, optional
        Lower limit for timestamp differences, lower values are not used.
        The default is 20e3.
    range_right : int, optional
        Upper limit for timestamp differences, higher values are not used.
        The default is 40e3.
    step : int, optional
        Multiplier of the average LinoSPAD2 TDC width of 17.857 ps that
        is used for histograms. The default is 10.
    bins_sigma : int, optional
        Number of bins used for plotting the histogram of the background
        spread. The default 20.
    extend: int, optional
        Number of elements to add to the background spread histogram
        for a better fit. The default is 0, when no elements are added.

    Returns
    -------
    tuple
        The fit parameters of the spread and their covariance.
    """
    path = os.path.abspath(path)
    ft_file = utils.find_feather_file(path, ft_file)
    name = os.path.splitext(os.path.basename(ft_file))[0]

    column = f"{pixel_pair[0]},{pixel_pair[1]}"
    data_cut = ft.read_feather(ft_file, columns=[column])[column]

    # Cut the data from the background only; without the offset
    # calibration, the delta t peak rarely goes outside the 10 ns mark
    data_cut = data_cut[(data_cut > range_left) & (data_cut < range_right)]

    folder = utils.results_folder(path, "bckg_spread")
    return _background_spread(
        data_cut, folder, name, step, bins_sigma, extend
    )
