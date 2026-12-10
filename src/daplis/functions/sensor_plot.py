"""
Module with scripts for plotting the LinoSPAD2 sensor population.

This script utilizes an unpacking module used specifically for the
LinoSPAD2 data output.

This file can also be imported as a module and contains the following
functions:

    * collect_data_and_apply_mask - Collect data from files and apply
    mask to the valid pixel count.

    * plot_single_pix_hist - Plot a histogram for each pixel in the given
    range.

    * plot_sensor_population - Plot number of timestamps in each pixel
    for all data files. The collected numbers are saved to
    'senpop_data' as an '.npy' and replotted from there on every later
    call.

    * plot_sensor_population_full_sensor - Plot the number of timestamps
    in each pixel for all data files from two different FPGAs/sensor
    halves.

    * unpickle_plot - unpickle a saved sensor population figure.
"""

from __future__ import annotations

import glob
import os
import pickle
from datetime import datetime

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from tqdm import tqdm

from daplis.functions import unpack as f_up
from daplis.functions import utils


def collect_data_and_apply_mask(
    files: list[str] | str,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int,
    apply_hot_pixel_mask: bool = True,
    absolute_timestamps: bool = False,
    save_to_file: bool = False,
    correct_pix_address: bool = False,
    calculate_rates: bool = False,
    acq_window_length: float | None = None,
    number_of_cycles: float | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Collect data from files and return number of timestamps in pixels.

    Unpacks data and returns the number of timestamps (and photon rate)
    in each pixel. Optionally, aplly mask or hot pixels, save the data
    into a file.


    Parameters
    ----------
    files : List[str], str
        List of data file paths.
    daughterboard_number : str
        The LinoSPAD2 daughterboard number.
    motherboard_number : str
        The LinoSPAD2 motherboard number, including the "#".
    firmware_version : str
        LinoSPAD2 firmware version.
    timestamps : int
        Number of timestamps per pixel per acquisition cycle.
    apply_hot_pixel_mask : bool, optional
        Switch for applying the mask on warm/hot pixels. Default is True.
    absolute_timestamps : bool, optional
        Indicator for data files with absolute timestamps. Default is
        False.
    correct_pix_address : bool, optional
        Check for correcting the pixel addressing. The default is False.
    calculate_rates : bool, optional
        Switch for calculating the photon rate for each pixel. The
        default is False.
    acq_window_length : float, optional
        Length of each acquisition cycle; maximum is 4 ms. If None,
        estimated from the data. The default is None.
    number_of_cycles : float, optional
        Number of acquisition cycles per data file. If None,
        estimated from the data. The default is None.

    Returns
    -------
    timestamps_per_pixel : ndarray of shape (256,)
        Number of valid timestamps accumulated in each pixel.
    rates : ndarray of shape (256,), optional
        Returned only when 'calculate_rates=True'. Photon detection rates
        per pixel, in events per second.
    """
    # Define matrix of pixel coordinates, where rows are numbers of TDCs
    # and columns are the pixels that connected to these TDCs
    if firmware_version == "2212s":
        pixel_coordinates = np.arange(256).reshape(4, 64).T
    elif firmware_version == "2212b":
        pixel_coordinates = np.arange(256).reshape(64, 4)
    else:
        raise ValueError(
            f"Firmware version {firmware_version!r} is not recognized; "
            "use '2212s' or '2212b'."
        )

    timestamps_per_pixel = np.zeros(256)
    max_timestamp = 0
    cycles_in_files = 0

    # In the case a single file is passed, make a list out of it
    if isinstance(files, str):
        files = [files]

    for i in tqdm(range(len(files)), desc="Collecting data"):
        if not absolute_timestamps:
            data_pixels, data_timestamps = f_up.unpack_binary_data(
                files[i],
                daughterboard_number,
                motherboard_number,
                firmware_version,
                timestamps,
            )
        else:
            data_pixels, data_timestamps, _ = (
                f_up.unpack_binary_data_with_absolute_timestamps(
                    files[i],
                    daughterboard_number,
                    motherboard_number,
                    firmware_version,
                    timestamps,
                )
            )
        if data_timestamps.size:
            max_timestamp = max(max_timestamp, np.max(data_timestamps))
        cycles_in_files += data_timestamps.size / 64 / timestamps
        # Valid timestamps counted per pixel in one pass: the pixel of
        # each one is looked up from its TDC and its pixel code
        valid = data_timestamps >= 0
        tdc_of = np.broadcast_to(
            np.arange(data_timestamps.shape[0])[:, None],
            data_timestamps.shape,
        )
        timestamps_per_pixel += np.bincount(
            pixel_coordinates[tdc_of[valid], data_pixels[valid]],
            minlength=256,
        )

    if correct_pix_address:
        fix = np.zeros(len(timestamps_per_pixel))
        fix[:128] = timestamps_per_pixel[128:]
        fix[128:] = np.flip(timestamps_per_pixel[:128])
        timestamps_per_pixel = fix
        del fix

    # The mask is applied after the address correction: the mask file of
    # a board on side '23' is in the corrected numbering. On the NL11 #21
    # data of 2026-08-28 its hot pixels (4-12 million counts against a
    # few hundred thousand) sit exactly at the mask's numbers once the
    # addresses are corrected.
    if apply_hot_pixel_mask:
        mask = utils.apply_mask(daughterboard_number, motherboard_number)
        timestamps_per_pixel[mask] = 0

    # if calculate_rates:
    #     if acq_window_length is None:
    #         acq_window_length = np.max(data[:].T[1]) * 1e-12
    #     if number_of_cycles is None:
    #         number_of_cycles = len(np.where(data[0].T[0] == -2)[0])
    if calculate_rates:
        if acq_window_length is None:
            acq_window_length = int(max_timestamp * 2500 / 140) * 1e-12
        # Cycles of every file, rather than the last file's times the
        # number of files
        total_cycles = (
            cycles_in_files
            if number_of_cycles is None
            else number_of_cycles * len(files)
        )

        rates = timestamps_per_pixel / acq_window_length / total_cycles

    if save_to_file:
        files.sort(key=os.path.getmtime)
        file_name = files[0][:-4] + "-" + files[-1][:-4]
        try:
            os.chdir("senpop_data")
        except FileNotFoundError as _:
            os.mkdir("senpop_data")
            os.chdir("senpop_data")

        np.savetxt(f"{file_name}_senpop_numbers.txt", timestamps_per_pixel)
        os.chdir("..")

    if calculate_rates:
        return timestamps_per_pixel, rates
    else:
        return timestamps_per_pixel


def plot_single_pix_hist(
    path,
    pixels,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 512,
    cycle_length: float = 4e9,
    multiplier: int = 1e6,
    fit_average: bool = False,
    color: str | None = None,
):
    """Plot a histogram for each pixel in the given range.

    Used mainly for checking the homogeneity of the LinoSPAD2 output
    (mainly clock and acquisition window size settings).

    Parameters
    ----------
    path : str
        Path to data file.
    pixels : array-like, list
        Array of pixels indices.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the '#'.
    firmware_version : str
        LinoSPAD2 firmware version.
    timestamps : int, optional
        Number of timestamps per pixel per acquisition cycle. The
        default is 512.
    cycle_length : float, optional
        Length of the data acquisition cycle. The default is 4e9, or 4 ms.
    multiplier : int, optional
        Multiplier of 17.857 for the bin size of the histogram. The
        default is 1e6.
    fit_average : int, optional
        Switch for fitting averages of histogram counts in windows of
        +/-10. The default is False.
    color : str, optional
        Color of the histogram. The default is 'teal'.

    Returns
    -------
    None.

    """
    # parameter type check
    if isinstance(firmware_version, str) is not True:
        raise TypeError("'firmware_version' should be a string")
    if isinstance(daughterboard_number, str) is not True:
        raise TypeError("'daughterboard_number' should be a string")
    if isinstance(motherboard_number, str) is not True:
        raise TypeError("'motherboard_number' should be a string")

    def _lin_fit(x, a, b):
        return a * x + b

    if type(pixels) is int:
        pixels = [pixels]

    os.chdir(path)

    # data_files = glob.glob("*.dat*")
    data_files = glob.glob("*.dat*")
    data_files.sort(key=os.path.getmtime)

    for i, num in enumerate(data_files):
        print(f"> > > Plotting pixel histograms, Working on {num} < < <\n")

        data_pixels, data_timestamps = f_up.unpack_binary_data(
            num,
            daughterboard_number,
            motherboard_number,
            firmware_version,
            timestamps,
        )

        bins = np.arange(
            0, cycle_length, 2500 / 140 * multiplier
        )  # bin size of 17.867 us

        if pixels is None:
            pixels = np.arange(145, 165, 1)

        for i, _ in enumerate(pixels):
            plt.figure()
            # Define matrix of pixel coordinates, where rows are numbers
            # of TDCs and columns are the pixels that connected to
            # these TDCs
            if firmware_version == "2212s":
                pix_coor = np.arange(256).reshape(4, 64).T
            elif firmware_version == "2212b":
                pix_coor = np.arange(256).reshape(64, 4)
            else:
                raise ValueError(
                    f"Firmware version {firmware_version!r} is not recognized; "
                    "use '2212s' or '2212b'."
                )
            tdc, pix = np.argwhere(pix_coor == pixels[i])[0]
            mask = (data_pixels[tdc] == pix) & (data_timestamps[tdc] >= 0)
            ind = np.nonzero(mask)[0]
            data_to_plot = data_timestamps[tdc][ind]

            n, b, p = plt.hist(data_to_plot, bins=bins, color=color)
            if fit_average is True:
                av_win = np.zeros(int(len(n) / 10) + 1)
                av_win_in = np.zeros(int(len(n) / 10) + 1)
                for j, _ in enumerate(av_win):
                    av_win[j] = n[j * 10 : j * 10 + 1]
                    av_win_in[j] = b[j * 10 : j * 10 + 1]

                a = 1
                b = np.average(n)

                par, _ = curve_fit(_lin_fit, av_win_in, av_win, p0=[a, b])

                av_win_fit = _lin_fit(av_win_in, par[0], par[1])

            plt.xlabel("Time (ps)")
            plt.ylabel("Counts (-)")
            # plt.plot(av_win_in, av_win, color="black", linewidth=8)
            if fit_average is True:
                plt.gcf()
                plt.plot(av_win_in, av_win_fit, linewidth=8)
            plt.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            plt.title(f"Pixel {pixels[i]}")
            try:
                os.chdir("results/single pixel histograms")
            except FileNotFoundError as _:
                os.makedirs("results/single pixel histograms")
                os.chdir("results/single pixel histograms")
            plt.savefig(f"{num}, pixel {pixels[i]}.png")
            os.chdir("../..")


#: Sub-folder, inside the data folder, holding the saved sensor-population
#: data. The same folder 'cross_talk.plot_cross_talk_peaks' reads the
#: population from.
SENPOP_DIR = "senpop_data"

#: Acquisition parameters compared against the saved ones when replotting.
#: A mismatch means the '.npy' describes a different measurement than the
#: call asks for, so it is reported instead of being replotted silently.
_SENPOP_KEY_PARAMS = (
    "daughterboard_number",
    "motherboard_number",
    "firmware_version",
    "timestamps",
    "apply_hot_pixel_mask",
    "correct_pix_address",
    "absolute_timestamps",
    "number_of_files",
    "files",
)


def _senpop_npy_path(path: str, plot_name: str) -> str:
    """Return the '.npy' path holding one dataset's population data.

    Parameters
    ----------
    path : str
        Path to the folder with the data files.
    plot_name : str
        Data-file range the plot covers, e.g.
        '0000010000-0000010009'; the same stem the figures use.

    Returns
    -------
    str
        Absolute path to '<path>/senpop_data/<plot_name>_senpop.npy'.
    """
    return os.path.join(
        os.path.abspath(path), SENPOP_DIR, f"{plot_name}_senpop.npy"
    )


def _senpop_metadata(files: list[str], **params) -> dict:
    """Build the metadata saved alongside the sensor population data.

    Records what the numbers describe - which files were unpacked, with
    which board, firmware and masking - so a saved population can be
    identified months later, and a replot can tell whether the '.npy' on
    disk answers the call it is about to serve.

    Parameters
    ----------
    files : list[str]
        Data files that were unpacked.
    **params
        Acquisition parameters of the call: 'path',
        'daughterboard_number', 'motherboard_number',
        'firmware_version', 'timestamps', 'apply_hot_pixel_mask',
        'correct_pix_address', 'absolute_timestamps' and 'max_files'.

    Returns
    -------
    dict
        The metadata dictionary.
    """
    from daplis import __version__ as daplis_version

    return {
        "files": [os.path.basename(file) for file in files],
        "number_of_files": len(files),
        "collected": datetime.now().isoformat(timespec="seconds"),
        "daplis_version": daplis_version,
        **params,
    }


def _save_senpop_data(
    npy_path: str,
    timestamps_per_pixel: np.ndarray,
    rates: np.ndarray,
    metadata: dict,
) -> str:
    """Save the sensor population, the rates and their metadata to '.npy'.

    One pickled dictionary per dataset, so the counts, the photon rates
    and the description of the acquisition cannot drift apart. Written
    next to the '.txt' that 'collect_data_and_apply_mask' saves with
    'save_to_file=True', which 'cross_talk' reads.

    Parameters
    ----------
    npy_path : str
        Path to write, from '_senpop_npy_path'. Its folder is created if
        it does not exist.
    timestamps_per_pixel : np.ndarray of shape (256,)
        Number of timestamps accumulated in each pixel.
    rates : np.ndarray of shape (256,)
        Photon rate in each pixel, in Hz.
    metadata : dict
        Acquisition metadata, from '_senpop_metadata'.

    Returns
    -------
    str
        The path the data was saved to.
    """
    os.makedirs(os.path.dirname(npy_path), exist_ok=True)
    np.save(
        npy_path,
        {
            "timestamps_per_pixel": timestamps_per_pixel,
            "rates": rates,
            "metadata": metadata,
        },
        allow_pickle=True,
    )
    return npy_path


def _load_senpop_data(npy_path: str) -> dict | None:
    """Load saved sensor population data, or None if it is unusable.

    Parameters
    ----------
    npy_path : str
        Path to the saved '.npy', from '_senpop_npy_path'.

    Returns
    -------
    dict | None
        Dictionary with the keys "timestamps_per_pixel", "rates" and
        "metadata", or None when the file is missing or cannot be read -
        an unreadable saved file is collected anew, never fatal.
    """
    if not os.path.isfile(npy_path):
        return None
    try:
        saved = np.load(npy_path, allow_pickle=True).item()
    except (OSError, ValueError, EOFError, pickle.UnpicklingError):
        print(
            f"\n> > > Saved data in '{npy_path}' could not be read, "
            "collecting the data anew < < <\n"
        )
        return None
    if not all(
        key in saved for key in ("timestamps_per_pixel", "rates", "metadata")
    ):
        print(
            f"\n> > > Saved data in '{npy_path}' is incomplete, collecting "
            "the data anew < < <\n"
        )
        return None
    return saved


def _report_senpop_mismatch(saved_metadata: dict, metadata: dict) -> bool:
    """Say whether saved data was taken with other parameters.

    A call asking for a different firmware, board, masking or number of
    timestamps than the one that produced the saved numbers is not
    answered by them, so the data are then collected anew rather than
    the wrong measurement replotted.

    Parameters
    ----------
    saved_metadata : dict
        Metadata read back from the '.npy'.
    metadata : dict
        Metadata the current call would have saved.

    Returns
    -------
    bool
        True when the saved data cannot be reused.
    """
    differences = [
        (key, saved_metadata.get(key), metadata.get(key))
        for key in _SENPOP_KEY_PARAMS
        if key in saved_metadata
        and saved_metadata.get(key) != metadata.get(key)
    ]
    if not differences:
        return False
    print(
        "\n> > > The saved data was collected with parameters other than "
        "the requested ones: < < <"
    )
    for key, was, now in differences:
        print(f"      {key}: saved '{was}', requested '{now}'")
    print("> > > Collecting the data anew < < <\n")
    return True


def _rate_scale(rates: np.ndarray) -> tuple[float, str]:
    """Pick the unit the photon rates are plotted in.

    Parameters
    ----------
    rates : np.ndarray
        Photon rate in each pixel, in Hz.

    Returns
    -------
    tuple[float, str]
        Divisor the rates are scaled by and the name of the resulting
        unit, e.g. (1e6, 'MHz').
    """
    if np.max(rates) > 1e6:
        return 1e6, "MHz"
    elif np.max(rates) > 1e3:
        return 1e3, "kHz"
    else:
        return 1, "Hz"


def _add_peak_legend(
    data_line: Line2D,
    timestamps_per_pixel: np.ndarray,
    rates: np.ndarray,
    peak_threshold: int,
    rate_scale: float,
    rate_unit: str,
) -> np.ndarray:
    """Find the peaks and put their positions and rates in the legend.

    Peaks are always searched in the number of timestamps, not in the
    rates, so both figures of a plot report the same pixels.

    Parameters
    ----------
    data_line : Line2D
        The plotted line; the legend entries borrow its color.
    timestamps_per_pixel : np.ndarray of shape (256,)
        Number of timestamps in each pixel, where the peaks are looked
        for.
    rates : np.ndarray of shape (256,)
        Photon rate in each pixel, in Hz, reported for each peak found.
    peak_threshold : int
        Multiplier applied to the median across the sensor to set the
        height a peak has to reach.
    rate_scale : float
        Divisor the rates are scaled by for the legend.
    rate_unit : str
        Name of the unit the scaled rates are in.

    Returns
    -------
    np.ndarray
        Positions of the peaks found.
    """
    threshold = np.median(timestamps_per_pixel) * peak_threshold
    peaks, _ = find_peaks(timestamps_per_pixel, height=threshold)
    peaks = np.unique(peaks)

    peak_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="--",
            color=data_line.get_color(),
            label=f"Peak at {peak_index}, "
            f"Rate: {rates[peak_index] / rate_scale:.2f} {rate_unit}",
        )
        for peak_index in peaks
    ]
    plt.legend(handles=peak_handles, loc="best")

    return peaks


def _plot_sensor_population_figure(
    y_values: np.ndarray,
    y_label: str,
    timestamps_per_pixel: np.ndarray,
    rates: np.ndarray,
    rate_scale: float,
    rate_unit: str,
    y_scale: str = "linear",
    look_for_peaks: bool = True,
    peak_threshold: int = 10,
) -> plt.Figure:
    """Plot one sensor population figure - the rates or the timestamps.

    Parameters
    ----------
    y_values : np.ndarray of shape (256,)
        What to plot against the pixel number: the scaled photon rates
        or the number of timestamps.
    y_label : str
        Label of the y-axis, including the unit.
    timestamps_per_pixel : np.ndarray of shape (256,)
        Number of timestamps in each pixel; the peaks are looked for
        here regardless of what is plotted.
    rates : np.ndarray of shape (256,)
        Photon rate in each pixel, in Hz, reported for each peak found.
    rate_scale : float
        Divisor the rates are scaled by for the legend.
    rate_unit : str
        Name of the unit the scaled rates are in.
    y_scale : str, optional
        Scale for the y-axis of the plot. Use "log" for logarithmic.
        The default is "linear".
    look_for_peaks : bool, optional
        Switch for finding the highest peaks. The default is True.
    peak_threshold : int, optional
        Threshold multiplier that is applied to median across the whole
        sensor for finding peaks. The default is 10.

    Returns
    -------
    plt.Figure
        The generated figure.
    """
    fig = plt.figure()
    fig.subplots_adjust(top=0.94, right=0.93)
    if y_scale == "log":
        plt.yscale("log")

    (data_line,) = plt.plot(y_values, "o-")
    plt.xlabel("Pixel number (-)")
    plt.ylabel(y_label)

    if look_for_peaks:
        _add_peak_legend(
            data_line,
            timestamps_per_pixel,
            rates,
            peak_threshold,
            rate_scale,
            rate_unit,
        )
    else:
        plt.legend(loc="best")

    return fig


def plot_sensor_population(
    path: str,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 512,
    y_scale: str = "linear",
    apply_hot_pixel_mask: bool = True,
    look_for_peaks: bool = True,
    peak_threshold: int = 10,
    max_files: int | None = None,
    pickle_fig: bool = False,
    correct_pix_address: bool = False,
    absolute_timestamps: bool = False,
    rewrite: bool = False,
) -> tuple[plt.Figure, plt.Figure]:
    """Plot number of timestamps in each pixel for all datafiles.

    Plot sensor population as number of timestamps vs. pixel number.
    Analyzes all data files in the given folder. The output figure is
    saved in the "results" folder, which is created if it does not
    exist, in the same folder where datafiles are. Works with the
    firmware version '2212'.

    The collected numbers are saved to
    'senpop_data/<file range>_senpop.npy' together with the photon
    rates and metadata describing the acquisition. Every later call for
    the same file range replots from that '.npy' instead of unpacking
    the data files again - seconds instead of minutes on a large
    dataset - which is what makes retrying a scale or a peak threshold
    cheap. Only the collected numbers are reused, so 'y_scale',
    'look_for_peaks' and 'peak_threshold' still take effect on a
    replot; pass 'rewrite=True' to unpack the data files again and
    overwrite the saved data.

    Parameters
    ----------
    path : str
        Path to the datafiles.
    daughterboard_number : str
        The LinoSPAD2 daughterboard number. Required for choosing the
        correct calibration data.
    motherboard_number : str
        The LinoSPAD2 motherboard number, including the "#".
    firmware_version : str
        LinoSPAD2 firmware version. Versions '2212b' (block) or '2212s'
        (skip) are recognized.
    timestamps : int, optional
        Number of timestamps per pixel per acquisition cycle. Default is
        "512".
    y_scale : str, optional
        Scale for the y-axis of the plot. Use "log" for logarithmic.
        The default is "linear".
    apply_hot_pixel_mask : bool, optional
        Switch for applying the mask on warm/hot pixels. The default is
        True.
    look_for_peaks : bool, optional
        Switch for finding the highest peaks. The default is True.
    peak_threshold : int, optional
        Threshold multiplier that is applied to median across the whole
        sensor for finding peaks. The default is 10.
    max_files : int | None, optional
        Analyze at most this many data files, the oldest first: e.g. 10
        unpacks the first ten '.dat' files of the folder, and 1 gives
        the quick single-file plot. The default is None - every file in
        the folder. The range of files analyzed is part of the figure
        and '.npy' names, so different limits do not overwrite each
        other.
    pickle_fig : bool, optional
        Switch for pickling the figure. Can be used when plotting takes
        a lot of time. The default is False.
    correct_pix_address : bool, optional
        Switch for correcting pixel addressing for the faulty firmware
        version for the 23 side of the daughterboard. The default is
        False.
    absolute_timestamps : bool, optional
        Indicator for data files with absolute timestamps. Default is
        False.
    rewrite : bool, optional
        Switch for unpacking the data files again and overwriting the
        saved '.npy' with the sensor population data. Needed after the
        data files change; without it, an existing '.npy' for the same
        range of files is replotted as it is. The default is False.

    Returns
    -------
    tuple[plt.Figure, plt.Figure]
        The photon rate figure and the number of timestamps figure.

    Raises
    ------
    TypeError
        Raised when 'firmware_version', 'daughterboard_number' or
        'motherboard_number' is not a string.
    ValueError
        Raised when 'max_files' is not a positive number.
    FileNotFoundError
        Raised when no '.dat' files are found in the given folder.

    Examples
    --------
    An example how the function can be used to get the sensor
    occupation from a single file while looking for peaks - the most
    quick and straightforward approach to find where the beams were
    focused and get the peak position for further use in, e.g., delta_t
    functions. Here, the data were collected using the '23'-side
    sensor half which required correction of the pixel addressing.

    First, get the absolute path to where the '.dat' files are.
    >>> path = r'C:/Path/To/Data'

    Now to the function itself.
    >>> plot_sensor_population(
    >>> path,
    >>> daughterboard_number="NL11",
    >>> motherboard_number="#21",
    >>> firmware_version="2212s",
    >>> timestamps=1000,
    >>> correct_pix_address=True,
    >>> look_for_peaks=True,
    >>> max_files=1,
    >>> )

    Switching to a logarithmic y-axis afterwards costs no unpacking -
    the numbers are read back from the saved '.npy'.
    >>> plot_sensor_population(
    >>> path,
    >>> daughterboard_number="NL11",
    >>> motherboard_number="#21",
    >>> firmware_version="2212s",
    >>> timestamps=1000,
    >>> correct_pix_address=True,
    >>> look_for_peaks=True,
    >>> max_files=1,
    >>> y_scale="log",
    >>> )
    """
    # parameter type check
    if not isinstance(firmware_version, str):
        raise TypeError(
            "'firmware_version' should be a string, '2212b' or '2212s'"
        )
    if not isinstance(daughterboard_number, str):
        raise TypeError(
            "'daughterboard_number' should be a string, 'NL11' or 'A5'"
        )
    if not isinstance(motherboard_number, str):
        raise TypeError("'motherboard_number' should be a string")
    if max_files is not None and max_files < 1:
        raise ValueError("'max_files' should be a positive number or None")

    # Resolved before the chdir: afterwards a relative 'path' would
    # resolve against the data folder itself
    data_path = os.path.abspath(path)

    os.chdir(path)

    files = glob.glob("*.dat*")
    files.sort(key=os.path.getmtime)

    if not files:
        raise FileNotFoundError(f"No '.dat' files were found in {path}")

    if max_files is not None:
        files = files[:max_files]

    # A single file requested is named after that file, anything else
    # after the range of files it covers
    single_file = max_files == 1
    if single_file:
        plot_name = files[0][:-4]
    else:
        plot_name = files[0][:-4] + "-" + files[-1][:-4]

    npy_path = _senpop_npy_path(data_path, plot_name)
    metadata = _senpop_metadata(
        files,
        path=data_path,
        daughterboard_number=daughterboard_number,
        motherboard_number=motherboard_number,
        firmware_version=firmware_version,
        timestamps=timestamps,
        apply_hot_pixel_mask=apply_hot_pixel_mask,
        correct_pix_address=correct_pix_address,
        absolute_timestamps=absolute_timestamps,
        max_files=max_files,
    )

    saved = None if rewrite else _load_senpop_data(npy_path)
    if saved is not None and _report_senpop_mismatch(
        saved["metadata"], metadata
    ):
        saved = None

    if saved is not None:
        # Replotting: the numbers come off the disk, the data files are
        # not touched at all
        print(
            "\n> > > Replotting the sensor population saved in "
            f"'{npy_path}' < < <\n"
        )
        timestamps_per_pixel = saved["timestamps_per_pixel"]
        rates = saved["rates"]
    else:
        if rewrite and os.path.isfile(npy_path):
            print(
                "\n> > > 'rewrite' is set to True, the data saved in "
                f"'{npy_path}' will be overwritten < < <\n"
            )
        print(
            "\n> > > Collecting data for sensor population plot, "
            f"working in {path} < < <\n"
        )

        # The photon rates are collected together with the number of
        # timestamps so that both are saved, and a replot needs neither
        # the data files nor the acquisition parameters
        timestamps_per_pixel, rates = collect_data_and_apply_mask(
            files,
            daughterboard_number,
            motherboard_number,
            firmware_version,
            timestamps,
            apply_hot_pixel_mask,
            absolute_timestamps,
            save_to_file=False,
            correct_pix_address=correct_pix_address,
            calculate_rates=True,
        )

        _save_senpop_data(npy_path, timestamps_per_pixel, rates, metadata)
        print(
            "\n> > > The sensor population data is saved as "
            f"'{os.path.basename(npy_path)}' in "
            f"{os.path.dirname(npy_path)}; the next call replots it "
            "without unpacking the data files again < < <\n"
        )

    print("\n> > > Plotting < < <\n")

    rate_scale, rate_unit = _rate_scale(rates)

    # Plotting rates
    fig_rates = _plot_sensor_population_figure(
        rates / rate_scale,
        f"Photon rate ({rate_unit})",
        timestamps_per_pixel,
        rates,
        rate_scale,
        rate_unit,
        y_scale=y_scale,
        look_for_peaks=look_for_peaks,
        peak_threshold=peak_threshold,
    )

    # Plotting photons
    fig_photons = _plot_sensor_population_figure(
        timestamps_per_pixel,
        "Photons (-)",
        timestamps_per_pixel,
        rates,
        rate_scale,
        rate_unit,
        y_scale=y_scale,
        look_for_peaks=look_for_peaks,
        peak_threshold=peak_threshold,
    )

    # Save the figures
    try:
        os.chdir("results/sensor_population")
    except FileNotFoundError:
        os.makedirs("results/sensor_population")
        os.chdir("results/sensor_population")

    suffix = "_single_file" if single_file else ""
    fig_rates.savefig(f"{plot_name}_rates{suffix}.png")
    fig_photons.savefig(f"{plot_name}_photons{suffix}.png")
    where_saved = os.getcwd()
    print(
        f"> > > The plots are saved as '{plot_name}_rates{suffix}.png' and "
        f"'{plot_name}_photons{suffix}.png' in {where_saved} < < <"
    )
    if pickle_fig:
        pickle.dump(fig_rates, open(f"{plot_name}_rates{suffix}.pickle", "wb"))
        pickle.dump(
            fig_photons, open(f"{plot_name}_photons{suffix}.pickle", "wb")
        )

    os.chdir("../..")

    return fig_rates, fig_photons


# def plot_sensor_population_rates(
#     path: str,
#     daughterboard_number: str,
#     motherboard_number: str,
#     firmware_version: str,
#     timestamps: int = 512,
#     y_scale: str = "linear",
#     style: str = "-o",
#     apply_hot_pixel_mask: bool = True,
#     color: str = "rebeccapurple",
#     correct_pix_address: bool = False,
#     pickle_fig: bool = False,
#     absolute_timestamps: bool = False,
#     single_file: bool = False,
# ) -> None:
#     """Plot number of timestamps in each pixel for all datafiles.

#     Plot sensor population as number of timestamps vs. pixel number.
#     Analyzes all data files in the given folder. The output figure is saved
#     in the "results" folder, which is created if it does not exist, in
#     the same folder where datafiles are. Works with the firmware version
#     '2212'.

#     Parameters
#     ----------
#     path : str
#         Path to the datafiles.
#     daughterboard_number : str
#         The LinoSPAD2 daughterboard number. Required for choosing the
#         correct calibration data.
#     motherboard_number : str
#         The LinoSPAD2 motherboard number, including the "#".
#     firmware_version : str
#         LinoSPAD2 firmware version. Versions '2212b' (block) or '2212s'
#         (skip) are recognized.
#     timestamps : int, optional
#         Number of timestamps per pixel per acquisition cycle. Default is
#         "512".
#     y_scale : str, optional
#         Scale for the y-axis of the plot. Use "log" for logarithmic.
#         The default is "linear".
#     style : str, optional
#         Style of the plot. The default is "-o".
#     apply_hot_pixel_mask : bool, optional
#         Switch for applying the mask on warm/hot pixels. The default is
#         True.
#     color : str, optional
#         Color for the plot. The default is 'rebeccapurple'.
#     correct_pix_address : bool, optional
#         Switch for correcting pixel addressing for the faulty firmware
#         version for the 23 side of the daughterboard. The default is
#         False.
#     pickle_fig : bool, optional
#         Switch for pickling the figure. Can be used when plotting takes
#         a lot of time. The default is False.
#     absolute_timestamps : bool, optional
#         Indicator for data files with absolute timestamps. Default is
#         False.
#     single_file : optional
#         Switch for using only the first file in the folder. Can be
#         utilized for a quick plot. The default is False.

#     Returns
#     -------
#     None.

#     Examples
#     -------
#     An example how the function can be used to get the sensor
#     occupation from a single file while looking for peaks - the most
#     quick and straightforward approach to find where the beams were
#     focused and get the peak position for further use in, e.g., delta_t
#     functions. Here, the data were collected using the '23'-side
#     sensor half which required correction of the pixel addressing.
#     Offset calibration for the sensor is not available therefore
#     it should be skipped.

#     First, get the absolute path to where the '.dat' files are.
#     >>> path = r'C:/Path/To/Data'

#     Now to the function itself.
#     >>> plot_sensor_popuation(
#     >>> path,
#     >>> daughterboard_number="NL11",
#     >>> motherboard_number="#21",
#     >>> firmware_version="2212s",
#     >>> timestamps = 1000,
#     >>> correct_pix_address = True,
#     >>> find_peaks = True,
#     >>> single_file = True,
#     >>> )
#     """
#     # parameter type check
#     if not isinstance(firmware_version, str):
#         raise TypeError(
#             "'firmware_version' should be a string, '2212b' or '2212s'"
#         )
#     if not isinstance(daughterboard_number, str):
#         raise TypeError(
#             "'daughterboard_number' should be a string, 'NL11' or 'A5'"
#         )
#     if not isinstance(motherboard_number, str):
#         raise TypeError("'motherboard_number' should be a string")

#     os.chdir(path)

#     files = glob.glob("*.dat*")
#     files.sort(key=os.path.getmtime)

#     if single_file:
#         files = files[0]
#         plot_name = files[:-4]
#     else:
#         plot_name = files[0][:-4] + "-" + files[-1][:-4]

#     print(
#         "\n> > > Collecting data for sensor population plot,"
#         f"Working in {path} < < <\n"
#     )

#     # If fitting the peaks, calculate the photon rates in each peak as
#     # well
#     _, rates = collect_data_and_apply_mask(
#         files,
#         daughterboard_number,
#         motherboard_number,
#         firmware_version,
#         timestamps,
#         apply_hot_pixel_mask,
#         absolute_timestamps,
#         save_to_file=False,
#         correct_pix_address=correct_pix_address,
#         calculate_rates=True,
#     )

#     # Plotting
#     print("\n> > > Plotting < < <\n")
#     plt.rcParams.update({"font.size": 30})
#     fig = plt.figure(figsize=(16, 10))
#     fig.subplots_adjust(top=0.94, right=0.93)
#     if y_scale == "log":
#         plt.yy_scale("log")
#     if np.max(rates) > 1e3:
#         plt.plot(rates / 1e3, style, color=color)
#         plt.ylabel("Photon rate (kHz)")
#     elif np.max(rates) > 1e6:
#         plt.plot(rates / 1e6, style, color=color)
#         plt.ylabel("Photon rate (MHz)")
#     else:
#         plt.plot(rates, style, color=color)
#         plt.ylabel("Photon rate (Hz)")
#     plt.xlabel("Pixel number (-)")

#     # Save the figure
#     try:
#         os.chdir("results/sensor_population")
#     except FileNotFoundError:
#         os.makedirs("results/sensor_population")
#         os.chdir("results/sensor_population")
#     # fig.tight_layout()
#     if single_file:
#         plt.savefig(f"{plot_name}_single_file_ver2.png")
#         print(
#             "> > > The plot is saved as '{plot_name}_rates_single_file.png'"
#             "in {os.getcwd()} < < <"
#         )
#         if pickle_fig:
#             pickle.dump(
#                 fig, open(f"{plot_name}_rates_single_file.pickle", "wb")
#             )
#     else:
#         plt.savefig(f"{plot_name}.png")
#         print(
#             f"> > > The plot is saved as '{plot_name}_rates.png' "
#             f"in {os.getcwd()} < < <"
#         )
#         if pickle_fig:
#             pickle.dump(fig, open(f"{plot_name}_rates.pickle", "wb"))

#     os.chdir("../..")

#     return fig


def plot_sensor_population_full_sensor(
    path,
    daughterboard_number: str,
    motherboard_number1: str,
    motherboard_number2: str,
    firmware_version: str,
    timestamps: int = 512,
    y_scale: str = "linear",
    apply_hot_pixel_mask: bool = True,
    look_for_peaks: bool = True,
    peak_threshold: int = 10,
    pickle_fig: bool = False,
    max_files: int | None = None,
    rewrite: bool = False,
) -> tuple[plt.Figure, plt.Figure]:
    """Plot the number of timestamps in each pixel for all datafiles.

    Plot sensor population as the number of timestamps vs. pixel number.
    Analyzes all data files in the given folder. The output figure is saved
    in the "results" folder, which is created if it does not exist, in
    the same folder where datafiles are. Works with the firmware version
    '2212'.

    Each sensor half is read out by its own FPGA, and the two are related
    only through each board's free-running absolute-timestamp counter, so
    full-sensor data are expected to carry them and they are unpacked by
    default - there is nothing to switch on. A half acquired without them
    is still plotted, since the number of timestamps per pixel does not
    depend on the counter, but it is warned about: nothing downstream can
    synchronize the two halves from such data.

    Like 'plot_sensor_population', the collected numbers are saved to
    'senpop_data/<file range>_senpop.npy' - here the two halves already
    concatenated into one (512,) array, with both boards' file lists in
    the metadata - and every later call for the same file range replots
    from that '.npy' instead of unpacking either half again. Pass
    'rewrite=True' to unpack both halves anew and overwrite it.

    Parameters
    ----------
    path : str
        Path to the datafiles.
    daughterboard_number : str
        The LinoSPAD2 daughterboard number. Required for choosing the
        correct calibration data.
    motherboard_number1 : str
        The LinoSPAD2 motherboard number for the first board.
    motherboard_number2 : str
        The LinoSPAD2 motherboard number for the second board.
    firmware_version : str
        LinoSPAD2 firmware version. Versions '2212b' (block) or '2212s'
        (skip) are recognized.
    timestamps : int, optional
        Number of timestamps per pixel per acquisition cycle. Default is
        "512".
    y_scale : str, optional
        Scale for the y-axis of the plot. Use "log" for logarithmic.
        The default is "linear".
    apply_hot_pixel_mask : bool, optional
        Switch for applying the mask on warm/hot pixels. The default is
        True.
    look_for_peaks : bool, optional
        Switch for finding the highest peaks. The default is True.
    peak_threshold : int, optional
        Threshold multiplier for setting the threshold for finding peaks.
        The default is 10.
    pickle_fig : bool, optional
        Switch for pickling the figure. Can be used when plotting takes
        a lot of time. The default is False.
    max_files : int | None, optional
        Analyze at most this many data files per sensor half, the
        oldest first: e.g. 10 unpacks the first ten '.dat' files of
        each folder, and 1 gives the quick single-file plot. The
        default is None - every file in both folders.
    rewrite : bool, optional
        Switch for unpacking both halves again and overwriting the saved
        '.npy' with the sensor population data. Needed after the data
        files change; without it, an existing '.npy' for the same range
        of files is replotted as it is. The default is False.

    Returns
    -------
    tuple[plt.Figure, plt.Figure]
        fig_rates, fig_photons

    Notes
    -----
    As the pixel addressing is incorrect for one of the sensor halves
    (depends on the daughterboard-motherboards combinatios; in NL11, for
    motherboard #21 pixel addressing should be applied), it is important
    to apply pixel addressing to the correct board/sensor half. For this
    function, the order in which the motherboards are input is key, as
    pixel addressing is corrected for the second board.

    TLDR: motherboard_number2 should be for the one where correction of
    the pixel addressing is required.

    Raises
    ------
    TypeError
        Raised when 'firmware_version', 'daughterboard_number' or either
        motherboard number is not a string.
    ValueError
        Raised when 'max_files' is not a positive number.
    FileNotFoundError
        Raised when either sensor half's folder holds no '.dat' files.

    """
    # parameter type check
    if not isinstance(firmware_version, str):
        raise TypeError(
            "'firmware_version' should be a string, '2212b' or '2212s'"
        )
    if not isinstance(daughterboard_number, str):
        raise TypeError(
            "'daughterboard_number' should be a string, 'NL11' or 'A5'"
        )
    if not isinstance(motherboard_number1, str):
        raise TypeError("'motherboard_number1' should be a string")
    if not isinstance(motherboard_number2, str):
        raise TypeError("'motherboard_number2' should be a string")
    if max_files is not None and max_files < 1:
        raise ValueError("'max_files' should be a positive number or None")

    # Resolved before the chdirs: afterwards a relative 'path' would
    # resolve against a data folder itself
    data_path = os.path.abspath(path)

    # Get the two folders with data from both FPGAs/sensor halves
    os.chdir(path)
    path1 = os.path.abspath(glob.glob(f"*{motherboard_number1}*")[0])
    path2 = os.path.abspath(glob.glob(f"*{motherboard_number2}*")[0])

    # Both file lists are collected first: they name the '.npy' and the
    # figures, which has to be known before deciding whether anything
    # needs unpacking at all
    os.chdir(path1)
    files1 = glob.glob("*.dat*")
    files1.sort(key=os.path.getmtime)
    if not files1:
        raise FileNotFoundError(f"No '.dat' files were found in {path1}")
    if max_files is not None:
        files1 = files1[:max_files]
    plot_name1 = files1[0][:-4] + "-"
    # File sizes only, so this costs nothing and can be recorded in the
    # metadata before deciding whether anything needs unpacking
    have1 = [
        f_up.has_absolute_timestamps(file, timestamps) for file in files1
    ]

    os.chdir(path2)
    files2 = glob.glob("*.dat*")
    files2.sort(key=os.path.getmtime)
    if not files2:
        raise FileNotFoundError(f"No '.dat' files were found in {path2}")
    if max_files is not None:
        files2 = files2[:max_files]
    plot_name2 = files2[-1][:-4]
    have2 = [
        f_up.has_absolute_timestamps(file, timestamps) for file in files2
    ]

    plot_name = plot_name1 + plot_name2

    npy_path = _senpop_npy_path(data_path, plot_name)
    metadata = _senpop_metadata(
        files1 + files2,
        path=data_path,
        daughterboard_number=daughterboard_number,
        motherboard_number=f"{motherboard_number1}+{motherboard_number2}",
        motherboard_number1=motherboard_number1,
        motherboard_number2=motherboard_number2,
        firmware_version=firmware_version,
        timestamps=timestamps,
        apply_hot_pixel_mask=apply_hot_pixel_mask,
        correct_pix_address=True,
        absolute_timestamps=all(have1) and all(have2),
        max_files=max_files,
        full_sensor=True,
    )

    saved = None if rewrite else _load_senpop_data(npy_path)
    if saved is not None and _report_senpop_mismatch(
        saved["metadata"], metadata
    ):
        saved = None

    if saved is not None:
        # Replotting: the numbers come off the disk, neither half's data
        # files are touched
        print(
            "\n> > > Replotting the sensor population saved in "
            f"'{npy_path}' < < <\n"
        )
        valid_per_pixel = saved["timestamps_per_pixel"]
        rates = saved["rates"]
    else:
        if rewrite and os.path.isfile(npy_path):
            print(
                "\n> > > 'rewrite' is set to True, the data saved in "
                f"'{npy_path}' will be overwritten < < <\n"
            )

        # First motherboard / half of the sensor
        os.chdir(path1)

        print(
            "\n> > > Collecting data for sensor population plot,"
            f"Working in {path1} < < <\n"
        )

        # Data with no absolute timestamps at all still plots, through the
        # plain unpacker; a mixed set keeps the absolute one, so the odd
        # file out fails loudly instead of being mis-parsed
        without1 = f_up.warn_if_no_absolute_timestamps(files1, timestamps)

        valid_per_pixel1, rates1 = collect_data_and_apply_mask(
            files1,
            daughterboard_number,
            motherboard_number1,
            firmware_version,
            timestamps,
            apply_hot_pixel_mask,
            len(without1) < len(files1),
            calculate_rates=True,
        )

        # Second motherboard / half of the sensor
        os.chdir(path2)

        print(
            "\n> > > Collecting data for sensor population plot,"
            f"Working in {path2} < < <\n"
        )

        without2 = f_up.warn_if_no_absolute_timestamps(files2, timestamps)

        valid_per_pixel2, rates2 = collect_data_and_apply_mask(
            files2,
            daughterboard_number,
            motherboard_number2,
            firmware_version,
            timestamps,
            apply_hot_pixel_mask,
            len(without2) < len(files2),
            calculate_rates=True,
            correct_pix_address=True,
        )

        # Concatenate the two halves into the full sensor
        valid_per_pixel = np.concatenate([valid_per_pixel1, valid_per_pixel2])
        rates = np.concatenate([rates1, rates2])

        _save_senpop_data(npy_path, valid_per_pixel, rates, metadata)
        print(
            "\n> > > The sensor population data is saved as "
            f"'{os.path.basename(npy_path)}' in "
            f"{os.path.dirname(npy_path)}; the next call replots it "
            "without unpacking the data files again < < <\n"
        )

    print("\n> > > Plotting < < <\n")

    rate_scale, rate_unit = _rate_scale(rates)

    # Plotting rates
    fig_rates = _plot_sensor_population_figure(
        rates / rate_scale,
        f"Photon rate ({rate_unit})",
        valid_per_pixel,
        rates,
        rate_scale,
        rate_unit,
        y_scale=y_scale,
        look_for_peaks=look_for_peaks,
        peak_threshold=peak_threshold,
    )

    # Plotting photons
    fig_photons = _plot_sensor_population_figure(
        valid_per_pixel,
        "Photons (-)",
        valid_per_pixel,
        rates,
        rate_scale,
        rate_unit,
        y_scale=y_scale,
        look_for_peaks=look_for_peaks,
        peak_threshold=peak_threshold,
    )

    # Save the figures
    os.chdir(data_path)
    try:
        os.chdir("results/sensor_population")
    except FileNotFoundError:
        os.makedirs("results/sensor_population")
        os.chdir("results/sensor_population")

    suffix = "_single_file" if max_files == 1 else ""
    fig_rates.savefig(f"{plot_name}_rates{suffix}.png")
    fig_photons.savefig(f"{plot_name}_photons{suffix}.png")
    where_saved = os.getcwd()
    print(
        f"> > > The plots are saved as '{plot_name}_rates{suffix}.png' and "
        f"'{plot_name}_photons{suffix}.png' in {where_saved} < < <"
    )
    if pickle_fig:
        pickle.dump(fig_rates, open(f"{plot_name}_rates{suffix}.pickle", "wb"))
        pickle.dump(
            fig_photons, open(f"{plot_name}_photons{suffix}.pickle", "wb")
        )

    os.chdir("../..")

    return fig_rates, fig_photons


def unpickle_plot(plot_pickle_file: str) -> dict:
    """Unpickle a saved figure and return plot data.

    Load a pickled figure with the sensor population plot, extract and
    return the plot data.

    .. warning::
        Loading a pickle runs whatever code it holds. Open only the
        '.pkl' files this package wrote for you, never one received
        from someone else.

    Parameters
    ----------
    plot_pickle_file : str
        The absolute path to the pickle file with the sensor population
        plot.

    Returns
    -------
    tuple
        A tuple containing:
        - fig (matplotlib.figure.Figure): The unpickled figure object.
        - plot_data (dict): A dictionary with keys "Histogram" and
        "Fit_{i}" (for i >= 1), where each value is a tuple of x and y
        data for the corresponding line plot.

    Raises
    ------
    FileNotFoundError
        If the specified pickle file does not exist, a FileNotFoundError
        is raised and an error message is printed.
    """
    try:
        with open(plot_pickle_file, "rb") as f:
            fig = pickle.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Pickled plot '{plot_pickle_file}' was not found"
        ) from exc

    # Pack the data into a dictionary, first is the histogram, others
    # are the fits
    plot_data = {}

    # Extract the data; go over lines, stack them into dictionary
    ax = fig.axes[0]
    for i, line in enumerate(ax.lines):
        x, y = line.get_data()
        if i == 0:
            plot_data["Plot"] = (x, y)
        else:
            plot_data[f"Fit_{i}"] = (x, y)

    # Extract the legend
    legend = ax.get_legend()

    if legend is not None:
        legend_labels = [text.get_text() for text in legend.get_texts()]

        legend_labels = "\n".join(legend_labels)

        return fig, plot_data, legend_labels
    else:
        return fig, plot_data
