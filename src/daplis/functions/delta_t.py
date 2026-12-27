"""Module for calculating and plotting the timestamp differences.

This script utilizes an unpacking module used specifically for the
LinoSPAD2 binary data output.

This file can also be imported as a module and contains the following
functions:

    * _flatten - flatten the input list into a single list of numbers.
    The input list could contain any number of lists of numbers.

    * _wide_feather_table - pack the ragged per-pixel-pair differences
    of one data file into the padded table that is saved.

    * _combine_intermediate_feather_files - combine '.feather' files
    into one. Used for combining the intermediate steps of saving
    the timestamp differences into a single file.

    * calculate_and_save_timestamp_differences - unpacks the binary
    data, calculates timestamp differences, and saves into a '.feather'
    file.

    * calculate_and_save_timestamp_differences_1v1 - unpacks the
    binary data, calculates timestamp differences, and saves into a
    '.feather' file. Uses a faster algorithm than the standard version.
    Calculated only for the diagonal pixels, i.e., 1-1, 2-2, etc., and
    not for all pairs.

    * calculate_and_save_timestamp_differences_full_sensor - unpacks the
    binary data, calculates timestamp differences and saves into a
    '.feather' file. Works with firmware versions '2208', '2212s' and
    '2212b'. Analyzes data from both sensor halves/both FPGAs. Useful
    for data where the signal is at 0 across the whole sensor from the
    start of data collecting.

    * calculate_and_save_timestamp_differences_full_sensor_alt_clean -
    unpacks the binary data, finds the constant board-to-board offset
    automatically from the absolute timestamps, calculates timestamp
    differences around the coincidence peak and saves them into a
    '.feather' file. Works with firmware versions '2212s' and '2212b'.
    Analyzes data from both sensor halves/both FPGAs that share a common
    external clock but no common trigger.

    * collect_and_plot_timestamp_differences - collect timestamps from a
    '.feather' file and plot them in a grid.

    * collect_and_plot_timestamp_differences_full_sensor - collect
    timestamps from a '.feather' file and plot histograms of them
    in a grid. This function should be used for the full sensor
    setup.

    * unpickle_plot - unpickle the '.pkl' file with a delta_t histogram.
    Can be used to presaved '.pkl' files for fine control over the plot.
"""

from __future__ import annotations

import glob
import json
import os
import pickle
import re
from math import ceil, erfc

import numpy as np
import pandas as pd
import pyarrow as pa
from matplotlib import pyplot as plt
from pyarrow import feather as ft
from tqdm import tqdm

from daplis.functions import calc_diff as cd
from daplis.functions import calibrate as cb
from daplis.functions import unpack as f_up
from daplis.functions import utils


def _flatten(input_list: list):
    """Flatten the input list.

    Flatten the input list, which can be a list of numbers, lists,
    or a combination of the two above, and return a list of
    numbers only, unpacking the lists inside.

    Parameters
    ----------
    input_list : List
        Input list that can contain numbers, lists of numbers, or a
        combination of both.

    Returns
    -------
    list
        Flattened list of numbers only.
    """
    flattened = []
    for item in input_list:
        if isinstance(item, list):
            flattened.extend(item)
        else:
            flattened.append(item)
    return flattened


def _wide_feather_table(columns: dict) -> pa.Table:
    """Pack the differences of one data file into a padded table.

    The saved tables hold one column per pixel pair, and the pairs hold
    different numbers of differences, so the shorter columns are padded
    with nulls up to the longest one.

    'pandas.DataFrame.from_dict(..., orient="index").T' builds the same
    table, but it builds it the wrong way round and transposes: a frame
    of one row per sample and one column per pair is made by turning a
    frame of one row per pair inside out, which for a run asking for
    every pair of two sensor halves is tens of thousands of columns and
    a quarter of a minute per data file. Padding the columns here is a
    numpy fill each and about a second.

    Parameters
    ----------
    columns : dict
        Differences of one data file, keyed by 'left,right' pixel pair.

    Returns
    -------
    pyarrow.Table
        One float64 column per pair, all of the length of the longest,
        the padding marked as null - the same table 'pandas' produced,
        so that everything reading the '.feather' files is unaffected.
    """
    length = max((values.size for values in columns.values()), default=0)
    padded = []
    for values in columns.values():
        column = np.empty(length, dtype=np.float64)
        column[: values.size] = values
        column[values.size :] = np.nan
        # 'from_pandas' is what makes the padding null rather than a
        # NaN of its own, as it was when 'pandas' wrote these files
        padded.append(pa.array(column, from_pandas=True))
    return pa.table(padded, names=list(columns))


def _numbered_feather_files(folder: str, name: str) -> list[str]:
    """Return the numbered intermediate '.feather' files of one run.

    Only '<name>_<digits>.feather' counts: a file such as
    '<name>_old.feather' that the user keeps next to them is never
    touched. With an empty 'name', every '*_<digits>.feather' counts.

    Parameters
    ----------
    folder : str
        Folder the intermediate files are in.
    name : str
        Name of the combined file, without the extension.

    Returns
    -------
    list of str
        Paths of the numbered files, in the order of their numbers.
    """
    if not os.path.isdir(folder):
        return []
    pattern = re.compile(
        (re.escape(name) if name else ".*") + r"_(\d+)\.feather"
    )
    numbered = []
    for entry in os.listdir(folder):
        match = pattern.fullmatch(entry)
        if match:
            numbered.append((int(match.group(1)), os.path.join(folder, entry)))
    return [file for _, file in sorted(numbered)]


def _remove_numbered_feather_files(folder: str, name: str) -> None:
    """Remove the intermediate files an aborted run of 'name' left.

    A finished run combines its numbered '.feather' files and removes
    them, so any still there belong to an aborted run of the same data.
    Combining them again with a new run would count that data twice.

    Parameters
    ----------
    folder : str
        Folder the intermediate files are in.
    name : str
        Name of the combined file, without the extension.
    """
    leftovers = _numbered_feather_files(folder, name)
    if leftovers:
        print(
            f"\nRemoving {len(leftovers)} unfinished intermediate "
            "'.feather' file(s) from an earlier, aborted run."
        )
        for leftover in leftovers:
            os.remove(leftover)


def _combine_intermediate_feather_files(
    path: str,
    skip_data: bool = False,
    out_file_name: str = None,
    folder: str = "delta_ts_data",
):
    """Combine intermediate '.feather' files into one.

    Find all numbered '.feather' files for the data files found in the
    path and combine them all into one. The files are streamed into the
    combined one, so that only one of them has to fit in memory.

    Parameters
    ----------
    path : str
        Path to the folder with the '.dat' data files.
    skip_data : bool
        Switch for skipping the data and working directly in the
        'delta_ts_data' folder. Can be used when the raw '.dat' files
        are not available or the data set is incomplete. The default is
        False.
    out_file_name : str, optional
        Name of the resulting combined '.feather' file, without the
        extension; is also used as the pattern for finding the numbered
        files. Should be given when the '.dat' files are not in the path
        itself, e.g., when data from two motherboards are in separate
        folders. The default is None, in which case the name is
        reconstructed from the '.dat' files found in the path.
    folder : str, optional
        Sub-folder of 'path' the numbered files are in, and the combined
        file is written to. The default is 'delta_ts_data'.

    Raises
    ------
    FileNotFoundError
        Raised when the folder "delta_ts_data", where timestamp
        differences are saved, cannot be found in the path.
    """
    path = os.path.abspath(path)

    if out_file_name is not None:
        feather_file_name = out_file_name
        combined_feather_file_name = out_file_name
    elif not skip_data and utils.data_files(path):
        feather_file_name = utils.output_name(path)
        combined_feather_file_name = feather_file_name
    else:
        feather_file_name = ""
        combined_feather_file_name = "combined"

    delta_ts_folder = os.path.join(path, folder)
    if not os.path.isdir(delta_ts_folder):
        raise FileNotFoundError(
            "Folder with saved timestamp differences was not found"
        )

    feather_files = _numbered_feather_files(delta_ts_folder, feather_file_name)

    if not feather_files:
        return

    # Union of the columns of all the numbered files, in the order of
    # their first appearance. Collected in a dict rather than a list
    # because testing a list for membership is a scan of the whole of
    # it, and a run asking for every pair of two sensor halves has tens
    # of thousands of columns in each of hundreds of numbered files.
    columns = {}
    for ft_file in feather_files:
        for column in pa.ipc.open_file(ft_file).schema.names:
            columns[column] = None
    columns = list(columns)
    schema = pa.schema([(column, pa.float64()) for column in columns])

    try:
        write_options = pa.ipc.IpcWriteOptions(compression="lz4")
    except (ValueError, pa.ArrowNotImplementedError):
        write_options = None

    # Stream the numbered files into the combined one: only one of them
    # is held in memory at a time, so the combined data can be much
    # larger than the available memory
    combined_file = os.path.join(
        delta_ts_folder, f"{combined_feather_file_name}.feather"
    )
    with pa.OSFile(combined_file, "wb") as sink:
        with pa.ipc.new_file(sink, schema, options=write_options) as writer:
            for ft_file in feather_files:
                data = ft.read_table(ft_file)
                # The numbered files of one run hold the same pixel
                # pairs in the same order, so as a rule there is
                # nothing to rebuild. Only a file that differs is put
                # into the common schema, and then by position: a table
                # looks a column up by scanning its names, so looking
                # every column up is quadratic in their number, which
                # for tens of thousands of pairs is minutes per file.
                if not data.schema.equals(schema):
                    present = {
                        name: number
                        for number, name in enumerate(data.schema.names)
                    }
                    data = pa.table(
                        [
                            (
                                data.column(present[column]).cast(
                                    pa.float64()
                                )
                                if column in present
                                else pa.nulls(data.num_rows, pa.float64())
                            )
                            for column in columns
                        ],
                        schema=schema,
                    )
                writer.write_table(data)
                del data

    for ft_file in feather_files:
        os.remove(ft_file)


def _pixel_coordinates(firmware_version: str) -> np.ndarray:
    """Return the TDC-by-position table of pixel numbers of a firmware.

    Rows are the TDCs and columns the pixels connected to each of them.
    """
    if firmware_version == "2212s":
        return np.arange(256).reshape(4, 64).T
    if firmware_version == "2212b":
        return np.arange(256).reshape(64, 4)
    raise ValueError(
        f"Firmware version {firmware_version!r} is not recognized; "
        "use '2212s' or '2212b'."
    )


def _single_board_calibration(
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    include_offset: bool,
):
    """Load a board's TDC calibration and, if asked, its pixel offsets.

    Returns
    -------
    tuple
        The calibration matrix and the offset array, or None in place of
        the offsets when 'include_offset' is False.
    """
    path_calibration_data = os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "..",
        "params",
        "calibration_data",
    )
    try:
        loaded = cb.load_calibration_data(
            path_calibration_data,
            daughterboard_number,
            motherboard_number,
            firmware_version,
            include_offset,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "No .csv file with the calibration data was found. "
            "Check the path or run the calibration."
        ) from exc
    if include_offset:
        return loaded
    return loaded, None


def _select_pixel_timestamps(
    data_pixels: np.ndarray,
    data_timestamps: np.ndarray,
    pixels_to_collect: list,
    pixel_coordinates: np.ndarray,
    timestamps: int,
    cycle_step: float,
    calibration=None,
) -> dict:
    """Cut out the timestamps of the given pixels, in ps on one timeline.

    Every cycle is moved by 'cycle_step' past the previous one, so that
    the cycles of a file follow each other in time. The step should be
    longer than a cycle by at least the coincidence window, so that a
    photon at the end of one cycle is never paired with one at the start
    of the next: the cycles were not recorded back to back.

    Parameters
    ----------
    data_pixels, data_timestamps : numpy.ndarray
        The unpacked data of one file.
    pixels_to_collect : list
        Pixel numbers to cut out.
    pixel_coordinates : numpy.ndarray
        TDC-by-position table of pixel numbers (see _pixel_coordinates).
    timestamps : int
        Timestamps per TDC per cycle.
    cycle_step : float
        Distance between the starts of two cycles, in ps.
    calibration : tuple, optional
        Calibration matrix and offset array (or None) from
        _single_board_calibration; without it the TDC codes are turned
        into ps with the average bin width.

    Returns
    -------
    dict
        Timestamps of each pixel, keyed by the pixel number as a string.
    """
    number_of_cycles = len(data_timestamps.flatten()) // 64 // timestamps
    offsets = np.repeat(
        np.arange(number_of_cycles, dtype=np.int64) * int(cycle_step),
        timestamps,
    )

    selected = {}
    for pix in pixels_to_collect:
        tdc, pix_c = np.argwhere(pixel_coordinates == pix)[0]
        pix_mask = (data_pixels[tdc] == pix_c) & (data_timestamps[tdc] >= 0)
        data_cut = data_timestamps[tdc][pix_mask]

        if calibration is None:
            data_cut = data_cut * 2500 / 140
        else:
            calibration_matrix, offset_array = calibration
            data_cut = (data_cut - data_cut % 140) * 2500 / 140 + (
                calibration_matrix[pix, (data_cut % 140)]
            )
            if offset_array is not None:
                data_cut = data_cut + offset_array[pix]

        selected[f"{pix}"] = data_cut + offsets[pix_mask]
    return selected


def calculate_and_save_timestamp_differences(
    path: str,
    pixels: list[int] | list[list[int]],
    rewrite: bool,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 512,
    delta_window: float = 50e3,
    cycle_length: float = None,
    apply_mask: bool = True,
    include_offset: bool = False,
    apply_calibration: bool = True,
    absolute_timestamps: bool = False,
    correct_pix_address: bool = False,
):
    """Calculate and save timestamp differences into a '.feather' file.

    Unpacks data, computes timestamp differences for the requested pixels,
    and saves them into a '.feather' table. Compatible with firmware
    versions 2212 and uses a faster algorithm.

    Parameters
    ----------
    path : str
        Path to the folder containing '.dat' data files.
    pixels : List[int] | List[List[int]]
        List of pixel numbers for which timestamp differences should
        be computed, or a list of two lists for peak-vs-peak calculations.
    rewrite : bool
        Switch for rewriting the '.feather' file if it already exists.
        Used as a safeguard to avoid unwanted overwriting.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the '#'.
    firmware_version : str
        LinoSPAD2 firmware version. Versions '2212s' (skip) and '2212b'
        (block) are recognized.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel.
        The default is 512.
    delta_window : float, optional
        Width of the window in which timestamp differences are counted.
        The default is 50e3 (50 ns).
    cycle_length : float, optional
        Length of one acquisition cycle. The default is None.
    apply_mask : bool, optional
        Apply mask for hot pixels. The default is True.
    include_offset : bool, optional
        Apply offset calibration. The default is False.
    apply_calibration : bool, optional
        Apply TDC and offset calibration. If True while
        ``include_offset`` is False, only TDC calibration is applied.
        The default is True.
    absolute_timestamps : bool, optional
        Indicates whether the data contains absolute timestamps.
        The default is False.
    correct_pix_address : bool, optional
        Correct pixel addresses for the sensor half on side 23 of the
        daughterboard. The default is False.

    Raises
    ------
    TypeError
        If ``pixels`` is not a list.
    TypeError
        If ``firmware_version`` is not a string.
    TypeError
        If ``rewrite`` is not a boolean.
    TypeError
        If ``daughterboard_number`` is not a string.
    """
    # Parameter type check
    if isinstance(pixels, list) is False:
        raise TypeError(
            "'pixels' should be a list of integers or a list of two lists"
        )
    if isinstance(firmware_version, str) is False:
        raise TypeError(
            "'firmware_version' should be string, '2212s', '2212b' or '2208'"
        )
    if isinstance(rewrite, bool) is False:
        raise TypeError("'rewrite' should be boolean")
    if isinstance(daughterboard_number, str) is False:
        raise TypeError("'daughterboard_number' should be string")

    path = os.path.abspath(path)

    # Handle the input list
    pixels = utils.pixel_list_transform(pixels)
    files_all = utils.data_files(path)
    out_file_name = utils.output_name(path)

    # Check if the feather file exists and if it should be rewrited
    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )

    utils.file_rewrite_handling(feather_file, rewrite)

    # Numbered '.feather' files left by an aborted run of the same data
    # would be combined with this run's and count that data twice
    delta_ts_path = os.path.join(path, "delta_ts_data")
    _remove_numbered_feather_files(delta_ts_path, out_file_name)

    # Collect the data for the required pixels
    print(
        "\n> > > Collecting data for delta t plot for the requested "
        "pixels and saving it to .feather in a cycle < < <\n"
    )
    # Define matrix of pixel coordinates, where rows are numbers of TDCs
    # and columns are the pixels that connected to these TDCs

    pixel_coordinates = _pixel_coordinates(firmware_version)

    # Correct pixel addressing for motherboard on side '23'
    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    # Mask the hot/warm pixels
    if apply_mask is True:
        mask = utils.apply_mask(daughterboard_number, motherboard_number)
        if isinstance(pixels[0], int) and isinstance(pixels[1], int):
            pixels = [pix for pix in pixels if pix not in mask]
        else:
            pixels[0] = [pix for pix in pixels[0] if pix not in mask]
            pixels[1] = [pix for pix in pixels[1] if pix not in mask]

    calibration = None
    if apply_calibration:
        calibration = _single_board_calibration(
            daughterboard_number,
            motherboard_number,
            firmware_version,
            include_offset,
        )
    # A pixel can appear in many pairs (e.g. 255 against all the rest);
    # its timestamps are cut out once
    pixels_to_collect = sorted({x for sublist in pixels for x in sublist})

    for file_index, file in enumerate(
        tqdm(files_all, desc="Collecting data")
    ):
        if not absolute_timestamps:
            data_pixels, data_timestamps = f_up.unpack_binary_data(
                file,
                daughterboard_number,
                motherboard_number,
                firmware_version,
                timestamps,
            )
        else:
            data_pixels, data_timestamps, _ = (
                f_up.unpack_binary_data_with_absolute_timestamps(
                    file,
                    daughterboard_number,
                    motherboard_number,
                    firmware_version,
                    timestamps,
                )
            )

        # If cycle_length is not given, take it from the first file
        # that holds any photon
        if cycle_length is None:
            valid = data_timestamps[data_timestamps >= 0]
            if valid.size == 0:
                print(f"\nNo photons in {os.path.basename(file)}, skipped")
                continue
            cycle_length = int(np.max(valid) * 2500 / 140)

        data_selected_pixels = _select_pixel_timestamps(
            data_pixels,
            data_timestamps,
            pixels_to_collect,
            pixel_coordinates,
            timestamps,
            cycle_length + 2 * delta_window,
            calibration,
        )

        delta_ts = cd.calculate_differences(
            data_selected_pixels, pixels, delta_window, cycle_length
        )

        # Save this data file's differences into their own numbered
        # '.feather' file, so that data are not lost in the case of
        # failure close to the end; they are combined at the end. Each
        # file is written once: appending by re-reading and rewriting a
        # growing file cost twenty times as much.
        os.makedirs(delta_ts_path, exist_ok=True)
        ft.write_feather(
            _wide_feather_table(delta_ts),
            os.path.join(
                delta_ts_path, f"{out_file_name}_{file_index}.feather"
            ),
        )

    # Combine the numbered feather files into a single one
    _combine_intermediate_feather_files(path, out_file_name=out_file_name)

    # Check, if the file was created
    if (
        os.path.isfile(path + f"/delta_ts_data/{out_file_name}.feather")
        is True
    ):
        print(
            "\n> > > Timestamp differences are saved as"
            f"{out_file_name}.feather in "
            f"{os.path.join(path, 'delta_ts_data')} < < <"
        )

    else:
        print("File wasn't generated. Check input parameters.")


def calculate_and_save_timestamp_differences_1v1(
    path: str,
    pixels: list[int] | list[list[int]],
    rewrite: bool,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 512,
    delta_window: float = 50e3,
    cycle_length: float = None,
    apply_mask: bool = True,
    include_offset: bool = False,
    apply_calibration: bool = True,
    absolute_timestamps: bool = False,
    correct_pix_address: bool = False,
):
    """Calculate and save timestamp differences into '.feather' file.

    Unpacks data into a dictionary, calculates timestamp differences for
    the requested pixels, and saves them into a '.feather' table. Works with
    firmware version 2212. Uses a faster algorithm. Calculated only for
    the diagonal pixels, i.e., 1-1, 2-2, etc., and not for all pairs.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files.
    pixels : List[int] | List[List[int]]
        List of pixel numbers for which the timestamp differences should
        be calculated and saved or list of two lists with pixel numbers
        for peak vs. peak calculations.
    rewrite : bool
        switch for rewriting the plot if it already exists. used as a
        safeguard to avoid unwanted overwriting of the previous results.
        Switch for rewriting the '.feather' file if it already exists.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the '#'.
    firmware_version: str
        LinoSPAD2 firmware version. Versions "2212s" (skip) and "2212b"
        (block) are recognized.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel. The default
        is 512.
    delta_window : float, optional
        Size of a window to which timestamp differences are compared.
        Differences in that window are saved. The default is 50e3 (50 ns).
    cycle_length: float, optional
        Length of the acquisition cycle. The default is None.
    apply_mask : bool, optional
        Switch for applying the mask for hot pixels. The default is True.
    include_offset : bool, optional
        Switch for applying offset calibration. The default is True.
    apply_calibration : bool, optional
        Switch for applying TDC and offset calibration. If set to 'True'
        while apply_offset_calibration is set to 'False', only the TDC
        calibration is applied. The default is True.
    absolute_timestamps: bool, optional
        Indicator for data with absolute timestamps. The default is
        False.
    correct_pix_address : bool, optional
        Correct pixel address for the sensor half on side 23 of the
        daughterboard. The default is False.

    Raises
    ------
    TypeError
        Raised if "pixels" is not a list.
    TypeError
        Raised if "firmware_version" is not a string.
    TypeError
        Raised if "rewrite" is not a boolean.
    TypeError
        Raised if "daughterboard_number" is not a string.
    """
    # Parameter type check
    if isinstance(pixels, list) is False:
        raise TypeError(
            "'pixels' should be a list of integers or a list of two lists"
        )
    if isinstance(firmware_version, str) is False:
        raise TypeError(
            "'firmware_version' should be string, '2212s', '2212b' or '2208'"
        )
    if isinstance(rewrite, bool) is False:
        raise TypeError("'rewrite' should be boolean")
    if isinstance(daughterboard_number, str) is False:
        raise TypeError("'daughterboard_number' should be string")

    path = os.path.abspath(path)

    # Handle the input list
    # A flat list of pixel numbers means "all combinations" and cannot
    # be split into explicit 1-to-1 pairs
    if all(
        isinstance(pixel, (int, np.integer)) and not isinstance(pixel, bool)
        for pixel in pixels
    ):
        raise TypeError(
            "1v1 requires two lists of equal length, "
            "e.g. [[q0, q1], [w0, w1]]"
        )

    # Pair i is (pixels[0][i], pixels[1][i]), so both groups keep the
    # order and the repeats they were given in
    pixels = utils.pixel_list_transform(pixels, preserve_pairs=True)

    if len(pixels[0]) != len(pixels[1]):
        raise ValueError(
            "pixels_left and pixels_right must have the same length for 1v1."
        )

    files_all = utils.data_files(path)
    out_file_name = utils.output_name(path)

    # Check if the feather file exists and if it should be rewrited
    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )

    utils.file_rewrite_handling(feather_file, rewrite)

    # Numbered '.feather' files left by an aborted run of the same data
    # would be combined with this run's and count that data twice
    delta_ts_path = os.path.join(path, "delta_ts_data")
    _remove_numbered_feather_files(delta_ts_path, out_file_name)

    # Collect the data for the required pixels
    print(
        "\n> > > Collecting data for delta t plot for the requested "
        "pixels and saving it to .feather in a cycle < < <\n"
    )
    # Define matrix of pixel coordinates, where rows are numbers of TDCs
    # and columns are the pixels that connected to these TDCs
    pixel_coordinates = _pixel_coordinates(firmware_version)

    # Correct pixel addressing for motherboard on side '23'
    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    # Mask the hot/warm pixels: a pair with a masked pixel is left out
    if apply_mask is True:
        mask = set(
            utils.apply_mask(daughterboard_number, motherboard_number).tolist()
        )
        kept = [
            (q, w)
            for q, w in zip(pixels[0], pixels[1])
            if q not in mask and w not in mask
        ]
        if len(kept) < len(pixels[0]):
            print(
                f"\n{len(pixels[0]) - len(kept)} pair(s) with a masked "
                "pixel left out."
            )
        if not kept:
            raise ValueError(
                "Every requested pair holds a masked pixel; set "
                "'apply_mask=False' to use them anyway."
            )
        pixels = [[q for q, _ in kept], [w for _, w in kept]]

    calibration = None
    if apply_calibration:
        calibration = _single_board_calibration(
            daughterboard_number,
            motherboard_number,
            firmware_version,
            include_offset,
        )
    # A pixel can appear in many pairs (e.g. 255 against all the rest);
    # its timestamps are cut out once
    pixels_to_collect = sorted({x for sublist in pixels for x in sublist})

    for file_index, file in enumerate(
        tqdm(files_all, desc="Collecting data")
    ):
        if not absolute_timestamps:
            data_pixels, data_timestamps = f_up.unpack_binary_data(
                file,
                daughterboard_number,
                motherboard_number,
                firmware_version,
                timestamps,
            )
        else:
            data_pixels, data_timestamps, _ = (
                f_up.unpack_binary_data_with_absolute_timestamps(
                    file,
                    daughterboard_number,
                    motherboard_number,
                    firmware_version,
                    timestamps,
                )
            )

        # If cycle_length is not given, take it from the first file
        # that holds any photon
        if cycle_length is None:
            valid = data_timestamps[data_timestamps >= 0]
            if valid.size == 0:
                print(f"\nNo photons in {os.path.basename(file)}, skipped")
                continue
            cycle_length = int(np.max(valid) * 2500 / 140)

        data_selected_pixels = _select_pixel_timestamps(
            data_pixels,
            data_timestamps,
            pixels_to_collect,
            pixel_coordinates,
            timestamps,
            cycle_length + 2 * delta_window,
            calibration,
        )

        delta_ts = cd.calculate_differences_1v1(
            data_selected_pixels, pixels, delta_window, cycle_length
        )

        # Save this data file's differences into their own numbered
        # '.feather' file, so that data are not lost in the case of
        # failure close to the end; they are combined at the end. Each
        # file is written once: appending by re-reading and rewriting a
        # growing file cost twenty times as much.
        os.makedirs(delta_ts_path, exist_ok=True)
        ft.write_feather(
            _wide_feather_table(delta_ts),
            os.path.join(
                delta_ts_path, f"{out_file_name}_{file_index}.feather"
            ),
        )

    # Combine the numbered feather files into a single one
    _combine_intermediate_feather_files(path, out_file_name=out_file_name)

    # Check, if the file was created

    if (
        os.path.isfile(path + f"/delta_ts_data/{out_file_name}.feather")
        is True
    ):
        print(
            "\n> > > Timestamp differences are saved as"
            f"{out_file_name}.feather in "
            f"{os.path.join(path, 'delta_ts_data')} < < <"
        )

    else:
        print("File wasn't generated. Check input parameters.")


def calculate_and_save_timestamp_differences_full_sensor(
    path,
    pixels: list,
    rewrite: bool,
    daughterboard_number: str,
    motherboard_number1: str,
    motherboard_number2: str,
    firmware_version: str,
    timestamps: int = 512,
    delta_window: float = 50e3,
    apply_mask: bool = True,
    include_offset: bool = False,
    apply_calibration: bool = True,
):  # TODO add option for collecting from more than just two pixels
    # TODO use pixel handling function for modularity (if possible)
    """Calculate and save timestamp differences into '.feather' file.

    Unpacks data into a dictionary, calculates timestamp differences for
    the requested pixels and saves them into a '.feather' table. Works with
    firmware version 2212. Analyzes data from both sensor halves/both
    FPGAs, hence the two input parameters for LinoSPAD2 motherboards.

    The absolute timestamps are always unpacked: each sensor half is read
    out by its own FPGA and the two are related only through each board's
    free-running absolute-timestamp counter, so they are what makes the
    two halves comparable at all rather than something to switch on. Data
    acquired without them is warned about, per board, before unpacking.

    .. warning::
        Legacy. This function still expects the pre-2212 unpacking layout
        (one array per board with '-2' cycle markers, and calibration
        applied inside the unpacker) and does not run against the current
        'unpack' module. Use
        'calculate_and_save_timestamp_differences_full_sensor_alt_clean',
        which is the maintained full-sensor path and is built around a single
        board-to-board offset.

    Parameters
    ----------
    path : str
        Path to where two folders with data from both motherboards
        are. The folders should be named after the motherboards.
    pixels : list
        List of two pixels, one from each sensor half.
    rewrite : bool
        switch for rewriting the plot if it already exists. used as a
        safeguard to avoid unwanted overwriting of the previous results.
        Switch for rewriting the '.feather' file if it already exists.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number1 : str
        LinoSPAD2 motherboard (FPGA) number, including the '#'.
    motherboard_number2 : str
        Second LinoSPAD2 motherboard (FPGA) number.
    firmware_version: str
        LinoSPAD2 firmware version. Versions "2212s" (skip) and "2212b"
        (block) are recognized.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel. The default
        is 512.
    delta_window : float, optional
        Size of a window to which timestamp differences are compared.
        Differences in that window are saved. The default is 50e3 (50 ns).
    apply_mask : bool, optional
        Switch for applying the mask for hot pixels. The default is True.
    include_offset : bool, optional
        Switch for applying offset calibration. The default is True.
    apply_calibration : bool, optional
        Switch for applying TDC and offset calibration. If set to 'True'
        while include_offset is set to 'False', only the TDC calibration is
        applied. The default is True.

    Raises
    ------
    TypeError
        Only boolean values of 'rewrite' and string values of
        'daughterboard_number', 'motherboard_number', and 'firmware_version'
        are accepted. The first error is raised so that the plot does not
        accidentally get rewritten in the case no clear input was given.
    FileNotFoundError
        Raised if data from the first LinoSPAD2 motherboard were not
        found.
    FileNotFoundError
        Raised if data from the second LinoSPAD2 motherboard were not
        found.
    """
    # parameter type check
    if isinstance(pixels, list) is False:
        raise TypeError(
            "'pixels' should be a list of integers or a list of two lists"
        )
    if isinstance(firmware_version, str) is False:
        raise TypeError(
            "'firmware_version' should be string, '2212s', '2212b' or" "'2208'"
        )
    if isinstance(rewrite, bool) is False:
        raise TypeError("'rewrite' should be boolean")
    if isinstance(daughterboard_number, str) is False:
        raise TypeError("'daughterboard_number' should be string")

    os.chdir(path)

    # Check the data from the first FPGA board
    try:
        os.chdir(f"{motherboard_number1}")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Data from {motherboard_number1} not found"
        ) from exc
    # files_all1 = sorted(glob.glob("*.dat*"))
    files_all1 = glob.glob("*.dat*")
    files_all1.sort(key=os.path.getmtime)
    out_file_name = files_all1[0][:-4]
    f_up.warn_if_no_absolute_timestamps(files_all1, timestamps)
    os.chdir("..")

    # Check the data from the second FPGA board
    try:
        os.chdir(f"{motherboard_number2}")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Data from {motherboard_number2} not found"
        ) from exc
    # files_all2 = sorted(glob.glob("*.dat*"))
    files_all2 = glob.glob("*.dat*")
    files_all2.sort(key=os.path.getmtime)
    out_file_name = out_file_name + "-" + files_all2[-1][:-4]
    f_up.warn_if_no_absolute_timestamps(files_all2, timestamps)
    os.chdir("..")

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

    # Check if '.feather' file with timestamps differences already
    # exists

    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )
    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )

    utils.file_rewrite_handling(feather_file, rewrite)

    # TODO add check for masked/noisy pixels
    # if apply_mask is True:
    #     path_to_back = os.getcwd()
    #     path_to_mask = os.path.realpath(__file__) + "/../.." + "/params/masks"
    #     os.chdir(path_to_mask)
    #     file_mask1 = glob.glob("*{}_{}*".format(daughterboard_number, motherboard_number1))[0]
    #     mask1 = np.genfromtxt(file_mask1).astype(int)
    #     file_mask2 = glob.glob("*{}_{}*".format(daughterboard_number, motherboard_number2))[0]
    #     mask2 = np.genfromtxt(file_mask2).astype(int)
    #     os.chdir(path_to_back)

    abs_tmsp_list1 = []
    abs_tmsp_list2 = []
    for i in tqdm(range(ceil(len(files_all1))), desc="Collecting data"):
        deltas_all = {}

        # First board, unpack data
        os.chdir(f"{motherboard_number1}")
        file = files_all1[i]
        (
            data_all1,
            abs_tmsp1,
        ) = f_up.unpack_binary_data_with_absolute_timestamps(
            file,
            daughterboard_number,
            motherboard_number1,
            firmware_version,
            timestamps,
            include_offset,
            apply_calibration,
        )
        # abs_tmsp_list1.append(abs_tmsp1)
        # Collect indices of cycle ends (the '-2's)
        cycle_ends1 = np.where(data_all1[0].T[1] == -2)[0]
        cyc1 = np.argmin(
            np.abs(cycle_ends1 - np.where(data_all1[:].T[1] > 0)[0].min())
        )
        cyc1 = np.argmin(
            np.abs(cycle_ends1 - np.where(data_all1[:].T[1] > 0)[0].min())
        )
        if cycle_ends1[cyc1] > np.where(data_all1[:].T[1] > 0)[0].min():
            cyc1 = cyc1 - 1
            cycle_start1 = cycle_ends1[cyc1]
        else:
            cycle_start1 = cycle_ends1[cyc1]

        os.chdir("..")

        # Second board, unpack data
        os.chdir(f"{motherboard_number2}")
        file = files_all2[i]
        (
            data_all2,
            abs_tmsp2,
        ) = f_up.unpack_binary_data_with_absolute_timestamps(
            file,
            daughterboard_number,
            motherboard_number2,
            firmware_version,
            timestamps,
            include_offset,
            apply_calibration,
        )
        # abs_tmsp_list2.append(abs_tmsp2)
        # Collect indices of cycle ends (the '-2's)
        cycle_ends2 = np.where(data_all2[0].T[1] == -2)[0]
        cyc2 = np.argmin(
            np.abs(cycle_ends2 - np.where(data_all2[:].T[1] > 0)[0].min())
        )
        if cycle_ends2[cyc2] > np.where(data_all2[:].T[1] > 0)[0].min():
            cyc2 = cyc2 - 1
            cycle_start2 = cycle_ends2[cyc2]
        else:
            cycle_start2 = cycle_ends2[cyc2]

        if cyc1 > cyc2:
            abs_tmsp_list1.append(abs_tmsp1[cyc1:])
            abs_tmsp_list2.append(abs_tmsp2[cyc2 : -cyc1 + cyc2])
        else:
            abs_tmsp_list1.append(abs_tmsp1[cyc1 : -cyc2 + cyc1])
            abs_tmsp_list2.append(abs_tmsp2[cyc2:])

        os.chdir("..")

        pix_left_peak = pixels[0]
        # The following piece of code take any value for the pixel from
        # the second motherboard, either in terms of full sensor (so
        # a value >=256) or in terms of single sensor half

        if pixels[1] >= 256:
            if pixels[1] > 256 + 127:
                pix_right_peak = 255 - (pixels[1] - 256)
            else:
                pix_right_peak = pixels[1] - 256 + 128
        elif pixels[1] > 127:
            pix_right_peak = 255 - pixels[1]
        else:
            pix_right_peak = pixels[1] + 128

        # Get the data from the requested pixel only
        deltas_all[f"{pix_left_peak},{pix_right_peak}"] = []
        tdc1, pix_c1 = np.argwhere(pixel_coordinates == pix_left_peak)[0]
        pix1 = np.where(data_all1[tdc1].T[0] == pix_c1)[0]
        tdc2, pix_c2 = np.argwhere(pixel_coordinates == pix_right_peak)[0]
        pix2 = np.where(data_all2[tdc2].T[0] == pix_c2)[0]

        # Data from one of the board should be shifted as data collection
        # on one of the board is started later
        if cycle_start1 > cycle_start2:
            cyc = len(data_all1[0].T[1]) - cycle_start1 + cycle_start2
            cycle_ends1 = cycle_ends1[cycle_ends1 >= cycle_start1]
            cycle_ends2 = np.intersect1d(
                cycle_ends2[cycle_ends2 >= cycle_start2],
                cycle_ends2[cycle_ends2 <= cyc],
            )

        else:
            cyc = len(data_all1[0].T[1]) - cycle_start2 + cycle_start1
            cycle_ends2 = cycle_ends2[cycle_ends2 >= cycle_start2]
            cycle_ends1 = np.intersect1d(
                cycle_ends1[cycle_ends1 >= cycle_start1],
                cycle_ends1[cycle_ends1 <= cyc],
            )

        # Get timestamps for both pixels in the given cycle
        for cyc in range(len(cycle_ends1) - 1):
            pix1_ = pix1[
                np.logical_and(
                    pix1 >= cycle_ends1[cyc], pix1 < cycle_ends1[cyc + 1]
                )
            ]
            if not np.any(pix1_):
                continue
            pix2_ = pix2[
                np.logical_and(
                    pix2 >= cycle_ends2[cyc], pix2 < cycle_ends2[cyc + 1]
                )
            ]

            if not np.any(pix2_):
                continue
            # Calculate delta t
            tmsp1 = data_all1[tdc1].T[1][
                pix1_[np.where(data_all1[tdc1].T[1][pix1_] > 0)[0]]
            ]
            tmsp2 = data_all2[tdc2].T[1][
                pix2_[np.where(data_all2[tdc2].T[1][pix2_] > 0)[0]]
            ]
            for t1 in tmsp1:
                deltas = tmsp2 - t1
                ind = np.where(np.abs(deltas) < delta_window)[0]
                deltas_all[f"{pix_left_peak},{pix_right_peak}"].extend(
                    deltas[ind]
                )

        # Save data to a feather file in a cycle so data is not lost
        # in the case of failure close to the end
        data_for_plot_df = pd.DataFrame.from_dict(deltas_all, orient="index")
        del deltas_all
        data_for_plot_df = data_for_plot_df.T

        feather_file = f"{out_file_name}.feather"

        try:
            os.chdir("delta_ts_data")
        except FileNotFoundError:
            os.mkdir("delta_ts_data")
            os.chdir("delta_ts_data")

        if os.path.isfile(feather_file):
            # Load existing Feather file
            existing_data = ft.read_feather(feather_file)

            # Append new data to the existing Feather file
            combined_data = pd.concat(
                [existing_data, data_for_plot_df], axis=0
            )
            ft.write_feather(combined_data, feather_file)

        else:
            # Save as a new Feather file
            ft.write_feather(data_for_plot_df, feather_file)

        os.chdir("..")

    # Check if the file with the results was created
    if (
        os.path.isfile(os.path.join(path, f"/delta_ts_data/{feather_file}"))
        is True
    ):
        print(
            "\n> > > Timestamp differences are saved as"
            f"{feather_file} in {os.path.join(path, 'delta_ts_data/')} < < <"
        )
    else:
        print("File wasn't generated. Check input parameters.")

    return abs_tmsp_list1, abs_tmsp_list2


# Absolute-timestamp tick (133.333 MHz clock), in ps
_ABS_TICK_PS = 7500
# Rough upper limit on the number of photon pairs looked at while
# locating the board-to-board offset, so that the search stays short
# whatever the count rate
_OFFSET_SEARCH_PAIR_BUDGET = 2e8
# How many pairs to hold in memory at a time while doing so
_OFFSET_SEARCH_PAIRS_PER_BLOCK = 2e6
# Rough upper limit on the photons pooled per board for that search
_OFFSET_SEARCH_PHOTON_BUDGET = 2e7
# Hard ceiling on that number, never crossed however weak the signal:
# a photon time is 8 bytes and both boards' pools are held at once, so
# this is what the search is allowed to cost in memory
_OFFSET_SEARCH_PHOTON_MAX = 6e7
# Rough upper limit on the differences gathered at once while testing a
# candidate offset for a coincidence peak. The saved window is wider
# than the one the search itself uses, so the pairs inside it are more
# numerous than the search budget allows for
_PEAK_TEST_PAIR_LIMIT = 2e7
# How many of the most populated lags to check for a coincidence peak
_OFFSET_SEARCH_CANDIDATES = 5
# Average LinoSPAD2 TDC bin width, in ps (raw fine code -> ps)
_TDC_BIN_PS = 2500 / 140


def _remap_full_sensor_pixel(pixel: int) -> int:
    """Map a full-sensor pixel index to its raw pixel on the second board.

    Full-sensor indices 256..511 address the right sensor half; this
    returns the corresponding raw pixel (0..255) on the second
    motherboard, matching the convention used throughout the full-sensor
    functions. The second board is the one mounted on side '23', so the
    index is not only shifted down by 256 but also run through the same
    address correction 'utils.correct_pixels_address' applies, which is
    why the caller must not correct these pixels beforehand.

    Indices below 256 belong to the first board, which is taken to need
    no correcting and whose pixels are used as they are given, so they
    are not passed through this function; the branch for them is kept
    only to make the mapping total.

    Parameters
    ----------
    pixel : int
        Full-sensor pixel index.

    Returns
    -------
    int
        Raw pixel index on the second motherboard.
    """
    if pixel >= 256:
        if pixel > 256 + 127:
            return 255 - (pixel - 256)
        return pixel - 256 + 128
    if pixel > 127:
        return 255 - pixel
    return pixel + 128


def _calibrated_fine(
    raw, calib_pixel, calib, offset, apply_calibration, include_offset
):
    """Convert raw fine codes to picoseconds within a cycle.

    Applies TDC calibration (and, optionally, offset calibration) exactly
    as it is applied elsewhere in this module.

    Parameters
    ----------
    raw : numpy.ndarray
        Raw fine codes for a single pixel.
    calib_pixel : int
        Pixel index into the calibration matrices.
    calib : numpy.ndarray or None
        TDC calibration matrix, or None if calibration is disabled.
    offset : numpy.ndarray or None
        Offset calibration array, or None.
    apply_calibration : bool
        Switch for applying TDC calibration.
    include_offset : bool
        Switch for also applying offset calibration.

    Returns
    -------
    numpy.ndarray
        Calibrated fine part of the timestamp, in ps.
    """
    if not apply_calibration or calib is None:
        return raw * _TDC_BIN_PS
    fine = (raw - raw % 140) * _TDC_BIN_PS + calib[calib_pixel, raw % 140]
    if include_offset and offset is not None:
        fine = fine + offset[calib_pixel]
    return fine


def _read_absolute_timestamps(file_path: str, timestamps: int):
    """Read only the absolute timestamps of a data file.

    The first two words of every acquisition cycle hold the 64-bit
    absolute-timestamp counter, so the cycle timeline of a file can be
    read without unpacking any photon data. Used for finding the tick
    range of every file cheaply.

    Parameters
    ----------
    file_path : str
        Path to the binary data file.
    timestamps : int
        Number of timestamps per acquisition cycle per pixel.

    Returns
    -------
    numpy.ndarray
        Absolute timestamps, in clock ticks, one per acquisition cycle.

    Raises
    ------
    ValueError
        If the file does not contain absolute timestamps or holds no
        complete acquisition cycle.
    """
    cycle_words = timestamps * 65 + 2
    if not f_up.has_absolute_timestamps(file_path, timestamps):
        raise ValueError(
            f"File '{os.path.basename(file_path)}' "
            f"{f_up.ABSOLUTE_TIMESTAMPS_MISSING}"
        )
    raw_data = np.memmap(file_path, dtype=np.uint32, mode="r")
    cycles = raw_data.size // cycle_words
    if cycles < 1:
        raise ValueError(
            f"File '{os.path.basename(file_path)}' holds no complete "
            "acquisition cycle."
        )
    cycle_starts = np.arange(cycles, dtype=np.int64) * cycle_words
    abs_low = np.asarray(raw_data[cycle_starts]).astype(np.uint64)
    abs_high = np.asarray(raw_data[cycle_starts + 1]).astype(np.uint64)
    del raw_data
    return ((abs_high << np.uint64(32)) | abs_low).astype(np.int64)


def _file_tick_ranges(files, timestamps, desc="Reading absolute timestamps"):
    """Absolute-tick range of every data file.

    Only the absolute timestamps are read, so the whole run can be
    surveyed without unpacking any photons.

    Parameters
    ----------
    files : list
        Data files for one board, in acquisition order.
    timestamps : int
        Number of timestamps per acquisition cycle per pixel.
    desc : str, optional
        Description shown in the progress bar.

    Returns
    -------
    first_ticks : numpy.ndarray
        First absolute tick of each file, in acquisition order.
    last_ticks : numpy.ndarray
        Last absolute tick of each file, in acquisition order.
    increment : int or None
        Modal per-cycle absolute-tick increment, taken from the first
        usable file (the full-cycle counter step). None if no file holds
        more than one acquisition cycle.
    reasons : list
        One entry per file: None if the file is usable, otherwise a
        short reason why it is not. A file whose own timestamps do not
        increase is corrupted, as the counter is free-running and 64
        bits wide.

    Raises
    ------
    ValueError
        If not a single file could be read, e.g. when the data were
        acquired without 'acqTimestamps'.
    """
    first_ticks = []
    last_ticks = []
    reasons = []
    increment = None
    first_error = None

    for file in tqdm(files, desc=desc):
        try:
            abs_tmsp = _read_absolute_timestamps(file, timestamps)
        except ValueError as exc:
            first_error = first_error or exc
            first_ticks.append(-1)
            last_ticks.append(-1)
            reasons.append(
                "its size does not match whole acquisition cycles "
                "(truncated, or no absolute timestamps)"
            )
            continue
        first_ticks.append(int(abs_tmsp[0]))
        last_ticks.append(int(abs_tmsp[-1]))
        if np.all(np.diff(abs_tmsp) > 0):
            reasons.append(None)
        else:
            reasons.append("its own timestamps do not increase")
        if increment is None and reasons[-1] is None and abs_tmsp.size > 1:
            steps, step_counts = np.unique(
                np.diff(abs_tmsp), return_counts=True
            )
            increment = int(steps[step_counts.argmax()])

    if files and all(reason is not None for reason in reasons):
        if first_error is not None:
            raise first_error

    return (
        np.array(first_ticks, dtype=np.int64),
        np.array(last_ticks, dtype=np.int64),
        increment,
        reasons,
    )


def _unpack_board_file(
    file,
    daughterboard_number,
    motherboard_number,
    firmware_version,
    timestamps,
    raw_pixels,
    pixel_coordinates,
    calib,
    offset,
    apply_calibration,
    include_offset,
    tick_ref: int = 0,
):
    """Place the photons of a single data file onto the board timeline.

    For every requested (raw) pixel the photon times of this file are
    placed on the board's free-running absolute-timestamp timeline
    (absolute tick * 7500 ps + calibrated fine part).

    Parameters
    ----------
    file : str
        Path to the binary data file.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the '#'.
    firmware_version : str
        LinoSPAD2 firmware version ("2212s" or "2212b").
    timestamps : int
        Number of timestamps per acquisition cycle per pixel.
    raw_pixels : list
        Raw pixel indices (0..255) to collect on this board.
    pixel_coordinates : numpy.ndarray
        Matrix mapping pixels to (TDC, column) for the firmware version.
    calib : numpy.ndarray or None
        TDC calibration matrix, or None.
    offset : numpy.ndarray or None
        Offset calibration array, or None.
    apply_calibration : bool
        Switch for applying TDC calibration.
    include_offset : bool
        Switch for also applying offset calibration.
    tick_ref : int, optional
        Absolute tick the returned times are measured from. The counter
        has been running since the FPGA was configured, so a run started
        an hour into that sits at 5e15 ps, where a float64 holds whole
        picoseconds and no more; taking a reference tick off keeps the
        fine part of every timestamp from being rounded away. The
        default is 0, in which case the times are on the board's own
        counter as it stands.

    Returns
    -------
    per_pixel : dict
        Maps each raw pixel to its sorted array of absolute times (ps),
        measured from 'tick_ref'.
    abs_tmsp : numpy.ndarray
        Absolute timestamps of this file, in clock ticks, one per cycle.

    Raises
    ------
    ValueError
        If the file does not contain absolute timestamps.
    """
    raw_pixels = list(dict.fromkeys(raw_pixels))
    if not f_up.has_absolute_timestamps(file, timestamps):
        raise ValueError(
            f"File '{os.path.basename(file)}' "
            f"{f_up.ABSOLUTE_TIMESTAMPS_MISSING}"
        )
    data_pixels, data_timestamps, abs_tmsp = (
        f_up.unpack_binary_data_with_absolute_timestamps(
            file,
            daughterboard_number,
            motherboard_number,
            firmware_version,
            timestamps,
        )
    )
    abs_tmsp = abs_tmsp.astype(np.int64)
    cycle_of_column = np.arange(data_timestamps.shape[1]) // timestamps

    per_pixel = {}
    for pixel in raw_pixels:
        tdc, pix_c = np.argwhere(pixel_coordinates == pixel)[0]
        mask = (data_pixels[tdc] == pix_c) & (data_timestamps[tdc] >= 0)
        raw = data_timestamps[tdc][mask].astype(np.int64)
        fine = _calibrated_fine(
            raw, pixel, calib, offset, apply_calibration, include_offset
        )
        per_pixel[pixel] = np.sort(
            (abs_tmsp[cycle_of_column[mask]] - tick_ref).astype(np.float64)
            * _ABS_TICK_PS
            + fine
        )

    return per_pixel, abs_tmsp


def _collect_board_timeline(
    files,
    daughterboard_number,
    motherboard_number,
    firmware_version,
    timestamps,
    raw_pixels,
    pixel_coordinates,
    calib,
    offset,
    apply_calibration,
    include_offset,
):
    """Pool every requested pixel's photons onto one continuous timeline.

    Each file is unpacked once. For every requested (raw) pixel the photon
    times are placed on the board's free-running absolute-timestamp
    timeline (absolute tick * 7500 ps + calibrated fine part) and pooled
    across the whole run.

    Parameters
    ----------
    files : list
        Data files for this board, in acquisition order.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the '#'.
    firmware_version : str
        LinoSPAD2 firmware version ("2212s" or "2212b").
    timestamps : int
        Number of timestamps per acquisition cycle per pixel.
    raw_pixels : list
        Raw pixel indices (0..255) to collect on this board.
    pixel_coordinates : numpy.ndarray
        Matrix mapping pixels to (TDC, column) for the firmware version.
    calib : numpy.ndarray or None
        TDC calibration matrix, or None.
    offset : numpy.ndarray or None
        Offset calibration array, or None.
    apply_calibration : bool
        Switch for applying TDC calibration.
    include_offset : bool
        Switch for also applying offset calibration.

    Returns
    -------
    per_pixel : dict
        Maps each raw pixel to its sorted array of absolute times (ps).
    file_first_ticks : numpy.ndarray
        First absolute tick of each file, in acquisition order. Used to
        verify the counters are monotonic across the run.
    increment : int
        Modal per-cycle absolute-tick increment, taken from the first
        file (the full-cycle counter step).
    """
    raw_pixels = list(dict.fromkeys(raw_pixels))
    parts = {p: [] for p in raw_pixels}
    file_first_ticks = []
    increment = None

    for file_number, file in enumerate(
        tqdm(files, desc=f"Unpacking {motherboard_number}")
    ):
        per_file, abs_tmsp = _unpack_board_file(
            file,
            daughterboard_number,
            motherboard_number,
            firmware_version,
            timestamps,
            raw_pixels,
            pixel_coordinates,
            calib,
            offset,
            apply_calibration,
            include_offset,
        )
        file_first_ticks.append(int(abs_tmsp[0]))
        if file_number == 0:
            steps, step_counts = np.unique(
                np.diff(abs_tmsp), return_counts=True
            )
            increment = int(steps[step_counts.argmax()])
        for pixel in raw_pixels:
            parts[pixel].append(per_file[pixel])

    per_pixel = {
        p: (
            np.sort(np.concatenate(parts[p]))
            if parts[p]
            else np.array([], dtype=np.float64)
        )
        for p in raw_pixels
    }
    return per_pixel, np.array(file_first_ticks, dtype=np.int64), increment


def _sub_cycle_offset(times_left, times_right, cycle_ps, bins: int = 65536):
    """Offset of the two boards' timelines within one acquisition cycle.

    Photons only arrive while a board is acquiring, which is part of
    each cycle, so the density of photon times taken modulo the cycle
    draws that acquisition window. Cross-correlating the two boards'
    windows gives the offset between their timelines within a cycle -
    the acquisition pattern is what is being matched, so this needs no
    coincidences at all and does not care how the two boards' files
    line up. It is only as sharp as the window's edges, about a
    microsecond, which makes it a check on the offset taken from the
    file headers rather than a replacement for it.

    Parameters
    ----------
    times_left, times_right : numpy.ndarray
        Pooled photon times of the two boards (ps).
    cycle_ps : float
        Length of one acquisition cycle (ps).
    bins : int, optional
        Bins across the cycle. The default is 65536.

    Returns
    -------
    offset : float
        Offset within the cycle (ps), or nan if it cannot be found.
    resolution : float
        Width of one bin (ps), as a scale for how sharp that is.
    """
    resolution = cycle_ps / bins
    if times_left.size == 0 or times_right.size == 0:
        return float("nan"), resolution

    left = np.histogram(
        np.mod(times_left, cycle_ps), bins=bins, range=(0, cycle_ps)
    )[0].astype(np.float64)
    right = np.histogram(
        np.mod(times_right, cycle_ps), bins=bins, range=(0, cycle_ps)
    )[0].astype(np.float64)
    left -= left.mean()
    right -= right.mean()
    if not left.any() or not right.any():
        return float("nan"), resolution

    correlation = np.fft.irfft(
        np.fft.rfft(right) * np.conj(np.fft.rfft(left)), n=bins
    )
    top = int(np.argmax(correlation))
    # a parabola through the top three points, for a fraction of a bin
    before = correlation[(top - 1) % bins]
    after = correlation[(top + 1) % bins]
    curvature = before - 2 * correlation[top] + after
    shift = 0.5 * (before - after) / curvature if curvature else 0.0
    return float(np.mod((top + shift) * resolution, cycle_ps)), resolution


def _locate_cycle_lag(
    times_left, times_right, phase_ps, step_ps, window, pairs_per_block
):
    """Count photon pairs per whole number of half-cycles between them.

    Every pair of photons whose times differ by roughly a whole number
    of half-cycles is collected, and the pairs are counted per whole
    number ('N'). Photons that really are coincident all share one N,
    while accidental pairs spread over every N, so the board-to-board
    offset shows up as a spike in a single bin.

    Unlike scanning a prepared range of candidate lags, this covers in
    one pass every N the data can support. It therefore does not matter
    how long before the other one board was started, nor how far the
    two boards' file numbers have drifted apart - the acquisitions are
    independent, and a board that writes files more slowly ends up tens
    of files behind, so file number 'i' of one board is not the same
    moment as file number 'i' of the other.

    Parameters
    ----------
    times_left : numpy.ndarray
        Pooled photon times of the first board (ps), sorted ascending.
    times_right : numpy.ndarray
        Pooled photon times of the second board (ps), sorted ascending.
    phase_ps : float
        Sub-half-cycle part of the board-to-board offset (ps).
    step_ps : float
        Half-cycle length (ps): the grid the acquisition starts sit on.
    window : float
        Half-width (ps) around a candidate offset within which a pair
        of photons counts while searching.
    pairs_per_block : float
        Rough upper limit on the number of pairs held in memory at a
        time.

    Returns
    -------
    counts : numpy.ndarray
        Number of pairs for each N, starting from 'lag_low'.
    lag_low : int
        The N that the first element of 'counts' belongs to.
    """
    shifted_left = times_left + phase_ps
    lag_low = (
        int(np.floor((times_right[0] - shifted_left[-1]) / step_ps)) - 1
    )
    lag_high = (
        int(np.ceil((times_right[-1] - shifted_left[0]) / step_ps)) + 1
    )
    counts = np.zeros(lag_high - lag_low + 1, dtype=np.int64)

    # Sort the second board's photons by where they sit inside the
    # half-cycle, so that the possible partners of a photon of the first
    # board are one lookup away
    residual_right = np.mod(times_right, step_ps)
    order = np.argsort(residual_right)
    residual_right = residual_right[order]
    right_by_residual = times_right[order]
    del order

    # Partners per photon, and hence a block size that keeps the pairs
    # gathered at once within the budget
    per_photon = max(times_right.size * 2.0 * window / step_ps, 1.0)
    block = int(max(1, min(20000, pairs_per_block / per_photon)))

    for start in range(0, shifted_left.size, block):
        chunk = shifted_left[start : start + block]
        residual_chunk = np.mod(chunk, step_ps)
        # Photons whose window would wrap around the end of the
        # half-cycle are left out: they are a small fraction of the
        # whole and this is only a search for the coarse offset
        inside = (residual_chunk >= window) & (
            residual_chunk <= step_ps - window
        )
        chunk = chunk[inside]
        residual_chunk = residual_chunk[inside]
        if chunk.size == 0:
            continue
        low = np.searchsorted(residual_right, residual_chunk - window)
        high = np.searchsorted(residual_right, residual_chunk + window)
        number = high - low
        total = int(number.sum())
        if total == 0:
            continue
        index = np.repeat(low, number) + (
            np.arange(total) - np.repeat(np.cumsum(number) - number, number)
        )
        lags = np.rint(
            (right_by_residual[index] - np.repeat(chunk, number)) / step_ps
        ).astype(np.int64)
        counts += np.bincount(
            np.clip(lags - lag_low, 0, counts.size - 1),
            minlength=counts.size,
        )

    return counts, lag_low


def _pair_files_by_time(
    first_ticks1, last_ticks1, first_ticks2, last_ticks2, offset
):
    """Pair the files of the two boards by their absolute timestamps.

    For every file of the first board, find the first file of the
    second one that overlaps it in time once the board-to-board offset
    is taken out. The two acquisitions are independent, so this is not
    the file of the same number - a board that writes files more slowly
    falls behind by whole files as the run goes on.

    Parameters
    ----------
    first_ticks1, last_ticks1 : numpy.ndarray
        First and last absolute tick of each file of the first board.
    first_ticks2, last_ticks2 : numpy.ndarray
        First and last absolute tick of each file of the second board.
    offset : float
        Board-to-board offset (ps).

    Returns
    -------
    numpy.ndarray
        For each file of the first board, the number of the first file
        of the second board that overlaps it, or -1 if the second board
        recorded nothing at all while that file was being written.
    """
    starts1 = first_ticks1.astype(np.float64) * _ABS_TICK_PS + offset
    ends1 = last_ticks1.astype(np.float64) * _ABS_TICK_PS + offset
    starts2 = first_ticks2.astype(np.float64) * _ABS_TICK_PS
    ends2 = last_ticks2.astype(np.float64) * _ABS_TICK_PS
    # the first file of the second board that is still running when
    # this one starts
    paired = np.searchsorted(ends2, starts1, side="left")
    paired[paired >= starts2.size] = -1
    # ... and it only counts if it starts before this one ends
    found = paired >= 0
    paired[found] = np.where(
        starts2[paired[found]] <= ends1[found], paired[found], -1
    )
    return paired


def _local_background(counts, half_width: int = 40):
    """Smooth background under a single-bin spike.

    The number of pairs varies with the lag in two ways. It changes
    smoothly as the two pooled timelines overlap less and less, and it
    alternates from one lag to the next: each board acquires for only
    part of its cycle, so shifting by an odd number of half-cycles
    lands one board's acquisition windows on the other's dead time.
    Averaging across that alternation would put every lag of one parity
    far above the mean and make pure noise look significant, so the
    background is a running median over the neighbouring lags of the
    same parity - which leaves the alternation alone and is unmoved by
    a spike in one bin.

    Parameters
    ----------
    counts : numpy.ndarray
        Number of pairs per candidate lag.
    half_width : int, optional
        Half-width of the neighbourhood, in bins of the same parity.
        The default is 40.

    Returns
    -------
    numpy.ndarray
        Background level for every bin of 'counts'.
    """
    background = np.empty(counts.size, dtype=float)
    for parity in (0, 1):
        series = counts[parity::2].astype(float)
        if series.size == 0:
            continue
        half = int(min(half_width, max(series.size // 2, 1)))
        padded = np.pad(series, half, mode="edge")
        median = np.empty(series.size, dtype=float)
        # in chunks, so that a long spectrum does not need a wide window
        # for every bin at once
        chunk = 20000
        for start in range(0, series.size, chunk):
            stop = min(start + chunk, series.size)
            windows = np.lib.stride_tricks.sliding_window_view(
                padded[start : stop + 2 * half], 2 * half + 1
            )
            median[start:stop] = np.median(windows, axis=1)
        background[parity::2] = median
    return background


def _gather_within_window(
    times_left, times_right_sorted, offset, window, max_pairs=None
):
    """Return every (t_right - t_left - offset) with |.| < window.

    Parameters
    ----------
    times_left : numpy.ndarray
        Left-board times (ps), any order.
    times_right_sorted : numpy.ndarray
        Right-board times (ps), sorted ascending.
    offset : float
        Board-to-board offset (ps) subtracted from each difference.
    window : float
        Half-width of the window (ps) around the offset that is kept.
    max_pairs : float, optional
        Stop once this many differences have been gathered, going
        through the left-board photons in the order they are given.
        For a test of whether the differences pile up in a peak a
        sample is as good as all of them, and the pairs inside a wide
        window are many. The default is None, in which case every pair
        is returned - which is what the saved differences need.

    Returns
    -------
    numpy.ndarray
        Centered timestamp differences (ps) inside the window.
    """
    collected = []
    gathered = 0
    block = 20000
    for start in range(0, times_left.size, block):
        chunk = times_left[start : start + block]
        lo = np.searchsorted(times_right_sorted, chunk + offset - window)
        hi = np.searchsorted(times_right_sorted, chunk + offset + window)
        counts = hi - lo
        total = int(counts.sum())
        if total == 0:
            continue
        idx = np.repeat(lo, counts) + (
            np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        )
        collected.append(
            times_right_sorted[idx] - np.repeat(chunk, counts) - offset
        )
        gathered += total
        if max_pairs is not None and gathered >= max_pairs:
            break
    return (
        np.concatenate(collected) if collected else np.array([], dtype=float)
    )


# ---------------------------------------------------------------------
# The full-sensor reduction. Everything below belongs to
# 'calculate_and_save_timestamp_differences_full_sensor_alt_clean'.
# ---------------------------------------------------------------------

# Fixed bin width (ps) used when testing a candidate board-to-board
# offset for a coincidence peak. The peak is a couple of hundred ps
# wide, so binning at this width keeps the test as sharp as the data
# allow whatever window the caller asked to have saved
_PEAK_BIN_PS = 100.0
# Half-widths (ps) tried in turn while locating the board-to-board
# offset, tightest first. What separates the true offset from the
# acquisition-start grid is the physical part of it - cable lengths,
# and whatever the offset calibration leaves behind - which is tens to
# hundreds of ns and is not known before the measurement, so no single
# tolerance is right for every one. A tight window holds fewer
# accidental pairs and finds the offset most surely when it is enough;
# a wide one is there for when it is not
_SEARCH_WINDOW_LADDER = (5e3, 20e3, 50e3, 200e3, 1e6)
# Largest number of 'timestamps' per cycle per pixel considered when
# reading that number off the size of a data file
_TIMESTAMPS_MAX = 8192
# How often the peak test is allowed to fire on data with no peak in
# them at all, over a whole search
_PEAK_FALSE_ALARM = 1e-3
# How far (s) the file times of one acquisition may stray from its
# counter: files are sometimes written late, by up to 44 s on the NL11
# run of 2026-08-28, and a restarted counter is off by far more
_FILE_TIME_SLACK_S = 120.0
# How far (ticks) a file's acquisition start may move on the half-cycle
# grid and still count as the same grid. On the B7d #28/#29 runs of
# December 2026 the grid residue of every file sat on its value to the
# tick, and moved only in whole jumps of 23 or 25 ticks, after pauses in
# the acquisition (docs/full_sensor_notes.md)
_GRID_RESIDUE_TOLERANCE_TICKS = 1
# Width (ps) of the background bands on either side of the expected
# delays when a peak is looked for there only
_EXPECTED_DELAY_SIDEBAND_PS = 10e3
# Bins summed for the expected-delay test: three 100 ps bins span a
# LinoSPAD2 coincidence peak (sigma 100-250 ps) about as well as one
# box can
_EXPECTED_DELAY_BOX_BINS = 3
# A file counts as acquiring together with the other board when at least
# this share of its cycles has a partner cycle in the same half-cycle
_SHARED_HALF_CYCLE_MIN = 0.05


def _significance_needed(bins: int, false_alarm=_PEAK_FALSE_ALARM):
    """How far above the background the tallest of 'bins' bins must sit.

    A peak is looked for in every bin of the window at once, so the
    question is not how unlikely one bin is but how unlikely the tallest
    of them all is. The tallest of N bins of pure background stands a
    few standard deviations up by chance, and by more the more bins
    there are, so a flat threshold is a different test at every window
    width - which is the whole trouble with letting the bin width follow
    the window.

    Fixing the false-alarm probability of the *whole* test instead makes
    it the same test everywhere: with 'bins' bins, each is allowed
    'false_alarm / bins' of the Gaussian tail. That comes to 4.3 sigma
    across 100 bins and 5.3 across 20 000, so it is close to the flat
    5 sigma this replaces - which was right in the middle of that range
    by luck rather than by design.

    Parameters
    ----------
    bins : int
        Number of bins the peak is looked for in.
    false_alarm : float, optional
        Probability the test is allowed to fire on background alone. The
        default is 1e-3.

    Returns
    -------
    float
        Significance the tallest bin must reach.
    """
    target = false_alarm / max(int(bins), 1)
    low, high = 1.0, 20.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if 0.5 * erfc(middle / 2.0**0.5) > target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _timestamps_from_file_size(file_path: str):
    """Values of 'timestamps' that fit the size of a data file.

    A file taken with 'acqTimestamps' holds
    'cycles * (65 * timestamps + 2)' 32-bit words: 65 rows of
    'timestamps' words per acquisition cycle, plus the two words of the
    absolute-timestamp counter. The size of the file therefore fixes
    'timestamps' whenever only one value divides it, which is the usual
    case - and getting it wrong is otherwise hard to notice, since the
    data unpack into nonsense rather than failing.

    Parameters
    ----------
    file_path : str
        Path to the binary data file.

    Returns
    -------
    list of tuple
        Every '(timestamps, cycles)' that matches the size of the file,
        in increasing order of 'timestamps'. Empty if none does, which
        means the file is truncated or was taken without absolute
        timestamps.
    """
    words = os.path.getsize(file_path) // 4
    matches = []
    for candidate in range(1, _TIMESTAMPS_MAX + 1):
        per_cycle = 65 * candidate + 2
        if per_cycle > words:
            break
        if words % per_cycle == 0:
            matches.append((candidate, words // per_cycle))
    return matches


def _resolve_timestamps(files1, files2, timestamps):
    """Settle 'timestamps' against the size of the data files.

    Parameters
    ----------
    files1, files2 : list
        Data files of the two boards.
    timestamps : int or None
        The value the caller gave, or None to read it off the files.

    Returns
    -------
    int
        Number of timestamps per acquisition cycle per pixel.

    Raises
    ------
    ValueError
        If the value given does not fit the size of the data files, or
        if none was given and the size does not fix it.
    """
    options = [
        _timestamps_from_file_size(files[0]) for files in (files1, files2)
    ]
    common = [
        value
        for value, _ in options[0]
        if value in {other for other, _ in options[1]}
    ]

    if timestamps is not None:
        if common and int(timestamps) not in common:
            raise ValueError(
                f"'timestamps' was given as {timestamps}, which does not "
                "fit the size of the data files. From their size it can "
                f"only be {common}. A wrong value unpacks the data into "
                "nonsense rather than failing, so it is refused here."
            )
        return int(timestamps)

    if len(common) == 1:
        print(
            f"\n'timestamps' was not given; the file size fixes it at "
            f"{common[0]}"
        )
        return int(common[0])
    if not common:
        raise ValueError(
            "The size of the data files fits no number of timestamps per "
            "cycle: they are truncated, or were taken without "
            "'acqTimestamps' enabled in the LinoSPAD2 GUI. Give "
            "'timestamps' explicitly if the files are known to be good."
        )
    raise ValueError(
        f"The size of the data files fits several values of "
        f"'timestamps' ({common}); give the right one explicitly."
    )


def _peak_shape(
    differences,
    window,
    bin_ps: float = _PEAK_BIN_PS,
    with_background: bool = False,
):
    """Where a narrow peak sits, how wide it is, and how much it stands out.

    At the true board-to-board offset the timestamp differences pile up
    in a peak a couple of hundred picoseconds wide; at a wrong one they
    are spread evenly over the window, however many of them there are.

    The differences are binned at a **fixed** width rather than cutting
    the window into a fixed number of bins. Cutting the window into a
    fixed number makes the bin width follow the window - 500 ps across
    +-50 ns but 5 ns across +-500 ns - so the very same data would pass
    the test at one saved window and fail at another, purely because
    the peak was smeared across a wider bin.

    The position is then refined past the bin: the differences around
    the peak are averaged, and since accidental pairs are spread evenly
    they average to the centre of that window and only dilute the mean
    by their share of it, which is divided out. The width comes from the
    second moment of the same window with the accidentals' share of it
    subtracted.

    Parameters
    ----------
    differences : numpy.ndarray
        Timestamp differences (ps) relative to a candidate offset.
    window : float
        Half-width (ps) the differences were collected in.
    bin_ps : float, optional
        Bin width (ps). The default is 100 ps, of the order of the
        width of a LinoSPAD2 coincidence peak.
    with_background : bool, optional
        Also return the background level, see below. The default is
        False.

    Returns
    -------
    position : float
        Peak position (ps), or nan if there are no differences at all.
    sigma : float
        Width of the peak (ps), or nan if it cannot be measured.
    significance : float
        Height of the tallest bin above the median bin, in standard
        deviations of the median bin.
    height : int
        Number of differences in the tallest bin.
    in_peak : float
        Differences in the peak with the accidentals under it taken
        off, which is what the peak is worth as a measurement.
    background : tuple of float
        Only with 'with_background': the median bin, which the
        significance is measured from, and the mean of the bins away
        from the peak, which is the Poisson mean of the accidentals.
    """
    if differences.size == 0:
        empty = (float("nan"), float("nan"), 0.0, 0, 0.0)
        return empty + ((0.0, 0.0),) if with_background else empty

    bins = int(max(round(2.0 * window / bin_ps), 8))
    histogram, edges = np.histogram(
        differences, bins=bins, range=(-window, window)
    )
    highest = int(histogram.argmax())
    position = float((edges[highest] + edges[highest + 1]) / 2)
    background = float(np.median(histogram))
    significance = float(
        (histogram[highest] - background) / np.sqrt(max(background, 1.0))
    )
    height = int(histogram[highest])
    away = np.ones(histogram.size, dtype=bool)
    away[max(highest - 5, 0) : highest + 6] = False
    mean_away = (
        float(histogram[away].mean()) if away.any() else background
    )

    # A first guess at the width, from how many bins the peak spans at
    # half its height. Starting the averaging window from a guess of
    # the right order matters: a window much narrower than the peak
    # measures the width of the window rather than of the peak.
    above_half = histogram > background + (height - background) / 2.0
    span = 1
    for step in (1, -1):
        position_in_span = highest + step
        while (
            0 <= position_in_span < histogram.size
            and above_half[position_in_span]
        ):
            span += 1
            position_in_span += step
    sigma = float("nan")
    in_peak = 0.0
    width = float(
        np.clip(
            3.0 * span * bin_ps / 2.355,
            2.0 * bin_ps,
            max(window / 5.0, 2.0 * bin_ps),
        )
    )
    for _ in range(6):
        from_centre = differences - position
        inside = np.abs(from_centre) < width
        near = from_centre[inside]
        if near.size < 8:
            break
        # the accidental level, from a ring around that window
        outer = from_centre[
            (np.abs(from_centre) >= width)
            & (np.abs(from_centre) < 5.0 * width)
        ]
        flat = outer.size / 4.0
        peak_counts = near.size - flat
        if peak_counts < 4.0 or peak_counts < np.sqrt(max(near.size, 1.0)):
            break
        # accidentals sit symmetrically about the window, so they pull
        # the mean towards its centre by their share of it and no more
        moved = float(near.mean()) * near.size / peak_counts
        # ... and they add a flat spread of width^2 / 3 to the variance
        spread = (
            float(np.mean(near**2)) * near.size - flat * width**2 / 3.0
        ) / peak_counts - moved**2
        position = position + moved
        in_peak = float(peak_counts)
        if spread > 0:
            sigma = float(np.sqrt(spread))
            width = float(
                np.clip(
                    3.0 * sigma,
                    2.0 * bin_ps,
                    max(window / 5.0, 2.0 * bin_ps),
                )
            )
        else:
            break

    if with_background:
        return (
            position,
            sigma,
            significance,
            height,
            in_peak,
            (background, mean_away),
        )
    return position, sigma, significance, height, in_peak


def _significance_needed_poisson(
    median: float,
    mean: float,
    bins: int,
    tests: int = 1,
    false_alarm=_PEAK_FALSE_ALARM,
) -> float:
    """Significance the tallest bin must reach, from the Poisson tail.

    '_significance_needed' takes the Gaussian tail, which is right only
    when the bins hold many counts. With one to five counts per bin the
    Poisson tail is much heavier, and the Gaussian threshold lets about
    ten times as many noise spikes through as it should. Here the
    height the tallest of 'bins' bins of Poisson background reaches
    with probability 'false_alarm / tests' is found exactly, and turned
    into the same statistic '_peak_shape' reports, (height - median) /
    sqrt(median), so the two can be compared directly.

    Parameters
    ----------
    median : float
        Median bin, which the statistic is measured from.
    mean : float
        Mean of the background bins, the Poisson mean.
    bins : int
        Number of bins the peak is looked for in.
    tests : int, optional
        How many candidate offsets the search may test in all; each is
        a chance to fire on noise. The default is 1.
    false_alarm : float, optional
        Probability the whole search is allowed to fire on background
        alone. The default is 1e-3.

    Returns
    -------
    float
        Significance the tallest bin must reach.
    """
    from scipy.stats import poisson

    per_bin = false_alarm / max(int(bins), 1) / max(int(tests), 1)
    # smallest height h with P(X >= h) <= per_bin
    height = float(poisson.isf(per_bin, max(mean, 1e-9))) + 1.0
    return (height - median) / np.sqrt(max(median, 1.0))


def _acquisition_segments(
    first_ticks,
    last_ticks,
    reasons,
    mtimes=None,
    groups=None,
    minimum: int = 1,
):
    """Split a board's files into stretches of one continuous counter.

    The absolute-timestamp counter runs free from the moment the FPGA
    was configured, so configuring it again - starting another
    acquisition - restarts it from zero. A run made of several
    acquisitions therefore has several timelines, each with its own
    offset to the other board, and they cannot be put on one axis.

    A counter cannot produce the same tick twice, so two files whose
    tick ranges overlap belong to different acquisitions; files whose
    ranges are disjoint can belong to the same one. Sorting the files by
    their first tick and giving each one to the first stretch it fits
    after therefore separates the acquisitions in as few stretches as
    the ranges allow, and needs no assumption about the order the files
    are given in - which matters, because the file names carry a counter
    that the GUI restarts, so sorting by name does not always put a run
    in the order it was acquired.

    Disjoint ranges are necessary but not sufficient: a short
    acquisition started right after a long one has lower ticks
    throughout, and nothing in the ticks alone says the counter
    restarted in between. The file times are an independent clock, and
    within one counter the file time minus the counter time stays the
    same, apart from files written late; a stretch is cut where it moves
    by more than '_FILE_TIME_SLACK_S'. File
    times that are plainly not acquisition times - files that were
    copied, so that a whole board's worth of them spans minutes while
    the counter spans hours - are ignored instead.

    Parameters
    ----------
    first_ticks, last_ticks : numpy.ndarray
        First and last absolute tick of every file of one board.
    reasons : list
        None for a usable file, otherwise why it cannot be used.
    mtimes : numpy.ndarray, optional
        Modification time of every file (s). The default is None, in
        which case only the ticks are used.
    groups : numpy.ndarray, optional
        Block of consecutively numbered file names each file belongs to,
        as returned by '_name_blocks'. Files of different blocks are
        never put in one stretch. The default is None, in which case the
        file names are not used.
    minimum : int, optional
        Shortest stretch worth keeping, in files. The default is 1.

    Returns
    -------
    segments : list of numpy.ndarray
        File indices of each stretch, in acquisition order.
    left_out : numpy.ndarray
        Indices of the files that belong to no stretch.
    """
    usable = [number for number, reason in enumerate(reasons)
              if reason is None]
    left_out = [number for number, reason in enumerate(reasons)
                if reason is not None]
    if not usable:
        return [], np.array(sorted(left_out), dtype=np.int64)

    # Are the file times acquisition times at all? Every file took as
    # long to acquire as its own ticks say, so the run cannot have taken
    # less than those add up to. Files that were copied rather than
    # acquired fail that by a wide margin - a whole board's worth of
    # them carrying the same few minutes - and their times are then
    # ignored. The per-file durations are summed rather than the whole
    # tick range taken, because a counter that restarts mid-run makes
    # that range longer than the run.
    use_times = False
    if mtimes is not None and len(usable) > 2:
        acquired = (
            float(np.sum(last_ticks[usable] - first_ticks[usable]))
            * _ABS_TICK_PS
            / 1e12
        )
        clock_span = float(
            np.max(mtimes[usable]) - np.min(mtimes[usable])
        )
        use_times = clock_span > 0.5 * acquired

    # Within one counter, the file time minus the counter time of the
    # file's last cycle is the same for every file, up to how late the
    # file was written. It is compared with the whole stretch rather
    # than with the previous file: a file written late (seen up to 44 s,
    # while the next one is written on time again) does not move that
    # difference for the files after it, so it must not cut the stretch.
    if use_times:
        clock_minus_ticks = mtimes - last_ticks * (_ABS_TICK_PS / 1e12)

    order = sorted(usable, key=lambda number: (first_ticks[number],
                                               last_ticks[number]))
    tracks = []
    reach = []
    spread = []
    for number in order:
        placed = False
        for track in range(len(tracks)):
            if first_ticks[number] <= reach[track]:
                continue
            if groups is not None and groups[number] != groups[
                tracks[track][-1]
            ]:
                continue
            if use_times:
                low = min(spread[track][0], clock_minus_ticks[number])
                high = max(spread[track][1], clock_minus_ticks[number])
                if high - low > _FILE_TIME_SLACK_S:
                    continue
            tracks[track].append(number)
            reach[track] = last_ticks[number]
            if use_times:
                spread[track] = (low, high)
            placed = True
            break
        if not placed:
            tracks.append([number])
            reach.append(last_ticks[number])
            spread.append(
                (clock_minus_ticks[number], clock_minus_ticks[number])
                if use_times
                else (0.0, 0.0)
            )

    segments = []
    for track in tracks:
        part = np.array(track, dtype=np.int64)
        if part.size >= minimum:
            segments.append(part)
        else:
            left_out.extend(int(number) for number in part)

    # in the order they were acquired, as far as that can be told
    if use_times:
        segments.sort(key=lambda part: float(np.median(mtimes[part])))
    else:
        segments.sort(key=lambda part: int(first_ticks[part[0]]))

    return segments, np.array(sorted(left_out), dtype=np.int64)


class _DarkStretchError(RuntimeError):
    """A stretch of the run holds no photon in the requested pixels."""


def _pair_segments(segments1, mtimes1, segments2, mtimes2):
    """Pair the stretches of two boards by the time their files were written.

    Each board's counter starts from its own origin, so the ticks of one
    board say nothing about when a stretch of the other was recorded.
    The file times do: both boards write to the same computer. Each
    stretch of the first board is paired with the stretch of the second
    whose files were written over the most overlapping time span. When
    the file times cannot tell (for example all files were copied at
    once), the stretches are paired in the order they come in.

    Parameters
    ----------
    segments1, segments2 : list of numpy.ndarray
        File indices of each stretch of the two boards.
    mtimes1, mtimes2 : numpy.ndarray
        Modification time of every file of the two boards (s).

    Returns
    -------
    list of tuple
        Pairs (stretch of board 1, stretch of board 2), in the order of
        the first board's stretches.
    """
    spans1 = [(mtimes1[s].min(), mtimes1[s].max()) for s in segments1]
    spans2 = [(mtimes2[s].min(), mtimes2[s].max()) for s in segments2]
    pairs = []
    taken = set()
    for number, (start1, end1) in enumerate(spans1):
        best, best_overlap = None, -_FILE_TIME_SLACK_S
        for other, (start2, end2) in enumerate(spans2):
            if other in taken:
                continue
            overlap = min(end1, end2) - max(start1, start2)
            # strictly better only, so equal overlaps keep the order
            if overlap > best_overlap or (
                best is None and overlap >= best_overlap
            ):
                best, best_overlap = other, overlap
        if best is not None:
            taken.add(best)
            pairs.append((segments1[number], segments2[best]))
    return pairs


def _name_blocks(files):
    """Group data files into blocks of consecutively numbered names.

    The LinoSPAD2 GUI numbers the files it writes, and the number runs
    on for as long as one acquisition does, so a break in it separates
    two acquisitions. It is not a clock: the counter is restarted from
    zero often enough that sorting the files by name does not put a run
    in the order it was acquired, and a block that starts at zero can
    hold data taken between two blocks numbered in the hundreds of
    thousands. What the numbering does say reliably is which files
    belong together.

    A few missing numbers - a file removed, or one that would not read -
    are not a break, so a block carries on across a small gap.

    Parameters
    ----------
    files : list
        Data files, in the order they are to be used.

    Returns
    -------
    numpy.ndarray
        Block number of each file, counting from zero.
    """
    numbers = []
    for file in files:
        stem = os.path.splitext(os.path.basename(file))[0]
        digits = "".join(ch for ch in stem if ch.isdigit())
        numbers.append(int(digits) if digits else -1)
    blocks = np.zeros(len(files), dtype=np.int64)
    block = 0
    for position in range(1, len(files)):
        step = numbers[position] - numbers[position - 1]
        if numbers[position] < 0 or step < 1 or step > 10:
            block += 1
        blocks[position] = block
    return blocks


def _grid_keys(first_ticks, increment):
    """Where each file's acquisition start sits on the half-cycle grid.

    Acquisition starts sit on a grid of half a cycle of the board's own
    counter. A cycle can be an odd number of ticks, which makes the
    half-cycle a half-integer, so the place on the grid is taken as
    '2 * tick modulo cycle': an integer, and the same for every start of
    one grid, whatever the parity of the cycle.

    Parameters
    ----------
    first_ticks : numpy.ndarray
        First absolute tick of each file.
    increment : int
        Ticks per acquisition cycle.

    Returns
    -------
    numpy.ndarray
        Place of each file on the grid, in half-ticks (0 .. increment-1).
    """
    return np.mod(
        2 * np.asarray(first_ticks, dtype=np.int64), int(increment)
    )


def _grid_blocks(
    times1,
    keys1,
    times2,
    keys2,
    increment,
    merge_ps: float = 0.0,
    tolerance_ticks: int = _GRID_RESIDUE_TOLERANCE_TICKS,
):
    """Split one stretch into blocks in which neither board's grid moves.

    The board-to-board offset is a whole number of half-cycles plus the
    difference of the two boards' places on the half-cycle grid. Within
    one counter that place stays put to the tick, but it can jump: on the
    B7d #28/#29 run of 2026-12-21 the grid of #29 moved by 23 ticks
    between two files after a pause, and the coincidence peak of the
    files after the jump moved with it, by 172.5 ns minus one 2.5 ns
    step. One offset for the whole stretch puts the peak of the files on
    the other grid 170 ns away, outside any window it is looked for in,
    where it only dilutes the peak of the rest. Each block therefore
    gets an offset of its own.

    Both boards' jumps cut the stretch, halfway between the last file on
    the old grid and the first on the new one. A jump of one board falls
    inside a file of the other, so that file goes to the block its
    middle is in, and its pairs with the other side of the jump are lost
    - at most a file per jump.

    Parameters
    ----------
    times1, times2 : numpy.ndarray
        Middle time (ps) of each file of the two boards, in one frame
        common to both and in acquisition order.
    keys1, keys2 : numpy.ndarray
        Place of each file on the half-cycle grid, from '_grid_keys'.
    increment : int
        Ticks per acquisition cycle; the period of the keys.
    merge_ps : float, optional
        Cuts of the two boards closer together than this (ps) are taken
        as one: both boards jumping across the same pause. The default
        is 0.
    tolerance_ticks : int, optional
        Movement on the grid (ticks) that is not counted as a jump. The
        default is 1.

    Returns
    -------
    list of tuple
        (indices of board-1 files, indices of board-2 files) of every
        block, in time order. A block can hold files of one board only,
        when the other board was not acquiring.
    """
    tolerance = 2 * int(tolerance_ticks)

    def cuts(times, keys):
        keys = np.asarray(keys, dtype=np.int64)
        if keys.size < 2:
            return []
        step = np.abs(np.diff(keys))
        step = np.minimum(step, int(increment) - step)
        return [
            0.5 * (float(times[i]) + float(times[i + 1]))
            for i in np.nonzero(step > tolerance)[0]
        ]

    merged = []
    for cut in sorted(cuts(times1, keys1) + cuts(times2, keys2)):
        if merged and cut - merged[-1] <= merge_ps:
            continue
        merged.append(cut)
    edges = np.array(merged, dtype=float)
    which1 = np.searchsorted(
        edges, np.asarray(times1, dtype=float), side="right"
    )
    which2 = np.searchsorted(
        edges, np.asarray(times2, dtype=float), side="right"
    )
    return [
        (np.nonzero(which1 == number)[0], np.nonzero(which2 == number)[0])
        for number in range(edges.size + 1)
    ]


def _frame_shift_s(ticks1, mtimes1, ticks2, mtimes2):
    """How much later board 2 started its first file than board 1 (s).

    Tick times of each board are counted from its own first file, so
    putting the two on one axis needs the time between those two first
    files. The two acquisitions are usually started within milliseconds
    of each other; when they are not, the file times - written by one
    computer - say by how much. Within one board the file time minus the
    tick time is the same for every file, up to how late the file was
    written, so the median of it is compared between the boards.

    Parameters
    ----------
    ticks1, ticks2 : numpy.ndarray
        First absolute tick of each file of the two boards.
    mtimes1, mtimes2 : numpy.ndarray or None
        File times (s) of the same files.

    Returns
    -------
    float
        Seconds to add to board-2 times counted from its first file to
        put them on board 1's axis; 0 when the file times cannot tell, or
        put the two first files within a second of each other.
    """
    if mtimes1 is None or mtimes2 is None or len(ticks1) < 3:
        return 0.0
    since1 = (ticks1 - ticks1[0]) * (_ABS_TICK_PS / 1e12)
    since2 = (ticks2 - ticks2[0]) * (_ABS_TICK_PS / 1e12)
    # copied files carry their copy times; those say nothing
    if np.ptp(mtimes1) < 0.5 * np.ptp(since1) or np.ptp(mtimes2) < 0.5 * (
        np.ptp(since2)
    ):
        return 0.0
    shift = float(np.median(mtimes2 - since2) - np.median(mtimes1 - since1))
    return shift if abs(shift) > 1.0 else 0.0


def _peak_at_expected_delays(
    differences,
    expected,
    tolerance,
    bin_ps: float = _PEAK_BIN_PS,
    tests: int = 1,
    false_alarm=_PEAK_FALSE_ALARM,
):
    """Look for a coincidence peak at a few known delays only.

    The blind search looks over the whole window, up to a microsecond,
    and so has to clear the threshold of tens of thousands of bins. On
    the B7d #28/#29 lamp runs of 2026 it never did, while a matched
    filter at the delay the peak was known to sit at found it at z = 4-13
    (docs/full_sensor_notes.md). Testing only within 'tolerance' of each
    expected delay keeps the threshold to that of a few tens of bins.

    The statistic is the sum of a few neighbouring bins, which matches a
    peak a few bins wide better than the tallest single bin, measured
    from the mean of the bins away from every expected delay.

    Parameters
    ----------
    differences : numpy.ndarray
        Timestamp differences (ps) relative to a candidate offset, at
        least over the expected delays +- 'tolerance' plus
        '_EXPECTED_DELAY_SIDEBAND_PS' on either side.
    expected : sequence of float
        Delays (ps) the peak may sit at.
    tolerance : float
        Half-width (ps) of the range searched around each expected
        delay.
    bin_ps : float, optional
        Bin width (ps). The default is 100.
    tests : int, optional
        How many candidate offsets are tested this way in all; each is a
        chance to fire on noise. The default is 1.
    false_alarm : float, optional
        Probability the whole test may fire on background alone. The
        default is 1e-3.

    Returns
    -------
    dict
        'found' (bool), 'position' (ps, nan if not found), 'sigma' (ps),
        'statistic' and 'needed' (how far the best box stood above the
        background, and how far it had to), 'height' (counts in the best
        box) and 'in_peak' (counts in the peak with the accidentals
        under it taken off).
    """
    from scipy.stats import poisson

    expected = np.atleast_1d(np.asarray(expected, dtype=float))
    low = expected.min() - tolerance - _EXPECTED_DELAY_SIDEBAND_PS
    high = expected.max() + tolerance + _EXPECTED_DELAY_SIDEBAND_PS
    edges = np.arange(low, high + bin_ps / 2, bin_ps)
    counts = np.histogram(differences, bins=edges)[0].astype(float)
    centres = (edges[:-1] + edges[1:]) / 2
    distance = np.min(np.abs(centres[:, None] - expected[None, :]), axis=1)
    searched = distance <= tolerance
    away = distance > tolerance + 1e3
    mean = float(counts[away].mean()) if away.any() else float(
        np.median(counts)
    )

    box = _EXPECTED_DELAY_BOX_BINS
    summed = np.convolve(counts, np.ones(box), mode="same")
    level = max(box * mean, 1e-9)
    statistic = (summed - box * mean) / np.sqrt(max(box * mean, 1.0))
    positions = int(searched.sum())
    per_position = false_alarm / max(positions, 1) / max(int(tests), 1)
    needed = max(
        _significance_needed(max(positions, 1) * max(int(tests), 1),
                             false_alarm),
        (float(poisson.isf(per_position, level)) + 1.0 - box * mean)
        / np.sqrt(max(box * mean, 1.0)),
    )
    result = {
        "found": False,
        "position": float("nan"),
        "sigma": float("nan"),
        "statistic": 0.0,
        "needed": float(needed),
        "height": 0,
        "in_peak": 0.0,
    }
    if not positions:
        return result
    candidates = np.nonzero(searched)[0]
    best = int(candidates[np.argmax(statistic[candidates])])
    result["statistic"] = float(statistic[best])
    result["height"] = int(summed[best])
    if statistic[best] < needed or summed[best] < 8:
        return result

    # Where exactly, and how wide: the same moments '_peak_shape' takes
    # in the blind search, over a window a few peak widths wide
    near = differences - centres[best]
    near = near[np.abs(near) < 3e3]
    position, sigma, _, _, in_peak = _peak_shape(near, 3e3, bin_ps)
    # a coincidence peak is narrow; a rise without a width is not one
    if not np.isfinite(sigma):
        return result
    result.update(
        found=True,
        position=float(centres[best] + position),
        sigma=float(sigma),
        in_peak=float(in_peak),
    )
    return result


def _half_cycle_agreement(cycles1, cycles2_sorted, offset_ticks, increment):
    """Share of one file's cycles that the other board acquires along with.

    Each board opens its acquisition window in one half of its cycle,
    and picks that half anew at every file start. When the two boards
    pick opposite halves they acquire in turns and the file holds no
    coincidences. This is told from the absolute timestamps alone.

    Parameters
    ----------
    cycles1 : numpy.ndarray
        Cycle starts (ticks) of one board-1 file, counted from board 1's
        reference tick.
    cycles2_sorted : numpy.ndarray
        Cycle starts (ticks) of the board-2 files around it, counted from
        board 2's reference tick, sorted.
    offset_ticks : float
        Board-to-board offset in the same frame (ticks): a board-1 tick
        't' is board-2 tick 't + offset_ticks'.
    increment : int
        Ticks per acquisition cycle.

    Returns
    -------
    same : float
        Share of the cycles whose board-2 partner starts in the same
        half of the cycle.
    opposite : float
        Share whose partner starts in the other half.
    """
    if cycles1.size == 0 or cycles2_sorted.size == 0:
        return 0.0, 0.0
    mapped = cycles1.astype(np.float64) + offset_ticks
    index = np.searchsorted(cycles2_sorted, mapped)
    before = cycles2_sorted[np.clip(index - 1, 0, cycles2_sorted.size - 1)]
    after = cycles2_sorted[np.clip(index, 0, cycles2_sorted.size - 1)]
    nearest = np.where(
        np.abs(after - mapped) < np.abs(before - mapped), after, before
    )
    apart = np.abs(nearest - mapped)
    has_partner = apart < increment
    same = has_partner & (apart < increment / 4.0)
    return float(same.mean()), float((has_partner & ~same).mean())


def _load_offsets_file(offsets_file):
    """Blocks located by an earlier run, keyed by their files.

    Parameters
    ----------
    offsets_file : str
        Path to a '..._offsets.json' written by
        'calculate_and_save_timestamp_differences_full_sensor_alt_clean'.

    Returns
    -------
    dict
        Maps (first and last file of board 1, first and last file of
        board 2) to the saved description of that block.
    """
    with open(offsets_file, encoding="utf-8") as handle:
        saved = json.load(handle)
    return {
        tuple(block["files_key"]): block for block in saved.get("blocks", [])
    }


def _is_confirmed(offset_from: str) -> bool:
    """Whether an offset came from a peak rather than the pair density."""
    return "pair density" not in str(offset_from)


def calculate_and_save_timestamp_differences_full_sensor_alt_clean(
    path,
    pixels: list,
    rewrite: bool,
    daughterboard_number: str,
    motherboard_number1: str,
    motherboard_number2: str,
    firmware_version: str,
    timestamps: int = None,
    delta_window: float = 50e3,
    include_offset: bool = False,
    apply_calibration: bool = True,
    scan_window: float = None,
    offset_files: int = None,
    centre_on_peak: bool = True,
    peak_bin_ps: float = _PEAK_BIN_PS,
    offset_candidates: int = _OFFSET_SEARCH_CANDIDATES,
    expected_delays_ps=None,
    expected_delay_tolerance_ps: float = 1e3,
    offsets_file: str = None,
    skip_opposite_files: bool = False,
):
    """Calculate and save cross-board timestamp differences to '.feather'.

    Unpacks data from both sensor halves/both FPGAs, finds the constant
    board-to-board offset automatically from the absolute timestamps,
    calculates timestamp differences for the requested pixels around
    that offset, and saves them into a '.feather' table. Works with
    firmware versions "2212s" and "2212b".

    The offset search is independent of what the caller wants saved: it
    runs at a ladder of tolerances of its own. The peak test bins at a
    fixed width in ps, asks the peak to have a measurable width, and
    sets its threshold from the false-alarm probability of the whole
    test rather than from a flat number of sigma. The differences are
    saved relative to the peak, so that a peak found at all lands at
    zero whatever window was asked for. There is no way to pass in an
    offset from an earlier measurement: the counters restart whenever an
    FPGA is configured, so an offset from an earlier acquisition is
    never the offset of this one.

    Every stretch of a run is located before any of it is saved. A
    stretch whose offset came from the pair density rather than from a
    peak has its differences centred on a guess; on its own that is a
    null measurement and worth keeping, but in the same '.feather' as a
    stretch that does have a peak it is only dilution, and nothing can
    separate the two afterwards. Those stretches are therefore left out
    whenever at least one other stretch was confirmed, and the message
    says which and why.

    The differences are saved data file by data file into numbered
    '.feather' files ('..._0.feather', '..._1.feather', and so on), so
    that data are not lost in the case of failure close to the end; the
    numbered files are streamed into a single '{out_file_name}.feather'
    at the end and removed.

    The two boards are assumed to share a common external clock but NOT
    a common trigger (CLK_IN/J11 only). Each FPGA then has its own
    free-running 133.333 MHz absolute-timestamp counter (7.5 ns per
    tick) that starts at an arbitrary power-up moment, so the boards are
    related by a single large constant offset (Delta_epoch):

        T_right(event) - T_left(event) = Delta_epoch   (constant)

    A counter runs free only from the moment its FPGA was configured, so
    Delta_epoch is constant within one acquisition and unrelated between
    two. Pausing an acquisition does not restart the counters, but
    configuring the boards again does, and the run is split into
    stretches accordingly - a wall-clock gap in the file times is not by
    itself a new stretch. Each stretch gets its own offset; with
    'centre_on_peak' every stretch's differences are saved relative to
    its own peak, so they can be histogrammed together.

    Within a stretch the offset is located block by block (added
    2026-12, work in progress - see docs/full_sensor_notes.md). The
    offset is a whole number of half-cycles plus the difference of the
    two boards' places on the half-cycle grid, and on real data that
    place does not wander: it sits still to the tick and jumps, by 23 or
    25 ticks on the B7d #28/#29 runs, after a pause in the acquisition.
    The coincidence peak jumps with it - by the jump minus one 2.5 ns
    step - so one offset for the whole stretch splits the peak in two.
    A stretch is therefore cut wherever either board's grid moves, and
    every block gets its own offset, search and entry in 'segments'.

    The residual delay between the boards' photon times - where the
    peak sits relative to the grid offset - has so far taken only three
    values on #28/#29, 2.5 ns (one TDC clock period) apart. Passing them
    as 'expected_delays_ps' tests those few places first, where a weak
    lamp peak clears a far lower threshold than over a blind window; the
    blind search runs if they hold nothing. Every run writes what it
    located into '<name>_offsets.json' next to the '.feather', and
    'offsets_file' takes that file back, so further pixel sets of the
    same run skip the search and use the offsets of the strongest line.

    Every photon time is worked out relative to the first cycle of its
    own stretch. The counter has been running since the FPGA was
    configured, so a run started an hour into that sits at 5e15 ps,
    where a float64 holds whole picoseconds and no more, and one
    started three hours in sits where it holds two of them; taking the
    first tick off keeps the fine part of every timestamp from being
    rounded away.

    Absolute timestamps are required: each data file must have been
    collected with 'acqTimestamps' enabled in the LinoSPAD2 GUI, which
    adds a two-word header per acquisition cycle. That header is also
    what fixes 'timestamps', so it need not be given.

    The two halves are addressed differently, and the order the boards
    are given in is what tells them apart. The first motherboard is
    taken to be the one whose pixel addressing needs no correcting: its
    pixels are used exactly as they are given. The second one is taken
    to be the board mounted on side '23', which reads its half out
    backwards, so the address correction for it is applied here, on top
    of mapping the full-sensor indices onto that board. There is
    therefore no 'correct_pix_address' switch: give the normally
    addressed board as 'motherboard_number1' and the board that needs
    correcting as 'motherboard_number2', and correct neither list
    beforehand. Everything indexed per pixel - the TDC calibration
    matrix and the offset calibration array - is then indexed with the
    corrected, FPGA-side address of its own board, exactly as in the
    single-board functions.

    Parameters
    ----------
    path : str
        Path to where two folders with data from both motherboards are.
        The folders should be named after the motherboards.
    pixels : list
        Either a list of two pixels (one from each sensor half) or a
        list of two lists of pixels, [[left, ...], [right, ...]]. Pixels
        of the first (left) half are given as their own board addresses
        them, 0..255, and are used as they are. Pixels of the second
        (right) half are given as full-sensor indices, 256..511, and are
        mapped onto their own board's addressing here - do not correct
        them beforehand.
    rewrite : bool
        Switch for rewriting the '.feather' file if it already exists.
        Used as a safeguard to avoid unwanted overwriting.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number1 : str
        First LinoSPAD2 motherboard (FPGA) number, including the '#'.
        Corresponds to the left sensor half. Must be the board whose
        pixel addressing needs no correcting, as its pixels are used as
        given.
    motherboard_number2 : str
        Second LinoSPAD2 motherboard (FPGA) number, including the '#'.
        Corresponds to the right sensor half. Must be the board mounted
        on side '23', as the address correction for it is applied here.
    firmware_version : str
        LinoSPAD2 firmware version. Versions "2212s" (skip) and "2212b"
        (block) are recognized.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel. The
        default is None, in which case it is read off the size of the
        data files, which fixes it whenever absolute timestamps are
        present. A value that does not fit that size is refused: a wrong
        one unpacks the data into nonsense rather than failing.
    delta_window : float, optional
        Half-width of the window (in ps) within which timestamp
        differences are kept, around the coincidence peak if one was
        found and around the located offset otherwise. It no longer has
        any part in finding the offset, so it can be set from what the
        histogram is wanted for and nothing else. The default is 50e3
        (50 ns).
    include_offset : bool, optional
        Switch for applying offset calibration. Requires an
        'Offset_{daughterboard}_{motherboard}_{firmware}.npy' file for
        each of the two boards in 'params/calibration_data', each array
        indexed by its own board's FPGA-side pixel address. Applied only
        together with the TDC calibration, so it is ignored when
        'apply_calibration' is 'False'. Without it the peak of every
        pixel pair sits at its own per-pixel delay, several ns apart
        from the next pair's, and pairs cannot be merged into one peak.
        The default is False.
    apply_calibration : bool, optional
        Switch for applying TDC calibration. If set to 'True' while
        'include_offset' is 'False', only the TDC calibration is
        applied. The default is True.
    scan_window : float, optional
        Half-width (in ps) of the window used while locating the
        board-to-board offset, as an explicit override. The default is
        None, in which case a ladder of tolerances is tried in turn,
        tightest first, and the first one that turns up a coincidence
        peak is taken. A tight window holds fewer accidental pairs and
        so finds the offset most surely when it is wide enough to hold
        it; how wide that is depends on the physical part of the offset
        - cable lengths, and whatever the offset calibration leaves
        behind - which is tens to hundreds of ns and is not known before
        the measurement. Capped at 'delta_window', since a peak outside
        the saved window could not be verified.
    offset_files : int, optional
        Upper limit on the number of files from each board pooled for
        locating the board-to-board offset. The default is None, in
        which case as many files are pooled as fit the memory and work
        budgets - typically the whole stretch for a weak signal, fewer
        for a strong one, since every pair of photons of the two boards
        is considered. Set it only to make the search cheaper; a low
        coincidence rate needs all the files it can get.
    centre_on_peak : bool, optional
        Switch for saving the differences relative to the coincidence
        peak rather than to the located offset. With it the peak lands
        at zero, so no window can clip it and the stretches of a run can
        be histogrammed together; the offset itself is in
        'refined_epoch_ps'. Ignored for a stretch with no peak to centre
        on. The default is True.
    peak_bin_ps : float, optional
        Bin width (in ps) used when testing a candidate offset for a
        coincidence peak. Should be of the order of the width of the
        peak. The default is 100 ps.
    offset_candidates : int, optional
        How many of the most populated half-cycle lags are tested for a
        coincidence peak. The number of lags a run can support is its
        length divided by the half-cycle - hundreds of thousands for a
        run of a few minutes - so with a weak signal the true lag need
        not be the most populated one, and raising this is the thing to
        try when a measurement that should have a peak finds none. Every
        extra candidate costs one pass over the pooled photons. The
        default is 5.
    expected_delays_ps : sequence of float, optional
        Delays (in ps) the coincidence peak is expected at, relative to
        the grid offset (phase plus whole half-cycles). They are tested
        first, within +-'expected_delay_tolerance_ps' each, at the
        'offset_candidates' most populated half-cycle lags - the most
        populated one with half of the false-alarm budget, the others
        sharing the rest; a peak found there is reported with
        'offset_from' "expected delay" and counts as confirmed. The blind search runs only if none is found. On
        B7d #28/#29 the peak has been seen at -47.4e3, -44.8e3 and
        -42.3e3 ps (docs/full_sensor_notes.md); other boards, cables or
        offset calibrations need their own values. The default is None,
        in which case only the blind search runs.
    expected_delay_tolerance_ps : float, optional
        Half-width (in ps) of the range searched around each expected
        delay. Per-pixel delays shift the peak by a few hundred ps, so
        the default of 1e3 leaves room for them.
    offsets_file : str, optional
        Path to the '<name>_offsets.json' an earlier run on the same data
        files wrote. Blocks made of the same files take their offset from
        it and skip the search: the offset belongs to the acquisition,
        not to the pixels, so the strongest line can locate it for the
        weaker ones. The peak of another line can sit a few hundred ps
        from that of the line that located it, so with 'centre_on_peak'
        it lands near zero rather than at it. Blocks not in the file are
        searched as usual. The default is None.
    skip_opposite_files : bool, optional
        Skip the files of the first board during which the second board
        acquired in the other half of its cycle, told from the absolute
        timestamps alone. They hold no coincidences, only accidentals at
        the edges of the windows, so skipping them saves unpacking them
        and changes the peak only by leaving out their accidentals.
        Assumes both boards acquire during the same part of their cycle.
        The default is False.

    Returns
    -------
    dict
        Dictionary describing the located alignment, with the keys:
        'feather' (path to the saved combined file), 'timestamps' (the
        value used), 'cycle_ps' (length of one acquisition cycle),
        'segments' (one entry per stretch of the run, each with its own
        offset and the keys below), 'cycle_lag_N' (the integer
        half-cycle lag that aligns the boards), 'delta_epoch_ps' and
        'delta_epoch_s' (the offset the search settled on),
        'refined_epoch_ps' (that offset plus the position of the
        coincidence peak, so the board-to-board offset to within the
        width of the peak), 'peak_offset_ps' (how far the peak sat from
        the located offset), 'peak_sigma_ps' (width of the peak),
        'peak_significance' and 'peak_counts' (how much it stood out and
        how many differences it holds), 'saved_centre_ps' (the offset
        the differences were saved around, which is 'refined_epoch_ps'
        when they were centred on the peak), 'centred_on_peak',
        'search_window_ps' (the tolerance the offset was found at),
        'phase_wander_ps' (how far the two boards' acquisition starts
        wander around the half-cycle grid, which is what the offset is
        uncertain by when no peak was found), 'offset_from' (whether the
        offset came from a coincidence peak or from the pair density),
        'start_delay_ps' (how far apart the two acquisitions were
        started), 'file_drift' (how many files the two acquisitions
        drift apart over the run), and 'pair_counts' (number of
        differences saved per pixel pair). Every entry of 'segments' is
        one block of constant grid residue and also holds 'stretch' and
        'block' (which one it is), 'grid_residue1_ticks' and
        'grid_residue2_ticks' (where each board's acquisition starts sit
        on the half-cycle grid), 'files_same_half', 'files_opposite_half'
        and 'files_without_partner' (how the files of the first board
        shared their cycles with the second board) and 'acquiring_together'
        (the share of all its cycles that had a partner in the same
        half-cycle). 'offsets_file' is the path of the
        '<name>_offsets.json' written next to the '.feather'.

    Raises
    ------
    TypeError
        If 'pixels' is not a list, 'firmware_version' is not a string,
        'rewrite' is not a boolean, or 'daughterboard_number' is not a
        string.
    FileNotFoundError
        If data from either motherboard, or the calibration data, were
        not found.
    ValueError
        If a data file does not contain absolute timestamps, or if
        'timestamps' does not fit the size of the data files.
    RuntimeError
        If no stretch of files with a usable absolute-timestamp timeline
        was found, if the per-cycle tick increment cannot be found, if
        the requested pixels contain no photons, or if no stretch
        yielded a board-to-board offset.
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
        raise TypeError("'daughterboard_number' should be string")

    # Define matrix of pixel coordinates, where rows are numbers of TDCs
    # and columns are the pixels that connected to these TDCs
    pixel_coordinates = _pixel_coordinates(firmware_version)

    # Collect data files from both boards. The file names carry a
    # counter the GUI restarts, so sorting by name is not the same as
    # sorting by the time of acquisition - which is why the stretches of
    # the run are worked out from the absolute timestamps rather than
    # from the order the files come in. Sorting by name is kept because
    # the '.feather' name is reconstructed from it by the fit functions.
    files_all1 = utils.data_files(os.path.join(path, motherboard_number1))
    files_all2 = utils.data_files(os.path.join(path, motherboard_number2))
    out_file_name = utils.full_sensor_output_name(
        path, motherboard_number1, motherboard_number2
    )

    timestamps = _resolve_timestamps(files_all1, files_all2, timestamps)

    # An existing result is kept until this run has made a new one: it
    # is replaced only when the numbered files are combined at the end,
    # so a run that fails on the way leaves it as it was
    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )
    if os.path.isfile(feather_file):
        if not rewrite:
            raise FileExistsError(
                f"{feather_file} already exists and 'rewrite' is False."
            )
        print(
            f"\n! ! ! {out_file_name}.feather already exists and will be "
            "replaced once this run has finished ! ! !\n"
        )

    # Normalize pixel input: accept [p1, p2] or [[p1a, ...], [p2a, ...]]
    if isinstance(pixels[0], list):
        pixels_left = list(dict.fromkeys(pixels[0]))
        pixels_right = list(dict.fromkeys(pixels[1]))
    else:
        pixels_left = [pixels[0]]
        pixels_right = [pixels[1]]

    # A wrong pixel number would only fail deep in the run, or not at all
    def _is_pixel(value):
        return isinstance(value, (int, np.integer)) and not isinstance(
            value, bool
        )

    bad_left = [p for p in pixels_left if not _is_pixel(p) or not 0 <= p < 256]
    bad_right = [
        p for p in pixels_right if not _is_pixel(p) or not 256 <= p < 512
    ]
    if bad_left or bad_right:
        raise ValueError(
            "Pixels of the left half should be 0..255 and pixels of the "
            f"right half 256..511; got {bad_left} on the left and "
            f"{bad_right} on the right."
        )

    # Offsets located by an earlier run on the same files, read before
    # anything heavy so that a wrong path fails at once
    reuse_blocks = {}
    if offsets_file is not None:
        reuse_blocks = _load_offsets_file(offsets_file)
        print(
            f"\nOffsets of {len(reuse_blocks)} block(s) read from "
            f"{offsets_file}; blocks made of the same files skip the search"
        )

    # Numbered '.feather' files are intermediate steps that a finished
    # run combines and removes; any left over belong to an aborted run
    # of the same data and would show up as duplicates
    _remove_numbered_feather_files(
        os.path.join(path, "delta_ts_data"), out_file_name
    )

    # Second-board raw pixel for each requested full-sensor right pixel
    pix_right_remapped = {
        p: _remap_full_sensor_pixel(p) for p in pixels_right
    }
    raw_pixels_right = list(dict.fromkeys(pix_right_remapped.values()))

    # Load calibration data once before unpacking
    calib1 = calib2 = offset1 = offset2 = None
    if apply_calibration:
        path_calibration_data = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "params",
            "calibration_data",
        )
        try:
            if include_offset:
                calib1, offset1 = cb.load_calibration_data(
                    path_calibration_data,
                    daughterboard_number,
                    motherboard_number1,
                    firmware_version,
                    include_offset,
                )
                calib2, offset2 = cb.load_calibration_data(
                    path_calibration_data,
                    daughterboard_number,
                    motherboard_number2,
                    firmware_version,
                    include_offset,
                )
            else:
                calib1 = cb.load_calibration_data(
                    path_calibration_data,
                    daughterboard_number,
                    motherboard_number1,
                    firmware_version,
                    include_offset,
                )
                calib2 = cb.load_calibration_data(
                    path_calibration_data,
                    daughterboard_number,
                    motherboard_number2,
                    firmware_version,
                    include_offset,
                )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "No .csv file with the calibration data was found. "
                "Check the path or run the calibration."
            ) from exc

    # Survey the whole run without unpacking a single photon: the first
    # two words of every acquisition cycle hold the absolute timestamp,
    # so the tick range of every file is read straight from the headers.
    first_ticks1, last_ticks1, increment, reasons1 = _file_tick_ranges(
        files_all1, timestamps, desc=f"Reading ticks {motherboard_number1}"
    )
    first_ticks2, last_ticks2, increment2, reasons2 = _file_tick_ranges(
        files_all2, timestamps, desc=f"Reading ticks {motherboard_number2}"
    )
    if increment is None:
        increment = increment2
    if increment is None:
        raise RuntimeError(
            "The per-cycle absolute-tick increment could not be found: "
            "no data file holds more than one acquisition cycle."
        )
    cycle_ps = float(increment) * _ABS_TICK_PS
    print(
        f"\nOne acquisition cycle is {increment} ticks = "
        f"{cycle_ps / 1e9:.7f} ms"
    )

    # Split each board's files into the acquisitions they came from
    mtimes1 = np.array([os.path.getmtime(f) for f in files_all1])
    mtimes2 = np.array([os.path.getmtime(f) for f in files_all2])
    segments1, left_out1 = _acquisition_segments(
        first_ticks1, last_ticks1, reasons1, mtimes1,
        _name_blocks(files_all1),
    )
    segments2, left_out2 = _acquisition_segments(
        first_ticks2, last_ticks2, reasons2, mtimes2,
        _name_blocks(files_all2),
    )

    for (
        board,
        files_board,
        segments,
        left_out,
        ticks_first,
        ticks_last,
        reasons,
    ) in (
        (
            motherboard_number1,
            files_all1,
            segments1,
            left_out1,
            first_ticks1,
            last_ticks1,
            reasons1,
        ),
        (
            motherboard_number2,
            files_all2,
            segments2,
            left_out2,
            first_ticks2,
            last_ticks2,
            reasons2,
        ),
    ):
        if len(segments) > 1:
            print(
                f"\nThe files of {board} come from {len(segments)} separate "
                "acquisitions, each with its own absolute-timestamp counter; "
                "each is reduced on its own timeline"
            )
        for number, part in enumerate(segments):
            duration = (
                float(ticks_last[part[-1]] - ticks_first[part[0]])
                * _ABS_TICK_PS
                / 1e12
            )
            print(
                f"    {board} stretch {number + 1}: {part.size} files, "
                f"{os.path.basename(files_board[part[0]])} ... "
                f"{os.path.basename(files_board[part[-1]])}, "
                f"{duration:.1f} s of counter time"
            )
        if left_out.size:
            print(
                f"\n! ! ! {left_out.size} of {len(files_board)} files of "
                f"{board} break the absolute-timestamp timeline and are "
                "skipped ! ! !"
            )
            for number in left_out[:10]:
                reason = reasons[number] or (
                    "its counter fits no stretch of the run"
                )
                print(
                    f"    {os.path.basename(files_board[number])} "
                    f"(ticks {ticks_first[number]}...{ticks_last[number]}): "
                    f"{reason}"
                )
            if left_out.size > 10:
                print(f"    ... and {left_out.size - 10} more")
            if left_out.size > 0.1 * len(files_board):
                print(
                    "    This is more than a tenth of the run - check the "
                    "data before trusting the result."
                )

    if not segments1 or not segments2:
        empty = (
            motherboard_number1 if not segments1 else motherboard_number2
        )
        raise RuntimeError(
            "No stretch of files with a usable absolute-timestamp "
            f"timeline was found on {empty}."
        )

    # The two boards' counters have different origins, so their
    # stretches are paired by the time their files were written, which
    # both boards share. Their lengths are compared as a check, since a
    # stretch of one board paired with the wrong stretch of the other
    # would simply find no coincidences.
    segment_pairs = _pair_segments(segments1, mtimes1, segments2, mtimes2)
    if len(segment_pairs) < max(len(segments1), len(segments2)):
        print(
            f"\nWarning: {motherboard_number1} has {len(segments1)} "
            f"stretch(es) and {motherboard_number2} has {len(segments2)}; "
            f"{len(segment_pairs)} pair(s) were matched by the time their "
            "files were written, and the rest are left out."
        )
    for number, (part1, part2) in enumerate(segment_pairs):
        span1 = (
            float(last_ticks1[part1[-1]] - first_ticks1[part1[0]])
            * _ABS_TICK_PS
            / 1e12
        )
        span2 = (
            float(last_ticks2[part2[-1]] - first_ticks2[part2[0]])
            * _ABS_TICK_PS
            / 1e12
        )
        if abs(span1 - span2) > 0.5 * max(span1, span2, 1e-9):
            print(
                f"\nWarning: stretch {number + 1} covers {span1:.0f} s on "
                f"{motherboard_number1} but {span2:.0f} s on "
                f"{motherboard_number2}; they may not be the same "
                "acquisition."
            )

    # Cut every stretch where either board's place on the half-cycle grid
    # moves: the offset, and the coincidence peak with it, moves there
    # too (see '_grid_blocks'). Each block is located and saved on its
    # own, as the stretches were before.
    keys1_all = _grid_keys(first_ticks1, increment)
    keys2_all = _grid_keys(first_ticks2, increment)
    block_pairs = []
    for number, (part1, part2) in enumerate(segment_pairs):
        shift_s = _frame_shift_s(
            first_ticks1[part1],
            mtimes1[part1],
            first_ticks2[part2],
            mtimes2[part2],
        )
        # the middle of every file, counted from each board's first one
        times1 = (
            (first_ticks1[part1] + last_ticks1[part1]) / 2.0
            - first_ticks1[part1[0]]
        ) * _ABS_TICK_PS
        times2 = (
            (first_ticks2[part2] + last_ticks2[part2]) / 2.0
            - first_ticks2[part2[0]]
        ) * _ABS_TICK_PS + shift_s * 1e12
        file_ps = (
            float(np.median(last_ticks1[part1] - first_ticks1[part1]))
            * _ABS_TICK_PS
        )
        blocks = _grid_blocks(
            times1,
            keys1_all[part1],
            times2,
            keys2_all[part2],
            increment,
            merge_ps=file_ps / 2.0,
        )
        kept = [(b1, b2) for b1, b2 in blocks if b1.size and b2.size]
        if len(blocks) > 1:
            print(
                f"\nStretch {number + 1}: the half-cycle grid moves "
                f"{len(blocks) - 1} time(s), so it is located in "
                f"{len(kept)} block(s) of its own:"
            )
            for b1, b2 in blocks:
                if not (b1.size and b2.size):
                    alone = b1 if b1.size else b2
                    board = motherboard_number1 if b1.size else motherboard_number2
                    print(
                        f"    {alone.size} file(s) of {board} with no files "
                        "of the other board on the same grid are left out"
                    )
                    continue
                print(
                    f"    {os.path.basename(files_all1[part1[b1[0]]])} ... "
                    f"{os.path.basename(files_all1[part1[b1[-1]]])} "
                    f"({b1.size} files, grid residue "
                    f"{keys1_all[part1[b1[0]]] / 2:g} ticks) with "
                    f"{os.path.basename(files_all2[part2[b2[0]]])} ... "
                    f"{os.path.basename(files_all2[part2[b2[-1]]])} "
                    f"({b2.size} files, grid residue "
                    f"{keys2_all[part2[b2[0]]] / 2:g} ticks)"
                )
        for block_number, (b1, b2) in enumerate(kept):
            block_pairs.append(
                {
                    "stretch": number + 1,
                    "block": block_number + 1,
                    "part1": part1[b1],
                    "part2": part2[b2],
                }
            )

    delta_ts_path = os.path.join(path, "delta_ts_data")
    os.makedirs(delta_ts_path, exist_ok=True)

    # Feather file counter: the differences of every data file go into
    # their own numbered file, counting on across the stretches
    ft_file_number = 0
    pair_counts = {
        f"{pix_left},{pix_right}": 0
        for pix_left in pixels_left
        for pix_right in pixels_right
    }

    # The tolerances the offset search is tried at, tightest first. With
    # 'centre_on_peak' the saved window is centred on the peak, so the
    # search may look further out than 'delta_window'; without it the
    # differences are saved around the located offset, and a peak
    # further out than 'delta_window' would not be in them.
    cap = np.inf if centre_on_peak else float(delta_window)
    if scan_window is None:
        rungs = sorted(
            {min(float(window), cap) for window in _SEARCH_WINDOW_LADDER}
        )
    else:
        rungs = [min(float(scan_window), cap)]

    def locate_segment(
        files1, ticks1, ends1, files2, ticks2, ends2, reuse=None
    ):
        """Find the board-to-board offset of one stretch of the run.

        Nothing is written here. Every stretch is located before any is
        saved, because what to do with a stretch whose offset could not
        be confirmed depends on whether the others could: on its own it
        is a null measurement worth keeping, but next to a stretch with a
        peak it is a pile of accidentals at an unknown offset, and the
        two must not share a table.

        Parameters
        ----------
        files1, files2 : list
            The stretch's data files of the two boards, in acquisition
            order.
        ticks1, ends1 : numpy.ndarray
            First and last absolute tick of each of 'files1'.
        ticks2, ends2 : numpy.ndarray
            First and last absolute tick of each of 'files2'.
        reuse : dict, optional
            What an earlier run saved for the same files, from
            'offsets_file'. The default is None, in which case the
            offset is searched for.

        Returns
        -------
        dict or None
            Everything 'save_segment' needs, or None if no offset could
            be located at all.
        """
        # Every time below is relative to the first cycle of each
        # board's own stretch, so that a counter that has been running
        # for hours does not push the timestamps into the range where a
        # float64 cannot hold whole picoseconds any more.
        ref1 = int(ticks1[0])
        ref2 = int(ticks2[0])
        base_ps = (ref2 - ref1) * _ABS_TICK_PS

        # The counter steps by one full cycle each acquisition cycle,
        # and each board latches its acquisition starts on service
        # half-cycles of the shared clock, so the offset is a whole
        # number of half-cycles plus a fixed remainder. The remainder is
        # the difference of the two boards' acquisition starts, taken
        # file by file down the stretch. The difference itself drifts as
        # the two acquisitions slip apart, but it drifts in whole
        # half-cycles, which leaves the remainder steady - and a cycle
        # is an odd number of ticks, so the half-cycle is a half-integer
        # and rounding it down would smear the remainder by half a tick
        # for every half-cycle of that drift.
        step_ticks = increment / 2.0
        step_ps = step_ticks * _ABS_TICK_PS
        together = min(ticks1.size, ticks2.size)
        difference = (
            (ticks2[:together] - ref2) - (ticks1[:together] - ref1)
        ).astype(np.float64)
        remainder = np.mod(difference, step_ticks)
        # a median taken the way round the grid, so that remainders just
        # above zero do not average with ones just below the full step
        centred = np.mod(
            remainder - remainder[0] + step_ticks / 2, step_ticks
        )
        phase = float(
            np.mod(
                np.median(centred) - step_ticks / 2 + remainder[0],
                step_ticks,
            )
        )
        phase_ps = phase * _ABS_TICK_PS
        # How far the acquisition starts wander is how well they pin the
        # offset down to the half-cycle. A robust spread would hide the
        # wander, because it is a slow walk rather than scatter - the
        # two boards make their own acquisition period from their own
        # clock, and the periods differ by parts in ten million - so the
        # bulk range is taken instead.
        #
        # Note (2026-12, B7d #28/#29 with a shared clock): no slow walk
        # was seen. Each board's grid residue sat on one value to the
        # tick over 500 files, and moved only in whole jumps (23 and 25
        # ticks on 2026-12-21). The "wander" of a stretch was such a
        # jump - 86 250 ps reported for 2026-12-21 stretch 2 is half of
        # 23 ticks - and the median took the majority side of it. The
        # stretch is now cut at every jump before this point (see
        # '_grid_blocks'), so within a block the wander is that of the
        # tick itself. The bulk range is kept as the measure: a slow
        # walk on other hardware would still show in it.
        low_end, high_end = np.percentile(centred, [5, 95])
        wander = float(high_end - low_end) / 2.0 * _ABS_TICK_PS
        # even a steady phase is only known to the tick it was counted in
        phase_uncertainty_ps = max(wander, _ABS_TICK_PS / 2.0)

        # An offset located earlier for the same files is taken as it
        # is, once it is checked to sit on this block's grid
        reused_outcome = None
        if reuse is not None:
            saved_epoch = float(reuse["delta_epoch_stretch_ps"])
            off_grid = abs(
                (saved_epoch - phase_ps + step_ps / 2) % step_ps - step_ps / 2
            )
            if (
                int(reuse["ref1_tick"]) != ref1
                or int(reuse["ref2_tick"]) != ref2
                or off_grid > 2 * _ABS_TICK_PS
            ):
                print(
                    "\n    the saved offset of these files does not fit "
                    "their grid or their first ticks; searching instead"
                )
            else:
                reused_outcome = {
                    "cycle_lag_N": int(reuse["cycle_lag_N"]),
                    "delta_epoch_ps": saved_epoch,
                    "peak_offset_ps": float(reuse["peak_offset_ps"]),
                    "peak_sigma_ps": float(reuse["peak_sigma_ps"]),
                    "peak_significance": float(reuse["peak_significance"]),
                    "peak_counts": float(reuse["peak_counts"]),
                    "offset_from": (
                        f"{reuse['offset_from']} (reused from "
                        f"{os.path.basename(offsets_file)})"
                    ),
                    "search_window_ps": float(reuse["search_window_ps"]),
                }
                print(
                    "\n    offset taken from the earlier run: N = "
                    f"{reused_outcome['cycle_lag_N']}, found there from the "
                    f"{reuse['offset_from']}"
                )

        files_available = min(len(files1), len(files2))
        file_cap = files_available
        if offset_files is not None:
            file_cap = min(file_cap, max(int(offset_files), 1))

        def pool_the_beams(photon_cap, pair_budget, window):
            """Pool both boards' photons file by file, within budgets.

            The files of the two boards are unpacked one number at a
            time and their photons kept until a budget is reached: the
            memory one, since both pools are held at once and a long run
            holds hundreds of millions of photons, or the work one,
            since every pair of photons of the two boards is looked at.

            Parameters
            ----------
            photon_cap : float
                Upper limit on the photons kept per board.
            pair_budget : float
                Upper limit on the pairs the search would then look at.
            window : float
                Half-width (ps) the search will use. Kept for the
                report; the pool is bounded by 'photon_cap' alone, and
                the lag search is kept within 'pair_budget' by trimming
                the pool afterwards.

            Returns
            -------
            left, right : numpy.ndarray
                Pooled photon times of the two boards (ps), sorted.
            pooled : int
                Number of files of each board that went into them.
            """
            parts_left = []
            parts_right = []
            photons_left = 0
            photons_right = 0
            pooled = 0
            progress = tqdm(
                total=file_cap, desc="Pooling files for the offset search"
            )
            try:
                for file_number in range(file_cap):
                    per_file_left, _ = _unpack_board_file(
                        files1[file_number],
                        daughterboard_number,
                        motherboard_number1,
                        firmware_version,
                        timestamps,
                        pixels_left,
                        pixel_coordinates,
                        calib1,
                        offset1,
                        apply_calibration,
                        include_offset,
                        tick_ref=ref1,
                    )
                    per_file_right, _ = _unpack_board_file(
                        files2[file_number],
                        daughterboard_number,
                        motherboard_number2,
                        firmware_version,
                        timestamps,
                        raw_pixels_right,
                        pixel_coordinates,
                        calib2,
                        offset2,
                        apply_calibration,
                        include_offset,
                        tick_ref=ref2,
                    )
                    chunk_left = np.concatenate(
                        [per_file_left[p] for p in pixels_left]
                    )
                    chunk_right = np.concatenate(
                        [
                            per_file_right[pix_right_remapped[p]]
                            for p in pixels_right
                        ]
                    )
                    del per_file_left, per_file_right
                    parts_left.append(chunk_left)
                    parts_right.append(chunk_right)
                    photons_left += chunk_left.size
                    photons_right += chunk_right.size
                    pooled = file_number + 1
                    progress.update(1)
                    if (
                        photons_left >= photon_cap
                        or photons_right >= photon_cap
                    ):
                        break
                    # a pixel that stays dark is not worth the whole run
                    if pooled >= 20 and not (photons_left and photons_right):
                        break
            finally:
                progress.close()

            if not (photons_left and photons_right):
                dark = (
                    motherboard_number1
                    if not photons_left
                    else motherboard_number2
                )
                raise _DarkStretchError(
                    "No photons in the requested pixels of "
                    f"{dark} over the first {pooled} file(s)."
                )
            # concatenated and then sorted in place, so that the pool is
            # never held twice over
            left = np.concatenate(parts_left)
            parts_left.clear()
            left.sort()
            right = np.concatenate(parts_right)
            parts_right.clear()
            right.sort()
            return left, right, pooled

        def within_budget(left, right, window, pair_budget):
            """Cut both pools back so the lag search stays in budget.

            A wider tolerance makes every pooled photon cost more pairs,
            so the pool that a tight rung of the ladder can afford is
            more than a wide one can. Both pools are cut by the same
            share of their length, from the start, so that the photons
            kept still overlap in time and their partners are among the
            photons kept on the other board.
            """
            pairs = left.size * right.size * 2.0 * window / step_ps
            if pairs <= pair_budget:
                return left, right
            share = float(np.sqrt(pair_budget / pairs))
            keep_left = max(int(left.size * share), min(left.size, 1000))
            keep_right = max(int(right.size * share), min(right.size, 1000))
            return left[:keep_left], right[:keep_right]

        def test_expected_delays(pool_left, pool_right, pair_budget):
            """Look for the peak at 'expected_delays_ps' only.

            The half-cycle lags are counted with a tolerance that covers
            the expected delays, so the coincidences themselves add to
            the lag they belong to, and the most populated lags are then
            tested only within 'expected_delay_tolerance_ps' of each
            delay. That keeps the threshold to that of a few tens of
            bins instead of tens of thousands.

            The false-alarm budget of the test is not shared evenly
            between the lags: the most populated one, which the pair
            density has picked as the true lag in every block seen so
            far, gets half of it and the others share the other half.
            The order is fixed before any lag is tested, so the whole
            test still fires on background with probability at most
            '_PEAK_FALSE_ALARM' (a weighted Bonferroni split). Splitting
            evenly over five lags left the 2026-12-21 peak (files 1-200)
            at 4.7 sigma against 4.8 needed, while no other lag passed
            2.8.

            Parameters
            ----------
            pool_left, pool_right : numpy.ndarray
                Pooled photon times of the two boards (ps), sorted.
            pair_budget : float
                Upper limit on the pairs the lag count looks at.

            Returns
            -------
            dict or None
                The outcome, as the blind search would give it, or None
                if no lag has a peak at any expected delay.
            """
            expected = np.atleast_1d(
                np.asarray(expected_delays_ps, dtype=float)
            )
            centre = float(expected.mean())
            half = float(
                np.ptp(expected) / 2
                + expected_delay_tolerance_ps
                + _EXPECTED_DELAY_SIDEBAND_PS
            )
            left, right = within_budget(pool_left, pool_right, half, pair_budget)
            counts, lag_low = _locate_cycle_lag(
                left,
                right,
                phase_ps + centre,
                step_ps,
                half,
                _OFFSET_SEARCH_PAIRS_PER_BLOCK,
            )
            background = _local_background(counts)
            significance = (counts - background) / np.sqrt(
                np.maximum(background, 1.0)
            )
            order = [
                int(lag)
                for lag in np.argsort(significance)[::-1][
                    : 4 * max(int(offset_candidates), 1)
                ]
                if counts[int(lag)] >= 10
            ][: max(int(offset_candidates), 1)]
            print(
                "\n  testing the expected delays "
                f"{', '.join(f'{d / 1e3:+.2f}' for d in expected)} ns "
                f"(+-{expected_delay_tolerance_ps / 1e3:.2f} ns each) at the "
                f"{len(order)} most populated lag(s)"
            )
            for rank, lag in enumerate(order):
                if len(order) == 1:
                    share = 1.0
                elif rank == 0:
                    share = 0.5
                else:
                    share = 0.5 / (len(order) - 1)
                epoch = phase_ps + (lag_low + lag) * step_ps
                differences = (
                    _gather_within_window(
                        pool_left,
                        pool_right,
                        epoch + centre,
                        half,
                        max_pairs=_PEAK_TEST_PAIR_LIMIT,
                    )
                    + centre
                )
                test = _peak_at_expected_delays(
                    differences,
                    expected,
                    expected_delay_tolerance_ps,
                    peak_bin_ps,
                    false_alarm=_PEAK_FALSE_ALARM * share,
                )
                where = (
                    f" at {test['position'] / 1e3:+.3f} ns, sigma "
                    f"{test['sigma']:.0f} ps"
                    if test["found"]
                    else ""
                )
                print(
                    f"    N={lag_low + lag}: {counts[lag]} pairs; best "
                    f"{_EXPECTED_DELAY_BOX_BINS}-bin box "
                    f"{test['statistic']:.1f} sigma above the background "
                    f"(needs {test['needed']:.1f}){where}"
                )
                if test["found"]:
                    return {
                        "cycle_lag_N": int(lag_low + lag),
                        "delta_epoch_ps": float(epoch),
                        "peak_offset_ps": float(test["position"]),
                        "peak_sigma_ps": float(test["sigma"]),
                        "peak_significance": float(test["statistic"]),
                        "peak_counts": float(test["in_peak"]),
                        "offset_from": "expected delay",
                        "search_window_ps": half,
                    }
            print("    no peak at the expected delays; the blind search follows")
            return None

        # an offset taken from 'offsets_file' needs no search at all
        outcome = reused_outcome
        fallback = None
        left_pool = right_pool = None
        number_of_files = 0
        photon_cap = _OFFSET_SEARCH_PHOTON_BUDGET
        pair_budget = _OFFSET_SEARCH_PAIR_BUDGET

        while outcome is None:
            print(
                "\n> > > Locating the board-to-board offset from the files "
                f"of this stretch, up to {photon_cap:.0f} photons per board "
                "< < <"
            )
            left_pool, right_pool, number_of_files = pool_the_beams(
                photon_cap, pair_budget, rungs[0]
            )
            print(
                f"    {left_pool.size} and {right_pool.size} photons from "
                f"{number_of_files} of the {files_available} files of each "
                "board"
            )

            # What the saved window will cost, from the rates just
            # measured. Accidental pairs are the product of the two
            # rates and the window, so a wide window on a bright run
            # writes them by the hundred million - and every one of
            # them has to be written, read back and histogrammed.
            pooled_span_s = (
                float(ends1[number_of_files - 1] - ticks1[0])
                * _ABS_TICK_PS
                / 1e12
            )
            stretch_s = float(ends1[-1] - ticks1[0]) * _ABS_TICK_PS / 1e12
            if pooled_span_s > 0:
                rate_left = left_pool.size / pooled_span_s
                rate_right = right_pool.size / pooled_span_s
                expected = (
                    rate_left
                    * rate_right
                    * 2.0
                    * delta_window
                    / 1e12
                    * stretch_s
                )
                print(
                    f"    singles {rate_left / 1e3:.1f} and "
                    f"{rate_right / 1e3:.1f} kHz over the requested pixels, "
                    f"so a +-{delta_window / 1e3:.0f} ns window over "
                    f"{stretch_s / 60:.0f} min holds about "
                    f"{expected:.3g} accidental pairs"
                )
                if expected > 1e8:
                    print(
                        "    - that is more than a hundred million "
                        "differences to write and read back, several GB of "
                        "'.feather'. A narrower 'delta_window' costs the "
                        "search nothing now that it has a tolerance of its "
                        "own."
                    )

            # The photons themselves say where the two boards' cycles
            # sit relative to one another, whatever the file headers
            # say. It is only good to about a microsecond, but it
            # catches a header-based offset that is wrong outright -
            # which happens when the two lists of files do not cover
            # the same stretch of the run.
            from_photons, _ = _sub_cycle_offset(
                left_pool, right_pool, 2.0 * step_ps
            )
            if np.isfinite(from_photons):
                apart = abs(
                    (phase_ps - from_photons + step_ps / 2) % step_ps
                    - step_ps / 2
                )
                # Two gates half a cycle wide correlate into a
                # triangle that is very flat at its apex, so a few per
                # cent of the half-cycle is as close as this gets -
                # measured at 5% on data whose offset was then found
                # without trouble. Only a grossly wrong offset is worth
                # reporting; anything tighter cries wolf.
                if apart > 0.1 * step_ps:
                    print(
                        "\nWarning: the acquisition starts put the offset "
                        f"at {phase_ps / 1e9:.6f} ms within the half-cycle, "
                        "but the photons' own acquisition pattern puts it "
                        f"{apart / 1e6:.1f} us away from that. The two "
                        "boards' files may not cover the same stretch of "
                        "the run, and the offset may be wrong."
                    )

            # the expected delays first: a weak peak clears the threshold
            # of a few places far more easily than that of a whole window
            ladder = rungs
            if expected_delays_ps is not None:
                outcome = test_expected_delays(
                    left_pool, right_pool, pair_budget
                )
                if outcome is not None:
                    break
                # A weak peak at an expected delay needs every file of
                # the block more than a blind search over the part pooled
                # so far, which costs far more: the pool is grown first,
                # and the blind search runs once it is complete.
                if (
                    number_of_files < file_cap
                    and photon_cap < _OFFSET_SEARCH_PHOTON_MAX
                ):
                    print(
                        "    - more files are pooled before the blind "
                        "search is tried"
                    )
                    ladder = []

            for window in ladder:
                left, right = within_budget(
                    left_pool, right_pool, window, pair_budget
                )
                pairs = left.size * right.size * 2.0 * window / step_ps
                print(
                    f"\n  tolerance +-{window / 1e3:.2f} ns: "
                    f"{left.size} x {right.size} photons, "
                    f"{pairs:.0f} pairs to look at"
                )
                counts, lag_low = _locate_cycle_lag(
                    left,
                    right,
                    phase_ps,
                    step_ps,
                    window,
                    _OFFSET_SEARCH_PAIRS_PER_BLOCK,
                )
                background = _local_background(counts)
                significance = (counts - background) / np.sqrt(
                    np.maximum(background, 1.0)
                )
                near_background = _local_background(counts, half_width=5)

                # The most populated lag is not always the true one, so
                # the best few are checked in turn. At the true offset
                # the differences pile up in a narrow peak - but a
                # measurement can be a null, with the boards correctly
                # aligned and no coincidences to show for it, so a lag
                # without a peak is kept as a fallback when the pairs
                # single it out sharply. What must be ruled out is a lag
                # that merely lines up two stretches of data that do not
                # overlap in time, and that shows as a broad hump of
                # lags rather than one lag.
                #
                # The threshold is set from how often the test may fire
                # on background alone rather than from a flat number of
                # sigma: the peak is looked for in every bin at once, so
                # the tallest of them stands further up by chance the
                # more bins there are, and a flat 5 sigma is therefore a
                # different test at every window width.
                searched_bins = max(round(2.0 * window / peak_bin_ps), 8)
                tests_in_search = len(rungs) * max(int(offset_candidates), 1)
                looked_at = 0
                for best in np.argsort(significance)[::-1][
                    : max(int(offset_candidates), 1)
                ]:
                    best = int(best)
                    if significance[best] < 5 or counts[best] < 10:
                        break
                    looked_at += 1
                    candidate_epoch_ps = (
                        phase_ps + (lag_low + best) * step_ps
                    )
                    (
                        position,
                        peak_width_ps,
                        stands_out,
                        peak_height,
                        peak_counts,
                        (median_bin, mean_bin),
                    ) = _peak_shape(
                        _gather_within_window(
                            left_pool,
                            right_pool,
                            candidate_epoch_ps,
                            window,
                            max_pairs=_PEAK_TEST_PAIR_LIMIT,
                        ),
                        window,
                        peak_bin_ps,
                        with_background=True,
                    )
                    # The Gaussian threshold, and above it the exact
                    # Poisson one, which matters at low counts per bin
                    needed = max(
                        _significance_needed(
                            searched_bins * tests_in_search
                        ),
                        _significance_needed_poisson(
                            median_bin,
                            mean_bin,
                            searched_bins,
                            tests_in_search,
                        ),
                    )
                    print(
                        f"    N={lag_low + best}: {counts[best]} pairs "
                        f"(background ~{background[best]:.0f}, "
                        f"{significance[best]:.0f} sigma above it)"
                    )
                    if np.isfinite(position):
                        print(
                            f"      differences peak {position / 1e3:+.3f} "
                            f"ns from it, sigma {peak_width_ps:.0f} ps: "
                            f"{peak_height} in the tallest "
                            f"{peak_bin_ps:.0f} ps bin, {stands_out:.0f} "
                            f"sigma above the flat part (needs {needed:.1f})"
                        )
                        if not np.isfinite(peak_width_ps):
                            print(
                                "      - but it has no measurable width: "
                                "this is a broad rise filling the window, "
                                "not a coincidence peak"
                            )
                    # A coincidence peak is narrow. '_peak_shape'
                    # measures the width with the accidentals under the
                    # peak taken off, and returns nan when there is no
                    # width to measure - when the structure fills the
                    # window rather than sitting inside it. Without this
                    # the test accepts a broad rise: on a 10 MHz pulsed
                    # laser the tightest rung of the ladder found one at
                    # 989 sigma, took it, and saved a window with no
                    # peak in it while the real 202 ps peak sat at
                    # another lag.
                    narrow = np.isfinite(peak_width_ps)
                    if stands_out >= needed and peak_height >= 8 and narrow:
                        outcome = {
                            "cycle_lag_N": int(lag_low + best),
                            "delta_epoch_ps": float(candidate_epoch_ps),
                            "peak_offset_ps": float(position),
                            "peak_sigma_ps": float(peak_width_ps),
                            "peak_significance": float(stands_out),
                            "peak_counts": float(peak_counts),
                            "offset_from": "coincidence peak",
                            "search_window_ps": float(window),
                        }
                        break
                    # Is this one lag standing out, or the top of a
                    # hump? The lags next to it are often a little
                    # raised as well - a correlation that reaches over a
                    # few cycles - so what counts is that the lag rises
                    # far above its neighbours compared with how much
                    # they rise above the rest.
                    above_neighbours = counts[best] - near_background[best]
                    neighbours_lift = (
                        near_background[best] - background[best]
                    )
                    broad = above_neighbours < max(
                        2 * neighbours_lift,
                        5 * np.sqrt(max(near_background[best], 1.0)),
                    )
                    if broad:
                        print(
                            "      and the lags around it are raised too, "
                            "so this is where two stretches of data line "
                            "up rather than the offset"
                        )
                    elif fallback is None:
                        print(
                            "      no coincidence peak, but this one lag "
                            "stands out sharply from its neighbours - kept "
                            "in case no lag has a peak"
                        )
                        fallback = {
                            "cycle_lag_N": int(lag_low + best),
                            "delta_epoch_ps": float(candidate_epoch_ps),
                            "peak_offset_ps": float("nan"),
                            "peak_sigma_ps": float("nan"),
                            "peak_significance": 0.0,
                            "peak_counts": 0.0,
                            "offset_from": "pair density",
                            "search_window_ps": float(window),
                        }
                if not looked_at:
                    print(
                        "    no lag stands out from the pair density at "
                        "this tolerance"
                    )
                if outcome is not None:
                    break

            if outcome is not None:
                break
            # More data for a weak signal, but never more than the
            # memory ceiling: a run of a thousand files holds photons by
            # the hundred million, and both boards' pools are held at
            # once.
            if (
                number_of_files >= file_cap
                or photon_cap >= _OFFSET_SEARCH_PHOTON_MAX
            ):
                break
            del left_pool, right_pool
            left_pool = right_pool = None
            photon_cap = min(4 * photon_cap, _OFFSET_SEARCH_PHOTON_MAX)
            pair_budget *= 4
            print(
                "\nNo offset found yet, repeating the search with up to "
                f"{photon_cap:.0f} photons per board - more data than the "
                "budget calls for, so this will take longer."
            )

        # A null measurement still needs its offset: without a peak
        # anywhere, the sharpest lag is used, since the pair density
        # peaks where the two boards' acquisitions overlap best.
        if outcome is None and fallback is not None:
            outcome = fallback
            print(
                "\n! ! ! No coincidence peak at any lag or tolerance. "
                f"Taking N={outcome['cycle_lag_N']} from the pair density "
                "instead: the differences are saved, but nothing here "
                "confirms the two beams are conjugate ! ! !"
            )

        if outcome is None:
            header_epoch_ps = base_ps
            print(
                "\nNo significant coincidence offset was found for this "
                "stretch. Either the two beams are not conjugate, one arm "
                "is blocked, the boards were not both locked to the shared "
                "external clock (check that both read EXT LOCKED at the "
                "same frequency), or too few files were used for the search "
                "- try increasing 'offset_files'. For reference, the first "
                "files' absolute timestamps differ by "
                f"{header_epoch_ps / 1e12:.6f} s, which is the offset plus "
                "however far apart the two acquisitions were started."
            )
            del left_pool, right_pool
            return None

        delta_epoch_ps = outcome["delta_epoch_ps"]
        peak_offset_ps = outcome["peak_offset_ps"]
        refined_epoch_ps = delta_epoch_ps
        if np.isfinite(peak_offset_ps):
            refined_epoch_ps = delta_epoch_ps + peak_offset_ps
        print(
            "\nBoard-to-board offset Delta_epoch = "
            f"{(base_ps + refined_epoch_ps) / 1e12:.9f} s, found at a "
            f"tolerance of +-{outcome['search_window_ps'] / 1e3:.2f} ns"
        )
        if not np.isfinite(peak_offset_ps):
            print(
                "    with no coincidence peak this is the offset only to "
                f"within {phase_uncertainty_ps / 1e3:.1f} ns; a peak "
                "narrower than that cannot be placed from this data alone"
            )

        # Where the differences are measured from. Centring on the peak
        # puts it at zero, so no window can clip it and the stretches of
        # a run can be histogrammed together; the offset itself is
        # reported rather than left in the histogram.
        centred = bool(centre_on_peak and np.isfinite(peak_offset_ps))
        save_centre_ps = refined_epoch_ps if centred else delta_epoch_ps
        if centred:
            print(
                f"    the peak sat {peak_offset_ps / 1e3:+.3f} ns from the "
                "located offset; the differences are saved relative to the "
                "peak, so it lands at zero"
            )
        else:
            print(
                "    the differences are saved relative to the located "
                "offset, so the peak sits wherever the physical delay puts "
                "it"
            )

        # The difference of the two boards' first absolute timestamps is
        # Delta_epoch plus however far apart the two acquisitions were
        # started, so comparing the two gives that start delay
        start_delay_ps = -refined_epoch_ps
        print(
            "    the first files' absolute timestamps differ by "
            f"{base_ps / 1e12:.6f} s, so the two acquisitions were started "
            f"{abs(start_delay_ps) / 1e9:.1f} ms apart"
        )

        # Both pools are hundreds of MB, and every stretch is located
        # before any is saved, so they are dropped here rather than
        # carried past the return.
        del left_pool, right_pool

        return {
            "files1_list": files1,
            "files2_list": files2,
            "ticks1": ticks1,
            "ends1": ends1,
            "ticks2": ticks2,
            "ends2": ends2,
            "ref1": ref1,
            "ref2": ref2,
            "base_ps": base_ps,
            "delta_epoch_ps": delta_epoch_ps,
            "refined_epoch_ps": refined_epoch_ps,
            "save_centre_ps": save_centre_ps,
            "centred": centred,
            "phase_uncertainty_ps": phase_uncertainty_ps,
            "start_delay_ps": start_delay_ps,
            "outcome": outcome,
        }

    def save_segment(found):
        """Save the timestamp differences of one located stretch.

        Parameters
        ----------
        found : dict
            What 'locate_segment' returned for this stretch.

        Returns
        -------
        dict
            What this stretch came to, for the caller's 'segments'.
        """
        nonlocal ft_file_number

        files1 = found["files1_list"]
        files2 = found["files2_list"]
        ticks1, ends1 = found["ticks1"], found["ends1"]
        ticks2, ends2 = found["ticks2"], found["ends2"]
        ref1, ref2 = found["ref1"], found["ref2"]
        base_ps = found["base_ps"]
        delta_epoch_ps = found["delta_epoch_ps"]
        refined_epoch_ps = found["refined_epoch_ps"]
        save_centre_ps = found["save_centre_ps"]
        centred = found["centred"]
        phase_uncertainty_ps = found["phase_uncertainty_ps"]
        start_delay_ps = found["start_delay_ps"]
        outcome = dict(found["outcome"])

        # Pair the files by their absolute timestamps rather than by
        # number, for the report; the loop below finds the overlaps of
        # each file for itself
        paired_files = _pair_files_by_time(
            ticks1 - ref1,
            ends1 - ref1,
            ticks2 - ref2,
            ends2 - ref2,
            save_centre_ps,
        )
        together_files = np.nonzero(paired_files >= 0)[0]
        file_drift = 0
        if together_files.size:
            first_pair = int(together_files[0])
            last_pair = int(together_files[-1])
            file_drift = (int(paired_files[last_pair]) - last_pair) - (
                int(paired_files[first_pair]) - first_pair
            )
            print(
                "    pairing the files by their absolute timestamps, "
                f"{os.path.basename(files1[first_pair])} of "
                f"{motherboard_number1} was written together with "
                f"{os.path.basename(files2[paired_files[first_pair]])} of "
                f"{motherboard_number2}, and "
                f"{os.path.basename(files1[last_pair])} with "
                f"{os.path.basename(files2[paired_files[last_pair]])}"
            )
            if file_drift:
                slower = (
                    motherboard_number2
                    if file_drift < 0
                    else motherboard_number1
                )
                print(
                    f"    the acquisitions drift apart by {abs(file_drift)} "
                    f"files over the run ({slower} writes files more "
                    "slowly); the files are paired by time, so no "
                    "coincidence is lost"
                )

        # Go file by file: unpack one file of the first board, unpack
        # the files of the second board that overlap it in time,
        # calculate the differences for every pixel pair, save them into
        # a numbered '.feather' file - so that data are not lost in the
        # case of failure close to the end - and only then move on to
        # the next file.
        #
        # A photon time is 'tick * 7500 ps + fine part', and the offset
        # calibration can push the fine part outside its own cycle, so
        # the tick range of a file is padded by a full cycle while
        # looking for the files of the second board that overlap it.
        margin = cycle_ps + delta_window
        right_low = (ticks2 - ref2).astype(np.float64) * _ABS_TICK_PS - margin
        right_high = (ends2 - ref2).astype(np.float64) * _ABS_TICK_PS + margin

        # How each file of the first board shared its cycles with the
        # second board, from the absolute timestamps alone. Each board
        # picks the half of its cycle it acquires in anew at every file
        # start, so a file whose partner picked the other half holds no
        # coincidences however well the two files overlap in time - a
        # quarter of the files on the laptop run of 2026-12-22.
        offset_ticks = save_centre_ps / _ABS_TICK_PS
        cycles2 = np.sort(
            np.concatenate(
                [_read_absolute_timestamps(f, timestamps) - ref2 for f in files2]
            )
        )
        shared = np.zeros(len(files1))
        opposite = np.zeros(len(files1))
        cycles_in = np.zeros(len(files1))
        for number, file1 in enumerate(files1):
            cycles1 = _read_absolute_timestamps(file1, timestamps) - ref1
            shared[number], opposite[number] = _half_cycle_agreement(
                cycles1, cycles2, offset_ticks, increment
            )
            cycles_in[number] = cycles1.size
        del cycles2
        files_same = int(np.sum(shared >= 0.5))
        files_opposite = int(np.sum(opposite >= 0.5))
        files_alone = len(files1) - files_same - files_opposite
        acquiring_together = float(
            np.sum(shared * cycles_in) / max(cycles_in.sum(), 1.0)
        )
        print(
            f"    {files_same} of {len(files1)} files of "
            f"{motherboard_number1} share the half-cycle of "
            f"{motherboard_number2}, {files_opposite} acquire in the other "
            f"half and {files_alone} have no partner cycles: the two boards "
            f"acquire together {100 * acquiring_together:.0f} % of the time"
        )

        # Files of the second board already unpacked, so that a file
        # shared by two consecutive files of the first board is unpacked
        # once
        right_cache = {}
        without_partner = 0
        skipped_opposite = 0

        for file_number, file1 in enumerate(
            tqdm(files1, desc="Calculating and saving delta ts")
        ):
            # Straight from the headers: if the second board was not
            # acquiring while this file was written, there is nothing to
            # pair its photons with, and hundreds of MB need not be
            # unpacked to find that out
            reach_low = (
                float(ticks1[file_number] - ref1) * _ABS_TICK_PS
                + save_centre_ps
                - margin
            )
            reach_high = (
                float(ends1[file_number] - ref1) * _ABS_TICK_PS
                + save_centre_ps
                + margin
            )
            if not np.any(
                (right_high >= reach_low) & (right_low <= reach_high)
            ):
                without_partner += 1
                continue
            if skip_opposite_files and shared[file_number] < (
                _SHARED_HALF_CYCLE_MIN
            ):
                skipped_opposite += 1
                continue

            left_now, _ = _unpack_board_file(
                file1,
                daughterboard_number,
                motherboard_number1,
                firmware_version,
                timestamps,
                pixels_left,
                pixel_coordinates,
                calib1,
                offset1,
                apply_calibration,
                include_offset,
                tick_ref=ref1,
            )
            photons_left = [p for p in pixels_left if left_now[p].size]
            if not photons_left:
                continue

            # Files of the second board that can hold a partner of a
            # photon of this file
            low = min(left_now[p][0] for p in photons_left) + save_centre_ps
            high = max(left_now[p][-1] for p in photons_left) + save_centre_ps
            overlapping = np.nonzero(
                (right_high >= low - delta_window)
                & (right_low <= high + delta_window)
            )[0]

            # Drop the cached files that are behind and unpack the new ones
            for cached in list(right_cache):
                if overlapping.size == 0 or cached < overlapping[0]:
                    del right_cache[cached]
            for file_number2 in overlapping:
                if int(file_number2) not in right_cache:
                    right_cache[int(file_number2)], _ = _unpack_board_file(
                        files2[file_number2],
                        daughterboard_number,
                        motherboard_number2,
                        firmware_version,
                        timestamps,
                        raw_pixels_right,
                        pixel_coordinates,
                        calib2,
                        offset2,
                        apply_calibration,
                        include_offset,
                        tick_ref=ref2,
                    )

            right_now = {
                p: (
                    np.sort(
                        np.concatenate(
                            [
                                right_cache[int(f)][pix_right_remapped[p]]
                                for f in overlapping
                            ]
                        )
                    )
                    if overlapping.size
                    else np.array([], dtype=np.float64)
                )
                for p in pixels_right
            }

            deltas_all = {}
            for pix_left in pixels_left:
                for pix_right in pixels_right:
                    diffs = _gather_within_window(
                        left_now[pix_left],
                        right_now[pix_right],
                        save_centre_ps,
                        delta_window,
                    )
                    key = f"{pix_left},{pix_right}"
                    deltas_all[key] = diffs
                    pair_counts[key] += int(diffs.size)
            del left_now, right_now

            # Save the differences of this file into their own numbered
            # '.feather' file. Unlike in
            # 'calculate_and_save_timestamp_differences', an existing
            # file is never read back and appended to: re-reading a
            # 100 MB '.feather' and concatenating it costs several
            # hundred MB of memory, while writing once costs one file's
            # worth of differences.
            delta_ts = _wide_feather_table(deltas_all)
            del deltas_all
            ft.write_feather(
                delta_ts,
                os.path.join(
                    delta_ts_path,
                    f"{out_file_name}_{ft_file_number}.feather",
                ),
            )
            ft_file_number += 1
            del delta_ts

        if without_partner:
            print(
                f"\n{without_partner} of {len(files1)} files of "
                f"{motherboard_number1} were written while "
                f"{motherboard_number2} was not acquiring and hold no "
                "coincidences; they were not unpacked"
            )
        if skipped_opposite:
            print(
                f"\n{skipped_opposite} of {len(files1)} files of "
                f"{motherboard_number1} were acquired while "
                f"{motherboard_number2} acquired in the other half of its "
                "cycle and were skipped ('skip_opposite_files')"
            )

        result = {
            "files1": len(files1),
            "files2": len(files2),
            "delta_epoch_ps": float(base_ps + delta_epoch_ps),
            "delta_epoch_s": float((base_ps + delta_epoch_ps) / 1e12),
            "refined_epoch_ps": float(base_ps + refined_epoch_ps),
            "saved_centre_ps": float(base_ps + save_centre_ps),
            "centred_on_peak": centred,
            "phase_wander_ps": float(phase_uncertainty_ps),
            "start_delay_ps": float(start_delay_ps),
            "file_drift": int(file_drift),
            "files_same_half": files_same,
            "files_opposite_half": files_opposite,
            "files_without_partner": files_alone,
            "acquiring_together": acquiring_together,
            "files_skipped_opposite_half": int(skipped_opposite),
            # what 'offsets_file' needs to take this block up again: the
            # offset in the block's own frame and the ticks that frame is
            # counted from, and the files it was found for
            "ref1_tick": int(ref1),
            "ref2_tick": int(ref2),
            "delta_epoch_stretch_ps": float(delta_epoch_ps),
            "files_key": [
                os.path.basename(files1[0]),
                os.path.basename(files1[-1]),
                os.path.basename(files2[0]),
                os.path.basename(files2[-1]),
            ],
        }
        # 'outcome' carries the offset in the stretch's own frame; the
        # reported one is on the board's counter
        outcome.pop("delta_epoch_ps", None)
        result.update(outcome)
        return result

    # Locate every block first, and only then decide which to save. A
    # block is a stretch, or the part of one between two moves of the
    # half-cycle grid (see '_grid_blocks').
    located = []
    dark_error = None

    def label(entry):
        return f"stretch {entry['stretch']}, block {entry['block']}"

    for entry in block_pairs:
        part1, part2 = entry["part1"], entry["part2"]
        if len(block_pairs) > 1:
            print(
                f"\n> > > {label(entry).capitalize()} "
                f"({len(located) + 1} of {len(block_pairs)}): "
                f"{part1.size} files of {motherboard_number1} and "
                f"{part2.size} of {motherboard_number2} < < <"
            )
        files_key = (
            os.path.basename(files_all1[part1[0]]),
            os.path.basename(files_all1[part1[-1]]),
            os.path.basename(files_all2[part2[0]]),
            os.path.basename(files_all2[part2[-1]]),
        )
        if reuse_blocks and files_key not in reuse_blocks:
            print(
                "    these files are not a block of the offsets file; the "
                "offset is searched for"
            )
        try:
            located.append(
                locate_segment(
                    [files_all1[i] for i in part1],
                    first_ticks1[part1],
                    last_ticks1[part1],
                    [files_all2[i] for i in part2],
                    first_ticks2[part2],
                    last_ticks2[part2],
                    reuse=reuse_blocks.get(files_key),
                )
            )
        except _DarkStretchError as exc:
            # one dark block does not spoil the others; with nothing
            # else to save, the reason is the most useful error to give
            if len(block_pairs) == 1:
                raise
            print(f"    {exc}")
            dark_error = exc
            located.append(None)
        if located[-1] is None:
            print(
                f"    {label(entry)} gave no offset and is left out of the "
                "result"
            )

    # A block whose offset came from the pair density has its
    # differences centred on a guess, so its peak - if it has one - is
    # not at zero and its accidentals are not centred either. On its own
    # that is a null measurement and worth saving. Together with a
    # block that does have a peak it is only dilution, and the two
    # cannot be told apart afterwards inside one '.feather', so the
    # unconfirmed ones are left out. A peak found at an expected delay
    # counts as confirmed, as does one taken over from 'offsets_file'
    # that was confirmed there.
    confirmed = [
        number
        for number, found in enumerate(located)
        if found is not None
        and _is_confirmed(found["outcome"]["offset_from"])
    ]
    if confirmed and len(confirmed) < sum(
        1 for found in located if found is not None
    ):
        left_out_blocks = [
            number
            for number, found in enumerate(located)
            if found is not None and number not in confirmed
        ]
        print(
            f"\n! ! ! {len(confirmed)} of {len(block_pairs)} blocks have a "
            "confirmed coincidence peak. The differences of "
            f"{', '.join(label(block_pairs[n]) for n in left_out_blocks)} "
            "are NOT saved: their offset came from the pair density, so "
            "they would only add accidentals at an unknown offset to the "
            "same table, and nothing could separate them afterwards. Reduce "
            "them on their own if you want them ! ! !"
        )
        to_save = confirmed
    else:
        to_save = [
            number for number, found in enumerate(located)
            if found is not None
        ]

    segment_results = []
    for number in to_save:
        if len(block_pairs) > 1:
            print(
                f"\n> > > Saving {label(block_pairs[number])} "
                f"({number + 1} of {len(block_pairs)}) < < <"
            )
        saved_before = sum(pair_counts.values())
        outcome = save_segment(located[number])
        outcome["stretch"] = block_pairs[number]["stretch"]
        outcome["block"] = block_pairs[number]["block"]
        outcome["grid_residue1_ticks"] = float(
            keys1_all[block_pairs[number]["part1"][0]] / 2.0
        )
        outcome["grid_residue2_ticks"] = float(
            keys2_all[block_pairs[number]["part2"][0]] / 2.0
        )
        outcome["differences_saved"] = int(
            sum(pair_counts.values()) - saved_before
        )
        segment_results.append(outcome)

    if not segment_results:
        if dark_error is not None and all(
            found is None for found in located
        ):
            raise RuntimeError(
                "No stretch of the run yielded a board-to-board offset; "
                f"the last one said: {dark_error}"
            ) from dark_error
        raise RuntimeError(
            "No stretch of the run yielded a board-to-board offset, so no "
            "timestamp differences could be calculated."
        )

    # Combine the numbered feather files into a single one
    _combine_intermediate_feather_files(path, out_file_name=out_file_name)

    if os.path.isfile(feather_file):
        print(
            "\n> > > Timestamp differences are saved as "
            f"{out_file_name}.feather in "
            f"{os.path.join(path, 'delta_ts_data')} < < <"
        )
    else:
        print("File wasn't generated. Check input parameters.")

    # What was located, next to the '.feather': for 'offsets_file' in
    # later runs on the same files, and as the record of which offset
    # every block of the table was saved around
    offsets_path = os.path.join(
        delta_ts_path, f"{out_file_name}_offsets.json"
    )
    with open(offsets_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "pixels": [list(map(int, pixels_left)),
                           list(map(int, pixels_right))],
                "motherboards": [motherboard_number1, motherboard_number2],
                "timestamps": int(timestamps),
                "cycle_ticks": int(increment),
                "expected_delays_ps": (
                    None
                    if expected_delays_ps is None
                    else [float(d) for d in np.atleast_1d(expected_delays_ps)]
                ),
                "blocks": [
                    {
                        key: (
                            float(value)
                            if isinstance(value, (float, np.floating))
                            else value
                        )
                        for key, value in part.items()
                    }
                    for part in segment_results
                ],
            },
            handle,
            indent=2,
        )
    print(f"    the located offsets are saved as {offsets_path}")

    if len(segment_results) > 1:
        print("\nWhat every saved block came to:")
        for part in segment_results:
            print(
                f"    stretch {part['stretch']}, block {part['block']}: "
                f"Delta_epoch {part['refined_epoch_ps'] / 1e12:.9f} s from "
                f"the {part['offset_from']}, peak sigma "
                f"{part['peak_sigma_ps']:.0f} ps, "
                f"{part['differences_saved']} differences saved, boards "
                f"acquiring together {100 * part['acquiring_together']:.0f} %"
            )

    # The values of the block that yielded the most differences are
    # reported at the top level, with every block in 'segments'
    largest = max(
        segment_results, key=lambda part: part["differences_saved"]
    )
    summary = {
        "feather": feather_file,
        "timestamps": int(timestamps),
        "cycle_ps": float(cycle_ps),
        "segments": segment_results,
        "pair_counts": pair_counts,
        "offsets_file": offsets_path,
    }
    for key in (
        "cycle_lag_N",
        "delta_epoch_ps",
        "delta_epoch_s",
        "refined_epoch_ps",
        "peak_offset_ps",
        "peak_sigma_ps",
        "peak_significance",
        "peak_counts",
        "saved_centre_ps",
        "centred_on_peak",
        "search_window_ps",
        "phase_wander_ps",
        "offset_from",
        "start_delay_ps",
        "file_drift",
    ):
        summary[key] = largest[key]
    return summary


def _histogram_edges(range_left, range_right, multiplier):
    """Histogram edges for timestamp differences, centred on the TDC grid.

    Differences of uncalibrated data are whole multiples of the average
    TDC bin, 2500/140 ps. Edges half a bin off that grid give every
    value one bin, where edges on it would split some values between two
    neighbouring bins by rounding.
    """
    step = 2500 / 140 * multiplier
    first = np.floor(range_left / step)
    last = np.ceil(range_right / step)
    return (np.arange(first, last + 2) - 0.5) * step


def _plot_delta_t_grid(
    feather_file: str,
    pixels: list,
    range_left: float,
    range_right: float,
    multiplier: int,
    same_y: bool,
    color,
    offsets=None,
    peak_in_title: bool = False,
    single_figsize=None,
):
    """Draw the histograms of every pair of 'pixels' into one figure.

    Parameters
    ----------
    feather_file : str
        The '.feather' file with the timestamp differences.
    pixels : list
        Flat list of pixel numbers; every pair of them is drawn.
    range_left, range_right : float
        Range of differences shown (ps).
    multiplier : int
        Bin width in units of the average TDC bin.
    same_y : bool
        Give every histogram the same y range.
    color : str or None
        Bar colour.
    offsets : numpy.ndarray, optional
        Per-pixel offset calibration (ps) applied to the differences.
    peak_in_title : bool, optional
        Put the number of differences within 1 ns of the peak in the
        titles.
    single_figsize : tuple, optional
        Figure size when only one pair is drawn.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    plotted : list of str
        The pairs drawn.
    missing : list of str
        The pairs with no column in the file.
    """
    available = set(pa.ipc.open_file(feather_file).schema.names)

    if len(pixels) > 2:
        fig, axs = plt.subplots(
            len(pixels) - 1,
            len(pixels) - 1,
            figsize=(5.5 * len(pixels), 5.5 * len(pixels)),
            squeeze=False,
        )
        for row in axs:
            for ax in row:
                ax.set_axis_off()
    else:
        fig, ax_single = plt.subplots(figsize=single_figsize)
        axs = [[ax_single]]

    edges = _histogram_edges(range_left, range_right, multiplier)
    plotted, missing, drawn_axes = [], [], []
    y_max_all = 0

    for q in tqdm(range(len(pixels)), desc="Row in plot"):
        for w in range(q + 1, len(pixels)):
            first, second = pixels[q], pixels[w]
            # A pair can be stored either way round; show it as stored
            if f"{first},{second}" not in available:
                first, second = second, first
            key = f"{first},{second}"
            if key not in available:
                missing.append(f"{pixels[q]},{pixels[w]}")
                continue

            data = (
                ft.read_table(feather_file, columns=[key])
                .column(0)
                .drop_null()
                .to_numpy()
            )
            data = data[np.isfinite(data)]
            if offsets is not None:
                data = data - offsets[first] + offsets[second]
            data = data[(data >= range_left) & (data <= range_right)]

            ax = axs[q][w - 1] if len(pixels) > 2 else axs[0][0]
            ax.set_axis_on()
            n, _, _ = ax.hist(data, bins=edges, color=color)
            ax.set_xlabel("Δt (ps)")
            ax.set_ylabel("# of coincidences (-)")
            ax.set_xlim(range_left - 100, range_right + 100)

            title = f"Pixels {key}"
            if peak_in_title and data.size:
                peak_at = 0.5 * (edges[np.argmax(n)] + edges[np.argmax(n) + 1])
                in_peak = int(np.count_nonzero(np.abs(data - peak_at) <= 1e3))
                title += f"\nPeak in 2 ns window: {in_peak}"
            ax.set_title(title)

            y_max_all = max(y_max_all, float(n.max()) if n.size else 0.0)
            drawn_axes.append(ax)
            plotted.append(key)

    if same_y and drawn_axes:
        for ax in drawn_axes:
            ax.set_ylim(0, 1.05 * y_max_all + 1)

    fig.tight_layout()
    return fig, plotted, missing


def _save_delta_t_grid(
    fig, path, plot_name, rewrite, pickle_figure, plotted, missing
):
    """Save a figure of '_plot_delta_t_grid', report it, and close it."""
    if missing:
        print(
            f"\nNo data for {len(missing)} pair(s), left out: "
            + ", ".join(missing[:20])
            + (" ..." if len(missing) > 20 else "")
        )
    if not plotted:
        plt.close(fig)
        raise ValueError("None of the requested pixel pairs has data.")

    folder = utils.results_folder(path, "delta_t")
    png = os.path.join(folder, f"{plot_name}_delta_t_grid.png")
    fig.savefig(png)
    if pickle_figure:
        with open(
            os.path.join(folder, f"{plot_name}_delta_t_grid.pkl"), "wb"
        ) as f:
            pickle.dump(fig, f)
    plt.close(fig)
    print(f"\n> > > Plot is saved as {png} < < <")


def _check_plot_rewrite(path, plot_name, rewrite):
    """Refuse to overwrite a saved plot unless 'rewrite' is True."""
    png = os.path.join(
        os.path.abspath(path), "results", "delta_t",
        f"{plot_name}_delta_t_grid.png",
    )
    if os.path.isfile(png):
        if not rewrite:
            raise FileExistsError(
                f"Plot {png} already exists and 'rewrite' is False."
            )
        print(
            "\n! ! ! Plot of timestamp differences already exists and will "
            "be rewritten ! ! !\n"
        )


def collect_and_plot_timestamp_differences(
    path,
    pixels,
    rewrite: bool,
    ft_file: str = None,
    range_left: int = -10e3,
    range_right: int = 10e3,
    multiplier: int = 1,
    same_y: bool = False,
    color: str | None = None,
    correct_pix_address: bool = False,
    pickle_figure: bool = False,
    file_offset_abs: str = None,
):
    """Collect and plot timestamp differences from a '.feather' file.

    Plots the timestamp differences of every pair of the given pixels
    as a grid of histograms (one histogram for two pixels). The plot is
    saved in the 'results/delta_t' folder under 'path', which is created
    if needed, and the figure is closed after saving.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files.
    pixels : list
        Pixel numbers whose timestamp differences should be plotted; a
        list of two lists is flattened.
    rewrite : bool
        Switch for rewriting the plot if it already exists. Used as a
        safeguard to avoid unwanted overwriting of the previous results.
    ft_file : str, optional
        The '.feather' file with timestamp differences. A relative name
        is looked for in the current folder, then in
        'path/delta_ts_data'. If used, the data files in the path are
        not needed. The default is None.
    range_left : int, optional
        Lower limit for timestamp differences, lower values are not used.
        The default is -10e3.
    range_right : int, optional
        Upper limit for timestamp differences, higher values are not used.
        The default is 10e3.
    multiplier : int, optional
        Histogram binning multiplier. Can be used for coarser binning.
        The default is 1.
    same_y : bool, optional
        Switch for plotting the histograms with the same y-axis.
        The default is False.
    color : str, optional
        Color for the plot. The default is None, the colour cycle's.
    correct_pix_address : bool, optional
        Correct pixel address for the sensor half on side 23 of the
        daughterboard. The list given is not changed. The default is
        False.
    pickle_figure : bool, optional
        Switch for pickling the plot. Can be used to extract the plot
        data. The default is False.
    file_offset_abs : str, optional
        Absolute path to the '.npy' file with the offset calibration
        for the particular board. The default is None.

    Raises
    ------
    TypeError
        Only boolean values of 'rewrite' are accepted. The error is
        raised so that the plot does not accidentally gets rewritten.
    FileExistsError
        If the plot exists and 'rewrite' is False.
    FileNotFoundError
        If the '.feather' file or the offset file is not found.
    ValueError
        If none of the pairs has data in the file.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, already saved and closed.
    """
    # parameter type check
    if isinstance(rewrite, bool) is not True:
        raise TypeError("'rewrite' should be boolean")
    path = os.path.abspath(path)

    feather_file = utils.find_feather_file(path, ft_file)
    plot_name = os.path.splitext(os.path.basename(feather_file))[0]
    _check_plot_rewrite(path, plot_name, rewrite)

    print(
        "\n> > > Plotting timestamps differences as a grid of histograms < < <"
    )

    # A copy: the caller's list is never changed
    pixels = _flatten(pixels)
    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    offsets = None
    if file_offset_abs is not None:
        offsets = np.load(file_offset_abs)

    fig, plotted, missing = _plot_delta_t_grid(
        feather_file,
        pixels,
        range_left,
        range_right,
        multiplier,
        same_y,
        color,
        offsets=offsets,
    )
    _save_delta_t_grid(
        fig, path, plot_name, rewrite, pickle_figure, plotted, missing
    )
    return fig


def collect_and_plot_timestamp_differences_full_sensor(
    path,
    pixels,
    rewrite: bool,
    range_left: int = -10e3,
    range_right: int = 10e3,
    multiplier: int = 1,
    same_y: bool = False,
    color: str | None = None,
    ft_file: str = None,
    motherboard_numbers: tuple | None = None,
    pickle_figure: bool = False,
):
    """Collect and plot full-sensor timestamp differences from '.feather'.

    Plots the timestamp differences of every pair of the given pixels
    as a grid of histograms (one histogram for two pixels), with the
    number of differences within 1 ns of the peak in each title. The
    plot is saved in the 'results/delta_t' folder under 'path', which is
    created if needed, and the figure is closed after saving.

    Parameters
    ----------
    path : str
        Path to the folder with the two board folders.
    pixels : list
        Pixel numbers whose timestamp differences should be plotted, as
        they are named in the '.feather' file: 0..255 for the left half
        and 256..511 for the right one. A list of two lists is
        flattened.
    rewrite : bool
        Switch for rewriting the plot if it already exists. Used as a
        safeguard to avoid unwanted overwriting of the previous results.
    range_left : int, optional
        Lower limit for timestamp differences, lower values are not used.
        The default is -10e3.
    range_right : int, optional
        Upper limit for timestamp differences, higher values are not used.
        The default is 10e3.
    multiplier : int, optional
        Histogram binning multiplier. Can be used for coarser binning.
        The default is 1.
    same_y : bool, optional
        Switch for plotting the histograms with the same y-axis.
        The default is False.
    color : str, optional
        Color for the plot. The default is None, the colour cycle's.
    ft_file : str, optional
        The '.feather' file with timestamp differences, if not the one
        named after the data files. The default is None.
    motherboard_numbers : tuple of str, optional
        The two board folders in the order the differences were
        calculated with, for example ('#33', '#21'). The default is
        None, in which case both orders are tried.
    pickle_figure : bool, optional
        Switch for pickling the plot. The default is False.

    Raises
    ------
    TypeError
        Only boolean values of 'rewrite' are accepted. The error is
        raised so that the plot does not accidentally gets rewritten.
    FileExistsError
        If the plot exists and 'rewrite' is False.
    FileNotFoundError
        If the '.feather' file is not found.
    ValueError
        If none of the pairs has data in the file.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, already saved and closed.
    """
    # parameter type check
    if isinstance(rewrite, bool) is not True:
        raise TypeError("'rewrite' should be boolean")
    path = os.path.abspath(path)

    feather_file = utils.find_feather_file(
        path,
        ft_file,
        full_sensor=True,
        motherboard_numbers=motherboard_numbers,
    )
    plot_name = os.path.splitext(os.path.basename(feather_file))[0]
    _check_plot_rewrite(path, plot_name, rewrite)

    print(
        "\n> > > Plotting timestamps differences as a grid of histograms < < <"
    )

    fig, plotted, missing = _plot_delta_t_grid(
        feather_file,
        _flatten(pixels),
        range_left,
        range_right,
        multiplier,
        same_y,
        color,
        peak_in_title=True,
        single_figsize=(16, 16),
    )
    _save_delta_t_grid(
        fig, path, plot_name, rewrite, pickle_figure, plotted, missing
    )
    return fig


def unpickle_plot(delta_t_pickle_file: str) -> tuple:
    """Unpickle a saved figure and return it with its plot data.

    Load a pickled figure, extract and return the data for each subplot
    found. The figure comes back exactly as it was saved, with every
    element editable (see 'utils.load_figure'); 'utils.restyle_figure'
    changes font sizes and line widths without replotting.

    .. warning::
        Loading a pickle runs whatever code it holds. Open only the
        '.pkl' files this package wrote for you, never one received
        from someone else.

    Parameters
    ----------
    delta_t_pickle_file : str
        The absolute path to the pickle file with the histogram plot.

    Returns
    -------
    tuple
        A tuple containing:
        - fig (matplotlib.figure.Figure): The unpickled figure object.
        - plot_data (dict): A dictionary with keys "Histogram_i,j" where
        i,j are the pixels that were used for the particular histogram
        where each value is a tuple of x and y data for the
        corresponding bar plot.

    Raises
    ------
    FileNotFoundError
        If the specified pickle file does not exist, a FileNotFoundError
        is raised and an error message is printed.
    """
    # The figure comes back as saved, every element editable
    fig = utils.load_figure(delta_t_pickle_file)

    # Go over the axes, if there are any
    plot_data = {}
    for ax in fig.axes:
        if ax.containers:
            histogram_label = ax.get_title().split("\n")[0].split(" ")[1]
            bar_container = ax.containers[0]
            x = [bar.get_x() + bar.get_width() / 2 for bar in bar_container]
            y = [bar.get_height() for bar in bar_container]
            plot_data[f"Histogram_{histogram_label}"] = (x, y)

    if plot_data:
        return fig, plot_data
    return fig
