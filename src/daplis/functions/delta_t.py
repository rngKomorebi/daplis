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

    * calculate_and_save_timestamp_differences_full_sensor_alt - unpacks
    the binary data, finds the constant board-to-board offset
    automatically from the absolute timestamps, calculates timestamp
    differences and saves into a '.feather' file. Works with firmware
    versions '2212s' and '2212b'. Analyzes data from both sensor
    halves/both FPGAs that share a common external clock but no common
    trigger. Useful for data where signal is above zero right from the
    start.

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
import os
import pickle
import sys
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


def _combine_intermediate_feather_files(
    path: str, skip_data: bool = False, out_file_name: str = None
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

    Raises
    ------
    FileNotFoundError
        Raised when the folder "delta_ts_data", where timestamp
        differences are saved, cannot be found in the path.
    """
    os.chdir(path)

    if out_file_name is not None:
        feather_file_name = out_file_name
        combined_feather_file_name = out_file_name
    elif not skip_data:
        files_all = sorted(glob.glob("*.dat*"))
        if files_all != []:
            feather_file_name = files_all[0][:-4] + "-" + files_all[-1][:-4]
            combined_feather_file_name = feather_file_name
        else:
            feather_file_name = ""
            combined_feather_file_name = "combined"
    else:
        feather_file_name = ""
        combined_feather_file_name = "combined"

    try:
        os.chdir("delta_ts_data")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Folder with saved timestamp differences was not found"
        ) from exc

    file_pattern = f"{feather_file_name}*_*.feather"

    def file_number(ft_file):
        """Trailing number of an intermediate '.feather' file."""
        try:
            return int(ft_file[:-8].rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return -1

    feather_files = sorted(glob.glob(file_pattern), key=file_number)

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
    with pa.OSFile(f"{combined_feather_file_name}.feather", "wb") as sink:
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

    os.chdir(path)

    # Handle the input list
    pixels = utils.pixel_list_transform(pixels)
    files_all = glob.glob("*.dat")

    files_all = sorted(files_all)

    out_file_name = files_all[0][:-4] + "-" + files_all[-1][:-4]

    # Feather file counter for saving delta ts into separate files
    # of up to 100 MB
    ft_file_number = 0

    # Check if the feather file exists and if it should be rewrited
    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )

    # Remove the old '.feather' files with the pattern
    # for ft_file in feather_files:
    utils.file_rewrite_handling(feather_file, rewrite)

    # Go back to the folder with '.dat' files
    os.chdir(path)

    # Collect the data for the required pixels
    print(
        "\n> > > Collecting data for delta t plot for the requested "
        "pixels and saving it to .feather in a cycle < < <\n"
    )
    # Define matrix of pixel coordinates, where rows are numbers of TDCs
    # and columns are the pixels that connected to these TDCs

    if firmware_version == "2212s":
        pixel_coordinates = np.arange(256).reshape(4, 64).T
    elif firmware_version == "2212b":
        pixel_coordinates = np.arange(256).reshape(64, 4)
    else:
        print("\nFirmware version is not recognized.")
        sys.exit()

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

    for i in tqdm(range(ceil(len(files_all))), desc="Collecting data"):
        file = files_all[i]

        # Unpack data for the requested pixels into dictionary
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

        # If cycle_length is not given manually, estimate from the data
        if cycle_length is None:
            cycle_length = np.max(data_timestamps * 2500 / 140).astype(int)

        # Offset timestamps by cycles (e.g. +4 ms to each next cycle)
        number_of_cycles = len(data_timestamps.flatten()) / 64 / timestamps
        offsets = np.repeat(
            np.arange(number_of_cycles, dtype=np.int64) * int(cycle_length),
            timestamps,
        )

        data_selected_pixels = {}

        if apply_calibration is False:

            for i in [x for sublist in pixels for x in sublist]:

                tdc, pix = np.argwhere(pixel_coordinates == i)[0]
                mask = (data_pixels[tdc] == pix) & (data_timestamps[tdc] >= 0)
                ind = np.nonzero(mask)[0]
                data_cut = data_timestamps[tdc][ind]
                data_cut = data_cut * 2500 / 140
                data_cut += offsets[mask]

                data_selected_pixels[f"{i}"] = data_cut
        else:
            # Path to the calibration data
            path_calibration_data = os.path.join(
                os.path.dirname(os.path.realpath(__file__)),
                "..",
                "params",
                "calibration_data",
            )

            # Include the offset calibration or not
            try:
                if include_offset:
                    calibration_matrix, offset_array = (
                        cb.load_calibration_data(
                            path_calibration_data,
                            daughterboard_number,
                            motherboard_number,
                            firmware_version,
                            include_offset,
                        )
                    )
                else:
                    calibration_matrix = cb.load_calibration_data(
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

            for i in [x for sublist in pixels for x in sublist]:
                # Transform pixel number to TDC number and pixel coordinates in
                # that TDC (from 0 to 3)
                tdc, pix = np.argwhere(pixel_coordinates == i)[0]
                mask = (data_pixels[tdc] == pix) & (data_timestamps[tdc] >= 0)
                ind = np.nonzero(mask)[0]
                data_cut = data_timestamps[tdc][ind]

                if include_offset:
                    data_cut = (
                        (data_cut - data_cut % 140) * 2500 / 140
                        + calibration_matrix[i, (data_cut % 140)]
                        + offset_array[i]
                    )
                else:
                    data_cut = (
                        data_cut - data_cut % 140
                    ) * 2500 / 140 + calibration_matrix[i, (data_cut % 140)]

                data_cut += offsets[mask]

                data_selected_pixels[f"{i}"] = data_cut

        delta_ts = cd.calculate_differences(
            data_selected_pixels, pixels, delta_window, cycle_length
        )

        # Save data as a .feather file in a cycle so data is not lost
        # in the case of failure close to the end
        delta_ts = pd.DataFrame.from_dict(delta_ts, orient="index")
        delta_ts = delta_ts.T

        try:
            os.chdir("delta_ts_data")
        except FileNotFoundError:
            os.mkdir("delta_ts_data")
            os.chdir("delta_ts_data")

        # Check if feather file exists
        feather_file = f"{out_file_name}_{ft_file_number}.feather"
        if os.path.isfile(feather_file):
            # Check the size of the existing '.feather', if larger
            # than 100 MB, create new one
            if os.path.getsize(feather_file) / 1024 / 1024 < 100:
                # Load existing feather file
                existing_data = ft.read_feather(feather_file)

                # Append new data to the existing feather file
                combined_data = pd.concat([existing_data, delta_ts], axis=0)
                ft.write_feather(combined_data, feather_file)
            else:
                ft_file_number += 1
                feather_file = f"{out_file_name}_{ft_file_number}.feather"
                ft.write_feather(delta_ts, feather_file)

        else:
            # Save as a new feather file
            ft.write_feather(delta_ts, feather_file)
        os.chdir("..")

    # Combine the numbered feather files into a single one
    _combine_intermediate_feather_files(path)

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

    os.chdir(path)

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

    files_all = glob.glob("*.dat")

    files_all = sorted(files_all)

    out_file_name = files_all[0][:-4] + "-" + files_all[-1][:-4]

    # Feather file counter for saving delta ts into separate files
    # of up to 100 MB
    ft_file_number = 0

    # Check if the feather file exists and if it should be rewrited
    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )

    # Remove the old '.feather' files with the pattern
    # for ft_file in feather_files:
    utils.file_rewrite_handling(feather_file, rewrite)

    # Go back to the folder with '.dat' files
    os.chdir(path)

    # Collect the data for the required pixels
    print(
        "\n> > > Collecting data for delta t plot for the requested "
        "pixels and saving it to .feather in a cycle < < <\n"
    )
    # Define matrix of pixel coordinates, where rows are numbers of TDCs
    # and columns are the pixels that connected to these TDCs
    if firmware_version == "2212s":
        pixel_coordinates = np.arange(256).reshape(4, 64).T
    elif firmware_version == "2212b":
        pixel_coordinates = np.arange(256).reshape(64, 4)
    else:
        print("\nFirmware version is not recognized.")
        sys.exit()

    # Correct pixel addressing for motherboard on side '23'
    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    for i in tqdm(range(ceil(len(files_all))), desc="Collecting data"):
        file = files_all[i]

        # Unpack data for the requested pixels into dictionary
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

        # If cycle_length is not given manually, estimate from the data
        if cycle_length is None:
            cycle_length = np.max(data_timestamps * 2500 / 140).astype(int)

        # Offset timestamps by cycles (e.g. +4 ms to each next cycle)
        number_of_cycles = len(data_timestamps.flatten()) / 64 / timestamps
        offsets = np.repeat(
            np.arange(number_of_cycles, dtype=np.int64) * int(cycle_length),
            timestamps,
        )

        data_selected_pixels = {}

        # A pixel can appear in many pairs (e.g. 255 against all the
        # rest); its timestamps are cut out once
        pixels_to_collect = sorted({x for sublist in pixels for x in sublist})

        if apply_calibration is False:

            for pix in pixels_to_collect:

                tdc, pix_c = np.argwhere(pixel_coordinates == pix)[0]
                pix_mask = (data_pixels[tdc] == pix_c) & (
                    data_timestamps[tdc] >= 0
                )
                ind = np.nonzero(pix_mask)[0]
                data_cut = data_timestamps[tdc][ind]
                data_cut = data_cut * 2500 / 140
                data_cut += offsets[pix_mask]

                data_selected_pixels[f"{pix}"] = data_cut
        else:
            # Path to the calibration data
            path_calibration_data = os.path.join(
                os.path.dirname(os.path.realpath(__file__)),
                "..",
                "params",
                "calibration_data",
            )

            try:
                if include_offset:
                    calibration_matrix, offset_array = (
                        cb.load_calibration_data(
                            path_calibration_data,
                            daughterboard_number,
                            motherboard_number,
                            firmware_version,
                            include_offset,
                        )
                    )
                else:
                    calibration_matrix = cb.load_calibration_data(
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

            for pix in pixels_to_collect:
                tdc, pix_c = np.argwhere(pixel_coordinates == pix)[0]
                pix_mask = (data_pixels[tdc] == pix_c) & (
                    data_timestamps[tdc] >= 0
                )
                ind = np.nonzero(pix_mask)[0]
                data_cut = data_timestamps[tdc][ind]

                if include_offset:
                    data_cut = (
                        (data_cut - data_cut % 140) * 2500 / 140
                        + calibration_matrix[pix, (data_cut % 140)]
                        + offset_array[pix]
                    )
                else:
                    data_cut = (
                        data_cut - data_cut % 140
                    ) * 2500 / 140 + calibration_matrix[pix, (data_cut % 140)]

                data_cut += offsets[pix_mask]

                data_selected_pixels[f"{pix}"] = data_cut

        delta_ts = cd.calculate_differences_1v1(
            data_selected_pixels, pixels, delta_window, cycle_length
        )

        # Save data as a .feather file in a cycle so data is not lost
        # in the case of failure close to the end
        delta_ts = pd.DataFrame.from_dict(delta_ts, orient="index")
        delta_ts = delta_ts.T

        try:
            os.chdir("delta_ts_data")
        except FileNotFoundError:
            os.mkdir("delta_ts_data")
            os.chdir("delta_ts_data")

        # Check if feather file exists
        feather_file = f"{out_file_name}_{ft_file_number}.feather"
        if os.path.isfile(feather_file):
            # Check the size of the existing '.feather', if larger
            # than 100 MB, create new one
            if os.path.getsize(feather_file) / 1024 / 1024 < 100:
                # Load existing feather file
                existing_data = ft.read_feather(feather_file)

                # Append new data to the existing feather file
                combined_data = pd.concat([existing_data, delta_ts], axis=0)
                ft.write_feather(combined_data, feather_file)
            else:
                ft_file_number += 1
                feather_file = f"{out_file_name}_{ft_file_number}.feather"
                ft.write_feather(delta_ts, feather_file)

        else:
            # Save as a new feather file
            ft.write_feather(delta_ts, feather_file)
        os.chdir("..")

    # Combine the numbered feather files into a single one
    _combine_intermediate_feather_files(path)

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
        'calculate_and_save_timestamp_differences_full_sensor_alt', which
        is the maintained full-sensor path and is built around a single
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
        print("\nFirmware version is not recognized.")
        sys.exit()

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
# Bins across the saved window when testing a candidate offset for a
# peak; also the coarse grid the refined peak position starts from
_PEAK_BINS = 200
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


def _timeline_segments(first_ticks, last_ticks, reasons, minimum: int = 1):
    """Split a board's files into stretches of one continuous counter.

    The absolute-timestamp counter runs free from the moment the FPGA
    was configured, so configuring it again - starting another
    acquisition - restarts it from zero. A run made of several
    acquisitions therefore has several timelines, each with its own
    offset to the other board, and they cannot be put on one axis.

    Files are written in acquisition order, so a stretch is a
    consecutive run of them. Walking the files in order, one that does
    not follow the last one kept is either the start of a new stretch or
    a single file whose counter is out of line; the file after it tells
    the two apart, and a file that jumped ahead is caught afterwards by
    merging two stretches that leaving it out makes into one.

    Parameters
    ----------
    first_ticks, last_ticks : numpy.ndarray
        First and last absolute tick of every file of one board.
    reasons : list
        None for a usable file, otherwise why it cannot be used.
    minimum : int, optional
        Shortest stretch worth keeping, in files. The default is 1.

    Returns
    -------
    segments : list of numpy.ndarray
        File indices of each stretch, in acquisition order.
    left_out : numpy.ndarray
        Indices of the files that belong to no stretch.
    """
    usable = [
        number for number, reason in enumerate(reasons) if reason is None
    ]
    left_out = [
        number for number, reason in enumerate(reasons) if reason is not None
    ]

    segments = []
    current = []
    reach = None
    for position, number in enumerate(usable):
        if not current:
            current, reach = [number], last_ticks[number]
            continue
        if first_ticks[number] > reach:
            current.append(number)
            reach = last_ticks[number]
            continue
        # this file does not follow the last one kept
        following = (
            usable[position + 1] if position + 1 < len(usable) else None
        )
        if following is not None and first_ticks[following] > reach:
            # the run carries on without it, so it is the odd one
            left_out.append(number)
            continue
        # the counter restarted: everything after it is a new stretch
        segments.append(np.array(current, dtype=np.int64))
        current, reach = [number], last_ticks[number]
    if current:
        segments.append(np.array(current, dtype=np.int64))

    # A file that jumped far ahead cuts the run in two. If leaving it out
    # makes the two halves follow one another, it was an odd file rather
    # than a restart.
    merged = []
    for part in segments:
        if (
            merged
            and merged[-1].size >= 2
            and first_ticks[part[0]] > last_ticks[merged[-1][-2]]
        ):
            left_out.append(int(merged[-1][-1]))
            merged[-1] = np.concatenate([merged[-1][:-1], part])
        else:
            merged.append(part)

    segments = []
    for part in merged:
        if part.size >= minimum:
            segments.append(part)
        else:
            left_out.extend(int(number) for number in part)

    return segments, np.array(sorted(left_out), dtype=np.int64)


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


def _peak_significance(differences, window, bins: int = _PEAK_BINS):
    """How much a narrow peak stands out in the differences.

    At the true board-to-board offset the timestamp differences pile up
    in a narrow peak; at a wrong one they are spread evenly over the
    window, however many of them there are. This tells the two apart,
    which counting pairs alone cannot: two stretches of data that do
    not overlap in time at all still have a most-populated lag, namely
    the one where their time ranges line up.

    Parameters
    ----------
    differences : numpy.ndarray
        Timestamp differences (ps) around a candidate offset.
    window : float
        Half-width (ps) the differences were collected in.
    bins : int, optional
        Number of bins across the window. The default is 200.

    Returns
    -------
    position : float
        Centre of the tallest bin (ps), or nan if there are no
        differences at all.
    significance : float
        Height of the tallest bin above the median bin, in standard
        deviations of the median bin.
    height : int
        Number of differences in the tallest bin. A handful of
        differences can look significant over an empty background, so
        this is worth a threshold of its own.
    """
    if differences.size == 0:
        return float("nan"), 0.0, 0
    histogram, edges = np.histogram(
        differences, bins=bins, range=(-window, window)
    )
    highest = int(histogram.argmax())
    position = float((edges[highest] + edges[highest + 1]) / 2)
    background = float(np.median(histogram))
    significance = (histogram[highest] - background) / np.sqrt(
        max(background, 1.0)
    )
    return position, float(significance), int(histogram[highest])


def _refine_peak_position(differences, centre, half_width):
    """Where a narrow peak sits, to better than the histogram bin.

    '_peak_significance' finds which bin a peak is in, so it places the
    peak no better than a bin - hundreds of picoseconds, which is far
    wider than the peak itself. The board-to-board offset is worth
    knowing better than that, since a measurement whose own peak is too
    weak to find can only be reduced with an offset carried over from a
    synchronisation measurement.

    The differences around the peak are averaged. Accidental pairs are
    spread evenly, so inside a window centred on the peak they average
    to its centre and do not pull the mean either way; they only dilute
    it, by the share of the differences that are theirs. Correcting for
    that share turns the mean into the position of the peak itself.

    Parameters
    ----------
    differences : numpy.ndarray
        Timestamp differences (ps) relative to the candidate offset.
    centre : float
        Peak position (ps) from the coarse histogram.
    half_width : float
        Half-width (ps) of the window averaged over. A couple of coarse
        bins, so that the peak is inside it whole.

    Returns
    -------
    float
        Refined peak position (ps), or 'centre' if the differences do
        not single out a peak.
    """
    if differences.size == 0 or not np.isfinite(centre):
        return float(centre)
    from_centre = differences - centre
    near = from_centre[np.abs(from_centre) < half_width]
    if near.size < 8:
        return float(centre)
    # the accidental level, taken from a ring around the window
    outer = from_centre[
        (np.abs(from_centre) >= half_width)
        & (np.abs(from_centre) < 5.0 * half_width)
    ]
    flat = outer.size / (8.0 * half_width) * 2.0 * half_width
    in_peak = near.size - flat
    if in_peak < 4.0 or in_peak < np.sqrt(max(near.size, 1.0)):
        return float(centre)
    return float(centre + near.mean() * near.size / in_peak)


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


def calculate_and_save_timestamp_differences_full_sensor_alt(
    path,
    pixels: list,
    rewrite: bool,
    daughterboard_number: str,
    motherboard_number1: str,
    motherboard_number2: str,
    firmware_version: str,
    timestamps: int = 512,
    delta_window: float = 50e3,
    include_offset: bool = False,
    apply_calibration: bool = True,
    scan_window: float = 1e6,
    offset_files: int = None,
    known_offset_ps=None,
):
    """Calculate and save cross-board timestamp differences to '.feather'.

    Unpacks data from both sensor halves/both FPGAs, finds the constant
    board-to-board offset automatically from the absolute timestamps,
    calculates timestamp differences for the requested pixels around that
    offset, and saves them into a '.feather' table. Works with firmware
    versions "2212s" and "2212b". Useful for data where the signal is
    above zero right from the start of data collecting.

    The differences are saved data file by data file into numbered
    '.feather' files ('..._0.feather', '..._1.feather', and so on), so
    that data are not lost in the case of failure close to the end; the
    numbered files are streamed into a single '{out_file_name}.feather'
    at the end and removed.

    The two boards are assumed to share a common external clock but NOT a
    common trigger (CLK_IN/J11 only). Each FPGA then has its own
    free-running 133.333 MHz absolute-timestamp counter (7.5 ns per tick)
    that starts at an arbitrary power-up moment, so the boards are related
    by a single large constant offset (Delta_epoch):

        T_right(event) - T_left(event) = Delta_epoch   (constant)

    A counter runs free only from the moment its FPGA was configured, so
    Delta_epoch is constant within one acquisition and unrelated between
    two. Pausing an acquisition does not restart the counters, but
    configuring the boards again does, and the run is split into
    stretches accordingly - a wall-clock gap in the file times is not by
    itself a new stretch. Each stretch gets its own offset, and their
    differences must never be histogrammed on one axis before each has
    been placed on its own.

    Since Delta_epoch is a single constant for the whole run, it is
    located from the first 'offset_files' files of each board only:
    their photons are pooled onto each board's continuous timeline, and
    the pairs of photons that are a whole number of half-cycles apart
    are counted per whole number. Coincident photons all share one such
    number while accidental pairs spread over all of them, so
    Delta_epoch shows up as a spike in a single bin. No range of
    candidate offsets has to be prepared, so it does not matter how long
    before the other one board was started, nor that the two
    acquisitions drift apart by whole files as they run (one board can
    write files more slowly than the other, ending up tens of files
    behind - file number 'i' of one board is then not the same moment as
    file number 'i' of the other).

    How well the offset can be placed depends on whether the data hold a
    coincidence peak. The acquisition starts, read from the file
    headers, only give the offset to a whole 7.5 ns tick, and to however
    far the two boards' acquisition starts wander around the half-cycle
    grid on top of that - hundreds of nanoseconds is normal. A peak
    found in the differences refines that to its own width, and the
    refined value is returned as 'refined_epoch_ps'. A peak too weak to
    stand out cannot be placed this way at all: pass the
    'refined_epoch_ps' of a synchronisation measurement - a strong
    coincidence source recorded without reconfiguring either FPGA
    afterwards - as 'known_offset_ps', and no search is done.

    The differences themselves are then calculated file by file: one file
    of the first board is unpacked together with the files of the second
    board that overlap it in time (found from the absolute timestamps),
    the differences for every pixel pair are saved, and only then the
    next file is unpacked. The memory footprint therefore does not grow
    with the length of the run.

    Absolute timestamps are required: each data file must have been
    collected with 'acqTimestamps' enabled in the LinoSPAD2 GUI (adds a
    2-word header per acquisition cycle).

    Absolute timestamps are always required. Each data file must have been
    collected with 'acqTimestamps' enabled in the LinoSPAD2 GUI (adds a
    2-word header per acquisition cycle). The per-cycle clock offset between
    the two boards is computed from these timestamps and subtracted from
    every photon timestamp difference before saving.

    The two halves are addressed differently, and the order the boards are
    given in is what tells them apart. The first motherboard is taken to be
    the one whose pixel addressing needs no correcting: its pixels are used
    exactly as they are given. The second one is taken to be the board
    mounted on side '23', which reads its half out backwards, so the address
    correction for it is applied here, on top of mapping the full-sensor
    indices onto that board. There is therefore no 'correct_pix_address'
    switch: give the normally addressed board as 'motherboard_number1' and
    the board that needs correcting as 'motherboard_number2', and correct
    neither list beforehand. Everything indexed per pixel - the TDC
    calibration matrix and the offset calibration array - is then indexed
    with the corrected, FPGA-side address of its own board, exactly as in
    the single-board functions.

    Parameters
    ----------
    path : str
        Path to where two folders with data from both motherboards are.
        The folders should be named after the motherboards.
    pixels : list
        Either a list of two pixels (one from each sensor half) or a list
        of two lists of pixels, [[left, ...], [right, ...]]. Pixels of the
        first (left) half are given as their own board addresses them,
        0..255, and are used as they are. Pixels of the second (right)
        half are given as full-sensor indices, 256..511, and are mapped
        onto their own board's addressing here - do not correct them
        beforehand.
    rewrite : bool
        Switch for rewriting the '.feather' file if it already exists.
        Used as a safeguard to avoid unwanted overwriting.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number1 : str
        First LinoSPAD2 motherboard (FPGA) number, including the '#'.
        Corresponds to the left sensor half. Must be the board whose pixel
        addressing needs no correcting, as its pixels are used as given.
    motherboard_number2 : str
        Second LinoSPAD2 motherboard (FPGA) number, including the '#'.
        Corresponds to the right sensor half. Must be the board mounted on
        side '23', as the address correction for it is applied here.
    firmware_version : str
        LinoSPAD2 firmware version. Versions "2212s" (skip) and "2212b"
        (block) are recognized.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel. The default
        is 512.
    delta_window : float, optional
        Half-width of the window (in ps) around the located offset within
        which timestamp differences are kept. Must be wider than the
        board-to-board skew (tens of ns). The default is 50e3 (50 ns).
    include_offset : bool, optional
        Switch for applying offset calibration. Requires an
        'Offset_{daughterboard}_{motherboard}_{firmware}.npy' file for
        each of the two boards in 'params/calibration_data', each array
        indexed by its own board's FPGA-side pixel address. Applied only
        together with the TDC calibration, so it is ignored when
        'apply_calibration' is 'False'. The default is False.
    apply_calibration : bool, optional
        Switch for applying TDC calibration. If set to 'True' while
        'include_offset' is 'False', only the TDC calibration is applied.
        The default is True.
    scan_window : float, optional
        Upper limit on the half-width of the window (in ps) used while
        locating the board-to-board offset. The search uses the smaller
        of this and 'delta_window': accidental pairs grow with the
        window while coincidences do not, so a narrow window finds the
        offset more surely. The default is 1e6 (1 us).
    offset_files : int, optional
        Upper limit on the number of files from each board pooled for
        locating the board-to-board offset. The default is None, in
        which case as many files are pooled as fit the memory and work
        budgets - typically the whole run for a weak signal, fewer for
        a strong one, since every pair of photons of the two boards is
        considered. Set it only to make the search cheaper; a low
        coincidence rate needs all the files it can get.
    known_offset_ps : float or list, optional
        Board-to-board offset (in ps) measured beforehand, used as it
        stands instead of searching for it. Give the 'refined_epoch_ps'
        of a synchronisation measurement taken without reconfiguring
        either FPGA afterwards; an offset from any other acquisition is
        meaningless, since the counters restart with the configuration.
        One value, or one per stretch of the run. The default is None,
        in which case the offset is found from the data.

    Returns
    -------
    dict
        Dictionary describing the located alignment, with the keys:
        'feather' (path to the saved combined file), 'segments' (one
        entry per stretch of the run, each with its own offset),
        'cycle_lag_N' (the integer half-cycle lag that aligns the
        boards), 'delta_epoch_ps' and 'delta_epoch_s' (the
        board-to-board offset the differences were saved around),
        'refined_epoch_ps' (that offset plus the position of the
        coincidence peak, so the offset to within the width of the peak
        - this is the value to pass back as 'known_offset_ps'),
        'peak_offset_ps' (where the coincidence peak sits inside the
        saved window), 'phase_wander_ps' (how far the two boards'
        acquisition starts wander around the half-cycle grid, which is
        what the offset is uncertain by when no peak was found),
        'offset_from' (whether the offset came from a coincidence peak,
        from the pair density, or was supplied), 'start_delay_ps' (how
        far apart the two acquisitions were started), 'file_drift' (how
        many files the two acquisitions drift apart over the run), and
        'pair_counts' (number of differences saved per pixel pair).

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
        If a data file does not contain absolute timestamps.
    RuntimeError
        If fewer than two files of a board share a consistent
        absolute-timestamp timeline, if no file number is usable on both
        boards, if the per-cycle tick increment cannot be found, if the
        requested pixels contain no photons, or if no significant
        coincidence offset can be located.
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
    if firmware_version == "2212s":
        pixel_coordinates = np.arange(256).reshape(4, 64).T
    elif firmware_version == "2212b":
        pixel_coordinates = np.arange(256).reshape(64, 4)
    else:
        print("\nFirmware version is not recognized.")
        sys.exit()

    # Collect data files from both boards in acquisition order. File names
    # are timestamped, so sorting by name matches acquisition order and is
    # consistent with how the '.feather' name is reconstructed by the fit
    # functions.
    files_all1 = sorted(
        glob.glob(os.path.join(path, motherboard_number1, "*.dat*")),
        key=os.path.basename,
    )
    files_all2 = sorted(
        glob.glob(os.path.join(path, motherboard_number2, "*.dat*")),
        key=os.path.basename,
    )
    if not files_all1:
        raise FileNotFoundError(f"Data from {motherboard_number1} not found")
    if not files_all2:
        raise FileNotFoundError(f"Data from {motherboard_number2} not found")

    out_file_name = (
        os.path.basename(files_all1[0])[:-4]
        + "-"
        + os.path.basename(files_all2[-1])[:-4]
    )

    # Check if '.feather' file with timestamps differences already exists
    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )
    utils.file_rewrite_handling(feather_file, rewrite)

    # Numbered '.feather' files are intermediate steps that a finished
    # run combines and removes; any left over belong to an aborted run
    # of the same data and would show up as duplicates
    leftovers = glob.glob(
        os.path.join(path, "delta_ts_data", f"{out_file_name}_*.feather")
    )
    if leftovers:
        print(
            f"\nRemoving {len(leftovers)} unfinished intermediate "
            "'.feather' file(s) from an earlier, aborted run."
        )
        for leftover in leftovers:
            os.remove(leftover)

    # Normalize pixel input: accept [p1, p2] or [[p1a, ...], [p2a, ...]]
    if isinstance(pixels[0], list):
        pixels_left = pixels[0]
        pixels_right = pixels[1]
    else:
        pixels_left = [pixels[0]]
        pixels_right = [pixels[1]]

    # Second-board raw pixel for each requested full-sensor right pixel
    pix_right_remapped = {
        p: _remap_full_sensor_pixel(p) for p in pixels_right
    }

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

    # The counter runs free from the moment the FPGA was configured, so
    # starting another acquisition mid-run restarts it from zero. The
    # files then fall into stretches, each with its own timeline and its
    # own offset to the other board; every stretch is reduced on its own
    # and the differences are saved together. A single file whose
    # counter jumped is left out instead of invalidating the run.
    segments1, left_out1 = _timeline_segments(
        first_ticks1, last_ticks1, reasons1
    )
    segments2, left_out2 = _timeline_segments(
        first_ticks2, last_ticks2, reasons2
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
                f"\nThe absolute-timestamp counter of {board} restarts "
                f"{len(segments) - 1} time(s), so the run is "
                f"{len(segments)} separate acquisitions; each is reduced "
                "on its own timeline"
            )
            for number, part in enumerate(segments):
                duration = (
                    float(ticks_last[part[-1]] - ticks_first[part[0]])
                    * _ABS_TICK_PS
                    / 1e12
                )
                print(
                    f"    stretch {number + 1}: {part.size} files, "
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

    # The acquisitions are restarted on both boards at once, so the
    # stretches go together in order. Their lengths are compared as a
    # check, since a stretch of one board paired with the wrong stretch
    # of the other would simply find no coincidences.
    if len(segments1) != len(segments2):
        print(
            f"\nWarning: {motherboard_number1} has {len(segments1)} "
            f"stretch(es) and {motherboard_number2} has {len(segments2)}; "
            "pairing them in order and leaving the surplus out."
        )
    segment_pairs = list(zip(segments1, segments2))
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

    # Reduce one stretch: find its board-to-board offset, then go
    # through its files pairing them with the other board by time.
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

    def reduce_segment(
        files_all1,
        first_ticks1,
        last_ticks1,
        files_all2,
        first_ticks2,
        last_ticks2,
        supplied_epoch_ps=None,
    ):
        """Save the timestamp differences of one stretch of the run.

        Parameters
        ----------
        files_all1, files_all2 : list
            The stretch's data files of the two boards.
        first_ticks1, last_ticks1 : numpy.ndarray
            First and last absolute tick of each of 'files_all1'.
        first_ticks2, last_ticks2 : numpy.ndarray
            First and last absolute tick of each of 'files_all2'.
        supplied_epoch_ps : float, optional
            Board-to-board offset (ps) measured beforehand for this
            stretch. The default is None, in which case it is searched
            for.

        Returns
        -------
        dict or None
            What was found for this stretch, or None if its offset could
            not be located.
        """
        nonlocal ft_file_number

        # The counter steps by one full cycle each acquisition cycle, and
        # each board latches its acquisition starts on service
        # half-cycles of the shared clock, so the offset is a whole
        # number of half-cycles plus a fixed remainder. The remainder is
        # the difference of the two boards' acquisition starts, taken
        # file by file down the stretch - each stretch begins where that
        # acquisition began on each board, so its files line up. The
        # difference itself drifts as the two acquisitions slip apart,
        # but it drifts in whole half-cycles, which leaves the remainder
        # steady.
        step = increment // 2
        step_ps = float(step) * _ABS_TICK_PS
        together = min(first_ticks1.size, first_ticks2.size)
        remainder = np.mod(
            first_ticks2[:together] - first_ticks1[:together], step
        )
        # a median taken the way round the grid, so that remainders just
        # above zero do not average with ones just below the full step
        centred = np.mod(remainder - remainder[0] + step // 2, step)
        phase = float(
            np.mod(np.median(centred) - step // 2 + remainder[0], step)
        )
        phase_ps = phase * _ABS_TICK_PS
        # How far the acquisition starts wander is how well they pin the
        # offset. A robust spread would hide the wander, because it is a
        # slow walk rather than scatter - the two boards make their own
        # acquisition period from their own clock, and the periods differ
        # by parts in ten million - so the bulk range is taken instead.
        low_end, high_end = np.percentile(centred, [5, 95])
        wander = float(high_end - low_end) / 2.0 * _ABS_TICK_PS
        # even a steady phase is only known to the tick it was counted in
        phase_uncertainty_ps = max(wander, _ABS_TICK_PS / 2.0)
        if wander > 1e3:
            print(
                f"\nThe difference of the two boards' acquisition starts "
                f"wanders by {wander / 1e3:.2f} ns around the half-cycle "
                "grid, so the file headers place the offset no better than "
                "that. A coincidence peak found in the differences settles "
                "it; a peak too weak to find cannot be placed without a "
                "synchronisation measurement passed in as "
                "'known_offset_ps'."
            )

        # An offset measured beforehand is used as it stands. The
        # counters restart whenever an FPGA is configured, so such a
        # value holds only for the acquisition it was measured in.
        given_epoch_ps = None
        if supplied_epoch_ps is not None:
            given_epoch_ps = float(supplied_epoch_ps)
            apart = abs(
                (given_epoch_ps - phase_ps + step_ps / 2) % step_ps
                - step_ps / 2
            )
            print(
                "\n> > > Using the board-to-board offset given as "
                f"'known_offset_ps', {given_epoch_ps / 1e12:.9f} s; "
                "not searching for it < < <"
            )
            if apart > max(4.0 * phase_uncertainty_ps, 1e3):
                print(
                    f"\n! ! ! It sits {apart / 1e3:.1f} ns from where this "
                    "stretch's own acquisition starts put it, further than "
                    f"they wander ({phase_uncertainty_ps / 1e3:.1f} ns). It "
                    "most likely belongs to another acquisition: the "
                    "absolute-timestamp counters restart whenever an FPGA "
                    "is configured, and an offset holds only for the run it "
                    "was measured in ! ! !"
                )

        # Locate the whole number of half-cycles. Both the significance of
        # the true lag and the work grow with the data pooled - as the
        # square root of the files for the first, linearly for the second -
        # so pool as many files as fit the budgets rather than a token few.
        # The window matters as much: accidental pairs grow with it while
        # the coincidences do not, so search within 'delta_window', where
        # the peak has to be anyway for the differences to be saved.
        files_available = min(len(files_all1), len(files_all2))
        search_window = min(scan_window, delta_window)
        file_cap = files_available
        if offset_files is not None:
            file_cap = min(file_cap, max(int(offset_files), 1))

        def pool_the_beams(photon_cap, pair_budget):
            """Pool both boards' photons file by file, within budgets.

            The files of the two boards are unpacked one number at a
            time and their photons kept until a budget is reached: the
            memory one, since both pools are held at once and a long run
            holds hundreds of millions of photons, or the work one,
            since every pair of photons of the two boards is looked at.
            How many photons a file holds is not known before it is
            unpacked, and the count rate varies down the run, so the
            budgets are watched as the files come in rather than
            extrapolated from the first file.

            Parameters
            ----------
            photon_cap : float
                Upper limit on the photons kept per board.
            pair_budget : float
                Upper limit on the pairs the search would then look at.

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
            # pairs per photon of one board per photon of the other
            pairs_per_photon = 2.0 * search_window / step_ps
            progress = tqdm(
                total=file_cap, desc="Pooling files for the offset search"
            )
            try:
                for file_number in range(file_cap):
                    per_file_left, _ = _unpack_board_file(
                        files_all1[file_number],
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
                    )
                    per_file_right, _ = _unpack_board_file(
                        files_all2[file_number],
                        daughterboard_number,
                        motherboard_number2,
                        firmware_version,
                        timestamps,
                        list(pix_right_remapped.values()),
                        pixel_coordinates,
                        calib2,
                        offset2,
                        apply_calibration,
                        include_offset,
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
                        or photons_left * photons_right * pairs_per_photon
                        >= pair_budget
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
                raise RuntimeError(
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

        cycle_lag_N = None
        offset_from = "coincidence peak"
        left_pool = right_pool = None
        number_of_files = 0
        photon_cap = _OFFSET_SEARCH_PHOTON_BUDGET
        pair_budget = _OFFSET_SEARCH_PAIR_BUDGET
        if given_epoch_ps is not None:
            delta_epoch_ps = given_epoch_ps
            cycle_lag_N = int(round((given_epoch_ps - phase_ps) / step_ps))
            peak_offset_ps = float("nan")
            offset_from = "supplied"
        # 'range(0)' when the offset was given: the search is skipped
        for attempt in range(3 if cycle_lag_N is None else 0):
            print(
                "\n> > > Locating the board-to-board offset from the first "
                f"files of each board, up to {photon_cap:.0f} photons per "
                "board < < <"
            )
            left_pool, right_pool, number_of_files = pool_the_beams(
                photon_cap, pair_budget
            )

            pairs = (
                left_pool.size
                * right_pool.size
                * 2.0
                * search_window
                / step_ps
            )
            print(
                f"    {left_pool.size} and {right_pool.size} photons from "
                f"{number_of_files} of the {files_available} files of each "
                f"board, making {pairs:.0f} pairs to look at"
            )
            if pairs > 4 * _OFFSET_SEARCH_PAIR_BUDGET:
                print(
                    "    - more than the budget calls for, so this will "
                    "take a while"
                )

            # The photons themselves say where the two boards' cycles
            # sit relative to one another, whatever the file headers
            # say. It is only good to about a microsecond, but it
            # catches a header-based offset that is wrong outright -
            # which happens when the two lists of files do not cover
            # the same stretch of the run.
            from_photons, sharpness = _sub_cycle_offset(
                left_pool, right_pool, 2.0 * step_ps
            )
            if np.isfinite(from_photons):
                # only the remainder is compared: which half-cycle the
                # offset falls in is what the search itself settles
                apart = abs(
                    (phase_ps - from_photons + step_ps / 2) % step_ps
                    - step_ps / 2
                )
                # What the photons can resolve is set by how sharply the
                # acquisition pattern turns over: two gates half a cycle
                # wide correlate into a triangle that is very flat at
                # its apex, so a few per mille of the half-cycle is as
                # close as this gets. Only a grossly wrong offset is
                # worth reporting - anything tighter cries wolf.
                if apart > max(0.01 * step_ps, 3 * search_window):
                    print(
                        "\nWarning: the acquisition starts put the offset "
                        f"at {phase_ps / 1e9:.6f} ms within the half-cycle, "
                        "but the photons' own acquisition pattern puts it "
                        f"{apart / 1e6:.1f} us away from that. The two "
                        "boards' files may not cover the same stretch of "
                        "the run, and the offset may be wrong."
                    )

            counts, lag_low = _locate_cycle_lag(
                left_pool,
                right_pool,
                phase_ps,
                step_ps,
                search_window,
                _OFFSET_SEARCH_PAIRS_PER_BLOCK,
            )
            background = _local_background(counts)
            significance = (counts - background) / np.sqrt(
                np.maximum(background, 1.0)
            )

            # The most populated lag is not always the true one, so the
            # best few are checked in turn. At the true offset the
            # differences pile up in a narrow peak - but a measurement
            # can be a null, with the boards correctly aligned and no
            # coincidences to show for it, so a lag without a peak is
            # kept as a fallback when the pairs single it out sharply.
            # What must be ruled out is a lag that merely lines up two
            # stretches of data that do not overlap in time, and that
            # shows as a broad hump of lags rather than one lag.
            near_background = _local_background(counts, half_width=5)
            fallback = None
            for best in np.argsort(significance)[::-1][
                :_OFFSET_SEARCH_CANDIDATES
            ]:
                best = int(best)
                if significance[best] < 5 or counts[best] < 10:
                    break
                candidate_epoch_ps = phase_ps + (lag_low + best) * step_ps
                position, peak_sigma, peak_height = _peak_significance(
                    _gather_within_window(
                        left_pool,
                        right_pool,
                        candidate_epoch_ps,
                        delta_window,
                        max_pairs=_PEAK_TEST_PAIR_LIMIT,
                    ),
                    delta_window,
                )
                print(
                    f"\nCycle lag N={lag_low + best}: {counts[best]} pairs "
                    f"within +-{search_window / 1e3:.2f} ns of it (background "
                    f"~{background[best]:.0f}, {significance[best]:.0f} sigma "
                    "above it)"
                )
                if np.isfinite(position):
                    print(
                        f"    the differences peak {position / 1e3:+.2f} ns "
                        f"from it: {peak_height} of them in the tallest bin, "
                        f"{peak_sigma:.0f} sigma above the flat part of the "
                        f"+-{delta_window / 1e3:.0f} ns window"
                    )
                if peak_sigma >= 5 and peak_height >= 8:
                    cycle_lag_N = int(lag_low + best)
                    delta_epoch_ps = candidate_epoch_ps
                    peak_offset_ps = position
                    offset_from = "coincidence peak"
                    break
                # Is this one lag standing out, or the top of a hump?
                # The lags next to it are often a little raised as well -
                # a correlation that reaches over a few cycles - so what
                # counts is that the lag rises far above its neighbours
                # compared with how much they rise above the rest.
                above_neighbours = counts[best] - near_background[best]
                neighbours_lift = near_background[best] - background[best]
                broad = above_neighbours < max(
                    2 * neighbours_lift,
                    5 * np.sqrt(max(near_background[best], 1.0)),
                )
                if broad:
                    print(
                        "    and the lags around it are raised too, so this "
                        "is where two stretches of data line up rather than "
                        "the offset: the pooled files may not overlap in time"
                    )
                elif fallback is None:
                    print(
                        "    no coincidence peak, but this one lag stands "
                        "out sharply from its neighbours - kept in case no "
                        "lag has a peak"
                    )
                    fallback = (int(lag_low + best), candidate_epoch_ps)
                else:
                    print(
                        "    no narrow peak and nothing to single this lag "
                        "out, so it is not the offset"
                    )

            # A null measurement still needs its offset: without a peak
            # anywhere, the sharpest lag is used, since the pair density
            # peaks where the two boards' acquisitions overlap best.
            if cycle_lag_N is None and fallback is not None:
                cycle_lag_N, delta_epoch_ps = fallback
                peak_offset_ps = float("nan")
                offset_from = "pair density"
                print(
                    f"\n! ! ! No coincidence peak at any lag. Taking N="
                    f"{cycle_lag_N} from the pair density instead: the "
                    "differences are saved, but nothing here confirms the "
                    "two beams are conjugate ! ! !"
                )

            if cycle_lag_N is not None:
                break
            # More data for a weak signal, but never more than the
            # memory ceiling: a run of a thousand files holds photons by
            # the hundred million, and both boards' pools are held at
            # once. Once the ceiling is reached there is nothing left to
            # try, and the search has to be told the offset instead.
            if (
                number_of_files >= file_cap
                or photon_cap >= _OFFSET_SEARCH_PHOTON_MAX
            ):
                break
            del left_pool, right_pool, counts
            left_pool = right_pool = None
            photon_cap = min(4 * photon_cap, _OFFSET_SEARCH_PHOTON_MAX)
            pair_budget *= 4
            print(
                "\nNo offset found yet, repeating the search with up to "
                f"{photon_cap:.0f} photons per board - more data than the "
                "budget calls for, so this will take longer."
            )

        if cycle_lag_N is None:
            header_epoch_ps = (
                float(first_ticks2[0] - first_ticks1[0]) * _ABS_TICK_PS
            )
            print(
                "\nNo significant coincidence offset was found for this "
                "stretch. Either the two beams are not conjugate, one arm is "
                "blocked, the boards were not both locked to the shared "
                "external clock (check that both read EXT LOCKED at the same "
                "frequency), or too few files were used for the search - try "
                "increasing 'offset_files'. For reference, the first files' "
                f"absolute timestamps differ by {header_epoch_ps / 1e12:.6f} "
                "s, which is the offset plus however far apart the two "
                "acquisitions were started."
            )
            return None
        print(
            "Board-to-board offset Delta_epoch = "
            f"{delta_epoch_ps / 1e12:.6f} s"
        )

        # The differences are saved relative to Delta_epoch, so a peak
        # sits at 'peak_offset_ps' inside the saved window rather than at
        # zero. Adding the two gives the offset to within the width of
        # the peak, which is what a synchronisation measurement is for:
        # feed it back as 'known_offset_ps' to place a peak that is too
        # weak to find on its own.
        refined_epoch_ps = float(delta_epoch_ps)
        if np.isfinite(peak_offset_ps):
            # the coarse histogram places the peak only to its own bin,
            # so the differences around it are averaged to do better
            if left_pool is not None:
                peak_offset_ps = _refine_peak_position(
                    _gather_within_window(
                        left_pool,
                        right_pool,
                        delta_epoch_ps,
                        delta_window,
                        max_pairs=_PEAK_TEST_PAIR_LIMIT,
                    ),
                    peak_offset_ps,
                    2.0 * delta_window / _PEAK_BINS,
                )
            refined_epoch_ps += float(peak_offset_ps)
            print(
                "    the coincidence peak refines it to "
                f"{refined_epoch_ps:.0f} ps; pass this back as "
                "'known_offset_ps' to reduce another measurement of the "
                "same acquisition, made without configuring either FPGA "
                "in between"
            )
        elif offset_from != "supplied":
            print(
                "    with no coincidence peak this is the offset only to "
                f"within {phase_uncertainty_ps / 1e3:.1f} ns; a peak "
                "narrower than that cannot be placed from this data alone"
            )

        # The difference of the two boards' first absolute timestamps is
        # Delta_epoch plus however far apart the two acquisitions were
        # started, so comparing the two gives that start delay
        header_epoch_ps = (
            float(first_ticks2[0] - first_ticks1[0]) * _ABS_TICK_PS
        )
        start_delay_ps = header_epoch_ps - delta_epoch_ps
        print(
            "    the first files' absolute timestamps differ by "
            f"{header_epoch_ps / 1e12:.6f} s, so the two acquisitions were "
            f"started {abs(start_delay_ps) / 1e9:.1f} ms apart"
        )

        # Pair the files by their absolute timestamps rather than by number
        paired_files = _pair_files_by_time(
            first_ticks1,
            last_ticks1,
            first_ticks2,
            last_ticks2,
            delta_epoch_ps,
        )
        together = np.nonzero(paired_files >= 0)[0]
        file_drift = 0
        if together.size:
            first_pair, last_pair = int(together[0]), int(together[-1])
            file_drift = (int(paired_files[last_pair]) - last_pair) - (
                int(paired_files[first_pair]) - first_pair
            )
            print(
                "    pairing the files by their absolute timestamps, "
                f"{os.path.basename(files_all1[first_pair])} of "
                f"{motherboard_number1} was written together with "
                f"{os.path.basename(files_all2[paired_files[first_pair]])} of "
                f"{motherboard_number2}, and "
                f"{os.path.basename(files_all1[last_pair])} with "
                f"{os.path.basename(files_all2[paired_files[last_pair]])}"
            )
            if file_drift:
                slower = (
                    motherboard_number2
                    if file_drift < 0
                    else motherboard_number1
                )
                print(
                    f"    the acquisitions drift apart by {abs(file_drift)} "
                    f"files over the run ({slower} writes files more slowly); "
                    "the files are paired by time, so no coincidence is lost"
                )
            without = int((paired_files < 0).sum())
            if without:
                print(
                    f"    {without} files of {motherboard_number1} overlap no "
                    f"file of {motherboard_number2} at all: it recorded "
                    "nothing while those were being written"
                )

        del left_pool, right_pool

        # Go file by file: unpack one file of the first board, unpack the
        # files of the second board that overlap it in time, calculate the
        # differences for every pixel pair, save them into a numbered
        # '.feather' file - so that data are not lost in the case of failure
        # close to the end, as in
        # 'calculate_and_save_timestamp_differences' - and only then move on
        # to the next file. The numbered files are combined into a single one
        # at the end.
        delta_ts_path = os.path.join(path, "delta_ts_data")
        os.makedirs(delta_ts_path, exist_ok=True)

        # A photon time is 'tick * 7500 ps + fine part', and the offset
        # calibration can push the fine part outside its own cycle, so the
        # tick range of a file is padded by a full cycle while looking for
        # the files of the second board that overlap a given file of the
        # first one.
        margin = float(increment) * _ABS_TICK_PS + delta_window
        right_low = first_ticks2.astype(np.float64) * _ABS_TICK_PS - margin
        right_high = last_ticks2.astype(np.float64) * _ABS_TICK_PS + margin

        # Files of the second board already unpacked, so that a file shared
        # by two consecutive files of the first board is unpacked once
        right_cache = {}
        raw_pixels_right = list(pix_right_remapped.values())

        without_partner = 0

        for file_number, file1 in enumerate(
            tqdm(files_all1, desc="Calculating and saving delta ts")
        ):
            # Straight from the headers: if the second board was not
            # acquiring while this file was written, there is nothing to
            # pair its photons with, and 260 MB need not be unpacked to
            # find that out
            reach_low = (
                float(first_ticks1[file_number]) * _ABS_TICK_PS
                + delta_epoch_ps
                - margin
            )
            reach_high = (
                float(last_ticks1[file_number]) * _ABS_TICK_PS
                + delta_epoch_ps
                + margin
            )
            if not np.any(
                (right_high >= reach_low) & (right_low <= reach_high)
            ):
                without_partner += 1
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
            )
            photons_left = [p for p in pixels_left if left_now[p].size]
            if not photons_left:
                continue

            # Files of the second board that can hold a partner of a photon
            # of this file
            low = min(left_now[p][0] for p in photons_left) + delta_epoch_ps
            high = max(left_now[p][-1] for p in photons_left) + delta_epoch_ps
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
                        files_all2[file_number2],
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
                        delta_epoch_ps,
                        delta_window,
                    )
                    key = f"{pix_left},{pix_right}"
                    deltas_all[key] = diffs
                    pair_counts[key] += int(diffs.size)
            del left_now, right_now

            # Save the differences of this file into their own numbered
            # '.feather' file, so that data are not lost in the case of
            # failure close to the end. Unlike in
            # 'calculate_and_save_timestamp_differences', an existing file is
            # never read back and appended to: re-reading a 100 MB '.feather'
            # and concatenating it costs several hundred MB of memory, while
            # writing once costs one file's worth of differences.
            delta_ts = _wide_feather_table(deltas_all)
            del deltas_all
            ft.write_feather(
                delta_ts,
                os.path.join(
                    delta_ts_path, f"{out_file_name}_{ft_file_number}.feather"
                ),
            )
            ft_file_number += 1
            del delta_ts

        if without_partner:
            print(
                f"\n{without_partner} of {len(files_all1)} files of "
                f"{motherboard_number1} were written while "
                f"{motherboard_number2} was not acquiring and hold no "
                "coincidences; they were not unpacked"
            )

        return {
            "files1": len(files_all1),
            "files2": len(files_all2),
            "offset_from": offset_from,
            "cycle_lag_N": cycle_lag_N,
            "delta_epoch_ps": float(delta_epoch_ps),
            "delta_epoch_s": float(delta_epoch_ps / 1e12),
            "refined_epoch_ps": float(refined_epoch_ps),
            "peak_offset_ps": peak_offset_ps,
            "phase_wander_ps": float(phase_uncertainty_ps),
            "start_delay_ps": float(start_delay_ps),
            "file_drift": int(file_drift),
        }

    # An offset measured beforehand: one value for the whole run, or one
    # per stretch. Each stretch has its own counter epoch, so one value
    # can only be right for one of them.
    if known_offset_ps is None:
        given_offsets = [None] * len(segment_pairs)
    elif np.ndim(known_offset_ps) == 0:
        given_offsets = [float(known_offset_ps)] * len(segment_pairs)
        if len(segment_pairs) > 1:
            print(
                f"\nWarning: one 'known_offset_ps' was given but the run is "
                f"{len(segment_pairs)} separate acquisitions, each with its "
                "own counter epoch. It can hold for at most one of them; "
                "give one value per stretch, or None for the ones to search."
            )
    else:
        given_offsets = [
            None if value is None else float(value)
            for value in known_offset_ps
        ]
        if len(given_offsets) != len(segment_pairs):
            raise ValueError(
                f"'known_offset_ps' has {len(given_offsets)} values but the "
                f"run is {len(segment_pairs)} stretch(es); give one value "
                "per stretch, using None for the ones to search for."
            )

    segment_results = []
    for number, (part1, part2) in enumerate(segment_pairs):
        if len(segment_pairs) > 1:
            print(
                f"\n> > > Stretch {number + 1} of {len(segment_pairs)}: "
                f"{part1.size} files of {motherboard_number1} and "
                f"{part2.size} of {motherboard_number2} < < <"
            )
        outcome = reduce_segment(
            [files_all1[i] for i in part1],
            first_ticks1[part1],
            last_ticks1[part1],
            [files_all2[i] for i in part2],
            first_ticks2[part2],
            last_ticks2[part2],
            supplied_epoch_ps=given_offsets[number],
        )
        if outcome is None:
            print(
                f"    stretch {number + 1} gave no offset and is left out "
                "of the result"
            )
            continue
        segment_results.append(outcome)

    if not segment_results:
        raise RuntimeError(
            "No stretch of the run yielded a board-to-board offset, so no "
            "timestamp differences could be calculated."
        )

    # Combine the numbered feather files into a single one; the helper
    # changes the working directory, so restore it afterwards
    cwd = os.getcwd()
    try:
        _combine_intermediate_feather_files(path, out_file_name=out_file_name)
    finally:
        os.chdir(cwd)

    if os.path.isfile(feather_file):
        print(
            "\n> > > Timestamp differences are saved as "
            f"{out_file_name}.feather in "
            f"{os.path.join(path, 'delta_ts_data')} < < <"
        )
    else:
        print("File wasn't generated. Check input parameters.")

    # The values of the longest stretch are reported at the top level,
    # with every stretch in 'segments'
    largest = max(segment_results, key=lambda part: part["files1"])
    return {
        "feather": feather_file,
        "segments": segment_results,
        "cycle_lag_N": largest["cycle_lag_N"],
        "delta_epoch_ps": largest["delta_epoch_ps"],
        "delta_epoch_s": largest["delta_epoch_s"],
        "refined_epoch_ps": largest["refined_epoch_ps"],
        "peak_offset_ps": largest["peak_offset_ps"],
        "phase_wander_ps": largest["phase_wander_ps"],
        "offset_from": largest["offset_from"],
        "start_delay_ps": largest["start_delay_ps"],
        "file_drift": largest["file_drift"],
        "pair_counts": pair_counts,
    }


# ---------------------------------------------------------------------
# A cleaned-up full-sensor reduction. Everything below belongs to
# 'calculate_and_save_timestamp_differences_full_sensor_alt_clean';
# the '_alt' function above is left exactly as it was.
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


def _peak_shape(differences, window, bin_ps: float = _PEAK_BIN_PS):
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
    """
    if differences.size == 0:
        return float("nan"), float("nan"), 0.0, 0, 0.0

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

    return position, sigma, significance, height, in_peak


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
    within one counter the time from one file to the next has to agree
    with the ticks, so a stretch is cut where the two disagree. File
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

    order = sorted(usable, key=lambda number: (first_ticks[number],
                                               last_ticks[number]))
    tracks = []
    reach = []
    reach_time = []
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
                by_ticks = (
                    float(last_ticks[number] - reach[track])
                    * _ABS_TICK_PS
                    / 1e12
                )
                by_clock = float(mtimes[number] - reach_time[track])
                # the file times are only good to a second or so, and a
                # file is written a little after the cycles it holds
                if abs(by_clock - by_ticks) > 0.1 * by_ticks + 5.0:
                    continue
            tracks[track].append(number)
            reach[track] = last_ticks[number]
            if use_times:
                reach_time[track] = mtimes[number]
            placed = True
            break
        if not placed:
            tracks.append([number])
            reach.append(last_ticks[number])
            reach_time.append(mtimes[number] if use_times else 0.0)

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
):
    """Calculate and save cross-board timestamp differences to '.feather'.

    Unpacks data from both sensor halves/both FPGAs, finds the constant
    board-to-board offset automatically from the absolute timestamps,
    calculates timestamp differences for the requested pixels around
    that offset, and saves them into a '.feather' table. Works with
    firmware versions "2212s" and "2212b".

    This is 'calculate_and_save_timestamp_differences_full_sensor_alt'
    with the offset search made independent of what the caller wants
    saved, and with the saved differences centred on the coincidence
    peak. In that function

    - the search tolerance was 'min(scan_window, delta_window)', so
      asking for a wider window to be saved also widened the search and
      let it settle on a noise lag,
    - the peak test always cut the saved window into 200 bins, so the
      bin width followed the window - 500 ps across +-50 ns but 5 ns
      across +-500 ns - and diluted a 200 ps peak out of existence,
      while nothing required the peak to be narrow, so a broad rise
      filling the window could be taken for one,
    - the differences were saved around the acquisition-start grid
      rather than around the peak, so the peak sat wherever the
      physical delay put it: tens or hundreds of ns from zero, close to
      the edge of the window or outside it, and at a different place in
      every stretch of a run, so that stretches could not be
      histogrammed together.

    Here the search runs at a ladder of tolerances of its own; the peak
    test bins at a fixed width in ps, asks the peak to have a measurable
    width, and sets its threshold from the false-alarm probability of the
    whole test rather than from a flat number of sigma; and the
    differences are saved relative to the peak, so that a peak found at
    all lands at zero whatever window was asked for. 'known_offset_ps'
    is gone: the counters restart whenever an FPGA is configured, so an
    offset from an earlier acquisition is never the offset of this one.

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
        differences saved per pixel pair).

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
    if firmware_version == "2212s":
        pixel_coordinates = np.arange(256).reshape(4, 64).T
    elif firmware_version == "2212b":
        pixel_coordinates = np.arange(256).reshape(64, 4)
    else:
        raise ValueError(
            "'firmware_version' is not recognized, use '2212s' or '2212b'"
        )

    # Collect data files from both boards. The file names carry a
    # counter the GUI restarts, so sorting by name is not the same as
    # sorting by the time of acquisition - which is why the stretches of
    # the run are worked out from the absolute timestamps rather than
    # from the order the files come in. Sorting by name is kept because
    # the '.feather' name is reconstructed from it by the fit functions.
    files_all1 = sorted(
        glob.glob(os.path.join(path, motherboard_number1, "*.dat*")),
        key=os.path.basename,
    )
    files_all2 = sorted(
        glob.glob(os.path.join(path, motherboard_number2, "*.dat*")),
        key=os.path.basename,
    )
    if not files_all1:
        raise FileNotFoundError(f"Data from {motherboard_number1} not found")
    if not files_all2:
        raise FileNotFoundError(f"Data from {motherboard_number2} not found")

    timestamps = _resolve_timestamps(files_all1, files_all2, timestamps)

    out_file_name = (
        os.path.basename(files_all1[0])[:-4]
        + "-"
        + os.path.basename(files_all2[-1])[:-4]
    )

    # Check if '.feather' file with timestamps differences already exists
    feather_file = os.path.join(
        path, "delta_ts_data", f"{out_file_name}.feather"
    )
    utils.file_rewrite_handling(feather_file, rewrite)

    # Numbered '.feather' files are intermediate steps that a finished
    # run combines and removes; any left over belong to an aborted run
    # of the same data and would show up as duplicates
    leftovers = glob.glob(
        os.path.join(path, "delta_ts_data", f"{out_file_name}_*.feather")
    )
    if leftovers:
        print(
            f"\nRemoving {len(leftovers)} unfinished intermediate "
            "'.feather' file(s) from an earlier, aborted run."
        )
        for leftover in leftovers:
            os.remove(leftover)

    # Normalize pixel input: accept [p1, p2] or [[p1a, ...], [p2a, ...]]
    if isinstance(pixels[0], list):
        pixels_left = list(dict.fromkeys(pixels[0]))
        pixels_right = list(dict.fromkeys(pixels[1]))
    else:
        pixels_left = [pixels[0]]
        pixels_right = [pixels[1]]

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

    # The acquisitions are restarted on both boards at once, so the
    # stretches go together in order. Their lengths are compared as a
    # check, since a stretch of one board paired with the wrong stretch
    # of the other would simply find no coincidences.
    if len(segments1) != len(segments2):
        print(
            f"\nWarning: {motherboard_number1} has {len(segments1)} "
            f"stretch(es) and {motherboard_number2} has {len(segments2)}; "
            "pairing them in order and leaving the surplus out."
        )
    segment_pairs = list(zip(segments1, segments2))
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

    # The tolerances the offset search is tried at, tightest first
    if scan_window is None:
        rungs = sorted(
            {
                min(float(window), float(delta_window))
                for window in _SEARCH_WINDOW_LADDER
            }
        )
    else:
        rungs = [min(float(scan_window), float(delta_window))]

    def locate_segment(files1, ticks1, ends1, files2, ticks2, ends2):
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
        low_end, high_end = np.percentile(centred, [5, 95])
        wander = float(high_end - low_end) / 2.0 * _ABS_TICK_PS
        # even a steady phase is only known to the tick it was counted in
        phase_uncertainty_ps = max(wander, _ABS_TICK_PS / 2.0)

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
                raise RuntimeError(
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

        outcome = None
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

            for window in rungs:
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
                needed = _significance_needed(searched_bins)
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

        # Files of the second board already unpacked, so that a file
        # shared by two consecutive files of the first board is unpacked
        # once
        right_cache = {}
        without_partner = 0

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
        }
        # 'outcome' carries the offset in the stretch's own frame; the
        # reported one is on the board's counter
        outcome.pop("delta_epoch_ps", None)
        result.update(outcome)
        return result

    # Locate every stretch first, and only then decide which to save
    located = []
    for number, (part1, part2) in enumerate(segment_pairs):
        if len(segment_pairs) > 1:
            print(
                f"\n> > > Stretch {number + 1} of {len(segment_pairs)}: "
                f"{part1.size} files of {motherboard_number1} and "
                f"{part2.size} of {motherboard_number2} < < <"
            )
        located.append(
            locate_segment(
                [files_all1[i] for i in part1],
                first_ticks1[part1],
                last_ticks1[part1],
                [files_all2[i] for i in part2],
                first_ticks2[part2],
                last_ticks2[part2],
            )
        )
        if located[-1] is None:
            print(
                f"    stretch {number + 1} gave no offset and is left out "
                "of the result"
            )

    # A stretch whose offset came from the pair density has its
    # differences centred on a guess, so its peak - if it has one - is
    # not at zero and its accidentals are not centred either. On its own
    # that is a null measurement and worth saving. Together with a
    # stretch that does have a peak it is only dilution, and the two
    # cannot be told apart afterwards inside one '.feather', so the
    # unconfirmed ones are left out.
    confirmed = [
        number
        for number, found in enumerate(located)
        if found is not None
        and found["outcome"]["offset_from"] == "coincidence peak"
    ]
    if confirmed and len(confirmed) < sum(
        1 for found in located if found is not None
    ):
        left_out_stretches = [
            number
            for number, found in enumerate(located)
            if found is not None and number not in confirmed
        ]
        print(
            f"\n! ! ! {len(confirmed)} of {len(segment_pairs)} stretches "
            "have a confirmed coincidence peak. The differences of stretch"
            f"(es) {[n + 1 for n in left_out_stretches]} are NOT saved: "
            "their offset came from the pair density, so they would only "
            "add accidentals at an unknown offset to the same table, and "
            "nothing could separate them afterwards. Reduce them on their "
            "own if you want them ! ! !"
        )
        to_save = confirmed
    else:
        to_save = [
            number for number, found in enumerate(located)
            if found is not None
        ]

    segment_results = []
    for number in to_save:
        if len(segment_pairs) > 1:
            print(
                f"\n> > > Saving stretch {number + 1} of "
                f"{len(segment_pairs)} < < <"
            )
        saved_before = sum(pair_counts.values())
        outcome = save_segment(located[number])
        outcome["stretch"] = number + 1
        outcome["differences_saved"] = int(
            sum(pair_counts.values()) - saved_before
        )
        segment_results.append(outcome)

    if not segment_results:
        raise RuntimeError(
            "No stretch of the run yielded a board-to-board offset, so no "
            "timestamp differences could be calculated."
        )

    # Combine the numbered feather files into a single one; the helper
    # changes the working directory, so restore it afterwards
    cwd = os.getcwd()
    try:
        _combine_intermediate_feather_files(path, out_file_name=out_file_name)
    finally:
        os.chdir(cwd)

    if os.path.isfile(feather_file):
        print(
            "\n> > > Timestamp differences are saved as "
            f"{out_file_name}.feather in "
            f"{os.path.join(path, 'delta_ts_data')} < < <"
        )
    else:
        print("File wasn't generated. Check input parameters.")

    if len(segment_results) > 1:
        print("\nWhat every saved stretch came to:")
        for part in segment_results:
            print(
                f"    stretch {part['stretch']}: Delta_epoch "
                f"{part['refined_epoch_ps'] / 1e12:.9f} s from the "
                f"{part['offset_from']}, peak sigma "
                f"{part['peak_sigma_ps']:.0f} ps, "
                f"{part['differences_saved']} differences saved"
            )

    # The values of the stretch that yielded the most differences are
    # reported at the top level, with every stretch in 'segments'
    largest = max(
        segment_results, key=lambda part: part["differences_saved"]
    )
    summary = {
        "feather": feather_file,
        "timestamps": int(timestamps),
        "cycle_ps": float(cycle_ps),
        "segments": segment_results,
        "pair_counts": pair_counts,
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

    Plots timestamp differences from a '.feather' file as a grid of histograms
    and as a single plot. The plot is saved in the 'results/delta_t' folder,
    which is created (if it does not already exist) in the same folder
    where data are.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files.
    pixels : list
        List of pixel numbers for which the timestamp differences
        should be plotted.
    rewrite : bool
        switch for rewriting the plot if it already exists. used as a
        safeguard to avoid unwanted overwriting of the previous results.
        Switch for rewriting the plot if it already exists. Used as a
        safeguard to avoid unwanted overwriting of the previous results.
    ft_file : str, optional
        Path to the feather file with timestamp differences. If used,
        the data files in the path are ignored. The default is None.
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
        Color for the plot. The default is 'rebeccapurple'.
    correct_pix_address : bool, optional
        Correct pixel address for the sensor half on side 23 of the
        daughterboard. The default is False.
    pickle_figure : bool, optional
        Switch for pickling the plot. Can be used to extract the plot
        data. The default is False.
    file_offset_abs : str, optional
        Absolute path to the '.npy' file with the offset calibration
        for the particular board. The default is "".

    Raises
    ------
    TypeError
        Only boolean values of 'rewrite' are accepted. The error is
        raised so that the plot does not accidentally gets rewritten.

    Returns
    -------
    None.
    """
    # parameter type check
    if isinstance(rewrite, bool) is not True:
        raise TypeError("'rewrite' should be boolean")
    os.chdir(path)

    if ft_file is not None:
        feather_file_name = ft_file.split(".")[0]
    else:
        files_all = glob.glob("*.dat*")
        files_all.sort(key=os.path.getmtime)
        feather_file_name = files_all[0][:-4] + "-" + files_all[-1][:-4]

        # Check if plot exists and if it should be rewritten
        try:
            os.chdir("results/delta_t")
            if os.path.isfile(f"{feather_file_name}_delta_t_grid.png"):
                if rewrite is True:
                    print(
                        "\n! ! ! Plot of timestamp differences already"
                        "exists and will be rewritten ! ! !\n"
                    )
                else:
                    sys.exit(
                        "\nPlot already exists, 'rewrite' set to 'False', exiting."
                    )
            os.chdir("../..")
        except FileNotFoundError:
            pass

    print(
        "\n> > > Plotting timestamps differences as a grid of histograms < < <"
    )
    print(
        "\n> > > Plotting timestamps differences as a grid of histograms < < <"
    )

    # In the case two lists given - the left and right peaks - _flatten
    # into a single list

    # Save to use in the title
    # pixels_title = np.copy(pixels)

    if correct_pix_address:
        for i, pixel in enumerate(pixels):
            if pixel > 127:
                pixels[i] = 255 - pixels[i]
            else:
                pixels[i] = pixels[i] + 128

    pixels = _flatten(pixels)
    # TODO test
    # pixels_left, pixels_right = utils.pixel_list_transform(pixels)

    if len(pixels) > 2:
        fig, axs = plt.subplots(
            len(pixels) - 1,
            len(pixels) - 1,
            figsize=(5.5 * len(pixels), 5.5 * len(pixels)),
        )
        for ax in axs:
            for x in ax:
                x.axes.set_axis_off()
    else:
        fig = plt.figure()

    # Check if the y limits of all plots should be the same
    if same_y is True:
        y_max_all = 0

    for q, _ in tqdm(enumerate(pixels), desc="Row in plot"):
        for w, _ in enumerate(pixels):
            if w <= q:
                continue
            if len(pixels) > 2:
                axs[q][w - 1].axes.set_axis_on()

            # Read data from Feather file
            if ft_file is not None:
                try:
                    data_to_plot = ft.read_feather(
                        ft_file, columns=[f"{pixels[q]},{pixels[w]}"]
                    ).dropna()
                except ValueError:
                    continue
            else:
                try:
                    data_to_plot = ft.read_feather(
                        f"delta_ts_data/{feather_file_name}.feather",
                        columns=[f"{pixels[q]},{pixels[w]}"],
                    ).dropna()
                except ValueError:
                    continue

            # Prepare the data for the plot
            data_to_plot = np.array(data_to_plot)
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot < range_left)
            )
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot > range_right)
            )

            if file_offset_abs is not None:
                try:
                    data_offset = np.load(file_offset_abs)
                    delay_pix1 = data_offset[pixels[q]]
                    delay_pix2 = data_offset[pixels[w]]
                    data_to_plot = data_to_plot - delay_pix1 + delay_pix2
                except FileNotFoundError:
                    print(
                        "No absolute path to the '.npy' file with "
                        "the offset calibration data was provided. Offset "
                        "calibration is not applied."
                    )
                    pass
            # else:
            #     print(
            #         "No '.npy' file with offset calibration was provided. "
            #         "Offset calibration is not included."
            #     )

            # Bins should be in units of 17.857 ps - average bin width
            # of the LinoSPAD2 TDCs
            try:
                bins = np.arange(
                    np.min(data_to_plot),
                    np.max(data_to_plot),
                    2500 / 140 * multiplier,
                )
            except ValueError:
                print(
                    f"\nCouldn't calculate bins for {q}-{w} pair: "
                    "probably not enough delta ts."
                )
                continue

            if len(pixels) > 2:
                axs[q][w - 1].set_xlabel("\u0394t (ps)")
                axs[q][w - 1].set_ylabel("# of coincidences (-)")
                n, b, p = axs[q][w - 1].hist(
                    data_to_plot,
                    bins=bins,
                    color=color,
                )
            else:
                plt.xlabel("\u0394t (ps)")
                plt.ylabel("# of coincidences (-)")
                n, b, p = plt.hist(
                    data_to_plot,
                    bins=bins,
                    color=color,
                )

            # Find number of timestamps differences in a 2 ns window
            # around the peak (HBT or cross-talk)
            try:
                peak_max_pos = np.argmax(n).astype(np.intc)
                # 2 ns window around peak
                win = int(1000 / ((range_right - range_left) / 100))
                # Integrated peak, computed for inspection only here.
                peak_max = np.sum(  # noqa: F841
                    n[peak_max_pos - win : peak_max_pos + win]
                )
            except ValueError:
                peak_max = 0  # noqa: F841

            if same_y is True:
                try:
                    y_max = np.max(n)
                except ValueError:
                    y_max = 0
                    print("\nCould not find maximum y value\n")
                if y_max_all < y_max:
                    y_max_all = y_max
                if len(pixels) > 2:
                    axs[q][w - 1].set_ylim(0, y_max + 4)
                else:
                    plt.ylim(0, y_max + 4)

            if len(pixels) > 2:
                axs[q][w - 1].set_xlim(range_left - 100, range_right + 100)
                axs[q][w - 1].set_title(
                    f"Pixels {pixels[q]},{pixels[w]}"
                    # f"Pixels {pixels[q]},{pixels[w]}\nPeak in 2 ns "
                    # f"window: {int(peak_max)}"
                )
            else:
                plt.xlim(range_left - 100, range_right + 100)
                # Cut the first x tick label to avoid overlapping with
                # y-axis ticks
                ax = plt.gca()
                ticks = ax.get_xticks()
                tick_labels = ax.get_xticklabels()
                ax.set_xticks(ticks[2:-1], tick_labels[2:-1])

                plt.title(f"Pixels {pixels[q]},{pixels[w]}")

            # Save the figure
            try:
                os.chdir("results/delta_t")
            except FileNotFoundError:
                os.makedirs("results/delta_t")
                os.chdir("results/delta_t")
            fig.tight_layout()  # for perfect spacing between the plots
            plt.savefig(f"{feather_file_name}_delta_t_grid.png")

            os.chdir(path)

    # Pickle the figure if requested
    try:
        os.chdir("results/delta_t")
    except FileNotFoundError:
        os.makedirs("results/delta_t")
        os.chdir("results/delta_t")

    if pickle_figure:
        with open(f"{feather_file_name}_delta_t_grid.pkl", "wb") as f:
            pickle.dump(fig, f)

    print(
        "\n> > > Plot is saved as {file} in {path}< < <".format(
            file=feather_file_name + "_delta_t_grid.png",
            path=path + "/results/delta_t",
        )
    )


def collect_and_plot_timestamp_differences_full_sensor(
    path,
    pixels,
    rewrite: bool,
    range_left: int = -10e3,
    range_right: int = 10e3,
    multiplier: int = 1,
    same_y: bool = False,
    color: str | None = None,
):
    """Collect and plot timestamp differences from a '.feather' file.

    Plots timestamp differences from a '.feather' file as a grid of
    histograms and as a single plot. The plot is saved in the
    'results/delta_t' folder, which is created (if it does not already
    exist) in the same folder where data are.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files.
    pixels : list
        List of pixel numbers for which the timestamp differences
        should be plotted.
    rewrite : bool
        switch for rewriting the plot if it already exists. used as a
        safeguard to avoid unwanted overwriting of the previous results.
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
        Color for the plot. The default is 'rebeccapurple'.

    Raises
    ------
    TypeError
        Only boolean values of 'rewrite' are accepted. The error is
        raised so that the plot does not accidentally gets rewritten.

    Returns
    -------
    None.
    """
    # parameter type check
    if isinstance(rewrite, bool) is not True:
        raise TypeError("'rewrite' should be boolean")
    plt.ioff()
    os.chdir(path)

    # Flatten the input list of pixels: if there are lists of pixels'
    # numbers inside the list, unpack them so that the output is a list
    # of numbers only
    pixels = _flatten(pixels)

    # Get the data files names for finding the appropriate '.feather'
    # file with timestamps differences, checking both options, depending
    # on which board was analyzed first
    folders = glob.glob("*#*")
    os.chdir(folders[0])
    # files_all = sorted(glob.glob("*.dat*"))
    files_all = glob.glob("*.dat*")
    # files_all.sort(key=lambda x: os.path.getmtime(x))
    files_all.sort(key=os.path.getmtime)

    feather_file_name1 = files_all[0][:-4] + "-"
    feather_file_name2 = "-" + files_all[-1][:-4]

    os.chdir(f"../{folders[1]}")
    # files_all = sorted(glob.glob("*.dat*"))
    files_all = glob.glob("*.dat*")
    # files_all.sort(key=lambda x: os.path.getmtime(x))
    files_all.sort(key=os.path.getmtime)

    feather_file_name1 += files_all[-1][:-4]
    feather_file_name2 = files_all[0][:-4] + feather_file_name2
    os.chdir("..")

    # Check if plot exists and if it should be rewritten
    try:
        os.chdir(os.path.join(path, "results/delta_t"))
        if os.path.isfile(f"{feather_file_name1}_delta_t_grid.png"):
            if rewrite is True:
                print(
                    "\n! ! ! Plot of timestamp differences already"
                    "exists and will be rewritten ! ! !\n"
                )
            else:
                sys.exit(
                    "\nPlot already exists, 'rewrite' set to 'False', exiting."
                )

        elif os.path.isfile(f"{feather_file_name2}_delta_t_grid.png"):
            if rewrite is True:
                print(
                    "\n! ! ! Plot of timestamp differences already"
                    "exists and will be rewritten ! ! !\n"
                )
            else:
                sys.exit(
                    "\nPlot already exists, 'rewrite' set to 'False', exiting."
                )

        # os.chdir("../..")
    except FileNotFoundError:
        pass

    print(
        "\n> > > Plotting timestamps differences as a grid of histograms < < <"
    )
    # Prepare the grid for the plots based on the number of pixels
    # given
    if len(pixels) > 2:
        fig, axs = plt.subplots(
            len(pixels) - 1,
            len(pixels) - 1,
            figsize=(5.5 * len(pixels), 5.5 * len(pixels)),
        )
        for ax in axs:
            for x in ax:
                x.axes.set_axis_off()
    else:
        fig = plt.figure(figsize=(16, 16))

    # Check if the y limits of all plots should be the same
    if same_y is True:
        y_max_all = 0

    for q, _ in tqdm(enumerate(pixels), desc="Row in plot"):
        for w, _ in enumerate(pixels):
            if w <= q:
                continue
            if len(pixels) > 2:
                axs[q][w - 1].axes.set_axis_on()

            # Check if the file with timestamps differences is there
            feather_file_path1 = f"delta_ts_data/{feather_file_name1}.feather"
            feather_file_path2 = f"delta_ts_data/{feather_file_name2}.feather"
            feather_file, feather_file_name = (
                (feather_file_path1, feather_file_name1)
                if os.path.isfile(os.path.join(path, feather_file_path1))
                else (feather_file_path2, feather_file_name2)
            )
            if not os.path.isfile(os.path.join(path, feather_file)):
                raise FileNotFoundError(
                    "'.feather' file with timestamps differences was not found"
                )
            os.chdir(path)
            # Read data from Feather file
            try:
                data_to_plot = ft.read_feather(
                    os.path.join(
                        path, f"delta_ts_data/{feather_file_name}.feather"
                    ),
                    columns=[f"{pixels[q]},{pixels[w]}"],
                ).dropna()
            except ValueError:
                continue

            # Prepare the data for the plot
            data_to_plot = np.array(data_to_plot)
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot < range_left)
            )
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot > range_right)
            )

            # Bins should be in units of 17.857 ps - average bin width
            # of the LinoSPAD2 TDCs
            try:
                bins = np.arange(
                    np.min(data_to_plot),
                    np.max(data_to_plot),
                    2500 / 140 * multiplier,
                )
            except ValueError:
                print(
                    f"\nCouldn't calculate bins for {q}-{w} pair: probably "
                    "not enough delta ts."
                )
                continue

            if len(pixels) > 2:
                axs[q][w - 1].set_xlabel("\u0394t (ps)")
                axs[q][w - 1].set_ylabel("# of coincidences (-)")
                n, b, p = axs[q][w - 1].hist(
                    data_to_plot,
                    bins=bins,
                    color=color,
                )
            else:
                plt.xlabel("\u0394t (ps)")
                plt.ylabel("# of coincidences (-)")
                n, b, p = plt.hist(
                    data_to_plot,
                    bins=bins,
                    color=color,
                )

            # Find number of timestamps differences in a 2 ns window
            # around the peak (HBT or cross-talk)
            try:
                peak_max_pos = np.argmax(n).astype(np.intc)
                # 2 ns window around peak
                win = int(1000 / ((range_right - range_left) / 100))
                peak_max = np.sum(n[peak_max_pos - win : peak_max_pos + win])
            except ValueError:
                peak_max = 0

            if same_y is True:
                try:
                    y_max = np.max(n)
                except ValueError:
                    y_max = 0
                    print("\nCould not find maximum y value\n")
                if y_max_all < y_max:
                    y_max_all = y_max
                if len(pixels) > 2:
                    axs[q][w - 1].set_ylim(0, y_max + 4)
                else:
                    plt.ylim(0, y_max + 4)

            if len(pixels) > 2:
                axs[q][w - 1].set_xlim(range_left - 100, range_right + 100)
                axs[q][w - 1].set_title(
                    f"Pixels {pixels[q]},{pixels[w]}\nPeak in 2 ns "
                    f"window: {int(peak_max)}"
                )
            else:
                plt.xlim(range_left - 100, range_right + 100)

                plt.title(f"Pixels {pixels[0]},{256 + 255 - pixels[1]}")

            # Save the figure
            try:
                os.chdir("results/delta_t")
            except FileNotFoundError:
                os.makedirs("results/delta_t")
                os.chdir("results/delta_t")
            fig.tight_layout()  # for perfect spacing between the plots
            plt.savefig(
                f"{feather_file_name}_delta_t_grid.png"
            )
            os.chdir("../..")

    print(
        "\n> > > Plot is saved as {file} in {path}< < <".format(
            file=feather_file_name + "_delta_t_grid.png",
            path=path + "/results/delta_t",
        )
    )


def unpickle_plot(delta_t_pickle_file: str) -> dict:
    """Unpickle a saved figure and return plot data.

    Load a pickled figure, extract and return the data for each subplot
    found.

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
    # Unpickle the plot from '.pkl' file
    try:
        with open(delta_t_pickle_file, "rb") as f:
            fig = pickle.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Pickled plot '{delta_t_pickle_file}' was not found"
        ) from exc

    # Get the axes from the plot
    axes = fig.axes

    # Go over axes if there are any
    if len(axes) > 0:
        plot_data = {}
        for _, ax in enumerate(axes):
            if ax.containers:
                histogram_label = ax.get_title().split(" ")[1]
                bar_container = ax.containers[0]
                x = [
                    bar.get_x() + bar.get_width() / 2 for bar in bar_container
                ]
                # x = [bar.get_x() for bar in bar_container]
                y = [bar.get_height() for bar in bar_container]
                plot_data[f"Histogram_{histogram_label}"] = (x, y)

    if plot_data != {}:
        return fig, plot_data
    else:
        return fig
