"""Module for working with the calibration data.

Functions in this module can be used to analyze the LinoSPAD2 data
to collect either a calibration matrix for compensating TDC
nonlinearities or a calibration matrix for offset calibration. First
nonlinearity is introduced by nonequal bins of the 140-bin long TDC line
while the second - from the different-length electrical path in the PCB.

The calibration matrices (for TDC calibration) and arrays (for offset
calibration) should be put into the src/daplis/params/calibration_data
folder, where it will be pulled from by other
functions during analysis.

This file can also be imported as a module and contains the following
functions:

    * calibrate_and_save_TDC_data - calculate a calibration matrix of
    the TDC calibrations and save it as a '.csv' table.

    * load_calibration_data - load the calibration matrix from a '.csv'
    table and, optionally, the offset calibration from a '.npy' array.

"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

# TODO update the functions, similar to delta_t ones


#: Words written per acquisition cycle before the TDC data when the
#: absolute timestamps are enabled: the low and the high half of the
#: 64-bit absolute-timestamp counter.
_ABS_HEADER_WORDS = 2


def _read_raw_data(
    file: str,
    rows: int,
    timestamps: int,
    absolute_timestamps: bool = False,
) -> np.ndarray:
    """Read a '.dat' file as 32-bit words, dropping absolute timestamps.

    With 'acqTimestamps' enabled during the acquisition, every cycle in
    the data file is preceded by a two-word header holding the 64-bit
    absolute-timestamp counter (see
    'unpack.unpack_binary_data_with_absolute_timestamps'). The TDC
    calibration does not need that counter - it only needs the photon
    timestamps - but the header words have to be taken out before the
    data can be reshaped into cycles, which is what this does.

    Parameters
    ----------
    file : str
        Path to the binary data file.
    rows : int
        Data rows written per acquisition cycle: 256 pixels for
        firmware version '2208', 65 TDCs for '2212b' and '2212s'.
    timestamps : int
        Number of timestamps per acquisition cycle per pixel, as the
        acquisition was set.
    absolute_timestamps : bool, optional
        Indicator for data acquired with absolute timestamps. The
        default is False.

    Returns
    -------
    ndarray
        The raw 32-bit words of the photon data, with the
        absolute-timestamp headers removed. Any incomplete cycle at the
        end of the file is cut off along with them.
    """
    raw_data = np.fromfile(file, dtype=np.uint32)

    if not absolute_timestamps:
        return raw_data

    cycle_words = rows * timestamps + _ABS_HEADER_WORDS
    cycles = len(raw_data) // cycle_words

    # Cut the header words off the front of each cycle
    return (
        raw_data[: cycles * cycle_words]
        .reshape(cycles, cycle_words)[:, _ABS_HEADER_WORDS:]
        .reshape(-1)
    )


def calibrate_and_save_TDC_data(
    path: str,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 1000,
    absolute_timestamps: bool = False,
):
    """Calculate and save calibration data for TDC nonlinearities.

    Function for calculating the calibration matrix and saving it into a
    '.csv' file. The data files used for the calculation should be taken
    with the sensor uniformly illuminated by ambient light.

    Parameters
    ----------
    path : str
        Path to the folder with the '.dat' data files.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard number, including the "#".
    firmware_version : str
        LinoSPAD2 firmware version. Versions "2208", "2212s" (skip), and
        "2212b" (block) are recognized.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel. The
        default is 1000.
    absolute_timestamps : bool, optional
        Indicator for data acquired with absolute timestamps
        ('acqTimestamps' enabled in the LinoSPAD2 GUI). The absolute
        timestamps themselves are not used for the TDC calibration;
        the switch is here so that data files carrying them can be
        used, too. The default is False.

    Returns
    -------
    None.

    Raises
    ------
    TypeError
        If 'daughterboard_number', 'motherboard_number', or
        'firmware_version' parameters are not of string type.

    Notes
    -----
    The resulting calibration matrix is saved as a '.csv' file, with the
    filename formatted as "TDC_{db}_{mb}_{fw_ver}.csv", where {db},
    {mb}, and {fw_ver} represent the daughterboard number, motherboard
    number, and firmware version, respectively.
    """
    # Parameter type check
    if not isinstance(daughterboard_number, str):
        raise TypeError("'daughterboard_number' should be a string.")
    if not isinstance(motherboard_number, str):
        raise TypeError("'motherboard_number' should be a string.")
    if not isinstance(firmware_version, str):
        raise TypeError(
            "'firmware_version' should be a string, '2208', '2212b' or"
            "'2212s'."
        )

    path = os.path.abspath(path)
    files = sorted(glob.glob(os.path.join(glob.escape(path), "*.dat")))
    if not files:
        raise FileNotFoundError(f"No '.dat' files were found in {path}")
    # One calibration matrix per data file, averaged at the end
    matrices = []

    # Go over all '.dat' files
    for file in tqdm(
        files,
        desc="Calculating TDC calibration, going through files",
    ):
        if firmware_version == "2208":
            # read data by 32 bit words
            raw_data = _read_raw_data(
                file, 256, timestamps, absolute_timestamps
            )
            # lowest 28 bits are the timestamp; convert to ps
            data = (raw_data & 0xFFFFFFF).astype(int) % 140
            # mask nonvalid data with '-1'; 0x80000000 - the 31st, validity bin
            data[np.where(raw_data < 0x80000000)] = -1
            # number of acquisition cycles
            cycles = int(len(data) / timestamps / 256)

            data_matrix = (
                data.reshape(cycles, 256, timestamps)
                .transpose((1, 0, 2))
                .reshape(256, timestamps * cycles)
            )

            # calibration matrix
            cal_mat = np.zeros((256, 140))
            bins = np.arange(0, 141, 1)

            for i in range(256):
                # sort the data into 140 bins
                counts, _ = np.histogram(data_matrix[i], bins=bins)
                # redefine the bin edges using the bin population from above
                cal_mat[i] = np.cumsum(counts) / np.cumsum(counts).max() * 2500

            matrices.append(cal_mat)

        elif firmware_version == "2212b" or firmware_version == "2212s":
            # read data by 32 bit words
            raw_data = _read_raw_data(
                file, 65, timestamps, absolute_timestamps
            )
            # lowest 28 bits are the timestamp; convert to ps
            data_t = (raw_data & 0xFFFFFFF).astype(int) % 140
            # pix address in the given TDC is 2 bits above timestamp
            data_p = ((raw_data >> 28) & 0x3).astype(np.longlong)
            data_t[np.where(raw_data < 0x80000000)] = -1
            # number of acquisition cycle in each data file
            cycles = int(len(data_t) / timestamps / 65)
            # transform into matrix 65 by cycles*timestamps
            data_matrix_p = (
                data_p.reshape(cycles, 65, timestamps)
                .transpose((1, 0, 2))
                .reshape(65, timestamps * cycles)
            )

            data_matrix_t = (
                data_t.reshape(cycles, 65, timestamps)
                .transpose((1, 0, 2))
                .reshape(65, timestamps * cycles)
            )

            # cut the 65th TDC that does not hold any actual data from pixels
            data_matrix_p = data_matrix_p[:-1]
            data_matrix_t = data_matrix_t[:-1]

            data_all = np.stack((data_matrix_p, data_matrix_t), axis=2).astype(
                np.longlong
            )

            # calibration matrix
            cal_mat = np.zeros((256, 140))
            bins = np.arange(0, 141, 1)

            if firmware_version == "2212b":
                pix_coor = np.arange(256).reshape(64, 4)
            else:
                pix_coor = np.arange(256).reshape(4, 64).T

            for i in range(256):
                # transform pixel number to TDC number and pixel coordinates in
                # that TDC (from 0 to 3)
                tdc, pix = np.argwhere(pix_coor == i)[0]
                # find data from that pixel
                ind = np.where(data_all[tdc].T[0] == pix)[0]
                # cut non-valid timestamps ('-1's)
                ind = ind[np.where(data_all[tdc].T[1][ind] >= 0)[0]]
                if ind.size == 0:
                    continue

                counts, _ = np.histogram(data_all[tdc].T[1][ind], bins=bins)
                cal_mat[i] = np.cumsum(counts) / np.cumsum(counts).max() * 2500

            matrices.append(cal_mat)

    if not matrices:
        raise ValueError(
            f"Firmware version {firmware_version!r} is not recognized; "
            "use '2208', '2212s' or '2212b'."
        )

    # Save the averaged matrix of calibration data into a '.csv' file in
    # the data folder. Only this run's files are averaged: an earlier
    # result or any other '.csv' in the folder is left out.
    pd.DataFrame(np.mean(matrices, axis=0)).to_csv(
        os.path.join(
            path,
            f"TDC_{daughterboard_number}_{motherboard_number}_"
            f"{firmware_version}.csv",
        )
    )


# TODO rethink the offset calibration. The earlier, commented-out
# draft (unpack_data_for_offset_calibration and its helpers) is in
# the git history, before commit 'Remove commented-out code'.


def load_calibration_data(
    calibration_path: str,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    include_offset: bool = False,
):
    """Load the calibration data.

    Parameters
    ----------
    calibration_path : str
        Path to the '.csv' file with the calibration matrix.
    daughterboard_number: str
        The LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the "#".
    firmware_version: str
        LinoSPAD2 firmware version.
    include_offset : bool, optional
        Switch for including the offset calibration. The default is
        False.

    Returns
    -------
    data_matrix : numpy.ndarray
        256x140 matrix containing the calibrated data.
    offset_arr : numpy.ndarray, optional
        Array of 256 offset values, one for each pixel. Returned only if
        include_offset is True.
    """
    # Exact names: a glob also matched the numbered '..._0.csv' files a
    # calibration run leaves behind, and '#2' matched '#28' and '#29'
    file_TDC = os.path.join(
        calibration_path,
        f"TDC_{daughterboard_number}_{motherboard_number}"
        f"_{firmware_version}.csv",
    )
    if not os.path.isfile(file_TDC):
        raise FileNotFoundError(
            f"TDC calibration for {daughterboard_number}, "
            f"{motherboard_number}, and {firmware_version} is not found: "
            f"no {file_TDC}"
        )

    # Compensating for offset
    if include_offset:
        file_offset = os.path.join(
            calibration_path,
            f"Offset_{daughterboard_number}_{motherboard_number}"
            f"_{firmware_version}.npy",
        )
        if not os.path.isfile(file_offset):
            raise FileNotFoundError(
                "No .npy file with offset calibration data was found: "
                f"no {file_offset}"
            )
        offset_arr = np.load(file_offset)

    # Skipping the first row of TDC bins' numbers
    data_matrix_TDC = np.genfromtxt(file_TDC, delimiter=",", skip_header=1)

    # Cut the first column which is pixel numbers
    data_matrix_TDC = np.delete(data_matrix_TDC, 0, axis=1)

    return (data_matrix_TDC, offset_arr) if include_offset else data_matrix_TDC
