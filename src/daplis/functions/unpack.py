"""Module with scripts for unpacking data from LinoSPAD2.

This file can also be imported as a module and contains the following
functions:

    * unpack_binary_data - function for unpacking data from LinoSPAD2,
    firmware version 2212. Utilizes the numpy library to speed up the
    process.

    * unpack_binary_data_with_absolute_timestamps - function for
    unpacking data from LinoSPAD2, including the absolute timestamps,
    works with firmware version 2212.

    * has_absolute_timestamps - check, from the file size alone,
    whether a data file carries the absolute timestamps.

    * warn_if_no_absolute_timestamps - warn about data files acquired
    without the absolute timestamps the sensor halves are synchronized
    through.

"""

from __future__ import annotations

import os
import warnings

import numpy as np


def _whole_cycles(raw, cycle_words, file, timestamps):
    """Return how many whole acquisition cycles a file holds.

    A file cut short - by a crash, or read while it is still being
    written - ends in part of a cycle. That part is left out with a
    warning rather than failing the whole file: the cycles before it are
    complete. A wrong 'timestamps' setting also leaves a remainder, so
    the warning names both causes; when not even one cycle fits, it is
    an error.
    """
    cycles = raw.size // cycle_words
    remainder = raw.size - cycles * cycle_words
    if cycles == 0:
        raise ValueError(
            f"{file} holds {raw.size} words, less than one acquisition "
            f"cycle of {cycle_words}: the file is empty or cut short, or "
            f"'timestamps' ({timestamps}) does not match the data."
        )
    if remainder:
        warnings.warn(
            f"{os.path.basename(file)}: the last {remainder} words do not "
            "make a whole acquisition cycle and are left out. Either the "
            "file was cut short, or 'timestamps' "
            f"({timestamps}) does not match the file size - if every file "
            "says this, it is the setting.",
            stacklevel=3,
        )
    return cycles


def _words_to_arrays(raw, cycles, timestamps, header, block=64):
    """Turn the 32-bit words of whole cycles into pixel and time arrays.

    The 65th TDC row, which holds no pixel data, and the header words
    of every cycle are skipped by slicing a view, and the conversion
    goes a block of cycles at a time, so that only the two outputs and
    the words read are held in memory - not several full-size copies.

    Parameters
    ----------
    raw : numpy.ndarray
        The file's words, as uint32.
    cycles : int
        Number of whole cycles to convert.
    timestamps : int
        Timestamps per TDC per cycle.
    header : int
        Words before the TDC data of every cycle: 2 with absolute
        timestamps, 0 without.
    block : int, optional
        Cycles converted at a time. The default is 64.

    Returns
    -------
    data_pixels : numpy.ndarray
        Pixel in its TDC (0-3), int8, shape (64, cycles*timestamps).
    data_timestamps : numpy.ndarray
        TDC code of each timestamp, int64, -1 where it is not valid.
    """
    cycle_words = header + 65 * timestamps
    words = (
        raw[: cycles * cycle_words]
        .reshape(cycles, cycle_words)[:, header:]
        .reshape(cycles, 65, timestamps)[:, :64, :]
    )
    data_timestamps = np.empty((64, cycles, timestamps), dtype=np.int64)
    data_pixels = np.empty((64, cycles, timestamps), dtype=np.int8)
    for start in range(0, cycles, block):
        part = words[start : start + block].transpose(1, 0, 2)
        # Timestamps are stored in the lower 28 bits
        stamps = data_timestamps[:, start : start + block]
        np.copyto(stamps, part & 0xFFFFFFF, casting="unsafe")
        # The top bit marks a valid timestamp; '-1' for the others
        stamps[part < 0x80000000] = -1
        # Pixel address in the given TDC is 2 bits above the timestamp
        np.copyto(
            data_pixels[:, start : start + block],
            (part >> 28) & 0x3,
            casting="unsafe",
        )
    return data_pixels.reshape(64, -1), data_timestamps.reshape(64, -1)


def unpack_binary_data(
    file: str,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpacks binary-encoded data from LinoSPAD2 firmware version 2212.

    Parameters
    ----------
    file : str
        Path to the binary data file.
    daughterboard_number : str
        LinoSPAD2 daughterboard number. Checked to be a string, not
        used: the data layout does not depend on it.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the "#". Checked
        to be a string, not used.
    firmware_version : str
        LinoSPAD2 firmware version. Either '2212s' (skip) or '2212b'
        (block). Checked to be a string, not used: both versions write
        the same words; they differ in which pixel each TDC holds,
        which the callers handle.
    timestamps : int, optional
        Number of timestamps per cycle per TDC per acquisition cycle.
        The default is 512.

    Returns
    -------
    data_pixels : array-like
        2D array of pixel coordinates in the TDC.
    data_timestamps : array-like
        2D array of photon timestamps.

    Raises
    ------
    TypeError
        If 'daughterboard_number', 'motherboard_number', or 'firmware_version'
        parameters are not of string type.
    ValueError
        If the file does not hold even one whole acquisition cycle. A
        file that ends in part of a cycle is read up to its last whole
        cycle, with a warning.

    Notes
    -----
    The returned data are two 2D arrays where rows represent TDC numbers,
    columns represent the data, and each cell contains a pixel number in
    the TDC (from 0 to 3) or the timestamp recorded by that pixel.
    """
    # Parameter type check
    if not isinstance(daughterboard_number, str):
        raise TypeError("'daughterboard_number' should be a string.")
    if not isinstance(motherboard_number, str):
        raise TypeError("'motherboard_number' should be a string.")
    if not isinstance(firmware_version, str):
        raise TypeError("'firmware_version' should be a string.")

    raw_data = np.fromfile(file, dtype=np.uint32)
    cycles = _whole_cycles(raw_data, 65 * timestamps, file, timestamps)
    return _words_to_arrays(raw_data, cycles, timestamps, header=0)


def unpack_binary_data_with_absolute_timestamps(
    file_path: str,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack LinoSPAD2 firmware 2212 data with absolute timestamps.

    Parameters
    ----------
    file_path : str
        Path to the binary data file.
    daughterboard_number : str
        LinoSPAD2 daughterboard number. Checked to be a string, not
        used: the data layout does not depend on it.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the "#". Checked
        to be a string, not used.
    firmware_version : str
        LinoSPAD2 firmware version. Either '2212s' (skip) or '2212b'
        (block). Checked to be a string, not used: both versions write
        the same words; they differ in which pixel each TDC holds,
        which the callers handle.
    timestamps : int, optional
        Number of timestamps per TDC per acquisition cycle.
        The default is 512.

    Returns
    -------
    data_pixels : ndarray
        2D array of pixel coordinates in the TDC, shape (64, cycles*timestamps).
    data_timestamps : ndarray
        2D array of photon timestamps, shape (64, cycles*timestamps).
    absolute_timestamps : ndarray
        Array of absolute timestamps in clock counts, one per acquisition cycle.

    Raises
    ------
    TypeError
        If 'daughterboard_number', 'motherboard_number', or
        'firmware_version' parameters are not of string type.
    ValueError
        If the file does not hold even one whole acquisition cycle. A
        file that ends in part of a cycle is read up to its last whole
        cycle, with a warning.

    Notes
    -----
    Each acquisition cycle is preceded by two full 32-bit words that
    together encode a 64-bit absolute timestamp: first word = counter
    bits 31:0, second word = counter bits 63:32 (verified against the
    firmware, tdc_array.vhd). The counter runs at 133.333 MHz, so one
    tick is 7.5 ns. It is free-running from FPGA configuration and is
    latched at the start of each acquisition window.
    """
    # Parameter type check
    if not isinstance(daughterboard_number, str):
        raise TypeError("'daughterboard_number' should be a string.")
    if not isinstance(motherboard_number, str):
        raise TypeError("'motherboard_number' should be a string.")
    if not isinstance(firmware_version, str):
        raise TypeError("'firmware_version' should be a string.")

    raw_data = np.fromfile(file_path, dtype=np.uint32)

    # Each cycle: 2 absolute-timestamp words + 65 TDCs * timestamps words
    cycle_words = timestamps * 65 + 2
    cycles = _whole_cycles(raw_data, cycle_words, file_path, timestamps)

    # Extract absolute timestamps: first 2 words of every cycle.
    # Both words are full 32 bits of the 64-bit counter (low word first);
    # masking them to 28 bits like the photon words corrupts the value.
    cycle_starts = np.arange(cycles, dtype=np.int64) * cycle_words
    abs_low = raw_data[cycle_starts].astype(np.uint64)
    abs_high = raw_data[cycle_starts + 1].astype(np.uint64)
    absolute_timestamps = (abs_high << np.uint64(32)) | abs_low

    # The TDC data, without the absolute-timestamp words
    data_pixels, data_timestamps = _words_to_arrays(
        raw_data, cycles, timestamps, header=2
    )
    return data_pixels, data_timestamps, absolute_timestamps


#: Words written per acquisition cycle before the TDC data: the low and
#: the high half of the 64-bit absolute-timestamp counter.
_ABS_HEADER_WORDS = 2

#: TDC rows written per acquisition cycle - 64 in use plus one that holds
#: no pixel data.
_TDC_ROWS = 65

#: What to say about a file acquired without the absolute timestamps.
#: Shared by everything that needs them, so the way out is worded once.
ABSOLUTE_TIMESTAMPS_MISSING = (
    "does not contain absolute timestamps (expected 65 data rows + a "
    "2-word header per cycle). Enable 'acqTimestamps' in the LinoSPAD2 "
    "GUI before acquiring."
)


def has_absolute_timestamps(file: str, timestamps: int = 512) -> bool:
    """Check whether a data file carries the absolute timestamps.

    Told from the file size alone - nothing is read. With
    'acqTimestamps' enabled every acquisition cycle is written as a
    two-word absolute-timestamp header followed by 65 TDC rows, so a
    file that holds whole such cycles has them and one that does not,
    does not. A truncated file matches neither layout and is reported
    as not having them, which is the safe direction: it is the case
    worth looking at either way.

    Parameters
    ----------
    file : str
        Path to the binary data file.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel, as the
        acquisition was set. The default is 512.

    Returns
    -------
    bool
        True if the file holds whole acquisition cycles including the
        absolute-timestamp header.
    """
    cycle_words = timestamps * _TDC_ROWS + _ABS_HEADER_WORDS
    return (os.path.getsize(file) // 4) % cycle_words == 0


def warn_if_no_absolute_timestamps(
    files: list[str] | str,
    timestamps: int = 512,
    listed: int = 5,
) -> list[str]:
    """Warn about data files acquired without the absolute timestamps.

    Each half of the full sensor is read out by its own FPGA, and the
    two are tied together only through the free-running
    absolute-timestamp counter of each board - which is why full-sensor
    functions always unpack the absolute timestamps instead of offering
    it as a switch. A file without them still holds its photons, and
    counting them per pixel does not need the counter, but nothing can
    synchronize the two halves from it. That is said here, when the
    files are first looked at, rather than left to be discovered
    several steps later.

    Parameters
    ----------
    files : list[str] | str
        Data file(s) to check.
    timestamps : int, optional
        Number of timestamps per acquisition cycle per pixel, as the
        acquisition was set. The default is 512.
    listed : int, optional
        How many offending file names to print before summarizing the
        rest as a count. The default is 5.

    Returns
    -------
    list[str]
        The files without absolute timestamps, in the order given.
        Empty when every file has them.
    """
    if isinstance(files, str):
        files = [files]

    without = [
        file
        for file in files
        if not has_absolute_timestamps(file, timestamps)
    ]
    if not without:
        return []

    print("\n" + "!" * 72)
    print(
        f"!!  {len(without)} of {len(files)} data file(s) were acquired "
        "without absolute timestamps:"
    )
    for file in without[:listed]:
        print(f"!!    {os.path.basename(file)}")
    if len(without) > listed:
        print(f"!!    ... and {len(without) - listed} more")
    print(
        "!!  The two sensor halves cannot be synchronized from these "
        "files."
    )
    print(
        "!!  Enable 'acqTimestamps' in the LinoSPAD2 GUI before "
        "acquiring."
    )
    print("!" * 72 + "\n")

    return without
