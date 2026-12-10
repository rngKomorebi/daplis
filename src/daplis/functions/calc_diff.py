"""Module for computing timestamp differences.

For each pair of pixels, finds every pair of timestamps that lie within
'delta_window' of each other and returns their differences as arrays.

This file can also be imported as a module and contains the following
functions:

    * calculate_differences - calculate timestamp differences
    for every pair of the given pixels.

    * calculate_differences_1v1 - calculate timestamp
    differences for explicit 1-to-1 pixel pairs: pixels_left[i] with
    pixels_right[i], not for all pairs.

"""

from __future__ import annotations

import numpy as np
from numpy import ndarray

from daplis.functions import utils


def _window_differences(
    times_first: ndarray, times_second: ndarray, delta_window: float
) -> ndarray:
    """Every t_second - t_first within +-delta_window, in loop order.

    Vectorized moving window: for each timestamp of the first pixel, in
    the order given, the timestamps of the second pixel in
    [t - delta_window, t + delta_window], in their order. The start of
    the window only moves forward, as in the loop this replaces, so the
    result is the same even for a first pixel whose timestamps are not
    sorted. The second pixel's timestamps must be sorted.

    Parameters
    ----------
    times_first : ndarray
        Timestamps of the first pixel (ps).
    times_second : ndarray
        Timestamps of the second pixel (ps), sorted ascending.
    delta_window : float
        Half-width of the window (ps).

    Returns
    -------
    ndarray
        The differences, float64.
    """
    times_first = np.asarray(times_first, dtype=np.float64)
    times_second = np.asarray(times_second, dtype=np.float64)
    if times_first.size == 0 or times_second.size == 0:
        return np.array([], dtype=np.float64)
    low = np.searchsorted(times_second, times_first - delta_window, "left")
    low = np.maximum.accumulate(low)
    high = np.searchsorted(times_second, times_first + delta_window, "right")
    counts = np.maximum(high - low, 0)
    total = int(counts.sum())
    if total == 0:
        return np.array([], dtype=np.float64)
    starts = np.repeat(low - (np.cumsum(counts) - counts), counts)
    index = starts + np.arange(total)
    return times_second[index] - np.repeat(times_first, counts)


def calculate_differences(
    data: dict,
    pixels: list[int] | list[list[int]],
    delta_window: float = 50e3,
    cycle_length: float | None = None,
):
    """Calculate timestamp differences for firmware version 2212.

    Calculate timestamp differences for the given pixels and LinoSPAD2
    firmware version 2212, with a moving window over the sorted
    timestamps of each pair.

    Parameters
    ----------
    data : dict
        Timestamps (ps) of each pixel, keyed by the pixel number as a
        string, each sorted ascending.
    pixels : List[int] | List[List[int]]
        List of pixel numbers for which the timestamp differences should
        be calculated and saved or list of two lists with pixel numbers
        for peak vs. peak calculations.
    delta_window : float, optional
        Half-width of the time window for counting timestamp
        differences. The default is 50e3 (50 ns).
    cycle_length : float, optional
        Not used; kept so that existing calls keep working.

    Returns
    -------
    deltas_all : dict
        Timestamp differences (ps) for each pair of pixels, as float64
        arrays keyed by "a,b" with a < b, each holding t_b - t_a.

    """
    deltas_all = {}

    pixels_left, pixels_right = utils.pixel_list_transform(pixels)

    seen_pairs = set()

    for q in pixels_left:
        for w in pixels_right:
            if q == w:
                continue
            # Canonical order of the pair, so that the column "a,b"
            # always means t_b - t_a with a < b, no matter in which
            # order the two lists of pixels were given
            pix_first, pix_second = (q, w) if q < w else (w, q)
            if (pix_first, pix_second) in seen_pairs:
                continue
            seen_pairs.add((pix_first, pix_second))

            deltas_all[f"{pix_first},{pix_second}"] = _window_differences(
                data[f"{pix_first}"], data[f"{pix_second}"], delta_window
            )

    return deltas_all


def calculate_differences_1v1(
    data: dict,
    pixels: list[int] | list[list[int]],
    delta_window: float = 50e3,
    cycle_length: float | None = None,
):
    """Calculate timestamp differences for explicit 1-to-1 pixel pairs.

    Like calculate_differences but pairs pixels_left[i] with
    pixels_right[i] only — no cross product. Requires both lists to have
    the same length.

    Parameters
    ----------
    data : dict
        Timestamps (ps) of each pixel, keyed by the pixel number as a
        string, each sorted ascending.
    pixels : List[int] | List[List[int]]
        Two lists of equal length: [[q0, q1, ...], [w0, w1, ...]].
        Pair i is (pixels_left[i], pixels_right[i]).
    delta_window : float, optional
        Half-width of the coincidence window in ps. The default is 50e3
        (50 ns).
    cycle_length : float, optional
        Not used; kept so that existing calls keep working.

    Returns
    -------
    deltas_all : dict
        Timestamp differences (ps) keyed by ``"q,w"`` for each pair, as
        float64 arrays holding t_w - t_q.
    """
    deltas_all = {}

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

    # The two groups are read position by position here, so they have
    # to keep the order and the repeats they were given in
    pixels_left, pixels_right = utils.pixel_list_transform(
        pixels, preserve_pairs=True
    )

    if len(pixels_left) != len(pixels_right):
        raise ValueError(
            "pixels_left and pixels_right must have the same length for 1v1."
        )

    for q, w in zip(pixels_left, pixels_right):
        deltas_all[f"{q},{w}"] = _window_differences(
            data[f"{q}"], data[f"{w}"], delta_window
        )

    return deltas_all
