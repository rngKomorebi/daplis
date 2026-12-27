"""Module of utility functions.

This module provides a set of functions used in other LinoSPAD2 functions,
covering tasks such as applying masks, unpickling and displaying
matplotlib figures, defining Gaussian functions, fitting them to data,
and transforming lists of pixels.

This file can also be imported as a module and contains the following
functions:

    * apply_mask - Apply a mask to the given data based on the
    daughterboard and motherboard numbers.

    * load_figure - Load a pickled figure as it was saved, with every
    element editable.

    * restyle_figure - Change font sizes, line widths or the size of a
    finished figure without replotting it.

    * legend_outside - Move a legend out of the axes, growing the figure
    so the plot frame keeps its size.

    * unpickle_plot - Unpickle and display a matplotlib figure based on
    the specified type.

    * gaussian - Gaussian function for curve fitting.

    * fit_gaussian - Fit Gaussian function to data and return optimal
    parameters and covariance.

    * pixel_list_transform - Transform a list of pixels into two separate
    lists based on input type.

    * __correct_pix_address - pixel address correction, used internally
    in the 'correct_pixels_address' function.

    * correct_pixels_address - correct the pixel addressing, the output
    has the same dimensions as the input. Should be used for motherboard
    on side "23" of the daughterboard.

    * file_rewrite_handling - based on the file name given and the
    boolean paramter 'rewrite', handles the file overwriting based on
    its' existence. Introduced for clearer code and modularity.

    * error_propagation_division - propagate error for the division
    operation

    * combine_feather_files - Combine multiple '.feather' files into one.
    Can be used in delta_t functions for collecting timestamp differences
    to alleviate bottlenecks in saving results or for combining files
    manually for testing.

"""

from __future__ import annotations

import os
import pickle
import time
from glob import glob

import matplotlib
import numpy as np
import pandas as pd
from pyarrow import feather as ft
from scipy.optimize import curve_fit


def apply_mask(
    daughterboard_number: str, motherboard_number: str
) -> np.ndarray:
    """Find and return mask for the requested motherboard.

    Parameters
    ----------
    daughterboard_number : str
        The LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the "#".

    Returns
    -------
    mask : np.ndarray
        The mask array generated from the given daughterboard and motherboard numbers.
    """
    # Exact name, and no change of directory: a glob for
    # '*{db}_{mb}*' matched both '#28' and '#29' for '#2'
    file_mask = os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "..",
        "params",
        "masks",
        f"mask_{daughterboard_number}_{motherboard_number}.txt",
    )
    if not os.path.isfile(file_mask):
        raise FileNotFoundError(
            f"No hot-pixel mask for {daughterboard_number} "
            f"{motherboard_number}: no {file_mask}"
        )
    mask = np.genfromtxt(file_mask).astype(int)

    return mask


class _MissingClass:
    """Stand-in for a pickled object whose class cannot be imported.

    Takes whatever arguments and state the pickle gives it, so the rest of
    the figure still loads.
    """

    def __init__(self, *args, **kwargs):
        pass


class _FigureUnpickler(pickle.Unpickler):
    """Unpickler that puts stand-ins in place of classes it cannot import.

    A figure carries whatever styling was in use when it was saved, for
    example the komorebi_mpl layout engine. Such objects only arrange the
    figure; the artists (lines, bars, legend, labels) are plain matplotlib
    and load whatever is installed.
    """

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return type(name, (_MissingClass,), {"__module__": module})


def _adopt_into_pyplot(fig):
    """Give a figure built without pyplot a pyplot window and number.

    Figures made with 'plt.figure' come back registered with pyplot by
    matplotlib itself. A figure built from the 'Figure' class (as the fits
    made with show=False are) does not, so 'plt.show' would skip it.
    matplotlib has no public call for this; these are the calls its own
    'Figure.__setstate__' makes for a pyplot figure.
    """
    from matplotlib import _pylab_helpers
    from matplotlib import pyplot as plt

    try:
        num = max(plt.get_fignums(), default=0) + 1
        manager = plt._get_backend_mod().new_figure_manager_given_figure(
            num, fig
        )
        _pylab_helpers.Gcf._set_new_active_manager(manager)
        # As for an unpickled pyplot figure: Jupyter shows it at cell end
        plt.draw_if_interactive()
    except Exception:  # private API moved: the figure still saves and edits
        pass


def load_figure(pickle_file) -> matplotlib.figure.Figure:
    """Load a pickled figure exactly as it was saved, ready to edit.

    Every element of the figure comes back with all its properties: axes,
    lines, bars, legend, labels, ticks, colours, font sizes, the figure
    size and the layout engine. Change any of them on the returned figure
    and save it again; nothing has to be replotted. 'restyle_figure' does
    the common changes (font sizes, line widths, figure size) in one call.

    .. warning::
        Loading a pickle runs whatever code it holds. Open only the
        '.pkl' files this package wrote for you, never one received
        from someone else.

    Parameters
    ----------
    pickle_file : str or file-like
        Path to the '.pkl'/'.pickle' file, or an open binary file.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, registered with pyplot, so 'plt.show()' and the
        interactive windows of VS Code or Jupyter display it.

    Raises
    ------
    FileNotFoundError
        If there is no such file.

    Notes
    -----
    Objects whose package is not installed here (a style package such as
    komorebi_mpl, say) are replaced by inert stand-ins; a layout engine
    replaced this way is removed, and the axes stay where they were saved.

    Examples
    --------
    >>> fig = utils.load_figure("results/sensor_population/x_rates.pickle")
    >>> ax = fig.axes[0]
    >>> for text in ax.get_legend().get_texts():
    ...     text.set_fontsize(12)
    >>> ax.set_xlim(100, 200)
    >>> fig.savefig("x_rates_zoom.png")
    """
    if hasattr(pickle_file, "read"):
        fig = _FigureUnpickler(pickle_file).load()
    else:
        try:
            with open(pickle_file, "rb") as f:
                fig = _FigureUnpickler(f).load()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Pickled plot '{pickle_file}' was not found"
            ) from exc

    if isinstance(getattr(fig, "_layout_engine", None), _MissingClass):
        fig._layout_engine = None
    if getattr(fig.canvas, "manager", None) is None:
        _adopt_into_pyplot(fig)
    return fig


def restyle_figure(
    fig,
    *,
    legend_fontsize: float | None = None,
    label_fontsize: float | None = None,
    tick_fontsize: float | None = None,
    title_fontsize: float | None = None,
    linewidth: float | None = None,
    figsize: tuple | None = None,
):
    """Change common style settings of a finished figure in place.

    Meant for a figure from 'load_figure' (or any unpickling function), so
    that a font size or line width is changed without replotting. Every
    axes of the figure is changed; options left at None are not touched.
    For anything else, change the element itself, e.g.
    'fig.axes[0].lines[1].set_color("k")'.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to change.
    legend_fontsize : float, optional
        Font size of the legend entries and the legend title.
    label_fontsize : float, optional
        Font size of the x and y axis labels.
    tick_fontsize : float, optional
        Font size of the tick labels.
    title_fontsize : float, optional
        Font size of the axes titles and the figure suptitle.
    linewidth : float, optional
        Width of every plotted line (not of the axes frame).
    figsize : tuple of float, optional
        New figure size in inches, (width, height).

    Returns
    -------
    matplotlib.figure.Figure
        The same figure, for chaining.

    Examples
    --------
    >>> fig = utils.load_figure("results/fits/x_fit.pkl")
    >>> utils.restyle_figure(fig, legend_fontsize=10, tick_fontsize=14)
    >>> fig.savefig("x_fit_small_legend.png")
    """
    legends = [ax.get_legend() for ax in fig.axes] + list(fig.legends)
    for legend in legends:
        if legend is None or legend_fontsize is None:
            continue
        for text in legend.get_texts():
            text.set_fontsize(legend_fontsize)
        legend.get_title().set_fontsize(legend_fontsize)

    for ax in fig.axes:
        if label_fontsize is not None:
            ax.xaxis.label.set_fontsize(label_fontsize)
            ax.yaxis.label.set_fontsize(label_fontsize)
        if tick_fontsize is not None:
            ax.tick_params(axis="both", which="both", labelsize=tick_fontsize)
        if title_fontsize is not None:
            for loc in ("title", "_left_title", "_right_title"):
                title = getattr(ax, loc, None)
                if title is not None:
                    title.set_fontsize(title_fontsize)
        if linewidth is not None:
            for line in ax.lines:
                line.set_linewidth(linewidth)

    suptitle = getattr(fig, "_suptitle", None)
    if title_fontsize is not None and suptitle is not None:
        suptitle.set_fontsize(title_fontsize)
    if figsize is not None:
        fig.set_size_inches(figsize, forward=True)
    return fig


def _frame_size_in(fig, ax):
    """Width and height of the axes frame in inches, after a fresh draw."""
    fig.canvas.draw()
    pos = ax.get_position()
    width, height = fig.get_size_inches()
    return pos.width * width, pos.height * height


def legend_outside(
    fig,
    ax=None,
    side: str = "right",
    keep_frame: bool = True,
    **legend_kwargs,
):
    """Move a legend out of the axes, next to the frame or below it.

    For a legend that covers the data wherever it sits. The legend keeps
    its entries, font size and title. A layout engine keeps everything on
    the canvas, so with the figure size unchanged the plot frame would
    shrink to make room; with 'keep_frame' the figure grows by the space
    the legend needs instead, and the frame keeps its size.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure, e.g. from 'load_figure' or an unpickling function.
    ax : matplotlib.axes.Axes, optional
        The axes whose legend moves. The default is the first axes.
    side : {"right", "bottom"}, optional
        Where the legend goes: right of the frame, top-aligned with it, or
        below the axis label, centred. The default is "right".
    keep_frame : bool, optional
        Grow the figure so the plot frame keeps its size. The default is
        True. With False the figure size stays and the frame shrinks.
    **legend_kwargs
        Passed to 'ax.legend', e.g. ncols=3 or fontsize="small". Below the
        plot the entries go side by side unless 'ncols' is given.

    Returns
    -------
    matplotlib.legend.Legend
        The new legend.

    Notes
    -----
    A figure that grows no longer has the size of the other figures of
    the style, so it no longer lines up with them side by side.

    Examples
    --------
    >>> fig, data, labels = sensor_plot.unpickle_plot("x_rates.pickle")
    >>> utils.legend_outside(fig, side="right")
    >>> fig.savefig("x_rates_legend_right.png")
    """
    from matplotlib import layout_engine, transforms

    if side not in ("right", "bottom"):
        raise ValueError("side should be 'right' or 'bottom'")
    if ax is None:
        ax = fig.axes[0]
    old = ax.get_legend()
    if old is None:
        raise ValueError("These axes have no legend to move")

    handles = list(old.legend_handles)
    labels = [text.get_text() for text in old.get_texts()]
    kwargs = {
        "fontsize": old.get_texts()[0].get_fontsize(),
        "title": old.get_title().get_text() or None,
        "ncols": len(labels) if side == "bottom" else getattr(old, "_ncols", 1),
    }
    kwargs.update(legend_kwargs)

    # Engines that place the frame where 'subplots_adjust' says (komorebi,
    # or none at all) get the room set as margins, in inches; engines that
    # rearrange everything themselves (constrained, tight) get a larger
    # canvas until the frame is back to its size
    engine = fig.get_layout_engine()
    by_margins = engine is None or (
        engine.adjust_compatible
        and not isinstance(engine, layout_engine.TightLayoutEngine)
    )

    # How far the ticks and labels reach past the frame: the legend is
    # anchored just beyond them, whatever size the frame takes
    old.set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.get_size_inches()
    dpi = fig.dpi
    pos = ax.get_position()
    frame = ax.get_window_extent(renderer)
    deco = ax.get_tightbbox(renderer)
    fontsize = kwargs["fontsize"]
    gap_pt = 0.5 * fontsize if isinstance(fontsize, (int, float)) else 10.0
    if side == "right":
        reach_pt = (deco.x1 - frame.x1) * 72 / dpi + gap_pt
        offset = transforms.offset_copy(
            ax.transAxes, fig=fig, x=reach_pt, units="points"
        )
        anchor = {"loc": "upper left", "bbox_to_anchor": (1, 1)}
    else:
        reach_pt = (frame.y0 - deco.y0) * 72 / dpi + gap_pt
        offset = transforms.offset_copy(
            ax.transAxes, fig=fig, y=-reach_pt, units="points"
        )
        anchor = {"loc": "upper center", "bbox_to_anchor": (0.5, 0)}

    legend = ax.legend(
        handles, labels, bbox_transform=offset, borderaxespad=0,
        **anchor, **kwargs,
    )
    # Below the plot: as many columns as fit across the figure
    if side == "bottom" and "ncols" not in legend_kwargs:
        while (
            kwargs["ncols"] > 1
            and legend.get_window_extent(renderer).width
            > width * dpi - 2 * gap_pt * dpi / 72
        ):
            kwargs["ncols"] -= 1
            legend = ax.legend(
                handles, labels, bbox_transform=offset, borderaxespad=0,
                **anchor, **kwargs,
            )

    if by_margins:
        # Space the legend needs past the canvas edge, in inches
        box = legend.get_window_extent(renderer)
        reach_in = reach_pt / 72
        gap_in = gap_pt / 72
        left, right = pos.x0 * width, pos.x1 * width
        bottom, top = pos.y0 * height, pos.y1 * height
        if side == "right":
            over = right + reach_in + box.width / dpi + gap_in - width
        else:
            over = reach_in + box.height / dpi + gap_in - bottom
        over = max(over, 0.0)
        if keep_frame and side == "right":
            width += over
        elif keep_frame:
            height += over
            bottom, top = bottom + over, top + over
        elif side == "right":
            right -= over
        else:
            bottom += over
        fig.set_size_inches(width, height)
        fig.subplots_adjust(
            left=left / width, right=right / width,
            bottom=bottom / height, top=top / height,
        )
    elif keep_frame:
        frame_before = (pos.width * width, pos.height * height)
        # The margins scale with the figure, so the frame does not grow
        # inch for inch with it: step by the measured rate instead
        rate = [1.0, 1.0]
        for _ in range(12):
            now = _frame_size_in(fig, ax)
            short = [frame_before[i] - now[i] for i in (0, 1)]
            if max(abs(s) for s in short) < 0.005:
                break
            size = list(fig.get_size_inches())
            step = [short[i] / max(rate[i], 0.05) for i in (0, 1)]
            fig.set_size_inches(size[0] + step[0], size[1] + step[1])
            after = _frame_size_in(fig, ax)
            for i in (0, 1):
                if abs(step[i]) > 1e-6:
                    rate[i] = max((after[i] - now[i]) / step[i], 0.05)
    return legend


def unpickle_plot(path: str, plot_type: str, interactive: bool = True) -> list:
    """Unpickle and display a matplotlib figure.

    This function loads a previously pickled matplotlib figure from the
    specified path and displays it. Optionally, it can switch to an
    interactive backend.

    .. warning::
        Loading a pickle runs whatever code it holds. Open only the
        '.pkl' files this package wrote for you, never one received
        from someone else.

    Parameters
    ----------
    path : str
        Path to the folder with the data files; the figures are looked
        for in its "results/<plot_type>" folder.
    plot_type : str
        Type of the plot. Should be one of 'sensor_population', 'fits',
        or 'delta_t'.
    interactive : bool, optional
        Switch for making the plot interactive by using QtAgg matplotlib
        backend. The default is True.

    Raises
    ------
    TypeError
        Raised if the 'type' parameter is not one of 'sensor_population',
        'fits', or 'delta_t'.

    Returns
    -------
    list of matplotlib.figure.Figure
        The figures found for the data in 'path'.

    """
    if plot_type not in ["sensor_population", "fits", "delta_t"]:
        raise TypeError(
            "Type should be 'sensor_population', 'fits', or 'delta_t'"
        )

    folder = os.path.join(os.path.abspath(path), "results", plot_type)
    pattern = os.path.join(glob_escape(folder), f"{output_name(path)}*")
    pickles = sorted(glob(f"{pattern}.pickle") + glob(f"{pattern}.pkl"))
    if not pickles:
        raise FileNotFoundError(
            f"No pickled figure of the data in {path} found in {folder}"
        )

    if interactive:
        matplotlib.use("QtAgg")

    figures = []
    for pickled in pickles:
        fig = load_figure(pickled)
        fig.show()
        figures.append(fig)
    return figures


def gaussian(x, amp, mu, sigma, bkg):
    """Gaussian function.

    Parameters
    ----------
    x : array-like
        The input data.
    amp : float
        Amplitude of the Gaussian.
    mu : float
        Mean (center) of the Gaussian.
    sigma : float
        Standard deviation of the Gaussian.
    bkg : float
        Background offset.

    Returns
    -------
    array-like
        The computed Gaussian values.

    """
    return amp * np.exp(-((x - mu) ** 2) / (2 * sigma**2)) + bkg


def initial_gaussian_guess(x, y):
    """Guess the starting values of a Gaussian-plus-constant fit.

    The peak position comes from the histogram smoothed over five bins:
    the single highest bin of a low-count histogram is as often a noise
    spike as the peak. The width starts at most at 150 ps, because the
    spread of the bin positions says little about the peak.

    Parameters
    ----------
    x : array-like
        Bin centres.
    y : array-like
        Counts in the bins.

    Returns
    -------
    tuple of float
        (amplitude, centre, sigma, background), with the amplitude as
        the peak height above the background.
    """
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    smoothed = np.convolve(y_array, np.ones(5) / 5, mode="same")
    bkg_guess = np.median(y_array)
    amp_guess = max(np.max(smoothed) - bkg_guess, np.max(y_array) / 2)
    mu_guess = x_array[np.argmax(smoothed)]
    sigma_guess = min(np.std(x_array), 150)
    return amp_guess, mu_guess, sigma_guess, bkg_guess


def fit_gaussian(x, y, p0=None, bounds=None):
    """Fit Gaussian function to data.

    Parameters
    ----------
    x : array-like
        The x-axis data.
    y : array-like
        The y-axis data.
    p0 : list, optional
        Initial guess [amp, mu, sigma, bkg]. If None (default), it comes
        from 'initial_gaussian_guess'. Callers with better knowledge of
        the peak position should pass an explicit seed.
    bounds : 2-tuple of array-like, optional
        (lower, upper) parameter bounds passed to curve_fit. If None
        (default), the fit is unbounded, as before.

    Returns
    -------
    tuple
        A tuple containing two elements:
        - popt : array-like
            Optimal values for the parameters so that the sum of the
            squared residuals of `gaussian(x, *popt) - y` is minimized.
        - pcov : 2D array-like
            Estimated covariance of `popt`. The diagonal elements represent
            the variance of the parameter estimates.

    """
    if p0 is None:
        p0 = list(initial_gaussian_guess(x, y))

    # Perform the curve fitting
    if bounds is None:
        popt, pcov = curve_fit(gaussian, x, y, p0=p0)
    else:
        popt, pcov = curve_fit(gaussian, x, y, p0=p0, bounds=bounds)

    # The model depends on sigma squared only, so an unbounded fit can
    # land on a negative sigma; the width is its absolute value
    popt[2] = abs(popt[2])

    return popt, pcov


def pixel_list_transform(pixels: list, preserve_pairs: bool = False):
    """Transform the pixel input into a left and a right list.

    Two input forms are accepted:

    * a flat list of pixel numbers - all combinations of those pixels
      are requested, so both returned lists are the full input list;
    * a list of two lists - the pixels of the first list are paired
      against the pixels of the second one (peak vs. peak).

    A mix of an integer and a list is treated as the two-group form,
    with the integer as a group of its own.

    Parameters
    ----------
        pixels : list
            A list of pixel numbers or a list of two lists of pixel
            numbers.
        preserve_pairs : bool, optional
            Keep each group exactly as given - same order, duplicates
            included - instead of sorting it and dropping repeats. Set
            it for the 1-to-1 functions, where the two groups are read
            position by position, so that pair i is
            (pixels[0][i], pixels[1][i]): there, sorting and
            deduplicating would silently repair the pairing (pixel 255
            listed against 236 other pixels collapses to a single
            entry). Leave it at False where the two groups mean "every
            combination of these against those", for which the order
            and the repeats carry no information. The default is
            False.

    Returns
    -------
        list: A list of the left pixels.
        list: A list of the right pixels.
    """
    if not pixels:
        raise ValueError("'pixels' should not be empty")

    def _is_int(value):
        return isinstance(value, (int, np.integer)) and not isinstance(
            value, bool
        )

    def _to_list(group):
        if _is_int(group):
            return [int(group)]
        if preserve_pairs:
            return [int(pixel) for pixel in group]
        return sorted({int(pixel) for pixel in group})

    # A flat list of pixel numbers: every combination among them
    if all(_is_int(pixel) for pixel in pixels):
        if len(pixels) < 2:
            raise ValueError("at least two pixels are needed for a pair")
        all_pixels = sorted({int(pixel) for pixel in pixels})
        return [all_pixels, list(all_pixels)]

    # Two groups of pixels: the first one against the second one
    if len(pixels) != 2:
        raise TypeError(
            "'pixels' should be a flat list of pixel numbers or a list "
            f"of exactly two lists, got {len(pixels)} elements"
        )

    return [_to_list(pixels[0]), _to_list(pixels[1])]


def __correct_pix_address(pix: int):
    """Pixel address correction.

    Should be used internally only with the "correct_pixel_address"
    function. Transforms the pixel address based on its position.

    Parameters
    ----------
    pix : int
        Pixel address.

    Returns
    -------
    int
        Transformed pixel address.
    """
    if pix > 127:
        pix = 255 - pix
    else:
        pix = pix + 128
    return pix


# def correct_pixels_address(pixels: List[int] | List[List[int]]):
def correct_pixels_address(pixels: list[int] | list[list[int]]):
    """Correct pixel address for all given pixels.

    Return the list with the same dimensions as the input.

    Parameters
    ----------
    pixels : List[int] | List[List[int]]
        List of pixel addresses.

    Returns
    -------
    List[int] | List[List[int]]
        List of transformed pixel addresses.
    """
    if isinstance(pixels, list):
        return [correct_pixels_address(item) for item in pixels]
    else:
        return __correct_pix_address(pixels)


def file_rewrite_handling(file: str, rewrite: bool):
    """Handle file rewriting based on the 'rewrite' parameter.

    The function checks if the specified file exists in the
    'delta_ts_data' directory.
    If it exists and 'rewrite' is True, the file is deleted after a
    countdown (5 sec), this is a good time to stop execution if needed.
    If 'rewrite' is False and the file exists, FileExistsError is
    raised.

    Parameters
    ----------
    file : str
        The file path or name to check for existence and potentially
        rewrite.
    rewrite : bool
        If True, the function attempts to rewrite the file after
        deleting it.
        If False and the file already exists, FileExistsError is
        raised.

    Returns
    -------
    None

    Raises
    ------
    FileExistsError
        If 'rewrite' is False and the file already exists.

    """
    try:
        # os.chdir("delta_ts_data")
        if os.path.isfile(file):
            if rewrite is True:
                print(
                    "\n! ! ! Feather file with timestamps differences already "
                    "exists and will be rewritten ! ! !\n"
                )
                for i in range(5):
                    print(f"\n! ! ! Deleting the file in {5 - i} ! ! !\n")
                    time.sleep(1)
                os.remove(file)
            else:
                raise FileExistsError(
                    f"{file} already exists and 'rewrite' is False."
                )
        # os.chdir("..")
    except FileNotFoundError:
        pass


def data_files(folder: str) -> list[str]:
    """Return the '.dat' files of a folder, sorted by name.

    Every function that names an output after the data files uses this
    order, so that a reader finds the file a writer saved.

    Parameters
    ----------
    folder : str
        Folder with the '.dat' data files.

    Returns
    -------
    list of str
        Absolute paths of the data files.
    """
    folder = os.path.abspath(folder)
    return sorted(
        glob(os.path.join(glob_escape(folder), "*.dat")),
        key=os.path.basename,
    )


def glob_escape(path: str) -> str:
    """Escape the characters 'glob' reads as patterns in a folder name.

    LinoSPAD2 board folders are named like '#33', and a data path can
    hold '[' or ']' as well.
    """
    from glob import escape

    return escape(path)


def output_name(path: str) -> str:
    """Return the name of the outputs made from the data in 'path'.

    It is 'first-last': the names of the first and the last data file,
    without the extension.

    Parameters
    ----------
    path : str
        Folder with the '.dat' data files.

    Returns
    -------
    str
        The output name.

    Raises
    ------
    FileNotFoundError
        If the folder holds no '.dat' files.
    """
    files = data_files(path)
    if not files:
        raise FileNotFoundError(f"No '.dat' files found in {path}")
    first = os.path.splitext(os.path.basename(files[0]))[0]
    last = os.path.splitext(os.path.basename(files[-1]))[0]
    return f"{first}-{last}"


def full_sensor_output_name(
    path: str, motherboard_number1: str, motherboard_number2: str
) -> str:
    """Return the name of the outputs made from two boards' data.

    It is the name of the first data file of the first board and of the
    last data file of the second board, without the extensions.

    Parameters
    ----------
    path : str
        Folder with one sub-folder per board.
    motherboard_number1 : str
        Sub-folder of the first board, for example '#33'.
    motherboard_number2 : str
        Sub-folder of the second board, for example '#21'.

    Returns
    -------
    str
        The output name.

    Raises
    ------
    FileNotFoundError
        If either board folder holds no '.dat' files.
    """
    files1 = data_files(os.path.join(path, motherboard_number1))
    files2 = data_files(os.path.join(path, motherboard_number2))
    if not files1:
        raise FileNotFoundError(f"Data from {motherboard_number1} not found")
    if not files2:
        raise FileNotFoundError(f"Data from {motherboard_number2} not found")
    first = os.path.splitext(os.path.basename(files1[0]))[0]
    last = os.path.splitext(os.path.basename(files2[-1]))[0]
    return f"{first}-{last}"


def find_feather_file(
    path: str,
    ft_file: str | None = None,
    full_sensor: bool = False,
    motherboard_numbers: tuple[str, str] | None = None,
) -> str:
    """Return the '.feather' file with timestamp differences to read.

    Parameters
    ----------
    path : str
        Folder with the data files, or with one sub-folder per board
        for full-sensor data.
    ft_file : str, optional
        A '.feather' file given by the caller. A relative name is looked
        for in the current folder, then in 'path', then in
        'path/delta_ts_data'.
    full_sensor : bool, optional
        Look for the output of a full-sensor run: one sub-folder per
        board, the name made from both boards' files.
    motherboard_numbers : tuple of str, optional
        The two board sub-folders in the order the run was given them.
        Without it both orders of the two '#' sub-folders are tried.

    Returns
    -------
    str
        Absolute path of the '.feather' file.

    Raises
    ------
    FileNotFoundError
        If no such file exists; the message lists the paths tried.
    """
    path = os.path.abspath(path)
    if ft_file is not None:
        candidates = [
            os.path.abspath(ft_file),
            os.path.join(path, ft_file),
            os.path.join(path, "delta_ts_data", ft_file),
        ]
        if not ft_file.endswith(".feather"):
            candidates += [f"{c}.feather" for c in candidates]
    elif not full_sensor:
        candidates = [
            os.path.join(path, "delta_ts_data", f"{output_name(path)}.feather")
        ]
    else:
        if motherboard_numbers is not None:
            orders = [tuple(motherboard_numbers)]
        else:
            boards = sorted(
                os.path.basename(folder)
                for folder in glob(os.path.join(glob_escape(path), "#*"))
                if os.path.isdir(folder)
            )
            if len(boards) != 2:
                raise FileNotFoundError(
                    f"Expected two board folders ('#..') in {path}, found "
                    f"{boards}; give 'motherboard_numbers' or 'ft_file'"
                )
            orders = [(boards[0], boards[1]), (boards[1], boards[0])]
        candidates = [
            os.path.join(
                path,
                "delta_ts_data",
                f"{full_sensor_output_name(path, *order)}.feather",
            )
            for order in orders
        ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "No '.feather' file with timestamp differences found; tried "
        + ", ".join(candidates)
    )


def results_folder(path: str, *parts: str) -> str:
    """Create, if needed, and return a folder under 'path/results'.

    Parameters
    ----------
    path : str
        The data folder.
    *parts : str
        Sub-folders under 'results', for example 'fits'.

    Returns
    -------
    str
        Absolute path of the folder.
    """
    folder = os.path.join(os.path.abspath(path), "results", *parts)
    os.makedirs(folder, exist_ok=True)
    return folder


def error_propagation_division(x, sigma_x, y, sigma_y, rho_xy=0):
    """Calculate error propagation for division operation.

    Parameters
    ----------
    x : float
        Numerator value.
    sigma_x : float
        Uncertainty (standard deviation) associated with x.
    y : float
        Denominator value.
    sigma_y : float
        Uncertainty (standard deviation) associated with y.
    rho_xy : float, optional
        Correlation coefficient between x and y (default is 0).

    Returns
    -------
    float
        The uncertainty (standard deviation) of the result of the division.

    Raises
    ------
    ValueError
        If any of the input values are non-numeric.
    """
    partial_derivative_x = 1 / y
    partial_derivative_y = -x / (y**2)

    term1 = (partial_derivative_x**2) * (sigma_x**2)
    term2 = (partial_derivative_y**2) * (sigma_y**2)
    term3 = (
        2
        * partial_derivative_x
        * partial_derivative_y
        * rho_xy
        * sigma_x
        * sigma_y
    )

    # The covariance term enters with a plus: the sign of the
    # correlation is already carried by the partial derivatives
    sigma_f = np.sqrt(term1 + term2 + term3)

    return sigma_f


def combine_feather_files(path: str, return_data: bool = False):
    """Find all '.feather' files in the folder and combine into one.

    Unpacks the data from each '.feather' file found in the folder,
    concatenates them in a loop, and saved as a 'combined.feather' file.
    In successful runs, the pre-existing 'combined.feather' file is
    ignored and is rewritten. Can be used to combine multiple '.feather'
    files into a single one.

    Parameters
    ----------
    path : str
        Path to the folder with the '.feather' files that need to be
        combined.
    return_data : bool, optional
        Switch for returning the combined dataframe, by default False.

    Returns
    -------
    pandas.DataFrame
        Pandas dataframe with the combined data from all '.feather'
        files found in the folder. Returned only if requested via the
        'return_data' parameter.
    """
    path = os.path.abspath(path)
    combined = os.path.join(path, "combined.feather")
    ft_files = [
        file
        for file in sorted(glob(os.path.join(glob_escape(path), "*.feather")))
        if file != combined
    ]

    data_all = pd.concat(
        [ft.read_feather(file) for file in ft_files], ignore_index=True
    ) if ft_files else pd.DataFrame()

    data_all.to_feather(combined)

    if return_data:
        return data_all
