"""Module for fitting timestamp differences with Gaussian function.

This file can also be imported as a module and contains the following
functions:

    * fit_with_gaussian - fit timestamp differences of a pair of pixels
    with a Gaussian function and plot a histogram of timestamp
    differences and the fit in a single figure.

    * fit_with_gaussian_combine - combine timestamp differences for the
    requested pixels before fitting them with a Gaussian function. Then,
    plot a histogram together with the fit.

    * fit_with_gaussian_all - find all peaks above the given threshold
    and fit them individually with a Gaussian function.

    * fit_with_gaussian_full_sensor - fit timestamp differences of a
    pair of pixels (one from each half of the sensor) with a Gaussian
    function and plot a histogram of timestamp differences and the fit
    in a single figure. The cross-board coincidence peak sits at the
    constant board-to-board skew rather than at zero, so the peak center
    is located automatically before fitting.

    * fit_with_gaussian_lmfit - fit timestamp diferences of a pair of
    pixels using the lmfit library. The main parameters reported are
    the standard deviation, mean value, and contrast, together with
    residuals and signal-to-noise ratio (SNR) defined as a ratio of peak
    height to standard deviation of background.

    * fit_with_gaussian_lmfit_with_stats - the lmfit fit with fit
    diagnostics: reduced chi-square, pull distribution, a test of the
    pulls against N(0, 1), and a check of the parameter uncertainties.

    * unpickle_fit - unpickle the '.pkl' file and return the figure, the
    plot data for each line found (histogram, fit 1, fit 2, etc.) and
    the fit parameters read from the legend.

"""

from __future__ import annotations

import glob
import os
import pickle
import re

import matplotlib as mpl
import numpy as np
import pandas as pd
from lmfit.models import GaussianModel, LinearModel
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnchoredText
from matplotlib.ticker import MaxNLocator
from pandas import DataFrame
from pyarrow import feather as ft
from scipy import signal as sg
from scipy import stats

from daplis.functions import utils

# def fit_with_gaussian(
#     path: str,
#     pixels: List[int] | List[List[int]],
#     ft_file: str = None,
#     range_left: float = -5e3,
#     range_right: float = 5e3,
#     multiplier: int = 1,
#     normalize: bool = False,
#     color_data: str | None = None,
#     color_fit: str | None = None,
#     title_on: bool = True,
#     correct_pix_address: bool = False,
#     return_fit_params: bool = False,
#     pickle_figure: bool = False,
#     file_offset_abs: str = None,
# ) -> DataFrame:
#     """Fit with Gaussian function and plot it.

#     Fits timestamp differences of a pair of pixels with Gaussian
#     function and plots it next to the histogram of the differences.
#     Timestamp differences are collected from a '.feather' file if it
#     exists.

#     Parameters
#     ----------
#     path : str
#         Path to the folder with '.dat' data files or where the
#         '.feather' file with timestamp differences is located.
#     pixels : List[int] | List[List[int]]
#         List of pixel numbers for which the timestamp differences should
#         be calculated and saved or list of two lists with pixel numbers
#         for peak vs. peak calculations.
#     ft_file : str, optional
#         Name of the '.feather' file to use for plotting. Can be used
#         when the raw '.dat' data is not available. The default is None.
#     range_left : float, optional
#         Left limit for the signal window. The default is -5e3.
#     range_right : float, optional
#         Right limit for the signal window. The default is 5e3.
#     multiplier : int, optional
#         Bins of delta t histogram should be in units of 17.857 (average
#         LinoSPAD2 TDC bin width), this parameter helps with changing the
#         bin size while maintaining that rule. Default is 1.
#     normalize : bool, optional
#         Switch for normalizing the plot to median. The default is False.
#     color_data : str, optional
#         For changing the color of the data. The default is "rebeccapurple".
#     color_fit : str, optional
#         For changing the color of the fit. The default is "darkorange".
#     title_on : bool, optional
#         Switch for turning on/off the title of the plot, the title
#         shows the pixels for which the fit is done. The default is True.
#     correct_pix_address : bool, optional
#         Correct pixel address for the FPGA board on side 23. The
#         default is False.
#     return_fit_params : bool, optional
#         Switch for returning the fit parameters for further analysis.
#         The default is False.
#     pickle_figure : bool, optional
#         Switch for pickling the plot. Can be used to extract the plot
#         data. The default is False.
#     file_offset_abs : str, optional
#         Absolute path to the '.npy' file with the offset calibration
#         for the particular board. The default is None.


#     Raises
#     ------
#     FileNotFoundError
#         Raised if no '.dat' data files are found.
#     FileNotFoundError
#         Raised if no '.feather' file with timestamp differences is found.
#     ValueError
#         Raised if no data for the requested pair of pixels is found
#         in the '.feather' file.

#     Returns
#     -------
#     DataFrame.
#         A dataframe with fit parameters and their standard errors.
#         Returned only if the "return_fit_params" is set to True.

#     """
#     plt.ion()

#     os.chdir(path)

#     # Correct pixel addressing for motherboard on side '23'
#     if correct_pix_address:
#         pixels = utils.correct_pixels_address(pixels)

#     # Handle the input pixel list
#     pixels_left, pixels_right = utils.pixel_list_transform(pixels)

#     # If name of the '.feather' file is not provided, get it based on
#     # the '.dat' files in the folder
#     if ft_file is not None:
#         file_name = os.path.basename(ft_file).split(".")[0]
#         feather_file_name = ft_file
#     else:
#         files = sorted(glob.glob("*.dat*"))
#         file_name = files[0][:-4] + "-" + files[-1][:-4]

#         try:
#             os.chdir("delta_ts_data")
#         except FileNotFoundError:
#             raise ("\nFile with data not found")

#         feather_file_name = glob.glob(f"*{file_name}.feather*")[0]

#     if not feather_file_name:
#         raise FileNotFoundError("\nFile with data not found")

#     if return_fit_params:
#         fit_params = {}

#     data = ft.read_feather(f"{feather_file_name}")

#     for pix_left in pixels_left:
#         for pix_right in pixels_right:
#             try:
#                 data_to_plot = data[f"{pix_left},{pix_right}"].dropna()
#             except (ValueError, KeyError):
#                 print(f"No data for {pix_left},{pix_right}")
#                 continue
#             # Check if there any finite values
#             if not np.any(~np.isnan(data_to_plot)):
#                 print(f"No data for {pixels_left},{pixels_right}")
#                 continue

#             data_to_plot = data_to_plot.dropna()
#             data_to_plot = np.array(data_to_plot)

#             # Use the given window for trimming the data for fitting
#             data_to_plot = np.delete(
#                 data_to_plot, np.argwhere(data_to_plot < range_left)
#             )
#             data_to_plot = np.delete(
#                 data_to_plot, np.argwhere(data_to_plot > range_right)
#             )

#             os.chdir(path)

#             # Bins must be in units of 17.857 ps (2500/140)
#             bins = np.arange(
#                 np.min(data_to_plot),
#                 np.max(data_to_plot),
#                 2500 / 140 * multiplier * 2,
#             )

#             # Calculate histogram of timestamp differences for primary guess
#             # of fit parameters and selecting a narrower window for the fit
#             n, b = np.histogram(data_to_plot, bins)

#             try:
#                 n_argmax = np.argmax(n)
#             except ValueError:
#                 print("Couldn't find position of histogram max")

#             if file_offset_abs is not None:
#                 try:
#                     data_offset = np.load(file_offset_abs)
#                     delay_pix1 = data_offset[pix_left]
#                     delay_pix2 = data_offset[pix_right]
#                     data_to_plot = data_to_plot - delay_pix1 + delay_pix2
#                 except FileNotFoundError:
#                     print(
#                         "No absolute path to the '.npy' file with "
#                         "the offset calibration data was provided. Offset "
#                         "calibration is not applied."
#                     )
#                     pass

#             # Bins must be in units of 17.857 ps (2500/140)
#             bins = np.arange(
#                 np.min(data_to_plot),
#                 np.max(data_to_plot),
#                 2500 / 140 * multiplier,
#             )

#             n, b = np.histogram(data_to_plot, bins)

#             if normalize:
#                 n = n / np.median(n)

#             bin_centers = (b - 2500 / 140 * multiplier / 2)[1:]

#             par, pcov = utils.fit_gaussian(bin_centers, n)

#             # Interpolate for smoother fit plot
#             to_fit_b = np.linspace(
#                 np.min(bin_centers),
#                 np.max(bin_centers),
#                 len(bin_centers) * 100,
#             )
#             to_fit_n = utils.gaussian(to_fit_b, par[0], par[1], par[2], par[3])

#             perr = np.sqrt(np.diag(pcov))
#             contrast = par[0] / par[3] * 100
#             contrast_error = utils.error_propagation_division(
#                 par[0], perr[0], par[3], perr[3]
#             )

#             # Contrast error in %
#             contrast_error = contrast_error * 100

#             # Prepare dataframe for fit parameters, if return of them is
#             # requested
#             if return_fit_params:
#                 params_df = pd.DataFrame()
#                 params_df["Fit parameter"] = [
#                     "center (ps)",
#                     "center_error (ps)",
#                     "sigma (ps)",
#                     "sigma_error (ps)",
#                     "contrast (%)",
#                     "contrast_error (%)",
#                 ]
#                 params_df[f"Peak at {par[1]:.0f} ps"] = [
#                     par[1],
#                     perr[1],
#                     par[2],
#                     perr[2],
#                     contrast,
#                     contrast_error,
#                 ]
#                 fit_params[f"{pix_left},{pix_right}"] = params_df

#             fig = plt.figure()
#             fig.subplots_adjust(top=0.94, right=0.93)
#             plt.locator_params(axis="x", nbins=5)
#             plt.xlabel(r"$\Delta$t (ps)")
#             plt.ylabel("# of coincidences (-)")
#             plt.step(
#                 b[1:],
#                 n,
#                 color=color_data,
#                 label="Data",
#             )
#             plt.plot(
#                 to_fit_b,
#                 to_fit_n,
#                 "-",
#                 color=color_fit,
#                 label="Gaussian fit\n"
#                 "\u03c3=({p1}\u00b1{pe1}) ps\n"
#                 "\u03bc=({p2}\u00b1{pe2}) ps\n"
#                 "C=({contrast}\u00b1{contrast_error}) %".format(
#                     # "bkg={bkg}\u00b1{bkg_er}".format(
#                     p1=format(par[2], ".0f"),
#                     p2=format(par[1], ".0f"),
#                     pe1=format(perr[2], ".0f"),
#                     pe2=format(perr[1], ".0f"),
#                     # bkg=format(par[3], ".0f"),
#                     # bkg_er=format(perr[3], ".0f"),
#                     contrast=format(contrast, ".1f"),
#                     contrast_error=format(contrast_error, ".1f"),
#                 ),
#             )
#             plt.legend(loc="best")
#             if title_on is True:
#                 plt.title(
#                     "Gaussian fit of delta t histogram, pixels "
#                     f"{pix_left}, {pix_right}"
#                 )

#             try:
#                 os.chdir("results/fits")
#             except FileNotFoundError:
#                 os.makedirs("results/fits")
#                 os.chdir("results/fits")

#             plt.savefig(f"{file_name}_pixels_{pix_left},{pix_right}_fit.png")

#             # Pickle the figure if requested
#             if pickle_figure:
#                 with open(
#                     f"{file_name}_pixels_{pix_left},{pix_right}_fit.pkl", "wb"
#                 ) as f:
#                     pickle.dump(fig, f)

#             os.chdir("../..")

#     return fit_params if return_fit_params else None


def _stderr(parameter):
    """Return the standard error of an lmfit parameter, nan if it has none.

    lmfit leaves 'stderr' as None when it cannot estimate the
    covariance, which happens on sparse pairs; arithmetic on None raised
    TypeError and ended the loop over all remaining pairs.
    """
    return float("nan") if parameter.stderr is None else parameter.stderr


def _warn_if_no_peak(par, bin_width, window_width, normalize):
    """Print a warning when a fit did not find a real coincidence peak.

    Parameters
    ----------
    par : array-like
        Fitted [amplitude, centre, sigma, background].
    bin_width : float
        Histogram bin width (ps).
    window_width : float
        Width of the fitted window (ps).
    normalize : bool
        Whether the histogram was normalized; the significance test
        needs counts and is skipped otherwise.
    """
    if par[2] > window_width / 6:
        print(
            f"WARNING: fitted sigma ({par[2]:.0f} ps) is comparable "
            "to the fitting window; the fit likely captured "
            "background or an artifact, not a coincidence peak. "
            "A ~21 ns-sigma hump spanning +-52 ns means the data "
            "was taken with the 52 ns timestamp ceiling (TDC "
            "trigger mux set to 0 instead of 2)."
        )
    if par[2] < bin_width * 0.6:
        print(
            f"WARNING: fitted sigma ({par[2]:.0f} ps) is below the "
            f"bin width ({bin_width:.0f} ps); the fit likely "
            "collapsed onto a single-bin noise fluctuation, meaning "
            "no real coincidence peak was found (or the bins are "
            "too coarse for the peak - try a smaller 'multiplier')."
        )
    if not normalize and par[0] < 5 * np.sqrt(max(par[3], 1.0)):
        print(
            f"WARNING: fitted peak amplitude ({par[0]:.1f} counts) "
            "is not statistically significant against the "
            f"background ({par[3]:.1f} counts per bin); there is "
            "likely no real coincidence peak in this window."
        )


def fit_with_gaussian(
    path: str,
    pixels: list[int] | list[list[int]],
    ft_file: str = None,
    range_left: float = -5e3,
    range_right: float = 5e3,
    multiplier: int = 1,
    normalize: bool = False,
    color_data: str | None = None,
    color_fit: str | None = None,
    title_on: bool = True,
    correct_pix_address: bool = False,
    return_fit_params: bool = False,
    pickle_figure: bool = False,
    file_offset_abs: str = None,
) -> DataFrame:
    """Fit with Gaussian function and plot it.

    Fits timestamp differences of a pair of pixels with Gaussian
    function and plots it next to the histogram of the differences.
    Timestamp differences are collected from a '.feather' file if it
    exists.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files or where the
        '.feather' file with timestamp differences is located.
    pixels : List[int] | List[List[int]]
        List of pixel numbers for which the timestamp differences should
        be calculated and saved or list of two lists with pixel numbers
        for peak vs. peak calculations.
    ft_file : str, optional
        Name of the '.feather' file to use for plotting. Can be used
        when the raw '.dat' data is not available. The default is None.
    range_left : float, optional
        Left limit for the signal window. The default is -5e3.
    range_right : float, optional
        Right limit for the signal window. The default is 5e3.
    multiplier : int, optional
        Bins of delta t histogram should be in units of 17.857 (average
        LinoSPAD2 TDC bin width), this parameter helps with changing the
        bin size while maintaining that rule. Default is 1.
    normalize : bool, optional
        Switch for normalizing the plot to median. The default is False.
    color_data : str, optional
        For changing the color of the data. The default is "rebeccapurple".
    color_fit : str, optional
        For changing the color of the fit. The default is "darkorange".
    title_on : bool, optional
        Switch for turning on/off the title of the plot, the title
        shows the pixels for which the fit is done. The default is True.
    correct_pix_address : bool, optional
        Correct pixel address for the FPGA board on side 23. The
        default is False.
    return_fit_params : bool, optional
        Switch for returning the fit parameters for further analysis.
        The default is False.
    pickle_figure : bool, optional
        Switch for pickling the plot. Can be used to extract the plot
        data. The default is False.
    file_offset_abs : str, optional
        Absolute path to the '.npy' file with the offset calibration
        for the particular board. The default is None.


    Raises
    ------
    FileNotFoundError
        Raised if no '.dat' data files are found.
    FileNotFoundError
        Raised if no '.feather' file with timestamp differences is found.
    ValueError
        Raised if no data for the requested pair of pixels is found
        in the '.feather' file.

    Returns
    -------
    DataFrame.
        A dataframe with fit parameters and their standard errors.
        Returned only if the "return_fit_params" is set to True.

    """
    plt.ion()

    os.chdir(path)

    # Correct pixel addressing for motherboard on side '23'
    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    # Handle the input pixel list
    pixels_left, pixels_right = utils.pixel_list_transform(pixels)

    # If name of the '.feather' file is not provided, get it based on
    # the '.dat' files in the folder
    if ft_file is not None:
        file_name = os.path.basename(ft_file).split(".")[0]
        feather_file_name = ft_file
    else:
        files = sorted(glob.glob("*.dat*"))
        file_name = files[0][:-4] + "-" + files[-1][:-4]

        try:
            os.chdir("delta_ts_data")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "\nFile with data not found"
            ) from exc

        feather_file_name = glob.glob(f"*{file_name}.feather*")[0]

    if not feather_file_name:
        raise FileNotFoundError("\nFile with data not found")

    if return_fit_params:
        fit_params = {}

    data = ft.read_feather(f"{feather_file_name}")

    for pix_left in pixels_left:
        for pix_right in pixels_right:
            try:
                data_to_plot = data[f"{pix_left},{pix_right}"].dropna()
            except (ValueError, KeyError):
                print(f"No data for {pix_left},{pix_right}")
                continue
            # Check if there any finite values
            if not np.any(~np.isnan(data_to_plot)):
                print(f"No data for {pixels_left},{pixels_right}")
                continue

            data_to_plot = data_to_plot.dropna()
            data_to_plot = np.array(data_to_plot)

            # Use the given window for trimming the data for fitting
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot < range_left)
            )
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot > range_right)
            )

            os.chdir(path)

            if data_to_plot.size < 2:
                print(
                    f"No data for {pix_left},{pix_right} within "
                    f"[{range_left:.0f}, {range_right:.0f}] ps"
                )
                continue

            # Bins must be in units of 17.857 ps (2500/140)
            bins = np.arange(
                np.min(data_to_plot),
                np.max(data_to_plot),
                2500 / 140 * multiplier * 2,
            )

            # Calculate histogram of timestamp differences for primary guess
            # of fit parameters and selecting a narrower window for the fit
            n, b = np.histogram(data_to_plot, bins)

            try:
                # Kept for the window narrowing commented out below; the
                # call still reports an empty histogram.
                n_argmax = np.argmax(n)  # noqa: F841
            except ValueError:
                print("Couldn't find position of histogram max")

            if file_offset_abs is not None:
                try:
                    data_offset = np.load(file_offset_abs)
                    delay_pix1 = data_offset[pix_left]
                    delay_pix2 = data_offset[pix_right]
                    data_to_plot = data_to_plot - delay_pix1 + delay_pix2
                except FileNotFoundError:
                    print(
                        "No absolute path to the '.npy' file with "
                        "the offset calibration data was provided. Offset "
                        "calibration is not applied."
                    )
                    pass

            # Bins must be in units of 17.857 ps (2500/140)
            bins = np.arange(
                np.min(data_to_plot),
                np.max(data_to_plot),
                2500 / 140 * multiplier,
            )

            n, b = np.histogram(data_to_plot, bins)

            if normalize:
                n = n / np.median(n)

            bin_centers = (b - 2500 / 140 * multiplier / 2)[1:]

            fit_failed = False
            try:
                # The Gaussian has four free parameters, so the
                # histogram must hold at least that many bins;
                # otherwise 'curve_fit' raises a TypeError
                if len(n) < 4:
                    raise RuntimeError(
                        f"only {len(n)} bins in the histogram"
                    )
                par, pcov = utils.fit_gaussian(bin_centers, n)
                _warn_if_no_peak(
                    par,
                    2500 / 140 * multiplier,
                    bin_centers.max() - bin_centers.min(),
                    normalize,
                )

                # Interpolate for smoother fit plot
                to_fit_b = np.linspace(
                    np.min(bin_centers),
                    np.max(bin_centers),
                    len(bin_centers) * 100,
                )
                to_fit_n = utils.gaussian(
                    to_fit_b, par[0], par[1], par[2], par[3]
                )

                perr = np.sqrt(np.diag(pcov))
                contrast = par[0] / par[3] * 100
                contrast_error = utils.error_propagation_division(
                    par[0], perr[0], par[3], perr[3]
                )

                # Contrast error in %
                contrast_error = contrast_error * 100

                # Prepare dataframe for fit parameters, if return of them is
                # requested
                if return_fit_params:
                    params_df = pd.DataFrame()
                    params_df["Fit parameter"] = [
                        "center (ps)",
                        "center_error (ps)",
                        "sigma (ps)",
                        "sigma_error (ps)",
                        "contrast (%)",
                        "contrast_error (%)",
                    ]
                    params_df[f"Peak at {par[1]:.0f} ps"] = [
                        par[1],
                        perr[1],
                        par[2],
                        perr[2],
                        contrast,
                        contrast_error,
                    ]
                    fit_params[f"{pix_left},{pix_right}"] = params_df

            except (RuntimeError, TypeError) as err:
                print(
                    f"Could not fit pixels {pix_left},{pix_right} "
                    f"(too few data points?): {err}"
                )
                fit_failed = True

            fig, ax = plt.subplots()
            fig.subplots_adjust(top=0.94, right=0.93)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.set_xlabel(r"$\Delta$t (ps)")
            ax.set_ylabel("# of coincidences (-)")
            ax.step(b[1:], n, color=color_data, label="Data")

            if not fit_failed:
                ax.plot(
                    to_fit_b,
                    to_fit_n,
                    "-",
                    color=color_fit,
                    label="Gaussian fit\n"
                    "\u03c3=({p1}\u00b1{pe1}) ps\n"
                    "\u03bc=({p2}\u00b1{pe2}) ps\n"
                    "C=({contrast}\u00b1{contrast_error}) %".format(
                        # "bkg={bkg}\u00b1{bkg_er}".format(
                        p1=format(par[2], ".0f"),
                        p2=format(par[1], ".0f"),
                        pe1=format(perr[2], ".0f"),
                        pe2=format(perr[1], ".0f"),
                        # bkg=format(par[3], ".0f"),
                        # bkg_er=format(perr[3], ".0f"),
                        contrast=format(contrast, ".1f"),
                        contrast_error=format(contrast_error, ".1f"),
                    ),
                )
            else:
                at = AnchoredText(
                    "Could not fit",
                    loc="upper right",
                    prop=dict(size="x-small", color="red", weight="bold"),
                    frameon=True,
                )
                at.patch.set_boxstyle("round,pad=0.4")
                at.patch.set_edgecolor("red")
                at.patch.set_alpha(0.8)
                ax.add_artist(at)

            ax.legend(loc="best")
            if title_on is True:
                ax.set_title(
                    "Gaussian fit of delta t histogram, pixels "
                    f"{pix_left}, {pix_right}"
                )

            try:
                os.chdir("results/fits")
            except FileNotFoundError:
                os.makedirs("results/fits")
                os.chdir("results/fits")

            plt.savefig(f"{file_name}_pixels_{pix_left},{pix_right}_fit.png")

            # Pickle the figure if requested
            if pickle_figure:
                with open(
                    f"{file_name}_pixels_{pix_left},{pix_right}_fit.pkl", "wb"
                ) as f:
                    pickle.dump(fig, f)

            os.chdir("../..")

    return fit_params if return_fit_params else None


def fit_with_gaussian_combine(
    path: str,
    pixels: list[int] | list[list[int]],
    ft_file: str = None,
    range_left: float = -5e3,
    range_right: float = 5e3,
    multiplier: int = 1,
    normalize: bool = False,
    color_data: str | None = None,
    color_fit: str | None = None,
    title_on: bool = True,
    correct_pix_address: bool = False,
    return_fit_params: bool = False,
    pickle_figure: bool = False,
    file_offset_abs: str = None,
) -> DataFrame:
    """Fit with Gaussian function and plot it, merging the pixels.

    Fits timestamp differences of a pair of pixels with Gaussian
    function and plots it next to the histogram of the differences.
    Timestamp differences are collected from a '.feather' file if it
    exists. Merges the data from all pixel pairs requested into a
    single peak.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files or where the
        '.feather' file with timestamp differences is located.
    pixels : List[int] | List[List[int]]
        List of pixel numbers for which the timestamp differences should
        be calculated and saved or list of two lists with pixel numbers
        for peak vs. peak calculations.
    ft_file : str, optional
        Name of the '.feather' file to use for plotting. Can be used
        when the raw '.dat' data is not available. The default is None.
    range_left : float, optional
        Left limit for the signal window. The default is -5e3.
    range_right : float, optional
        Right limit for the signal window. The default is 5e3.
    multiplier : int, optional
        Bins of delta t histogram should be in units of 17.857 (average
        LinoSPAD2 TDC bin width), this parameter helps with changing the
        bin size while maintaining that rule. Default is 1.
    normalize : bool, optional
        Switch for normalizing the plot to median. The default is False.
    color_data : str, optional
        For changing the color of the data. The default is "rebeccapurple".
    color_fit : str, optional
        For changing the color of the fit. The default is "darkorange".
    title_on : bool, optional
        Switch for turning on/off the title of the plot, the title
        shows the pixels for which the fit is done. The default is True.
    correct_pix_address : bool, optional
        Correct pixel address for the FPGA board on side 23. The
        default is False.
    return_fit_params : bool, optional
        Switch for returning the fit parameters for further analysis.
        The default is False.
    pickle_figure : bool, optional
        Switch for pickling the plot. Can be used to extract the plot
        data. The default is False.
    file_offset_abs : str, optional
        Absolute path to the '.npy' file with the offset calibration
        for the particular board. The default is None.


    Raises
    ------
    FileNotFoundError
        Raised if no '.dat' data files are found.
    FileNotFoundError
        Raised if no '.feather' file with timestamp differences is found.
    ValueError
        Raised if no data for the requested pair of pixels is found
        in the '.feather' file.

    Returns
    -------
    DataFrame.
        A dataframe with fit parameters and their standard errors.
        Returned only if the "return_fit_params" is set to True.

    """
    plt.ion()

    os.chdir(path)

    # Correct pixel addressing for motherboard on side '23'
    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    # Handle the input pixel list
    pixels_left, pixels_right = utils.pixel_list_transform(pixels)

    # If name of the '.feather' file is not provided, get it based on
    # the '.dat' files in the folder
    if ft_file is not None:
        file_name = os.path.basename(ft_file).split(".")[0]
        feather_file_name = ft_file
    else:
        files = sorted(glob.glob("*.dat*"))
        file_name = files[0][:-4] + "-" + files[-1][:-4]

        try:
            os.chdir("delta_ts_data")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "\nFile with data not found"
            ) from exc

        feather_file_name = glob.glob(f"*{file_name}.feather*")[0]

    if not feather_file_name:
        raise FileNotFoundError("\nFile with data not found")

    if return_fit_params:
        fit_params = {}

    data = ft.read_feather(f"{feather_file_name}")
    data_merged = []
    data_merged = pd.DataFrame(data_merged)

    for pix_left in pixels_left:
        for pix_right in pixels_right:
            try:
                data_to_plot = data[f"{pix_left},{pix_right}"].dropna()
            except (ValueError, KeyError):
                print(f"No data for {pix_left},{pix_right}")
                continue

            # Check if there any finite values
            if not np.any(~np.isnan(data_to_plot)):
                print(f"No data for {pix_left},{pix_right}")
                continue

            data_to_plot = data_to_plot.dropna()
            data_to_plot = np.array(data_to_plot)

            # Use the given window for trimming the data for fitting
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot < range_left)
            )
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot > range_right)
            )

            os.chdir(path)

            if data_to_plot.size < 2:
                print(
                    f"No data for {pix_left},{pix_right} within "
                    f"[{range_left:.0f}, {range_right:.0f}] ps"
                )
                continue

            # Bins must be in units of 17.857 ps (2500/140)
            bins = np.arange(
                np.min(data_to_plot),
                np.max(data_to_plot),
                2500 / 140 * multiplier * 2,
            )

            # Calculate histogram of timestamp differences for primary guess
            # of fit parameters and selecting a narrower window for the fit
            n, b = np.histogram(data_to_plot, bins)

            try:
                # Kept for the window narrowing commented out below; the
                # call still reports an empty histogram.
                n_argmax = np.argmax(n)  # noqa: F841
            except ValueError:
                print("Couldn't find position of histogram max")

            # data_to_plot = np.delete(
            #     data_to_plot,
            #     np.argwhere(data_to_plot < b[n_argmax] - range_left / 2),
            # )
            # data_to_plot = np.delete(
            #     data_to_plot,
            #     np.argwhere(data_to_plot > b[n_argmax] + range_right / 2),
            # )

            if file_offset_abs is not None:
                try:
                    data_offset = np.load(file_offset_abs)
                    delay_pix1 = data_offset[pix_left]
                    delay_pix2 = data_offset[pix_right]
                    data_to_plot = data_to_plot - delay_pix1 + delay_pix2
                except FileNotFoundError:
                    print(
                        "No absolute path to the '.npy' file with "
                        "the offset calibration data was provided. Offset "
                        "calibration is not applied."
                    )
                    pass

            data_merged = pd.concat((data_merged, pd.DataFrame(data_to_plot)))

    if len(data_merged) < 2:
        raise ValueError(
            f"No data for {pixels_left},{pixels_right} within "
            f"[{range_left:.0f}, {range_right:.0f}] ps"
        )

    # Bins must be in units of 17.857 ps (2500/140)
    bins = np.arange(
        np.min(data_merged),
        np.max(data_merged),
        2500 / 140 * multiplier,
    )

    n, b = np.histogram(data_merged, bins)

    if normalize:
        n = n / np.median(n)

    bin_centers = (b - 2500 / 140 * multiplier / 2)[1:]

    par, pcov = utils.fit_gaussian(bin_centers, n)
    _warn_if_no_peak(
        par,
        2500 / 140 * multiplier,
        bin_centers.max() - bin_centers.min(),
        normalize,
    )

    # Interpolate for smoother fit plot
    to_fit_b = np.linspace(
        np.min(bin_centers),
        np.max(bin_centers),
        len(bin_centers) * 100,
    )
    to_fit_n = utils.gaussian(to_fit_b, par[0], par[1], par[2], par[3])

    perr = np.sqrt(np.diag(pcov))
    contrast = par[0] / par[3] * 100
    contrast_error = utils.error_propagation_division(
        par[0], perr[0], par[3], perr[3]
    )

    # Contrast error in %
    contrast_error = contrast_error * 100

    # Prepare dataframe for fit parameters, if return of them is
    # requested
    if return_fit_params:
        params_df = pd.DataFrame()
        params_df["Fit parameter"] = [
            "center (ps)",
            "center_error (ps)",
            "sigma (ps)",
            "sigma_error (ps)",
            "contrast (%)",
            "contrast_error (%)",
        ]
        params_df[f"Peak at {par[1]:.0f} ps"] = [
            par[1],
            perr[1],
            par[2],
            perr[2],
            contrast,
            contrast_error,
        ]
        fit_params[f"{pixels_left},{pixels_right}"] = params_df

    fig = plt.figure()
    fig.subplots_adjust(top=0.94, right=0.93)
    plt.locator_params(axis="x", nbins=5)
    plt.xlabel(r"$\Delta$t (ps)")
    plt.ylabel("# of coincidences (-)")
    plt.step(
        b[1:],
        n,
        color=color_data,
        label="Data",
    )
    plt.plot(
        to_fit_b,
        to_fit_n,
        "-",
        color=color_fit,
        label="Gaussian fit\n"
        "\u03c3=({p1}\u00b1{pe1}) ps\n"
        "\u03bc=({p2}\u00b1{pe2}) ps\n"
        "C=({contrast}\u00b1{contrast_error}) %".format(
            # "bkg={bkg}\u00b1{bkg_er}".format(
            p1=format(par[2], ".0f"),
            p2=format(par[1], ".0f"),
            pe1=format(perr[2], ".0f"),
            pe2=format(perr[1], ".0f"),
            # bkg=format(par[3], ".0f"),
            # bkg_er=format(perr[3], ".0f"),
            contrast=format(contrast, ".1f"),
            contrast_error=format(contrast_error, ".1f"),
        ),
    )
    plt.legend(loc="best")
    if title_on is True:
        plt.title(
            "Gaussian fit of delta t histogram,\n"
            f"pixels {pixels_left[0]}-{pixels_left[-1]}, {pixels_right[0]}-{pixels_right[-1]}"
        )

    try:
        os.chdir("results/fits")
    except FileNotFoundError:
        os.makedirs("results/fits")
        os.chdir("results/fits")

    # fig.tight_layout()  # for perfect spacing between the plots

    plt.savefig(
        f"{file_name}_pixels_{pixels_left[0]}-{pixels_left[-1]},{pixels_right[0]}-{pixels_right[-1]}_fit.png"
    )

    # Pickle the figure if requested
    if pickle_figure:
        with open(
            f"{file_name}_pixels_{pixels_left[0]}-{pixels_left[-1]},{pixels_right[0]}-{pixels_right[-1]}_fit.pkl",
            "wb",
        ) as f:
            pickle.dump(fig, f)

    os.chdir("../..")

    return fit_params if return_fit_params else None


def fit_with_gaussian_all(
    path: str,
    pixels: list[int] | list[list[int]],
    ft_file: str = None,
    threshold_multiplier: float = 1.2,
    range_left: float = -5e3,
    range_right: float = 5e3,
    multiplier: int = 1,
    normalize: bool = False,
    color_d: str | None = None,
    color_f: str | None = None,
    title_on: bool = True,
    correct_pix_address: bool = False,
    return_fit_params: bool = False,
    pickle_figure: bool = False,
) -> DataFrame:
    """Find all peaks above threshold and fit each with Gaussian.

    Finds all peaks above the given threshold (uses the 'threshold_multiplier'
    parameter as a multiplier of the median) and fits each with a
    Gaussian function.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files or where the
        '.feather' file with timestamp differences is located.
    pixels : List[int] | List[List[int]]
        List of pixel numbers for which the timestamp differences should
        be calculated and saved or list of two lists with pixel numbers
        for peak vs. peak calculations.
    ft_file : str, optional
        Name of the '.feather' file to use for plotting. Can be used
        when the raw '.dat' data is not available. The default is None.
    threshold_multiplier : float, optional
        Multiplier for the median of the histogram counts. Used for
        setting a threshold for the peak discovery in the histogram.
        The default is 1.2, or 20% above the median.
    range_left : float, optional
        Left limit for the signal window. The default is -5e3.
    range_right : float, optional
        Right limit for the signal window. The default is 5e3.
    multiplier : int, optional
        Bins of delta t histogram should be in units of 17.857 (average
        LinoSPAD2 TDC bin width). Default is 1.
    normalize : bool, optional
        Switch for normalizing the plot to median. The default is False.
    color_d : str, optional
        Color for the histogram. The default is "rebeccapurple".
    color_f : str, optional
        Color for the fit with Gaussian. The default is "darkorange".
    title_on : bool, optional
        Switch for showing the plot title. The default is "True".
    correct_pix_address : bool, optional
        Correct pixel address for the FPGA board on side 23. The
        default is False.
    return_fit_params : bool, optional
        Switch for returning the fit parameters for further analysis.
        The default is False.
    pickle_figure : bool, optional
        Switch for pickling the plot. Can be used to extract the plot
        data. The default is False.

    Raises
    ------
    FileNotFoundError
        Raised when no '.dat' data files are found.
    FileNotFoundError
        Raised when no '.feather' file with timestamp differences is
        found.
    ValueError
        Raised when no data for the requested pair of pixels was found
        in the '.feather' file.

    Returns
    -------
    DataFrame.
        A dataframe with fit parameters and their standard errors.
        Returned only if the "return_fit_params" is set to True.

    """
    os.chdir(path)

    # Correct pixel addressing for motherboard on side '23'
    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    # Handle the input pixel list
    pixels_left, pixels_right = utils.pixel_list_transform(pixels)

    # If name of the '.feather' file is not provided, get it based on
    # the '.dat' files in the folder
    if ft_file is not None:
        file_name = os.path.basename(ft_file).split(".")[0]
        feather_file_name = ft_file
    else:
        files = sorted(glob.glob("*.dat*"))
        file_name = files[0][:-4] + "-" + files[-1][:-4]

        try:
            os.chdir("delta_ts_data")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "\nFile with data not found"
            ) from exc

        feather_file_name = glob.glob(f"*{file_name}.feather*")[0]

    if not feather_file_name:
        raise FileNotFoundError("\nFile with data not found")

    if return_fit_params:
        fit_params = {}

    data = ft.read_feather(
        f"{feather_file_name}",
    )

    for pix_left in pixels_left:
        for pix_right in pixels_right:
            try:
                data_to_plot = data[f"{pix_left},{pix_right}"].dropna()
            except (ValueError, KeyError):
                print(f"No data for {pix_left},{pix_right}")
                continue

            # Check if there any finite values
            if not np.any(~np.isnan(data_to_plot)):
                print(f"No data for {pix_left},{pix_right}")
                continue

            data_to_plot = data_to_plot.dropna()
            data_to_plot = np.array(data_to_plot)

            # Use the given window for trimming the data for fitting
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot < range_left)
            )
            data_to_plot = np.delete(
                data_to_plot, np.argwhere(data_to_plot > range_right)
            )

            os.chdir(path)

            if data_to_plot.size < 2:
                print(
                    f"No data for {pix_left},{pix_right} within "
                    f"[{range_left:.0f}, {range_right:.0f}] ps"
                )
                continue

            # Bins must be in units of 17.857 ps (2500/140)
            bins = np.arange(
                np.min(data_to_plot),
                np.max(data_to_plot),
                2500 / 140 * multiplier,
            )

            # Calculate histogram of timestamp differences for primary guess
            # of fit parameters and selecting a narrower window for the fit
            n, b = np.histogram(data_to_plot, bins)

            if normalize:
                n = n / np.median(n)

            bin_c = (b - (b[1] - b[0]) / 2)[1:]

            # A peak must clear 'threshold_multiplier' times the median,
            # stand out of the Poisson noise of the background, and sit
            # at least 3 ns from the next one, as each is fitted over
            # +-3 ns; a plain height test found every noise maximum.
            # Only the seven most prominent are fitted.
            median_n = float(np.median(n))
            height = median_n * threshold_multiplier
            if not normalize:
                height = max(height, median_n + 5 * np.sqrt(max(median_n, 1.0)))
            peak_pos, peak_props = sg.find_peaks(
                n,
                height=height,
                distance=max(int(3e3 / (2500 / 140 * multiplier)), 1),
            )
            if peak_pos.size > 7:
                keep = np.sort(np.argsort(peak_props["peak_heights"])[-7:])
                peak_pos = peak_pos[keep]

            fig = plt.figure()
            fig.subplots_adjust(top=0.94, right=0.93)
            plt.xlabel(r"$\Delta$t (ps)")
            plt.ylabel("# of coincidences (-)")
            plt.step(
                bin_c,
                n,
                color=color_d,
                label="Data",
            )

            color_f = [
                "darkorange",
                "#ffa64e",
                "#c16b0f",
                "#ffbf81",
                "#874d13",
                "#ff9931",
                "#e07c09",
            ]
            plt.xticks(
                [-20e3, -10e3, 0, 10e3, 20e3],
                [
                    f"{-20e3:.0f}",
                    f"{-10e3:.0f}",
                    f"{0:.0f}",
                    f"{10e3:.0f}",
                    f"{20e3:.0f}",
                ],
            )
            labels = [
                "Peak 1",
                "Peak 2",
                "Peak 3",
                "Peak 4",
                "Peak 5",
                "Peak 6",
                "Peak 7",
            ]

            # Prepare dataframe for fit parameters, if return of them is
            # requested
            if return_fit_params:
                params_df = pd.DataFrame()
                for _ in peak_pos:
                    params_df["Fit parameter"] = [
                        "center (ps)",
                        "center_error (ps)",
                        "sigma (ps)",
                        "sigma_error (ps)",
                        "contrast (%)",
                        "contrast_error (%)",
                    ]

            for k, peak_ind in enumerate(peak_pos):
                data_to_fit = np.delete(
                    data_to_plot,
                    np.argwhere(data_to_plot < bin_c[peak_ind] - 3e3),
                )
                data_to_fit = np.delete(
                    data_to_fit,
                    np.argwhere(data_to_fit > bin_c[peak_ind] + 3e3),
                )

                # Bins must be in units of 17.857 ps (2500/140)
                bins = np.arange(
                    np.min(data_to_fit),
                    np.max(data_to_fit),
                    2500 / 140 * multiplier,
                )

                counts, bin_edges = np.histogram(data_to_fit, bins)

                if normalize:
                    counts = counts / np.median(counts)

                bin_centers = (bin_edges - (bin_edges[1] - bin_edges[0]) / 2)[
                    1:
                ]

                try:
                    if len(counts) < 4:
                        raise RuntimeError(
                            f"only {len(counts)} bins in the histogram"
                        )
                    par, pcov = utils.fit_gaussian(bin_centers, counts)
                except (RuntimeError, TypeError, ValueError) as err:
                    print(
                        f"Could not fit {labels[k]} of pixels "
                        f"{pix_left},{pix_right}: {err}"
                    )
                    continue

                # Interpolate for smoother fit plot
                to_fit_n1 = utils.gaussian(
                    bin_centers, par[0], par[1], par[2], par[3]
                )

                perr = np.sqrt(np.diag(pcov))

                contrast = par[0] / par[-1] * 100

                contrast_error = utils.error_propagation_division(
                    par[0], perr[0], par[3], perr[3]
                )
                contrast_error = contrast_error * 100

                # Add the fit parameters to the dataframe for returning
                # if requested
                if return_fit_params:
                    column = f"Peak at {par[1]:.0f} ps"
                    if column in params_df.columns:
                        column = f"{column} ({labels[k]})"
                    params_df[column] = [
                        par[1],
                        perr[1],
                        par[2],
                        perr[2],
                        contrast,
                        contrast_error,
                    ]

                plt.plot(
                    bin_centers,
                    to_fit_n1,
                    "-",
                    color=color_f[k],
                    linewidth=2,
                    label=f"{labels[k]}\n"
                    "\u03c3=({p1}\u00b1{pe1}) ps\n"
                    "\u03bc=({p2}\u00b1{pe2}) ps\n"
                    "C=({contrast}\u00b1{contrast_error}) %".format(
                        labels,
                        p1=format(par[2], ".0f"),
                        p2=format(par[1], ".0f"),
                        pe1=format(perr[2], ".0f"),
                        pe2=format(perr[1], ".0f"),
                        contrast=format(contrast, ".1f"),
                        contrast_error=format(contrast_error, ".1f"),
                    ),
                )
                lower_limit = par[1] - 2 * par[2]
                upper_limit = par[1] + 2 * par[2]

                data_in_interval = data_to_fit[
                    (data_to_fit >= lower_limit) & (data_to_fit <= upper_limit)
                ]

                bckg_center_position = par[1] - 7 * par[2]

                bckg_in_2sigma = data_to_fit[
                    (data_to_fit > bckg_center_position - 2 * par[2])
                    & (data_to_fit < bckg_center_position + 2 * par[2])
                ]

                # Poisson errors on the signal and the background
                # windows. Not annotated on the plot at the moment.
                er1 = np.sqrt(len(data_in_interval))  # noqa: F841
                er2 = np.sqrt(len(bckg_in_2sigma))  # noqa: F841

            if return_fit_params:
                fit_params[f"{pix_left},{pix_right}"] = params_df

            plt.xlim(range_left, range_right)
            plt.legend(loc="best")
            if title_on is True:
                plt.title(
                    "Gaussian fit of delta t histogram, pixels "
                    f"{pix_left}, {pix_right}"
                )

            try:
                os.chdir("results/fits")
            except FileNotFoundError as _:
                os.makedirs("results/fits")
                os.chdir("results/fits")

            plt.savefig(
                f"{file_name}_pixels_{pix_left},{pix_right}_all_fit.png"
            )

            # Pickle the figure if requested
            if pickle_figure:
                with open(
                    f"{file_name}_pixels_{pix_left},{pix_right}_all_fit.pkl",
                    "wb",
                ) as f:
                    pickle.dump(fig, f)

            os.chdir("../..")

    return fit_params if return_fit_params else None


# TODO no data to test full sensor plot
#: Width of one window of a 'fit_with_gaussian_full_sensor' scan, in ps,
#: and the step it advances by - the windows tile the range without gaps.
_SCAN_WINDOW_PS = 100e3

#: Bin multiplier used while scanning: 17.857 ps x 10, fine enough for a
#: peak of a few hundred ps and coarse enough to keep the counts per bin up.
_SCAN_MULTIPLIER = 10


def fit_with_gaussian_full_sensor(
    path: str,
    pix_pair: list[int] | list[list[int]],
    ft_file: str = None,
    range_left: float = -5e3,
    range_right: float = 5e3,
    center: float = None,
    multiplier: int = 1,
    normalize: bool = False,
    color_data: str | None = None,
    color_fit: str | None = None,
    title_on: bool = True,
    combine: bool = False,
    return_fit_params: bool = False,
    pickle_figure: bool = False,
    show: bool = False,
    scan: bool = False,
) -> DataFrame:
    """Fit with Gaussian function and plot it.

    Fits timestamp differences of pixels from the two halves of the
    sensor with a Gaussian function and plots a histogram of timestamp
    differences alongside the fit.

    A single pixel of each half can be given, or a list of pixels of
    each half. Several pixels are handled the way 'fit_with_gaussian'
    handles them: every pixel of the left half is taken against every
    pixel of the right half, and each pair is fitted and plotted on its
    own. With 'combine' the differences of all those pairs are instead
    merged into a single histogram and fitted once - the board-to-board
    skew is one constant shared by every pair, so the pairs stack on top
    of each other and a peak too weak to fit pair by pair can still be
    measured. The per-pixel delays of a few ns do not cancel in the
    merged peak, though, so it comes out wider than a single pair unless
    the offset calibration was applied when the differences were
    calculated.

    Parameters
    ----------
    path : str
        Path to the folder containing board sub-folders or the '.feather'
        file with timestamp differences.
    pix_pair : list
        Either two pixel numbers, one from each half of the sensor, or
        two lists of pixel numbers, [[left, ...], [right, ...]], in
        which case every left pixel is taken against every right one.
        Pixels of the right half are given as full-sensor indices
        (256..511), the way the columns of the '.feather' file are
        named.
    ft_file : str, optional
        Name of the '.feather' file to use for plotting. Can be used
        when the raw '.dat' data is not available. The default is None.
    range_left : float, optional
        Left edge of the fit window (in ps), as a strict limit on the
        differences: only those at or above it are fitted and plotted.
        Absolute, unless 'center' is given, in which case it is taken
        relative to that. The default is -5e3.
    range_right : float, optional
        Right edge of the fit window (in ps), as a strict limit on the
        differences: only those at or below it are fitted and plotted.
        Absolute, unless 'center' is given, in which case it is taken
        relative to that. The default is 5e3.
    center : float, optional
        Peak center (in ps) to take 'range_left'/'range_right' relative
        to, for scanning a window around a peak whose position is
        already known. The default is None, in which case the two are
        used as they are given and the window is the same for every
        pair. Nothing is located beforehand either way: cross-board
        coincidence peaks sit at the constant board-to-board skew rather
        than at zero, so a window left at the default of +-5 ns will
        usually hold nothing, and the error that follows reports where
        the differences actually are so the window can be put there.
    multiplier : int, optional
        Bins of delta t histogram should be in units of 17.857 (average
        LinoSPAD2 TDC bin width), this parameter helps with changing the
        bin size while maintaining that rule. Default is 1.
    normalize : bool, optional
        Switch for normalizing the plot to median. The default is False.
    color_data : str, optional
        For changing the color of the data. The default is "rebeccapurple".
    color_fit : str, optional
        For changing the color of the fit. The default is "darkorange".
    title_on : bool, optional
        Switch for turning on/off the title of the plot, the title
        shows the pixels for which the fit is done. The default is True.
    combine : bool, optional
        Switch for merging the differences of all the requested pixel
        pairs into a single peak, fitted and plotted once, instead of
        fitting every pair on its own. Has no effect when a single pair
        is requested. The default is False.
    return_fit_params : bool, optional
        Switch for returning the fit parameters for further analysis.
        The default is False.
    pickle_figure : bool, optional
        Switch for pickling the plot. Can be used to extract the plot
        data. The default is False.
    show : bool, optional
        Switch for putting the figures on screen. Each one is then kept
        open by an interactive backend for as long as the session lives.
        The default is False, in which case the figures are drawn on a
        bare Agg canvas, saved, and dropped, and no window is created.
    scan : bool, optional
        Switch for walking the whole span of the differences in fixed
        100 ns windows instead of fitting one window, for finding a peak
        whose position is not known - an HBT peak, say. Each window is
        fitted and plotted on its own into 'results/fits/scan', named and
        titled with its limits, and the windows are ranked by the
        contrast of their fit against its error at the end. Overrides
        'range_left', 'range_right' and 'multiplier', which say nothing
        while it is on; 'multiplier' is fixed at 10 for the scan. The
        default is False.

    Raises
    ------
    TypeError
        Raised when 'pix_pair' does not hold exactly two elements.
    FileNotFoundError
        Raised when no '.feather' file with timestamp differences is found.
    ValueError
        Raised when no data for any of the requested pairs of pixels was
        found in the '.feather' file, or when a single requested pair
        holds too few differences inside the fit window.

    Returns
    -------
    dict of DataFrame.
        Dataframes with fit parameters and their standard errors, one
        per fitted pair of pixels - or a single one, keyed by the ranges
        of pixels merged, when 'combine' is used. Returned only if the
        "return_fit_params" is set to True.

    """
    # A full-sensor fit draws one figure per pixel pair, and an
    # interactive backend keeps a GPU-backed window alive for every one
    # of them until the session ends - on top of the differences, which
    # already fill the memory. Off screen the figures go onto a bare Agg
    # canvas that pyplot never registers, so nothing is left open.
    if show:
        plt.ion()

    os.chdir(path)

    # Normalize the pixel input: two pixels, one of each half of the
    # sensor, or two lists of pixels to take against each other
    if len(pix_pair) != 2:
        raise TypeError(
            "'pix_pair' should hold exactly two elements: the pixel(s) of "
            "the left half of the sensor and the pixel(s) of the right one"
        )

    def _to_group(group):
        """Return one half of the input as a list of pixel numbers."""
        if isinstance(group, (int, np.integer)) and not isinstance(
            group, bool
        ):
            return [int(group)]
        group = [int(pixel) for pixel in group]
        if not group:
            raise ValueError("'pix_pair' should not hold an empty list")
        return group

    def _group_label(group):
        """Return a short name of a group, for keys and file names."""
        if len(group) == 1:
            return f"{group[0]}"
        return f"{min(group)}-{max(group)}"

    pixels_left = _to_group(pix_pair[0])
    pixels_right = _to_group(pix_pair[1])

    if ft_file is not None:
        feather_file_name = os.path.basename(ft_file).split(".")[0]
        feather_file = ft_file
    else:
        # Assuming the current directory contains the board sub-folders
        folders = glob.glob("*#*")

        if len(folders) < 2:
            raise ValueError(
                "At least two folders with the specified pattern are required."
            )

        # Depending on the order of the folders, the ".feather" file naming
        # could be different. Collect names for both possible orderings.
        os.chdir(folders[0])
        files_all = sorted(glob.glob("*.dat*"))
        feather_file_name1 = files_all[0][:-4] + "-"
        feather_file_name2 = "-" + files_all[-1][:-4]

        os.chdir(f"../{folders[1]}")
        files_all = sorted(glob.glob("*.dat*"))
        feather_file_name1 += files_all[-1][:-4]
        feather_file_name2 = files_all[0][:-4] + feather_file_name2

        os.chdir("..")

        feather_file_path1 = f"delta_ts_data/{feather_file_name1}.feather"
        feather_file_path2 = f"delta_ts_data/{feather_file_name2}.feather"
        feather_file, feather_file_name = (
            (feather_file_path1, feather_file_name1)
            if os.path.isfile(feather_file_path1)
            else (feather_file_path2, feather_file_name2)
        )

        if not os.path.isfile(feather_file):
            raise FileNotFoundError(
                "'.feather' file with timestamps differences was not found"
            )

    data = ft.read_feather(f"{feather_file}")

    # Collect the differences of every requested pair of pixels
    collected = {}
    for pix_left in pixels_left:
        for pix_right in pixels_right:
            key = f"{pix_left},{pix_right}"
            try:
                column = data[key]
            except (ValueError, KeyError):
                print(f"No data for {key}")
                continue
            values = np.array(column.dropna())
            if not values.size:
                print(f"No data for {key}")
                continue
            collected[key] = values

    if not collected:
        raise ValueError("\nNo data for the requested pixel pair available")

    if combine and len(collected) > 1:
        # One peak out of every pair: the board-to-board skew is a single
        # constant shared by all of them, so the differences are merged as
        # they are and one center is located for the lot
        merged_key = (
            f"{_group_label(pixels_left)},{_group_label(pixels_right)}"
        )
        to_fit = {merged_key: np.concatenate(list(collected.values()))}
        pairs_merged = len(collected)
    else:
        to_fit = collected
        pairs_merged = 1

    fits_directory = os.path.join(path, "results", "fits")
    os.makedirs(fits_directory, exist_ok=True)

    def _fit_and_plot(
        data_to_plot, key, window=None, bins_multiplier=None, directory=None
    ):
        """Fit one histogram of differences, plot it, save the figure.

        A scan passes its own 'window' (low, high), 'bins_multiplier' and
        'directory'; a plain fit passes none of them, and the arguments
        of the call are used instead.

        Returns the dataframe of fit parameters, or None if the fit did
        not converge.
        """
        bin_multiplier = (
            multiplier if bins_multiplier is None else bins_multiplier
        )
        bin_width = 2500 / 140 * bin_multiplier
        out_directory = fits_directory if directory is None else directory
        # A scanned window goes into the title and the file name, so the
        # figures of one scan can be told apart and put back in order.
        stamp = (
            ""
            if window is None
            else f"_{window[0]:.0f}ps_{window[1]:.0f}ps"
        )
        # 'range_left' and 'range_right' are strict limits: the window
        # fitted and plotted is exactly [range_left, range_right], in the
        # picoseconds the differences are saved in, so the same numbers
        # always cut the same window whatever the data holds. Nothing is
        # located beforehand and no pair can be windowed differently from
        # the next, which is what makes the window usable for finding a
        # peak in the first place. Cross-board peaks sit at the constant
        # board-to-board skew rather than at zero, so the window has to be
        # put where the peak is - when it misses, the error below says
        # where the differences actually are. Passing 'center' takes the
        # window relative to it instead, for scanning a known peak.
        all_differences = data_to_plot
        if window is not None:
            window_low, window_high = float(window[0]), float(window[1])
        elif center is None:
            window_low, window_high = float(range_left), float(range_right)
        else:
            window_low = float(center) + float(range_left)
            window_high = float(center) + float(range_right)

        # One boolean mask rather than two 'np.delete' passes: each of
        # those built an int64 index array and a full copy of the
        # differences, and a wide 'delta_window' makes them large.
        data_to_plot = all_differences[
            (all_differences >= window_low) & (all_differences <= window_high)
        ]
        if data_to_plot.size < 10:
            # Say where the differences are, so the window can be put on
            # them: the peak position is usually the very thing the window
            # is being moved around to find.
            spread = np.arange(
                all_differences.min(), all_differences.max() + 200, 200
            )
            if spread.size >= 3:
                counts_all, edges_all = np.histogram(all_differences, spread)
                busiest = ((edges_all[:-1] + edges_all[1:]) / 2)[
                    int(np.argmax(counts_all))
                ]
                where = f"they are densest around {busiest:.0f} ps"
            else:
                where = (
                    f"they sit around {np.median(all_differences):.0f} ps"
                )
            raise ValueError(
                f"Only {data_to_plot.size} of the {all_differences.size} "
                f"timestamp differences of {key} fall between "
                f"{window_low:.0f} and {window_high:.0f} ps. They span "
                f"{all_differences.min():.0f} ... "
                f"{all_differences.max():.0f} ps and {where}. "
                "'range_left'/'range_right' are strict limits, so move them "
                "onto the peak - or pass 'center' to have them taken "
                "relative to it."
            )

        # Coarse histogram (double bin width) for a primary guess of the
        # peak position: the single highest fine bin is dominated by shot
        # noise at low counts, the coarse maximum is more robust.
        bins_coarse = np.arange(
            np.min(data_to_plot),
            np.max(data_to_plot),
            bin_width * 2,
        )
        n_coarse, b_coarse = np.histogram(data_to_plot, bins_coarse)
        mu_seed = ((b_coarse[:-1] + b_coarse[1:]) / 2)[np.argmax(n_coarse)]

        # Bins must be in units of 17.857 ps (2500/140)
        bins = np.arange(
            np.min(data_to_plot),
            np.max(data_to_plot),
            bin_width,
        )

        n, b = np.histogram(data_to_plot, bins)

        if normalize:
            n = n / np.median(n)

        bin_centers = (b - bin_width / 2)[1:]

        params_df = None
        fit_failed = False
        try:
            # Seed the fit from the coarse peak and constrain it to
            # physically meaningful values (non-negative amplitude and
            # background, center inside the window) so that a featureless
            # or artifact-dominated histogram cannot produce a "successful"
            # fit with a negative background and nonsense contrast.
            window_width = bin_centers.max() - bin_centers.min()
            bkg_seed = float(np.median(n))
            p0 = [
                max(float(np.max(n)) - bkg_seed, 1.0),
                mu_seed,
                max(150.0, bin_width),
                max(bkg_seed, 0.0),
            ]
            fit_bounds = (
                [0.0, bin_centers.min(), bin_width / 2, 0.0],
                [np.inf, bin_centers.max(), window_width, np.inf],
            )
            par, pcov = utils.fit_gaussian(
                bin_centers, n, p0=p0, bounds=fit_bounds
            )

            _warn_if_no_peak(par, bin_width, window_width, normalize)

            # Interpolate for smoother fit plot
            to_fit_b = np.linspace(
                np.min(bin_centers),
                np.max(bin_centers),
                len(bin_centers) * 100,
            )
            to_fit_n = utils.gaussian(to_fit_b, par[0], par[1], par[2], par[3])

            perr = np.sqrt(np.diag(pcov))
            contrast = par[0] / par[3] * 100
            contrast_error = utils.error_propagation_division(
                par[0], perr[0], par[3], perr[3]
            )

            # Contrast error in %
            contrast_error = contrast_error * 100

            params_df = pd.DataFrame()
            params_df["Fit parameter"] = [
                "center (ps)",
                "center_error (ps)",
                "sigma (ps)",
                "sigma_error (ps)",
                "contrast (%)",
                "contrast_error (%)",
            ]
            params_df[f"Peak at {par[1]:.0f} ps"] = [
                par[1],
                perr[1],
                par[2],
                perr[2],
                contrast,
                contrast_error,
            ]

        except RuntimeError:
            print(f"Could not fit pixels {key} (too few data points?)")
            fit_failed = True

        if show:
            fig, ax = plt.subplots()
        else:
            # 'frameon' is forced the way 'plt.figure' forces it: a style
            # may leave 'figure.frameon' off, and a figure built straight
            # from the class honours that and saves with a transparent
            # background, while the pyplot path silently overrides it.
            # The two paths have to put out the same picture.
            fig = Figure(frameon=True)
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
        fig.subplots_adjust(top=0.94, right=0.93)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel(r"$\Delta$t (ps)")
        ax.set_ylabel("# of coincidences (-)")
        ax.step(b[1:], n, color=color_data, label="Data")

        if not fit_failed:
            ax.plot(
                to_fit_b,
                to_fit_n,
                "-",
                color=color_fit,
                label="Gaussian fit\n"
                "σ=({p1}±{pe1}) ps\n"
                "μ=({p2}±{pe2}) ps\n"
                "C=({contrast}±{contrast_error}) %".format(
                    p1=format(par[2], ".0f"),
                    p2=format(par[1], ".0f"),
                    pe1=format(perr[2], ".0f"),
                    pe2=format(perr[1], ".0f"),
                    contrast=format(contrast, ".1f"),
                    contrast_error=format(contrast_error, ".1f"),
                ),
            )
        else:
            at = AnchoredText(
                "Could not fit",
                loc="upper right",
                prop=dict(size="x-small", color="red", weight="bold"),
                frameon=True,
            )
            at.patch.set_boxstyle("round,pad=0.4")
            at.patch.set_edgecolor("red")
            at.patch.set_alpha(0.8)
            ax.add_artist(at)

        ax.legend(loc="best")
        if title_on is True:
            pix_left_title, pix_right_title = key.split(",")
            title = (
                "Gaussian fit of delta t histogram, pixels "
                f"{pix_left_title}, {pix_right_title}"
            )
            if pairs_merged > 1:
                title += f" ({pairs_merged} pairs combined)"
            if window is not None:
                title += (
                    f"\nwindow [{window_low:.0f}, {window_high:.0f}] ps"
                )
            ax.set_title(title)

        fig.savefig(
            os.path.join(
                out_directory,
                f"{feather_file_name}_pixels_{key}_fit{stamp}.png",
            )
        )

        if pickle_figure:
            with open(
                os.path.join(
                    out_directory,
                    f"{feather_file_name}_pixels_{key}_fit{stamp}.pkl",
                ),
                "wb",
            ) as f:
                pickle.dump(fig, f)

        if not show:
            # pyplot never held it, so clearing it releases the artists
            # now instead of at the next collection
            fig.clear()

        return params_df

    fit_params = {}

    if scan:
        # Hunting for an HBT peak: nothing says where it sits, so instead
        # of placing one window by hand the whole span of the differences
        # is walked in fixed windows. The window and the binning are the
        # scan's own - 'range_left', 'range_right' and 'multiplier' say
        # nothing here.
        scan_directory = os.path.join(fits_directory, "scan")
        os.makedirs(scan_directory, exist_ok=True)
        found = []
        for key, values in to_fit.items():
            # The edges are put on a fixed grid rather than on the data,
            # so the same windows come up whatever a run happens to span
            # and two scans can be laid side by side.
            # The windows overlap by half: with edges only at multiples
            # of the window, a peak at 0 ps - every same-board peak and
            # every offset-calibrated one - was cut in two at an edge
            first = np.floor(values.min() / _SCAN_WINDOW_PS) * _SCAN_WINDOW_PS
            last = np.ceil(values.max() / _SCAN_WINDOW_PS) * _SCAN_WINDOW_PS
            edges = np.arange(
                first - _SCAN_WINDOW_PS / 2, last, _SCAN_WINDOW_PS / 2
            )
            print(
                f"\nScanning {key}: {edges.size} windows of "
                f"{_SCAN_WINDOW_PS / 1e3:.0f} ns overlapping by half, "
                f"{first:.0f} ... {last:.0f} ps"
            )
            for low in edges:
                window = (float(low), float(low) + _SCAN_WINDOW_PS)
                try:
                    params_df = _fit_and_plot(
                        values,
                        key,
                        window=window,
                        bins_multiplier=_SCAN_MULTIPLIER,
                        directory=scan_directory,
                    )
                except ValueError:
                    print(
                        f"    [{window[0]:.0f}, {window[1]:.0f}] ps: too "
                        "few differences, skipped"
                    )
                    continue
                if params_df is None:
                    continue
                label = f"{key} [{window[0]:.0f},{window[1]:.0f}]"
                fit_params[label] = params_df
                # contrast against its own error: a peak worth looking at
                # stands well above the background of its own window
                contrast = float(params_df.iloc[4, 1])
                contrast_error = float(params_df.iloc[5, 1])
                if contrast_error > 0:
                    found.append(
                        (contrast / contrast_error, label, params_df)
                    )

        if found:
            found.sort(reverse=True, key=lambda item: item[0])
            print(
                f"\nWindows by contrast over its error - a real peak "
                "stands out here, and every one of them is plotted in "
                f"'{os.path.join('results', 'fits', 'scan')}':"
            )
            for significance, label, params_df in found[:10]:
                print(
                    f"    {significance:5.1f}  {label} ps: "
                    f"center {float(params_df.iloc[0, 1]):.0f} ps, "
                    f"sigma {float(params_df.iloc[2, 1]):.0f} ps, "
                    f"contrast {float(params_df.iloc[4, 1]):.1f} %"
                )
            print(
                "    (a fit is reported for every window, so a high place "
                "on its own is not a detection - read the warnings above "
                "and look at the figure)"
            )
        else:
            print("\nNo window yielded a fit.")

        return fit_params if return_fit_params else None

    for key, values in to_fit.items():
        try:
            params_df = _fit_and_plot(values, key)
        except ValueError as err:
            # A single requested pair with nothing to fit is an error; one
            # empty pair out of many is skipped so the rest still get fitted
            if len(to_fit) == 1:
                raise
            print(f"Skipping {key}: {err}")
            continue
        if params_df is not None:
            fit_params[key] = params_df

    return fit_params if return_fit_params else None


def fit_with_gaussian_lmfit(
    path: str,
    pixels: list[int] | list[list[int]],
    ft_file: str = None,
    range_left: float = -5e3,
    range_right: float = 5e3,
    multiplier: int = None,
    normalize: bool = False,
    return_fit_params: bool = False,
    interpolate_fit: bool = True,
    correct_pix_address: bool = False,
    pickle_figure: bool = False,
):
    """Fit with Gaussian function and plot it, using lmfit library.

    Fits timestamp differences of a pair of pixels with Gaussian
    function and plots it over to the histogram of the differences.
    Timestamp differences are collected from a '.feather' file.
    Additionally, the residuals are calculated and plotted below the
    data and fit, together with a normal distribution of them.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files or where the
        '.feather' file with timestamp differences is located.
    pixels : List[int] | List[List[int]]
        List of pixel numbers for which the timestamp differences should
        be calculated and saved or list of two lists with pixel numbers
        for peak vs. peak calculations.
    ft_file : str, optional
        Name of the '.feather' file with the timestamp differences.
        Should be provided when the data files are not available. The
        default is None.
    range_left : float, optional
        Left limit for the signal window. The default is -5e3.
    range_right : float, optional
        Right limit for the signal window. The default is 5e3.
    multiplier : int, optional
        Bins of delta t histogram should be in units of 17.857 (average
        LinoSPAD2 TDC bin width), this parameter helps with changing the
        bin size while maintaining that rule. Default is 1.
    normalize : bool, optional
        Switch for normalizing the plot to median. The default is False.
    return_fit_parameters : bool, optional
        Switch for returning the fit parameters as they are returned
        by the lmfit library. The default is False.
    interpolate_fit: bool, optional
        Switch for an interpolated fit. The default is True.
    correct_pix_address : bool, optional
        Correct pixel address for the FPGA board on side 23. The
        default is False.
    pickle_figure : bool, optional
        Switch for pickling the plot. Can be used to extract the plot
        data. The default is False.

    Returns
    -------
    lmfit.parameter.Parameters
        Parameters of the fit as returned by the lmfit library. Returned
        only if the "return_fit_params" is set to True.

    Raises
    ------
    FileNotFoundError
        Raised if the 'delta_ts_data' folder was not found.
    """
    os.chdir(path)

    # Correct pixel addressing for motherboard on side '23'
    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    # Handle the input pixel list
    pixels_left, pixels_right = utils.pixel_list_transform(pixels)

    # If name of the '.feather' file is not provided, get it based on
    # the '.dat' files in the folder
    if ft_file is not None:
        file_name = os.path.basename(ft_file).split(".")[0]
        feather_file_name = ft_file
    else:
        files = sorted(glob.glob("*.dat*"))
        file_name = files[0][:-4] + "-" + files[-1][:-4]

        try:
            os.chdir("delta_ts_data")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Folder 'delta_ts_data' with the "
                "timestamps differences was not found."
            ) from exc

        feather_file_name = glob.glob(f"*{file_name}.feather*")[0]

    # # Select the column of delta ts for the requested pair of pixels
    # if pix_pair is not None:
    #     try:
    #         data = ft.read_feather(
    #             ft_file,
    #             columns=[f"{pix_pair[0]},{pix_pair[1]}"],
    #         )
    #     except ArrowInvalid:
    #         raise ArrowInvalid(
    #             "Data for the requested pair of pixels were not found"
    #         )
    # else:
    #     data = ft.read_feather(ft_file)
    #     pix_pair = [int(x) for x in data.columns[0].split(",")]

    if not feather_file_name:
        raise FileNotFoundError("\nFile with data not found")

    if return_fit_params:
        fit_params = {}

    data = ft.read_feather(f"{feather_file_name}")

    for pix_left in pixels_left:
        for pix_right in pixels_right:
            try:
                data_to_plot = data[f"{pix_left},{pix_right}"].dropna()
            except KeyError:
                print(f"No data for {pix_left},{pix_right}")
                continue

            # Select a window around the signal
            data_signal = data_to_plot[
                (data_to_plot >= range_left) & (data_to_plot <= range_right)
            ].dropna()

            # TODO - data problems - wider range for bckg
            # For SNR - can't use wider bckg range because of data problems
            # data_bckg = data[(data < range_left) | (data > range_right)].dropna()

            # n, _ = np.histogram(data_bckg, bins=200)
            # bckg_stderr = np.std(n)

            # Select background data for SNR calculation
            data_bckg = data_to_plot[
                (data_to_plot > range_right)
                & (data_to_plot < range_right + 10e3)
            ].dropna()

            n, _ = np.histogram(data_bckg, bins=200)

            # Normalize - same as signal
            if normalize:
                n = n / np.median(n)

            # The divisor in the SNR (signal height / sigma of bckg)
            # Original: bin-to-bin scatter across background bins
            # bckg_stderr = np.std(n)
            # bckg_stderr_err = bckg_stderr / np.sqrt((2 * np.sum(n) - 1))

            # Alternative: Poissonian noise of a single bin (sqrt of mean bin count)
            # More accurate when background is flat; roll back to lines above if not
            bckg_stderr = np.sqrt(np.mean(n))
            bckg_stderr_err = (
                1 / (2 * np.sqrt(np.mean(n))) * (np.std(n) / np.sqrt(len(n)))
            )

            # Calculate histogram
            # Scott's rule for the number of bins

            if multiplier is None:
                number_of_bins = (
                    3.5
                    * np.std(data_signal.values)
                    / len(data_signal.values) ** (1 / 3)
                )
                multiplier = int(number_of_bins / (2500 / 140))

            try:
                bins = np.arange(
                    np.min(data_signal),
                    np.max(data_signal),
                    2500 / 140 * multiplier,
                )
                counts, bins = np.histogram(data_signal, bins)
            except ValueError:
                print(f"Can't calculate bins for {pix_left},{pix_right}")
                continue

            # Normalize
            if normalize:
                counts = counts / np.median(counts)

            bin_centers = (bins[:-1] + bins[1:]) / 2

            # Composite fit: Gaussian for the peak + linear for bckg of random
            # coincidences
            model_peak = GaussianModel()
            model_bckg = LinearModel()

            # Guess the initial values of parameters
            params_peak = model_peak.guess(counts, x=bin_centers)
            params_bckg = model_bckg.guess(counts, x=bin_centers)
            params = params_peak + params_bckg

            params["amplitude"].min = 0
            params["height"].min = 0
            # params["height"].max = 1

            # Combine the models
            model = model_peak + model_bckg

            # Do the fitting
            # Use Poissonian weights (1/sqrt(N)) so that chi2red is meaningful
            poisson_weights = 1 / np.sqrt(np.maximum(counts, 1))
            result = model.fit(
                counts,
                params,
                x=bin_centers,
                weights=poisson_weights,
                max_nfev=1000,
            )

            # For smoother fit
            if interpolate_fit:
                fit_bins_plot = np.linspace(
                    np.min(bin_centers),
                    np.max(bin_centers),
                    len(bin_centers) * 100,
                )
                fit_counts_plot = utils.gaussian(
                    fit_bins_plot,
                    result.params["height"].value,
                    result.params["center"].value,
                    result.params["sigma"].value,
                    result.params["intercept"].value,
                )

            # Plot results
            fig, ((ax1, _), (ax2, ax3)) = plt.subplots(
                2,
                2,
                gridspec_kw={"width_ratios": [3, 1], "height_ratios": [3, 1]},
            )
            fig.subplots_adjust(top=0.94, right=0.93)

            # Data + fit
            ax1.plot(bin_centers, counts, ".", label="Data")
            if not interpolate_fit:
                ax1.plot(
                    bin_centers,
                    result.best_fit,
                    label="Gaussian fit",
                )
            else:
                ax1.plot(
                    fit_bins_plot,
                    fit_counts_plot,
                    label="Gaussian fit",
                )
            if normalize:
                ax1.set_ylabel("Norm. coincidences (-)")

            else:
                ax1.set_ylabel("Coincidences (-)")

            ax1.set_xticks([], [])
            ax1.legend()
            ax1.set_xlim(
                range_left,
                range_right,
            )

            if normalize:
                contrast = result.params["height"].value * 100
                contrast_stderr = _stderr(result.params["height"]) * 100
            else:
                contrast = (
                    result.params["height"].value
                    / result.params["intercept"].value
                    * 100
                )
                contrast_stderr = (
                    utils.error_propagation_division(
                        result.params["height"].value,
                        _stderr(result.params["height"]),
                        result.params["intercept"].value,
                        _stderr(result.params["intercept"]),
                    )
                    * 100
                )
            # Parameters
            SNR = result.params["height"] / bckg_stderr
            SNR_err = utils.error_propagation_division(
                result.params["height"].value,
                _stderr(result.params["height"]),
                bckg_stderr,
                bckg_stderr_err,
            )
            try:
                fit_params_text = "\n".join(
                    [
                        "Fit parameters",
                        "                           ",
                        rf"$\sigma$: ({result.params['sigma'].value:.0f}"
                        f"±{_stderr(result.params['sigma']):.0f}) ps",
                        rf"$\mu$: ({result.params['center'].value:.0f}"
                        f"±{_stderr(result.params['center']):.0f}) ps",
                        f"C: ({contrast:.0f}" f"±{contrast_stderr:.0f}) %",
                        f"SNR: ({SNR:.0f}" rf"±{SNR_err:.0f}) $\sigma$",
                    ]
                )
            except TypeError:
                continue

            fc = mpl.rcParams.get("patch.facecolor", "white")

            # If color is the default Matplotlib blue, override it:
            if fc == mpl.rcParamsDefault["patch.facecolor"]:
                fc = "white"

            ax1.text(
                1.05,
                0.5,
                fit_params_text,
                transform=ax1.transAxes,
                fontsize="small",
                bbox=dict(
                    boxstyle="round,pad=0.5",
                    # facecolor=mpl.rcParams["patch.facecolor"],
                    facecolor=fc,
                    edgecolor=mpl.rcParams.get("patch.edgecolor", "black"),
                ),
            )

            # Plot the residuals
            result.plot_residuals(
                ax=ax2,
                title=" ",
                datafmt=".",
            )
            ax2.set_ylabel("Residuals (-)")
            ax2.set_xlabel(r"$\Delta$t (ps)")
            ax2.set_xlim(
                range_left,
                range_right,
            )
            ax2.set_xticks(np.linspace(range_left + 1e3, range_right - 1e3, 3))
            ax2.set_xticklabels(
                np.linspace(
                    range_left + 1e3, range_right - 1e3, 3, dtype=np.int32
                )
            )
            # Plot the distribution of residuals with a Gaussian fit
            residuals = counts - result.best_fit
            counts_residuals, bins_residuals = np.histogram(residuals, bins=20)
            bins_residuals_edges = (
                bins_residuals[:-1] + bins_residuals[1:]
            ) / 2
            ax3.plot(
                counts_residuals,
                bins_residuals_edges,
                ".",
            )

            model_residuals = GaussianModel()
            params_residuals = model_residuals.guess(
                counts_residuals, x=bins_residuals_edges
            )
            result_residuals = model_residuals.fit(
                counts_residuals, params_residuals, x=bins_residuals_edges
            )

            ax3.plot(
                result_residuals.best_fit,
                bins_residuals_edges,
                label="\n".join(
                    [
                        rf"$\sigma$: {result_residuals.params['sigma'].value:.2f}",
                        rf"$\mu$: {round(result_residuals.params['center'].value, 3):.2f}",
                    ]
                ),
            )
            y_limits = ax2.get_ylim()
            ax3.set_ylim(y_limits)
            ax3.set_yticks([], [])
            ax3.legend(loc="best")

            fig.delaxes(_)
            plt.tight_layout()
            plt.subplots_adjust(hspace=0.05)
            plt.subplots_adjust(wspace=0.05)

            # Plot the report of the data fit
            print(result.fit_report())

            # Save the plot
            try:
                os.chdir(os.path.join(path, r"results/fits"))
            except FileNotFoundError as _:
                os.makedirs(os.path.join(path, r"results/fits"))
                os.chdir(os.path.join(path, r"results/fits"))

            # plot_name = ft_file.split(".")[0]
            plot_name = file_name
            plt.savefig(
                f"{plot_name}_pixels_{pix_left},{pix_right}_fancy_fit.png"
            )

            # Pickle the figure if requested
            if pickle_figure:
                with open(
                    f"{file_name}_pixels_{pix_left},{pix_right}_fancy_fit.pkl",
                    "wb",
                ) as f:
                    pickle.dump(fig, f)

            if return_fit_params:
                norm_residuals = (counts - result.best_fit) / np.sqrt(
                    np.maximum(counts, 1)
                )
                fit_params[f"{pix_left},{pix_right}"] = {
                    "params": result.params,
                    "redchi": result.redchi,
                    "chisqr": result.chisqr,
                    "nfree": result.nfree,
                    "norm_residuals": norm_residuals,
                }

    os.chdir("../..")

    if return_fit_params:
        return fit_params


def fit_with_gaussian_lmfit_with_stats(
    path: str,
    pixels: list[int] | list[list[int]],
    ft_file: str = None,
    range_left: float = -5e3,
    range_right: float = 5e3,
    multiplier: int = None,
    normalize: bool = False,
    return_fit_params: bool = False,
    interpolate_fit: bool = True,
    correct_pix_address: bool = False,
    pickle_figure: bool = False,
):
    """Fit with Gaussian + linear model and produce fit-quality diagnostics.

    Extended version of fit_with_gaussian_fancy that adds four diagnostic
    layers on top of the standard fit:

    1. AIC comparison — fits a linear-only (no-peak) model alongside the
       Gaussian + linear model. ΔAIC = AIC_linear - AIC_full is reported;
       ΔAIC > 10 is strong evidence the peak is real.

    2. Pull plot — normalized residuals (y - fit) / sqrt(y) plotted against
       Δt with ±1σ and ±2σ reference lines, so systematic model failures
       are immediately visible.

    3. Per-pair KS test — tests whether the pull distribution is consistent
       with N(0, 1), reported as a p-value on the residuals panel.

    4. Parameter reliability check — flags any parameter whose stderr is
       None (fit unstable) or whose stderr/value ratio exceeds 0.5
       (result uncertain); the ratio is not tested for the centre and the
       slope, which sit near zero by design. Printed to console per pair.

    When more than one pixel pair is processed, a summary figure is also
    saved showing the chi2red distribution across pairs and the pooled
    pull distribution with a KS test.

    Parameters
    ----------
    path : str
        Path to the folder with '.dat' data files or where the
        '.feather' file with timestamp differences is located.
    pixels : List[int] | List[List[int]]
        List of pixel numbers for which the timestamp differences should
        be calculated and saved or list of two lists with pixel numbers
        for peak vs. peak calculations.
    ft_file : str, optional
        Name of the '.feather' file with the timestamp differences.
        Should be provided when the data files are not available. The
        default is None.
    range_left : float, optional
        Left limit for the signal window. The default is -5e3.
    range_right : float, optional
        Right limit for the signal window. The default is 5e3.
    multiplier : int, optional
        Bins of delta t histogram should be in units of 17.857 (average
        LinoSPAD2 TDC bin width), this parameter helps with changing the
        bin size while maintaining that rule. Default is None (auto).
    normalize : bool, optional
        Switch for normalizing the plot to median. The default is False.
    return_fit_params : bool, optional
        Switch for returning fit results per pixel pair as a dict. The
        default is False.
    interpolate_fit : bool, optional
        Switch for an interpolated fit curve. The default is True.
    correct_pix_address : bool, optional
        Correct pixel address for the FPGA board on side 23. The
        default is False.
    pickle_figure : bool, optional
        Switch for pickling per-pair plots. The default is False.

    Returns
    -------
    dict, optional
        Keyed by "left,right" pixel pair strings. Each value is a dict
        with keys: params, redchi, chisqr, nfree, norm_residuals,
        delta_aic, ks_p. Returned only if return_fit_params is True.

    Raises
    ------
    FileNotFoundError
        Raised if the 'delta_ts_data' folder was not found.
    """
    os.chdir(path)

    if correct_pix_address:
        pixels = utils.correct_pixels_address(pixels)

    pixels_left, pixels_right = utils.pixel_list_transform(pixels)

    if ft_file is not None:
        file_name = os.path.basename(ft_file).split(".")[0]
        feather_file_name = ft_file
    else:
        files = sorted(glob.glob("*.dat*"))
        file_name = files[0][:-4] + "-" + files[-1][:-4]

        try:
            os.chdir("delta_ts_data")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Folder 'delta_ts_data' with the "
                "timestamps differences was not found."
            ) from exc

        feather_file_name = glob.glob(f"*{file_name}.feather*")[0]

    if not feather_file_name:
        raise FileNotFoundError("\nFile with data not found")

    if return_fit_params:
        fit_params = {}

    # Accumulators for the cross-pair summary figure
    all_norm_residuals = []
    all_redchis = []

    data = ft.read_feather(f"{feather_file_name}")

    for pix_left in pixels_left:
        for pix_right in pixels_right:
            try:
                data_to_plot = data[f"{pix_left},{pix_right}"].dropna()
            except KeyError:
                print(f"No data for {pix_left},{pix_right}")
                continue

            data_signal = data_to_plot[
                (data_to_plot >= range_left) & (data_to_plot <= range_right)
            ].dropna()

            data_bckg = data_to_plot[
                (data_to_plot > range_right)
                & (data_to_plot < range_right + 10e3)
            ].dropna()

            n, _ = np.histogram(data_bckg, bins=200)

            if normalize:
                n = n / np.median(n)

            bckg_stderr = np.sqrt(np.mean(n))
            bckg_stderr_err = (
                1 / (2 * np.sqrt(np.mean(n))) * (np.std(n) / np.sqrt(len(n)))
            )

            if multiplier is None:
                number_of_bins = (
                    3.5
                    * np.std(data_signal.values)
                    / len(data_signal.values) ** (1 / 3)
                )
                multiplier = int(number_of_bins / (2500 / 140))

            try:
                bins = np.arange(
                    np.min(data_signal),
                    np.max(data_signal),
                    2500 / 140 * multiplier,
                )
                counts, bins = np.histogram(data_signal, bins)
            except ValueError:
                print(f"Can't calculate bins for {pix_left},{pix_right}")
                continue

            if normalize:
                counts = counts / np.median(counts)

            bin_centers = (bins[:-1] + bins[1:]) / 2
            poisson_weights = 1 / np.sqrt(np.maximum(counts, 1))

            # --- 1. Gaussian + linear model ---
            model_peak = GaussianModel()
            model_bckg_fit = LinearModel()
            params_peak = model_peak.guess(counts, x=bin_centers)
            params_bckg_fit = model_bckg_fit.guess(counts, x=bin_centers)
            params = params_peak + params_bckg_fit
            params["amplitude"].min = 0
            params["height"].min = 0
            params.add("bin_width", value=2500 / 140 * multiplier, vary=False)
            params.add("population", expr="amplitude / bin_width")
            model = model_peak + model_bckg_fit
            result = model.fit(
                counts,
                params,
                x=bin_centers,
                weights=poisson_weights,
                max_nfev=1000,
            )

            # --- 1. Linear-only model for AIC comparison ---
            model_linear_only = LinearModel()
            params_linear_only = model_linear_only.guess(counts, x=bin_centers)
            result_linear_only = model_linear_only.fit(
                counts,
                params_linear_only,
                x=bin_centers,
                weights=poisson_weights,
                max_nfev=1000,
            )
            # Positive ΔAIC means Gaussian+linear is better; > 10 is strong evidence
            delta_aic = result_linear_only.aic - result.aic

            # --- 4. Parameter reliability check ---
            param_issues = []
            for pname, par in result.params.items():
                if par.stderr is None:
                    param_issues.append(
                        f"  {pname}: stderr=None (fit unstable)"
                    )
                # a relative error means nothing for a position or a
                # slope that sits near zero by design
                elif (
                    pname not in ("center", "slope")
                    and abs(par.value) > 0
                    and par.stderr / abs(par.value) > 0.5
                ):
                    param_issues.append(
                        f"  {pname}: stderr/value = {par.stderr / abs(par.value):.2f} (uncertain)"
                    )
            print(f"\n=== {pix_left},{pix_right} ===")
            if param_issues:
                print("Parameter reliability issues:")
                for issue in param_issues:
                    print(issue)
            else:
                print("Parameter reliability: OK")
            print(
                f"Linear-only AIC: {result_linear_only.aic:.1f}  |  "
                f"Gaussian+linear AIC: {result.aic:.1f}  |  "
                f"ΔAIC: {delta_aic:.1f}  "
                f"({'peak justified' if delta_aic > 10 else 'weak evidence' if delta_aic > 0 else 'peak NOT justified'})"
            )

            # --- 2 & 3. Normalized residuals (pulls) and KS test ---
            norm_residuals = (counts - result.best_fit) / np.sqrt(
                np.maximum(counts, 1)
            )
            ks_stat, ks_p = stats.kstest(norm_residuals, "norm")
            print(f"KS test vs N(0,1): stat={ks_stat:.3f}, p={ks_p:.3f}")

            all_norm_residuals.append(norm_residuals)
            all_redchis.append(result.redchi)

            print(result.fit_report())

            # --- Smooth fit curve ---
            if interpolate_fit:
                fit_bins_plot = np.linspace(
                    np.min(bin_centers),
                    np.max(bin_centers),
                    len(bin_centers) * 100,
                )
                fit_counts_plot = utils.gaussian(
                    fit_bins_plot,
                    result.params["height"].value,
                    result.params["center"].value,
                    result.params["sigma"].value,
                    result.params["intercept"].value,
                )

            # --- Contrast & SNR ---
            if normalize:
                contrast = result.params["height"].value * 100
                contrast_stderr = _stderr(result.params["height"]) * 100
            else:
                contrast = (
                    result.params["height"].value
                    / result.params["intercept"].value
                    * 100
                )
                contrast_stderr = (
                    utils.error_propagation_division(
                        result.params["height"].value,
                        _stderr(result.params["height"]),
                        result.params["intercept"].value,
                        _stderr(result.params["intercept"]),
                    )
                    * 100
                )
            SNR = result.params["height"] / bckg_stderr
            SNR_err = utils.error_propagation_division(
                result.params["height"].value,
                _stderr(result.params["height"]),
                bckg_stderr,
                bckg_stderr_err,
            )

            try:
                fit_params_text = "\n".join(
                    [
                        "Fit parameters",
                        "                           ",
                        rf"$\sigma$: ({result.params['sigma'].value:.0f}"
                        f"±{_stderr(result.params['sigma']):.0f}) ps",
                        rf"$\mu$: ({result.params['center'].value:.0f}"
                        f"±{_stderr(result.params['center']):.0f}) ps",
                        f"C: ({contrast:.0f}" f"±{contrast_stderr:.0f}) %",
                        f"SNR: ({SNR:.0f}" rf"±{SNR_err:.0f}) $\sigma$",
                        rf"$\chi^2_r$: {result.redchi:.2f}",
                        rf"$\Delta$AIC: {delta_aic:.1f}",
                    ]
                )
            except TypeError:
                continue

            fc = mpl.rcParams.get("patch.facecolor", "white")
            if fc == mpl.rcParamsDefault["patch.facecolor"]:
                fc = "white"

            # --- Figure: 2x2, top-right deleted (used for text box) ---
            fig, ((ax1, _), (ax2, ax3)) = plt.subplots(
                2,
                2,
                gridspec_kw={"width_ratios": [3, 1], "height_ratios": [3, 1]},
            )
            fig.subplots_adjust(top=0.94, right=0.93)

            # ax1: data + Gaussian+linear + linear-only
            ax1.plot(bin_centers, counts, ".", label="Data")
            if not interpolate_fit:
                ax1.plot(
                    bin_centers, result.best_fit, label="Gaussian + linear"
                )
            else:
                ax1.plot(
                    fit_bins_plot, fit_counts_plot, label="Gaussian + linear"
                )
            ax1.plot(
                bin_centers,
                result_linear_only.best_fit,
                "--",
                color="gray",
                alpha=0.8,
                label="Linear only",
            )
            ax1.set_ylabel(
                "Norm. coincidences (-)" if normalize else "Coincidences (-)"
            )
            ax1.set_xticks([], [])
            ax1.legend()
            ax1.set_xlim(range_left, range_right)
            ax1.text(
                1.05,
                0.42,
                fit_params_text,
                transform=ax1.transAxes,
                fontsize="small",
                bbox=dict(
                    boxstyle="round,pad=0.5",
                    facecolor=fc,
                    edgecolor=mpl.rcParams.get("patch.edgecolor", "black"),
                ),
            )

            # ax2: pull plot (normalized residuals vs Δt)
            ax2.plot(bin_centers, norm_residuals, ".", color="steelblue")
            ax2.axhline(0, color="k", linewidth=0.8)
            ax2.axhline(
                1, color="gray", linestyle="--", linewidth=0.8, label="±1σ"
            )
            ax2.axhline(-1, color="gray", linestyle="--", linewidth=0.8)
            ax2.axhline(
                2, color="gray", linestyle=":", linewidth=0.8, label="±2σ"
            )
            ax2.axhline(-2, color="gray", linestyle=":", linewidth=0.8)
            ax2.legend(loc="upper right")
            ax2.set_ylabel(r"Pull ($\sigma$)")
            ax2.set_xlabel(r"$\Delta$t (ps)")
            ax2.set_xlim(range_left, range_right)
            ax2.set_xticks(np.linspace(range_left + 1e3, range_right - 1e3, 3))
            ax2.set_xticklabels(
                np.linspace(
                    range_left + 1e3, range_right - 1e3, 3, dtype=np.int32
                )
            )

            # ax3: pull histogram (horizontal) + N(0,1), y-axis shared with ax2
            y_range = np.linspace(-4, 4, 200)
            ax3.hist(
                norm_residuals,
                bins=15,
                density=True,
                orientation="horizontal",
                alpha=0.7,
                color="steelblue",
            )
            ax3.plot(
                stats.norm.pdf(y_range),
                y_range,
                "r-",
                label=f"N(0,1)\nKS p={ks_p:.2f}",
            )
            ax3.set_ylim(ax2.get_ylim())
            ax3.set_yticks([], [])
            ax3.legend(loc="best")

            fig.delaxes(_)
            plt.tight_layout()
            plt.subplots_adjust(hspace=0.05, wspace=0.05)

            # Save per-pair figure
            try:
                os.chdir(os.path.join(path, r"results/fits"))
            except FileNotFoundError:
                os.makedirs(os.path.join(path, r"results/fits"))
                os.chdir(os.path.join(path, r"results/fits"))

            plt.savefig(
                f"{file_name}_pixels_{pix_left},{pix_right}_fancy_fit_diagnostics.png"
            )

            if pickle_figure:
                with open(
                    f"{file_name}_pixels_{pix_left},{pix_right}_fancy_fit_diagnostics.pkl",
                    "wb",
                ) as f:
                    pickle.dump(fig, f)

            if return_fit_params:

                fit_params[f"{pix_left},{pix_right}"] = {
                    "params": result.params,
                    "redchi": result.redchi,
                    "chisqr": result.chisqr,
                    "nfree": result.nfree,
                    "norm_residuals": norm_residuals,
                    "delta_aic": delta_aic,
                    "ks_p": ks_p,
                }

    # --- Summary figure (only when more than one pair was processed) ---
    if len(all_redchis) > 1:
        pooled_residuals = np.concatenate(all_norm_residuals)
        ks_stat_pool, ks_p_pool = stats.kstest(pooled_residuals, "norm")

        fig_summary, (ax_s1, ax_s2) = plt.subplots(1, 2)

        ax_s1.hist(
            all_redchis,
            bins=max(5, len(all_redchis) // 3),
            edgecolor="k",
        )
        ax_s1.axvline(1.0, color="r", linestyle="--", label=r"$\chi^2_r = 1$")
        ax_s1.set_xlabel(r"$\chi^2_r$")
        ax_s1.set_ylabel("Number of pixel pairs")
        ax_s1.set_title(rf"$\chi^2_r$ distribution  ({len(all_redchis)} pairs)")
        ax_s1.legend()

        x_norm = np.linspace(-4, 4, 200)
        ax_s2.hist(
            pooled_residuals,
            bins=50,
            density=True,
            alpha=0.7,
            label="Pooled pulls",
        )
        ax_s2.plot(x_norm, stats.norm.pdf(x_norm), "r-", label="N(0,1)")
        ax_s2.set_xlabel(r"Pull ($\sigma$)")
        ax_s2.set_ylabel("Density")
        ax_s2.set_title(
            f"Pooled normalised residuals  —  KS p = {ks_p_pool:.3f}"
            f"  ({len(pooled_residuals)} bins total)"
        )
        ax_s2.legend()

        plt.tight_layout()

        try:
            os.chdir(os.path.join(path, r"results/fits"))
        except FileNotFoundError:
            os.makedirs(os.path.join(path, r"results/fits"))
            os.chdir(os.path.join(path, r"results/fits"))

        plt.savefig(f"{file_name}_fit_diagnostics_summary.png")
        # plt.close(fig_summary)

    os.chdir("../..")

    if return_fit_params:
        return fit_params


def unpickle_fit(fit_pickle_file: str) -> tuple:
    """Unpickle a saved figure and return plot data.

    Load a pickled figure, extract and return the histogram and fit
    data.

    .. warning::
        Loading a pickle runs whatever code it holds. Open only the
        '.pkl' files this package wrote for you, never one received
        from someone else.

    Parameters
    ----------
    fit_pickle_file : str
        The absolute path to the pickle file with the fit plot.

    Returns
    -------
    tuple
        A tuple containing:
        - fig (matplotlib.figure.Figure): The unpickled figure object.
        - plot_data (dict): A dictionary with keys "Histogram" and
        "Fit_{i}" (for i >= 1), where each value is a tuple of x and y
        data for the corresponding line plot.
        - params_df (pandas.DataFrame): A DataFrame containing fit
        parameters extracted from the legend. Columns represent each
        fit.

    Raises
    ------
    FileNotFoundError
        If the specified pickle file does not exist, a FileNotFoundError
        is raised and an error message is printed.
    """
    try:
        with open(fit_pickle_file, "rb") as f:
            fig = pickle.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Pickled plot '{fit_pickle_file}' was not found"
        ) from exc

    # Pack the data into a dictionary, first is the histogram, others
    # are the fits
    plot_data = {}

    # Extract the data; go over lines, stack them into dictionary
    ax = fig.axes[0]
    for i, line in enumerate(ax.lines):
        x, y = line.get_data()
        if i == 0:
            plot_data["Histogram"] = (x, y)
        else:
            plot_data[f"Fit_{i}"] = (x, y)

    # Pattern for the fit parameters: sigma, mu, C
    pattern = (
        r"σ=\(([\d.-]+)±([\d.-]+)\) ps\n"
        r"μ=\(([\d.-]+)±([\d.-]+)\) ps\n"
        r"C=\(([\d.-]+)±([\d.-]+)\) %"
    )

    # Prepare a dataframe for the fit parameters
    params_df = pd.DataFrame()

    params_df["Fit parameter"] = [
        "center (ps)",
        "center_error (ps)",
        "sigma (ps)",
        "sigma_error (ps)",
        "contrast (%)",
        "contrast_error (%)",
    ]

    # Go over the legend labels of the lines and collect the parameters;
    # the keys of 'plot_data' are only "Histogram" and "Fit_i"
    for line in ax.lines:
        # Search for the fit parameters in the legend label
        match = re.search(pattern, str(line.get_label()))

        if match:
            # Extract the fit parameters and their uncertainties
            sigma, sigma_err = float(match.group(1)), float(match.group(2))
            mu, mu_err = float(match.group(3)), float(match.group(4))
            C, C_err = float(match.group(5)), float(match.group(6))

            # Fill the dataframe
            params_df[f"Peak at {mu:.0f} ps"] = [
                mu,
                mu_err,
                sigma,
                sigma_err,
                C,
                C_err,
            ]

    return fig, plot_data, params_df
