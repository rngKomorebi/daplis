"""LS2 data analysis spread over several CPU cores.

Import the class MpWizard to calculate timestamp differences with the
data files shared out between processes. Each process unpacks its files
and saves their differences into numbered '.feather' files, which are
combined at the end into the same '.feather' file
'delta_t.calculate_and_save_timestamp_differences' writes, with the same
contents: the fit and plot functions find it the same way.

On Windows, and on macOS, new processes start by importing the script
that created them. Run MpWizard from a Jupyter notebook, an interactive
window, or a script whose top level is under
``if __name__ == "__main__":``; otherwise every process starts the
analysis again.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pyarrow import feather as ft

from daplis.functions import calc_diff as cd
from daplis.functions import delta_t as dt
from daplis.functions import unpack as f_up
from daplis.functions import utils

#: Settings of a worker process, set once when the process starts
_WORKER = {}


def _start_worker(settings: dict) -> None:
    """Keep the run's settings in the worker process."""
    _WORKER.clear()
    _WORKER.update(settings)


def _differences_of_file(task) -> int:
    """Calculate and save the differences of one data file.

    Runs in a worker process. The differences go into the numbered
    '.feather' file of the data file's position in the run.

    Parameters
    ----------
    task : tuple
        Position of the file in the run, and the file.

    Returns
    -------
    int
        Number of differences saved.
    """
    file_index, file = task
    s = _WORKER
    if s["absolute_timestamps"]:
        data_pixels, data_timestamps, _ = (
            f_up.unpack_binary_data_with_absolute_timestamps(
                file,
                s["daughterboard_number"],
                s["motherboard_number"],
                s["firmware_version"],
                s["timestamps"],
            )
        )
    else:
        data_pixels, data_timestamps = f_up.unpack_binary_data(
            file,
            s["daughterboard_number"],
            s["motherboard_number"],
            s["firmware_version"],
            s["timestamps"],
        )
    selected = dt._select_pixel_timestamps(
        data_pixels,
        data_timestamps,
        s["pixels_to_collect"],
        s["pixel_coordinates"],
        s["timestamps"],
        s["cycle_length"] + 2 * s["delta_window"],
        s["calibration"],
    )
    deltas = cd.calculate_differences(
        selected, s["pixels"], s["delta_window"]
    )
    ft.write_feather(
        dt._wide_feather_table(deltas),
        os.path.join(
            s["delta_ts_path"], f"{s['out_file_name']}_{file_index}.feather"
        ),
    )
    return int(sum(len(values) for values in deltas.values()))


class MpWizard:
    """Calculate timestamp differences on several CPU cores.

    Holds the acquisition and calibration parameters once and shares
    the data files out between the processes.

    Parameters
    ----------
    path : str
        Folder with the '.dat' data files.
    pixels : list
        Pixel numbers, or two lists of them for peak vs. peak, as in
        'delta_t.calculate_and_save_timestamp_differences'.
    daughterboard_number : str
        LinoSPAD2 daughterboard number.
    motherboard_number : str
        LinoSPAD2 motherboard (FPGA) number, including the '#'.
    firmware_version : str
        LinoSPAD2 firmware version, '2212s' or '2212b'.
    timestamps : int, optional
        Timestamps per TDC per acquisition cycle. The default is 512.
    delta_window : float, optional
        Half-width (ps) of the window differences are kept in. The
        default is 50e3.
    include_offset : bool, optional
        Apply the offset calibration. The default is False.
    apply_calibration : bool, optional
        Apply the TDC calibration. The default is True.
    apply_mask : bool, optional
        Leave out the board's hot pixels. The default is True.
    absolute_timestamps : bool, optional
        The data files carry absolute timestamps. The default is False.
    number_of_cores : int, optional
        Number of processes. The default is 1.
    correct_pix_address : bool, optional
        Correct the pixel addresses of a board on side '23'. The default
        is False.
    cycle_length : float, optional
        Length of one acquisition cycle (ps). The default is None, in
        which case it is taken from the first file with photons, as the
        single-core function does.
    """

    def __init__(
        self,
        path: str = "",
        pixels: list | None = None,
        daughterboard_number: str = "",
        motherboard_number: str = "",
        firmware_version: str = "",
        timestamps: int = 512,
        delta_window: float = 50e3,
        include_offset: bool = False,
        apply_calibration: bool = True,
        apply_mask: bool = True,
        absolute_timestamps: bool = False,
        number_of_cores: int = 1,
        correct_pix_address: bool = False,
        cycle_length: float | None = None,
    ):
        if not pixels:
            raise ValueError("'pixels' should name at least two pixels")
        for name, value in (
            ("daughterboard_number", daughterboard_number),
            ("motherboard_number", motherboard_number),
            ("firmware_version", firmware_version),
        ):
            if not isinstance(value, str):
                raise TypeError(f"'{name}' should be a string")
        if int(number_of_cores) < 1:
            raise ValueError("'number_of_cores' should be 1 or more")

        self.path = os.path.abspath(path)
        self.daughterboard_number = daughterboard_number
        self.motherboard_number = motherboard_number
        self.firmware_version = firmware_version
        self.timestamps = int(timestamps)
        self.delta_window = float(delta_window)
        self.include_offset = include_offset
        self.apply_calibration = apply_calibration
        self.apply_mask = apply_mask
        self.absolute_timestamps = absolute_timestamps
        self.number_of_cores = int(number_of_cores)
        self.cycle_length = cycle_length
        self.pix_coor = dt._pixel_coordinates(firmware_version)

        # The same pixel handling as the single-core function, so that
        # the two give the same columns
        pixels = utils.pixel_list_transform(pixels)
        if correct_pix_address:
            pixels = utils.correct_pixels_address(pixels)
        if apply_mask:
            mask = set(
                utils.apply_mask(
                    daughterboard_number, motherboard_number
                ).tolist()
            )
            pixels = [[p for p in group if p not in mask] for group in pixels]
        self.pixels = pixels

        self.calibration = None
        if apply_calibration:
            self.calibration = dt._single_board_calibration(
                daughterboard_number,
                motherboard_number,
                firmware_version,
                include_offset,
            )

    def _estimate_cycle_length(self, files) -> float:
        """Cycle length (ps) from the first file that holds a photon."""
        for file in files:
            if self.absolute_timestamps:
                _, data_timestamps, _ = (
                    f_up.unpack_binary_data_with_absolute_timestamps(
                        file,
                        self.daughterboard_number,
                        self.motherboard_number,
                        self.firmware_version,
                        self.timestamps,
                    )
                )
            else:
                _, data_timestamps = f_up.unpack_binary_data(
                    file,
                    self.daughterboard_number,
                    self.motherboard_number,
                    self.firmware_version,
                    self.timestamps,
                )
            valid = data_timestamps[data_timestamps >= 0]
            if valid.size:
                return int(np.max(valid) * 2500 / 140)
        raise ValueError("No data file holds a single photon.")

    def calculate_and_save_timestamp_differences_mp(
        self, rewrite: bool = False
    ) -> str:
        """Calculate timestamp differences using the requested CPU cores.

        Parameters
        ----------
        rewrite : bool, optional
            Replace an existing result. The default is False.

        Returns
        -------
        str
            The combined '.feather' file.

        Raises
        ------
        FileNotFoundError
            If the folder holds no '.dat' files.
        FileExistsError
            If the result exists and 'rewrite' is False.
        """
        files = utils.data_files(self.path)
        if not files:
            raise FileNotFoundError(f"No '.dat' files found in {self.path}")
        out_file_name = utils.output_name(self.path)
        delta_ts_path = os.path.join(self.path, "delta_ts_data")
        feather_file = os.path.join(delta_ts_path, f"{out_file_name}.feather")
        if os.path.isfile(feather_file) and not rewrite:
            raise FileExistsError(
                f"{feather_file} already exists and 'rewrite' is False."
            )
        os.makedirs(delta_ts_path, exist_ok=True)
        dt._remove_numbered_feather_files(delta_ts_path, out_file_name)

        cycle_length = self.cycle_length
        if cycle_length is None:
            cycle_length = self._estimate_cycle_length(files)

        settings = {
            "daughterboard_number": self.daughterboard_number,
            "motherboard_number": self.motherboard_number,
            "firmware_version": self.firmware_version,
            "timestamps": self.timestamps,
            "absolute_timestamps": self.absolute_timestamps,
            "pixels": self.pixels,
            "pixels_to_collect": sorted(
                {p for group in self.pixels for p in group}
            ),
            "pixel_coordinates": self.pix_coor,
            "calibration": self.calibration,
            "cycle_length": float(cycle_length),
            "delta_window": self.delta_window,
            "delta_ts_path": delta_ts_path,
            "out_file_name": out_file_name,
        }

        print(
            f"Starting analysis of {len(files)} files on "
            f"{self.number_of_cores} core(s)"
        )
        start_time = time.time()
        with ProcessPoolExecutor(
            max_workers=self.number_of_cores,
            initializer=_start_worker,
            initargs=(settings,),
        ) as pool:
            # A failure in any file stops the run and is raised here
            saved = sum(pool.map(_differences_of_file, enumerate(files)))

        print(
            f"Parallel processing of {len(files)} files finished in "
            f"{time.time() - start_time:.1f} s; {saved} differences"
        )

        dt._combine_intermediate_feather_files(
            self.path, out_file_name=out_file_name
        )
        print(
            "The timestamp differences are saved as "
            f"{out_file_name}.feather in {delta_ts_path}"
        )
        return feather_file
