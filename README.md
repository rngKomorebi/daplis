## Data Analysis Package for LInoSpad (DAPLIS)

Package for unpacking and analyzing the binary data from the timestamping mode of the LinoSPAD2 detector.

![Tests](https://github.com/rngKomorebi/daplis/actions/workflows/tests.yml/badge.svg)
![Documentation](https://github.com/rngKomorebi/daplis/actions/workflows/documentation.yml/badge.svg)
![PyPI - Version](https://img.shields.io/pypi/v/daplis)
![PyPI - License](https://img.shields.io/pypi/l/daplis)

## Introduction

This package was written for data analysis for LinoSPAD2, mainly for
analysis of the timestamp output. The key functions are ones for
unpacking the binary output of the detector that utilizes the numpy
Python library for quick unpacking of .dat files to matrices,
dictionaries, or data frames.

This library greatly streamlines working with raw timestamps from 
the LinoSPAD2 camera. With this package, one can analyze dark current 
rate, cross-talk probability, plot sensor population, and analyze the
raw data to look for photon coincidences.

## Structure of the package

The "functions" folder holds all functions from unpacking to plotting
numerous types of graphs (pixel population, histograms of timestamp
differences, etc.)

The "params" folder holds masks (used to mask some of the noisiest
pixels) and calibration data (compensating for TDC nonlinearities and
offset) for LinoSPAD2 daughterboards.

The "archive" folder is a collection of scripts for debugging, tests,
older versions of functions, etc.

The "examples" folder contains a few jupyter notebooks with examples
on how to use the main functions, showcasing how to work with the
most important function parameters.

Full documentation, including examples and full documentation of
modules and functions, can be found [here](https://rngkomorebi.github.io/daplis/).

Some functions (mainly the plotting ones) save plots as pictures in the
.png format, creating a folder for the output in the same folder that
holds the data. Others (such as delta_t.py for collecting timestamp differences
in the given time window) save .feather files with the processed data for
easier and faster plotting.

Additionally, a standalone repo with an application for online plotting
of the sensor population can be found [here](https://github.com/rngKomorebi/LinoSPAD2-app).

## Installation and usage

A fresh, separate virtual environment is highly recommended before installing the package.
This can be done using pip, see, e.g., [this](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/).
This can help to avoid any dependency conflicts and ensure smooth operation of the
package.

First, check if the virtualenv package is installed. To do this, one can run:
```
pip show virtualenv
```
If the package was not found, it can be installed using:
```
pip install virtualenv
```
To create a new environment, run the following:
```
virtualenv PATH/TO/NEW/ENVIRONMENT
```
To activate the environment (on Windows):
```
PATH/TO/NEW/ENVIRONMENT/Scripts/activate
```
and on Linux:
```
source PATH/TO/NEW/ENVIRONMENT/bin/activate
```

Then, package itself can be installed using pip inside the environment:
```
pip install daplis
```

Alternatively, to work with the source, download or clone the whole repo
and, inside the activated environment, run:
```
cd PATH/TO/GITHUB/CODES/daplis
pip install -e .
```
This installs the package together with everything it needs, as listed
in 'pyproject.toml'. '-e' stands for editable: any changes introduced to
the package will instantly become a part of the package and can be used
without the need of reinstalling the whole thing. To run the tests and
the linter as well, install the development extras with
`pip install -e ".[dev]"`. After that, one can import any function
from the daplis package:
```
from daplis.functions import sensor_plot, delta_t, fits
```

For conda users, create and activate an environment with Python, then
install the package into it with pip:
```
conda create --name NEW_ENVIRONMENT_NAME python=3.11 -c conda-forge
conda activate NEW_ENVIRONMENT_NAME
pip install -e .
```

For a fast introduction on how to use the package, please see the
jupyter notebooks with examples on the main functions at "daplis/examples/".

## Versioning and releases

`CHANGELOG.md` is the only place a version is written. Its newest numbered
heading is the version: `src/daplis/_version.py` reads it, and
`daplis.__version__`, `pyproject.toml` and the release workflow all take it
from there. There is no version to bump in any other file and no tag to
create.

Notes are written under `## [Unreleased]`. While that section holds notes,
`daplis.__version__` reads `X.Y.Z+unreleased` and nothing is released. To
release:

1. Read the notes over.
2. In `CHANGELOG.md`, rename the heading by hand:

   ```markdown
   ## [2.1.0] - 2026-01-31
   ```

3. Merge that into `main`.

`python src/daplis/_version.py` prints the version the tree states, and
`python tools/changelog.py 2.1.0` prints exactly what the release notes
will say.

On that push `publish.yml` finds a version with no tag `v2.1.0`, runs the
whole Tests workflow, builds, checks the built version is the changelog's,
uploads to PyPI, and only then creates the tag and the GitHub Release with
that section as its notes. A push to `main` whose version already has a tag
releases nothing. For the next change, add a new `## [Unreleased]` heading
above the released one.

Every merge to `main` with a new heading is therefore a release; for a pause
before the upload, add required reviewers to the `pypi` environment on
GitHub. `tests/test_version.py` fails on a duplicate heading, or a newest
heading that has no date or is not on top. PyPI versions cannot be reused, so
a release that uploads is final. If the upload succeeded but the tag job
failed, re-run the failed job.

## How to contribute

This repo consists of two branches: 'main' serves as the release version
of the package, tested, proven to be functional, and ready to use, while
the 'develop' branch serves as the main hub for testing new stuff. To
contribute, the best way would be to fork the repository and use the 'develop'
branch for new introductions, submitting the results via pull requests. 
Everyone willing to contribute is kindly asked to follow the 
[PEP 8](https://peps.python.org/pep-0008/) and 
[PEP 257](https://peps.python.org/pep-0257/) conventions.

## License and contact info

This package is available under the MIT license. See LICENSE for more
information. If you'd like to contact me, the author, feel free to
write at sergei.kulkov23@gmail.com.
