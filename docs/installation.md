# Installation and dependencies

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