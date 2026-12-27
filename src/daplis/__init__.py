"""DAPLIS: Data Analysis Package for LInoSpad.

On import, daplis applies its matplotlib house style through komorebi_mpl, so
plots look consistent out of the box.

Overriding it (your choice always wins):

    import daplis  # noqa: F401  (applies the default style on import)
    import komorebi_mpl

    komorebi_mpl.use("night_wave")   # or any registered style, or "default"

Because the plotting functions never touch rcParams themselves, whatever style
is active when they draw is what you get — set it once, after the imports.

To change the daplis default look, either edit ``_DEFAULT_STYLE`` below or edit
``komorebi_mpl/styles/daplis.mplstyle``.
"""

# The version is read from CHANGELOG.md - its newest numbered heading - by
# _version.py, and never edited by hand, here or anywhere else.
from ._version import __version__  # noqa: F401

# Name of the registered komorebi_mpl style applied on import. Rewrite freely.
_DEFAULT_STYLE = "daplis"

#: Path to the bundled style sheet, kept for backwards compatibility with
#: ``plt.style.use(daplis.style_path)``. ``None`` if komorebi_mpl is missing.
style_path = None

try:
    import komorebi_mpl as _komorebi_mpl

    style_path = _komorebi_mpl.style_path(_DEFAULT_STYLE)
    _komorebi_mpl.apply_default(_DEFAULT_STYLE)
except Exception:
    # Styling is optional and must never block importing the analysis code
    # (e.g. komorebi_mpl not installed, or the style name not yet registered).
    pass
