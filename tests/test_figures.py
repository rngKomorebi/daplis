"""Pickled figures come back as saved, editable, and restyled in place."""

import io
import pickle
import sys
import types

import pytest
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.layout_engine import LayoutEngine

from daplis.functions import sensor_plot, utils


def _population_figure():
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111)
    ax.plot(range(256), [i % 50 for i in range(256)], label="Peak at 49")
    ax.set_xlabel("Pixel number (-)")
    ax.set_ylabel("Photon rate (kHz)")
    ax.set_title("Sensor population")
    ax.legend(fontsize=20)
    return fig


@pytest.fixture
def pickled(tmp_path):
    fig = _population_figure()
    path = tmp_path / "x_rates.pickle"
    path.write_bytes(pickle.dumps(fig))
    plt.close(fig)
    return path


def test_figure_comes_back_as_saved(pickled):
    fig = utils.load_figure(pickled)
    ax = fig.axes[0]
    assert tuple(fig.get_size_inches()) == (8, 5)
    assert ax.get_xlabel() == "Pixel number (-)"
    assert [t.get_fontsize() for t in ax.get_legend().get_texts()] == [20]
    assert fig.number in plt.get_fignums()  # shows with plt.show()
    plt.close(fig)


def test_restyle_changes_only_what_is_asked(pickled):
    fig = utils.load_figure(pickled)
    ax = fig.axes[0]
    label_size = ax.xaxis.label.get_fontsize()
    utils.restyle_figure(
        fig, legend_fontsize=7, tick_fontsize=9, title_fontsize=11,
        linewidth=3, figsize=(4, 3),
    )
    assert [t.get_fontsize() for t in ax.get_legend().get_texts()] == [7]
    assert ax.xaxis.get_ticklabels()[0].get_fontsize() == 9
    assert ax.title.get_fontsize() == 11
    assert ax.lines[0].get_linewidth() == 3
    assert ax.xaxis.label.get_fontsize() == label_size  # untouched
    assert tuple(fig.get_size_inches()) == (4, 3)
    fig.savefig(io.BytesIO(), format="png")
    plt.close(fig)


def test_sensor_unpickle_returns_the_editable_figure(pickled):
    fig, data, labels = sensor_plot.unpickle_plot(str(pickled))
    assert list(data) == ["Plot"]
    assert labels == "Peak at 49"
    utils.restyle_figure(fig, legend_fontsize=5)
    fig.savefig(io.BytesIO(), format="png")
    plt.close(fig)


def test_figure_built_without_pyplot_gets_a_window(tmp_path):
    # As fits.py builds its figures with show=False
    fig = Figure()
    FigureCanvasAgg(fig)
    fig.add_subplot(111).plot([0, 1], [1, 0])
    path = tmp_path / "fit.pkl"
    path.write_bytes(pickle.dumps(fig))

    loaded = utils.load_figure(path)
    assert loaded.canvas.manager is not None
    assert loaded.number in plt.get_fignums()
    plt.close(loaded)


def test_style_package_missing_at_load(tmp_path, monkeypatch):
    # daplis figures carry a komorebi_mpl layout engine; a reader without
    # it must still get the figure
    mod = types.ModuleType("absent_style_pkg")

    class StyleLayout(LayoutEngine):
        _adjust_compatible = True
        _colorbar_gridspec = False

        def execute(self, fig):
            pass

    StyleLayout.__module__ = mod.__name__
    StyleLayout.__qualname__ = "StyleLayout"
    mod.StyleLayout = StyleLayout
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    fig = _population_figure()
    fig.set_layout_engine(StyleLayout())
    path = tmp_path / "styled.pickle"
    path.write_bytes(pickle.dumps(fig))
    plt.close(fig)
    monkeypatch.delitem(sys.modules, mod.__name__)

    loaded = utils.load_figure(path)
    assert loaded.get_layout_engine() is None
    assert loaded.axes[0].get_legend() is not None
    loaded.savefig(io.BytesIO(), format="png")
    plt.close(loaded)


def test_missing_file_names_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.pkl"):
        utils.load_figure(tmp_path / "nope.pkl")


def _legend_fits(fig, ax):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = ax.get_legend().get_window_extent(renderer)
    w, h = fig.get_size_inches() * fig.dpi
    on_canvas = box.x0 >= 0 and box.y0 >= 0 and box.x1 <= w and box.y1 <= h
    return on_canvas, box.overlaps(ax.get_window_extent(renderer))


@pytest.mark.parametrize("layout", [None, "constrained"])
@pytest.mark.parametrize("side", ["right", "bottom"])
def test_legend_outside_keeps_the_frame(pickled, side, layout):
    fig = utils.load_figure(pickled)
    ax = fig.axes[0]
    if layout:
        fig.set_layout_engine(layout)
    fig.canvas.draw()
    w, h = fig.get_size_inches()
    frame = (ax.get_position().width * w, ax.get_position().height * h)

    utils.legend_outside(fig, side=side)
    on_canvas, overlaps = _legend_fits(fig, ax)
    w, h = fig.get_size_inches()
    assert on_canvas and not overlaps
    assert ax.get_position().width * w == pytest.approx(frame[0], abs=0.02)
    assert ax.get_position().height * h == pytest.approx(frame[1], abs=0.02)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Peak at 49"]
    plt.close(fig)


def test_legend_outside_without_growing(pickled):
    fig = utils.load_figure(pickled)
    ax = fig.axes[0]
    utils.legend_outside(fig, side="right", keep_frame=False)
    assert tuple(fig.get_size_inches()) == (8, 5)
    assert _legend_fits(fig, ax) == (True, False)
    plt.close(fig)
