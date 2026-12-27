import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from logomaker import Logo


@pytest.fixture
def logo():
    logo = Logo(pd.DataFrame({"A": [1, 2], "B": [2, 1]}, index=[3, 7]))
    try:
        yield logo
    finally:
        plt.close(logo.fig)


@pytest.mark.parametrize("position_type", [int, np.int32, np.int64])
def test_highlight_position(logo, position_type):
    logo.highlight_position(position_type(logo.ps[0]))
    patch = logo.ax.patches[-1]
    assert (patch.get_x(), patch.get_width()) == (2.5, 1)


@pytest.mark.parametrize("position_type", [int, np.int32, np.int64])
def test_highlight_position_range(logo, position_type):
    logo.highlight_position_range(position_type(3), position_type(7))
    patch = logo.ax.patches[-1]
    assert (patch.get_x(), patch.get_width()) == (2.5, 5)
