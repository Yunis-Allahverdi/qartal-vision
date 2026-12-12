"""Checks of the H_max formula with the L_eff = sqrt(length * width) target size."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from h_max import OBJECTS, h_max, l_eff  # noqa: E402


def test_l_eff_car_and_person():
    assert np.isclose(l_eff(*OBJECTS["car"]), 2.846, atol=0.005)     # sqrt(4.5 * 1.8)
    assert np.isclose(l_eff(*OBJECTS["person"]), 0.387, atol=0.005)  # sqrt(0.5 * 0.3)


def test_h_max_rgb_car():
    # RGB 4.5 mm / 1.55 um, car N90 = 53.72 px
    assert abs(h_max(l_eff(*OBJECTS["car"]), 4.5, 1.55, 53.72) - 153.8) < 1.0


def test_h_max_thermal():
    assert abs(h_max(l_eff(*OBJECTS["car"]), 13.0, 12.0, 18.34) - 168.1) < 1.0
    assert abs(h_max(l_eff(*OBJECTS["person"]), 13.0, 12.0, 10.91) - 38.5) < 0.5
