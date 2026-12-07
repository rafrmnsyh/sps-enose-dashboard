import os, sys
import numpy as np
from scipy import signal as sp_signal
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from enose_sps import dsp


def test_convolve():
    x = np.array([1, 2, 3, 4])
    h = np.array([0.5, 1, 0.5])
    y_def = dsp.convolve(x, h, "full")
    y_ref = np.convolve(x, h, "full")
    np.testing.assert_allclose(y_def, y_ref, rtol=1e-5, atol=1e-8)


def test_lfilter():
    b, a = sp_signal.butter(3, 0.1)
    x = np.sin(np.linspace(0, 20, 200)) + 0.1 * np.random.randn(200)
    y_def = dsp.lfilter(b, a, x)
    y_ref = sp_signal.lfilter(b, a, x)
    np.testing.assert_allclose(y_def, y_ref, rtol=1e-4, atol=1e-6)


def test_savgol():
    x = np.random.randn(100)
    y_def = dsp.savgol_filter(x, 11, 3, 0)
    y_ref = sp_signal.savgol_filter(x, 11, 3, 0)
    np.testing.assert_allclose(y_def[5:-5], y_ref[5:-5], rtol=1e-4, atol=1e-6)
