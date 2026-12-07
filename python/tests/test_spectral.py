import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from enose_sps import spectral


def test_dft_vs_numpy_fft():
    x = np.random.randn(32)
    np.testing.assert_allclose(spectral.dft(x), np.fft.fft(x), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(spectral.fft(x), np.fft.fft(x), rtol=1e-6, atol=1e-8)


def test_goertzel_matches_dft():
    x = np.sin(2 * np.pi * 5 * np.arange(64) / 64.0)
    X = spectral.dft(x)
    g5 = spectral.goertzel(x, 5)
    np.testing.assert_allclose(abs(g5), abs(X[5]), rtol=1e-5, atol=1e-6)
