"""Modul Spektral enose_sps (Tahap 4): DFT, FFT radix-2, Goertzel, Jendela, Welch, STFT."""
from __future__ import annotations

import numpy as np


def window(name: str, N: int) -> np.ndarray:
    n = np.arange(N, dtype=float)
    if name == "rect":
        return np.ones(N, dtype=float)
    elif name == "hann":
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (N - 1))) if N > 1 else np.ones(N)
    elif name == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (N - 1)) if N > 1 else np.ones(N)
    elif name == "blackman":
        return 0.42 - 0.5 * np.cos(2.0 * np.pi * n / (N - 1)) + 0.08 * np.cos(4.0 * np.pi * n / (N - 1)) if N > 1 else np.ones(N)
    raise ValueError(f"jendela tidak dikenal: {name}")


def dft(x: np.ndarray) -> np.ndarray:
    """DFT langsung dari definisi perkalian matriks: X[k] = sum_n x[n] exp(-j 2 pi k n / N)."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    k = n.reshape((N, 1))
    M = np.exp(-2j * np.pi * k * n / N)
    return M @ x


def _fft_radix2(x: np.ndarray) -> np.ndarray:
    N = len(x)
    if N <= 1:
        return x
    if N % 2 != 0:
        return dft(x)
    even = _fft_radix2(x[0::2])
    odd = _fft_radix2(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])


def fft(x: np.ndarray, nfft: int | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=complex)
    if nfft is not None and nfft > len(x):
        x = np.pad(x, (0, nfft - len(x)))
    elif nfft is not None and nfft < len(x):
        x = x[:nfft]
    N = len(x)
    if N & (N - 1) == 0:
        return _fft_radix2(x)
    return np.fft.fft(x)


def goertzel(x: np.ndarray, k: int) -> complex:
    """Algoritma Goertzel untuk satu bin frekuensi k."""
    N = len(x)
    w = 2.0 * np.pi * k / N
    cw = np.cos(w)
    sw = np.sin(w)
    coeff = 2.0 * cw
    s1 = s2 = 0.0
    for xn in x:
        s0 = xn + coeff * s1 - s2
        s2 = s1
        s1 = s0
    return complex(s1 - s2 * cw, s2 * sw)


def periodogram(x: np.ndarray, fs: float = 1.0, win_name: str = "hann", nfft: int | None = None):
    N = len(x)
    w = window(win_name, N)
    xw = x * w
    if nfft is None:
        nfft = max(N, 1 << (N - 1).bit_length())
    X = fft(xw, nfft)
    U = np.sum(w ** 2)
    Pxx = (np.abs(X) ** 2) / (fs * U)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    Pxx = Pxx[:len(freqs)]
    if nfft % 2 == 0:
        Pxx[1:-1] *= 2.0
    else:
        Pxx[1:] *= 2.0
    return freqs, Pxx


def welch(x: np.ndarray, fs: float = 1.0, nperseg: int = 256, noverlap: int | None = None, win_name: str = "hann"):
    N = len(x)
    nperseg = min(nperseg, N)
    if noverlap is None:
        noverlap = nperseg // 2
    step = max(1, nperseg - noverlap)
    nfft = max(nperseg, 1 << (nperseg - 1).bit_length())
    w = window(win_name, nperseg)
    U = np.sum(w ** 2)
    acc = np.zeros(nfft // 2 + 1, dtype=float)
    cnt = 0
    for start in range(0, N - nperseg + 1, step):
        seg = x[start:start + nperseg] * w
        X = fft(seg, nfft)[:nfft // 2 + 1]
        acc += (np.abs(X) ** 2) / (fs * U)
        cnt += 1
    if cnt == 0:
        return periodogram(x, fs, win_name, nfft)
    acc /= cnt
    if nfft % 2 == 0:
        acc[1:-1] *= 2.0
    else:
        acc[1:] *= 2.0
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, acc


def stft(x: np.ndarray, fs: float = 1.0, nperseg: int = 64, noverlap: int | None = None, win_name: str = "hann"):
    N = len(x)
    nperseg = min(nperseg, N)
    if noverlap is None:
        noverlap = nperseg // 2
    step = max(1, nperseg - noverlap)
    w = window(win_name, nperseg)
    nfft = max(nperseg, 1 << (nperseg - 1).bit_length())
    cols, times = [], []
    for start in range(0, N - nperseg + 1, step):
        seg = x[start:start + nperseg] * w
        X = fft(seg, nfft)[:nfft // 2 + 1]
        cols.append(np.abs(X))
        times.append((start + nperseg / 2) / fs)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, np.array(times), np.array(cols).T
