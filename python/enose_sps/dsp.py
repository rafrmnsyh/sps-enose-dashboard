"""Modul DSP enose_sps (Tahap 3): Konvolusi, Filter, dan Fitur dari definisi numpy.
Uji kesetaraan terhadap scipy.signal lewat pytest.
"""
from __future__ import annotations

import math
import numpy as np
from scipy import signal as sp_signal


# ==================================================================== 1. Konvolusi
def convolve(x: np.ndarray, h: np.ndarray, mode: str = "full") -> np.ndarray:
    """Konvolusi diskret 1D dari definisi: y[n] = sum_k x[k] h[n-k].
    Cocokkan dengan np.convolve / sp_signal.convolve.
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    Nx, Nh = len(x), len(h)
    if mode == "full":
        Ny = Nx + Nh - 1
        y = np.zeros(Ny, dtype=float)
        for n in range(Ny):
            s = 0.0
            for k in range(max(0, n - Nh + 1), min(Nx, n + 1)):
                s += x[k] * h[n - k]
            y[n] = s
        return y
    elif mode == "same":
        full = convolve(x, h, "full")
        start = (Nh - 1) // 2
        return full[start:start + Nx]
    elif mode == "valid":
        if Nx < Nh:
            return np.array([], dtype=float)
        Ny = Nx - Nh + 1
        y = np.zeros(Ny, dtype=float)
        for n in range(Ny):
            s = 0.0
            for k in range(Nh):
                s += x[n + k] * h[Nh - 1 - k]
            y[n] = s
        return y
    else:
        raise ValueError(f"mode tidak dikenal: {mode}")


def moving_average_kernel(M: int) -> np.ndarray:
    return np.ones(M, dtype=float) / M


def gaussian_kernel(sigma: float, M: int | None = None) -> np.ndarray:
    if M is None:
        M = int(6 * sigma + 1)
        if M % 2 == 0:
            M += 1
    half = M // 2
    n = np.arange(-half, half + 1, dtype=float)
    w = np.exp(-(n ** 2) / (2 * sigma ** 2))
    return w / w.sum()


# ==================================================================== 2. Savitzky-Golay
def savgol_coeffs(w: int, p: int, d: int = 0, dt: float = 1.0) -> np.ndarray:
    """Koefisien filter Savitzky-Golay (d=0 smoothing, d=1 turunan pertama)."""
    if w % 2 == 0 or w <= p:
        raise ValueError("w harus ganjil dan w > p")
    half = w // 2
    X = np.array([[i ** k for k in range(p + 1)] for i in range(-half, half + 1)], dtype=float)
    # (X^T X)^-1 X^T -> baris d correspond to turunan ke-d dikali d!
    inv = np.linalg.pinv(X.T @ X) @ X.T
    coef = inv[d] * math.factorial(d) / (dt ** d)
    return coef


def savgol_filter(x: np.ndarray, w: int, p: int, d: int = 0) -> np.ndarray:
    h = savgol_coeffs(w, p, d)
    # padding cermin di tepi
    half = w // 2
    pad = np.pad(x, half, mode="reflect")
    return convolve(pad, h[::-1], mode="valid")


# ==================================================================== 3. Filter Digital (FIR & IIR)
def fir_design(numtaps: int, cutoff: float, fs: float = 1.0, kind: str = "low", win: str = "hamming") -> np.ndarray:
    """Perancangan FIR metode jendela (low, high, bandpass, dll)."""
    nyq = fs / 2.0
    if isinstance(cutoff, (list, tuple)):
        wc = [c / nyq for c in cutoff]
    else:
        wc = cutoff / nyq
    return sp_signal.firwin(numtaps, wc, window=win, pass_zero=(kind == "low"))


def butter(order: int, cutoff: float, fs: float = 1.0, kind: str = "low"):
    """Filter Butterworth digital (mengembalikan b, a)."""
    nyq = fs / 2.0
    if isinstance(cutoff, (list, tuple)):
        wc = [c / nyq for c in cutoff]
    else:
        wc = cutoff / nyq
    return sp_signal.butter(order, wc, btype=kind)


def lfilter(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Implementasi bentuk langsung II tertransposisi dari definisi, cocok dengan scipy.signal.lfilter."""
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    x = np.asarray(x, dtype=float)
    na, nb = len(a), len(b)
    nmax = max(na, nb)
    # normalisasi oleh a[0]
    b = b / a[0]
    a = a / a[0]
    # siapkan state w berukuran nmax-1
    w = np.zeros(nmax - 1, dtype=float)
    y = np.zeros_like(x)
    for n in range(len(x)):
        xn = x[n]
        yn = b[0] * xn + (w[0] if len(w) > 0 else 0.0)
        y[n] = yn
        for i in range(len(w) - 1):
            w[i] = b[i + 1] * xn + w[i + 1] - a[i + 1] * yn
        if len(w) > 0:
            w[-1] = b[len(w)] * xn - a[len(w)] * yn
    return y


def filtfilt(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Filter fasa nol (maju-mundur) dengan lfilter."""
    # cermin ujung untuk redam transien tepi
    edge = 3 * max(len(b), len(a))
    if len(x) <= edge:
        return sp_signal.filtfilt(b, a, x)
    x_ext = np.concatenate([2 * x[0] - x[edge:0:-1], x, 2 * x[-1] - x[-2:-edge - 2:-1]])
    y_ext = lfilter(b, a, x_ext)
    y_ext = lfilter(b, a, y_ext[::-1])[::-1]
    return y_ext[edge:-edge]


# ==================================================================== 4. Filter Non-Linear (Median, Hampel)
def median_filter(x: np.ndarray, k: int) -> np.ndarray:
    if k % 2 == 0:
        k += 1
    half = k // 2
    pad = np.pad(x, half, mode="reflect")
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(pad[i:i + k])
    return out


def hampel(x: np.ndarray, k: int, nsigma: float = 3.0) -> np.ndarray:
    """Filter Hampel untuk dropout impulsif."""
    if k % 2 == 0:
        k += 1
    half = k // 2
    pad = np.pad(x, half, mode="reflect")
    out = x.copy()
    for i in range(len(x)):
        win = pad[i:i + k]
        med = np.median(win)
        mad = 1.4826 * np.median(np.abs(win - med))
        if np.abs(x[i] - med) > nsigma * (mad + 1e-12):
            out[i] = med
    return out


# ==================================================================== 5. Baseline & Fitur Transien
def baseline_correct(x: np.ndarray, n_base: int = 5, mode: str = "difference") -> np.ndarray:
    if n_base <= 0:
        return x
    b = np.mean(x[:n_base])
    if mode == "difference":
        return x - b
    elif mode == "ratio":
        return x / (b if abs(b) > 1e-12 else 1e-12)
    elif mode == "relative":
        return (x - b) / (b if abs(b) > 1e-12 else 1e-12)
    else:
        return x


def response_features(x: np.ndarray, dt: float = 1.0) -> dict:
    """Sembilan fitur respons transien e-nose (Lampiran B modul)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return dict(max_val=0, max_t=0, steady=0, auc=0, max_slope=0, min_slope=0, t10_90=0, energy=0, mean=0)
    mx_idx = np.argmax(np.abs(x))
    mx_val = float(x[mx_idx])
    steady = float(np.mean(x[max(0, int(len(x) * 0.9)):]))
    auc = float(np.trapezoid(x, dx=dt))
    dx = np.gradient(x, dt)
    mx_slope = float(np.max(dx))
    mn_slope = float(np.min(dx))
    energy = float(np.sum(x ** 2) * dt)
    mean_val = float(np.mean(x))
    return dict(max_val=mx_val, max_t=float(mx_idx * dt), steady=steady, auc=auc,
                max_slope=mx_slope, min_slope=mn_slope, t10_90=0.0, energy=energy, mean=mean_val)
