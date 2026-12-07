"""
engine.py – Antarmuka Python untuk dashboard Rust.
Dipanggil via: python engine.py <params_json_file>
Menulis: results/<dataset>_signal.csv, results/<dataset>_spectrum.csv, results/<dataset>_metrics.json
"""
from __future__ import annotations

import json, os, sys, traceback
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "python"))

from enose_sps import loaders, dsp, spectral, validation

RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def _load(dataset: str, limit: int = 5) -> list:
    """Muat dataset, kembalikan rekaman valid (maks limit rekaman pertama)."""
    recs = loaders.load(dataset)
    return [r for r in recs if r.valid][:limit]


def _apply_preprocess(x: np.ndarray, fs: float | None, p: dict) -> np.ndarray:
    """Terapkan preprocessing berurutan sesuai params."""
    fs = fs or 1.0
    # 1. Baseline
    x = dsp.baseline_correct(x, n_base=int(p.get("n_base", 5)), mode=p.get("baseline", "difference"))
    # 2. Filter
    ftype = p.get("filter_type", "none")
    if ftype == "moving_average":
        M = max(1, int(p.get("filter_M", 5)))
        h = dsp.moving_average_kernel(M)
        x = dsp.convolve(x, h, mode="same")
    elif ftype == "gaussian":
        sigma = float(p.get("filter_sigma", 2.0))
        h = dsp.gaussian_kernel(sigma)
        x = dsp.convolve(x, h, mode="same")
    elif ftype == "savgol":
        w = max(3, int(p.get("savgol_w", 11)))
        poly = max(1, int(p.get("savgol_p", 3)))
        x = dsp.savgol_filter(x, w, poly, 0)
    elif ftype == "hampel":
        k = max(3, int(p.get("hampel_k", 7)))
        x = dsp.hampel(x, k)
    elif ftype == "butter_lp":
        order = int(p.get("butter_order", 3))
        fc = float(p.get("butter_fc", fs * 0.1))
        b, a = dsp.butter(order, fc, fs=fs, kind="low")
        x = dsp.filtfilt(b, a, x)
    elif ftype == "fir_lp":
        numtaps = int(p.get("fir_taps", 31))
        fc = float(p.get("fir_fc", fs * 0.1))
        b = dsp.fir_design(numtaps, fc, fs=fs, kind="low")
        x = dsp.filtfilt(b, [1.0], x)
    return x


def run(params: dict) -> None:
    dataset = params.get("dataset", "nh3h2")
    channel_idx = int(params.get("channel_idx", 0))
    rec_idx = int(params.get("rec_idx", 0))
    limit = int(params.get("rec_limit", 5))
    fs_override = params.get("fs_override", None)
    spec_method = params.get("spec_method", "welch")  # welch | periodogram | stft
    win_name = params.get("window", "hann")
    nperseg = int(params.get("nperseg", 64))

    recs = _load(dataset, limit)
    if not recs:
        print(json.dumps({"error": f"Tidak ada rekaman valid untuk dataset '{dataset}'"}))
        return

    rec_idx = min(rec_idx, len(recs) - 1)
    rec = recs[rec_idx]
    fs = float(fs_override) if fs_override else (float(rec.fs) if rec.fs else 1.0)
    dt = 1.0 / fs

    # ---- Ambil kanal dan preprocessing
    C = rec.X.shape[1]
    channel_idx = min(channel_idx, C - 1)
    x_raw = rec.X[:, channel_idx].copy()
    # Ganti NaN dengan interpolasi linear
    nan_mask = np.isnan(x_raw)
    if nan_mask.any():
        ok = np.where(~nan_mask)[0]
        if len(ok) >= 2:
            x_raw = np.interp(np.arange(len(x_raw)), ok, x_raw[ok])
        else:
            x_raw = np.nan_to_num(x_raw)
    x_proc = _apply_preprocess(x_raw.copy(), fs, params)

    # ---- Simpan sinyal waktu
    n = len(rec.t)
    t_arr = rec.t[:n]
    df_sig = pd.DataFrame({"time_s": t_arr, "raw": x_raw, "processed": x_proc})
    sig_path = os.path.join(RESULTS, f"{dataset}_signal.csv")
    df_sig.to_csv(sig_path, index=False)

    # ---- Spektrum
    nfft = max(nperseg, 1 << (nperseg - 1).bit_length())
    if spec_method == "welch":
        freq, psd = spectral.welch(x_proc, fs=fs, nperseg=nperseg, win_name=win_name)
        df_spec = pd.DataFrame({"freq_hz": freq, "psd": psd})
    elif spec_method == "stft":
        freq, times, Sxx = spectral.stft(x_proc, fs=fs, nperseg=nperseg, win_name=win_name)
        # Rata-rata STFT untuk 1D plot
        psd_mean = np.mean(Sxx, axis=1)
        df_spec = pd.DataFrame({"freq_hz": freq, "psd": psd_mean})
    else:
        freq, psd = spectral.periodogram(x_proc, fs=fs, win_name=win_name, nfft=nfft)
        df_spec = pd.DataFrame({"freq_hz": freq, "psd": psd})
    spec_path = os.path.join(RESULTS, f"{dataset}_spectrum.csv")
    df_spec.to_csv(spec_path, index=False)

    # ---- Metrik rekaman ini
    feat = validation.extract_features([r.X for r in recs], dt=dt)
    y_cls = np.array([str(r.label) for r in recs])
    groups = np.array([r.meta.get("group", i) for i, r in enumerate(recs)])
    if len(np.unique(y_cls)) > 1:
        cls_res = validation.evaluate_classification(feat, y_cls, groups if len(np.unique(groups)) > 1 else None)
    else:
        cls_res = {"acc": None, "f1": None, "model": "single_class"}
    feat_this = validation.extract_features(
        rec.X[np.newaxis, :, :], dt=dt
    )[0]

    metrics = dict(
        dataset=dataset, rec_name=rec.name, rec_idx=rec_idx, n_recs=len(recs),
        channel=rec.channels[channel_idx], channel_idx=channel_idx, fs=fs,
        label=str(rec.label), n_samples=len(x_raw), nan_replaced=int(nan_mask.sum()),
        flags=rec.flags,
        signal=dict(raw_mean=float(np.mean(x_raw)), raw_std=float(np.std(x_raw)),
                    proc_mean=float(np.mean(x_proc)), proc_std=float(np.std(x_proc))),
        features=dict(zip(["mean", "max_delta", "min_delta", "auc", "max_slope"], feat_this[:5].tolist())),
        classification=cls_res,
        output_files=dict(signal=sig_path, spectrum=spec_path),
    )
    out_path = os.path.join(RESULTS, f"{dataset}_metrics.json")
    json.dump(metrics, open(out_path, "w"), indent=1, default=str)
    print(json.dumps({"ok": True, "metrics_path": out_path, "signal_path": sig_path, "spectrum_path": spec_path}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        params = {}
    else:
        with open(sys.argv[1]) as f:
            params = json.load(f)
    try:
        run(params)
    except Exception:
        print(json.dumps({"error": traceback.format_exc()}))
        sys.exit(1)
